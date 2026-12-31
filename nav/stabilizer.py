# -*- coding: utf-8 -*-
"""帧间稳定器：把「单帧识别不准」挡在显示与控制之外。

为什么需要（用户拍板）：
    定位流水线是逐帧实时算的（20Hz）。单帧配准偶尔串位、名牌偶尔认错人、
    小地图偶尔低置信，都会让这一帧的相机 M / 人物世界坐标突然跳几百 px。
    下游如果直接用这一帧的值：
      - Overlay 用 M 把地形/绳梯/路径投影到屏幕 -> 整张标注跟着抖；
      - player_world + anchor_dy 得到 feet -> Pilot 误判 step_done/stuck；
      - trail 无条件 append(feet) -> 坏点被永久连成放射状长线，越积越乱。

策略（两级，只对「异常跳变」动手，不糊正常移动）：
    1. 门控：与本帧稳定值差距超过 MAX_*_JUMP，或名牌/小地图一致性不合格，
       判为坏帧 -> 保持上一帧的稳定值，不追加轨迹，不刷新相机。
    2. 平滑：通过门控的帧做速度自适应 EMA；微小变化落进死区保持不动，
       连续行走时自动提高跟随系数，滤抖但不拖慢正常移动。
    3. 传送判定：坏帧若连续多帧都指向同一个「新位置」，说明不是噪声而是
       真的瞬移/相机切换/重定位，此时才切换基准并通知调用方清空轨迹。
       单帧尖峰永远不会被接受 —— 这正是「一帧识别不准不应该抖动画面」。

本模块只依赖 numpy，不碰窗口/硬件/模型，可单独用于单步调试页；
将来要接到全自动链路（NavPipeline）也是同一个类。
"""
from __future__ import annotations

import numpy as np

MAX_PLAYER_JUMP = 90.0      # 人物世界坐标单帧最大合理位移（20Hz 下跑/跳都 < 30px）
MAX_CAM_JUMP = 70.0         # 相机平移单帧最大合理位移
MIN_MINI_CONF = 0.55        # 小地图置信度低于此判坏帧
SWITCH_FRAMES = 6           # 连续几帧指向同一新位置才判定为传送
CAND_TOL = 30.0             # 候选新位置之间的容许偏差
EMA = 0.35                  # 好帧的平滑系数（0=完全不动，1=完全跟随原始值）
CAM_DEAD_ZONE = 2.0         # 相机平移小于此值视为模板匹配噪声，保持上一帧
CAM_FOLLOW_SPEED = 6.0      # 相机位移达到此值时完全跟随，避免走路拖影


class ViewStabilizer:
    def __init__(self, enabled=True, player_jump=MAX_PLAYER_JUMP,
                 cam_jump=MAX_CAM_JUMP, switch_frames=SWITCH_FRAMES,
                 cand_tol=CAND_TOL, ema=EMA,
                 cam_dead_zone=CAM_DEAD_ZONE):
        self.enabled = bool(enabled)
        self.player_jump = float(player_jump)
        self.cam_jump = float(cam_jump)
        self.switch_frames = int(switch_frames)
        self.cand_tol = float(cand_tol)
        self.ema = float(ema)
        self.cam_dead_zone = float(cam_dead_zone)
        self.limits_on = True
        self.pw = None          # 平滑后的人物世界坐标 np(2,)
        self.M = None           # 平滑后的 screen->world 2x3
        self.hold = 0           # 连续坏帧数
        self.rejected = 0       # 累计被挡下的坏帧数
        self.last_rejected = False
        self.teleport = False   # 本帧发生了「真传送」，调用方应清空轨迹
        self.cand = None        # (pw, M) 候选新基准
        self.cand_n = 0

    def reset(self):
        self.pw = None
        self.M = None
        self.hold = 0
        self.cand = None
        self.cand_n = 0
        self.teleport = True

    # ---- 内部 -----------------------------------------------------------
    def _bad(self, st, rp, rm, mini_only=False):
        """这一帧是否可信。只在已有基准时做跳变判定（首帧无条件接纳）。"""
        mini = st.get("mini") or {}
        conf = mini.get("conf")
        if conf is not None and float(conf) < MIN_MINI_CONF:
            return True
        # consistent=False 只表示名牌与粗坐标差值超过诊断阈值，不能直接
        # 当坏帧：移动中黄点会短暂落后约 50px，而全景高置信时名牌才是
        # 精确且连续的控制坐标。单帧大跳变仍由下面的 player_jump/cam_jump
        # 和调用方的 foothold 落地校验把关。
        if (st.get("cam") or {}).get("ok") is False and not mini_only:
            return True
        if self.pw is None:
            return False
        if not self.limits_on:
            return False
        if float(np.hypot(rp[0] - self.pw[0], rp[1] - self.pw[1])) > self.player_jump:
            return True
        if (rm is not None and self.M is not None
                and float(np.hypot(rm[0, 2] - self.M[0, 2],
                                   rm[1, 2] - self.M[1, 2]))
                > self.cam_jump):
            return True
        return False

    def _out(self):
        if self.pw is None:
            return None, None
        return (float(self.pw[0]), float(self.pw[1])), self.M

    def _reject(self, rp=None, rm=None):
        """坏帧：保持旧值；但若连续多帧都指向同一新位置，判定为传送。"""
        self.last_rejected = True
        self.rejected += 1
        self.hold += 1
        if rp is None:
            return self._out()

        if self.pw is None:
            # 还没建立基准，先接纳，否则页面一直空白
            self.pw = rp.copy()
            if rm is not None:
                self.M = np.asarray(rm, float).reshape(2, 3).copy()
            self.hold, self.cand, self.cand_n = 0, None, 0
            return self._out()

        if (self.cand is not None
                and float(np.hypot(rp[0] - self.cand[0][0],
                                  rp[1] - self.cand[0][1])) < self.cand_tol
                and ((rm is None and self.cand[1] is None)
                     or (rm is not None and self.cand[1] is not None
                         and float(np.hypot(
                             rm[0, 2] - self.cand[1][0, 2],
                             rm[1, 2] - self.cand[1][1, 2])) < CAND_TOL))):
            self.cand_n += 1
            # 候选也做轻微平滑，避免传送落点抖
            cand_m = (None if rm is None else
                      (1 - self.ema) * self.cand[1] + self.ema * rm)
            self.cand = ((1 - self.ema) * self.cand[0] + self.ema * rp,
                         cand_m)
        else:
            cand_m = (None if rm is None else
                      np.asarray(rm, float).reshape(2, 3).copy())
            self.cand, self.cand_n = (rp.copy(), cand_m), 1

        if self.cand_n >= self.switch_frames:
            self.pw = self.cand[0].copy()
            if self.cand[1] is not None:
                self.M = self.cand[1].copy()
            self.cand, self.cand_n = None, 0
            self.hold = 0
            self.teleport = True
        return self._out()

    # ---- 对外 -----------------------------------------------------------
    def update(self, st, enabled=True):
        """喂一帧 pipeline 输出，返回 (稳定人物世界坐标 or None, 稳定 M or None)。

        额外状态看属性：last_rejected / teleport / hold / rejected。
        """
        self.last_rejected = False
        self.teleport = False
        self.enabled = bool(enabled)
        raw = st.get("player_world")
        rm_raw = (st.get("cam") or {}).get("M")
        mini = st.get("mini") or {}
        # 人物走出画面后，名字牌必然消失；小地图黄点仍能看到人物已经到哪。
        # 全景相机偶尔也会因为边缘遮挡失败，此时不能让稳定器连黄点坐标一起
        # 丢掉，否则控制闭环看不到角色，只会停在边缘或继续沿着旧路线乱走。
        if (raw is None and bool(mini.get("ok"))
                and mini.get("world") is not None):
            raw = mini["world"]
        mini_only = (raw is not None and rm_raw is None
                     and bool(mini.get("ok")))

        if not self.enabled:
            self.pw = self.M = self.cand = None
            self.hold = self.cand_n = 0
            return ((tuple(raw) if raw else None),
                    np.asarray(rm_raw, float).reshape(2, 3) if rm_raw else None)

        if raw is None or (rm_raw is None and not mini_only):
            return self._reject()

        rp = np.asarray(raw, dtype=float).reshape(2)
        rm = (np.asarray(rm_raw, dtype=float).reshape(2, 3)
              if rm_raw is not None else self.M)
        if self._bad(st, rp, rm, mini_only=mini_only):
            return self._reject(rp, rm)
        # 好帧：清掉传送候选，做 EMA 平滑
        self.hold = 0
        self.cand, self.cand_n = None, 0
        if self.pw is None:
            self.pw = rp.copy()
            if rm is not None:
                self.M = np.asarray(rm, float).reshape(2, 3).copy()
        else:
            cam_step = (float("inf") if rm is not None and self.M is None
                        else 0.0 if rm is None or self.M is None
                        else float(np.hypot(rm[0, 2] - self.M[0, 2],
                                            rm[1, 2] - self.M[1, 2])))
            player_step = float(np.hypot(rp[0] - self.pw[0],
                                         rp[1] - self.pw[1]))
            if rm is not None:
                if self.M is None:
                    self.M = np.asarray(rm, float).reshape(2, 3).copy()
                elif cam_step < self.cam_dead_zone:
                    rm = self.M.copy()
                else:
                    # 全景相机是每帧绝对配准值，正常移动直接跟随，别用 EMA
                    # 拖慢相机 —— 否则走路时地形/绳梯标注会持续落后真实画面。
                    self.M = np.asarray(rm, float).reshape(2, 3).copy()
            motion = max(cam_step, player_step)
            alpha = max(self.ema, min(1.0, motion / CAM_FOLLOW_SPEED))
            self.pw = (1 - alpha) * self.pw + alpha * rp
            if rm is not None and self.M is not None:
                self.M = (1 - alpha) * self.M + alpha * rm
        return self._out()


class StableLocator:
    """给 Overlay 用的代理：to_screen 改用平滑后的 M，其余属性透传真实 Locator。

    Overlay 内部只访问 loc.M（判空）和 loc.to_screen()（经 _p），所以只要
    覆盖这两个就能让地形/绳梯/路径/人物全部用同一个稳定相机投影。
    逆矩阵在 set_M 时算好并缓存，比原来每个点都 invert 一次还快一点。
    """

    def __init__(self, real):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_M", None)
        object.__setattr__(self, "_Minv", None)

    def set_M(self, M):
        import cv2
        if M is None:
            object.__setattr__(self, "_M", None)
            object.__setattr__(self, "_Minv", None)
        else:
            m = np.asarray(M, dtype=np.float64).reshape(2, 3)
            object.__setattr__(self, "_M", m)
            object.__setattr__(self, "_Minv", cv2.invertAffineTransform(m))

    @property
    def M(self):
        m = object.__getattribute__(self, "_M")
        return m if m is not None else object.__getattribute__(self, "_real").M

    def to_screen(self, wx, wy):
        mi = object.__getattribute__(self, "_Minv")
        if mi is None:
            return object.__getattribute__(self, "_real").to_screen(wx, wy)
        return (mi[0, 0] * wx + mi[0, 1] * wy + mi[0, 2],
                mi[1, 0] * wx + mi[1, 1] * wy + mi[1, 2])

    def view_rect(self, w, h):
        import cv2
        import numpy as np
        m = object.__getattribute__(self, "_M")
        if m is None:
            return object.__getattribute__(self, "_real").view_rect(w, h)
        pts = np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float32)
        p = cv2.transform(pts[None, :, :], m.astype(np.float32))[0]
        return (float(p[:, 0].min()), float(p[:, 1].min()),
                float(p[:, 0].max()), float(p[:, 1].max()))

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_real"), name)
