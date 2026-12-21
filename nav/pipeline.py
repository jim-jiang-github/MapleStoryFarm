# -*- coding: utf-8 -*-
"""两级定位流水线：小地图粗定位 -> 全景图精定位 -> 名牌精定位。

    from nav import NavPipeline
    nav = NavPipeline(102000000)
    st = nav.update(frame)          # 每帧一次
    st["player_world"]              # 人物精确世界坐标
    st["cam"]["M"]                  # 相机 screen->world 变换
    st["visible"]                   # 视口内的地面/绳梯几何

流程设计（用户拍板）：
  1. MinimapLocator 读 HUD 小地图，0.3ms 得到玩家世界坐标（粗，±16px 量化）。
  2. 用粗 M 作为 Locator 的 seed：冷启动跳过 ORB 全局搜索，一次局部模板匹配
     （~3ms）就收敛到 0 误差；稳态每帧只做多模板投票（2~4ms）。
  3. 人物锚点给出屏幕坐标；配合精确定位后的 M 换算成精确世界坐标
     （小地图黄点的 1/16 量化误差被消掉）。
  4. 每帧用小地图世界坐标与名牌换算的世界坐标做一致性检查，偏差过大说明
     某一级跟丢了，下一帧自动重新 seed。

不依赖游戏窗口 / 模型 / 硬件，输入就是一张 BGR 帧。
"""
from __future__ import annotations

import collections
import math
import time

import cv2

import numpy as np

from .locator import Locator
from .flowlocator import FlowLocator
from .client_camera import ClientCamera
from .fusion import PositionFusion
from .minilocator import MinimapLocator
from .nameplate import NAME_DX, NAME_DY

# 名牌世界坐标与小地图粗坐标的容许偏差（超过则判定某一级跟丢）
CONSISTENCY_TOL = 48.0
# 外部人物锚点（provider）的连续性闸门：人物/相机正常跟随都是平滑移动，
# 锚点屏幕位置单帧瞬移超过此值 = 全画面模板把别的相似名牌认成人物了，
# 本帧不采信。不能用小地图粗 M 反投影来筛 —— 那个 M 带「人物在画面
# 48.5%」的粗假设（本图实测偏 ~177px），会把站在屏幕边缘的正确锚点误杀。
ANCHOR_JUMP_MAX = 240.0
# 黄点世界坐标单帧最大合理位移：人物移动/相机平移都远小于此值。黄点偶尔
# 会锁到画面里别的黄色物体（掉落物/特效），世界坐标瞬间跳一大截 —— 超限
# 直接判这帧黄点误识别，不采信、不喂给 hint，也不作为回退坐标。
MINI_JUMP_MAX = 120.0
# 黄点单帧位移超过这个值视为传送：强制用黄点坐标重置全景相机。正常移动/
# 大幅掉落都到不了这个量级，误识别黄点的乱跳多数被 MINI_JUMP_MAX 拦住。
TELEPORT_JUMP_MIN = 400.0
# 边界钳制修正的容差：只有当相机已经贴近真实钳制位置时才允许强制改写。
# 人物刚跨过居中区边界的一瞬间，全景跟踪给出的相机仍应是连续的；若钳制值
# 和当前相机相差过大，说明这帧黄点/钳制假设有误，硬改写反而会造成标注瞬
# 间大幅错位。小幅误差才做最终校正。
CLAMP_APPLY_MAX = 48.0
# 相机竖直方向的离地闸门：冒险岛相机不跟跳跃/下落的瞬时 y，只跟落脚的
# 地面高度。黄点 y 偏离最近落地面超过该值视为在空中，期间相机竖直分量
# 不更新；回到地面附近才恢复跟随。
MINI_Y_AIR = 10.0
# 小地图世界坐标的在线偏置校正：名牌识别锚点视为真值，两者差值稳定后
# EMA 学习出 (mini - name) 的固定偏置，回头从小地图坐标里扣掉，让
# 名牌十字和小地图十字重叠。只修固定偏差，不追瞬时噪声。
MINI_BIAS_MAX = 160.0
MINI_BIAS_MIN_N = 15
MINI_BIAS_ALPHA = 0.05
# 小地图黄点 x -> 名牌中心 x 的固定映射残差；y 用 foothold 对齐后不再
# 依赖这个常量，所以这里只保留水平方向的标定值。
# 视窗专用相机的源码规则：Camera.cpp 的 5px 死区 + 12/视窗尺寸平滑。
VIEW_CAMERA_DEADZONE = 5.0
VIEW_CAMERA_SMOOTH = 12.0
VIEW_CAM_TAU = 0.18
# 静止保持（见 NavPipeline._hold_view_target）：容差按小地图一格对应的世界 px
# 的倍数给，1.5 格能盖住黄点在相邻两格间的来回跳。
VIEW_HOLD_TOL = 1.5
VIEW_HOLD_SETTLE = 8      # 目标连续这么多帧稳在容差内 → 转入保持
VIEW_HOLD_BREAK = 4       # 保持中连续这么多帧越出容差 → 认为真的动了
VIEW_HOLD_ALPHA = 0.05    # 保持中的低通系数：一格的来回跳只剩 <1px 纹波
# 连续多少帧不一致才重新 seed（避免抖动）
RESEED_AFTER = 3
GAME_FPS = 60.0
# MapleStory.cpp 固定时间步长 TIMESTEP = 8ms -> 相机以 125Hz 更新。
CAMERA_UPDATE_HZ = 125.0

class NavPipeline:
    def __init__(self, map_id=102000000, quiet=False,
                 name_dx=NAME_DX, name_dy=NAME_DY, use_nameplate=True,
                 char_provider=None, teleport_callback=None,
                 anchor_dy=35.0):
        self.mini = MinimapLocator(map_id, quiet=quiet)
        self.loc = Locator(map_id, quiet=quiet)
        self.flow = FlowLocator(map_id, quiet=quiet)
        # 名牌只剩校准偏移；实际匹配结果来自角色自己的 chartpl.png。
        self.name_dx = float(name_dx)
        self.name_dy = float(name_dy)
        self.use_nameplate = bool(use_nameplate)
        self.anchor_dy = float(anchor_dy)
        self.mini_jump_max = MINI_JUMP_MAX
        # 地图边界相机钳制：默认用 WZ 地图边界；mini_edge 可以整体内缩，
        # 适配真实可行动边界比全图边界更靠内的地图。0 = 原始边界。
        self.mini_edge_on = True
        self.mini_edge = 0.0
        # 纯小地图相机：跳过全景精定位，相机 M 直接用小黄点推出的粗值，
        # 用于对比「纯小地图」和「全景精定位」的标注效果。
        self.use_mini_camera = False
        # 光流相机：小地图给粗定位/传送重置，稀疏光流做帧间精跟随。
        self.use_flow = True
        # 渲染层相机微调：只修全景图/小地图换算的固定小偏差，不改定位状态。
        self.cam_dx = 0.0
        self.cam_dy = 0.0
        # 注入外部人物框来源（挂机那套角色名牌识别）。本流水线不再自己跑
        # 全局模板匹配，没有 provider 时本帧就没有名牌锚点。
        self.char_provider = char_provider
        self.teleport_callback = teleport_callback
        self.md = self.loc.md
        self.frames = 0
        self._bad = 0
        self._prev_mini_world = None
        self._raw_mini_world = None
        self._mini_bias = None
        self._mini_bias_n = 0
        self._prev_anchor = None
        self._ground_world = None
        self._air_frames = 0
        self._bias = None             # 小地图相机 -> 真实相机的固定偏差（在线学习）
        self._bias_n = 0
        self._mini_cam0 = None        # 本帧未被钳制改写的小地图相机 M
        # 相机模型：直接按游戏相机规则由人物位置推相机，不做图像匹配。
        self.model_cam = False
        self._mcam = None             # 模型相机当前 (tx, ty)
        self._model_bias = None       # 模型相机 vs 真实相机的残差（后台自校准）
        self._model_cal_n = 0
        self._view_m = None           # 只用于渲染视窗框的缓冲相机
        self._view_before = None      # Camera.cpp Linear::before，用于渲染插值
        self._view_hold = None        # 静止保持中的相机目标 [tx, ty]；None = 跟随中
        self._view_hold_n = 0         # 保持期间目标连续越出容差的帧数
        self._view_recent = collections.deque(maxlen=VIEW_HOLD_SETTLE)
        self._view_t = None           # now 状态生成时间
        self._view_dt = 0.0           # before -> now 的真实间隔
        self._view_player_x = None     # 连续人物世界 x（名牌位移积分）
        self._view_signal = None      # 上一帧名牌屏幕 x + 相机 M
        self._wx_cont = None          # 连续人物世界 x（量化锚点+名牌插值）
        self._wx_q_last = None        # 上一次量化黄点世界 x
        self._ax_ref = None           # 锚定时刻的名牌屏幕 x
        self._tx_ref = None           # 锚定时刻的相机平移 x
        self._ax_still = 0            # 名牌静止帧计数
        self._ay_ref = None           # 落地锚定时刻的名牌屏幕 y
        self._ground_moved = True     # 落地面变化标记（重锚 / 传送 / 冷启动）
        self.last = {}
        self.fusion_enabled = False
        self.fusion = PositionFusion()
        self._fusion_camera_time = None
        self._fusion_verify_time = None
        self._fusion_raw_camera = None
        self._client_camera = ClientCamera()
        self._client_clamp = None

    def set_name_offset(self, dx=None, dy=None):
        """页面调 name_dx/name_dy 时实时生效。"""
        if dx is not None:
            self.name_dx = float(dx)
        if dy is not None:
            self.name_dy = float(dy)

    def set_hud_box(self, box):
        """手动框选的 HUD 内容区（标注工具写入），None = 清除框选。"""
        if box is None:
            self.mini.clear_hud_box()
            return True, ""
        return self.mini.set_hud_box(box)

    def _clamped_camera(self, wx, wy, shape):
        """人物贴到地图边界时，相机在该轴上被钳住、位置是确定的。

        这是「没有实测相机」时的中心假设兜底。返回 ((left, top),
        (clamp_x, clamp_y))。已有实测相机时不要用它判断钳制，否则人物
        刚跨过居中区边界就会被提前拉到边界，黄叉在过渡帧跳一大截。
        """
        h, w = shape[:2]
        minx, miny, maxx, maxy = self._camera_limits(shape)
        raw_left, raw_top = wx - w / 2.0, wy - h / 2.0
        left = min(max(raw_left, minx), maxx)
        top = min(max(raw_top, miny), maxy)
        return ((left, top), (left != raw_left, top != raw_top))

    def _camera_limits(self, shape):
        """相机左上角的世界坐标范围，按客户端 Camera.cpp 的钳制规则。"""
        h, w = shape[:2]
        left, top, right, bottom = self.md.camera_bounds()
        edge = float(self.mini_edge) if self.mini_edge_on else 0.0
        minx, miny = left + edge, top + edge
        maxx, maxy = right - edge - w, bottom - edge - h
        if maxx < minx:
            maxx = minx
        if maxy < miny:
            maxy = miny
        return minx, miny, maxx, maxy

    def _clamp_camera_translation(self, tx, ty, shape):
        """只把实测相机平移量夹回合法范围，不推断人物是否在中心。"""
        minx, miny, maxx, maxy = self._camera_limits(shape)
        cx = min(max(float(tx), minx), maxx)
        cy = min(max(float(ty), miny), maxy)
        return (cx, cy), (abs(cx - float(tx)) > 0.5,
                          abs(cy - float(ty)) > 0.5)

    def _apply_measured_camera_clamp(self, cam, shape):
        """小幅越界才夹回边界；过渡帧的大差值留给定紧跟踪自己收敛。"""
        if cam.get("M") is None:
            return cam
        M = np.array(cam["M"], float)
        (cx, cy), (out_x, out_y) = self._clamp_camera_translation(
            M[0, 2], M[1, 2], shape)
        changed = False
        if out_x and abs(cx - M[0, 2]) <= CLAMP_APPLY_MAX:
            M[0, 2] = cx
            changed = True
        if out_y and abs(cy - M[1, 2]) <= CLAMP_APPLY_MAX:
            M[1, 2] = cy
            changed = True
        if changed:
            self.loc.M = M
            cam["M"] = np.round(M, 3).tolist()
            h, w = shape[:2]
            cam["view"] = self.loc.view_rect(w, h)
        return cam

    def _advance_client_camera(self, mini, shape, teleport=False):
        """按客户端 Camera.cpp 更新相机，得到边界钳制状态。

        小地图黄点是角色中心；Camera.cpp 跟随的是 PhysicsObject::get_position()，
        也就是脚底，所以纵向要补 anchor_dy。水平坐标两者相同。
        """
        if not mini.get("ok") or mini.get("world") is None:
            self._client_clamp = None
            return None
        camera = getattr(self, "_client_camera", None)
        if camera is None or getattr(self, "md", None) is None:
            self._client_clamp = None
            return None
        h, w = shape[:2]
        wx, wy = (float(v) for v in mini["world"])
        try:
            bounds = self._camera_limits(shape)
            player = (wx, wy + float(getattr(self, "anchor_dy", 35.0)))
            result = camera.advance(
                player, bounds, w, h, time.perf_counter(), reset=teleport)
        except (AttributeError, TypeError, ValueError):
            # 部分独立测试和旧装配会提供不完整的地图对象；这时保持原实测
            # 相机，不让可选的边界辅助模型影响主定位链路。
            self._client_clamp = None
            return None
        self._client_clamp = result
        return result

    def _apply_client_camera_clamp(self, cam, shape):
        """只用客户端模型修正被地图边界钳住的轴。

        中间区域的实测相机保持原样；贴边时 Flow/Locator 的纹理匹配可能停在
        边界内侧十几像素，而客户端相机已经硬性钳在边界上，黄叉因此偏离人物。
        """
        result = getattr(self, "_client_clamp", None)
        if not result or cam.get("M") is None:
            return False
        left, _, clamped_x, _ = result
        # 这里只修水平轴。当前小地图 y 与全景图相机 y 仍有独立标定误差，
        # 直接套用模型纵向边界会把黄叉整体抬/压一段距离。
        if not clamped_x:
            return False
        M = np.array(cam["M"], dtype=float)
        if abs(M[0, 2] - left) <= 0.05:
            return False
        M[0, 2] = left
        self.loc.M = M
        cam["M"] = np.round(M, 3).tolist()
        cam["view"] = self.loc.view_rect(shape[1], shape[0])
        return True

    def _apply_client_clamp_to_view(self, view_m):
        result = getattr(self, "_client_clamp", None)
        if not view_m or not result:
            return view_m
        left, _, clamped_x, _ = result
        if clamped_x:
            view_m[0] = left
        return view_m

    def _model_camera_target(self, wx, gy, shape):
        """相机模型目标位置：水平跟人物，竖直跟落地面，边界钳制。"""
        h, w = shape[:2]
        fx, fy = self.mini.player_frac
        minx, miny, maxx, maxy = self._camera_limits(shape)
        tx = min(max(wx - fx * w, minx), maxx)
        ty = min(max(gy - fy * h, miny), maxy)
        return tx, ty

    def _view_camera_target(self, wx, gy, shape):
        h, w = shape[:2]
        minx, miny, maxx, maxy = self._camera_limits(shape)
        tx = min(max(wx - w / 2.0, minx), maxx)
        ty = min(max(gy - h / 2.0, miny), maxy)
        return tx, ty

    def _hold_view_target(self, tx, ty):
        """人物静止时稳住相机目标，滤掉小地图黄点的量化抖动。

        目标 = 黄点世界坐标 - 名牌屏幕坐标，黄点按小地图像素量化（一格约
        18 世界 px），识别在相邻两格间来回跳时目标就跟着跳一格；静止时
        视窗又是直接吸附目标的，于是人没动、视窗框和地形线却在抖。
        做成两态：
          跟随 —— 原样放行；目标连续 VIEW_HOLD_SETTLE 帧都落在容差内，
                  说明停下来了，转入保持；
          保持 —— 容差内的变化只做重低通（来回跳被平均掉，缓慢漂移仍能
                  跟上）；连续 VIEW_HOLD_BREAK 帧越出容差才认为真的动了。
        """
        tol = VIEW_HOLD_TOL * float(getattr(self.mini, "scale", 0.0) or 0.0)
        if tol <= 0.0:
            return tx, ty
        held = self._view_hold
        if held is not None:
            if abs(tx - held[0]) <= tol and abs(ty - held[1]) <= tol:
                self._view_hold_n = 0
                held[0] += (tx - held[0]) * VIEW_HOLD_ALPHA
                held[1] += (ty - held[1]) * VIEW_HOLD_ALPHA
                return held[0], held[1]
            self._view_hold_n += 1
            if self._view_hold_n < VIEW_HOLD_BREAK:
                return held[0], held[1]
            self._view_hold = None
            self._view_recent.clear()
        recent = self._view_recent
        recent.append((tx, ty))
        if len(recent) == recent.maxlen:
            xs = sorted(p[0] for p in recent)
            ys = sorted(p[1] for p in recent)
            if xs[-1] - xs[0] <= tol and ys[-1] - ys[0] <= tol:
                # 取均值而不是中位数：来回跳两格时中位数落在其中一格上，
                # 之后低通再慢慢漂向中间，看着像框在缓慢滑动。
                self._view_hold = [sum(xs) / len(xs), sum(ys) / len(ys)]
                self._view_hold_n = 0
                return self._view_hold[0], self._view_hold[1]
        return tx, ty

    def _update_view_camera(self, wx, gy, shape, teleport=False,
                            snap=False, air=False):
        """按 Camera.cpp 规则维护一个不影响定位的视窗相机。

        小地图黄点有量化跳变，不能直接当作源码里的连续 position.x；
        以它作绝对锚点，再用名牌屏幕位移积分出连续人物坐标。
        竖直方向仍用落地面，跳跃不会把视窗拽走。
        """
        h, w = shape[:2]
        minx, miny, maxx, maxy = self._camera_limits(shape)
        if self._view_m is None or teleport:
            self._view_player_x = wx
            self._view_signal = None
            tx, ty = self._view_camera_target(wx, gy, shape)
            self._view_before = [tx, ty]
            self._view_m = [tx, ty]
            self._view_hold = None
            self._view_recent.clear()
            self._view_last_t = time.perf_counter()
            self._view_t = self._view_last_t
            self._view_dt = 1.0 / GAME_FPS
            return list(self._view_m)
        self._view_signal = None
        self._view_player_x = wx
        tx, ty = self._view_camera_target(self._view_player_x, gy, shape)
        tx, ty = self._hold_view_target(tx, ty)
        self._view_before = list(self._view_m)
        dt = time.perf_counter() - getattr(self, "_view_last_t", time.perf_counter())
        self._view_last_t = time.perf_counter()
        # 我们的融合目标 tx = 黄点世界x - 名牌屏幕x 已经是真实镜头位置，
        # 平滑只为滤小地图黄点的量化台阶（约 18.6 世界 px），用 ~180ms
        # 短时间常数即可；照搬 Camera.cpp 的 ~1s 常数会让标注拖后一个身位。
        dt = min(max(dt, 1.0 / 120.0), 1.0)
        fx = 1.0 - math.exp(-dt / VIEW_CAM_TAU)
        # 空中/爬绳时按源码 Camera.cpp 的 12 / 画面高 逐帧收敛；
        # 贴地仍用短常数保证标注对齐。
        fy = (1.0 - math.exp(-dt * 60.0 * 12.0 / h)) if air else fx
        dx = tx - self._view_m[0]
        dy = ty - self._view_m[1]
        if snap:
            # 人物静止：直接吸附目标，消除死区留下的回位残差。
            self._view_m[0] += dx
            self._view_m[1] += dy
        else:
            if abs(dx) >= VIEW_CAMERA_DEADZONE:
                self._view_m[0] += dx * fx
            if abs(dy) >= VIEW_CAMERA_DEADZONE:
                self._view_m[1] += dy * fy
        self._view_m[0] = min(max(self._view_m[0], minx), maxx)
        self._view_m[1] = min(max(self._view_m[1], miny), maxy)
        self._view_dt = dt
        self._view_t = time.perf_counter()
        return list(self._view_m)

    def update(self, frame):
        """跑一帧，返回完整状态 dict。"""
        t0 = time.perf_counter()
        # 1) 小地图粗定位：没框过小地图的地图模式完全跳过这条链路。
        # 有些场景只靠名牌/全景跟踪，不需要小地图，也不该为它花 CPU。
        if self.mini._manual_box is None:
            mini = {"ok": False, "conf": 0.0, "ms": 0.0,
                    "world": None, "camera_M": None, "hud": None,
                    "win": None, "dot": None, "canvas": None,
                    "source": "minimap"}
        else:
            mini = self.mini.locate(frame)
        # 黄点连续性闸门：世界坐标瞬移超限 = 这帧黄点认错了，整帧不采信。
        mini_ok = bool(mini.get("ok"))
        if mini_ok and mini.get("camera_M"):
            mm = mini["camera_M"]
            self._mini_cam0 = (float(mm[0][2]), float(mm[1][2]))
        teleport = False
        if mini_ok:
            w = mini["world"]
            if self._prev_mini_world is not None:
                d = math.hypot(w[0] - self._prev_mini_world[0],
                               w[1] - self._prev_mini_world[1])
                if d >= TELEPORT_JUMP_MIN:
                    teleport = True
                elif d > MINI_JUMP_MAX:
                    teleport = True
            if teleport and self.teleport_callback:
                self.teleport_callback()
            if mini_ok or teleport:
                self._prev_mini_world = (float(w[0]), float(w[1]))
                wx, wy = float(w[0]), float(w[1])
                if teleport or self._ground_world is None:
                    self._ground_world = (wx, wy)
                    self._air_frames = 0
                    self._ground_moved = True
                elif abs(wy - self._ground_world[1]) > MINI_Y_AIR:
                    self._air_frames += 1
                    if self._air_frames >= 12:
                        # 落到了另一层平台：旧落地点永久追不回来会把竖直
                        # 相机冻结，这里用当前 y 重新锚定落地面。
                        self._ground_world = (wx, wy)
                        self._air_frames = 0
                        self._ground_moved = True
                else:
                    self._air_frames = 0
                    self._ground_world = (wx, wy)
            if not mini_ok:
                mini["ok"] = False
        # 在线偏置：学习稳定后注入 locator，世界坐标与画布映射同步生效
        # （对照实验：暂时停用，验证相机垂直偏移是否由 bias 引入）
        self.mini.set_bias(0.0, 0.0)
        if mini_ok:
            w = mini["world"]
            self._raw_mini_world = (float(w[0] + self.mini._bias[0]),
                                    float(w[1] + self.mini._bias[1]))
        # 2) 名牌先定位：它给出的人物屏幕坐标，能把小地图粗 M 里「人物固定
        #    在画面 48.5% 处」的假设修正成真实位置。人物实际不在那个分位时
        #    （当前地图实测偏 ~177px），不修正会让标注整体横移。
        _no_name = {"ok": False, "conf": 0.0, "box": None, "screen": None,
                    "scale": None, "ms": 0.0, "tpl": False}
        name = _no_name
        if self.use_nameplate and self.char_provider is not None:
            name = self.char_provider() or _no_name
            if name.get("ok"):
                a = (float(name["screen"][0]), float(name["screen"][1]))
                if self._prev_anchor is not None and not teleport:
                    if (math.hypot(a[0] - self._prev_anchor[0],
                                   a[1] - self._prev_anchor[1])
                            > ANCHOR_JUMP_MAX):
                        name = dict(_no_name, ms=name.get("ms", 0.0))
                        a = None
                if a is not None:
                    self._prev_anchor = a
        plate = {"ok": False, "conf": 0.0, "box": None, "screen": None,
                 "ms": 0.0}

        # 3) 全景图精定位。有真实人物锚点时，把小地图粗 M 的平移量修成
        #    「小地图世界坐标 - 人物屏幕坐标」，Locator 的 seed 不再依赖
        #    人物居中假设。
        hint = None
        if mini["ok"]:
            hint = mini
            wx, wy = mini["world"]
            if name["ok"] and name.get("screen") is not None:
                ax, ay = name["screen"]
                hint["camera_M"] = [[1.0, 0.0, round(wx - float(ax), 2)],
                                    [0.0, 1.0, round(wy - float(ay), 2)]]
            else:
                current = self.loc.M
                if current is None:
                    current = getattr(self.flow, "M", None)
                if current is None or teleport:
                    gy = (self._ground_world[1] if self._ground_world is not None
                          else wy)
                    (left, top), (cx, cy) = self._clamped_camera(wx, gy,
                                                                 frame.shape)
                    if cx or cy:
                        hint["camera_M"] = [[1.0, 0.0, left],
                                            [0.0, 1.0, top]]
                else:
                    tx, ty = float(current[0, 2]), float(current[1, 2])
                    (cx, cy), (out_x, out_y) = self._clamp_camera_translation(
                        tx, ty, frame.shape)
                    if out_x and abs(cx - tx) <= CLAMP_APPLY_MAX:
                        tx = cx
                    if out_y and abs(cy - ty) <= CLAMP_APPLY_MAX:
                        ty = cy
                    hint["camera_M"] = [[1.0, 0.0, round(tx, 2)],
                                        [0.0, 1.0, round(ty, 2)]]
            if teleport:
                hint = dict(hint)
                hint["force_reseed"] = True
        if self.fusion_enabled:
            return self._update_fusion(frame, mini, name, hint, teleport, t0)
        if self.use_mini_camera and mini["ok"]:
            h, w = frame.shape[:2]
            wx, wy = float(mini["world"][0]), float(mini["world"][1])
            # 相机横向平移直接融合小地图与名牌：tx = 黄点世界x - 名牌屏幕x。
            # 游戏真实镜头并不把人物放在画面正中（分位/钳制/滞后），旧的
            # 「人物居中」假设会让标注偏移量 = 人物偏离中心的距离。
            # 名牌给出人物的真实屏幕位置，两者相减就是真实镜头平移。
            # 名牌不可用时退回人物居中模型（原行为）。
            wx_target = wx
            snap = False
            gy = (self._ground_world[1] if self._ground_world is not None
                  else float(mini["world"][1]))
            gy_target = gy
            if name["ok"] and name.get("screen") is not None:
                ax = float(name["screen"][0])
                still = abs(ax - getattr(self, "_ax_prev", ax)) < 0.5
                self._ax_still = self._ax_still + 1 if still else 0
                self._ax_prev = ax
                snap = self._ax_still >= 3
                wx_target = wx - ax + w / 2.0
                # 纵向同样融合：贴地时 ty = 落地面世界y - 名牌屏幕y，
                # 直接得到真实镜头位置；空中/爬绳时名牌 y 不可靠，
                # 退回源码 Camera.cpp 的居中追赶模型。
                ay = float(name["screen"][1])
                self._ay_ref = ay
                # 纵向锚定在所有状态统一：ty = 黄点世界y - 名牌屏幕y。
                # 跳跃时世界y上升、名牌屏幕y下降，相减抵消，镜头不跳；
                # 下落同理。_view_camera_target 内部自己减半屏高，这里
                # 与落地分支一样传入 +h/2，避免双重偏移。
                gy_target = wy - ay + h / 2.0
                self._ground_moved = False
            else:
                self._ay_ref = None
                gy_target = gy
            view_m = self._update_view_camera(
                wx_target, gy_target, frame.shape, teleport, snap=snap,
                air=self._air_frames > 0,
            )
            if self._air_frames > 0:
                print(f"[airdbg] af={self._air_frames} wx={wx:.1f} wy={float(mini['world'][1]):.1f} "
                      f"gy={gy:.1f} gy_target={gy_target:.1f} tx={view_m[0]:.1f} ty={view_m[1]:.1f}",
                      flush=True)
            now = time.perf_counter()
            if now - getattr(self, "_cam_log_t", 0.0) > 1.0:
                self._cam_log_t = now
                tx_target = min(max(wx_target - w / 2.0,
                                    self.md.minx + (float(self.mini_edge)
                                                     if self.mini_edge_on else 0.0)),
                                self.md.minx + self.md.size[0]
                                - (float(self.mini_edge) if self.mini_edge_on else 0.0)
                                - w)
                tx_cur = view_m[0]
                print(f"[camdbg] wx={wx:.1f} ax={name.get('screen') or None} "
                      f"wx_target={wx_target:.1f} tx_target={tx_target:.1f} "
                      f"tx_cur={tx_cur:.1f} diff={tx_cur - tx_target:+.1f} "
                      f"gy={gy:.1f} ty_cur={view_m[1]:.1f} teleport={teleport}",
                      flush=True)
            M = np.array([[1.0, 0.0, view_m[0]],
                          [0.0, 1.0, view_m[1]]], float)
            self.loc.M = M
            cam = {"ok": True, "conf": mini.get("conf", 0.0), "ms": 0.0,
                   "mode": "mini-view", "M": np.round(M, 3).tolist(),
                   "view": self.loc.view_rect(w, h),
                   "relocations": self.loc.relocations,
                   "seeds": self.loc.seeds, "lost": 0}
        elif self.model_cam and mini["ok"]:
            h, w = frame.shape[:2]
            wx, wy = mini["world"]
            gy = (self._ground_world[1] if self._ground_world is not None
                  else wy)
            tx_t, ty_t = self._model_camera_target(wx, gy, frame.shape)
            if self._mcam is None or teleport:
                self._mcam = [tx_t, ty_t]
            else:
                self._mcam[0] += (tx_t - self._mcam[0]) * 0.35
                if self._air_frames == 0:
                    self._mcam[1] += (ty_t - self._mcam[1]) * 0.5
            M = np.array([[1.0, 0.0, self._mcam[0]],
                          [0.0, 1.0, self._mcam[1]]], float)
            self.loc.M = M
            cam = {"ok": True, "conf": mini.get("conf", 0.0), "ms": 0.0,
                   "mode": "model", "M": np.round(M, 3).tolist(),
                   "view": self.loc.view_rect(w, h),
                   "relocations": self.loc.relocations,
                   "seeds": self.loc.seeds, "lost": 0}
        elif self.use_flow and mini["ok"]:
            cam = self.flow.locate(frame, hint=hint)
            self.loc.M = None if cam.get("M") is None else np.array(cam["M"], float)
        else:
            cam = self.loc.locate(frame, hint=hint)
        if cam.get("M") is not None and mini_ok and self._mini_cam0 is not None:
            M = np.array(cam["M"], float)
            if cam.get("mode") == "track" and cam.get("locked") \
                    and self._air_frames == 0:
                bt = (M[0, 2] - self._mini_cam0[0],
                      M[1, 2] - self._mini_cam0[1])
                if abs(bt[0]) < 160 and abs(bt[1]) < 160:
                    self._bias = (bt if self._bias is None else
                                  (0.9 * self._bias[0] + 0.1 * bt[0],
                                   0.9 * self._bias[1] + 0.1 * bt[1]))
                    self._bias_n += 1
            elif cam.get("mode") == "seed" and self._bias_n >= 8:
                M[0, 2] += self._bias[0]
                M[1, 2] += self._bias[1]
                self.loc.M = M
                cam["M"] = np.round(M, 3).tolist()
                h, w = frame.shape[:2]
                cam["view"] = self.loc.view_rect(w, h)
        if cam.get("M") is not None and (self.cam_dx or self.cam_dy):
            M = np.array(cam["M"], float)
            M[0, 2] += self.cam_dx
            M[1, 2] += self.cam_dy
            self.loc.M = M
            cam["M"] = np.round(M, 3).tolist()
            h, w = frame.shape[:2]
            cam["view"] = self.loc.view_rect(w, h)
            cam["render_offset"] = [self.cam_dx, self.cam_dy]
        # 相机被地图边界钳住时，只允许把已经贴近边界的实测相机小幅修正回
        # 真实边界。人物刚跨过居中区时还没贴边，旧的「人物仍在中心」假设
        # 会把相机提前拉到边界，黄叉在交界处跳一大截。
        if not self.use_mini_camera and mini["ok"] and cam["M"] is not None:
            cam = self._apply_measured_camera_clamp(cam, frame.shape)
            if cam.get("mode") == "flow":
                self.flow.M = self.loc.M.copy()

        # Camera.cpp 的边界钳制是确定值；用它修正贴边时纹理定位留下的
        # 「边界内侧几到几十像素」误差。中间区域不改实测相机。
        self._advance_client_camera(mini, frame.shape, teleport)
        if not self.use_mini_camera:
            self._apply_client_camera_clamp(cam, frame.shape)
            if cam.get("mode") == "flow" and cam.get("M") is not None:
                self.flow.M = self.loc.M.copy()

        # 人物世界坐标：小地图模式下只信黄点；名牌只用于蓝十字，
        # 两个链路互不参与对方计算。
        player_world = None
        source = "none"
        anchor = None
        if self.use_mini_camera and mini["ok"]:
            player_world = list(mini["world"])
            source = "minimap"
        elif name["ok"] and cam["M"] is not None:
            anchor, source = name["screen"], "nameplate"
        elif plate["ok"] and cam["M"] is not None:
            anchor, source = plate["screen"], "plate"
        elif mini["ok"]:
            player_world = list(mini["world"])
            source = "minimap"
        if anchor is not None:
            M = np.array(cam["M"], float)
            sx, sy = anchor
            player_world = [round(float(M[0, 0] * sx + M[0, 1] * sy + M[0, 2]), 1),
                            round(float(M[1, 0] * sx + M[1, 1] * sy + M[1, 2]), 1)]

        # 一致性检查
        consistent = None
        if player_world and mini["ok"] and source in ("plate", "nameplate"):
            d = math.hypot(player_world[0] - mini["world"][0],
                           player_world[1] - mini["world"][1])
            consistent = d <= CONSISTENCY_TOL
            if not consistent:
                self._bad += 1
                # 名牌锚点与黄点对不上：黄点这一级是连续、相机无关的，直接
                # 放弃本帧名牌改用黄点坐标；连续多帧不一致则把相机重置回
                # 小地图粗 M —— 不能再用可疑锚点去重置（错名牌会一直错下去）。
                player_world = list(mini["world"])
                source = "minimap"
                if self._bad >= RESEED_AFTER:
                    self.loc.seed(mini["camera_M"])
                    self._bad = 0
            else:
                self._bad = 0

        self.frames += 1
        # 偏置学习：小地图模式下不学，避免名牌影响小地图链路
        if not self.use_mini_camera and mini_ok and not teleport \
                and self._raw_mini_world is not None \
                and name.get("ok") and name.get("screen"):
            Mv = np.array(cam["M"], float) if cam.get("M") is not None else None
            if Mv is not None:
                rw = self._raw_mini_world
                nw = (float(Mv[0, 0] * name["screen"][0]
                            + Mv[0, 1] * name["screen"][1] + Mv[0, 2]),
                      float(Mv[1, 0] * name["screen"][0]
                            + Mv[1, 1] * name["screen"][1] + Mv[1, 2]))
                d = (rw[0] - nw[0], rw[1] - nw[1])
                if math.hypot(d[0], d[1]) < MINI_BIAS_MAX:
                    self._mini_bias_n += 1
                    if self._mini_bias is None:
                        self._mini_bias = d
                    else:
                        self._mini_bias = (
                            (1 - MINI_BIAS_ALPHA) * self._mini_bias[0]
                            + MINI_BIAS_ALPHA * d[0],
                            (1 - MINI_BIAS_ALPHA) * self._mini_bias[1]
                            + MINI_BIAS_ALPHA * d[1])
        view_m = None
        if mini["ok"]:
            if self.use_mini_camera:
                view_m = list(self._view_m) if self._view_m is not None else None
            else:
                if player_world is not None:
                    wx, wy = float(player_world[0]), float(player_world[1])
                else:
                    wx, wy = mini["world"]
                view_m = self._update_view_camera(wx, wy, frame.shape, teleport)
                view_m = self._apply_client_clamp_to_view(view_m)
        st = {
            "ok": cam["ok"],
            "ms": round((time.perf_counter() - t0) * 1000, 2),
            "mini": mini,
            "cam": cam,
            "plate": plate,
            "nameplate": name,
            "player_world": player_world,
            "player_source": source,
            "consistent": consistent,
            "mode": cam["mode"],
            "view_M": view_m,
            "view_before_M": self._view_before,
            "ground": None if self._ground_world is None else list(self._ground_world),
            "air": self._air_frames,
            "teleport": teleport,
            "mini_bias": (
                list(self._mini_bias)
                if self._mini_bias is not None and self._mini_bias_n >= MINI_BIAS_MIN_N
                else None
            ),
            "mini_bias_n": self._mini_bias_n,
        }
        if cam["ok"]:
            st["visible"] = self.md.visible(cam["view"])
        self.last = st
        return st

    def _update_fusion(self, frame, mini, name, hint, teleport, started):
        now = time.monotonic()
        if teleport:
            self.reset_fusion()

        cam = None
        # A minimap-derived seed is only a search hint, never an independent fix.
        if self._fusion_verify_time is None or now - self._fusion_verify_time >= 1.0:
            self._fusion_verify_time = now
            self.loc.M = (
                None
                if self._fusion_raw_camera is None
                else self._fusion_raw_camera.copy()
            )
            candidate = self.loc.locate(frame, hint=hint)
            matrix = candidate.get("M")
            if (
                candidate.get("locked")
                and candidate.get("M") is not None
                and candidate.get("conf", 0) >= 0.6
                and np.allclose(np.asarray(matrix)[:, :2], np.eye(2), atol=0.02)
            ):
                cam = dict(candidate, independent=True)
                self.flow.seed(candidate["M"])
                self.flow.locate(frame)
                self._fusion_camera_time = now
        if cam is None and self._fusion_camera_time is not None:
            if now - self._fusion_camera_time <= 3.0:
                tracked = self.flow.locate(frame)
                if tracked.get("locked") and tracked.get("mode") == "flow":
                    cam = dict(tracked, independent=True)

        self._fusion_raw_camera = (
            np.array(cam["M"], dtype=float) if cam is not None else None
        )
        if cam is None:
            cam = {
                "ok": bool(hint and hint.get("camera_M")),
                "locked": False,
                "conf": 0.0,
                "mode": "coarse",
                "independent": False,
                "M": hint.get("camera_M") if hint else None,
            }
        self._advance_client_camera(mini, frame.shape, teleport)
        self._apply_client_camera_clamp(cam, frame.shape)
        fused = self.fusion.update(mini, name, cam, now)
        if cam.get("M") is not None:
            M = np.array(cam["M"], dtype=float)
            M[0, 2] += self.cam_dx
            M[1, 2] += self.cam_dy
            self.loc.M = M
            cam["M"] = np.round(M, 3).tolist()
            cam["render_offset"] = [self.cam_dx, self.cam_dy]
            h, w = frame.shape[:2]
            cam["view"] = self.loc.view_rect(w, h)
        else:
            self.loc.M = None
            cam["view"] = None
        st = {
            "ok": cam["ok"],
            "ms": round((time.perf_counter() - started) * 1000, 2),
            "mini": mini,
            "cam": cam,
            "nameplate": name,
            "plate": {"ok": False},
            "player_world": fused["position"],
            "player_source": fused["source"],
            "consistent": None,
            "localization": fused,
            "mode": cam["mode"],
            "view_M": None,
            "view_before_M": None,
            "ground": None,
            "air": self._air_frames,
            "teleport": teleport,
            "mini_bias": None,
            "mini_bias_n": 0,
        }
        if cam["ok"] and cam.get("view") is not None:
            st["visible"] = self.md.visible(cam["view"])
        self.last = st
        return st

    def reset_fusion(self):
        self.fusion.reset()
        self.flow.M = None
        self.loc.M = None
        self._fusion_camera_time = self._fusion_verify_time = None
        self._fusion_raw_camera = None

    # 便捷代理
    def to_world(self, sx, sy):
        return self.loc.to_world(sx, sy)

    def to_screen(self, wx, wy):
        return self.loc.to_screen(wx, wy)

