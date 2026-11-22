# -*- coding: utf-8 -*-
"""实时定位：当前游戏画面是全景图的哪一块（求 screen -> world 变换）。

方案（实测选型，见 tools/nav_bench.md）：
  冷启动 / 跟丢  -> ORB 全局重定位（~45ms，一次性 ~350ms 建库）
  稳态每帧       -> 多模板投票局部跟踪（~2-4ms，只在上帧位置 ±PAD 内搜）
纯模板匹配全局搜索会在这张地图的重复石墙上串位（误差 1480px），不能用。
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .mapdata import MapData

# ---- 参数 ---------------------------------------------------------------
ORB_FEATURES = 4000
ORB_FAST = 20
RATIO = 0.75
RANSAC_THRESH = 4.0

PATCH_W, PATCH_H = 160, 100       # 单块模板尺寸（帧像素）
PAD = 32                          # 局部搜索半径
MIN_PATCH_CONF = 0.42             # 单块置信低于此不投票
MIN_AGREE = 3                     # 至少几块一致才接受
MIN_MEAN_CONF = 0.45              # 有效票平均置信下限
LOST_FRAMES = 3                   # 连续几帧不达标才判跟丢（避免抖动就重定位）
MAX_JUMP = 260                    # 单帧相机位移超过此值视为瞬移/传送，直接重定位

# UI 遮挡区（归一化），这些地方有动态内容，模板/特征都不能取
UI_BLOCKS = [
    (0.00, 0.00, 0.175, 0.27),   # 左上小地图
    (0.00, 0.68, 1.00, 1.00),    # 底部状态栏 / 聊天 / 快捷栏
    (0.82, 0.00, 1.00, 0.075),   # 右上任务追踪
    (0.91, 0.04, 1.00, 1.00),    # 最右侧边框
    (0.075, 0.32, 0.21, 0.43),   # 左侧 NPC 对话框
    (0.00, 0.33, 0.065, 0.45),   # 左侧图标栏
]


def _ui_mask(shape):
    h, w = shape[:2]
    m = np.full((h, w), 255, np.uint8)
    for x0, y0, x1, y1 in UI_BLOCKS:
        m[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    return cv2.erode(m, np.ones((9, 9), np.uint8))


class Locator:
    """输入 BGR 帧，输出 screen->world 仿射变换与置信度。

    变换语义：world_xy = M @ [screen_x, screen_y, 1]（M 是 2x3）。
    scale=1 时就是纯平移：world = screen + (tx, ty)。
    """

    def __init__(self, map_id=102000000, quiet=False):
        self.md = MapData(map_id)
        pano = cv2.imread(str(self.md.dir / "panorama.jpg"), cv2.IMREAD_GRAYSCALE)
        valid = cv2.imread(str(self.md.dir / "valid_mask.png"), cv2.IMREAD_GRAYSCALE)
        if pano is None or valid is None:
            raise FileNotFoundError(f"缺少全景图数据：{self.md.dir}")
        self.pano = pano
        self.valid = valid
        self.minx, self.miny = self.md.minx, self.md.miny

        self.orb = cv2.ORB_create(nfeatures=ORB_FEATURES, scaleFactor=1.2,
                                  nlevels=6, fastThreshold=ORB_FAST)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        t0 = time.perf_counter()
        self.kp_pano, self.des_pano = self.orb.detectAndCompute(pano, valid)
        self.build_ms = (time.perf_counter() - t0) * 1000
        if not quiet:
            print(f"[nav] ORB 全景特征库 {len(self.kp_pano)} 点，建库 {self.build_ms:.0f}ms")

        self.M = None                 # 最近一次有效变换 screen->world
        self._scale_frame = 1.0      # 若画面被缩放，先归一化到 1:1
        self._lost = 0
        self.frames = 0
        self.relocations = 0
        self.seeds = 0                # 外部（小地图）注入初值次数
        self.last_ms = 0.0
        self.last_conf = 0.0
        self._patches = None
        self._patch_shape = None
        self._pad = PAD               # 本帧局部搜索半径（粗定位后临时放大）

    def seed(self, M, pad=64):
        """注入相机 M 初值（来自小地图粗定位），下一帧直接用局部跟踪收敛。

        小地图换算出的 M 误差约 ±20px（黄点 1/16 量化 + 人物居中假设），
        默认 PAD=32 不够，所以首次跟踪临时放大到 pad，成功后自动收回 32。
        这样冷启动从 ORB 全局重定位（~45ms）降到一次局部匹配（~3ms）。
        """
        if M is None:
            return False
        self.M = np.array(M, dtype=np.float64).reshape(2, 3)
        self._lost = 0
        self._pad = int(pad)
        self.seeds += 1
        return True

    # ---- 变换工具 -------------------------------------------------------
    def to_world(self, sx, sy):
        """屏幕像素 -> 世界坐标（支持标量或数组）。"""
        if self.M is None:
            return None
        a = np.asarray(sx, dtype=float), np.asarray(sy, dtype=float)
        return (self.M[0, 0] * a[0] + self.M[0, 1] * a[1] + self.M[0, 2],
                self.M[1, 0] * a[0] + self.M[1, 1] * a[1] + self.M[1, 2])

    def to_screen(self, wx, wy):
        """世界坐标 -> 屏幕像素（to_world 的逆）。"""
        if self.M is None:
            return None
        Minv = cv2.invertAffineTransform(self.M.astype(np.float64))
        return (Minv[0, 0] * wx + Minv[0, 1] * wy + Minv[0, 2],
                Minv[1, 0] * wx + Minv[1, 1] * wy + Minv[1, 2])

    def view_rect(self, w, h):
        """当前画面覆盖的世界矩形 (x0,y0,x1,y1)。"""
        if self.M is None:
            return None
        pts = np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float32)
        p = cv2.transform(pts[None, :, :], self.M.astype(np.float32))[0]
        return (float(p[:, 0].min()), float(p[:, 1].min()),
                float(p[:, 0].max()), float(p[:, 1].max()))

    # ---- 冷启动 / 跟丢：ORB 全局重定位 ----------------------------------
    def _relocate(self, frame_gray):
        kp, des = self.orb.detectAndCompute(frame_gray, self._ui)
        if des is None or len(des) < 8 or self.des_pano is None:
            return False
        knn = self.bf.knnMatch(des, self.des_pano, k=2)
        good = [m for m, n in knn if m.distance < RATIO * n.distance]
        if len(good) < 6:
            return False
        ps = np.float32([kp[m.queryIdx].pt for m in good])
        pw = (np.float32([self.kp_pano[m.trainIdx].pt for m in good])
              + np.float32([self.minx, self.miny]))
        M, inl = cv2.estimateAffinePartial2D(
            ps, pw, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_THRESH,
            maxIters=3000, confidence=0.999)
        if M is None or inl is None or int(inl.sum()) < 6:
            return False
        scale = float(np.hypot(M[0, 0], M[1, 0]))
        if not np.isfinite(scale) or not 0.5 <= scale <= 2.0:
            return False
        self._scale_frame = scale
        if abs(scale - 1.0) > 0.02:
            # 画面被缩放过：把帧重采样成 1:1，之后跟踪逻辑统一
            M = M / scale
            M[0, 2], M[1, 2] = M[0, 2] / scale, M[1, 2] / scale
        self.M = M.astype(np.float64)
        self.relocations += 1
        self._lost = 0
        self.last_conf = min(1.0, int(inl.sum()) / max(12, len(good)))
        return True

    # ---- 稳态：多模板投票局部跟踪 ---------------------------------------
    def _pick_patches(self, shape):
        """在帧里挑若干静态地形块（避开 UI、避开全景透明区）。"""
        h, w = shape[:2]
        ui = self._ui_mask_cache
        cand = []
        for gy in range(3):
            for gx in range(6):
                bx = int((gx + 0.5) * w / 6 - PATCH_W / 2)
                by = int((gy + 0.5) * h / 3 - PATCH_H / 2)
                if bx < 0 or by < 0 or bx + PATCH_W > w or by + PATCH_H > h:
                    continue
                if ui[by:by + PATCH_H, bx:bx + PATCH_W].mean() < 200:
                    continue
                cand.append((bx, by, PATCH_W, PATCH_H))
        return cand[:12]

    def _track(self, frame_gray):
        """返回 (ok, mean_conf, votes)。每块模板只在上一帧附近搜。"""
        if self.M is None:
            return False, 0.0, 0
        tx, ty = self.M[0, 2], self.M[1, 2]       # world at screen(0,0)
        px0, py0 = tx - self.minx, ty - self.miny  # 全景图对应像素
        H, W = self.pano.shape[:2]
        votes = []

        pad = self._pad
        for bx, by, bw, bh in self._patches:
            tpl = frame_gray[by:by + bh, bx:bx + bw]
            # 该块在全景图中的预期位置
            sx = int(round(px0 + bx - pad))
            sy = int(round(py0 + by - pad))
            sw, sh = bw + 2 * pad, bh + 2 * pad
            if sx < 0 or sy < 0 or sx + sw > W or sy + sh > H:
                continue
            # 模板覆盖区必须是真实地形（不是透明/天空）
            vx, vy = int(round(px0 + bx)), int(round(py0 + by))
            if vx < 0 or vy < 0 or vx + bw > W or vy + bh > H:
                continue
            if self.valid[vy:vy + bh, vx:vx + bw].mean() < 180:
                continue
            roi = self.pano[sy:sy + sh, sx:sx + sw]
            res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            _, conf, _, loc = cv2.minMaxLoc(res)
            if conf < MIN_PATCH_CONF:
                continue
            ox = (sx + loc[0] - bx) - px0
            oy = (sy + loc[1] - by) - py0
            votes.append((ox, oy, conf))

        if not votes:
            return False, 0.0, 0
        arr = np.array(votes)
        mx, my = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
        agree = arr[(np.abs(arr[:, 0] - mx) <= 2) & (np.abs(arr[:, 1] - my) <= 2)]
        if len(agree) < MIN_AGREE:
            return False, float(agree[:, 2].mean()) if len(agree) else 0.0, len(agree)
        conf = float(agree[:, 2].mean())
        if conf < MIN_MEAN_CONF:
            return False, conf, len(agree)
        dx, dy = np.median(agree[:, 0]), np.median(agree[:, 1])
        self.M[0, 2] += dx
        self.M[1, 2] += dy
        return True, conf, len(agree)

    # ---- 对外主入口 -----------------------------------------------------
    def locate(self, frame, hint=None):
        """输入 BGR 帧，返回 dict(ok, conf, ms, mode, M, view)。

        hint: 小地图粗定位结果（含 camera_M）。冷启动或跟丢时优先用它 seed，
              跳过 ORB 全局搜索；None 则维持原来的 ORB 重定位逻辑。
        """
        t0 = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if abs(self._scale_frame - 1.0) > 0.02:
            gray = cv2.resize(gray, None, fx=self._scale_frame,
                              fy=self._scale_frame, interpolation=cv2.INTER_AREA)
        h, w = gray.shape[:2]
        self._ui = _ui_mask(gray.shape)
        self._ui_mask_cache = self._ui
        if self._patches is None or self._patch_shape != (w, h):
            self._patches = self._pick_patches(gray.shape)
            self._patch_shape = (w, h)

        mode = "track"
        ok = False
        if self.M is not None:
            ok, conf, votes = self._track(gray)
            self.last_conf = conf
            if ok:
                self._lost = 0
                self._pad = PAD           # 粗定位已收敛，收回小半径省 CPU
        if not ok:
            # 小地图初值优先：冷启动 / 跟丢都能一步给到 ±20px 内的 M
            hinted = False
            if hint is not None and hint.get("ok") and hint.get("camera_M"):
                if self.M is None or self._lost >= LOST_FRAMES:
                    hinted = self.seed(hint["camera_M"])
                    if hinted:
                        mode = "seed"
                        self._lost = 0
                        ok, conf, votes = self._track(gray)   # 大 PAD 一次收敛
                        self.last_conf = conf
                        if ok:
                            self._pad = PAD
            if not ok and not hinted:
                mode = "relocate"
                self._lost += 1
                if self.M is None or self._lost >= LOST_FRAMES:
                    ok = self._relocate(gray)
                    if ok:
                        self._lost = 0
                        self.last_conf = max(self.last_conf, 0.5)

        self.frames += 1
        self.last_ms = (time.perf_counter() - t0) * 1000
        return {
            "ok": self.M is not None,
            "locked": ok,
            "conf": round(self.last_conf, 3),
            "ms": round(self.last_ms, 2),
            "mode": mode,
            "M": None if self.M is None else np.round(self.M, 3).tolist(),
            "view": self.view_rect(w, h),
            "relocations": self.relocations,
            "seeds": self.seeds,
        }
