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

from .mapdata import MapData, fullmap_path

# ---- 参数 ---------------------------------------------------------------
ORB_FEATURES = 2600
ORB_FAST = 20
RATIO = 0.75
RANSAC_THRESH = 4.0
RELOCATE_MAX_ANGLE_DEG = 2.0

PATCH_W, PATCH_H = 160, 100       # 单块模板尺寸（帧像素）
PAD = 32                          # 局部搜索半径
MIN_PATCH_CONF = 0.42             # 单块置信低于此不投票
MIN_PATCH_VALID = 80              # 有效地形掩膜阈值
MIN_AGREE = 3                     # 至少几块一致才接受
MIN_AGREE_ACQUIRE = 2             # 粗定位 seed 冷启动允许 2 块一致
MIN_MEAN_CONF = 0.45              # 有效票平均置信下限
MIN_MEAN_CONF_ACQUIRE = 0.62      # 冷启动 2 块一致时要求更高置信
MINI_HINT_CONF = 0.60            # 小地图置信高于此时，可直接采信其 camera_M
SEED_PAD_RETRY = 192             # seed 首次跟踪失败后的大半径重试
LOST_FRAMES = 3                   # 连续几帧不达标才判跟丢（避免抖动就重定位）
RELOCATE_EVERY = 3               # 有小地图 hint 时每 N 帧一次 ORB 全局重定位
RELOCATE_EVERY_NOMINI = 12       # 没有小地图 hint 时降到每 12 帧一次（30Hz 下约 2.5Hz）
RELOCATE_HOLD = 30               # ORB 成功后暂时不回退到小地图 seed，避免立刻冲掉正确 M
MAX_JUMP = 260                    # 单帧相机位移超过此值视为瞬移/传送，直接重定位
# 动态内容闸门：画面里的其他玩家/NPC/特效会污染模板匹配。与上一帧相比
# 内容明显变化的块直接跳过，不参与投票。
DYNAMIC_DIFF_MAX = 14.0
MIN_PATCH_TERRAIN = 60         # 单块地形有效占比下限，天空/背景块不参与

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
    cached = _UI_MASK_CACHE.get(shape)
    if cached is not None:
        return cached
    m = np.full((h, w), 255, np.uint8)
    for x0, y0, x1, y1 in UI_BLOCKS:
        m[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    m = cv2.erode(m, np.ones((9, 9), np.uint8))
    _UI_MASK_CACHE[shape] = m
    return m


_UI_MASK_CACHE = {}


def load_fullmap(directory):
    """Load panorama gray + valid mask from the current map resource layout.

    New maps store the terrain mask in fullmap.png alpha. Legacy maps may still
    carry valid_mask.png; it is read only when present, so missing legacy files
    no longer produce OpenCV warnings.
    """
    full = fullmap_path(directory)
    pano = None
    valid = None
    if full.is_file():
        rgba = cv2.imread(str(full), cv2.IMREAD_UNCHANGED)
        if rgba is not None and rgba.ndim == 3 and rgba.shape[2] == 4:
            bgr = rgba[:, :, :3].astype(np.float32)
            alpha = rgba[:, :, 3].astype(np.float32) / 255.0
            white = np.full_like(bgr, 255.0)
            comp = (bgr * alpha[:, :, None]
                    + white * (1.0 - alpha[:, :, None])).astype(np.uint8)
            pano = cv2.cvtColor(comp, cv2.COLOR_BGR2GRAY)
            valid = rgba[:, :, 3]
    if pano is None:
        pano_path = directory / "panorama.jpg"
        if pano_path.is_file():
            pano = cv2.imread(str(pano_path), cv2.IMREAD_GRAYSCALE)
        if pano is None and full.is_file():
            pano = cv2.imread(str(full), cv2.IMREAD_GRAYSCALE)
        valid_path = directory / "valid_mask.png"
        valid = (cv2.imread(str(valid_path), cv2.IMREAD_GRAYSCALE)
                 if valid_path.is_file() else None)
        if valid is None and pano is not None:
            valid = np.where(pano > 8, 255, 0).astype(np.uint8)
    return pano, valid


class Locator:
    """输入 BGR 帧，输出 screen->world 仿射变换与置信度。

    变换语义：world_xy = M @ [screen_x, screen_y, 1]（M 是 2x3）。
    scale=1 时就是纯平移：world = screen + (tx, ty)。
    """

    def __init__(self, map_id=102000000, quiet=False):
        self.md = MapData(map_id)
        pano, valid = load_fullmap(self.md.dir)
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
        self._terrain = self.valid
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
        self._prev_gray = None        # 上一帧灰度图，用于动态块检测
        self._valid_view = None       # 当前帧对应的全景地形遮罩
        self._valid_view_key = None   # 遮罩视窗缓存键
        self._relocate_hold = 0       # ORB 成功后的保持帧数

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

    def _build_terrain_mask(self):
        """全景遮罩层：只保留地形/静态物件，天空与背景直接排除。"""
        return self.valid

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
        mask = self._ui
        if self._valid_view is not None:
            mask = cv2.bitwise_and(mask, self._valid_view)
        kp, des = self.orb.detectAndCompute(frame_gray, mask)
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
        angle = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
        if not np.isfinite(angle) or abs(angle) > RELOCATE_MAX_ANGLE_DEG:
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
            if self._prev_gray is not None \
                    and self._prev_gray.shape == frame_gray.shape:
                prev_tpl = self._prev_gray[by:by + bh, bx:bx + bw]
                if float(np.mean(cv2.absdiff(tpl, prev_tpl))) > DYNAMIC_DIFF_MAX:
                    continue
            if self._valid_view is not None \
                    and float(self._valid_view[by:by + bh, bx:bx + bw].mean()) \
                    < MIN_PATCH_TERRAIN:
                continue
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
            if self.valid[vy:vy + bh, vx:vx + bw].mean() < MIN_PATCH_VALID:
                continue
            if self._terrain is not None \
                    and float(self._terrain[vy:vy + bh, vx:vx + bw].mean()) \
                    < MIN_PATCH_TERRAIN:
                continue
            roi = self.pano[sy:sy + sh, sx:sx + sw]
            patch_valid = self.valid[vy:vy + bh, vx:vx + bw]
            if float(patch_valid.mean()) < MIN_PATCH_TERRAIN:
                continue
            res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            _, conf, _, loc = cv2.minMaxLoc(res)
            if conf < MIN_PATCH_CONF:
                continue
            ox = (sx + loc[0] - bx) - px0
            oy = (sy + loc[1] - by) - py0
            votes.append((ox, oy, conf))
            # 提前退出：已有足够多块在 ±2px 内一致且置信足够时，不用把
            # 12 块模板跑满（稳态 30ms -> ~10ms）。条件比最终聚合更严格，
            # 只在跟踪良好的稳态触发，不影响跟丢/重定位路径。
            if len(votes) >= MIN_AGREE:
                recent = np.array(votes[-MIN_AGREE:])
                if (float(np.ptp(recent[:, 0])) <= 2
                        and float(np.ptp(recent[:, 1])) <= 2
                        and float(recent[:, 2].mean()) >= MIN_MEAN_CONF + 0.10):
                    dx, dy = np.median(recent[:, 0]), np.median(recent[:, 1])
                    # 重复贴图（石墙）会把前 3 块锁到错误的重复纹理簇上，
                    # 造成「track 失败 -> ORB 重定位」每 3 帧一次的循环。
                    # 只有位移在正常帧间移动范围内（相机没跳簇）才提前退出；
                    # 超过说明可能锁到另一簇，回退到全票数中位数聚合。
                    if abs(dx) <= 24 and abs(dy) <= 24:
                        self.M[0, 2] += dx
                        self.M[1, 2] += dy
                        return True, float(recent[:, 2].mean()), len(votes)

        if not votes:
            return False, 0.0, 0
        arr = np.array(votes)
        mx, my = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
        agree = arr[(np.abs(arr[:, 0] - mx) <= 2) & (np.abs(arr[:, 1] - my) <= 2)]
        # 稳态维持 3 块一致；黑屏/换图后的 seed 冷启动误差比稳态大，
        # 允许 2 个高置信块先建立锁定，随后下一帧再用稳态阈值收敛。
        acquire = pad > PAD
        min_agree = MIN_AGREE_ACQUIRE if acquire else MIN_AGREE
        min_mean = MIN_MEAN_CONF_ACQUIRE if acquire else MIN_MEAN_CONF
        if len(agree) < min_agree:
            return False, float(agree[:, 2].mean()) if len(agree) else 0.0, len(agree)
        conf = float(agree[:, 2].mean())
        if conf < min_mean:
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
        if self._relocate_hold > 0:
            self._relocate_hold -= 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if abs(self._scale_frame - 1.0) > 0.02:
            gray = cv2.resize(gray, None, fx=self._scale_frame,
                              fy=self._scale_frame, interpolation=cv2.INTER_AREA)
        h, w = gray.shape[:2]
        self._ui = _ui_mask(gray.shape)
        self._ui_mask_cache = self._ui
        anchor_M = self.M
        if anchor_M is None and hint is not None and hint.get("camera_M"):
            anchor_M = np.array(hint["camera_M"], float).reshape(2, 3)
        if anchor_M is not None:
            tx, ty = anchor_M[0, 2], anchor_M[1, 2]
            pano_xy = (tx - self.minx, ty - self.miny)
            key = (round(pano_xy[0]), round(pano_xy[1]), w, h)
            if key != self._valid_view_key or self._valid_view is None:
                A = np.array([[1.0, 0.0, pano_xy[0]],
                              [0.0, 1.0, pano_xy[1]]], np.float64)
                A_inv = cv2.invertAffineTransform(A.astype(np.float32))
                self._valid_view = cv2.warpAffine(
                    self.valid, A_inv, (w, h), flags=cv2.INTER_NEAREST,
                    borderValue=0)
                self._valid_view_key = key
        else:
            self._valid_view = None
            self._valid_view_key = None
        self._prev_gray = gray
        if self._patches is None or self._patch_shape != (w, h):
            self._patches = self._pick_patches(gray.shape)
            self._patch_shape = (w, h)

        mode = "track"
        ok = False
        forced = bool(hint and hint.get("ok") and hint.get("force_reseed")
                      and hint.get("camera_M"))
        if forced:
            # 传送/大跳变：旧相机不可信，直接用小地图黄点坐标重置 seed，
            # 不允许旧位置的局部匹配"继续成功"。
            self.seed(hint["camera_M"], pad=SEED_PAD_RETRY)
            mode = "seed"
            ok, conf, votes = self._track(gray)
            self.last_conf = conf
            if ok:
                self._pad = PAD
                self._relocate_hold = 0
        elif self.M is not None:
            ok, conf, votes = self._track(gray)
            self.last_conf = conf
            if ok:
                self._lost = 0
                self._pad = PAD           # 粗定位已收敛，收回小半径省 CPU
                self._relocate_hold = 0
        if not ok:
            hinted = False
            self._lost += 1
            interval = RELOCATE_EVERY if (hint is not None and hint.get("ok")) else RELOCATE_EVERY_NOMINI
            due = ((self._lost - LOST_FRAMES) % interval == 0)
            if self.M is None or (self._lost >= LOST_FRAMES and due):
                if self._relocate(gray):
                    ok = True
                    self._lost = 0
                    self.last_conf = max(self.last_conf, 0.5)
                    mode = "relocate"
                    hinted = True
                    self._relocate_hold = RELOCATE_HOLD
            if hint is not None and hint.get("ok") and hint.get("camera_M") \
                    and self._relocate_hold == 0:
                if self.M is None or self._lost >= LOST_FRAMES:
                    hinted = self.seed(hint["camera_M"])
                    if hinted:
                        mode = "seed"
                        self._lost = 0
                        ok, conf, votes = self._track(gray)   # 大 PAD 一次收敛
                        self.last_conf = conf
                        if not ok:
                            # 锚点换了来源后系统性偏差可能超出默认 pad：
                            # 大半径再试一次，收敛后 M 是像素级真值。
                            self.seed(hint["camera_M"], pad=SEED_PAD_RETRY)
                            ok, conf, votes = self._track(gray)
                            self.last_conf = conf
                        if ok:
                            self._pad = PAD
                            mode = "track"
                if not ok and float(hint.get("conf") or 0.0) >= MINI_HINT_CONF:
                    # 地图边缘/低有效地形处 patch 投票永远凑不齐，ORB 又容易
                    # 在重复天空里误匹配（实测每 3 帧一次 30~135ms 重定位循环）。
                    # 小地图窗口是 1:1 像素匹配且每帧独立算的，置信高时直接
                    # 采信它的 camera_M，跳过 ORB，把 M 误差压在小地图量化内。
                    self.M = np.array(hint["camera_M"], float).reshape(2, 3)
                    self.last_conf = max(self.last_conf, MINI_HINT_CONF)
                    mode = "seed"
                    hinted = True
            if not ok and not hinted:
                mode = "relocate"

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
            "lost": self._lost,
        }
