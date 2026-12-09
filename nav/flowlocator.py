# -*- coding: utf-8 -*-
# 小地图粗定位 + 稀疏光流相机跟踪 + 低频大地图锚点校验。
# 目标是避免固定 12 块模板每帧投票时，被少量错误纹理带偏相机 M。
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from .locator import _ui_mask
from .mapdata import MapData, fullmap_path


MAX_FEATURES = 160
FEATURE_QUALITY = 0.08
FEATURE_DISTANCE = 12.0
LK_WIN_SIZE = (31, 31)
LK_MAX_LEVEL = 4
LK_ERR_MAX = 24.0
LK_FB_ERR_MAX = 3.0
RESIDUAL_MAX = 8.0
MIN_TRACKED = 10
MIN_TRACK_RATIO = 0.08
VERIFY_EVERY = 12
VERIFY_PAD = 12
VERIFY_PATCH_CONF = 0.62
MIN_VERIFY_VOTES = 3
HINT_RESEED_DIST = 180.0
HINT_VERIFY_DIST = 64.0


class FlowLocator:
    """输入 BGR 帧，输出与 Locator 相同形状的 screen->world 相机结果。"""

    def __init__(self, map_id=102000000, quiet=False):
        self.md = MapData(map_id)
        pano_path = self.md.dir / "panorama.jpg"
        if not pano_path.is_file():
            pano_path = fullmap_path(self.md.dir)
        self.pano = cv2.imread(str(pano_path), cv2.IMREAD_GRAYSCALE)
        valid_path = self.md.dir / "valid_mask.png"
        self.valid = cv2.imread(str(valid_path), cv2.IMREAD_GRAYSCALE)
        if self.valid is None and self.pano is not None:
            self.valid = np.where(self.pano > 8, 255, 0).astype(np.uint8)
        if self.pano is None or self.valid is None:
            raise FileNotFoundError(f"缺少全景图数据：{self.md.dir}")
        self.minx, self.miny = self.md.minx, self.md.miny
        self.M = None
        self._prev_gray = None
        self._pts = None
        self._world = None
        self._patch_shape = None
        self._patch_grid = None
        self._verify_age = VERIFY_EVERY
        self._lost = 0
        self.frames = 0
        self.relocations = 0
        self.seeds = 0
        self.last_ms = 0.0
        self.last_conf = 0.0
        if not quiet:
            print(f"[nav] FlowLocator 全景图 {self.pano.shape[1]}x{self.pano.shape[0]}")

    def seed(self, M, pad=None):
        if M is None:
            return False
        self.M = np.asarray(M, dtype=np.float64).reshape(2, 3)
        self._prev_gray = None
        self._pts = None
        self._world = None
        self._lost = 0
        self._verify_age = VERIFY_EVERY
        self.seeds += 1
        return True

    def to_world(self, sx, sy):
        if self.M is None:
            return None
        ax, ay = np.asarray(sx, dtype=float), np.asarray(sy, dtype=float)
        return (self.M[0, 0] * ax + self.M[0, 1] * ay + self.M[0, 2],
                self.M[1, 0] * ax + self.M[1, 1] * ay + self.M[1, 2])

    def to_screen(self, wx, wy):
        if self.M is None:
            return None
        Minv = cv2.invertAffineTransform(self.M.astype(np.float64))
        return (Minv[0, 0] * wx + Minv[0, 1] * wy + Minv[0, 2],
                Minv[1, 0] * wx + Minv[1, 1] * wy + Minv[1, 2])

    def view_rect(self, w, h):
        if self.M is None:
            return None
        pts = np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float32)
        p = cv2.transform(pts[None, :, :], self.M.astype(np.float32))[0]
        return (float(p[:, 0].min()), float(p[:, 1].min()),
                float(p[:, 0].max()), float(p[:, 1].max()))

    def _detect(self, gray):
        """用当前 M 给新特征点赋世界坐标，只保留真实地形上的点。"""
        if self.M is None:
            return False
        mask = _ui_mask(gray.shape)
        p = cv2.goodFeaturesToTrack(
            gray, maxCorners=MAX_FEATURES, qualityLevel=FEATURE_QUALITY,
            minDistance=FEATURE_DISTANCE, blockSize=7, mask=mask)
        if p is None or len(p) < MIN_TRACKED:
            return False
        pts = p.reshape(-1, 2).astype(np.float64)
        tx, ty = self.M[0, 2], self.M[1, 2]
        world = np.column_stack((pts[:, 0] + tx, pts[:, 1] + ty))
        H, W = self.valid.shape[:2]
        xi = np.clip(np.round(world[:, 0] - self.minx).astype(int), 0, W - 1)
        yi = np.clip(np.round(world[:, 1] - self.miny).astype(int), 0, H - 1)
        keep = self.valid[yi, xi] > 128
        if int(keep.sum()) < MIN_TRACKED:
            return False
        self._pts = pts[keep].reshape(-1, 1, 2).astype(np.float32)
        self._world = world[keep]
        self._prev_gray = gray
        return True

    def _flow_track(self, gray):
        if self._prev_gray is None or self._pts is None:
            if not self._detect(gray):
                return False, 0.0
            return True, 0.55
        p1, st, err = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            gray,
            self._pts,
            None,
            winSize=LK_WIN_SIZE,
            maxLevel=LK_MAX_LEVEL,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if p1 is None or st is None:
            return False, 0.0
        ok = st.reshape(-1).astype(bool)
        p1_pts = p1.reshape(-1, 2).astype(np.float32)[ok]
        pts = p1_pts.astype(np.float64)
        world = self._world[ok]
        p0_orig = self._pts.reshape(-1, 2).astype(np.float32)[ok]
        if err is not None and len(err) == len(self._world):
            keep_err = err.reshape(-1) < LK_ERR_MAX
            pts = pts[keep_err[ok]]
            world = world[keep_err[ok]]
            p1_pts = p1_pts[keep_err[ok]]
            p0_orig = p0_orig[keep_err[ok]]
        # Forward-backward check：快速位移时 LK 最容易产生“看起来跟踪到了，
        # 但反向跟踪回不到原点”的假匹配。这里直接把这些点剔除，再用
        # 世界坐标残差做鲁棒中位数，防止几块前景把相机拉偏。
        if len(p1_pts) >= MIN_TRACKED:
            p0_back, st_back, err_back = cv2.calcOpticalFlowPyrLK(
                gray,
                self._prev_gray,
                p1_pts,
                None,
                winSize=LK_WIN_SIZE,
                maxLevel=LK_MAX_LEVEL,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
            )
            if p0_back is not None and st_back is not None:
                fb = np.linalg.norm(
                    p0_back.reshape(-1, 2) - p0_orig.reshape(-1, 2), axis=1
                )
                fb_ok = st_back.reshape(-1).astype(bool) & (fb <= LK_FB_ERR_MAX)
                if err_back is not None and len(err_back) == len(fb):
                    fb_ok &= err_back.reshape(-1) < LK_ERR_MAX
                pts = pts[fb_ok]
                world = world[fb_ok]
        if len(pts) < MIN_TRACKED or len(pts) < len(self._world) * MIN_TRACK_RATIO:
            return False, 0.0
        tx = float(np.median(world[:, 0] - pts[:, 0]))
        ty = float(np.median(world[:, 1] - pts[:, 1]))
        residual = np.hypot(world[:, 0] - pts[:, 0] - tx,
                            world[:, 1] - pts[:, 1] - ty)
        inl = residual <= RESIDUAL_MAX
        if int(inl.sum()) < MIN_TRACKED:
            return False, 0.0
        self.M = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], np.float64)
        conf = min(1.0, float(inl.sum()) / 24.0)
        self._pts = pts[inl].reshape(-1, 1, 2).astype(np.float32)
        self._world = world[inl]
        self._prev_gray = gray
        return True, conf

    def _verify(self, gray):
        """低频用少量高置信块做绝对位置校验，防止光流慢慢漂移。"""
        h, w = gray.shape[:2]
        H, W = self.pano.shape[:2]
        tx, ty = self.M[0, 2], self.M[1, 2]
        px0, py0 = tx - self.minx, ty - self.miny
        if self._patch_grid is None or self._patch_shape != (w, h):
            grid = []
            for gy in (0.24, 0.55, 0.82):
                for gx in (0.24, 0.50, 0.76):
                    pw, ph = 140, 92
                    bx = int(gx * w - pw / 2)
                    by = int(gy * h - ph / 2)
                    if bx < 0 or by < 0 or bx + pw > w or by + ph > h:
                        continue
                    if _ui_mask(gray.shape)[by:by + ph, bx:bx + pw].mean() < 220:
                        continue
                    grid.append((bx, by, pw, ph))
            self._patch_grid = grid[:6]
            self._patch_shape = (w, h)
        votes = []
        for bx, by, bw, bh in self._patch_grid:
            tpl = gray[by:by + bh, bx:bx + bw]
            vx = int(round(px0 + bx))
            vy = int(round(py0 + by))
            if vx < 0 or vy < 0 or vx + bw > W or vy + bh > H:
                continue
            if self.valid[vy:vy + bh, vx:vx + bw].mean() < 180:
                continue
            sx = max(0, vx - VERIFY_PAD)
            sy = max(0, vy - VERIFY_PAD)
            sw = min(W, vx + bw + VERIFY_PAD) - sx
            sh = min(H, vy + bh + VERIFY_PAD) - sy
            if sw < bw or sh < bh:
                continue
            roi = self.pano[sy : sy + sh, sx : sx + sw]
            res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            _, conf, _, loc = cv2.minMaxLoc(res)
            if conf < VERIFY_PATCH_CONF:
                continue
            ox = (sx + loc[0] - bx) - px0
            oy = (sy + loc[1] - by) - py0
            votes.append((ox, oy, conf))
        if len(votes) < MIN_VERIFY_VOTES:
            return False
        arr = np.asarray(votes)
        mx, my = np.median(arr[:, 0]), np.median(arr[:, 1])
        agree = arr[(np.abs(arr[:, 0] - mx) <= 2) & (np.abs(arr[:, 1] - my) <= 2)]
        if len(agree) < MIN_VERIFY_VOTES or float(agree[:, 2].mean()) < 0.68:
            return False
        dx = float(np.median(agree[:, 0]))
        dy = float(np.median(agree[:, 1]))
        self.M[0, 2] += dx
        self.M[1, 2] += dy
        if self._world is not None:
            self._world += [dx, dy]
        return True

    def locate(self, frame, hint=None):
        t0 = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        hint_m = (hint or {}).get("camera_M")
        hint_ok = bool(hint and hint.get("ok") and hint_m is not None)
        forced = bool(hint_ok and hint.get("force_reseed"))

        if forced or self.M is None:
            self.seed(hint_m if hint_ok else None)
            if self.M is None:
                self._lost += 1
                self.last_ms = (time.perf_counter() - t0) * 1000
                return {"ok": False, "locked": False, "conf": 0.0,
                        "ms": round(self.last_ms, 2), "mode": "lost", "M": None,
                        "view": None, "relocations": self.relocations,
                        "seeds": self.seeds, "lost": self._lost}
            self._detect(gray)
            mode = "seed"
            ok = True
            conf = 0.55
        else:
            if hint_ok and self.M is not None:
                d = math.hypot(
                    float(hint_m[0][2]) - self.M[0, 2],
                    float(hint_m[1][2]) - self.M[1, 2])
                if d > HINT_RESEED_DIST:
                    self.seed(hint_m)
                    self._detect(gray)
                    mode = "seed"
                    ok = True
                    conf = 0.55
                else:
                    ok, conf = self._flow_track(gray)
                    mode = "flow" if ok else "lost"
            else:
                ok, conf = self._flow_track(gray)
                mode = "flow" if ok else "lost"

        if ok and mode == "flow":
            self._verify_age += 1
            if hint_ok:
                d = math.hypot(
                    float(hint_m[0][2]) - self.M[0, 2],
                    float(hint_m[1][2]) - self.M[1, 2])
                if d > HINT_VERIFY_DIST:
                    if self._verify(gray):
                        self._verify_age = 0
                        conf = max(conf, 0.8)
                    else:
                        self.seed(hint_m)
                        self._detect(gray)
                        mode = "seed"
                        conf = 0.55
            if self._verify_age >= VERIFY_EVERY and self._verify(gray):
                self._verify_age = 0
                conf = max(conf, 0.8)
        elif not ok:
            self._lost += 1
            if hint_ok and float(hint.get("conf") or 0.0) >= 0.60:
                self.seed(hint_m)
                self._detect(gray)
                mode = "seed"
                ok = True
                conf = 0.55

        self.frames += 1
        self.last_ms = (time.perf_counter() - t0) * 1000
        self.last_conf = conf
        return {"ok": bool(self.M is not None), "locked": bool(ok),
                "conf": round(conf, 3), "ms": round(self.last_ms, 2),
                "mode": mode,
                "M": None if self.M is None else np.round(self.M, 3).tolist(),
                "view": self.view_rect(w, h),
                "relocations": self.relocations, "seeds": self.seeds,
                "lost": self._lost}
