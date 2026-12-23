# -*- coding: utf-8 -*-
"""小地图粗定位 -> 全景图局部精确配准。

游戏画面是全景图在 1:1 像素尺度上的纯平移裁剪。小地图已经给出玩家在世界
坐标中的粗位置，因此精定位不再做全局搜索：只在预测相机位置附近，用固定
地形区域的边缘图做局部模板匹配，直接求当前帧在全景图中的绝对位置。

每帧结果互相独立，不累积位移，因此不会因跟踪状态产生漂移。
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .mapdata import MapData, fullmap_path


# 16 个候选区域覆盖地图画面的大部分可见地形，同时避开左上小地图、底部
# HUD、右上公告和正中人物区域。按边缘密度排序后，取用户设置的前 N 块。
_PATCH_COLUMNS = (0.20, 0.36, 0.58, 0.76)
_PATCH_ROWS = (0.09, 0.23, 0.37, 0.51)
_PATCH_WIDTH = 0.14
_PATCH_HEIGHT = 0.12
PATCH_RECTS = tuple(
    (x0, y0, x0 + _PATCH_WIDTH, y0 + _PATCH_HEIGHT)
    for y0 in _PATCH_ROWS
    for x0 in _PATCH_COLUMNS
)
PATCH_COUNTS = (4, 6, 8, 10, 12, 16)
DEFAULT_PATCH_COUNT = 4
SEARCH_RADIUS_RATIO = 0.12       # 1366 宽下约 ±164px，覆盖小地图像素量化
MIN_EDGE_DENSITY = 0.015         # 避免拿天空/纯色块做模板
MIN_PATCH_CONF = 0.30            # 单块局部匹配的最低相关度
MIN_AGREE_CONF = 0.42            # 两块结果确认时的平均相关度
MIN_AGREE = 2
AGREE_TOL = 8.0                  # 多块模板允许的像素差
SINGLE_FALLBACK_CONF = 0.58      # 地图边缘只剩一块有效地形模板时的兜底


def normalize_patch_count(value):
    """把配置值归一到界面提供的精度档位。"""
    try:
        number = int(round(float(value)))
    except (TypeError, ValueError):
        return DEFAULT_PATCH_COUNT
    return min(PATCH_COUNTS, key=lambda count: abs(count - number))


def load_fullmap(directory):
    """读取全景灰度和有效区域；兼容 RGBA 新布局与旧资源。"""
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
    """基于小地图 hint 的全景图局部绝对配准。"""

    def __init__(self, map_id=102000000, quiet=False, patch_count=4):
        self.md = MapData(map_id)
        pano, valid = load_fullmap(self.md.dir)
        if pano is None or valid is None:
            raise FileNotFoundError(f"缺少全景图数据：{self.md.dir}")
        self.pano = pano
        self.valid = valid
        self.pano_edge = cv2.Canny(pano, 50, 130)
        self.minx, self.miny = self.md.minx, self.md.miny
        self.M = None
        self.patch_count = normalize_patch_count(patch_count)
        self.frames = 0
        self.last_conf = 0.0
        self.last_ms = 0.0
        self.last_patch_boxes = []
        if not quiet:
            print(f"[nav] 全景局部配准 {self.pano.shape[1]}x{self.pano.shape[0]}")

    def set_patch_count(self, value):
        self.patch_count = normalize_patch_count(value)
        return self.patch_count

    @staticmethod
    def _subpixel(response, loc):
        x, y = int(loc[0]), int(loc[1])
        dx = dy = 0.0
        if 0 < x < response.shape[1] - 1:
            left, center, right = (float(response[y, x - 1]),
                                   float(response[y, x]),
                                   float(response[y, x + 1]))
            denominator = left - 2.0 * center + right
            if denominator < -1e-6:
                dx = 0.5 * (left - right) / denominator
        if 0 < y < response.shape[0] - 1:
            up, center, down = (float(response[y - 1, x]),
                                float(response[y, x]),
                                float(response[y + 1, x]))
            denominator = up - 2.0 * center + down
            if denominator < -1e-6:
                dy = 0.5 * (up - down) / denominator
        return x + dx, y + dy

    def _patch_rects(self, shape):
        h, w = shape[:2]
        rects = []
        for x0, y0, x1, y1 in PATCH_RECTS:
            left, top = int(round(x0 * w)), int(round(y0 * h))
            right, bottom = int(round(x1 * w)), int(round(y1 * h))
            if right - left >= 80 and bottom - top >= 60:
                rects.append((left, top, right - left, bottom - top))
        return rects

    def locate(self, frame, hint=None):
        """返回 screen->world 的纯平移矩阵与置信度。

        hint 提供小地图粗相机位置；小地图短暂不可用时只沿用上一帧绝对结果
        作为搜索中心，本帧仍会重新做全景配准，不做任何帧间位移累加。
        """
        t0 = time.perf_counter()
        self.last_patch_boxes = []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edge = cv2.Canny(gray, 50, 130)
        h, w = gray.shape[:2]
        margin = max(64, int(round(w * SEARCH_RADIUS_RATIO)))

        predicted = None
        hint_m = (hint or {}).get("camera_M") if hint and hint.get("ok") else None
        if hint_m is not None:
            predicted = (float(hint_m[0][2]), float(hint_m[1][2]))
        elif self.M is not None:
            predicted = (float(self.M[0, 2]), float(self.M[1, 2]))

        if predicted is None:
            self._finish_failure(t0)
            return self._result(False, 0.0, "lost", None)

        predicted_px = (predicted[0] - self.minx, predicted[1] - self.miny)
        H, W = self.pano_edge.shape[:2]
        candidates = []
        ranked = []
        for rect in self._patch_rects(gray.shape):
            bx, by, bw, bh = rect
            template = edge[by:by + bh, bx:bx + bw]
            density = float(np.count_nonzero(template)) / max(1, bw * bh)
            if density < MIN_EDGE_DENSITY:
                continue
            ranked.append((density, rect))
        # 优先使用纹理最丰富的独立区域。精度档位决定本帧实际使用多少块；
        # 高精度档要求更多块在同一个位置达成一致，降低偶发串位概率。
        ranked.sort(key=lambda item: item[0], reverse=True)
        selected = ranked[:self.patch_count]
        patch_boxes = []
        for index, (density, (bx, by, bw, bh)) in enumerate(selected):
            patch_boxes.append({
                "id": index + 1,
                "rect": [bx, by, bw, bh],
                "density": round(density, 3),
                "conf": 0.0,
                "used": False,
            })
            template = edge[by:by + bh, bx:bx + bw]
            expected_x = int(round(predicted_px[0] + bx))
            expected_y = int(round(predicted_px[1] + by))
            sx = max(0, expected_x - margin)
            sy = max(0, expected_y - margin)
            ex = min(W, expected_x + bw + margin)
            ey = min(H, expected_y + bh + margin)
            if ex - sx < bw or ey - sy < bh:
                continue
            roi = self.pano_edge[sy:ey, sx:ex]
            response = cv2.matchTemplate(
                roi, template, cv2.TM_CCOEFF_NORMED)
            _, conf, _, loc = cv2.minMaxLoc(response)
            if conf < MIN_PATCH_CONF:
                continue
            patch_boxes[index]["conf"] = round(float(conf), 3)
            dx, dy = self._subpixel(response, loc)
            pano_x = sx + dx - bx
            pano_y = sy + dy - by
            candidates.append((
                pano_x + self.minx, pano_y + self.miny,
                float(conf), (bx, by, bw, bh), density, index,
            ))

        self.last_patch_boxes = patch_boxes

        cluster = []
        if candidates:
            for seed in candidates:
                group = [candidate for candidate in candidates
                         if abs(candidate[0] - seed[0]) <= AGREE_TOL
                         and abs(candidate[1] - seed[1]) <= AGREE_TOL]
                if len(group) > len(cluster):
                    cluster = group

        accepted = False
        required = max(MIN_AGREE, (self.patch_count + 1) // 2)
        if len(cluster) >= MIN_AGREE:
            accepted = (
                len(cluster) >= required
                and sum(c[2] for c in cluster) / len(cluster) >= MIN_AGREE_CONF
            )
        elif len(candidates) == 1 and self.patch_count == DEFAULT_PATCH_COUNT:
            accepted = cluster[0][2] >= SINGLE_FALLBACK_CONF

        for candidate in cluster:
            patch_boxes[candidate[5]]["used"] = True

        if not accepted:
            self._finish_failure(t0)
            return self._result(False, 0.0, "lost", None)

        weights = np.array([c[2] for c in cluster], dtype=float)
        tx = float(np.average([c[0] for c in cluster], weights=weights))
        ty = float(np.average([c[1] for c in cluster], weights=weights))
        conf = float(weights.mean())
        self.M = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=float)
        self.last_conf = conf
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        self.frames += 1
        return self._result(True, conf, "panorama", self.M,
                            shape=gray.shape, matches=len(cluster),
                            required=required)

    def _finish_failure(self, t0):
        self.M = None
        self.last_conf = 0.0
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        self.frames += 1

    def _result(self, ok, conf, mode, matrix, shape=None, matches=0,
                required=0):
        view = (None if matrix is None or shape is None
                else self.view_rect(shape[1], shape[0]))
        return {
            "ok": bool(ok),
            "locked": bool(ok),
            "conf": round(float(conf), 3),
            "ms": round(self.last_ms, 2),
            "mode": mode,
            "M": None if matrix is None else np.round(matrix, 3).tolist(),
            "view": view,
            "matches": int(matches),
            "required": int(required),
            "patches": int(getattr(self, "patch_count", DEFAULT_PATCH_COUNT)),
            "patch_boxes": [dict(box) for box in self.last_patch_boxes],
            "lost": 0 if ok else 1,
        }

    def to_world(self, sx, sy):
        if self.M is None:
            return None
        x, y = np.asarray(sx, dtype=float), np.asarray(sy, dtype=float)
        return (self.M[0, 0] * x + self.M[0, 1] * y + self.M[0, 2],
                self.M[1, 0] * x + self.M[1, 1] * y + self.M[1, 2])

    def to_screen(self, wx, wy):
        if self.M is None:
            return None
        inverse = cv2.invertAffineTransform(self.M.astype(np.float64))
        return (inverse[0, 0] * wx + inverse[0, 1] * wy + inverse[0, 2],
                inverse[1, 0] * wx + inverse[1, 1] * wy + inverse[1, 2])

    def view_rect(self, w, h):
        if self.M is None:
            return None
        points = np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float32)
        transformed = cv2.transform(
            points[None, :, :], self.M.astype(np.float32))[0]
        return (float(transformed[:, 0].min()),
                float(transformed[:, 1].min()),
                float(transformed[:, 0].max()),
                float(transformed[:, 1].max()))
