# -*- coding: utf-8 -*-
"""小地图粗定位：从 HUD 左上角的小地图，算出玩家在世界坐标里的位置。

原理（实测选型，见 tools/nav_bench.md）：
  1. 游戏 HUD 的小地图，是 WZ miniMap canvas（211x196）的一个「滚动窗口」，
     窗口尺寸 208x110，位置随玩家移动并会被地图边界钳制。
  2. 把这块窗口当模板，在完整 canvas 上做 matchTemplate -> 窗口偏移 (ox,oy)。
     这是纯 1:1 像素比对。
  3. 在窗口里找玩家黄点（唯一的高亮黄圆点）-> (u,v)。
  4. canvas 绝对像素 = (ox+u, oy+v)，再按 minimap.json 的线性换算成世界坐标：
         world = canvas_px * scale - (cx, cy)
     实测与标注真值约差 3px（1/5 个小地图像素）。
  5. 由「玩家大致在画面中心」反推出相机搜索中心，交给 Locator 做局部绝对配准。

HUD 小地图内容区由刷新按钮自动识别并保存；没有识别结果时不做定位。
"""
from __future__ import annotations

import itertools
import math
import os
import time
import cv2
import numpy as np

DOT_DEBUG = os.environ.get("TIMESAVER_DOT_DEBUG", "").lower() in {"1", "true", "yes", "on"}

from .minidata import load_minimap, load_minimap_meta, minimap_dir  # noqa: E402
# 窗口偏移先验搜索半径（canvas px）。窗口移动速度 = 人物速度/小地图缩放，
# 24px 半径 ≈ 384 世界像素/帧，正常移动/跳跃足够；超出就退回全图搜。
MINI_PRIOR_PAD = 24
# 小地图框自动对齐：从种子位置向外扩散，优先找到连续白边外框。
HUD_WHITE_THR = 210
HUD_TEXTURE_QUIET_VAR = 20.0
HUD_TEXTURE_QUIET_RUN = 4
HUD_REF_BOX = (9, 104, 217, 214)
HUD_REF_SIZE = (HUD_REF_BOX[2] - HUD_REF_BOX[0],
                HUD_REF_BOX[3] - HUD_REF_BOX[1])
HUD_BORDER_SCAN_X = HUD_REF_SIZE[0] + 32
HUD_BORDER_SCAN_Y = HUD_REF_SIZE[1] + 32
HUD_POINT_SEED_SIZE = 8
# 小地图固定在游戏画面左上角。这个位置取自已验证的 1366x768 实机帧，
# 作为自动搜索种子；路由会在不同分辨率下按比例换算。
HUD_AUTO_SEED_FRAC = (100.0 / 1366.0, 110.0 / 768.0)


def hud_automatic_seed_box(frame):
    """返回左上角小地图的自动搜索种子框，不再依赖用户点选。"""
    if frame is None:
        return None
    try:
        height, width = frame.shape[:2]
    except (AttributeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    point = [
        int(round(width * HUD_AUTO_SEED_FRAC[0])),
        int(round(height * HUD_AUTO_SEED_FRAC[1])),
    ]
    return hud_seed_box_from_point(point, frame)


def hud_automatic_seed_point(frame):
    """返回自动种子框中心，用于状态和兼容旧的种子字段。"""
    box = hud_automatic_seed_box(frame)
    if box is None:
        return None
    return [int(round((box[0] + box[2]) / 2.0)),
            int(round((box[1] + box[3]) / 2.0))]


def refine_hud_box(frame, box, ref_size=HUD_REF_SIZE,
                   scan_x=HUD_BORDER_SCAN_X,
                   scan_y=HUD_BORDER_SCAN_Y):
    """从点选位置向四周扩散，找到小地图框或内容区。

    优先寻找经过点选位置的完整白色横线/竖线，得到后续裁剪的搜索框。
    没有白色边框时，改按内容纹理与均匀边框的分界裁切，避免把窗口标题栏
    或外框当成地图内容。
    """
    if frame is None or box is None:
        return None
    try:
        x0, y0, x1, y1 = [int(round(float(v))) for v in box]
    except (TypeError, ValueError):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    h, w = frame.shape[:2]
    cx = max(0, min(w - 1, (x0 + x1) // 2))
    cy = max(0, min(h - 1, (y0 + y1) // 2))
    lx, rx = max(0, cx - scan_x), min(w, cx + scan_x + 1)
    ty, by = max(0, cy - scan_y), min(h, cy + scan_y + 1)
    try:
        ref_w, ref_h = [float(v) for v in ref_size]
    except (TypeError, ValueError):
        ref_w, ref_h = HUD_REF_SIZE
    if ref_w <= 0 or ref_h <= 0:
        ref_w, ref_h = HUD_REF_SIZE

    def clip_box(left, top, right, bottom):
        left = max(0, min(int(left), w - 40))
        top = max(0, min(int(top), h - 30))
        right = min(w, max(int(right), left + 40))
        bottom = min(h, max(int(bottom), top + 30))
        return [left, top, right, bottom]

    white = ((frame[:, :, 0] > HUD_WHITE_THR)
             & (frame[:, :, 1] > HUD_WHITE_THR)
             & (frame[:, :, 2] > HUD_WHITE_THR)).astype(np.uint8)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bx0, bx1 = max(0, cx - 28), min(w, cx + 29)
    by0, by1 = max(0, cy - 24), min(h, cy + 25)

    pad_x = max(HUD_POINT_SEED_SIZE, int(ref_w * 0.12))
    pad_y = max(HUD_POINT_SEED_SIZE, int(ref_h * 0.24))
    min_w = max(40, int(ref_w * 0.45))
    min_h = max(30, int(ref_h * 0.45))

    def line_run(line, low, high, center, center_pad, min_len):
        """找一条经过点选位置的连续白线，返回它在整帧中的起止位置。"""
        values = line[low:high]
        runs = []
        cursor = 0
        while cursor < len(values):
            if not values[cursor]:
                cursor += 1
                continue
            start = cursor
            while cursor + 1 < len(values) and values[cursor + 1]:
                cursor += 1
            if cursor - start + 1 >= min_len:
                runs.append((start + low, cursor + low))
            cursor += 1
        best = None
        best_dist = None
        for start, end in runs:
            if start <= center <= end:
                dist = 0
            else:
                dist = min(abs(center - start), abs(center - end))
            if dist <= center_pad and (best_dist is None or dist < best_dist):
                best, best_dist = (start, end), dist
        return best

    def line_groups(coords, horizontal, low, high, center, center_pad, min_len):
        """从点选位置向外收集连续白线，按遇到的先后返回。"""
        groups = []
        for coord in coords:
            line = white[coord] if horizontal else white[:, coord]
            run = line_run(line, low, high, center, center_pad, min_len)
            if run is None:
                continue
            item = (coord, run[0], run[1])
            if groups and abs(coord - groups[-1][-1][0]) == 1:
                groups[-1].append(item)
            else:
                groups.append([item])
        return groups

    def outside_var(lo, hi, horizontal):
        """横线外侧仍有纹理时，说明这是地图内部的线，不是 HUD 白框。"""
        if horizontal:
            lo, hi = max(0, lo), min(h, hi)
            if hi <= lo:
                return 0.0
            return float(np.median(np.var(gray[lo:hi, bx0:bx1], axis=1)))
        lo, hi = max(0, lo), min(w, hi)
        if hi <= lo:
            return 0.0
        return float(np.median(np.var(gray[by0:by1, lo:hi], axis=0)))

    def first_edge(groups, direction):
        for group in groups:
            # 地图内部可能夹着整行白线；它下方仍有纹理时继续向外找。
            if direction == "bottom":
                outside = outside_var(group[-1][0] + 1,
                                      group[-1][0] + 13, True)
                if outside >= HUD_TEXTURE_QUIET_VAR:
                    continue
            # 从上/左向外扫时，先遇到的是靠内容一侧的白线；下/右同理。
            if direction in ("top", "left"):
                return group[0][0] + 1
            return group[0][0]
        return None

    top_groups = line_groups(range(cy - 1, ty - 1, -1), True,
                             lx, rx, cx, pad_x, min_w)
    bottom_groups = line_groups(range(cy + 1, by), True,
                                lx, rx, cx, pad_x, min_w)
    left_groups = line_groups(range(cx - 1, lx - 1, -1), False,
                              ty, by, cy, pad_y, min_h)
    right_groups = line_groups(range(cx + 1, rx), False,
                               ty, by, cy, pad_y, min_h)

    top = first_edge(top_groups, "top")
    bottom = first_edge(bottom_groups, "bottom")
    left = first_edge(left_groups, "left")
    right = first_edge(right_groups, "right")
    if None not in (top, bottom, left, right):
        box_w, box_h = right - left, bottom - top
        aspect = (box_w / float(box_h)) / (ref_w / ref_h)
        if (box_w >= 40 and box_h >= 30
                and 0.4 <= aspect <= 2.5):
            return clip_box(left, top, right, bottom)

    # 没有完整白边时，从小地图内容向外扩散，找均匀边框/纹理的分界。
    if bx1 - bx0 < 8 or by1 - by0 < 8:
        return None

    def first_quiet(values, sample):
        # 返回从点选位置向外遇到的第一段连续均匀像素；它紧贴内容区。
        streak = 0
        start = None
        for index in values:
            if float(sample(index)) >= HUD_TEXTURE_QUIET_VAR:
                streak, start = 0, None
                continue
            if start is None:
                start = index
            streak += 1
            if streak >= HUD_TEXTURE_QUIET_RUN:
                return start
        return None

    top = first_quiet(range(cy - 1, ty - 1, -1),
                      lambda y: gray[y, bx0:bx1].var())
    bottom = first_quiet(range(cy + 1, by),
                         lambda y: gray[y, bx0:bx1].var())
    left = first_quiet(range(cx - 1, lx - 1, -1),
                       lambda x: gray[by0:by1, x].var())
    right = first_quiet(range(cx + 1, rx),
                        lambda x: gray[by0:by1, x].var())
    if None in (top, bottom, left, right):
        return None
    left, top = left + 1, top
    right, bottom = right + 1, bottom + 1
    if right - left < 40 or bottom - top < 30:
        return None
    aspect = ((right - left) / float(bottom - top)) / (ref_w / ref_h)
    if aspect < 0.3 or aspect > 3.0:
        return None
    return clip_box(left, top, right, bottom)

    # 没有完整白边时，从小地图内容向外扩散，找均匀边框/纹理的分界。
    if bx1 - bx0 < 8 or by1 - by0 < 8:
        return None

    def first_quiet(values, sample):
        # 返回从点选位置向外遇到的第一段连续均匀像素；它紧贴内容区。
        streak = 0
        start = None
        for index in values:
            if float(sample(index)) >= HUD_TEXTURE_QUIET_VAR:
                streak, start = 0, None
                continue
            if start is None:
                start = index
            streak += 1
            if streak >= HUD_TEXTURE_QUIET_RUN:
                return start
        return None

    top = first_quiet(range(cy - 1, ty - 1, -1),
                      lambda y: gray[y, bx0:bx1].var())
    bottom = first_quiet(range(cy + 1, by),
                         lambda y: gray[y, bx0:bx1].var())
    left = first_quiet(range(cx - 1, lx - 1, -1),
                       lambda x: gray[by0:by1, x].var())
    right = first_quiet(range(cx + 1, rx),
                        lambda x: gray[by0:by1, x].var())
    if None in (top, bottom, left, right):
        return None
    left, top = left + 1, top
    right, bottom = right + 1, bottom + 1
    if right - left < 40 or bottom - top < 30:
        return None
    aspect = ((right - left) / float(bottom - top)) / (ref_w / ref_h)
    if aspect < 0.3 or aspect > 3.0:
        return None
    return clip_box(left, top, right, bottom)


HUD_CONTENT_WHITE_THR = 185
HUD_PADDING_VALUE = 170
HUD_PADDING_SATURATION = 85
HUD_PADDING_FRACTION = 0.85
HUD_PADDING_MIN_BAND = 2


def trim_hud_padding(frame, box):
    """去掉地图内容矩形四周连续、均匀的 HUD 底色留白。

    小地图的透明画布可能小于 HUD 白框，边缘会露出统一的浅色面板底色。
    这里不假设地图内容一定是深色，而是识别浅色、低饱和度的 HUD 底色带，
    从四边向内裁掉。没有连续底色带的地图保持原框，因此所有地图走同一条
    处理路径。
    """
    if frame is None or box is None:
        return None
    try:
        x0, y0, x1, y1 = [int(round(float(v))) for v in box]
    except (TypeError, ValueError):
        return None
    h, w = frame.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 40 or y1 - y0 < 30:
        return None

    crop = frame[y0:y1, x0:x1]
    bgr = crop.astype(np.int16)
    high = bgr.max(axis=2)
    low = bgr.min(axis=2)
    saturation = (high - low) * 255.0 / np.maximum(high, 1)
    padding = ((high > HUD_PADDING_VALUE)
               & (saturation < HUD_PADDING_SATURATION))

    def border_run(lines):
        count = 0
        for line in lines:
            if float(line.mean()) < HUD_PADDING_FRACTION:
                break
            count += 1
        return count

    left = border_run(padding[:, col] for col in range(padding.shape[1]))
    right = border_run(padding[:, -1 - col]
                       for col in range(padding.shape[1]))
    top = border_run(padding[row, :] for row in range(padding.shape[0]))
    bottom = border_run(padding[-1 - row, :]
                        for row in range(padding.shape[0]))

    # 1px 的描边/抗锯齿不视为留白；只有连续底色带才需要收框。
    left = left if left >= HUD_PADDING_MIN_BAND else 0
    right = right if right >= HUD_PADDING_MIN_BAND else 0
    top = top if top >= HUD_PADDING_MIN_BAND else 0
    bottom = bottom if bottom >= HUD_PADDING_MIN_BAND else 0

    # 留白最多只能裁到最小地图尺寸，避免把地图内容本身误裁掉。
    if (x1 - x0) - left - right < 40:
        left = right = 0
    if (y1 - y0) - top - bottom < 30:
        top = bottom = 0
    return [x0 + left, y0 + top, x1 - right, y1 - bottom]


def refine_hud_content_box(frame, box, ref_size=HUD_REF_SIZE,
                           scan_x=HUD_BORDER_SCAN_X,
                           scan_y=HUD_BORDER_SCAN_Y):
    """Find the dark map area just inside the white HUD border.

    The generic refine_hud_box intentionally keeps the older outer-border
    behavior for navigation. The annotation tool needs the inner edge of the
    white loop instead, so the two roles are kept separate.
    """
    if frame is None or box is None:
        return None
    try:
        x0, y0, x1, y1 = [int(round(float(v))) for v in box]
    except (TypeError, ValueError):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    h, w = frame.shape[:2]
    cx = max(0, min(w - 1, (x0 + x1) // 2))
    cy = max(0, min(h - 1, (y0 + y1) // 2))
    lx, rx = max(0, cx - scan_x), min(w, cx + scan_x + 1)
    ty, by = max(0, cy - scan_y), min(h, cy + scan_y + 1)
    try:
        ref_w, ref_h = [float(v) for v in ref_size]
    except (TypeError, ValueError):
        ref_w, ref_h = HUD_REF_SIZE
    if ref_w <= 0 or ref_h <= 0:
        ref_w, ref_h = HUD_REF_SIZE

    def clip_box(left, top, right, bottom):
        left = max(0, min(int(left), w - 40))
        top = max(0, min(int(top), h - 30))
        right = min(w, max(int(right), left + 40))
        bottom = min(h, max(int(bottom), top + 30))
        return [left, top, right, bottom]

    white_soft = ((frame[:, :, 0] > HUD_CONTENT_WHITE_THR)
                  & (frame[:, :, 1] > HUD_CONTENT_WHITE_THR)
                  & (frame[:, :, 2] > HUD_CONTENT_WHITE_THR)).astype(np.uint8)
    white_strict = ((frame[:, :, 0] > HUD_WHITE_THR)
                    & (frame[:, :, 1] > HUD_WHITE_THR)
                    & (frame[:, :, 2] > HUD_WHITE_THR)).astype(np.uint8)
    # Screenshots used as regression fixtures may contain a red hand-drawn
    # approximation of the border. Treat long red bands as border evidence so
    # the inner edge can still be recovered exactly.
    red_i = frame[:, :, 2].astype(np.int16)
    green_i = frame[:, :, 1].astype(np.int16)
    blue_i = frame[:, :, 0].astype(np.int16)
    red_band = ((red_i > 150)
                & (red_i > green_i * 3 // 2)
                & (red_i > blue_i * 3 // 2)).astype(np.uint8)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bx0, bx1 = max(0, cx - 28), min(w, cx + 29)
    by0, by1 = max(0, cy - 24), min(h, cy + 25)
    pad_x = max(HUD_POINT_SEED_SIZE, int(ref_w * 0.12))
    pad_y = max(HUD_POINT_SEED_SIZE, int(ref_h * 0.24))
    min_w = max(40, int(ref_w * 0.45))
    min_h = max(30, int(ref_h * 0.45))

    def line_run(line, low, high, center, center_pad, min_len):
        values = line[low:high]
        runs = []
        cursor = 0
        while cursor < len(values):
            if not values[cursor]:
                cursor += 1
                continue
            start = cursor
            while cursor + 1 < len(values) and values[cursor + 1]:
                cursor += 1
            if cursor - start + 1 >= min_len:
                runs.append((start + low, cursor + low))
            cursor += 1
        best = None
        best_dist = None
        for start, end in runs:
            dist = (0 if start <= center <= end
                    else min(abs(center - start), abs(center - end)))
            if dist <= center_pad and (best_dist is None or dist < best_dist):
                best, best_dist = (start, end), dist
        return best

    def line_groups(coords, horizontal, low, high, center, center_pad, min_len):
        mask = white_soft if horizontal else white_strict
        groups = []
        for coord in coords:
            white_line = mask[coord] if horizontal else mask[:, coord]
            red_line = red_band[coord] if horizontal else red_band[:, coord]
            white_run = line_run(white_line, low, high, center, center_pad, min_len)
            red_run = line_run(red_line, low, high, center, center_pad, min_len)
            if white_run is None and red_run is None:
                continue
            if white_run is not None and red_run is not None:
                if (red_run[1] >= white_run[0] - 1
                        and white_run[1] >= red_run[0] - 1):
                    run = (min(white_run[0], red_run[0]),
                           max(white_run[1], red_run[1]))
                else:
                    run = min((white_run, red_run),
                              key=lambda item: abs(item[0] - center))
            else:
                run = white_run if white_run is not None else red_run
            red_here = red_run is not None and run == red_run
            item = (coord, run[0], run[1], red_here)
            if groups and abs(coord - groups[-1][-1][0]) == 1:
                groups[-1].append(item)
            else:
                groups.append([item])
        return groups

    def first_edge(groups, direction):
        for group in groups:
            if direction == "left" and len(group) < 2:
                continue
            horizontal = direction in ("top", "bottom")
            # On horizontal borders a hand annotation sits inside the white
            # line, so prefer the white part when both are present. Vertical
            # annotations cover the inner white line; the nearest edge is the
            # real boundary there.
            if horizontal:
                candidates = [item for item in group if not item[3]]
                if not candidates:
                    candidates = [item for item in group if item[3]]
                nearest = candidates[0]
                coord = nearest[0]
                if direction == "top":
                    return coord + 1
                return coord
            nearest = group[0]
            coord = nearest[0]
            if nearest[3]:
                return coord
            if direction == "left":
                return coord + 1
            return coord
        return None

    top = first_edge(line_groups(range(cy - 1, ty - 1, -1), True,
                                 lx, rx, cx, pad_x, min_w), "top")
    bottom = first_edge(line_groups(range(cy + 1, by), True,
                                    lx, rx, cx, pad_x, min_w), "bottom")
    left = first_edge(line_groups(range(cx - 1, lx - 1, -1), False,
                                  ty, by, cy, pad_y, min_h), "left")
    right = first_edge(line_groups(range(cx + 1, rx), False,
                                   ty, by, cy, pad_y, min_h), "right")

    if any(edge is None for edge in (top, bottom, left, right)):
        sy0, sy1 = max(0, cy - 4), min(h, cy + 5)
        sx0, sx1 = max(0, cx - 4), min(w, cx + 5)
        content_level = float(np.median(gray[sy0:sy1, sx0:sx1]))

        def sample_var(index, horizontal):
            return float(gray[index, bx0:bx1].var() if horizontal
                         else gray[by0:by1, index].var())

        def sample_level(index, horizontal):
            return float(np.median(gray[index, bx0:bx1]) if horizontal
                         else np.median(gray[by0:by1, index]))

        def first_border(values, horizontal):
            streak = 0
            start = None
            for index in values:
                if (sample_var(index, horizontal) >= HUD_TEXTURE_QUIET_VAR
                        or abs(sample_level(index, horizontal) - content_level) <= 24):
                    streak, start = 0, None
                    continue
                if start is None:
                    start = index
                streak += 1
                if streak >= HUD_TEXTURE_QUIET_RUN:
                    return start
            return None

        if top is None:
            edge = first_border(range(cy - 1, ty - 1, -1), True)
            top = edge + 1 if edge is not None else None
        if bottom is None:
            edge = first_border(range(cy + 1, by), True)
            bottom = edge if edge is not None else None
        if left is None:
            edge = first_border(range(cx - 1, lx - 1, -1), False)
            left = edge + 1 if edge is not None else None
        if right is None:
            edge = first_border(range(cx + 1, rx), False)
            right = edge if edge is not None else None

    if None in (top, bottom, left, right):
        return None
    box_w, box_h = right - left, bottom - top
    aspect = (box_w / float(box_h)) / (ref_w / ref_h)
    if box_w < 40 or box_h < 30 or not 0.3 <= aspect <= 3.5:
        return None
    content_box = clip_box(left, top, right, bottom)
    return trim_hud_padding(frame, content_box)


def hud_seed_box_from_point(point, frame=None, size=HUD_POINT_SEED_SIZE):
    """把点选位置转成很小的种子框，交给 refine_hud_box 向外找白边。"""
    try:
        x, y = [int(round(float(v))) for v in point]
    except (TypeError, ValueError):
        return None
    half = max(2, int(size) // 2)
    left, top = x - half, y - half
    right, bottom = x + half, y + half
    if frame is not None:
        h, w = frame.shape[:2]
        if w <= 0 or h <= 0:
            return None
        width, height = right - left, bottom - top
        if width >= w or height >= h:
            return [0, 0, w, h]
        if left < 0:
            left, right = 0, width
        elif right > w:
            right, left = w, w - width
        if top < 0:
            top, bottom = 0, height
        elif bottom > h:
            bottom, top = h, h - height
    if right <= left or bottom <= top:
        return None
    return [left, top, right, bottom]


class MinimapLocator:
    """输入 BGR 帧，输出玩家世界坐标与相机 M 粗初值。"""

    def __init__(self, map_id=102000000, quiet=False):
        dw = minimap_dir(map_id)
        mm = load_minimap_meta(dw, map_id=map_id)
        if mm is None:
            raise FileNotFoundError(f"缺少小地图元数据：{dw}")
        cw = max(1, round(mm["w"] / mm["sx"]))
        ch = max(1, round(mm["h"] / mm["sy"]))
        src, alpha = load_minimap(dw, mm)
        if src is None:
            raise FileNotFoundError(f"缺少小地图数据：{dw / str(mm['file'])}")
        alpha = alpha[:, :, None] / 255.0
        src = (src * alpha + 45 * (1 - alpha)).astype(np.uint8)
        canvas = cv2.cvtColor(cv2.resize(src, (cw, ch),
                                         interpolation=cv2.INTER_AREA),
                              cv2.COLOR_BGR2GRAY)
        cfg = {"cx": float(mm["center_x"]), "cy": float(mm["center_y"]),
               "scale": float(mm["scale"]), "hud_box": list(HUD_REF_BOX),
               "bbox_x": float(mm.get("bbox_x") or 0.0),
               "bbox_y": float(mm.get("bbox_y") or 0.0),
               "sx": float(mm.get("sx") or 1.0),
               "sy": float(mm.get("sy") or 1.0),
               "hud_ref_size": [1368, 800],
               "player_rgb": {"r_min": 230, "g_min": 200, "b_max": 110,
                              "area_min": 6},
               "player_screen_frac": [0.485, 0.505]}
        if canvas is None:
            raise FileNotFoundError(f"缺少小地图数据：{dw}")
        self.canvas = canvas
        self.ch, self.cw = canvas.shape[:2]
        self.cx, self.cy = float(cfg["cx"]), float(cfg["cy"])
        self.scale = float(cfg["scale"])
        self.bbox_x, self.bbox_y = float(cfg["bbox_x"]), float(cfg["bbox_y"])
        self.meta_sx, self.meta_sy = float(cfg["sx"]), float(cfg["sy"])
        # 在线偏置：小地图→世界换算的系统误差（学习后由 pipeline 注入）。
        # 世界坐标 = px*scale - cx - bias；画布映射加回同一 bias，保证
        # 视窗框仍然套住黄点。
        self._bias = (0.0, 0.0)
        self.hud_box = list(cfg["hud_box"])              # [x0,y0,x1,y1]
        self.ref_w, self.ref_h = cfg["hud_ref_size"]
        self.ref_cw = self.hud_box[2] - self.hud_box[0]  # 208
        self.ref_ch = self.hud_box[3] - self.hud_box[1]  # 110
        p = cfg["player_rgb"]
        self.dot_thr = (p["r_min"], p["g_min"], p["b_max"], p["area_min"])
        self.player_frac = tuple(cfg["player_screen_frac"])
        self.map_id = int(map_id) if str(map_id).strip().isdigit() else map_id
        self.last = {}
        self._canvas_b = None         # canvas 模糊缓存（canvas 永不变化）
        self._last_win = None         # 上一帧窗口偏移（先验）
        self._manual_box = None      # 用户手动框选的 HUD 内容区
        self._refined_box = None     # 白边吸附后的搜索框（缓存）
        self._hud_patch_offset = None  # 完整画布在外框内的位置（缓存）
        self._prev_dot = None        # 上一帧黄点位置（归一化 HUD 坐标）
        self._cache_recover_t = 0.0  # 最近一次低置信度清缓存重试时刻
        if not quiet:
            print(f"[nav] 小地图 canvas {self.cw}x{self.ch}，scale={self.scale:g}")

    def set_hud_box(self, box):
        """设置手动框选的小地图内容区。"""
        try:
            x0, y0, x1, y1 = [int(round(float(v))) for v in box]
        except (TypeError, ValueError):
            return False, "框选坐标无效"
        if x1 - x0 < 40 or y1 - y0 < 30:
            return False, "框选区域太小（至少 40x30）"
        self._manual_box = [x0, y0, x1, y1]
        self._refined_box = None
        self._hud_patch_offset = None
        self._last_win = None
        self._last_low_conf_t = 0.0
        return True, ""

    def clear_hud_box(self):
        """清除手动框选；之后不再定位小地图。"""
        self._manual_box = None
        self._refined_box = None
        self._hud_patch_offset = None
        self._last_win = None
        self._last_low_conf_t = 0.0

    def reset_match_cache(self):
        """丢弃可重建的小地图匹配缓存，保留用户框选和当前黄点状态。"""
        self._refined_box = None
        self._hud_patch_offset = None
        self._last_win = None
        self._last_low_conf_t = 0.0

    def _refine_hud_box(self, frame):
        """把手动框选吸附到实际地图内容区；失败时保留原框。"""
        if self._manual_box is None:
            return None
        return refine_hud_content_box(
            frame, self._manual_box, (self.ref_cw, self.ref_ch))

    def _target_size(self, crop):
        """HUD 归一化尺寸：至少参考窗口大小，但任何一维都不能超过 canvas。

        UI 换肤/缩放后红框可能比旧参考框大；若硬拉回 208x110 会把本来
        1:1 的小地图像素压扁，置信骤降。反之 canvas 比参考窗口还小时，
        必须按 canvas 上限裁剪/缩放，否则 matchTemplate 模板比搜索图大。
        """
        return (min(max(crop.shape[1], self.ref_cw), self.cw),
                min(max(crop.shape[0], self.ref_ch), self.ch))

    def _align_hud_patch(self, crop, tw, th):
        """在白框内定位完整画布，返回它在 crop 中的左上角。

        小地图不超过 HUD 最大尺寸时，目标就是整张 canvas。白框顶部可能混有
        标题栏、底边也可能混有外框；按中心裁会因上下边距不同而切掉地图底部。
        这里用已加载的 canvas 在 crop 内做一次模板匹配，之后缓存固定偏移。
        """
        oh, ow = crop.shape[:2]
        if ow == tw and oh == th:
            return 0, 0, 1.0
        if (tw, th) != (self.cw, self.ch) or ow < tw or oh < th:
            ox, oy = max(0, (ow - tw) // 2), max(0, (oh - th) // 2)
            return ox, oy, 1.0
        if self._hud_patch_offset is not None:
            ox, oy = self._hud_patch_offset
            if ox + tw <= ow and oy + th <= oh:
                return ox, oy, 1.0

        # 只有完整画布会被当作模板；大 canvas 的滚动窗口仍走原中心裁逻辑。
        positions_x = range(ow - tw + 1)
        positions_y = range(oh - th + 1)
        if len(positions_x) * len(positions_y) > 256:
            center = (max(0, (ow - tw) // 2), max(0, (oh - th) // 2))
            self._hud_patch_offset = center
            return center[0], center[1], 1.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        best = None
        for oy in positions_y:
            for ox in positions_x:
                patch = gray[oy:oy + th, ox:ox + tw]
                res = cv2.matchTemplate(self.canvas, patch,
                                        cv2.TM_CCOEFF_NORMED)
                _, score, _, _ = cv2.minMaxLoc(res)
                if best is None or score > best[0]:
                    best = (float(score), ox, oy)
        if best is None or best[0] < 0.45:
            center = (max(0, (ow - tw) // 2), max(0, (oh - th) // 2))
            # 即使没有高置信度，也缓存这次稳定画面的居中裁剪结果。
            # 否则遮挡/换图期间每一帧都会重复上百次 matchTemplate。
            self._hud_patch_offset = center
            return center[0], center[1], 1.0
        _, ox, oy = best
        self._hud_patch_offset = (ox, oy)
        return ox, oy, best[0]

    def _prepare_hud(self, crop, normalize=True):
        """从外框中裁出实际小地图视窗，必要时再缩放到参考窗口大小。"""
        tw, th = self._target_size(crop)
        oh, ow = crop.shape[:2]
        ox, oy, _ = self._align_hud_patch(crop, tw, th)
        c = crop[oy:oy + th, ox:ox + tw]
        if normalize and (c.shape[1] != tw or c.shape[0] != th):
            c = cv2.resize(c, (tw, th), interpolation=cv2.INTER_AREA)
        sx = 1.0 if ow >= tw else ow / tw
        sy = 1.0 if oh >= th else oh / th
        return c, sx, sy, ox, oy

    @staticmethod
    def _blur(img):
        k = min(7, min(img.shape[:2]))
        if k % 2 == 0:
            k -= 1
        return cv2.GaussianBlur(img, (k, k), 0) if k >= 3 else img

    def _match_window(self, hud_b):
        """窗口匹配：优先用上一帧偏移做先验在小邻域搜，失败退回全图。

        返回 (conf, (ox, oy))。窗口在大地图上连续滑动，相邻帧位移远小于
        先验半径，命中时搜索面积缩小一个数量级；黄点检测每帧照跑，世界
        坐标精度与独立一致性校验都不受影响。
        """
        if self._canvas_b is None:
            self._canvas_b = self._blur(self.canvas)
        canvas_b, hud_blur = self._canvas_b, self._blur(hud_b)
        th, tw = hud_blur.shape[:2]
        res = base = None
        if self._last_win is not None:
            px, py = self._last_win
            px, py = int(round(px)), int(round(py))
            x0, y0 = max(0, px - MINI_PRIOR_PAD), max(0, py - MINI_PRIOR_PAD)
            x1 = min(self.cw, px + tw + MINI_PRIOR_PAD)
            y1 = min(self.ch, py + th + MINI_PRIOR_PAD)
            if x1 - x0 >= tw and y1 - y0 >= th \
                    and (x1 - x0) * (y1 - y0) < self.cw * self.ch * 0.6:
                res = cv2.matchTemplate(canvas_b[y0:y1, x0:x1], hud_blur,
                                        cv2.TM_CCOEFF_NORMED)
                base = (x0, y0)
        if res is None:
            res = cv2.matchTemplate(canvas_b, hud_blur, cv2.TM_CCOEFF_NORMED)
            _, conf, _, loc = cv2.minMaxLoc(
                res)
            return conf, self._subpixel(res, loc)
        _, conf, _, loc = cv2.minMaxLoc(res)
        fx, fy = self._subpixel(res, loc)
        win = (fx + base[0], fy + base[1])
        if conf < 0.55:                       # 先验搜飞了（大位移/遮挡）
            res = cv2.matchTemplate(canvas_b, hud_blur, cv2.TM_CCOEFF_NORMED)
            _, conf, _, loc = cv2.minMaxLoc(
                res)
            win = self._subpixel(res, loc)
        return conf, win

    @staticmethod
    def _subpixel(res, loc):
        """模板匹配峰值做抛物线亚像素插值，消除整数像素抖动。"""
        x, y = int(loc[0]), int(loc[1])
        dx = dy = 0.0
        if 0 < x < res.shape[1] - 1:
            l, c, r = float(res[y, x - 1]), float(res[y, x]), float(res[y, x + 1])
            den = l - 2.0 * c + r
            if den < -1e-6:
                dx = 0.5 * (l - r) / den
        if 0 < y < res.shape[0] - 1:
            u, c, d = float(res[y - 1, x]), float(res[y, x]), float(res[y + 1, x])
            den = u - 2.0 * c + d
            if den < -1e-6:
                dy = 0.5 * (u - d) / den
        return (x + dx, y + dy)

    def _visible_hud_box(self, frame):
        """Return the selected minimap box for UI and range checks.

        The cropped box used for template matching can be smaller after
        alignment. Callers that draw the minimap or compare screen ranges
        must keep using the full configured box instead.
        """
        box = self._refined_box or self._manual_box
        if box is None:
            return None
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = [max(0, int(round(float(v)))) for v in box]
        x1, y1 = min(x1, w), min(y1, h)
        if x1 <= x0 or y1 <= y0:
            return None
        return [x0, y0, x1, y1]

    def _hud_crop(self, frame, normalize=True):
        """按手动框选裁出小地图内容区；normalize=True 时归一化到参考尺寸。

        返回 (crop, box, sx, sy)。没有手动框选时不猜测位置，直接返回空裁剪。
        """
        if self._manual_box is None:
            return None, None, 1.0, 1.0
        h, w = frame.shape[:2]
        if self._refined_box is None:
            self._refined_box = self._refine_hud_box(frame)
        box = list(self._refined_box or self._manual_box)
        x0, y0, x1, y1 = [max(0, v) for v in box]
        x1, y1 = min(x1, w), min(y1, h)
        if x1 - x0 < 40 or y1 - y0 < 30:
            return None, box, 1.0, 1.0
        crop = frame[y0:y1, x0:x1]
        oh, ow = crop.shape[:2]
        tw, th = self._target_size(crop)
        crop, rsx, rsy, ox, oy = self._prepare_hud(
            crop, normalize=normalize)
        # 返回实际使用的源区域；外框吸附结果只是搜索范围，不能直接当作
        # 已对齐的小地图画布返回给调试叠层或定位结果。
        sw, sh = min(ow, tw), min(oh, th)
        box = [x0 + ox, y0 + oy, x0 + ox + sw, y0 + oy + sh]
        return crop, box, rsx, rsy

    # ---- 玩家黄点 -------------------------------------------------------
    def _player_dot(self, hud):
        """找玩家黄点（唯一高亮黄圆点），返回 (u,v,area)；找不到返回 None。"""
        rmin, gmin, bmax, amin = self.dot_thr
        b, g, r = cv2.split(hud.astype(np.int16))
        m = ((r > rmin) & (g > gmin) & (b < bmax)).astype(np.uint8) * 255
        n, lab, st, ct = cv2.connectedComponentsWithStats(m, 8)
        cands = [(float(ct[i, 0]), float(ct[i, 1]), int(st[i, 4]),
                  int(st[i, 2]), int(st[i, 3]))
                 for i in range(1, n)
                 if amin <= st[i, 4] <= 120 and st[i, 2] <= 20 and st[i, 3] <= 20]
        if not cands and self._prev_dot is not None:
            # 快速下落时黄点常和附近的黄色地图元素黏连，独立黄点的
            # 120px 面积上限会被打破。这里只在上一帧位置附近放宽面积/
            # 尺寸限制兜底；远处的大黄块（NPC/传送标记）不采信。
            pu, pv = self._prev_dot
            near = [(float(ct[i, 0]), float(ct[i, 1]), int(st[i, 4]),
                     int(st[i, 2]), int(st[i, 3]))
                    for i in range(1, n)
                    if st[i, 4] <= 600 and st[i, 2] <= 36
                    and st[i, 3] <= 36
                    and math.hypot(ct[i, 0] - pu, ct[i, 1] - pv) <= 60.0]
            if near:
                cands = sorted(near, key=lambda t: (t[0] - pu) ** 2
                               + (t[1] - pv) ** 2)
                if DOT_DEBUG and len(near) > 1 and time.perf_counter() - getattr(
                        self, "_dot_log_t", 0.0) > 0.5:
                    self._dot_log_t = time.perf_counter()
                    print(f"[dotdbg] merged fallback prev=({pu:.1f},{pv:.1f}) "
                          f"near={[(round(c[0], 1), round(c[1], 1), c[2]) for c in near]}",
                          flush=True)
        if not cands:
            if (self._prev_dot is not None
                    and time.perf_counter() - getattr(self, "_last_dot_seen", 0.0) <= 0.5):
                u, v = self._prev_dot
                return u, v, 0
            if DOT_DEBUG and time.perf_counter() - getattr(self, "_dot_log_t", 0.0) > 0.5:
                self._dot_log_t = time.perf_counter()
                blocks = [(int(st[i, 4]), int(st[i, 2]), int(st[i, 3]))
                          for i in range(1, n) if st[i, 4] > 0]
                blocks.sort(key=lambda t: -t[0])
                print(f"[dotdbg] none amin={amin} n={len(blocks)} "
                      f"top={blocks[:5]} prev={self._prev_dot}", flush=True)
            return None
        if self._prev_dot is None:
            cands.sort(key=lambda t: -t[2])
            u, v, area, _, _ = cands[0]
            self._prev_dot = (u, v)
            return u, v, area
        pu, pv = self._prev_dot
        near = min(cands, key=lambda t: (t[0] - pu) ** 2 + (t[1] - pv) ** 2)
        big = max(cands, key=lambda t: t[2])
        dist = ((near[0] - pu) ** 2 + (near[1] - pv) ** 2) ** 0.5
        if dist <= 18.0:
            # 连续性只能抵抗相近强度的噪声。若上一帧附近只剩一个明显更小
            # 的黄块，而当前帧出现了完整的玩家黄点，必须允许恢复，否则会
            # 一直锁死在地图上的黄色装饰上。
            best = (near if near[2] * 2 >= big[2] or big[2] - near[2] <= 3
                    else big)
        else:
            # 位移太大：可能是传送或上一帧误检，回退到最大面积候选
            best = big
        u, v, area, _, _ = best
        now = time.perf_counter()
        if DOT_DEBUG and len(cands) > 1 and now - getattr(self, "_dot_log_t", 0.0) > 0.5:
            self._dot_log_t = now
            print(f"[dotdbg] prev=({pu:.1f},{pv:.1f}) "
                  f"cands={[(round(c[0], 1), round(c[1], 1), c[2]) for c in cands]} "
                  f"near=({near[0]:.1f},{near[1]:.1f}) big=({big[0]:.1f},{big[1]:.1f}) "
                  f"dist={dist:.1f} pick={'near' if best is near else 'big'}")
        self._prev_dot = (u, v)
        self._last_dot_seen = time.perf_counter()
        return u, v, area

    # ---- 主入口 ---------------------------------------------------------
    def locate(self, frame):
        """返回 dict(ok, conf, ms, world, camera_M, hud, win, dot, canvas)。"""
        t0 = time.perf_counter()
        out = {"ok": False, "conf": 0.0, "ms": 0.0, "world": None,
               "camera_M": None, "hud": None, "win": None, "dot": None,
               "canvas": None, "source": "minimap"}
        failed_at = float(getattr(self, "_last_low_conf_t", 0.0) or 0.0)
        if failed_at and time.monotonic() - failed_at < 0.30:
            out["hud"] = self._visible_hud_box(frame)
            out["ms"] = (time.perf_counter() - t0) * 1000
            self.last = out
            return out
        for attempt in range(2):
            hud, box, sx, sy = self._hud_crop(frame)
            out["hud"] = self._visible_hud_box(frame)
            out["match_hud"] = box
            if hud is None:
                out["ms"] = (time.perf_counter() - t0) * 1000
                self.last = out
                return out
            hg = cv2.cvtColor(hud, cv2.COLOR_BGR2GRAY)
            if hg.shape[1] > self.cw or hg.shape[0] > self.ch:
                out["ms"] = (time.perf_counter() - t0) * 1000
                self.last = out
                return out
            conf, win = self._match_window(hg)
            if conf >= 0.45 or attempt == 1:
                break
            now = time.monotonic()
            if now - self._cache_recover_t < 0.25:
                break
            # 启动时可能正处于换图/遮罩过渡，错误的框选吸附或画布偏移一旦
            # 被缓存，后续再清晰的画面也会一直被裁错。低置信度时只丢掉
            # 这些可重建缓存，保留手动框选和黄点连续性状态。
            self._cache_recover_t = now
            self._refined_box = None
            self._hud_patch_offset = None
            self._last_win = None
        out["conf"] = round(float(conf), 3)
        out["win"] = list(win)
        if conf < 0.45:                       # 窗口被遮挡 / 小地图收起
            self._last_low_conf_t = time.monotonic()
            out["ms"] = (time.perf_counter() - t0) * 1000
            self.last = out
            return out
        self._last_low_conf_t = 0.0
        self._last_win = win
        dot = self._player_dot(hud)
        if dot is None:
            self._last_low_conf_t = time.monotonic()
            out["ms"] = (time.perf_counter() - t0) * 1000
            self.last = out
            return out
        u, v, area = dot
        out["dot_held"] = area == 0
        out["dot"] = [round(u, 1), round(v, 1)]
        # u/v 是归一化 HUD 里的黄点坐标；sx/sy 把它还原回 canvas 像素。
        px, py = win[0] + u * sx, win[1] + v * sy
        out["canvas"] = [round(px, 1), round(py, 1)]
        bbox_x = getattr(self, "bbox_x", 0.0)
        bbox_y = getattr(self, "bbox_y", 0.0)
        meta_sx = getattr(self, "meta_sx", 1.0) or 1.0
        meta_sy = getattr(self, "meta_sy", 1.0) or 1.0
        wx = ((px + bbox_x) * self.scale / meta_sx
              - self.cx - self._bias[0])
        wy = ((py + bbox_y) * self.scale / meta_sy
              - self.cy - self._bias[1])
        out["world"] = [round(wx, 1), round(wy, 1)]

        # 相机粗初值：玩家大致在画面 frac 处（实测 0.485/0.505）
        h, w = frame.shape[:2]
        fx, fy = self.player_frac
        out["camera_M"] = [[1.0, 0.0, round(wx - fx * w, 2)],
                           [0.0, 1.0, round(wy - fy * h, 2)]]
        out["ok"] = True
        out["ms"] = round((time.perf_counter() - t0) * 1000, 2)
        self.last = out
        return out

    # ---- 坐标工具 -------------------------------------------------------
    def set_bias(self, bx=None, by=None):
        """设置小地图换算的系统偏置（世界坐标会被减去该值）。"""
        self._bias = (float(bx or 0.0), float(by or 0.0))

    def world_to_canvas(self, wx, wy):
        bbox_x = getattr(self, "bbox_x", 0.0)
        bbox_y = getattr(self, "bbox_y", 0.0)
        meta_sx = getattr(self, "meta_sx", 1.0) or 1.0
        meta_sy = getattr(self, "meta_sy", 1.0) or 1.0
        return ((wx + self.cx + self._bias[0]) * meta_sx / self.scale
                - bbox_x,
                (wy + self.cy + self._bias[1]) * meta_sy / self.scale
                - bbox_y)

    def canvas_to_world(self, px, py):
        bbox_x = getattr(self, "bbox_x", 0.0)
        bbox_y = getattr(self, "bbox_y", 0.0)
        meta_sx = getattr(self, "meta_sx", 1.0) or 1.0
        meta_sy = getattr(self, "meta_sy", 1.0) or 1.0
        return ((px + bbox_x) * self.scale / meta_sx - self.cx,
                (py + bbox_y) * self.scale / meta_sy - self.cy)


def minimap_view_norm(frame, locator, mini, cam_M=None, clip=True):
    """Project the current game viewport into normalized minimap coordinates.

    This is pure minimap geometry and does not require a full map.  ``mini`` is
    the result of :meth:`MinimapLocator.locate` (or an equivalent dictionary)
    and ``cam_M`` maps screen pixels to world pixels.
    """
    if frame is None or locator is None or not isinstance(mini, dict):
        return None
    box = mini.get("match_hud") or mini.get("hud")
    win = mini.get("win")
    if cam_M is None:
        cam_M = mini.get("camera_M")
    if not (box and win and cam_M):
        return None
    try:
        arr = np.asarray(cam_M, float)
        if arr.size == 2:
            matrix = np.array([[1.0, 0.0, arr.ravel()[0]],
                               [0.0, 1.0, arr.ravel()[1]]], float)
        else:
            matrix = arr.reshape(2, 3)
    except (TypeError, ValueError):
        return None
    h, w = frame.shape[:2]
    corners = ((0.0, 0.0), (float(w), 0.0), (0.0, float(h)), (float(w), float(h)))
    world = [(matrix[0, 0] * sx + matrix[0, 1] * sy + matrix[0, 2],
              matrix[1, 0] * sx + matrix[1, 1] * sy + matrix[1, 2])
             for sx, sy in corners]
    wx0, wx1 = min(p[0] for p in world), max(p[0] for p in world)
    wy0, wy1 = min(p[1] for p in world), max(p[1] for p in world)
    cx0, cy0 = locator.world_to_canvas(wx0, wy0)
    cx1, cy1 = locator.world_to_canvas(wx1, wy1)
    x0, y0, x1, y1 = [int(round(float(v))) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    tw, th = locator._target_size(crop)
    oh, ow = crop.shape[:2]
    ox, oy = max(0, (ow - tw) // 2), max(0, (oh - th) // 2)
    left = x0 + ox + (cx0 - float(win[0]))
    right = x0 + ox + (cx1 - float(win[0]))
    top = y0 + oy + (cy0 - float(win[1]))
    bottom = y0 + oy + (cy1 - float(win[1]))
    raw_l, raw_r = sorted((left, right))
    raw_t, raw_b = sorted((top, bottom))
    if not clip:
        if raw_r <= raw_l or raw_b <= raw_t:
            return None
        return [round(raw_l / w, 4), round(raw_t / h, 4),
                round(raw_r / w, 4), round(raw_b / h, 4)]
    left, right = max(x0, raw_l), min(x1, raw_r)
    top, bottom = max(y0, raw_t), min(y1, raw_b)
    if right <= left or bottom <= top:
        return None
    return [round(left / w, 4), round(top / h, 4),
            round(right / w, 4), round(bottom / h, 4)]


def minimap_view_from_dot_px(frame, locator, dot_px, anchor_x=None):
    """Return the viewport projection using the player dot's real frame pixel.

    ``minimap_view_norm`` needs a full world->screen camera matrix.  The basic
    minimap tracker only knows where the yellow dot is drawn in the HUD, so it
    used to assume the player was always at ``player_frac`` (48.5% of the
    screen).  Near a map edge the game camera stops following the character,
    the character moves away from that assumed position, and range lines in
    the preview shift sideways.  Since the dot and the range lines are both
    expressed in the same HUD coordinate system, the viewport can be anchored
    directly to the dot plus the character's actual screen X instead.

    ``anchor_x`` is the character center in full-frame pixels.  When it is
    unavailable, the locator's calibrated default screen fraction is used.
    The returned rectangle uses the same full-frame normalized coordinates as
    :func:`minimap_view_norm` (unclipped).
    """
    if frame is None or locator is None or not dot_px or len(dot_px) < 2:
        return None
    h, w = frame.shape[:2]
    if w <= 0 or h <= 0:
        return None
    try:
        px, py = float(dot_px[0]), float(dot_px[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    scale = float(getattr(locator, "scale", 0.0) or 0.0)
    meta_sx = float(getattr(locator, "meta_sx", 1.0) or 1.0)
    meta_sy = float(getattr(locator, "meta_sy", 1.0) or 1.0)
    if scale <= 0.0:
        # Lightweight locator doubles used by the tests only expose
        # canvas_to_world().  Infer the scale so the same geometry works for
        # them too instead of keeping a second test-only implementation.
        try:
            x0, y0 = locator.canvas_to_world(0.0, 0.0)
            x1, y1 = locator.canvas_to_world(1.0, 1.0)
            scale = max(abs(float(x1) - float(x0)), abs(float(y1) - float(y0)))
        except (AttributeError, TypeError, ValueError):
            return None
    if scale <= 0.0 or meta_sx <= 0.0 or meta_sy <= 0.0:
        return None
    frac = getattr(locator, "player_frac", (0.485, 0.505))
    try:
        fx = float(anchor_x) / float(w) if anchor_x is not None else float(frac[0])
        fy = float(frac[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not (math.isfinite(fx) and math.isfinite(fy)):
        return None
    view_w = float(w) * meta_sx / scale
    view_h = float(h) * meta_sy / scale
    if view_w <= 0.0 or view_h <= 0.0:
        return None
    left = px - fx * view_w
    top = py - fy * view_h
    return [left / float(w), top / float(h),
            (left + view_w) / float(w), (top + view_h) / float(h)]
