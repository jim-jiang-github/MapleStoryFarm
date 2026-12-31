# -*- coding: utf-8 -*-
"""Locate the character-ability panel and read its two movement stats.

The ability panel can be dragged to any position.  Matching is therefore done
against the static blue labels for ``移动速度`` and ``跳跃力`` themselves, then
the value cells to their right are read with the game's bitmap digit shapes.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from infra import paths as apppaths


ROOT = apppaths.RES_DIR.parent
STATS_TEMPLATE_FILE = ROOT / "assets" / "ability_stats_template.png"
DIGIT_TEMPLATE_FILE = ROOT / "assets" / "ability_digit_templates.png"
PERCENT_TEMPLATE_FILE = ROOT / "assets" / "ability_percent_template.png"

# The client normally renders this UI 1:1.  A small scale range still covers
# clients with a different rendering resolution without searching the bitmap
# font over a wide range of sizes.
STATS_SCALES = (0.90, 0.95, 1.00, 1.05, 1.10)
MATCH_DIFF_THRESHOLD = 0.025

# Coordinates are relative to the top-left of STATS_TEMPLATE_FILE.  The value
# column begins to the right of the two blue labels.  The two OCR rows start at
# y=3 and y=21, and the glyphs themselves sit two pixels below each row top.
VALUE_X = 73
VALUE_W = 87
VALUE_H = 38
VALUE_TEXT_X = 3
VALUE_GLYPH_Y = 2
VALUE_ROW_Y = (3, 21)


@lru_cache(maxsize=1)
def _load_templates():
    raw = cv2.imread(str(STATS_TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.shape[2] < 4:
        raise RuntimeError(f"能力面板模板不可用: {STATS_TEMPLATE_FILE}")
    stats = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
    mask = (raw[:, :, 3] > 0).astype(np.uint8) * 255

    atlas = cv2.imread(str(DIGIT_TEMPLATE_FILE), cv2.IMREAD_GRAYSCALE)
    percent = cv2.imread(str(PERCENT_TEMPLATE_FILE), cv2.IMREAD_GRAYSCALE)
    if atlas is None or atlas.shape != (10, 70):
        raise RuntimeError(f"能力面板数字模板不可用: {DIGIT_TEMPLATE_FILE}")
    if percent is None or percent.shape != (10, 12):
        raise RuntimeError(f"能力面板百分号模板不可用: {PERCENT_TEMPLATE_FILE}")

    digits = tuple(
        atlas[:, i * 7:(i + 1) * 7].astype(np.float32) / 255.0
        for i in range(10)
    )
    return stats, mask, digits, percent.astype(np.float32) / 255.0


def locate_ability_panel(frame):
    """Return ``(score, x, y, w, h, scale)`` or ``None``.

    Matching the two label rows together gives both panel detection and the
    relative offset needed to read the value column, wherever the panel is.
    """
    if frame is None or min(frame.shape[:2]) < 64:
        return None
    template, mask, _digits, _percent = _load_templates()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    best = None
    for scale in STATS_SCALES:
        tw = max(1, int(round(template.shape[1] * scale)))
        th = max(1, int(round(template.shape[0] * scale)))
        if tw > gray.shape[1] or th > gray.shape[0]:
            continue
        tpl = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
        msk = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
        result = cv2.matchTemplate(
            gray, tpl, cv2.TM_SQDIFF_NORMED, mask=msk)
        diff, _maxval, loc, _maxloc = cv2.minMaxLoc(result)
        if not np.isfinite(diff):
            continue
        if best is None or diff < best[0]:
            best = (float(diff), int(loc[0]), int(loc[1]),
                    tw, th, scale)
    if best is None or best[0] > MATCH_DIFF_THRESHOLD:
        return None
    diff, x, y, w, h, scale = best
    score = 1.0 - max(0.0, min(1.0, diff))
    return score, x, y, w, h, scale


def _ink(gray):
    value = gray.astype(np.float32)
    return np.clip((215.0 - value) / 150.0, 0.0, 1.0)


def _similarity(left, right):
    a = left.ravel().astype(np.float32)
    b = right.ravel().astype(np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-6 else 0.0


def _best_match(roi, x, width, templates):
    """Best template within a one-pixel horizontal alignment tolerance."""
    best_score = 0.0
    best_name = ""
    y = VALUE_GLYPH_Y
    for dx in (-1, 0, 1):
        left = x + dx
        if left < 0 or left + width > roi.shape[1]:
            continue
        patch = _ink(roi[y:y + 10, left:left + width])
        for name, template in templates:
            score = _similarity(patch, template)
            if score > best_score:
                best_score, best_name = score, name
    return best_score, best_name


def _read_value(region, row_y):
    roi = region[row_y:row_y + 17]
    _stats, _mask, digits, percent = _load_templates()
    digit_templates = [(str(i), digits[i]) for i in range(10)]
    out = []
    scores = []
    for index in range(4):
        x = VALUE_TEXT_X + index * 7
        digit_score, digit = _best_match(
            roi, x, 7, digit_templates)
        percent_score, _ = _best_match(
            roi, x, 12, (("%", percent),))
        if out and percent_score >= 0.62 and percent_score > digit_score:
            value = int("".join(out))
            return {
                "value": value,
                "percent": True,
                "confidence": round(min(scores + [percent_score]), 3),
            }
        if digit_score < 0.55:
            break
        out.append(digit)
        scores.append(digit_score)
    if not out:
        return None
    value = int("".join(out))
    return {
        "value": value,
        "percent": False,
        "confidence": round(min(scores), 3),
    }


def _canonical_values(frame, match):
    _score, x, y, _w, h, scale = match
    left = x + int(round(VALUE_X * scale))
    width = max(1, int(round(VALUE_W * scale)))
    top = y
    height = max(1, int(round(h)))
    crop = frame[top:top + height, left:left + width]
    if crop.size == 0:
        return None
    if crop.shape[1] != VALUE_W or crop.shape[0] != VALUE_H:
        crop = cv2.resize(
            crop, (VALUE_W, VALUE_H), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)


def read_ability_panel(frame):
    """Detect the panel and return movement speed / jump power when readable."""
    match = locate_ability_panel(frame)
    if match is None:
        return {"found": False, "box": None,
                "move_speed": None, "jump_power": None}
    gray = _canonical_values(frame, match)
    move = _read_value(gray, VALUE_ROW_Y[0]) if gray is not None else None
    jump = _read_value(gray, VALUE_ROW_Y[1]) if gray is not None else None
    score, x, y, w, h, scale = match
    return {
        "found": True,
        "box": [int(x), int(y), int(w), int(h)],
        "scale": float(scale),
        "panel_score": round(float(score), 3),
        "move_speed": move["value"] if move else None,
        "move_speed_percent": bool(move and move["percent"]),
        "jump_power": jump["value"] if jump else None,
        "jump_power_percent": bool(jump and jump["percent"]),
        "confidence": round(min(
            move["confidence"] if move else 0.0,
            jump["confidence"] if jump else 0.0), 3),
    }


__all__ = ["locate_ability_panel", "read_ability_panel"]
