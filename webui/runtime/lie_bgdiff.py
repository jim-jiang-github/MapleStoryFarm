# -*- coding: utf-8 -*-
"""Causal background-compensated residual features for lie tracking.

The tiled interference pattern moves as one rigid translation.  Aligning two
consecutive 750x500 tracking frames by their global background displacement
leaves a localized residual where the independently moving, self-rotating main
shape is present.  The bright green reticle is treated as known foreground and
masked before the residual is measured so it cannot become a false hotspot.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from runtime import lie_reticle


def _clean_reticle(frame):
    center = lie_reticle.green_reticle_center(frame)
    if center is None:
        return frame, None
    b, g, r = cv2.split(frame)
    green = (
        (g.astype(np.int16) - r.astype(np.int16) > 45)
        & (g.astype(np.int16) - b.astype(np.int16) > 35)
        & (g > 110)
    )
    yy, xx = np.ogrid[:frame.shape[0], :frame.shape[1]]
    near = ((xx - center[0]) ** 2 + (yy - center[1]) ** 2) <= 26 ** 2
    mask = (green & near).astype(np.uint8) * 255
    if mask.any():
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        frame = cv2.inpaint(frame, mask, 2, cv2.INPAINT_TELEA)
    return frame, center


def residual_map(previous, current):
    """Return the background-aligned absolute residual map, or ``None``."""
    if previous is None or current is None:
        return None
    if previous.shape[:2] != current.shape[:2]:
        return None
    previous_clean, previous_reticle = _clean_reticle(previous)
    current_clean, current_reticle = _clean_reticle(current)
    gray_previous = cv2.cvtColor(
        previous_clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_current = cv2.cvtColor(
        current_clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    high_previous = gray_previous - cv2.GaussianBlur(
        gray_previous, (0, 0), 5.0)
    high_current = gray_current - cv2.GaussianBlur(
        gray_current, (0, 0), 5.0)
    shift, response = cv2.phaseCorrelate(high_previous, high_current)
    if float(response) < 0.05:
        return None
    matrix = np.float32([[1.0, 0.0, float(shift[0])],
                         [0.0, 1.0, float(shift[1])]])
    aligned = cv2.warpAffine(
        previous_clean, matrix, (current.shape[1], current.shape[0]))
    diff = np.mean(
        np.abs(current_clean.astype(np.int16) - aligned.astype(np.int16)),
        axis=2,
    ).astype(np.float32)
    diff = cv2.GaussianBlur(diff, (0, 0), 6.0)

    # Exclude the borders created by alignment.
    diff[:40] = 0.0
    diff[-40:] = 0.0
    diff[:, :40] = 0.0
    diff[:, -40:] = 0.0

    # A foreground reticle is not background motion.  Clear both its current
    # position and its aligned previous position before scoring candidates.
    yy, xx = np.ogrid[:diff.shape[0], :diff.shape[1]]
    centers = [current_reticle]
    if previous_reticle is not None:
        centers.append((previous_reticle[0] + float(shift[0]),
                        previous_reticle[1] + float(shift[1])))
    for center in centers:
        if center is None:
            continue
        diff[(xx - center[0]) ** 2
             + (yy - center[1]) ** 2 <= 34 ** 2] = 0.0
    return diff


def _disk_values(diff, center, radius):
    height, width = diff.shape[:2]
    x = float(center[0])
    y = float(center[1])
    x0 = max(0, int(math.floor(x - radius)))
    x1 = min(width, int(math.ceil(x + radius)) + 1)
    y0 = max(0, int(math.floor(y - radius)))
    y1 = min(height, int(math.ceil(y + radius)) + 1)
    if x1 <= x0 or y1 <= y0:
        return np.empty((0,), dtype=np.float32)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
    return diff[y0:y1, x0:x1][mask]


def score_detections(previous, current, dets):
    """Return ``(mean32, mean48, peak48)`` aligned with ``dets``."""
    diff = residual_map(previous, current)
    if diff is None:
        return [None] * len(dets)
    scores = [None] * len(dets)
    for index, det in enumerate(dets):
        if len(det) < 6 or int(det[5]) not in (0, 1):
            continue
        center = (float(det[0]), float(det[1]))
        values32 = _disk_values(diff, center, 32.0)
        values48 = _disk_values(diff, center, 48.0)
        if values32.size == 0 or values48.size == 0:
            continue
        scores[index] = (
            float(values32.mean()),
            float(values48.mean()),
            float(values48.max()),
        )
    return scores
