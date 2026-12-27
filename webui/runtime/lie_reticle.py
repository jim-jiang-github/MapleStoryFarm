# -*- coding: utf-8 -*-
"""Shared green-reticle preprocessing for live lie detection and validation."""
from __future__ import annotations

import math

import cv2
import numpy as np


RETICLE_REPAIR_GATE = 20.0
RETICLE_DILATE = 2
RETICLE_INPAINT_RADIUS = 1


def green_reticle_center(frame):
    """Locate the bright green aim reticle in a 750x500 BGR tracking frame."""
    if frame is None or len(frame.shape) != 3 or frame.shape[2] < 3:
        return None
    b, g, r = cv2.split(frame)
    mask = (
        (g > 140)
        & (g > r.astype(np.int16) + 25)
        & (g > b.astype(np.int16) + 25)
    ).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count < 2:
        return None
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = [int(value) for value in stats[index]]
    if area < 80 or area > 1500 or w < 10 or w > 60 or h < 10 or h > 60:
        return None
    return (float(x + w / 2), float(y + h / 2))


def remove_green_reticle(frame, dilate=RETICLE_DILATE,
                         radius=RETICLE_INPAINT_RADIUS):
    """Erase only the small green reticle so YOLO does not lock onto it."""
    if frame is None or len(frame.shape) != 3 or frame.shape[2] < 3:
        return frame
    b, g, r = cv2.split(frame)
    mask = (
        (g.astype(np.int16) - r.astype(np.int16) > 45)
        & (g.astype(np.int16) - b.astype(np.int16) > 35)
        & (g > 110)
    ).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    selected = np.zeros_like(mask)
    for index in range(1, count):
        if 3 <= stats[index, cv2.CC_STAT_AREA] <= 1500:
            selected[labels == index] = 255
    if not selected.any():
        return frame
    selected = cv2.dilate(selected, np.ones((dilate, dilate), np.uint8))
    return cv2.inpaint(frame, selected, radius, cv2.INPAINT_TELEA)


def prepare_live_detection_frame(selector, frame, gate=RETICLE_REPAIR_GATE):
    """Return the YOLO input frame after conditional reticle repair.

    The reticle only misleads the tracker when it is far from the current
    predicted target. When it overlaps the target, keeping the original frame
    preserves the visible target evidence.
    """
    if frame is None or gate <= 0.0:
        return frame
    reticle = green_reticle_center(frame)
    if reticle is None:
        return frame
    predicted = selector.predicted_target()
    gap = math.hypot(reticle[0] - predicted[0], reticle[1] - predicted[1])
    if gap <= gate:
        return frame
    return remove_green_reticle(frame)
