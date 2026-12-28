# -*- coding: utf-8 -*-
"""Frame-to-frame self-rotation features for lie-detector candidates."""
import math


_TABLE_CACHE = {}


def _tables(size, max_angle, angle_step):
    key = (int(size), float(max_angle), float(angle_step))
    cached = _TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    import cv2
    import numpy as np

    center = (size / 2.0 - 0.5, size / 2.0 - 0.5)
    # Keep every rotation inside the same central disk. Comparing the full
    # patch would mix in static background and unfairly favour a 0-degree fit.
    radius = max(4.0, (size / 2.0 - 2.0)
                 * math.cos(math.radians(float(max_angle))))
    yy, xx = np.ogrid[:size, :size]
    mask = ((xx - center[0]) ** 2
            + (yy - center[1]) ** 2 <= radius ** 2)
    angles = tuple(float(angle) for angle in
                   np.arange(-float(max_angle), float(max_angle) + 0.01,
                             float(angle_step)))
    matrices = tuple(cv2.getRotationMatrix2D(center, angle, 1.0)
                     for angle in angles)
    cached = mask, angles, matrices
    _TABLE_CACHE[key] = cached
    return cached


def _gray(frame):
    if frame is None:
        return None
    if getattr(frame, "ndim", 0) == 2:
        return frame
    import cv2
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _patch(frame, center, size):
    import cv2
    return cv2.getRectSubPix(frame, (int(size), int(size)),
                             (float(center[0]), float(center[1])))


def rotation_features(prev_patch, cur_patch, max_angle=20.0,
                      angle_step=2.0):
    """Return ``(zero_degree_ncc, best_ncc, best_abs_angle)``."""
    import cv2
    import numpy as np

    size = int(prev_patch.shape[0])
    mask, angles, matrices = _tables(size, max_angle, angle_step)
    base = prev_patch[mask].astype(np.float32)
    if float(base.std()) < 0.5:
        return None
    base -= float(base.mean())
    base /= float(base.std()) + 1e-6

    best_score = -2.0
    best_angle = 0.0
    zero_score = -2.0
    cur = cur_patch.astype(np.float32)
    for angle, matrix in zip(angles, matrices):
        warped = cv2.warpAffine(
            cur, matrix, (size, size), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        values = warped[mask]
        if float(values.std()) < 0.5:
            continue
        values = values - float(values.mean())
        values /= float(values.std()) + 1e-6
        score = float((base * values).mean())
        if abs(angle) < 0.01:
            zero_score = score
        if score > best_score:
            best_score = score
            best_angle = angle
    if zero_score < -1.5 or best_score < -1.5:
        return None
    return float(zero_score), float(best_score), abs(float(best_angle))


def score_detections(frame, prev_frame, dets, prev_dets, params=None):
    """Compute rotation features for class 0/1 detections in ``dets``.

    A current detection is paired with the nearest prior-frame target-class
    detection of similar size, preferring the same class. The returned list is
    aligned with ``dets`` and contains ``None`` where no causal pair exists.
    """
    p = params or {}
    size = int(p.get("rot_patch_size", 64))
    max_angle = float(p.get("rot_max_angle", 20.0))
    angle_step = float(p.get("rot_angle_step", 2.0))
    max_match = float(p.get("rot_max_match", 25.0))
    gray = _gray(frame)
    prev_gray = _gray(prev_frame)
    if gray is None or prev_gray is None:
        return [None] * len(dets)

    previous = []
    for det in prev_dets or []:
        if len(det) < 6 or int(det[5]) not in (0, 1):
            continue
        previous.append((float(det[0]), float(det[1]), int(det[5]),
                         max(1.0, float(det[2])), max(1.0, float(det[3]))))

    features = [None] * len(dets)
    for index, det in enumerate(dets):
        if len(det) < 6 or int(det[5]) not in (0, 1):
            continue
        x, y = float(det[0]), float(det[1])
        cls = int(det[5])
        width = max(1.0, float(det[2]))
        height = max(1.0, float(det[3]))
        nearby = []
        for px, py, pcls, pw, ph in previous:
            distance = math.hypot(px - x, py - y)
            if distance > max_match:
                continue
            size_ratio = max(width / pw, pw / width,
                             height / ph, ph / height)
            if size_ratio > 2.0:
                continue
            nearby.append((pcls != cls, distance, px, py))
        if not nearby:
            continue
        nearby.sort()
        _, _, px, py = nearby[0]
        features[index] = rotation_features(
            _patch(prev_gray, (px, py), size),
            _patch(gray, (x, y), size),
            max_angle=max_angle, angle_step=angle_step,
        )
    return features
