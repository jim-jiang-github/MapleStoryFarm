# -*- coding: utf-8 -*-
"""Identify a map from a minimap crop using basic minimap resources only."""
from __future__ import annotations


def content_box_candidates(box):
    """Generate inner content crops that exclude common HUD frame thicknesses."""
    x0, y0, x1, y1 = [int(v) for v in box]
    width, height = x1 - x0, y1 - y0
    if width <= 0 or height <= 0:
        return []

    def inset(span, fraction):
        if fraction <= 0:
            return 0
        return max(1, int(round(span * fraction)))

    variants = (
        (0.088, 0.018, 0.054),
        (0.100, 0.020, 0.075),
        (0.110, 0.010, 0.020),
        (0.100, 0.020, 0.050),
        (0.080, 0.040, 0.040),
        (0.120, 0.000, 0.030),
        (0.060, 0.020, 0.060),
        (0.100, 0.060, 0.075),
    )
    out = []
    seen = set()
    for top_frac, bottom_frac, side_frac in variants:
        dx = inset(width, side_frac)
        dy_top = inset(height, top_frac)
        dy_bottom = inset(height, bottom_frac)
        candidate = [x0 + dx, y0 + dy_top, x1 - dx, y1 - dy_bottom]
        if (candidate[2] - candidate[0] < max(60, width * 0.45)
                or candidate[3] - candidate[1] < max(40, height * 0.45)):
            continue
        key = tuple(candidate)
        if key not in seen:
            seen.add(key)
            out.append(candidate)
    return out


def identify_map(frame, box, identifier, stop_at=0.80):
    """Return ``(score, crop_box, result)`` for the best matching map crop."""
    best = None
    for candidate in [list(box)] + content_box_candidates(box):
        crop, _ = identifier.hud_crop(frame, box=candidate, normalize=False)
        if crop is None:
            continue
        result = identifier.identify(hud=crop, top_k=3)
        candidates = result.get("candidates") or []
        score = float(candidates[0].get("conf") or 0.0) if candidates else 0.0
        if best is None or score > best[0]:
            best = (score, candidate, result)
        if score >= stop_at:
            break
    return best
