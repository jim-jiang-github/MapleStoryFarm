# -*- coding: utf-8 -*-
"""Identify a map from a minimap crop using basic minimap resources only."""
from __future__ import annotations

import time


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


def identify_map_fingerprint(frame, box, identifier, top_k=3, map_ids=None):
    """Identify the basic minimap from precomputed fingerprints only.

    The visible HUD crop can include several pixels of frame/padding.  Try the
    existing crop variants, rank every map with the cached 64x64 fingerprints,
    and keep the best score for each map across those variants.  This path is
    intentionally independent of navigation-map template matching.
    """
    t0 = time.perf_counter()
    if map_ids is None:
        identifier._ensure_entries()
    best = {}
    candidates = [list(box)] + content_box_candidates(box)
    for crop_box in candidates:
        crop, _ = identifier.hud_crop(frame, box=crop_box, normalize=False)
        if crop is None:
            continue
        ranked = identifier.fingerprint_matches(
            crop, limit=max(8, top_k * 3), map_ids=map_ids)
        for item in ranked.get("matches") or []:
            map_id = str(item.get("map_id") or "")
            score = float(item.get("score") or 0.0)
            previous = best.get(map_id)
            if not map_id or (previous is not None and score <= previous[0]):
                continue
            best[map_id] = (score, crop_box, item.get("name", ""))
    ordered = sorted(best.items(), key=lambda entry: entry[1][0], reverse=True)
    if not ordered:
        return None
    winner_score, winner_box, _winner_name = ordered[0][1]
    result = {
        "ok": True,
        "method": "fingerprint",
        "maps": [map_id for map_id, _ in ordered[:top_k]],
        "candidates": [
            {"map_id": map_id, "name": value[2],
             "conf": round(float(value[0]), 4)}
            for map_id, value in ordered[:top_k]
        ],
        "ms": round((time.perf_counter() - t0) * 1000, 1),
    }
    return winner_score, winner_box, result
