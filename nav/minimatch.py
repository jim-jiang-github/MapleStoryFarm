# -*- coding: utf-8 -*-
"""Identify a map from a minimap crop using basic minimap resources only."""
from __future__ import annotations

import time

FINGERPRINT_SEARCH_LIMIT = 24
VERIFY_CANDIDATES = 12
VERIFY_ACCEPT_SCORE = 0.45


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
    then verify the shortlist directly against the matching minimap thumbnails.
    Wide maps show only a horizontally scrolled 210px window in the HUD, so
    fingerprints alone can rank a short strip above the real map; a direct
    1:1 template match against the shortlist's ``minimap.png`` removes those
    false positives without scanning the full library.
    """
    t0 = time.perf_counter()
    if map_ids is None:
        identifier._ensure_entries()
    best = {}
    observations = {}
    candidates = [list(box)] + content_box_candidates(box)
    for crop_box in candidates:
        crop, _ = identifier.hud_crop(frame, box=crop_box, normalize=False)
        if crop is None:
            continue
        ranked = identifier.fingerprint_matches(
            crop, limit=max(FINGERPRINT_SEARCH_LIMIT, top_k * 8),
            map_ids=map_ids)
        matches = ranked.get("matches") or []
        if not matches:
            continue
        for item in matches:
            map_id = str(item.get("map_id") or "")
            score = float(item.get("score") or 0.0)
            if not map_id:
                continue
            observations.setdefault(map_id, []).append(
                (crop_box, int(item.get("crop_index") or 0)))
            previous = best.get(map_id)
            if previous is not None and score <= previous[0]:
                continue
            best[map_id] = (score, crop_box, item.get("name", ""))
    ordered = sorted(best.items(), key=lambda entry: entry[1][0], reverse=True)
    if not ordered:
        return None

    shortlist = [map_id for map_id, _ in ordered[:VERIFY_CANDIDATES]]
    verified = {}
    try:
        entries = identifier._subset_entries(shortlist)
    except Exception:  # noqa: BLE001 缺缩略图时退回指纹结果
        entries = []
    entries_by_id = {str(entry["map_id"]): entry for entry in entries}
    crops_by_box = {}

    def crops_for(crop_box):
        key = tuple(int(v) for v in crop_box)
        if key not in crops_by_box:
            crop, _ = identifier.hud_crop(frame, box=crop_box, normalize=False)
            if crop is None:
                crops_by_box[key] = None
            else:
                gray, _ = identifier._preprocess(crop)
                crops_by_box[key] = identifier._qcrops(gray)
        return crops_by_box[key]

    for map_id in shortlist:
        entry = entries_by_id.get(map_id)
        if entry is None:
            continue
        best_ncc = None
        for crop_box, crop_index in observations.get(map_id, ()):
            crops = crops_for(crop_box)
            if not crops or crop_index < 0 or crop_index >= len(crops):
                continue
            score = identifier._score_one(
                crops[crop_index], entry["canvas"], (1.0,))
            if score is not None and (best_ncc is None or score > best_ncc):
                best_ncc = float(score)
        if best_ncc is not None:
            verified[map_id] = best_ncc

    verified_order = sorted(verified.items(), key=lambda kv: kv[1], reverse=True)
    trusted = [(map_id, score) for map_id, score in verified_order
               if score >= VERIFY_ACCEPT_SCORE]
    if trusted:
        final = [(map_id, score, best[map_id][1], best[map_id][2])
                 for map_id, score in trusted]
    else:
        final = [(map_id, best[map_id][0], best[map_id][1], best[map_id][2])
                 for map_id, _ in ordered]
    winner_score, winner_box = final[0][1], final[0][2]
    result = {
        "ok": True,
        "method": "fingerprint",
        "maps": [item[0] for item in final[:top_k]],
        "candidates": [
            {"map_id": map_id, "name": name,
             "conf": round(float(score), 4)}
            for map_id, score, _box, name in final[:top_k]
        ],
        "ms": round((time.perf_counter() - t0) * 1000, 1),
    }
    return winner_score, winner_box, result
