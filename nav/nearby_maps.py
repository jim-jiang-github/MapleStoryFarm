# -*- coding: utf-8 -*-
"""Cached neighbour lookup for fast minimap re-identification.

Newer WzToolkit exports include explicit ``prev_map`` / ``next_map`` and
``prev_maps`` / ``next_maps`` derived from portals. Older packs fall back to
reading ``portals`` directly plus nearby numeric map IDs.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from .minidata import minimap_dir, navigation_root

_INDEX_LOCK = threading.Lock()
_INDEX_CACHE = {}


def _normalise(map_id):
    raw = str(map_id or "").strip()
    return raw.zfill(9) if raw.isdigit() else raw


def _signature(root):
    try:
        dirs = [entry for entry in root.iterdir() if entry.is_dir()]
        stamps = []
        for directory in dirs:
            path = directory / "annotations.json"
            try:
                stamps.append(path.stat().st_mtime_ns)
            except OSError:
                continue
        return (str(root), len(dirs), sum(stamps))
    except OSError:
        return (str(root), 0, 0)


def _build_index(root):
    outgoing = {}
    incoming = {}
    explicit_next = {}
    explicit_prev = {}
    if root.is_dir():
        for directory in root.iterdir():
            path = directory / "annotations.json"
            if not path.is_file():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            current = _normalise(data.get("map_id") or directory.name)
            if not current:
                continue
            current_num = int(current) if current.isdigit() else -1
            targets = []
            for portal in data.get("portals") or []:
                if not isinstance(portal, dict):
                    continue
                try:
                    target = int(portal.get("target_map"))
                except (TypeError, ValueError):
                    continue
                if target <= 0 or target >= 999999999 or target == current_num:
                    continue
                tid = _normalise(target)
                if tid not in targets:
                    targets.append(tid)
                incoming.setdefault(tid, []).append(current)
            if targets:
                outgoing[current] = targets
            for key, store in (("next_maps", explicit_next),
                               ("prev_maps", explicit_prev)):
                values = data.get(key)
                if isinstance(values, list) and values:
                    store[current] = [_normalise(v) for v in values if _normalise(v)]
            single = data.get("next_map")
            if single:
                ordered = [current] + explicit_next.get(current, [])
                explicit_next[current] = list(dict.fromkeys(ordered))[1:]
            single = data.get("prev_map")
            if single:
                ordered = [current] + explicit_prev.get(current, [])
                explicit_prev[current] = list(dict.fromkeys(ordered))[1:]
    return {"signature": _signature(root),
            "outgoing": outgoing, "incoming": incoming,
            "explicit_next": explicit_next, "explicit_prev": explicit_prev}


def _index(root=None):
    root = Path(root) if root is not None else navigation_root()
    signature = _signature(root)
    with _INDEX_LOCK:
        cached = _INDEX_CACHE.get(str(root))
        if cached is not None and cached["signature"] == signature:
            return cached
        index = _build_index(root)
        _INDEX_CACHE[str(root)] = index
        return index


def invalidate_cache():
    with _INDEX_LOCK:
        _INDEX_CACHE.clear()


def numeric_neighbours(map_id, radius=3):
    """Nearby IDs inside the same five-digit area prefix."""
    mid = _normalise(map_id)
    if not mid.isdigit() or len(mid) < 5:
        return []
    prefix = mid[:5]
    number = int(mid)
    out = []
    for offset in range(1, radius + 1):
        for candidate in (number + offset, number - offset):
            text = str(candidate).zfill(len(mid))
            if text[:5] == prefix and (minimap_dir(text)).is_dir():
                out.append(text)
    return out


def neighbour_map_ids(map_id, limit=12, root=None):
    """Ordered candidate IDs for a fast match around ``map_id``."""
    current = _normalise(map_id)
    if not current:
        return []
    index = _index(root)
    ordered = [current]

    def add(items, cap=None):
        added = 0
        for item in items:
            mid = _normalise(item)
            if not mid or mid in ordered or not (minimap_dir(mid)).is_dir():
                continue
            ordered.append(mid)
            added += 1
            if cap is not None and added >= cap:
                break

    add((index["explicit_next"].get(current) or [])[:6])
    add((index["explicit_prev"].get(current) or [])[:6])
    add((index["outgoing"].get(current) or [])[:6])
    add((index["incoming"].get(current) or [])[:6])
    add(numeric_neighbours(current))
    return ordered[:limit]
