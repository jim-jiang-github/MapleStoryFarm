# -*- coding: utf-8 -*-
"""Lightweight minimap metadata and image helpers.

Unlike :mod:`nav.mapdata`, this module does not require a full-map
annotation or foothold data.  A minimap resource may describe itself in a
standalone ``minimap.json`` file.  Existing packages that keep ``minimap``
inside ``annotations.json`` remain readable without migration.
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MINIMAP_FILE = "minimap.json"
ANNOTATIONS_FILE = "annotations.json"
MINIMAP_MASK_FILE = "minimap_mask.png"


def _unique_roots(roots):
    unique = []
    seen = set()
    for root in roots:
        try:
            key = str(root.resolve()).lower()
        except OSError:
            key = str(root).lower()
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def _roots_for(subdir):
    """Return candidate roots for one resource subdirectory.

    TIMESAVER_MAPDATA_DIR stays authoritative for legacy combined packs.
    TIMESAVER_NAVDATA_DIR can point a standalone tool at a dedicated navigation
    pack without changing the basic minimap root.
    """
    if subdir == "navdata":
        configured = os.environ.get("TIMESAVER_NAVDATA_DIR", "").strip()
        if configured:
            return [Path(configured)]
    configured = os.environ.get("TIMESAVER_MAPDATA_DIR", "").strip()
    if configured:
        return [Path(configured)]
    roots = []
    data_dir = os.environ.get("TIMESAVER_DATA_DIR", "").strip()
    if data_dir:
        roots.extend((Path(data_dir) / "resources" / subdir,
                      Path(data_dir) / subdir))
        roots.append(ROOT / subdir)
    else:
        for key in ("APPDATA", "LOCALAPPDATA"):
            base = os.environ.get(key, "").strip()
            if base:
                roots.extend((Path(base) / "TimeSaver" / "resources" / subdir,
                              Path(base) / "TimeSaver" / subdir))
        roots.append(ROOT / subdir)
    return _unique_roots(roots)


def _mapdata_roots():
    return _roots_for("mapdata")


def _navdata_roots():
    """Dedicated navigation roots first, then legacy combined mapdata roots."""
    roots = _roots_for("navdata")
    explicit = (os.environ.get("TIMESAVER_NAVDATA_DIR", "").strip()
                or os.environ.get("TIMESAVER_MAPDATA_DIR", "").strip())
    if explicit:
        return roots
    return _unique_roots(roots + _mapdata_roots())


def _directory_has_minimap_marker(directory):
    if not directory.is_dir():
        return False
    if not ((directory / MINIMAP_FILE).is_file()
            or (directory / ANNOTATIONS_FILE).is_file()):
        return False
    return load_minimap_meta(directory) is not None


def _has_minimap_marker(root):
    try:
        return any(_directory_has_minimap_marker(directory)
                   for directory in Path(root).iterdir())
    except OSError:
        return False


def _has_navigation_marker(root):
    try:
        return any(has_navigation(directory)
                   for directory in Path(root).iterdir() if directory.is_dir())
    except OSError:
        return False


def _active_root(marker, roots=None, fallback=None, explicit=False):
    roots = _roots_for("mapdata") if roots is None else roots
    if explicit:
        return roots[0]
    for root in roots:
        if marker(root):
            return root
    return fallback if fallback is not None else (ROOT / "mapdata")


def minimap_root():
    """Return the root carrying standalone or legacy minimap resources."""
    return _active_root(
        _has_minimap_marker, _mapdata_roots(), ROOT / "mapdata",
        explicit=bool(os.environ.get("TIMESAVER_MAPDATA_DIR", "").strip()))


def navigation_root():
    """Return dedicated navdata first, with legacy mapdata as fallback."""
    explicit = bool(os.environ.get("TIMESAVER_NAVDATA_DIR", "").strip()
                    or os.environ.get("TIMESAVER_MAPDATA_DIR", "").strip())
    return _active_root(
        _has_navigation_marker, _navdata_roots(), ROOT / "mapdata",
        explicit=explicit)


def mapdata_root():
    """Backward-compatible root containing either resource kind."""
    explicit_map = bool(os.environ.get("TIMESAVER_MAPDATA_DIR", "").strip())
    parts = ((_mapdata_roots(), _navdata_roots()) if explicit_map
             else (_navdata_roots(), _mapdata_roots()))
    roots = _unique_roots(parts[0] + parts[1])
    return _active_root(
        lambda root: _has_minimap_marker(root) or _has_navigation_marker(root),
        roots, ROOT / "mapdata",
        explicit=explicit_map or bool(os.environ.get("TIMESAVER_NAVDATA_DIR", "").strip()))


def _read_json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _normalise_meta(raw, *, map_id=None, name=None):
    if not isinstance(raw, dict) or not raw.get("file"):
        return None
    meta = dict(raw)
    if map_id is not None and not meta.get("map_id"):
        meta["map_id"] = str(map_id)
    if name and not meta.get("name"):
        meta["name"] = name
    meta.setdefault("sx", 1.0)
    meta.setdefault("sy", 1.0)
    meta.setdefault("bbox_x", 0.0)
    meta.setdefault("bbox_y", 0.0)
    for key in ("w", "h", "sx", "sy", "center_x", "center_y", "scale"):
        try:
            value = float(meta[key])
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        if key in ("w", "h", "sx", "sy", "scale") and value <= 0:
            return None
        meta[key] = value
    for key in ("bbox_x", "bbox_y"):
        try:
            value = float(meta[key])
        except (KeyError, TypeError, ValueError):
            value = 0.0
        meta[key] = value if math.isfinite(value) else 0.0
    return meta


def _bbox_from_coord(coord):
    """从 annotations.json 的 world_to_minimap 说明中恢复画布裁剪偏移。"""
    if not isinstance(coord, dict):
        return 0.0, 0.0
    text = coord.get("world_to_minimap")
    if not isinstance(text, str):
        return 0.0, 0.0
    match = re.search(
        r"\)\s*\*\s*\([^)]*\)\s*-\s*\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*"
        r"([-+]?\d+(?:\.\d+)?)\s*\)", text)
    if not match:
        return 0.0, 0.0
    try:
        return float(match.group(1)), float(match.group(2))
    except ValueError:
        return 0.0, 0.0


def _fill_bbox_from_annotations(meta, map_id):
    if not map_id or (meta.get("bbox_x") or meta.get("bbox_y")):
        return meta
    # Only inspect this map's annotation file. Calling navigation_root() here
    # scans the whole resource tree to choose an active root, and metadata is
    # loaded once per minimap during fingerprint builds/index refreshes.
    for root in _navdata_roots():
        for name in _candidate_names(map_id):
            annotations = _read_json(Path(root) / name / ANNOTATIONS_FILE)
            if not annotations:
                continue
            bx, by = _bbox_from_coord(annotations.get("coord"))
            if bx or by:
                meta["bbox_x"] = bx
                meta["bbox_y"] = by
                return meta
    return meta


def load_minimap_meta(directory, *, map_id=None, name=None):
    """Load minimap metadata from ``minimap.json`` or legacy annotations.

    ``minimap.json`` wins when both exist.  The returned dictionary always
    contains the transform fields and a file name; ``name`` and ``map_id`` are
    populated when available so lightweight map identification can still
    display a useful label.
    """
    directory = Path(directory)
    direct = _read_json(directory / MINIMAP_FILE)
    if direct is not None:
        meta = _normalise_meta(direct, map_id=map_id or directory.name,
                               name=name or direct.get("name"))
        if meta is not None:
            return _fill_bbox_from_annotations(meta, map_id or directory.name)
    annotations = _read_json(directory / ANNOTATIONS_FILE)
    if annotations is None:
        return None
    raw = annotations.get("minimap")
    meta = _normalise_meta(raw, map_id=map_id or directory.name,
                           name=name or annotations.get("name"))
    if meta is not None and not meta.get("name") and annotations.get("name"):
        meta["name"] = annotations.get("name")
    return _fill_bbox_from_annotations(meta, map_id or directory.name)


def _candidate_names(map_id):
    raw = str(map_id).strip()
    names = [raw]
    if raw.isdigit():
        names.extend((raw.zfill(9), str(int(raw))))
    return list(dict.fromkeys(name for name in names if name))


def _resource_file(directory, name):
    relative = Path(str(name or "").replace("\\", "/"))
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        return None
    return Path(directory) / relative


def minimap_dir(map_id, root=None):
    """Resolve a map number to a directory carrying a usable minimap."""
    base = Path(root) if root is not None else minimap_root()
    names = _candidate_names(map_id)
    for name in names:
        directory = base / name
        if has_minimap(directory):
            return directory
    return base / (names[0] if names else str(map_id))


def has_navigation(directory):
    """Whether a directory has parseable full-map navigation annotations."""
    directory = Path(directory)
    annotations = _read_json(directory / ANNOTATIONS_FILE)
    return (isinstance(annotations, dict)
            and isinstance(annotations.get("fullmap"), dict)
            and isinstance(annotations.get("footholds"), list)
            and bool(annotations.get("footholds"))
            and ((directory / "fullmap.png").is_file()
                 or (directory / "fullmap_nobg.png").is_file()))


def navigation_dir(map_id, root=None):
    """Resolve a map number to a directory carrying navigation annotations."""
    base = Path(root) if root is not None else navigation_root()
    names = _candidate_names(map_id)
    for name in names:
        directory = base / name
        if has_navigation(directory):
            return directory
    return base / (names[0] if names else str(map_id))


def has_minimap(directory):
    """Whether a directory has usable minimap metadata and image files."""
    directory = Path(directory)
    meta = load_minimap_meta(directory)
    if meta is None:
        return False
    try:
        image = _resource_file(directory, meta["file"])
        if image is None:
            return False
        if not image.is_file() or image.stat().st_size <= 0:
            return False
        mask_name = meta.get("mask_file") or MINIMAP_MASK_FILE
        mask = _resource_file(directory, mask_name)
        if mask is None:
            return False
        if mask.exists() and mask.stat().st_size <= 0:
            return False
    except OSError:
        return False
    return True


def iter_minimap_dirs(root=None):
    """Yield sorted map directories that carry minimap metadata."""
    base = Path(root) if root is not None else minimap_root()
    try:
        children = sorted(base.iterdir(), key=lambda path: path.name)
    except OSError:
        return
    for directory in children:
        if directory.is_dir() and has_minimap(directory):
            yield directory


def iter_navigation_dirs(root=None):
    """Yield sorted map directories that carry navigation annotations."""
    base = Path(root) if root is not None else navigation_root()
    try:
        children = sorted(base.iterdir(), key=lambda path: path.name)
    except OSError:
        return
    for directory in children:
        if directory.is_dir() and has_navigation(directory):
            yield directory


def load_minimap(directory, source):
    """Read a minimap image and return ``(bgr, alpha)``.

    ``source`` may be a metadata dictionary or a file name.  Legacy packages
    with an alpha channel in ``minimap.png`` and newer packages with an
    explicit ``minimap_mask.png`` both produce the same normalized result.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None, None
    directory = Path(directory)
    if isinstance(source, dict):
        file_name = source.get("file")
        mask_name = source.get("mask_file") or MINIMAP_MASK_FILE
    else:
        file_name = source
        mask_name = MINIMAP_MASK_FILE
    if not file_name:
        return None, None
    image_path = _resource_file(directory, file_name)
    if image_path is None:
        return None, None
    src = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if src is None:
        return None, None
    if src.ndim == 2:
        src = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
    alpha = src[:, :, 3].copy() if src.shape[2] == 4 else None
    bgr = np.ascontiguousarray(src[:, :, :3])
    mask_path = _resource_file(directory, mask_name)
    if mask_path is None:
        return None, None
    mask = (cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask_path.is_file() else None)
    if mask is not None:
        if mask.shape[:2] != bgr.shape[:2]:
            mask = cv2.resize(mask, (bgr.shape[1], bgr.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        alpha = mask if alpha is None else cv2.min(alpha, mask)
    if alpha is None:
        alpha = np.full(bgr.shape[:2], 255, np.uint8)
    return bgr, alpha
