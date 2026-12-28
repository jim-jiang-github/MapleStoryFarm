# -*- coding: utf-8 -*-
"""Build separate basic and navigation resource packs for AppData."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from infra import paths as apppaths

OUTPUT = ROOT / "dist" / "TimeSaver-resources-base.zip"
SOURCE_ROOT = None
# 模型目录由 model.json 决定，打包时自动收集描述文件及其指向的权重。
SKIP_NAMES = {"__pycache__", ".DS_Store", "Thumbs.db"}
AUXILIARY_MODEL_ENTRIES = ("lie_detector/temporal",)


def _skip(path: Path) -> bool:
    return path.name in SKIP_NAMES or path.suffix.lower() == ".tmp"


def source_root(path=None):
    """Prefer the migrated resource root, with repo sources for development/tests."""
    candidate = Path(path or SOURCE_ROOT) if (path or SOURCE_ROOT) else None
    if candidate is not None:
        return candidate
    if ((ROOT / "models").is_dir()
            and ((ROOT / "mapdata").is_dir() or (ROOT / "navdata").is_dir())):
        return ROOT
    return Path(apppaths.resource_root())


def _model_entry_for_path(models_root, descriptor, raw_path):
    text = str(raw_path or "").strip().replace("\\", "/")
    if not text:
        raise SystemExit(f"model.json 缺少 path: {descriptor}")
    candidate = Path(text)
    if candidate.is_absolute() or candidate.drive:
        raise SystemExit(f"模型路径必须是相对路径: {descriptor}")
    resolved = (descriptor.parent / candidate).resolve()
    root = models_root.resolve()
    if resolved != root and root not in resolved.parents:
        raise SystemExit(f"模型路径超出 models 目录: {descriptor}")
    relative = resolved.relative_to(root)
    if resolved.is_dir():
        return relative.as_posix()
    return relative.parent.as_posix() if relative.parent.parts else relative.as_posix()


def discover_model_entries(root):
    """返回描述文件目录、权重目录和怪物种类资源，全部相对于 models/。"""
    models_root = root / "models"
    entries = set()
    if models_root.is_dir():
        for descriptor in sorted(models_root.rglob("model.json")):
            entries.add(descriptor.parent.relative_to(models_root).as_posix())
            try:
                data = json.loads(descriptor.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise SystemExit(f"无效的 model.json: {descriptor} ({exc})")
            if not isinstance(data, dict):
                raise SystemExit(f"无效的 model.json: {descriptor}")
            entries.add(_model_entry_for_path(models_root, descriptor, data.get("path")))
    species = models_root / "monster_species"
    if species.is_dir():
        entries.add("monster_species")
    for relative in AUXILIARY_MODEL_ENTRIES:
        if (models_root / relative).is_dir():
            entries.add(relative)
    return sorted(entries)


def _collect_model_files(root):
    files = []
    seen = set()
    for name in discover_model_entries(root):
        src = root / "models" / name
        if not src.exists():
            raise SystemExit(f"missing model resource: {src}")
        if src.is_dir():
            for child in sorted(src.rglob("*")):
                if child.is_file() and not _skip(child):
                    archive_name = f"models/{name}/{child.relative_to(src).as_posix()}"
                    if archive_name not in seen:
                        seen.add(archive_name)
                        files.append((child, archive_name, None))
        else:
            archive_name = f"models/{name}"
            if archive_name not in seen:
                seen.add(archive_name)
                files.append((src, archive_name, None))
    return files


def _read_dict(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _safe_relative(name):
    relative = Path(str(name or "").replace("\\", "/"))
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        return None
    return relative


def _minimap_meta(directory):
    direct = _read_dict(directory / "minimap.json")
    annotations = _read_dict(directory / "annotations.json") or {}
    for raw in (direct, annotations.get("minimap")):
        if not isinstance(raw, dict) or not raw.get("file"):
            continue
        meta = dict(raw)
        for key, fallback in (("sx", 1.0), ("sy", 1.0),
                              ("map_id", directory.name),
                              ("name", annotations.get("name", ""))):
            if meta.get(key) in (None, ""):
                meta[key] = fallback
        try:
            for key in ("w", "h", "center_x", "center_y", "scale"):
                meta[key] = float(meta[key])
            for key in ("sx", "sy"):
                meta[key] = float(meta[key])
        except (KeyError, TypeError, ValueError):
            continue
        if (any(not math.isfinite(meta[key]) for key in (
                "w", "h", "sx", "sy", "center_x", "center_y", "scale"))
                or any(meta[key] <= 0 for key in ("w", "h", "sx", "sy", "scale"))):
            continue
        relative = _safe_relative(meta["file"])
        if relative is None or not (directory / relative).is_file():
            continue
        meta["file"] = relative.as_posix()
        mask_name = meta.get("mask_file") or "minimap_mask.png"
        mask_relative = _safe_relative(mask_name)
        mask_path = directory / mask_relative if mask_relative is not None else None
        if mask_path is not None and mask_path.is_file():
            meta["mask_file"] = mask_relative.as_posix()
        else:
            meta.pop("mask_file", None)
        if raw is annotations.get("minimap"):
            bx, by = _bbox_from_coord(annotations.get("coord"))
            meta.setdefault("bbox_x", bx)
            meta.setdefault("bbox_y", by)
        return meta


def _bbox_from_coord(coord):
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
    return None


def _collect_basic_map_files(root):
    map_root = root / "mapdata"
    if not map_root.is_dir():
        raise SystemExit(f"missing mapdata resource: {map_root}")
    files = []
    seen = set()

    def add(src, archive_name, payload=None):
        if archive_name in seen:
            return
        seen.add(archive_name)
        files.append((src, archive_name, payload))

    for directory in sorted(map_root.iterdir(), key=lambda path: path.name):
        if not directory.is_dir():
            continue
        meta = _minimap_meta(directory)
        if meta is None:
            continue
        prefix = f"mapdata/{directory.name}"
        for key in ("file", "mask_file"):
            relative = meta.get(key)
            if not relative:
                continue
            relative_path = _safe_relative(relative)
            if relative_path is None:
                continue
            source = directory / relative_path
            if source.is_file():
                add(source, f"{prefix}/{relative}")
        payload = json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8")
        add(None, f"{prefix}/minimap.json", payload)
    return files


def _collect_navigation_map_files(root):
    map_root = root / "navdata"
    if not map_root.is_dir():
        map_root = root / "mapdata"
    if not map_root.is_dir():
        raise SystemExit(f"missing mapdata resource: {map_root}")
    files = []
    seen = set()
    for directory in sorted(map_root.iterdir(), key=lambda path: path.name):
        if not directory.is_dir():
            continue
        annotations = _read_dict(directory / "annotations.json")
        if annotations is None:
            continue
        if (not isinstance(annotations.get("fullmap"), dict)
                or not isinstance(annotations.get("footholds"), list)
                or not annotations["footholds"]):
            continue
        fullmap = next((directory / name for name in ("fullmap.png", "fullmap_nobg.png")
                        if (directory / name).is_file()), None)
        if fullmap is None:
            continue
        prefix = f"navdata/{directory.name}"
        for source, archive_name in (
            (directory / "annotations.json", f"{prefix}/annotations.json"),
            (fullmap, f"{prefix}/{fullmap.name}"),
        ):
            if archive_name not in seen:
                seen.add(archive_name)
                files.append((source, archive_name, None))
    return files


def collect_files(root=None):
    """Return physical basic-pack files as legacy ``(source, name)`` pairs."""
    root = source_root(root)
    return [(src, name) for src, name, payload in
            _collect_model_files(root) + _collect_basic_map_files(root)
            if payload is None]


def _write_pack(output, files, manifest):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        for src, name, payload in files:
            if payload is not None:
                archive.writestr(name, payload)
                total += len(payload)
            else:
                archive.write(src, name)
                total += src.stat().st_size
    print(f"resource zip: {output}")
    print(f"files: {len(files)}  source bytes: {total / 1048576:.1f} MB")
    print(f"zip bytes: {output.stat().st_size / 1048576:.1f} MB")


def _navigation_path(base):
    suffix = base.suffix or ".zip"
    stem = base.stem
    if stem.endswith("-base"):
        return base.with_name(stem[:-5] + "-navigation" + suffix)
    return base.with_name(stem + "-navigation" + suffix)


def build(output=None, root=None, navigation_output=None):
    root = source_root(root)
    base_output = Path(output) if output is not None else (
        ROOT / "dist" / "TimeSaver-resources-base.zip")
    nav_output = (Path(navigation_output) if navigation_output is not None
                  else _navigation_path(base_output))
    basic_files = _collect_model_files(root) + _collect_basic_map_files(root)
    navigation_files = _collect_navigation_map_files(root)
    created = datetime.now(timezone.utc).isoformat()
    _write_pack(base_output, basic_files, {
        "kind": "TimeSaver basic resources",
        "created_at": created,
        "models": discover_model_entries(root),
        "mapdata_files": sum(1 for _, name, _payload in basic_files
                             if name.startswith("mapdata/")),
        "total_files": len(basic_files),
    })
    _write_pack(nav_output, navigation_files, {
        "kind": "TimeSaver navigation resources",
        "created_at": created,
        "navdata_files": len(navigation_files),
        "total_files": len(navigation_files),
    })
    return {"base": base_output, "navigation": nav_output}


def main():
    parser = argparse.ArgumentParser(description="Build TimeSaver resource packs")
    parser.add_argument("--output", default=None,
                        help="basic pack zip path (default: dist/TimeSaver-resources-base.zip)")
    parser.add_argument("--navigation-output", default=None,
                        help="navigation pack zip path (default: derived from --output)")
    args = parser.parse_args()
    build(args.output, navigation_output=args.navigation_output)


if __name__ == "__main__":
    main()
