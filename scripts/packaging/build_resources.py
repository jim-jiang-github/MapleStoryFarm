# -*- coding: utf-8 -*-
"""Build the optional model and map resource zip for the AppData resources directory."""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from infra import paths as apppaths

OUTPUT = ROOT / "dist" / "MapleStoryFarm-resources.zip"
SOURCE_ROOT = None
# 模型目录由 model.json 决定，打包时自动收集描述文件及其指向的权重。
SKIP_NAMES = {"__pycache__", ".DS_Store", "Thumbs.db"}


def _skip(path: Path) -> bool:
    return path.name in SKIP_NAMES or path.suffix.lower() == ".tmp"


def source_root(path=None):
    """Prefer the migrated resource root, with repo sources for development/tests."""
    candidate = Path(path or SOURCE_ROOT) if (path or SOURCE_ROOT) else None
    if candidate is not None:
        return candidate
    if (ROOT / "models").is_dir() and (ROOT / "mapdata").is_dir():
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
    return sorted(entries)


def collect_files(root=None):
    root = source_root(root)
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
                        files.append((child, archive_name))
        else:
            archive_name = f"models/{name}"
            if archive_name not in seen:
                seen.add(archive_name)
                files.append((src, archive_name))

    map_root = root / "mapdata"
    if not map_root.is_dir():
        raise SystemExit(f"missing mapdata resource: {map_root}")
    for child in sorted(map_root.rglob("*")):
        if child.is_file() and not _skip(child):
            archive_name = f"mapdata/{child.relative_to(map_root).as_posix()}"
            if archive_name not in seen:
                seen.add(archive_name)
                files.append((child, archive_name))
    return files


def build(output: Path, root=None):
    root = source_root(root)
    files = collect_files(root)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "kind": "MapleStoryFarm resources",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "models": discover_model_entries(root),
        "mapdata_files": sum(1 for _, name in files if name.startswith("mapdata/")),
        "total_files": len(files),
    }
    total = 0
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        for src, name in files:
            archive.write(src, name)
            total += src.stat().st_size
    print(f"resource zip: {output}")
    print(f"files: {len(files)}  source bytes: {total / 1048576:.1f} MB")
    print(f"zip bytes: {output.stat().st_size / 1048576:.1f} MB")


def main():
    parser = argparse.ArgumentParser(description="Build MapleStoryFarm resource zip")
    parser.add_argument("--output", default=str(OUTPUT), help="output zip path")
    args = parser.parse_args()
    build(args.output)


if __name__ == "__main__":
    main()