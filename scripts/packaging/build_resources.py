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
MODEL_ENTRIES = (
    "monster_detector/amd_nvidia_gpu",
    "monster_detector/cpu_int8",
    "monster_detector/intel_gpu_fp16",
    "lie_detector/amd_nvidia_gpu",
    "lie_detector/cpu_int8",
    "lie_detector/intel_gpu_fp16",
    "monster_species",
)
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


def collect_files(root=None):
    root = source_root(root)
    files = []
    for name in MODEL_ENTRIES:
        src = root / "models" / name
        if not src.exists():
            raise SystemExit(f"missing model resource: {src}")
        if src.is_dir():
            for child in sorted(src.rglob("*")):
                if child.is_file() and not _skip(child):
                    files.append((child, f"models/{name}/{child.relative_to(src).as_posix()}"))
        else:
            files.append((src, f"models/{name}"))

    map_root = root / "mapdata"
    if not map_root.is_dir():
        raise SystemExit(f"missing mapdata resource: {map_root}")
    for child in sorted(map_root.rglob("*")):
        if child.is_file() and not _skip(child):
            files.append((child, f"mapdata/{child.relative_to(map_root).as_posix()}"))
    return files


def build(output: Path, root=None):
    files = collect_files(root)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "kind": "MapleStoryFarm resources",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "models": list(MODEL_ENTRIES),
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