# -*- coding: utf-8 -*-
"""Optional resource packs: safe import and status reporting."""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from infra import paths as apppaths

MODEL_FILES = frozenset({"best.pt", "best_ft3.pt"})
MODEL_DIRS = frozenset({"best_int8_openvino_model", "best_fp16_openvino_model", "monster_species"})
MAPDATA_PREFIX = "mapdata/"
MANIFEST = "manifest.json"


def resource_root():
    return apppaths.resource_root()


def models_root():
    return resource_root() / "models"


def mapdata_root():
    return resource_root() / "mapdata"


def _normalize(name):
    name = name.replace("\\", "/")
    if not name or "\x00" in name:
        raise ValueError("invalid entry name")
    if name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        raise ValueError("absolute path is not allowed: " + name)
    parts = PurePosixPath(name).parts
    if any(part in ("..", ".") for part in parts):
        raise ValueError("path traversal is not allowed: " + name)
    return "/".join(parts)


def _classify(name, is_dir):
    if name == MANIFEST and not is_dir:
        return None
    if not is_dir and any(name == "models/" + item for item in MODEL_FILES):
        return Path(*PurePosixPath(name).parts)
    for directory in sorted(MODEL_DIRS):
        prefix = "models/" + directory
        if name == prefix:
            if is_dir:
                return None
            raise ValueError("unsupported entry: " + name)
        if name.startswith(prefix + "/"):
            return Path(*PurePosixPath(name).parts)
    if name == "mapdata":
        return None if is_dir else Path("mapdata") / "root"
    if name.startswith(MAPDATA_PREFIX):
        return Path(*PurePosixPath(name).parts)
    raise ValueError("unsupported entry: " + name)


def _replace_tree(src, dst):
    backup = dst.with_name(dst.name + ".old")
    if backup.exists():
        shutil.rmtree(backup)
    if not dst.exists():
        src.rename(dst)
        return
    dst.rename(backup)
    try:
        src.rename(dst)
    except BaseException:
        backup.rename(dst)
        raise
    shutil.rmtree(backup)


def import_zip(fileobj):
    """Install supported entries from a resource zip. Returns installed names."""
    base = resource_root()
    base.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".resource-import-", dir=base))
    installed = {"models": [], "mapdata": []}
    try:
        with zipfile.ZipFile(fileobj) as archive:
            infos = archive.infolist()
            if not infos:
                raise ValueError("empty resource zip")
            for info in infos:
                name = _normalize(info.filename)
                mode = (info.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    raise ValueError("symlink is not allowed: " + name)
                rel = _classify(name, info.is_dir())
                if rel is None or info.is_dir():
                    continue
                out = staging / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as src, out.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)

        staged_models = staging / "models"
        if staged_models.is_dir():
            target_models = models_root()
            target_models.mkdir(parents=True, exist_ok=True)
            for item in sorted(staged_models.iterdir(), key=lambda p: p.name):
                target = target_models / item.name
                if item.is_file():
                    os.replace(item, target)
                    installed["models"].append(item.name)
                elif item.is_dir():
                    _replace_tree(item, target)
                    installed["models"].append(item.name + "/")

        staged_mapdata = staging / "mapdata"
        if staged_mapdata.is_dir():
            target_mapdata = mapdata_root()
            target_mapdata.mkdir(parents=True, exist_ok=True)
            for item in sorted(staged_mapdata.iterdir(), key=lambda p: p.name):
                target = target_mapdata / item.name
                if item.is_file():
                    os.replace(item, target)
                    installed["mapdata"].append(item.name)
                elif item.is_dir():
                    _replace_tree(item, target)
                    installed["mapdata"].append(item.name + "/")

        if not installed["models"] and not installed["mapdata"]:
            raise ValueError("no supported resources in zip")
        return installed
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def status():
    models = {}
    for name in sorted(MODEL_FILES | MODEL_DIRS):
        target = models_root() / name
        legacy = apppaths.legacy_resource_root() / "models" / name
        models[name] = {
            "installed": target.exists() or legacy.exists(),
            "path": str(target),
            "active": apppaths.model_dir(name),
        }
    map_active = Path(apppaths.mapdata_dir())
    return {
        "root": str(resource_root()),
        "models": models,
        "mapdata": {
            "installed": apppaths.imported_mapdata_dir() is not None,
            "path": str(mapdata_root()),
            "active": str(map_active),
        },
    }
