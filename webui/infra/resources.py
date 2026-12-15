# -*- coding: utf-8 -*-
"""Resource pack validation, safe import, and status reporting."""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from infra import paths as apppaths

MODEL_FILES = frozenset({
    "monster_detector/amd_nvidia_gpu/best.pt",
    "lie_detector/amd_nvidia_gpu/best.pt",
})
MODEL_DIRS = frozenset({
    "monster_detector/cpu_int8",
    "monster_detector/intel_gpu_fp16",
    "lie_detector/cpu_int8",
    "lie_detector/intel_gpu_fp16",
    "monster_species",
})
MAPDATA_PREFIX = "mapdata/"
MANIFEST = "manifest.json"

# 这些文件分别由识别、测谎、怪物种类和不同推理设备直接读取。
REQUIRED_FILES = (
    ("models/monster_detector/amd_nvidia_gpu/best.pt", "AMD / NVIDIA 显卡怪物检测模型"),
    ("models/monster_detector/cpu_int8/best_openvino_model/best.xml", "CPU 怪物检测模型 best.xml"),
    ("models/monster_detector/cpu_int8/best_openvino_model/best.bin", "CPU 怪物检测模型 best.bin"),
    ("models/monster_detector/cpu_int8/best_openvino_model/metadata.yaml", "CPU 怪物检测模型 metadata.yaml"),
    ("models/monster_detector/intel_gpu_fp16/best_openvino_model/best.xml", "Intel 显卡怪物检测模型 best.xml"),
    ("models/monster_detector/intel_gpu_fp16/best_openvino_model/best.bin", "Intel 显卡怪物检测模型 best.bin"),
    ("models/monster_detector/intel_gpu_fp16/best_openvino_model/metadata.yaml", "Intel 显卡怪物检测模型 metadata.yaml"),
    ("models/lie_detector/amd_nvidia_gpu/best.pt", "AMD / NVIDIA 显卡测谎模型 best.pt"),
    ("models/lie_detector/cpu_int8/best_openvino_model/best.xml", "CPU 测谎模型 best.xml"),
    ("models/lie_detector/cpu_int8/best_openvino_model/best.bin", "CPU 测谎模型 best.bin"),
    ("models/lie_detector/cpu_int8/best_openvino_model/metadata.yaml", "CPU 测谎模型 metadata.yaml"),
    ("models/lie_detector/intel_gpu_fp16/best_openvino_model/best.xml", "Intel 显卡测谎模型 best.xml"),
    ("models/lie_detector/intel_gpu_fp16/best_openvino_model/best.bin", "Intel 显卡测谎模型 best.bin"),
    ("models/lie_detector/intel_gpu_fp16/best_openvino_model/metadata.yaml", "Intel 显卡测谎模型 metadata.yaml"),
    ("models/monster_species/catalog.json", "怪物种类目录 catalog.json"),
    ("models/monster_species/prototypes.npy", "怪物种类特征 prototypes.npy"),
)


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


def _strip_resource_folder(name, is_dir):
    """Accept packs built by zipping the complete resources directory."""
    if name == "resources":
        if is_dir:
            return None
        raise ValueError("unsupported entry: " + name)
    prefix = "resources/"
    if name.startswith(prefix):
        return name[len(prefix):]
    return name


def _classify(name, is_dir):
    if name == MANIFEST and not is_dir:
        return None
    if name == "models":
        return None if is_dir else Path("models") / "root"
    if name.startswith("models/"):
        if is_dir:
            return None
        parts = PurePosixPath(name).parts
        if len(parts) < 2:
            raise ValueError("unsupported entry: " + name)
        return Path(*parts)
    if name == "mapdata":
        return None if is_dir else Path("mapdata") / "root"
    if name.startswith(MAPDATA_PREFIX):
        if is_dir:
            return None
        parts = PurePosixPath(name).parts
        if len(parts) < 2:
            raise ValueError("unsupported entry: " + name)
        return Path(*parts)
    raise ValueError("unsupported entry: " + name)


def _remove_path(path):
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _replace_tree(src, dst):
    backup = dst.with_name(dst.name + ".old")
    if backup.exists():
        _remove_path(backup)
    if not dst.exists():
        src.rename(dst)
        return
    dst.rename(backup)
    try:
        src.rename(dst)
    except BaseException:
        backup.rename(dst)
        raise
    _remove_path(backup)


def _emit_progress(progress, stage, done, total):
    if progress is not None:
        progress(stage, max(0, int(done)), max(0, int(total)))


def import_zip(fileobj, progress=None):
    """Install supported entries from a resource zip. Returns installed names.

    ``progress`` is called as ``progress(stage, done, total)`` with the stages
    ``inspect``, ``extract`` and ``install``.  Both root-layout packs and packs
    made by compressing the complete ``resources`` folder are supported.
    """
    base = resource_root()
    base.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".resource-import-", dir=base))
    installed = {"models": [], "mapdata": []}
    try:
        with zipfile.ZipFile(fileobj) as archive:
            infos = archive.infolist()
            if not infos:
                raise ValueError("empty resource zip")

            _emit_progress(progress, "inspect", 0, len(infos))
            selected = []
            install_units = set()
            for index, info in enumerate(infos, 1):
                raw_name = _normalize(info.filename)
                mode = (info.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    raise ValueError("symlink is not allowed: " + raw_name)
                name = _strip_resource_folder(raw_name, info.is_dir())
                if name is None:
                    _emit_progress(progress, "inspect", index, len(infos))
                    continue
                rel = _classify(name, info.is_dir())
                if rel is not None and not info.is_dir():
                    selected.append((info, rel))
                    root = rel.parts[0]
                    unit = rel.parts[1] if len(rel.parts) > 1 else rel.name
                    install_units.add((root, unit))
                _emit_progress(progress, "inspect", index, len(infos))

            extract_total = sum(max(0, info.file_size) for info, _rel in selected)
            extract_done = 0
            _emit_progress(progress, "extract", 0, extract_total)
            for info, rel in selected:
                out = staging / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as src, out.open("wb") as dst:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        dst.write(chunk)
                        extract_done += len(chunk)
                        _emit_progress(progress, "extract", extract_done, extract_total)
            _emit_progress(progress, "extract", extract_total, extract_total)

            install_done = 0
            install_total = len(install_units)
            _emit_progress(progress, "install", 0, install_total)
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
                    install_done += 1
                    _emit_progress(progress, "install", install_done, install_total)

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
                    install_done += 1
                    _emit_progress(progress, "install", install_done, install_total)

        if not installed["models"] and not installed["mapdata"]:
            raise ValueError("no supported resources in zip")
        return installed
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _usable_file(path):
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _model_status():
    result = {}
    for name in sorted(MODEL_FILES | MODEL_DIRS):
        target = models_root() / name
        legacy = apppaths.legacy_resource_root() / "models" / name
        result[name] = {
            "installed": target.exists() or legacy.exists(),
            "target_installed": target.exists(),
            "path": str(target),
            "active": apppaths.model_dir(name),
        }
    return result


def _mapdata_status():
    root = mapdata_root()
    annotated = 0
    usable = 0
    try:
        for directory in root.iterdir():
            if not directory.is_dir():
                continue
            if _usable_file(directory / "annotations.json"):
                annotated += 1
                if (_usable_file(directory / "minimap.png")
                        and (_usable_file(directory / "fullmap.png")
                             or _usable_file(directory / "fullmap_nobg.png"))):
                    usable += 1
    except OSError:
        pass
    active = Path(apppaths.mapdata_dir())
    return {
        "installed": annotated > 0 or apppaths.imported_mapdata_dir() is not None,
        "target_installed": annotated > 0,
        "path": str(root),
        "active": str(active),
        "annotated_maps": annotated,
        "usable_maps": usable,
    }


def validate():
    """Check the AppData resource root and the paths used by runtime modules.

    The returned structure is intentionally data-only: the launcher and WebUI can
    render every missing item without importing YOLO, OpenVINO, or map loaders.
    """
    root = resource_root()
    missing = []
    issues = []
    references = {"models": {}, "mapdata": {}}

    for relative, label in REQUIRED_FILES:
        target = root / Path(relative)
        ok = _usable_file(target)
        active = Path(apppaths.model_dir(relative))
        try:
            references_ok = ok and active.resolve() == target.resolve()
        except OSError:
            references_ok = False
        references["models"][relative] = references_ok
        if not ok:
            missing.append(relative)
            issues.append({"path": relative, "label": label, "reason": "missing_or_empty"})
        elif not references_ok:
            missing.append(relative)
            issues.append({
                "path": relative,
                "label": label,
                "reason": "runtime_path_mismatch",
                "active": str(active),
            })

    map_status = _mapdata_status()
    if map_status["annotated_maps"] <= 0:
        missing.append("mapdata/<地图编号>/annotations.json")
        issues.append({
            "path": "mapdata/<地图编号>/annotations.json",
            "label": "导航地图标注数据",
            "reason": "missing",
        })
        references["mapdata"]["loaded"] = False
    else:
        expected = mapdata_root()
        try:
            references["mapdata"]["loaded"] = Path(apppaths.mapdata_dir()).resolve() == expected.resolve()
        except OSError:
            references["mapdata"]["loaded"] = False

    ready = not missing and all(references["models"].values()) and references["mapdata"]["loaded"]
    return {
        "ok": ready,
        "ready": ready,
        "root": str(root),
        "missing": missing,
        "issues": issues,
        "models": _model_status(),
        "mapdata": map_status,
        "references": references,
    }


def status():
    """Backward-compatible resource status plus the startup validation result."""
    return validate()
