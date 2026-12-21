# -*- coding: utf-8 -*-
"""Resource pack validation, safe import, and status reporting."""
from __future__ import annotations

import os
import json
import math
import re
import shutil
import tempfile
import zipfile
import hashlib
from pathlib import Path, PurePosixPath

from infra import model_catalog
from infra import paths as apppaths

# 模型清单由 model.json 自动发现，这里只保留非模型类的必选资源。
MODEL_FILES = frozenset()
MODEL_DIRS = frozenset()
MAPDATA_PREFIX = "mapdata/"
NAVDATA_PREFIX = "navdata/"
MANIFEST = "manifest.json"
MINIMAP_FILE = "minimap.json"
ANNOTATIONS_FILE = "annotations.json"

# 怪物种类识别仍使用固定索引文件；检测模型按描述文件逐个校验。
REQUIRED_FILES = (
    ("models/monster_species/catalog.json", "怪物种类目录 catalog.json"),
    ("models/monster_species/prototypes.npy", "怪物种类特征 prototypes.npy"),
)

def resource_root():
    return apppaths.resource_root()


def models_root():
    return resource_root() / "models"


def mapdata_root():
    return resource_root() / "mapdata"


def navdata_root():
    return resource_root() / "navdata"


def _same_file(source, target):
    try:
        if source.stat().st_size != target.stat().st_size:
            return False

        def digest(path):
            value = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    value.update(chunk)
            return value.digest()

        return digest(source) == digest(target)
    except OSError:
        return False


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
    if name in ("mapdata", "navdata"):
        return None if is_dir else Path(name) / "root"
    if name.startswith(MAPDATA_PREFIX):
        if is_dir:
            return None
        parts = PurePosixPath(name).parts
        if len(parts) < 2:
            raise ValueError("unsupported entry: " + name)
        return Path(*parts)
    if name.startswith(NAVDATA_PREFIX):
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
    if not dst.exists():
        src.rename(dst)
        return
    backup = Path(tempfile.mkdtemp(prefix=f".{dst.name}.old-", dir=dst.parent))
    backup.rmdir()
    dst.rename(backup)
    try:
        src.rename(dst)
    except BaseException:
        if dst.exists():
            _remove_path(dst)
        backup.rename(dst)
        raise
    _remove_path(backup)


def _validate_merged_files(source, merged):
    """Verify every extracted file survived the copy/overlay stage."""
    for child in source.rglob("*"):
        if not child.is_file():
            continue
        relative = child.relative_to(source)
        target = merged / relative
        try:
            if not target.is_file() or target.stat().st_size != child.stat().st_size:
                raise OSError(f"地图资源合并校验失败：{relative}")
        except OSError as exc:
            raise OSError(f"地图资源合并校验失败：{relative}") from exc


def _merge_map_tree(src, dst, staging):
    """Overlay incoming map files onto the installed directory as one unit.

    Basic minimap and full navigation packs deliberately target the same map
    directory.  Replacing that directory would make the second import erase
    the first pack, so build the merged tree off to the side and only swap it
    in after every file has been copied and verified.
    """
    if dst.exists() and not dst.is_dir():
        raise ValueError(f"地图目标不是目录：{dst.name}")
    merged_root = staging / ".merged-mapdata"
    merged_root.mkdir(parents=True, exist_ok=True)
    merged = merged_root / dst.name
    if merged.exists():
        _remove_path(merged)
    if dst.exists():
        shutil.copytree(dst, merged)
    else:
        merged.mkdir(parents=True)
    for child in sorted(src.rglob("*"), key=lambda path: path.as_posix()):
        relative = child.relative_to(src)
        target = merged / relative
        if child.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif child.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(child, target)
    _validate_merged_files(src, merged)
    _replace_tree(merged, dst)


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
    installed = {"models": [], "mapdata": [], "navdata": []}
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

            for root_name, target_root in (
                ("mapdata", mapdata_root()), ("navdata", navdata_root()),
            ):
                staged_maps = staging / root_name
                if not staged_maps.is_dir():
                    continue
                target_root.mkdir(parents=True, exist_ok=True)
                for item in sorted(staged_maps.iterdir(), key=lambda p: p.name):
                    target = target_root / item.name
                    if item.is_file():
                        os.replace(item, target)
                        installed[root_name].append(item.name)
                    elif item.is_dir():
                        _merge_map_tree(item, target, staging)
                        installed[root_name].append(item.name + "/")
                    install_done += 1
                    _emit_progress(progress, "install", install_done, install_total)

        if not any(installed.values()):
            raise ValueError("no supported resources in zip")
        return installed
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _usable_file(path):
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _read_json_dict(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _minimap_meta(raw):
    if not isinstance(raw, dict) or not raw.get("file"):
        return None
    meta = dict(raw)
    meta.setdefault("sx", 1.0)
    meta.setdefault("sy", 1.0)
    try:
        for key in ("w", "h", "sx", "sy", "center_x", "center_y", "scale"):
            meta[key] = float(meta[key])
    except (KeyError, TypeError, ValueError):
        return None
    if (all(math.isfinite(meta[key]) for key in (
            "w", "h", "sx", "sy", "center_x", "center_y", "scale"))
            and all(meta[key] > 0 for key in ("w", "h", "sx", "sy", "scale"))):
        return meta
    return None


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


def _minimap_assets_ok(directory, meta):
    if meta is None:
        return False

    def resource_path(name):
        relative = Path(str(name or "").replace("\\", "/"))
        if (not relative.parts or relative.is_absolute()
                or ".." in relative.parts):
            return None
        return directory / relative

    image = resource_path(meta["file"])
    if image is None or not _usable_file(image):
        return False
    mask_file = meta.get("mask_file") or "minimap_mask.png"
    mask = resource_path(mask_file)
    if mask is None:
        return False
    return not mask.exists() or _usable_file(mask)


def _has_navigation_map(directory):
    return (_usable_file(directory / ANNOTATIONS_FILE)
            and (_usable_file(directory / "fullmap.png")
                 or _usable_file(directory / "fullmap_nobg.png")))


def _minimap_payload(directory, annotations):
    """Synthesize a standalone minimap.json from legacy annotations."""
    meta = _minimap_meta(annotations.get("minimap"))
    if meta is None:
        return None
    bx, by = _bbox_from_coord(annotations.get("coord"))
    meta.setdefault("bbox_x", bx)
    meta.setdefault("bbox_y", by)
    image = Path(str(meta.get("file") or "").replace("\\", "/"))
    if (not image.parts or image.is_absolute() or ".." in image.parts
            or not _usable_file(directory / image)):
        return None
    payload = dict(meta)
    payload.setdefault("map_id", directory.name)
    if annotations.get("name") and not payload.get("name"):
        payload["name"] = annotations["name"]
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def migrate_legacy_mapdata(root=None, nav_root=None):
    """Move full-map files out of legacy combined map directories.

    Existing installations keep minimap images under ``mapdata/<id>/`` and
    put navigation annotations and panorama files under ``navdata/<id>/``.
    The operation is idempotent. A map is only considered migrated after all
    target files exist and match their sources; failures are reported per map
    and leave the original files in place.
    """
    source_root = Path(root) if root is not None else mapdata_root()
    target_root = Path(nav_root) if nav_root is not None else navdata_root()
    result = {"migrated": [], "skipped": [], "failed": {}}
    try:
        directories = sorted(source_root.iterdir(), key=lambda path: path.name)
    except OSError:
        return result
    for directory in directories:
        if not directory.is_dir() or directory.is_symlink():
            continue
        if not _has_navigation_map(directory):
            continue
        target_dir = target_root / directory.name
        try:
            if target_dir.resolve() == directory.resolve():
                result["skipped"].append(directory.name)
                continue
        except OSError:
            pass
        annotations_path = directory / ANNOTATIONS_FILE
        fullmap = next((directory / name for name in ("fullmap.png", "fullmap_nobg.png")
                        if _usable_file(directory / name)), None)
        if fullmap is None:
            continue
        sources = (annotations_path, fullmap)
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            for source in sources:
                target = target_dir / source.name
                if target.exists():
                    if target.is_dir() or not _same_file(source, target):
                        raise OSError(f"目标文件冲突：{target}")
                else:
                    shutil.copy2(source, target)
            annotations = _read_json_dict(annotations_path) or {}
            mini_payload = _minimap_payload(directory, annotations)
            if mini_payload is not None:
                mini_path = directory / MINIMAP_FILE
                if mini_path.exists():
                    if mini_path.is_dir():
                        raise OSError(f"小地图元数据不是文件：{mini_path}")
                else:
                    mini_path.write_bytes(mini_payload)
            for source in sources:
                source.unlink()
            result["migrated"].append(directory.name)
        except OSError as exc:
            result["failed"][directory.name] = str(exc)
    return result


def _model_roots():
    return (resource_root(), apppaths.legacy_resource_root())


def _model_status():
    result = {}
    for kind in ("monster_detector", "lie_detector"):
        for entry in model_catalog.discover(kind, roots=_model_roots()):
            target = resource_root() / "models" / entry["dir"]
            result[f'{kind}:{entry["id"]}'] = {
                "installed": bool(entry["available"]),
                "target_installed": target.exists(),
                "path": entry["path"],
                "descriptor": entry["descriptor"],
                "kind": kind,
                "active": apppaths.model_dir(entry["dir"]),
            }
    return result


def _mapdata_status():
    root = mapdata_root()
    nav_root = navdata_root()
    annotated = 0
    navigation = 0
    usable = 0
    seen = set()
    for base, scan_basic in ((root, True), (nav_root, False)):
        try:
            directories = list(base.iterdir())
        except OSError:
            continue
        for directory in directories:
            if not directory.is_dir():
                continue
            try:
                key = directory.resolve()
            except OSError:
                key = directory
            if key in seen:
                continue
            seen.add(key)
            has_annotations = _usable_file(directory / ANNOTATIONS_FILE)
            if has_annotations:
                annotated += 1
            if scan_basic:
                direct = _read_json_dict(directory / MINIMAP_FILE)
                if direct is not None:
                    basic_ok = _minimap_assets_ok(directory, _minimap_meta(direct))
                else:
                    # Legacy packages keep minimap metadata in annotations.json.
                    # Avoid parsing every full-map JSON at startup; their standard
                    # image name is enough to validate the required basic files.
                    basic_ok = (has_annotations
                                and _usable_file(directory / "minimap.png"))
                if basic_ok:
                    usable += 1
            if has_annotations and _has_navigation_map(directory):
                navigation += 1
    active = Path(apppaths.mapdata_dir())
    return {
        "installed": usable > 0 or annotated > 0
        or apppaths.imported_mapdata_dir() is not None
        or apppaths.imported_navdata_dir() is not None,
        "target_installed": usable > 0,
        "path": str(root),
        "active": str(active),
        "navigation_path": str(nav_root),
        "navigation_active": str(apppaths.navdata_dir()),
        "annotated_maps": annotated,
        "usable_maps": usable,
        "navigation_maps": navigation,
    }


def validate():
    """Check the AppData resource root and the paths used by runtime modules.

    The returned structure is intentionally data-only: the launcher and WebUI can
    render every missing item without importing YOLO, OpenVINO, or map loaders.
    """
    root = resource_root()
    missing = []
    issues = []
    references = {"models": {}, "mapdata": {}, "navdata": {}}

    for kind in ("monster_detector", "lie_detector"):
        entries = model_catalog.discover(kind, roots=_model_roots(), refresh=True)
        if not entries:
            missing.append(f"models/{kind}/model.json")
            issues.append({
                "path": f"models/{kind}/model.json",
                "label": f"{kind} 模型描述文件",
                "reason": "missing_model_descriptor",
            })
            continue
        for entry in entries:
            active = Path(apppaths.model_dir(entry["dir"]))
            try:
                references_ok = (bool(entry["available"])
                                 and active.resolve() == Path(entry["path"]).resolve())
            except OSError:
                references_ok = False
            references["models"][f'{kind}:{entry["id"]}'] = references_ok
            if not references_ok:
                missing.append(entry["descriptor"])
                missing.append("models/" + entry["dir"])
                issues.append({
                    "path": entry["descriptor"],
                    "label": entry["label"],
                    "reason": "runtime_path_mismatch" if active.exists() else "missing_or_empty",
                    "active": str(active),
                })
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
    if map_status["usable_maps"] <= 0:
        missing.append("mapdata/<地图编号>/minimap.json")
        issues.append({
            "path": "mapdata/<地图编号>/minimap.json",
            "label": "小地图基础资源",
            "reason": "missing",
        })
        references["mapdata"]["loaded"] = False
    else:
        expected = mapdata_root()
        try:
            references["mapdata"]["loaded"] = Path(apppaths.mapdata_dir()).resolve() == expected.resolve()
        except OSError:
            references["mapdata"]["loaded"] = False
    references["mapdata"]["navigation"] = map_status["navigation_maps"] > 0
    references["navdata"]["loaded"] = references["mapdata"]["navigation"]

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
