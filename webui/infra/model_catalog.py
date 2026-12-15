# -*- coding: utf-8 -*-
"""自动发现 resources/models 下的模型描述文件。

模型不再由代码写死：每个可选择的模型目录放一个 model.json，声明界面名称、
实际权重路径、推理设备和输入尺寸。检测与测谎共用这一套发现规则，资源包导入
后调用 refresh() 即可让新模型立即出现在界面上。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from infra import paths as apppaths

DESCRIPTOR_NAME = "model.json"
_CACHE = {}


def _normalise_roots(roots=None):
    """资源根优先，其次旧版数据根，最后源码/打包内的 models 目录。"""
    if roots is None:
        candidates = [
            Path(apppaths.resource_root()),
            Path(apppaths.legacy_resource_root()),
            Path(apppaths.RES_DIR).parent,
        ]
    else:
        candidates = [Path(root) for root in roots]
    result = []
    seen = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=False)
        except OSError:
            continue
        key = os.path.normcase(str(resolved))
        if key in seen:
            continue
        seen.add(key)
        result.append(candidate)
    return result


def _cache_key(kind, roots):
    return (kind, tuple(os.path.normcase(str(root.resolve(strict=False))) for root in roots))


def _read_descriptor(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _normalise_imgsz(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            height, width = int(value[0]), int(value[1])
        except (TypeError, ValueError):
            return None
        return (height, width) if height > 0 and width > 0 else None
    try:
        size = int(value)
    except (TypeError, ValueError):
        return None
    return (size, size) if size > 0 else None


def _resolve_model_path(descriptor, raw_path, models_root):
    text = str(raw_path or "").strip().replace("\\", "/")
    if not text:
        raise ValueError("model.json 缺少 path")
    candidate = Path(text)
    if candidate.is_absolute() or candidate.drive:
        raise ValueError("模型路径必须是相对路径")
    resolved = (descriptor.parent / candidate).resolve(strict=False)
    root = models_root.resolve(strict=False)
    if resolved != root and root not in resolved.parents:
        raise ValueError("模型路径超出 models 目录")
    return resolved, resolved.relative_to(root).as_posix()


def _is_available(path):
    try:
        if path.is_dir():
            xml = path / "best.xml"
            weights = path / "best.bin"
            return (xml.is_file() and xml.stat().st_size > 0
                    and weights.is_file() and weights.stat().st_size > 0)
        if path.is_file():
            if path.stat().st_size <= 0:
                return False
            if path.suffix.lower() == ".xml":
                weights = path.with_suffix(".bin")
                return weights.is_file() and weights.stat().st_size > 0
            return True
    except OSError:
        return False
    return False


def _parse_descriptor(descriptor, root):
    data = _read_descriptor(descriptor)
    if data is None or data.get("enabled") is False:
        return None
    models_root = root / "models"
    model_path, relative_path = _resolve_model_path(descriptor, data.get("path"), models_root)
    identifier = str(data.get("id") or descriptor.parent.name).strip()
    if not identifier:
        return None
    try:
        order = int(data.get("order", 100))
    except (TypeError, ValueError):
        order = 100
    try:
        conf = float(data["conf"]) if data.get("conf") is not None else None
    except (TypeError, ValueError):
        conf = None
    runtime = str(data.get("runtime") or "").strip().lower()
    if not runtime:
        runtime = "pytorch" if model_path.suffix.lower() == ".pt" else "openvino"
    try:
        descriptor_relative = descriptor.relative_to(root).as_posix()
    except ValueError:
        descriptor_relative = descriptor.as_posix()
    return {
        "id": identifier,
        "label": str(data.get("label") or identifier).strip(),
        "description": str(data.get("description") or "").strip(),
        "path": str(model_path),
        "dir": relative_path,
        "runtime": runtime,
        "device": str(data.get("device") or "cpu").strip(),
        "imgsz": _normalise_imgsz(data.get("imgsz")),
        "conf": conf,
        "order": order,
        "default": bool(data.get("default", False)),
        "available": _is_available(model_path),
        "descriptor": descriptor_relative,
        "source": str(root),
    }


def discover(kind, roots=None, refresh=False):
    """扫描 models/<kind>/**/model.json，返回按 order 排序的模型列表。"""
    if refresh:
        _CACHE.clear()
    candidates = _normalise_roots(roots)
    key = _cache_key(kind, candidates)
    if key in _CACHE:
        return [dict(item) for item in _CACHE[key]]

    entries = []
    seen = set()
    for root in candidates:
        base = root / "models" / kind
        if not base.is_dir():
            continue
        try:
            descriptors = sorted(base.rglob(DESCRIPTOR_NAME))
        except OSError:
            continue
        for descriptor in descriptors:
            try:
                entry = _parse_descriptor(descriptor, root)
            except (OSError, ValueError):
                continue
            if entry is None or entry["id"] in seen:
                continue
            seen.add(entry["id"])
            entries.append(entry)
    entries.sort(key=lambda item: (item["order"], item["label"], item["id"]))
    _CACHE[key] = entries
    return [dict(item) for item in entries]


def default_id(entries, preferred=None):
    """优先沿用当前配置，其次取描述文件标记的默认项，最后取排序第一项。"""
    identifiers = [entry["id"] for entry in entries]
    if preferred in identifiers:
        return preferred
    for entry in entries:
        if entry["default"]:
            return entry["id"]
    return identifiers[0] if identifiers else ""


def as_modes(entries, conf_default=None):
    """转换成 detector / lie 内部使用的模式字典。"""
    modes = {}
    for entry in entries:
        conf = entry["conf"] if entry["conf"] is not None else conf_default
        modes[entry["id"]] = {
            "dir": entry["dir"],
            "path": entry["path"],
            "label": entry["label"],
            "description": entry["description"],
            "device": entry["device"],
            "runtime": entry["runtime"],
            "imgsz": entry["imgsz"],
            "conf": conf,
            "available": entry["available"],
            "order": entry["order"],
            "default": entry["default"],
        }
    return modes


def runtime_path(mode):
    """Return the concrete model file passed to Ultralytics.

    New descriptors point directly at ``best.xml``. Directory descriptors from
    older resource packs remain readable and resolve to their ``best.xml``.
    """
    configured = mode.get("path") or mode.get("dir") or ""
    path = Path(configured)
    if not path.is_absolute():
        path = Path(apppaths.model_dir(configured))
    if path.is_dir():
        xml = path / "best.xml"
        if xml.is_file():
            return xml
    return path


def refresh(kind=None):
    """资源导入或描述文件更新后清缓存；不传 kind 清全部。"""
    if kind is None:
        _CACHE.clear()
        return
    for key in [key for key in _CACHE if key[0] == kind]:
        _CACHE.pop(key, None)