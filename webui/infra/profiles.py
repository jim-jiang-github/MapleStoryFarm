"""角色配置目录与当前角色选择。"""

import filecmp
import json
import re
import shutil
import threading
import uuid
from pathlib import Path

from infra import jsonstore

_lock = threading.RLock()
_ID = re.compile(r"^[0-9a-f]{32}$")
_DEFAULT_LIE_CONF = {
    "auto": True,
    "save_frames": True,
    "stop_bot_on_fail": True,
    "alarm": True,
    "release_hotkey": "Ctrl+Alt+F12",
}

_DEFAULT_DATA_ITEMS = (
    "botconf.json",
    "botconf.json.tmp",
    "captureconf.json",
    "captureconf.json.tmp",
    "charconf.json",
    "chartpl.png",
    "debug_frames",
    "detconf.json",
    "detconf.json.tmp",
    "lieconf.json",
    "lieconf.json.tmp",
    "masks.json",
    "masks.json.tmp",
    "navdbg.json",
    "navdbg.json.tmp",
    "ui.json",
    "ui.json.tmp",
)


def _read(root):
    file = Path(root) / "profiles.json"
    if not file.exists():
        return {"selected": "default", "profiles": {"default": "默认角色"}}
    data = json.loads(file.read_text(encoding="utf-8"))
    profiles = data["profiles"]
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("角色配置列表无效")
    if any(
        (key != "default" and not _ID.fullmatch(key)) or not isinstance(name, str)
        for key, name in profiles.items()
    ):
        raise ValueError("角色配置列表无效")
    if data["selected"] not in profiles:
        raise ValueError("选中的角色不存在")
    return data


def read(root):
    with _lock:
        return _read(root)


def directory(root, profile_id):
    if profile_id != "default" and not _ID.fullmatch(profile_id):
        raise ValueError("角色编号无效")
    return Path(root) / "profiles" / profile_id


def _move_legacy_item(source, destination, backup):
    if source.is_dir() and destination.is_dir():
        for item in source.iterdir():
            _move_legacy_item(item, destination / item.name, backup / item.name)
        source.rmdir()
    elif not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
    elif (
        source.is_file()
        and destination.is_file()
        and filecmp.cmp(source, destination, shallow=False)
    ):
        source.unlink()
    else:
        if backup.exists():
            backup = backup.with_name(f"{backup.name}.legacy-{uuid.uuid4().hex}")
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(backup))
        print(f"[profiles] legacy config conflict preserved at {backup}")


def ensure_default_directory(root):
    """Put legacy root-level default-profile data into its character folder."""
    root = Path(root)
    default_dir = directory(root, "default")
    if "default" not in _read(root)["profiles"]:
        return default_dir
    default_dir.mkdir(parents=True, exist_ok=True)
    legacy_backup = default_dir / "_legacy_root"
    for name in _DEFAULT_DATA_ITEMS:
        source = root / name
        if source.exists():
            _move_legacy_item(source, default_dir / name, legacy_backup / name)
    return default_dir


def create(root, name):
    name = name.strip()
    if not name or len(name) > 40:
        raise ValueError("角色名称须为 1 到 40 个字符")
    with _lock:
        data = _read(root)
        if name in data["profiles"].values():
            raise ValueError("角色名称已存在")
        profile_id = uuid.uuid4().hex
        profile_dir = directory(root, profile_id)
        profile_dir.mkdir(parents=True, exist_ok=False)
        jsonstore.write_json(profile_dir / "lieconf.json", dict(_DEFAULT_LIE_CONF))
        data["profiles"][profile_id] = name
        jsonstore.write_json(Path(root) / "profiles.json", data)
        return profile_id


def delete(root, profile_id):
    with _lock:
        data = _read(root)
        if profile_id not in data["profiles"]:
            raise ValueError("角色不存在")
        if data["selected"] == profile_id:
            raise ValueError("当前选中的角色不能删除")
        target = directory(root, profile_id)
        if target.is_dir():
            shutil.rmtree(target)
        del data["profiles"][profile_id]
        jsonstore.write_json(Path(root) / "profiles.json", data)


def select(root, profile_id):
    with _lock:
        data = _read(root)
        if profile_id not in data["profiles"]:
            raise ValueError("角色不存在")
        if not directory(root, profile_id).is_dir():
            raise FileNotFoundError("角色配置目录不存在")
        data["selected"] = profile_id
        jsonstore.write_json(Path(root) / "profiles.json", data)
