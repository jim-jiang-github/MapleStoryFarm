# -*- coding: utf-8 -*-
"""文件位置：源码运行 与 PyInstaller 打包后 统一在这里解析。

打包成 exe 之后有几个坑，这个模块专门处理：

1. **可写文件不能放 `_MEIPASS`。** onefile 模式下那是每次启动新建的临时目录，
   往里写标定/配置 = 关掉程序就没了；onedir 下也在 `_internal` 里，升级解压
   覆盖就丢。所以可写的一律放 exe 旁边的 `data/`。
2. **内置资源在 `_MEIPASS`。** html、默认配置、默认人物模板都打进去了，只读。
3. **模型目录不能靠当前工作目录。** 快捷方式启动时 CWD 可能是 system32，
   `YOLO("models/model_int8_fast_openvino_model")` 会找不到 —— 必须基于资源根拼绝对路径。

源码运行时 `RES_DIR == DATA_ROOT == webui/`；运行数据放在对应角色的
`profiles/<id>/` 目录。
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from infra import profiles

FROZEN = bool(getattr(sys, "frozen", False))

if FROZEN:
    # --add-data "webui;webui" → _MEIPASS/webui
    RES_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "webui"
else:
    RES_DIR = Path(__file__).resolve().parent.parent      # webui/


def _pick_data_dir():
    """exe 旁边放 data/；那里不可写（比如装在 Program Files）就退到用户目录。

    MAPLE_DATA_DIR 环境变量优先级最高：无头自测（tests/test_headless.py）用它把
    配置/标定/日志全部指到临时目录，跑多少遍都不会碰仓库里真实的那几份 json。
    """
    env = os.environ.get("MAPLE_DATA_DIR", "").strip()
    if env:
        p = Path(env)
        p.mkdir(parents=True, exist_ok=True)
        return p
    if not FROZEN:
        return RES_DIR
    cand = Path(sys.executable).resolve().parent / "data"
    try:
        cand.mkdir(parents=True, exist_ok=True)
        probe = cand / ".write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return cand
    except OSError:
        fallback = (
            Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "MapleStoryFarm"
        )
        fallback.mkdir(parents=True, exist_ok=True)
        print(f"[paths] {cand} 不可写，配置改放 {fallback}")
        return fallback


DATA_ROOT = _pick_data_dir()
ACTIVE_PROFILE = profiles.read(DATA_ROOT)["selected"]
profiles.ensure_default_directory(DATA_ROOT)
DATA_DIR = profiles.directory(DATA_ROOT, ACTIVE_PROFILE)
if not DATA_DIR.is_dir():
    raise FileNotFoundError(f"角色配置目录不存在: {DATA_DIR}")
PROFILE_SWITCHING = False

DEFAULT_CONFIGS = frozenset({"bars.json", "masks.json", "botconf.json", "detconf.json"})
GLOBAL_CONFIGS = frozenset({"bars.json"})


def set_profile_switching(value):
    global PROFILE_SWITCHING
    PROFILE_SWITCHING = bool(value)


def activate_profile(profile_id):
    """Update the active writable directory without restarting the service."""
    global ACTIVE_PROFILE, DATA_DIR
    data = profiles.read(DATA_ROOT)
    if profile_id not in data["profiles"]:
        raise ValueError("角色不存在")
    directory = profiles.directory(DATA_ROOT, profile_id)
    if not directory.is_dir():
        raise FileNotFoundError(f"角色配置目录不存在: {directory}")
    ACTIVE_PROFILE = profile_id
    DATA_DIR = directory


def default_config_file(name):
    """打包内的只读配置模板。"""
    if name not in DEFAULT_CONFIGS:
        raise ValueError(f"未知的默认配置: {name}")
    return RES_DIR / "defaults" / name


def data_file(name):
    """可写文件（配置/标定/模板）。

    第一次运行从内置资源复制一份默认值过去，之后都读 data/ 里的那份——
    升级 exe 不会把用户标定好的血条、屏蔽区冲掉。
    """
    dst = DATA_DIR / name
    if not dst.exists():
        if ACTIVE_PROFILE != "default" and name in {"charconf.json", "chartpl.png"}:
            return dst
        src = default_config_file(name) if name in DEFAULT_CONFIGS else RES_DIR / name
        if name in DEFAULT_CONFIGS and not src.is_file():
            raise FileNotFoundError(f"默认配置不存在: {src}")
        if src.exists() and src.resolve() != dst.resolve():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    return dst


def global_data_file(name):
    """全角色共享的可写配置。

    状态条颜色/坐标属于客户端 UI，换角色不会变，所以放在 DATA_ROOT 下。
    旧版本把它存在角色目录，第一次运行时迁移当前角色的那份，避免丢标定。
    """
    if name not in GLOBAL_CONFIGS:
        raise ValueError(f"未知的全局配置: {name}")
    dst = DATA_ROOT / name
    if dst.exists():
        return dst
    src = DATA_DIR / name
    if not src.exists() and ACTIVE_PROFILE != "default":
        src = profiles.directory(DATA_ROOT, "default") / name
    if not src.exists():
        src = default_config_file(name)
        if not src.is_file():
            raise FileNotFoundError(f"默认配置不存在: {src}")
    if src.resolve() != dst.resolve():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    return dst


def res_file(name):
    """只读资源（html）。data/ 里有同名文件就以它为准，方便临时替换。"""
    p = DATA_DIR / name
    return p if p.exists() else (RES_DIR / name)


def model_dir(name):
    """模型目录的绝对路径。源码=项目根/xxx，打包=_MEIPASS/xxx。"""
    return str((RES_DIR.parent / name).resolve())
