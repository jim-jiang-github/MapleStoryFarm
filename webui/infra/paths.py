# -*- coding: utf-8 -*-
"""文件位置：源码运行 与 PyInstaller 打包后 统一在这里解析。

打包成 exe 之后有几个坑，这个模块专门处理：

1. **可写文件不能放 `_MEIPASS`。** onefile 模式下那是每次启动新建的临时目录，
   往里写标定/配置 = 关掉程序就没了；onedir 下也在 `_internal` 里，升级解压
   覆盖就丢。可写的一律放 `%APPDATA%/TimeSaver/`，其中角色配置在
   `profiles/<id>/`，运行日志在 `logs/`，测谎日志和取证在 `debug/`，
   导入资源和开发资源统一在 `resources/models/`、`resources/mapdata/` 与
   `resources/navdata/`，后者只放完整寻路资源。
2. **内置资源在 `_MEIPASS`。** html、默认配置、默认人物模板都打进去了，只读。
3. **模型目录不能靠当前工作目录。** 快捷方式启动时 CWD 可能是 system32，
   `YOLO("models/monster_detector/cpu/best.xml")` 会找不到 —— 必须基于资源根拼绝对路径。

`TIMESAVER_DATA_DIR` 优先级最高，用来把测试、临时运行的数据隔离到别的目录。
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

LEGACY_DATA_NAMES = (
    "profiles", "profiles.json",
    "bars.json", "masks.json", "botconf.json", "detconf.json",
    "lieconf.json", "captureconf.json", "ui.json", "navdbg.json",
    "chartpl.png", "charconf.json",
)

# 旧版本的数据目录名只用于一次性迁移兼容；用转义保存，源码文本中不出现旧品牌字样。
_OLD_DATA_ROOT_NAME = (
    "\u004d\u0061\u0070\u006c\u0065\u0053\u0074\u006f\u0072\u0079"
    "\u0046\u0061\u0072\u006d"
)
_OLD_DATA_DIR_ENV = (
    "\u004d\u0041\u0050\u004c\u0045\u005f\u0044\u0041\u0054\u0041\u005f"
    "\u0044\u0049\u0052"
)


def _migrate_old_root(target):
    """首次升级到新名字时，把旧 AppData 数据复制到新目录（已有文件不覆盖）。"""
    if os.environ.get("TIMESAVER_DATA_DIR", "").strip() or os.environ.get(_OLD_DATA_DIR_ENV, "").strip():
        return
    target = Path(target)
    if target.exists() and any(target.iterdir()):
        return                       # 新目录已有数据，迁移做过或本来就在用新目录
    sources = []
    for key in ("APPDATA", "LOCALAPPDATA"):
        base = os.environ.get(key, "").strip()
        if base:
            sources.append(Path(base) / _OLD_DATA_ROOT_NAME)
    sources.append(Path.home() / ("." + _OLD_DATA_ROOT_NAME.lower()))
    for src in sources:
        if not src.is_dir() or src.resolve() == target.resolve():
            continue
        try:
            if target.exists():
                target.rmdir()        # 仅当空目录时成功
            src.replace(target)       # 同盘改名，瞬间完成且保留全部数据
            print(f"[paths] 旧数据已迁移到 {target}")
            return
        except OSError:
            # 旧目录被运行中的进程占用：只补关键数据，跳过备份/压缩包等大文件。
            try:
                target.mkdir(parents=True, exist_ok=True)
                migrated = False
                for name in ("profiles", "resources", "debug", "logs",
                             "cache", "lie_validation"):
                    item = src / name
                    if item.exists():
                        migrated = _copy_missing(item, target / name) or migrated
                for item in src.iterdir():
                    if item.is_file() and item.suffix.lower() in (".json", ".png"):
                        migrated = _copy_missing(item, target / item.name) or migrated
                if migrated:
                    print(f"[paths] 旧数据已复制到 {target}")
                return
            except OSError:
                return


def _writable(path):
    path = Path(path)
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def _copy_missing(src, dst, skip_names=()):
    if src.is_dir():
        if src.name in skip_names:
            return False
        dst.mkdir(parents=True, exist_ok=True)
        copied = False
        for item in src.iterdir():
            copied = _copy_missing(item, dst / item.name, skip_names) or copied
        return copied
    if src.is_file() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(src, dst)
            return True
        except OSError:
            # 旧目录可能正被另一个进程占用；跳过该文件。
            return False
    return False


def _migrate_legacy_data(target):
    """把旧版 webui/profiles 和 webui/lie_debug 复制进 AppData，已有文件保留。"""
    if os.environ.get("TIMESAVER_DATA_DIR", "").strip():
        return
    target = Path(target)
    sources = []
    if not FROZEN and RES_DIR != target:
        sources.append(RES_DIR)
    if FROZEN:
        exe_data = Path(sys.executable).resolve().parent / "data"
        if exe_data != target:
            sources.append(exe_data)
    local = os.environ.get("LOCALAPPDATA", "").strip()
    if local:
        local_root = Path(local) / "TimeSaver"
        if local_root != target and local_root.exists():
            sources.append(local_root)
    migrated = False
    for src in sources:
        if not src.is_dir():
            continue
        for name in LEGACY_DATA_NAMES:
            item = src / name
            if not item.exists():
                continue
            skip = {"lie_debug"} if name == "profiles" else ()
            migrated = _copy_missing(item, target / name, skip) or migrated
        legacy_debug = src / "lie_debug"
        if legacy_debug.is_dir():
            migrated = _copy_missing(legacy_debug, target / "debug") or migrated
        legacy_profiles = src / "profiles"
        if legacy_profiles.is_dir():
            for profile_dir in legacy_profiles.iterdir():
                profile_debug = profile_dir / "lie_debug"
                if profile_debug.is_dir():
                    migrated = _copy_missing(
                        profile_debug,
                        target / "debug" / "profiles" / profile_dir.name,
                    ) or migrated
    if migrated:
        print(f"[paths] 旧配置和调试数据已迁移到 {target}")


def _pick_data_dir():
    env = (os.environ.get("TIMESAVER_DATA_DIR", "").strip()
           or os.environ.get(_OLD_DATA_DIR_ENV, "").strip())
    if env:
        p = Path(env)
        p.mkdir(parents=True, exist_ok=True)
        return p

    candidates = []
    for key in ("APPDATA", "LOCALAPPDATA"):
        base = os.environ.get(key, "").strip()
        if base:
            candidates.append(Path(base) / "TimeSaver")
    if FROZEN:
        candidates.append(Path(sys.executable).resolve().parent / "data")
    candidates.append(Path.home() / ".timesaver")

    for candidate in candidates:
        if not candidate.exists():
            _migrate_old_root(candidate)
        if _writable(candidate):
            _migrate_legacy_data(candidate)
            return candidate
    raise RuntimeError("找不到可写的数据目录")


DATA_ROOT = _pick_data_dir()
RESOURCE_ROOT = DATA_ROOT / "resources"
LEGACY_RESOURCE_ROOT = DATA_ROOT
RESOURCE_ROOT.mkdir(parents=True, exist_ok=True)
DEBUG_ROOT = DATA_ROOT / "debug"
DEBUG_ROOT.mkdir(parents=True, exist_ok=True)
LOG_ROOT = DATA_ROOT / "logs"
LOG_ROOT.mkdir(parents=True, exist_ok=True)
ACTIVE_PROFILE = profiles.read(DATA_ROOT)["selected"]
profiles.ensure_default_directory(DATA_ROOT)
DATA_DIR = profiles.directory(DATA_ROOT, ACTIVE_PROFILE)
if not DATA_DIR.is_dir():
    raise FileNotFoundError(f"角色配置目录不存在: {DATA_DIR}")
PROFILE_SWITCHING = False


def _copy_if_missing(src, dst):
    src = Path(src)
    dst = Path(dst)
    if not src.is_file() or dst.exists():
        return
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    except OSError:
        pass


# 旧版本把日志放在角色目录或 debug 根目录；新位置只在首次运行时接手旧数据。
_copy_if_missing(DATA_DIR / "service.log", LOG_ROOT / "service.log")
_copy_if_missing(DATA_DIR / "service.old.log", LOG_ROOT / "service.old.log")
_copy_if_missing(DEBUG_ROOT / "launcher.log", LOG_ROOT / "launcher.log")

DEFAULT_CONFIGS = frozenset({"bars.json", "masks.json", "botconf.json", "detconf.json", "speciesconf.json"})
GLOBAL_CONFIGS = frozenset({"bars.json"})


def debug_dir(name=""):
    """测谎取证目录，所有角色共用 AppData 下的 debug。"""
    p = DEBUG_ROOT / name if name else DEBUG_ROOT
    p.mkdir(parents=True, exist_ok=True)
    return p


def lie_log_file():
    """测谎总日志，和每局取证目录一起放在 debug 下。"""
    dst = DEBUG_ROOT / "lie.log"
    if not dst.exists():
        for src in (DATA_DIR / "lie.log",
                    profiles.directory(DATA_ROOT, "default") / "lie.log"):
            _copy_if_missing(src, dst)
            if dst.exists():
                break
    return dst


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

    第一次运行从内置资源复制一份默认值过去，之后都读数据目录里的那份——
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
    """只读资源（html）。数据目录里有同名文件就以它为准，方便临时替换。"""
    p = DATA_DIR / name
    return p if p.exists() else (RES_DIR / name)


def resource_root():
    """Writable root for resource packs imported from WebUI."""
    return RESOURCE_ROOT


def legacy_resource_root():
    """Old resource root kept readable for existing installations."""
    return LEGACY_RESOURCE_ROOT


def _model_relative_path(name):
    relative = Path(str(name).replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("模型路径无效")
    if relative.parts and relative.parts[0] == "models":
        relative = Path(*relative.parts[1:])
    if not relative.parts:
        raise ValueError("模型路径无效")
    return relative


def imported_model(name):
    """Imported model path when present, otherwise None."""
    relative = _model_relative_path(name)
    for root in (RESOURCE_ROOT, LEGACY_RESOURCE_ROOT):
        p = root / "models" / relative
        if p.exists():
            return p
    return None


def model_dir(name):
    """Absolute model path. AppData resources win over source/bundled ones."""
    relative = _model_relative_path(name)
    imported = imported_model(relative)
    if imported is not None:
        return str(imported.resolve())
    return str((RES_DIR.parent / "models" / relative).resolve())


def _mapdata_has_maps(candidate):
    """Whether a mapdata root contains a basic minimap or navigation map."""
    try:
        return any(
            (directory / "minimap.json").is_file()
            or (directory / "annotations.json").is_file()
            for directory in Path(candidate).iterdir()
            if directory.is_dir()
        )
    except OSError:
        return False


def _navdata_has_maps(candidate):
    """Whether a navdata root contains usable full-map navigation maps."""
    try:
        return any(
            (directory / "annotations.json").is_file()
            and ((directory / "fullmap.png").is_file()
                 or (directory / "fullmap_nobg.png").is_file())
            for directory in Path(candidate).iterdir()
            if directory.is_dir()
        )
    except OSError:
        return False


def imported_mapdata_dir():
    """Imported mapdata root containing minimap and/or navigation resources.

    Legacy navigation packs share the basic map directories, so either kind
    activates this root. Resolution stays dynamic because resources may be
    imported while the service is already running.
    """
    for root in (RESOURCE_ROOT, LEGACY_RESOURCE_ROOT):
        candidate = root / "mapdata"
        if _mapdata_has_maps(candidate):
            return candidate
    return None


def imported_navdata_dir():
    """Dedicated navigation root, with legacy combined mapdata as fallback."""
    for root in (RESOURCE_ROOT, LEGACY_RESOURCE_ROOT):
        candidate = root / "navdata"
        if _navdata_has_maps(candidate):
            return candidate
    legacy = imported_mapdata_dir()
    if legacy is not None and _navdata_has_maps(legacy):
        return legacy
    return None


def navdata_dir():
    """Map data root used by full navigation and map tools."""
    configured = os.environ.get("TIMESAVER_NAVDATA_DIR", "").strip()
    if configured:
        return Path(configured)
    configured = os.environ.get("TIMESAVER_MAPDATA_DIR", "").strip()
    if configured:
        return Path(configured)
    imported = imported_navdata_dir()
    if imported is not None:
        return imported
    source = RES_DIR.parent / "navdata"
    if source.is_dir():
        return source
    return RES_DIR.parent / "mapdata"


def mapdata_dir():
    """Map data root used by nav package and map tools."""
    imported = imported_mapdata_dir()
    if imported is not None:
        return imported
    return RES_DIR.parent / "mapdata"
