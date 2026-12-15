# -*- coding: utf-8 -*-
"""Build the debug-mode video simulator when its source has changed."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "tools" / "input_simulator.py"
BUILD_SCRIPT = Path(__file__).resolve()
DIST_ROOT = ROOT / "dist"
DIST_DIR = DIST_ROOT / "MapleStoryFarmSimulator"
EXE = DIST_DIR / "MapleStoryFarmSimulator.exe"
WORK_DIR = ROOT / "build" / "simulator"
SPEC_DIR = ROOT / "build" / "simulator-spec"
BUILD_DIST = ROOT / "build" / "simulator-dist"
BUILD_DIR = BUILD_DIST / "MapleStoryFarmSimulator"


def source_mtime():
    files = [SOURCE, BUILD_SCRIPT]
    return max(path.stat().st_mtime for path in files if path.exists())


def is_up_to_date():
    return EXE.is_file() and EXE.stat().st_mtime >= source_mtime()


def build():
    if not SOURCE.is_file():
        raise SystemExit(f"missing simulator source: {SOURCE}")
    try:
        import PyInstaller.__main__
    except ImportError:
        raise SystemExit(
            "PyInstaller is not installed. Run: pip install pyinstaller"
        )

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_DIST.mkdir(parents=True, exist_ok=True)
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    print(f"Building simulator: {SOURCE}")
    PyInstaller.__main__.run([
        str(SOURCE),
        "--name", "MapleStoryFarmSimulator",
        "--icon", str(ROOT / "assets" / "maplestoryfarm.ico"),
        "--onedir",
        "--windowed",
        "--noconfirm",
        "--distpath", str(BUILD_DIST),
        "--workpath", str(WORK_DIR),
        "--specpath", str(SPEC_DIR),
        "--paths", str(ROOT / "tools"),
        # tkinterdnd2 自带 PyInstaller hook，会一并收集 tkdnd 的 Tcl 脚本和 DLL。
        "--hidden-import", "tkinterdnd2",
        # 拖入 .pt 权重后要在模拟窗体里直接推理。模型类和 NMS 都是运行时按需
        # 导入，静态分析看不见；torchvision 必须整包收，否则会缺 _C_stable.pyd。
        "--collect-all", "ultralytics",
        "--collect-all", "torchvision",
    ])
    built_exe = BUILD_DIR / "MapleStoryFarmSimulator.exe"
    if not built_exe.is_file():
        raise SystemExit(f"build finished but exe is missing: {EXE}")

    # Only replace build outputs. Videos and other user files in dist/ stay put.
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    for item in BUILD_DIR.iterdir():
        target = DIST_DIR / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)
    if not EXE.is_file():
        raise SystemExit(f"build finished but exe is missing: {EXE}")
    print(f"Simulator ready: {EXE}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--if-needed", action="store_true",
        help="skip the build when the exe is newer than its sources",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="only print whether the exe is up to date",
    )
    args = parser.parse_args()

    if args.check:
        print("up-to-date" if is_up_to_date() else "build-needed")
        return
    if args.if_needed and is_up_to_date():
        print(f"Simulator is up to date: {EXE}")
        return
    build()


if __name__ == "__main__":
    main()
