# -*- coding: utf-8 -*-
"""从 WebUI 服务进程启动输入模拟器，不额外显示控制台窗口。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


SIMULATOR_DIR = "MapleStoryFarmSimulator"
SIMULATOR_EXE = "MapleStoryFarmSimulator.exe"
SIMULATOR_SOURCE = Path("tools") / "input_simulator.py"
SIMULATOR_BUILD = Path("scripts") / "packaging" / "build_simulator.py"


class SimulatorLaunchError(RuntimeError):
    """模拟器入口不存在或进程创建失败。"""


def _application_root():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def _simulator_candidates(root):
    return (
        root / SIMULATOR_EXE,
        root / "dist" / SIMULATOR_DIR / SIMULATOR_EXE,
        root / SIMULATOR_DIR / SIMULATOR_EXE,
        root.parent / SIMULATOR_DIR / SIMULATOR_EXE,
    )


def _is_current(exe, root):
    source = root / SIMULATOR_SOURCE
    build_script = root / SIMULATOR_BUILD
    dependencies = [path for path in (source, build_script) if path.is_file()]
    if not dependencies:
        return True
    return exe.stat().st_mtime >= max(
        path.stat().st_mtime for path in dependencies
    )


def _packaged_simulator(root, *, frozen):
    for candidate in _simulator_candidates(root):
        if not candidate.is_file():
            continue
        if frozen or _is_current(candidate, root):
            return candidate
    return None


def _python_for_gui(executable, *, platform_name):
    executable = Path(executable)
    if platform_name.startswith("win"):
        pythonw = executable.with_name("pythonw.exe")
        if pythonw.is_file():
            return pythonw
    return executable


def simulator_command(
    base_url,
    *,
    root=None,
    executable=None,
    frozen=None,
    platform_name=None,
):
    """返回模拟器启动命令，优先使用已打包的无控制台程序。"""
    root = Path(root or _application_root()).resolve()
    frozen = bool(getattr(sys, "frozen", False)) if frozen is None else bool(frozen)
    platform_name = sys.platform if platform_name is None else platform_name

    packaged = _packaged_simulator(root, frozen=frozen)
    if packaged is not None:
        return [str(packaged), str(base_url or "")]

    source = root / SIMULATOR_SOURCE
    if frozen or not source.is_file():
        raise SimulatorLaunchError(
            f"找不到输入模拟器：{root / SIMULATOR_EXE}"
        )
    python = _python_for_gui(
        executable or sys.executable, platform_name=platform_name
    )
    return [str(python), str(source), str(base_url or "")]


def launch_simulator(
    base_url,
    *,
    root=None,
    executable=None,
    frozen=None,
    platform_name=None,
    popen=None,
):
    """启动输入模拟器并脱离 WebUI 的控制台。"""
    root = Path(root or _application_root()).resolve()
    platform_name = sys.platform if platform_name is None else platform_name
    command = simulator_command(
        base_url,
        root=root,
        executable=executable,
        frozen=frozen,
        platform_name=platform_name,
    )
    popen_fn = popen or subprocess.Popen
    kwargs = {
        "cwd": str(root),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if platform_name.startswith("win"):
        kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    try:
        return popen_fn(command, **kwargs)
    except OSError as exc:
        raise SimulatorLaunchError(f"输入模拟器启动失败：{exc}") from exc
