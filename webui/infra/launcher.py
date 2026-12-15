# -*- coding: utf-8 -*-
"""WebUI 启动模式：CH9329F 硬件输入 / 软件模拟键鼠 / 调试。

这里只负责把当前进程的启动模式解析出来，以及按模式启动接管端口的
新服务进程。真正的端口接管仍由 webui/server.py 在启动时完成。
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from infra import paths as apppaths


MODES = ("normal", "admin", "debug")
CHOOSER = "chooser"


class LaunchError(RuntimeError):
    """启动新服务进程失败。"""


def launch_mode_from_argv(argv=None):
    """从启动参数判断页面是否已经选过模式。

    ``chooser`` 表示由启动脚本直接打开 WebUI，先由用户在页面里选择。
    软件模拟键鼠/调试模式重启服务时会显式带上 ``--launch-mode``，重启后的
    页面据此直接进入对应功能。
    """
    args = list(sys.argv if argv is None else argv)
    for index, value in enumerate(args):
        if value.startswith("--launch-mode="):
            mode = value.split("=", 1)[1].strip().lower()
            return mode if mode in MODES else CHOOSER
        if value == "--launch-mode" and index + 1 < len(args):
            mode = str(args[index + 1]).strip().lower()
            return mode if mode in MODES else CHOOSER
    # 兼容手工 --debug-frames 启动方式。
    if "--debug-frames" in args:
        return "debug"
    return CHOOSER


def is_admin():
    """当前服务进程是否具有管理员令牌。"""
    if not sys.platform.startswith("win"):
        return False
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:  # noqa: BLE001
        return False


def _service_command(mode, *, frozen, executable, server_path):
    """构造接管端口的新服务命令（参数列表）。"""
    args = ["--launch-mode=" + mode]
    if mode == "debug":
        args.append("--debug-frames")
    if mode == "admin":
        args.append("--elevated")
    if frozen:
        return [str(executable), *args]
    return [str(executable), str(server_path), *args]


def _windows_detached_flags():
    detached = getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
    new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    return detached | new_group


def _write_handoff_marker(mode, *, path=None):
    """标记旧进程退出属于模式切换，避免 start.bat 误报异常。"""
    marker = Path(path) if path is not None else apppaths.DATA_ROOT / "launcher_handoff.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({
        "pid": os.getpid(),
        "mode": str(mode),
        "time": time.time(),
    }, ensure_ascii=False), encoding="utf-8")


def activate_mode(
    mode,
    *,
    current_admin=None,
    frozen=None,
    executable=None,
    server_path=None,
    cwd=None,
    shell=None,
    popen=None,
    platform_name=None,
    force_restart=False,
    handoff_path=None,
):
    """启动用户选择的模式。

    返回 ``{"ok": True, "mode": mode, "restart": bool, ...}``。
    ``restart=True`` 时当前服务会被新进程接管，前端继续等待新实例。
    ``force_restart`` 用于资源包是在本次打开页面后才导入的情况：重启一个
    CH9329F 硬件输入服务进程，让导航模块按新资源重新装配。
    shell / popen 仅用于单元测试注入替身，避免真的弹 UAC 或启动进程。
    handoff_path 用于单元测试替换交接标记位置。
    """
    mode = str(mode or "").strip().lower()
    if mode not in MODES:
        raise LaunchError("不支持的启动模式")
    if mode == "normal" and not force_restart:
        return {"ok": True, "mode": mode, "restart": False}

    current_admin = is_admin() if current_admin is None else bool(current_admin)
    if mode == "admin" and current_admin and not force_restart:
        return {"ok": True, "mode": mode, "restart": False}

    frozen = bool(getattr(sys, "frozen", False)) if frozen is None else bool(frozen)
    executable = Path(executable or sys.executable)
    root = Path(cwd or Path(__file__).resolve().parents[2])
    server_path = Path(server_path or root / "webui" / "server.py")
    command = _service_command(
        mode,
        frozen=frozen,
        executable=executable,
        server_path=server_path,
    )
    command.append("--retire-parent-pid=" + str(os.getpid()))
    platform_name = sys.platform if platform_name is None else platform_name

    if mode == "admin" and not current_admin:
        if not platform_name.startswith("win"):
            raise LaunchError("软件模拟键鼠仅支持 Windows")
        params = subprocess.list2cmdline(command[1:])
        shell_fn = shell or ctypes.windll.shell32.ShellExecuteW
        try:
            rc = shell_fn(None, "runas", str(command[0]), params, str(root), 1)
        except Exception as e:  # noqa: BLE001
            raise LaunchError(f"请求管理员权限失败：{e}") from e
        if int(rc) <= 32:
            raise LaunchError("未获得管理员权限（UAC 已取消或被系统拒绝）")
        _write_handoff_marker(mode, path=handoff_path)
        return {"ok": True, "mode": mode, "restart": True}

    popen_fn = popen or subprocess.Popen
    kwargs = {
        "cwd": str(root),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if platform_name.startswith("win"):
        kwargs["creationflags"] = _windows_detached_flags()
    log_path = apppaths.LOG_ROOT / "launcher.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8", errors="replace") as log_file:
            log_file.write(
                f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                f"mode={mode} command={subprocess.list2cmdline(command)}\n"
            )
            log_file.flush()
            kwargs["stdout"] = log_file
            kwargs["stderr"] = subprocess.STDOUT
            kwargs["env"] = os.environ.copy()
            kwargs["env"]["PYTHONIOENCODING"] = "utf-8:replace"
            popen_fn(command, **kwargs)
        _write_handoff_marker(mode, path=handoff_path)
    except OSError as e:
        raise LaunchError(f"{mode} 服务启动失败（日志：{log_path}）：{e}") from e
    return {"ok": True, "mode": mode, "restart": True}
