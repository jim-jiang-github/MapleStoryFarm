# -*- coding: utf-8 -*-
"""WebUI 首屏的启动模式接口。"""
from urllib.parse import urlsplit

from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse

from infra import bootstrap, launcher, paths as apppaths, resources
from inputs import hid as hidinput
from runtime import botrun


router = APIRouter()


def _is_loopback(host):
    return str(host or "").split(":", 1)[0].strip("[]").lower() in {
        "127.0.0.1",
        "::1",
        "localhost",
    }


def _local_request(request):
    """只允许本机页面切换服务进程，避免局域网设备触发 UAC/重启。"""
    if not _is_loopback(request.client.host if request.client else ""):
        return False
    origin = request.headers.get("origin", "")
    if origin:
        try:
            parsed = urlsplit(origin)
        except ValueError:
            return False
        if parsed.scheme not in ("http", "https") or not _is_loopback(parsed.hostname):
            return False
    return True


def _input_device_status():
    """只读探测当前是否接了会应答 CH9329 协议的串口设备。"""
    config, _status = botrun.game_bot.snapshot()
    configured_port = str(config.get("hid_port") or "").strip()
    # 正常模式下 botrun 已经打开并占用了 CH9329 串口；Windows 不允许第二个
    # 进程再打开同一个 COM 口。直接复用已连接的硬件会话做一次只读 INFO，
    # 否则扫描会把“端口已被自己占用”误判成“没有插入硬件”。
    active_hid = getattr(botrun.game_bot.sender, "hid", None)
    if active_hid is not None:
        active_port = str(getattr(active_hid, "port", "") or "").strip()
        try:
            active_hid.info()
        except Exception:  # noqa: BLE001
            active_hid = None
        else:
            if active_port:
                bootstrap._log(
                    f"输入设备探测 configured={configured_port or '-'} "
                    f"available=True port={active_port} reason=active_sender"
                )
                return {
                    "ok": True,
                    "available": True,
                    "port": active_port,
                    "configured_port": configured_port,
                }
    reason = "not_configured"
    if configured_port:
        if hidinput.probe(configured_port):
            port, reason = configured_port, "configured_port"
        else:
            # COM 号可能因驱动重枚举而变化。配置口暂时没应答时仍扫一次，
            # 不能因为旧的 hid_port 配置直接把在线硬件判成未连接。
            port = hidinput.find_port() or ""
            reason = ("configured_port_unavailable+scan_found" if port
                      else "configured_port_unavailable+scan_no_response")
    else:
        port = hidinput.find_port() or ""
        reason = "scan_found" if port else "scan_no_response"
    bootstrap._log(
        f"输入设备探测 configured={configured_port or '-'} "
        f"available={bool(port)} port={port or '-'} reason={reason}"
    )
    return {
        "ok": True,
        "available": bool(port),
        "port": port,
        "configured_port": configured_port,
    }


@router.get("/api/launcher/input-device")
def input_device():
    """首屏启动动画用：这里只探测硬件，不启动任何服务和输入。"""
    return JSONResponse(_input_device_status())


@router.post("/api/launcher/start")
def start_launcher(request: Request, payload: dict = Body(...)):
    """校验资源后进入 CH9329F 硬件输入模式，或启动软件模拟/调试服务接管当前端口。"""
    mode = str((payload or {}).get("mode") or "").strip().lower()
    automatic = bool((payload or {}).get("automatic"))
    if mode not in launcher.MODES:
        return JSONResponse(
            {"ok": False, "error": "不支持的启动模式"},
            status_code=400,
        )
    if mode == "debug" and apppaths.FROZEN:
        return JSONResponse(
            {"ok": False, "error": "打包版本不提供调试模式，请使用 start.bat 启动源码服务"},
            status_code=400,
        )
    if mode != "normal" and not _local_request(request):
        return JSONResponse(
            {"ok": False, "error": "软件模拟键鼠和调试模式只能在运行服务的本机上切换"},
            status_code=403,
        )

    resource_status = resources.validate()
    if not resource_status["ready"]:
        return JSONResponse({
            "ok": False,
            "error": "资源文件不完整，请先导入资源数据包。",
            "resources": resource_status,
        }, status_code=409)

    # 自动选择曾因一次串口瞬态超时把 admin 发给 UAC。真正提权前再探测一次；
    # 此时硬件已应答就直接进入正常权限的 CH9329 模式。用户手动点“软件注入”
    # 不受此保护限制，仍是明确选择。
    if mode == "admin" and automatic:
        device = _input_device_status()
        if device["available"]:
            bootstrap._log(
                "自动软件回退复核发现 CH9329，取消管理员启动并进入 normal "
                f"port={device['port']}"
            )
            mode = "normal"

    try:
        # 首次打开时资源不完整、导入后才变完整的进程需要重新装配一次，
        # 因为导航模块在进程启动时已经根据旧资源决定了是否启用。
        resources_ready_at_boot = bool(getattr(
            request.app.state, "resources_ready_at_boot", True))
        result = launcher.activate_mode(
            mode,
            force_restart=not resources_ready_at_boot,
        )
        # CH9329F 硬件输入（以及本来就已经提权的软件模拟键鼠）在当前进程内进入功能。
        # 启动页阶段刻意没有初始化后台资源，这里选完模式后才统一启动。
        if not result.get("restart"):
            set_launch_mode = getattr(request.app.state, "set_launch_mode", None)
            if set_launch_mode is not None:
                set_launch_mode(mode)
            services = getattr(request.app.state, "services", None)
            if services is not None:
                if hasattr(services, "ensure_started"):
                    services.ensure_started()
                elif not getattr(services, "active", False):
                    services.start()
            # 当前进程内完成切换时记住结果，刷新页面不应再次询问启动方式。
            # 需要重启的模式由新进程参数携带模式，这里不提前改写旧进程状态。
            request.app.state.launch_mode = mode
    except launcher.LaunchError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(
            {"ok": False, "error": f"初始化或切换启动模式失败：{exc}"},
            status_code=500,
        )
    return JSONResponse(result)
