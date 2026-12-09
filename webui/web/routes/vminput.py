# -*- coding: utf-8 -*-
"""VM 鼠标转发接口：面板预览画面上的点击/拖动 -> 虚拟机里的游戏窗口。

与挂机的按键出口无关：不管面板选的是硬件/软件/VM代理，鼠标都走独立的
VM 输入代理通道（在 VM 里有代理在跑就能用）。坐标是「游戏画面内」的像素，
VM 代理负责换算到真实屏幕位置。
"""
from __future__ import annotations

from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse

from capture import screen
from web.routes.input_test import record_mouse_event

router = APIRouter()
_agent = None


def _get_agent():
    global _agent
    if _agent is None:
        from inputs.vmagent import VmAgent
        _agent = VmAgent()
    return _agent


@router.get("/api/vminput")
async def vminput_status():
    """代理在线状态：面板上的「VM鼠标」开关按这个显示可用性。"""
    try:
        a = _get_agent()
        if a.admin is None or a.err:
            a._probe()          # 之前探测失败/有旧错误时重新探一次
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "err": str(e)})
    return JSONResponse({"ok": a.admin is not None, "backend": a.backend,
                         "admin": a.admin, "game_window": a.game_window,
                         "err": a.err})


@router.post("/api/vminput/mouse")
async def vminput_mouse(payload: dict = Body(...)):
    x = payload.get("x"); y = payload.get("y")
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        return JSONResponse({"ok": False, "err": "bad coords"}, status_code=400)
    w, h = screen.grabber.client_size
    record_mouse_event(payload, w, h)
    if not w or not h:
        return JSONResponse({"ok": False, "err": "画面还没就绪"}, status_code=409)
    try:
        a = _get_agent()
        a.mouse(x, y, w, h,
                payload.get("btn") or "",
                bool(payload.get("down", True)))
    except (OSError, RuntimeError, ValueError) as e:
        return JSONResponse({"ok": False, "err": str(e)}, status_code=502)
    return JSONResponse({"ok": True})
