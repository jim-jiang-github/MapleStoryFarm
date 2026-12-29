# -*- coding: utf-8 -*-
"""手机横屏触控接口：把归一化触控转成 CH9329F 硬件鼠标。"""
import asyncio

from fastapi import APIRouter, Body, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from runtime import phonecontrol
from web.routes import phonecontrol_webrtc as r_webrtc
from web.routes.phonecontrol_worker import (
    CURSOR_SYNC_DELAY_S,
    PhoneControlWorker,
    _merge_relative_move,
)


router = APIRouter()
router.include_router(r_webrtc.router)


@router.post("/api/phone-control/tap")
async def phone_control_tap(payload: dict = Body(...)):
    data = payload or {}
    try:
        button = data.get("button", "left")
        if data.get("x") is None or data.get("y") is None:
            return JSONResponse(phonecontrol.click(button))
        return JSONResponse(phonecontrol.tap(
            data.get("x"), data.get("y"), button))
    except ValueError as e:
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)


@router.post("/api/phone-control/move")
async def phone_control_move(payload: dict = Body(...)):
    data = payload or {}
    try:
        result = await asyncio.to_thread(
            phonecontrol.move, data.get("x"), data.get("y"))
        return JSONResponse(result)
    except ValueError as e:
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)


@router.post("/api/phone-control/move-rel")
async def phone_control_move_rel(payload: dict = Body(...)):
    data = payload or {}
    try:
        result = await asyncio.to_thread(
            phonecontrol.move_relative, data.get("dx"), data.get("dy"))
        return JSONResponse(result)
    except ValueError as e:
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)


@router.post("/api/phone-control/button")
async def phone_control_button(payload: dict = Body(...)):
    data = payload or {}
    try:
        return JSONResponse(phonecontrol.set_mouse_button(
            data.get("down"), data.get("button", "left"),
            data.get("x"), data.get("y")))
    except ValueError as e:
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)


@router.post("/api/phone-control/type")
async def phone_control_type(payload: dict = Body(...)):
    data = payload or {}
    try:
        return JSONResponse(phonecontrol.type_text(data.get("text")))
    except ValueError as e:
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)


@router.get("/api/phone-control/diagnostics")
async def phone_control_diagnostics():
    return JSONResponse({
        "ok": True,
        **phonecontrol.diagnostics(),
        "webrtc": r_webrtc.diagnostics(),
    })


@router.websocket("/ws/phone-control")
async def phone_control_socket(websocket: WebSocket):
    """WebSocket 回退通道；WebRTC 建连成功后前端优先走 DataChannel。"""
    await websocket.accept()
    state = {"closed": False}

    async def send_json(payload):
        if not state["closed"]:
            await websocket.send_json(payload)

    worker = PhoneControlWorker(send_json)
    try:
        while True:
            data = await websocket.receive_json()
            worker.submit(data)
    except WebSocketDisconnect:
        pass
    finally:
        state["closed"] = True
        await worker.close()
