# -*- coding: utf-8 -*-
"""手机横屏触控接口：把归一化触控转成 CH9329F 硬件鼠标。"""
import asyncio
from collections import deque
from contextlib import suppress

from fastapi import APIRouter, Body, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from runtime import phonecontrol


router = APIRouter()


@router.post("/api/phone-control/tap")
async def phone_control_tap(payload: dict = Body(...)):
    data = payload or {}
    try:
        return JSONResponse(phonecontrol.tap(
            data.get("x"), data.get("y"), data.get("button", "left")))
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


@router.websocket("/ws/phone-control")
async def phone_control_socket(websocket: WebSocket):
    """横屏触控的常连接，硬件侧只处理最新位置，避免拖动产生积压。"""
    await websocket.accept()
    loop = asyncio.get_running_loop()
    wake = asyncio.Event()
    latest_move = None
    taps = deque()
    closed = False
    last_move_error = ""
    last_move_error_at = 0.0

    async def use_control():
        nonlocal latest_move, closed, last_move_error, last_move_error_at
        while not closed:
            await wake.wait()
            wake.clear()
            if closed:
                return

            if taps:
                point, button = taps.popleft()
                try:
                    result = await asyncio.to_thread(
                        phonecontrol.tap, point[0], point[1], button)
                except ValueError as e:
                    result = {"ok": False, "msg": str(e)}
                await websocket.send_json(result)
                continue

            point, latest_move = latest_move, None
            if point is None:
                continue
            try:
                result = await asyncio.to_thread(
                    phonecontrol.move, point[0], point[1])
            except ValueError as e:
                result = {"ok": False, "msg": str(e)}
            if result.get("ok") is not False:
                last_move_error = ""
                continue

            # 滑动失败时前端会按帧持续发送坐标；相同错误只提示一次，
            # 否则接口虽快，手机端仍会被连续弹窗拖慢。
            message = str(result.get("msg") or "")
            now = loop.time()
            if message != last_move_error or now - last_move_error_at >= 2.0:
                last_move_error = message
                last_move_error_at = now
                await websocket.send_json(result)

    worker = asyncio.create_task(use_control())
    try:
        while True:
            data = await websocket.receive_json()
            if not isinstance(data, dict):
                continue
            kind = data.get("type")
            if kind == "move":
                latest_move = (data.get("x"), data.get("y"))
                wake.set()
            elif kind == "tap":
                # 点击事件自身会先定位，因此比它更早、尚未执行的移动可以直接丢弃。
                latest_move = None
                taps.append(((data.get("x"), data.get("y")),
                             data.get("button", "left")))
                wake.set()
    except WebSocketDisconnect:
        pass
    finally:
        closed = True
        wake.set()
        worker.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await worker
