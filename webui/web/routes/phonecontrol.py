# -*- coding: utf-8 -*-
"""手机横屏触控接口：把归一化触控转成 CH9329F 硬件鼠标。"""
import asyncio
from collections import deque
from contextlib import suppress

from fastapi import APIRouter, Body, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from runtime import phonecontrol


router = APIRouter()
CURSOR_SYNC_DELAY_S = 0.06


def _merge_relative_move(pending, dx, dy):
    """HID 发送期间积压的滑动要累计，不能只保留最后一小段位移。"""
    if pending is None:
        return dx, dy
    try:
        return float(pending[0]) + float(dx), float(pending[1]) + float(dy)
    except (TypeError, ValueError):
        return dx, dy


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


@router.websocket("/ws/phone-control")
async def phone_control_socket(websocket: WebSocket):
    """横屏触控的常连接，硬件忙碌时累计待发送位移，避免丢位移和积压。"""
    await websocket.accept()
    loop = asyncio.get_running_loop()
    wake = asyncio.Event()
    send_lock = asyncio.Lock()
    latest_move = None
    latest_move_rel = None
    taps = deque()
    closed = False
    cursor_sync_task = None
    last_move_error = ""
    last_move_error_at = 0.0

    async def send_json(payload):
        async with send_lock:
            if not closed:
                await websocket.send_json(payload)

    async def publish_cursor(delay, request_id=None):
        try:
            if delay > 0:
                await asyncio.sleep(delay)
            point = await asyncio.to_thread(phonecontrol.cursor_position)
            if point and not closed:
                payload = {
                    "type": "cursor",
                    "x": point["x"],
                    "y": point["y"],
                    "target": point.get("target", ""),
                    "controllable": bool(point.get("controllable", True)),
                }
                if request_id is not None:
                    payload["id"] = request_id
                await send_json(payload)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 光标校正失败不影响鼠标控制
            pass

    def schedule_cursor_sync(delay=CURSOR_SYNC_DELAY_S, request_id=None):
        nonlocal cursor_sync_task
        if closed:
            return
        if cursor_sync_task is not None and not cursor_sync_task.done():
            cursor_sync_task.cancel()
        cursor_sync_task = asyncio.create_task(publish_cursor(delay, request_id))

    async def use_control():
        nonlocal latest_move, latest_move_rel
        nonlocal last_move_error, last_move_error_at

        async def report_move_error(result):
            nonlocal last_move_error, last_move_error_at
            if result.get("ok") is not False:
                last_move_error = ""
                return
            # 滑动失败时前端会按帧持续发送位移；相同错误只提示一次，
            # 否则接口虽快，手机端仍会被连续弹窗拖慢。
            message = str(result.get("msg") or "")
            now = loop.time()
            if message != last_move_error or now - last_move_error_at >= 2.0:
                last_move_error = message
                last_move_error_at = now
                await send_json(result)

        while not closed:
            await wake.wait()
            wake.clear()
            if closed:
                return

            if taps:
                point, button = taps.popleft()
                try:
                    if point is None:
                        result = await asyncio.to_thread(phonecontrol.click, button)
                    else:
                        result = await asyncio.to_thread(
                            phonecontrol.tap, point[0], point[1], button)
                except ValueError as e:
                    result = {"ok": False, "msg": str(e)}
                await send_json(result)
                continue

            delta, latest_move_rel = latest_move_rel, None
            if delta is not None:
                try:
                    result = await asyncio.to_thread(
                        phonecontrol.move_relative, delta[0], delta[1])
                except ValueError as e:
                    result = {"ok": False, "msg": str(e)}
                await report_move_error(result)
                continue

            point, latest_move = latest_move, None
            if point is None:
                continue
            try:
                result = await asyncio.to_thread(
                    phonecontrol.move, point[0], point[1])
            except ValueError as e:
                result = {"ok": False, "msg": str(e)}
            await report_move_error(result)

    worker = asyncio.create_task(use_control())
    try:
        while True:
            data = await websocket.receive_json()
            if not isinstance(data, dict):
                continue
            kind = data.get("type")
            if kind == "move":
                latest_move = (data.get("x"), data.get("y"))
                latest_move_rel = None
                wake.set()
            elif kind == "move_rel":
                latest_move = None
                latest_move_rel = _merge_relative_move(
                    latest_move_rel, data.get("dx"), data.get("dy"))
                wake.set()
            elif kind == "tap":
                # 点击事件本身会占用输入锁，尚未执行的移动可以直接丢弃。
                latest_move = None
                latest_move_rel = None
                point = None
                if data.get("x") is not None and data.get("y") is not None:
                    point = (data.get("x"), data.get("y"))
                taps.append((point, data.get("button", "left")))
                wake.set()
            elif kind == "cursor_sync":
                # 由手机显式请求一次校正，带序号丢弃过期结果；拖动过程中的
                # 预测完全由手机本地完成，避免旧校正包在松手后把光标拉回去。
                request_id = data.get("id")
                delay = CURSOR_SYNC_DELAY_S
                raw_delay = data.get("delay_ms")
                try:
                    if raw_delay is not None:
                        delay = max(0.0, min(0.5, float(raw_delay) / 1000.0))
                except (TypeError, ValueError):
                    pass
                schedule_cursor_sync(delay, request_id=request_id)
    except WebSocketDisconnect:
        pass
    finally:
        closed = True
        wake.set()
        if cursor_sync_task is not None and not cursor_sync_task.done():
            cursor_sync_task.cancel()
        worker.cancel()
        if cursor_sync_task is not None:
            with suppress(asyncio.CancelledError, Exception):
                await cursor_sync_task
        with suppress(asyncio.CancelledError, Exception):
            await worker
