"""Safely send test inputs only to the registered simulator window."""
import asyncio
import ctypes
import math
import os
import threading
import time
from collections import deque
from ctypes import wintypes

from fastapi import APIRouter, Body, Query, Request
from fastapi.responses import JSONResponse

from capture import screen
from runtime import botrun

router = APIRouter()

SIMULATOR_TITLE = screen.window.DEBUG_WINDOW_TITLE
SESSION_SECONDS = 12.0
ALLOWED_KEYS = frozenset({
    "left", "right", "up", "down", "jump", "attack",
    "pick", "pot8", "pot9", "pot0",
})
_session_lock = threading.Lock()
_send_lock = asyncio.Lock()
_session = None
_mouse_events = deque(maxlen=200)
_mouse_event_id = 0


def _is_local(request):
    return bool(request.client and request.client.host in ("127.0.0.1", "::1"))


def _user32():
    user32 = ctypes.windll.user32
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetAncestor.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND, ctypes.POINTER(wintypes.DWORD),
    ]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetWindowTextW.argtypes = [
        wintypes.HWND, wintypes.LPWSTR, ctypes.c_int,
    ]
    user32.GetWindowTextW.restype = ctypes.c_int
    return user32


def _window_identity(hwnd):
    user32 = _user32()
    hwnd = wintypes.HWND(hwnd)
    if not user32.IsWindow(hwnd):
        return None
    hwnd = wintypes.HWND(_root_window(hwnd))
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    title = ctypes.create_unicode_buffer(256)
    user32.GetWindowTextW(hwnd, title, len(title))
    return int(pid.value), title.value


def _root_window(hwnd):
    user32 = _user32()
    if not isinstance(hwnd, wintypes.HWND):
        hwnd = wintypes.HWND(hwnd)
    root = user32.GetAncestor(hwnd, 2)
    return int(getattr(root, "value", root) or hwnd.value or 0)


def _is_foreground(hwnd):
    user32 = _user32()
    foreground = user32.GetForegroundWindow()
    foreground = getattr(foreground, "value", foreground)
    return bool(foreground and _root_window(hwnd) == _root_window(foreground))


def _get_session():
    with _session_lock:
        if _session is None or _session["expires"] < time.monotonic():
            return None
        return dict(_session)


def _valid_target(session):
    identity = _window_identity(session["hwnd"])
    return identity == (session["pid"], SIMULATOR_TITLE)


def _input_info():
    return botrun.game_bot.input_info()


def _bot_is_on():
    cfg = botrun.game_bot.snapshot()[0]
    return bool(cfg.get("on") or cfg.get("auto_supplies"))


def _debug_mode_enabled():
    return screen.grabber.debug_frames is not None


def _debug_mode_required():
    return JSONResponse(
        {"error": "输入模拟器仅在调试模式下可用，请先运行启动.bat 3"},
        status_code=409,
    )


def record_mouse_event(payload, width=None, height=None):
    """记录鼠标坐标，供模拟器的红圈标记读取。"""
    global _mouse_event_id
    if not _debug_mode_enabled():
        return
    with _session_lock:
        if _session is None or _session["expires"] < time.monotonic():
            return
        _mouse_event_id += 1
        _mouse_events.append({
            "id": _mouse_event_id,
            "time": time.strftime("%H:%M:%S"),
            "x": payload.get("x"),
            "y": payload.get("y"),
            "button": payload.get("btn") or "",
            "down": bool(payload.get("down", True)),
            "width": width,
            "height": height,
            "data": dict(payload),
        })


@router.post("/api/input-test/register")
async def register(request: Request, payload: dict = Body(...)):
    global _session
    if not _is_local(request):
        return JSONResponse({"error": "输入测试只允许本机访问"}, status_code=403)
    if not _debug_mode_enabled():
        return _debug_mode_required()
    if _bot_is_on():
        return JSONResponse({"error": "请先停止挂机，再测试输入"}, status_code=409)

    sender = botrun.game_bot.sender
    try:
        hwnd = int(payload.get("hwnd"))
        pid = int(payload.get("pid"))
    except (TypeError, ValueError):
        return JSONResponse({"error": "模拟器窗口信息无效"}, status_code=400)
    if hwnd <= 0 or pid <= 0:
        return JSONResponse({"error": "模拟器窗口信息无效"}, status_code=400)
    if _window_identity(hwnd) != (pid, SIMULATOR_TITLE):
        return JSONResponse({"error": "找不到有效的输入模拟器窗口"}, status_code=400)

    with _session_lock:
        _session = {
            "hwnd": hwnd,
            "pid": pid,
            "expires": time.monotonic() + SESSION_SECONDS,
        }
        _mouse_events.clear()
    return JSONResponse({"ok": True, "input": _input_info(),
                         "can_send": sender.mode != "vm",
                         "expires_in": SESSION_SECONDS,
                         "mouse_cursor": _mouse_event_id})


@router.post("/api/input-test/heartbeat")
async def heartbeat(request: Request, payload: dict = Body(...)):
    global _session
    if not _is_local(request):
        return JSONResponse({"error": "输入测试只允许本机访问"}, status_code=403)
    if not _debug_mode_enabled():
        return _debug_mode_required()
    session = _get_session()
    if session is None:
        return JSONResponse({"error": "测试会话已过期，请重新连接"}, status_code=409)
    try:
        matches = (
            int(payload.get("hwnd")) == session["hwnd"]
            and int(payload.get("pid")) == session["pid"]
        )
    except (TypeError, ValueError):
        matches = False
    if not matches or not _valid_target(session):
        return JSONResponse({"error": "模拟器窗口已关闭或会话无效"}, status_code=409)
    with _session_lock:
        if _session is not None:
            _session["expires"] = time.monotonic() + SESSION_SECONDS
    return JSONResponse({"ok": True})


@router.get("/api/input-test/events")
async def mouse_events(request: Request, after: int = Query(0, ge=0)):
    if not _is_local(request):
        return JSONResponse({"error": "输入测试只允许本机访问"}, status_code=403)
    if not _debug_mode_enabled():
        return _debug_mode_required()
    session = _get_session()
    if session is None or not _valid_target(session):
        # 这是轮询中的正常等待状态，不应在浏览器控制台产生一串 409。
        return JSONResponse({
            "ok": False,
            "waiting": True,
            "error": "测试会话无效，请重新连接模拟器",
            "events": [],
            "cursor": _mouse_event_id,
        })
    with _session_lock:
        events = [event for event in _mouse_events if event["id"] > after]
        cursor = _mouse_event_id
    return JSONResponse({"ok": True, "events": events, "cursor": cursor})


@router.post("/api/input-test/send")
async def send_test_key(request: Request, payload: dict = Body(...)):
    if not _is_local(request):
        return JSONResponse({"error": "输入测试只允许本机访问"}, status_code=403)
    if not _debug_mode_enabled():
        return _debug_mode_required()
    if _bot_is_on():
        return JSONResponse({"error": "挂机已启动，拒绝同时测试输入"}, status_code=409)
    session = _get_session()
    if session is None or not _valid_target(session):
        return JSONResponse({"error": "测试会话无效，请重新连接模拟器"}, status_code=409)
    if not _is_foreground(session["hwnd"]):
        return JSONResponse({"error": "模拟器窗口不在前台，已阻止发送"}, status_code=409)

    key = payload.get("key")
    if not isinstance(key, str) or key not in ALLOWED_KEYS:
        return JSONResponse({"error": "不支持测试这个按键"}, status_code=400)
    try:
        duration_ms = int(payload.get("duration_ms", 180))
    except (TypeError, ValueError):
        return JSONResponse({"error": "按键时长无效"}, status_code=400)
    duration_ms = min(600, max(80, duration_ms))
    sender = botrun.game_bot.sender
    if sender.mode == "vm":
        return JSONResponse(
            {"error": "VM 代理模式仅支持查看鼠标数据，不支持本机按键测试"},
            status_code=409,
        )

    async with _send_lock:
        if _bot_is_on() or not _is_foreground(session["hwnd"]):
            return JSONResponse({"error": "模拟器已失去焦点或挂机已启动"}, status_code=409)
        down_result = None
        up_result = None
        try:
            down_result = sender(key, True)
            down_ok = down_result[0] if isinstance(down_result, tuple) else bool(down_result)
            if not down_ok:
                return JSONResponse(
                    {"error": "按键未被输入出口接受", "input": _input_info()},
                    status_code=502,
                )
            await asyncio.sleep(duration_ms / 1000)
        finally:
            try:
                up_result = sender(key, False)
            except Exception:
                sender.release_all()
                raise

        up_ok = up_result[0] if isinstance(up_result, tuple) else bool(up_result)
        if not up_ok:
            sender.release_all()
            return JSONResponse(
                {"error": "按键抬起失败，已尝试释放全部按键", "input": _input_info()},
                status_code=502,
            )
        return JSONResponse({
            "ok": True,
            "key": key,
            "duration_ms": duration_ms,
            "input": _input_info(),
        })


@router.post("/api/input-test/mouse-point")
@router.post("/api/input-test/mouse")
async def set_mouse_point(request: Request, payload: dict = Body(...)):
    """只设置模拟器上显示的鼠标位置，不发送真实鼠标事件。"""
    if not _is_local(request):
        return JSONResponse({"error": "只允许本机调用"}, status_code=403)
    x, y = payload.get("x"), payload.get("y")
    try:
        x, y = float(x), float(y)
    except (TypeError, ValueError):
        return JSONResponse({"error": "坐标不是数字"}, status_code=400)
    if not math.isfinite(x) or not math.isfinite(y):
        return JSONResponse({"error": "坐标必须是有限数字"}, status_code=400)
    client_w, client_h = screen.grabber.client_size
    try:
        width = float(payload.get("width") or client_w or 1366)
        height = float(payload.get("height") or client_h or 768)
    except (TypeError, ValueError):
        return JSONResponse({"error": "画面尺寸不是数字"}, status_code=400)
    if not math.isfinite(width) or not math.isfinite(height):
        return JSONResponse({"error": "画面尺寸必须是有限数字"}, status_code=400)
    if width <= 0 or height <= 0:
        return JSONResponse({"error": "画面尺寸必须大于 0"}, status_code=400)
    record_mouse_event({"x": x, "y": y, "kind": "point"}, width, height)
    return JSONResponse({"ok": True, "x": x, "y": y,
                         "width": width, "height": height})


@router.post("/api/input-test/unregister")
async def unregister(request: Request, payload: dict = Body(...)):
    global _session
    if not _is_local(request):
        return JSONResponse({"error": "输入测试只允许本机访问"}, status_code=403)
    session = _get_session()
    if session is None:
        return JSONResponse({"ok": True})
    try:
        matches = (
            int(payload.get("hwnd")) == session["hwnd"]
            and int(payload.get("pid")) == session["pid"]
        )
    except (TypeError, ValueError):
        matches = False
    if matches:
        with _session_lock:
            _session = None
    return JSONResponse({"ok": True})
