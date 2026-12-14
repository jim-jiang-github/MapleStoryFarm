# -*- coding: utf-8 -*-
"""组队邀请弹窗识别与接受按钮点击。

上方两行是等级和玩家名，内容随机；模板用透明掩码挖掉这块区域，
只匹配边框、左侧图标、右侧按钮和固定的“组队邀请。”文本。
"""
import ctypes
import ctypes.wintypes
import os
import threading
import time

import cv2
import numpy as np

from capture import screen, window
from infra import paths as apppaths
from infra.worker import Worker
from inputs.screen_geometry import monitor_rect_for_point, virtual_screen


ROOT = apppaths.RES_DIR.parent
TEMPLATE_FILE = ROOT / "assets" / "group_template.png"
MATCH_DIFF_THRESH = 0.06  # 归一化像素差；越低越接近模板
SCALES = (0.90, 0.95, 1.00, 1.05, 1.10)
CONFIRM_HITS = 2
CLICK_COOLDOWN_S = 2.0
# 橙色圆圈按钮中心在原模板里的位置，模板匹配后按比例换算。
ACCEPT_REL = (190.5, 11.0)

_lock = threading.RLock()
_state = {
    "enabled": True,
    "last_score": 0.0,
    "last_box": None,
    "clicks": 0,
    "last_click": None,
    "error": "",
}
_worker = Worker("party-invite")
_template = None
_mask = None


def _load_template():
    global _template, _mask
    if _template is None:
        raw = cv2.imread(str(TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.shape[2] < 4:
            raise RuntimeError(f"透明模板不可用: {TEMPLATE_FILE}")
        _template = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
        _mask = (raw[:, :, 3] > 0).astype(np.uint8) * 255
    return _template, _mask


def match_party_invite(frame):
    """返回 (score, x, y, w, h, scale)，没有命中返回 None。"""
    if frame is None or min(frame.shape[:2]) < 64:
        return None
    template, mask = _load_template()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    best = None
    for scale in SCALES:
        tw = max(1, int(round(template.shape[1] * scale)))
        th = max(1, int(round(template.shape[0] * scale)))
        if tw > gray.shape[1] or th > gray.shape[0]:
            continue
        tpl = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
        msk = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
        # CCOEFF 遇到近乎纯色的候选区域时可能算出 NaN/Inf，导致误判。
        # 归一化像素差在 [0, 1] 内稳定，完美匹配接近 0。
        result = cv2.matchTemplate(gray, tpl, cv2.TM_SQDIFF_NORMED, mask=msk)
        diff, _, loc, _ = cv2.minMaxLoc(result)
        if best is None or diff < best[0]:
            best = (float(diff), int(loc[0]), int(loc[1]), tw, th, scale)
    if best is None or best[0] > MATCH_DIFF_THRESH:
        return None
    diff, x, y, tw, th, scale = best
    score = 1.0 - max(0.0, min(1.0, diff))
    return score, x, y, tw, th, scale


def status():
    with _lock:
        return dict(_state)


def set_enabled(enabled):
    with _lock:
        _state["enabled"] = bool(enabled)
        _state["error"] = ""
    return status()


def join_once():
    """手动识别当前帧并点击一次加入按钮。"""
    try:
        frame = screen.grabber.snapshot()
        match = match_party_invite(frame)
        if match is None:
            with _lock:
                _state["last_score"] = 0.0
                _state["last_box"] = None
            return {"ok": False, "msg": "当前画面未识别到组队邀请"}

        score, x, y, width, height, scale = match
        with _lock:
            _state["last_score"] = round(score, 3)
            _state["last_box"] = [x, y, width, height]
            last_click = _state["last_click"]
        if last_click and time.time() - last_click < CLICK_COOLDOWN_S:
            return {"ok": False, "msg": "刚刚已点击，请稍等"}
        if _uipi_would_block_click():
            message = _uipi_error_message()
            with _lock:
                _state["error"] = message
            return {"ok": False, "msg": message}

        _click_accept(frame, match)
        with _lock:
            return {
                "ok": True,
                "score": round(score, 3),
                "box": list(_state["last_box"] or []),
                "clicks": _state["clicks"],
            }
    except Exception as e:  # noqa: BLE001
        message = f"{type(e).__name__}: {e}"
        with _lock:
            _state["error"] = message
        return {"ok": False, "msg": message}


def _frame_region(frame):
    prefer = screen.grabber.prefer
    if prefer == "screen":
        return window.screen_region()
    region = window.game_client_region()
    if region is None and screen.grabber.debug_frames is not None:
        region = window.game_client_region(window.find_debug_window())
    return region


def _screen_point(frame, x, y):
    region = _frame_region(frame)
    if not region:
        return None
    sx = region["width"] / max(1, frame.shape[1])
    sy = region["height"] / max(1, frame.shape[0])
    return (int(round(region["left"] + x * sx)),
            int(round(region["top"] + y * sy)))


def _bot_running():
    """只有挂机开启时才允许自动点击；手动按钮不受这个限制。"""
    try:
        from runtime import botrun
        cfg, _ = botrun.game_bot.snapshot()
        return bool(cfg.get("on"))
    except Exception:  # noqa: BLE001
        return False


def _input_sender():
    """使用界面选中的全局键鼠出口。"""
    try:
        from runtime import botrun
        return botrun.game_bot.sender
    except Exception:  # noqa: BLE001
        return None


def _hardware_mouse():
    """只为兼容旧调用；鼠标是否走硬件由全局 active_route() 决定。"""
    sender = _input_sender()
    if sender is None or getattr(sender, "active_route", lambda: "")() != "hid":
        return None
    hid = getattr(sender, "hid", None)
    alive = getattr(hid, "alive", False) if hid is not None else False
    try:
        alive = bool(alive() if callable(alive) else alive)
    except Exception:  # noqa: BLE001
        alive = False
    return hid if alive else None


def input_route():
    """返回界面配置下实际生效的全局鼠标出口。"""
    sender = _input_sender()
    if sender is not None and hasattr(sender, "active_route"):
        return sender.active_route()
    return "hid" if _hardware_mouse() is not None else "soft"


def _primary_screen_size():
    """CH9329 绝对坐标映射到主显示器，不是 Windows 的虚拟桌面。"""
    user32 = ctypes.windll.user32
    return max(1, user32.GetSystemMetrics(0)), max(1, user32.GetSystemMetrics(1))


def _park_point(point=None):
    """点击完把鼠标挪到点击所在屏幕的右上角，别压在游戏画面上。"""
    if point is not None:
        rect = monitor_rect_for_point(point[0], point[1])
        if rect:
            left, top, right, _ = rect
            return (max(left, right - 2), top + 1)
    width, _ = _primary_screen_size()
    return (max(0, width - 2), 1)


def _ensure_screen_point(point):
    """拒绝虚拟桌面之外的点击目标。"""
    ox, oy, width, height = virtual_screen()
    x, y = point
    if not (ox <= x < ox + width and oy <= y < oy + height):
        raise RuntimeError(
            f"点击坐标超出虚拟桌面：{point}，范围 "
            f"[{ox},{oy},{width}x{height}]")


def _move_cursor(point):
    sender = _input_sender()
    if sender is None or not hasattr(sender, "mouse_move_abs"):
        raise RuntimeError("全局键鼠出口尚未初始化")
    width, height = _primary_screen_size()
    route = sender.mouse_move_abs(point[0], point[1], width, height)
    actual = ctypes.wintypes.POINT()
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    # CH9329 写完串口后，目标机还需要几毫秒处理 USB HID 报文。
    # 不能刚发完就立即判失败，否则硬件点击会偶发地报“没移到”。
    last = None
    deadline = time.monotonic() + 0.10
    while True:
        if not user32.GetCursorPos(ctypes.byref(actual)):
            return route
        last = (actual.x, actual.y)
        if abs(last[0] - point[0]) <= 3 and abs(last[1] - point[1]) <= 3:
            return route
        if time.monotonic() >= deadline:
            break
        time.sleep(0.01)
    raise RuntimeError(
        f"鼠标没有移到目标位置：目标 {point}，实际 {last}")


def _mouse_button(down):
    sender = _input_sender()
    if sender is None or not hasattr(sender, "mouse_button"):
        raise RuntimeError("全局键鼠出口尚未初始化")
    return sender.mouse_button(down)


def _pid_of_window(hwnd):
    pid = ctypes.wintypes.DWORD()
    ctypes.windll.user32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(pid))
    return pid.value


def _process_elevated(pid):
    """返回进程是否管理员；查不到时返回 None。"""
    if not pid:
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (ctypes.wintypes.DWORD, ctypes.wintypes.BOOL,
                                     ctypes.wintypes.DWORD)
    kernel32.OpenProcess.restype = ctypes.wintypes.HANDLE
    kernel32.CloseHandle.argtypes = (ctypes.wintypes.HANDLE,)
    advapi32.OpenProcessToken.argtypes = (
        ctypes.wintypes.HANDLE, ctypes.wintypes.DWORD,
        ctypes.POINTER(ctypes.wintypes.HANDLE))
    advapi32.GetTokenInformation.argtypes = (
        ctypes.wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
        ctypes.wintypes.DWORD, ctypes.POINTER(ctypes.wintypes.DWORD))

    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    token = ctypes.wintypes.HANDLE()
    if not advapi32.OpenProcessToken(handle, 0x0008, ctypes.byref(token)):
        kernel32.CloseHandle(handle)
        return None
    elevated = ctypes.wintypes.DWORD()
    returned = ctypes.wintypes.DWORD()
    ok = advapi32.GetTokenInformation(
        token, 20, ctypes.byref(elevated), ctypes.sizeof(elevated),
        ctypes.byref(returned))
    kernel32.CloseHandle(token)
    kernel32.CloseHandle(handle)
    return bool(elevated.value) if ok else None


def _uipi_would_block_click():
    """软件注入才受 UIPI 限制；CH9329 发的是硬件 HID 事件。"""
    if input_route() != "soft":
        return False
    hwnd = window.find_game_window()
    if not hwnd:
        return False
    game_admin = _process_elevated(_pid_of_window(hwnd))
    service_admin = _process_elevated(os.getpid())
    return game_admin is True and service_admin is False


def _uipi_error_message():
    return ("游戏以管理员运行，而服务不是管理员；鼠标点击会被 Windows 拦截。"
            "请在 WebUI 启动页选择「管理员权限启动」后重试")


def _focus_game():
    hwnd = window.find_game_window()
    if not hwnd:
        return
    try:
        ctypes.windll.user32.SetForegroundWindow(int(hwnd))
    except Exception:  # noqa: BLE001
        pass


def _record_click(kind, x, y, width, height, route):
    try:
        from web.routes.input_test import record_mouse_event
        record_mouse_event({"x": x, "y": y, "kind": kind, "input": route},
                           width, height)
    except Exception:  # noqa: BLE001
        pass


def click_point(point, kind, frame_point=None, frame=None):
    """用挂机当前鼠标出口点击一次；point 是屏幕坐标。"""
    if point is None:
        raise RuntimeError("无法把按钮映射到屏幕坐标")
    _ensure_screen_point(point)
    x, y = frame_point if frame_point is not None else point
    width = frame.shape[1] if frame is not None else None
    height = frame.shape[0] if frame is not None else None

    _focus_game()
    route = _move_cursor(point)
    time.sleep(0.04)
    _mouse_button(True)
    time.sleep(0.05)
    _mouse_button(False)

    time.sleep(0.02)
    _move_cursor(_park_point(point))

    _record_click(kind, x, y, width, height, route)
    return route


def _click_accept(frame, match):
    score, x, y, width, height, scale = match
    cx = x + ACCEPT_REL[0] * scale
    cy = y + ACCEPT_REL[1] * scale
    point = _screen_point(frame, cx, cy)
    route = click_point(point, "party-invite", (cx, cy), frame)
    with _lock:
        _state["clicks"] += 1
        _state["last_click"] = time.time()
        _state["error"] = ""
    print(f"[party] 识别到组队邀请 score={score:.3f}，点击 "
          f"({point[0]}, {point[1]}) / {route}", flush=True)


def _lie_running():
    try:
        from runtime import lie
        return bool(lie._state.get("running"))
    except Exception:  # noqa: BLE001
        return False


def _loop():
    hits = 0
    missing = 0
    waiting_gone = False
    while not _worker.stopping.is_set():
        if apppaths.PROFILE_SWITCHING:
            time.sleep(0.05)
            continue
        with _lock:
            enabled = _state["enabled"]
        if (not enabled or not _bot_running() or not screen.grabber.window_found
                or _lie_running()):
            time.sleep(0.15)
            continue
        try:
            frame = screen.grabber.snapshot()
            match = match_party_invite(frame)
            now = time.time()
            if match is not None:
                missing = 0
                hits += 1
                with _lock:
                    _state["last_score"] = round(match[0], 3)
                    _state["last_box"] = [match[1], match[2], match[3], match[4]]
                last_click = status()["last_click"]
                if (hits >= CONFIRM_HITS and not waiting_gone
                        and now - (last_click or 0) >= CLICK_COOLDOWN_S):
                    if _uipi_would_block_click():
                        with _lock:
                            _state["error"] = _uipi_error_message()
                        waiting_gone = True
                        hits = 0
                        time.sleep(1.0)
                        continue
                    try:
                        _click_accept(frame, match)
                    except Exception as e:  # noqa: BLE001
                        with _lock:
                            _state["error"] = f"{type(e).__name__}: {e}"
                        time.sleep(0.3)
                    finally:
                        waiting_gone = True
                        hits = 0
            else:
                hits = 0
                missing += 1
                with _lock:
                    _state["last_score"] = 0.0
                    _state["last_box"] = None
                if waiting_gone and missing >= 3:
                    waiting_gone = False
                    missing = 0
        except Exception as e:  # noqa: BLE001
            with _lock:
                _state["error"] = f"{type(e).__name__}: {e}"
            time.sleep(0.3)
            continue
        time.sleep(0.12)


def start():
    if os.environ.get("MAPLE_HEADLESS") == "1":
        return
    _worker.start(_loop)


def stop():
    _worker.stop()
