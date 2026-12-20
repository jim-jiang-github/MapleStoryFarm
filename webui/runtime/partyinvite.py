# -*- coding: utf-8 -*-
"""组队邀请识别、接受按钮点击，以及社区功能面板的退出组队。

邀请框上方两行随机，面板里的队员、人数和滚动条也会变化；
两者都用透明掩码挖掉可变区域，只匹配固定边框和标题。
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
from inputs import keymap
from inputs.screen_geometry import monitor_rect_for_point, virtual_screen


ROOT = apppaths.RES_DIR.parent
TEMPLATE_FILE = ROOT / "assets" / "group_template.png"
MATCH_DIFF_THRESH = 0.06  # 归一化像素差；越低越接近模板
SCALES = (0.90, 0.95, 1.00, 1.05, 1.10)
CONFIRM_HITS = 2
CLICK_COOLDOWN_S = 2.0
# 橙色圆圈按钮中心在原模板里的位置，模板匹配后按比例换算。
ACCEPT_REL = (190.5, 11.0)

PANEL_TEMPLATE_FILE = ROOT / "assets" / "party_panel_template.png"
PANEL_MATCH_DIFF_THRESH = 0.08
PANEL_SCALES = (0.90, 0.95, 1.00, 1.05, 1.10)
LEAVE_ATTEMPTS = 3
PANEL_OPEN_WAIT_S = 0.45
# 绿色“退出”按钮中心在面板模板里的位置。
EXIT_REL = (215.0, 368.5)

LEFT_PANEL_TEMPLATE_FILE = ROOT / "assets" / "party_panel_left_template.png"
# 退出前后只剩底部按钮颜色不同，阈值必须更严格，避免提前关窗。
LEFT_PANEL_MATCH_DIFF_THRESH = 0.02
CLOSE_ATTEMPTS = 3
CLOSE_WAIT_S = 0.25
# 右上角关闭按钮中心在退出成功模板里的位置。
CLOSE_REL = (294.5, 9.5)

_lock = threading.RLock()
_state = {
    "enabled": True,
    "last_score": 0.0,
    "last_box": None,
    "clicks": 0,
    "last_click": None,
    "panel_score": 0.0,
    "panel_box": None,
    "leave_clicks": 0,
    "leave_last_click": None,
    "left_panel_score": 0.0,
    "left_panel_box": None,
    "close_clicks": 0,
    "close_last_click": None,
    "error": "",
}
_worker = Worker("party-invite")
_template = None
_mask = None
_panel_template = None
_panel_mask = None
_left_template = None
_left_mask = None


def _load_template():
    global _template, _mask
    if _template is None:
        raw = cv2.imread(str(TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.shape[2] < 4:
            raise RuntimeError(f"透明模板不可用: {TEMPLATE_FILE}")
        _template = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
        _mask = (raw[:, :, 3] > 0).astype(np.uint8) * 255
    return _template, _mask


def _load_panel_template():
    global _panel_template, _panel_mask
    if _panel_template is None:
        raw = cv2.imread(str(PANEL_TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.shape[2] < 4:
            raise RuntimeError(f"透明面板模板不可用: {PANEL_TEMPLATE_FILE}")
        _panel_template = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
        _panel_mask = (raw[:, :, 3] > 0).astype(np.uint8) * 255
    return _panel_template, _panel_mask


def _load_left_template():
    global _left_template, _left_mask
    if _left_template is None:
        raw = cv2.imread(str(LEFT_PANEL_TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.shape[2] < 4:
            raise RuntimeError(f"透明退出面板模板不可用: {LEFT_PANEL_TEMPLATE_FILE}")
        _left_template = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
        _left_mask = (raw[:, :, 3] > 0).astype(np.uint8) * 255
    return _left_template, _left_mask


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


def _match_template(frame, template, mask, scales, threshold):
    """按多个缩放比做带掩码的归一化像素差匹配。"""
    if frame is None or min(frame.shape[:2]) < 64:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    best = None
    for scale in scales:
        tw = max(1, int(round(template.shape[1] * scale)))
        th = max(1, int(round(template.shape[0] * scale)))
        if tw > gray.shape[1] or th > gray.shape[0]:
            continue
        tpl = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
        msk = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
        result = cv2.matchTemplate(gray, tpl, cv2.TM_SQDIFF_NORMED, mask=msk)
        diff, _, loc, _ = cv2.minMaxLoc(result)
        if not np.isfinite(diff):
            continue
        if best is None or diff < best[0]:
            best = (float(diff), int(loc[0]), int(loc[1]), tw, th, scale)
    if best is None or best[0] > threshold:
        return None
    diff, x, y, tw, th, scale = best
    score = 1.0 - max(0.0, min(1.0, diff))
    return score, x, y, tw, th, scale


def match_party_panel(frame):
    """识别社区功能面板，返回 (score, x, y, w, h, scale)。"""
    template, mask = _load_panel_template()
    return _match_template(frame, template, mask,
                           PANEL_SCALES, PANEL_MATCH_DIFF_THRESH)


def match_party_left_panel(frame):
    """识别退出成功后的面板：退出按钮已经变灰。"""
    template, mask = _load_left_template()
    return _match_template(frame, template, mask,
                           PANEL_SCALES, LEFT_PANEL_MATCH_DIFF_THRESH)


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


def leave_once():
    """找社区功能面板并点“退出”；找不到就按组队键后再找，共 3 次。"""
    try:
        if _uipi_would_block_click():
            message = _uipi_error_message()
            with _lock:
                _state["error"] = message
            return {"ok": False, "msg": message}

        pressed_p = 0
        for attempt in range(1, LEAVE_ATTEMPTS + 1):
            frame = screen.grabber.snapshot()
            match = match_party_panel(frame)
            if match is not None:
                score, x, y, width, height, scale = match
                with _lock:
                    _state["panel_score"] = round(score, 3)
                    _state["panel_box"] = [x, y, width, height]
                _click_exit(frame, match)
                closed = _confirm_left_and_close()
                return {
                    "ok": True,
                    "attempts": attempt,
                    "pressed_p": pressed_p,
                    "score": round(score, 3),
                    "box": [x, y, width, height],
                    "clicks": _state["leave_clicks"],
                    "closed": bool(closed.get("ok")),
                    "close_attempts": closed.get("attempts", 0),
                    "close_msg": closed.get("msg", ""),
                }

            with _lock:
                _state["panel_score"] = 0.0
                _state["panel_box"] = None
            if attempt < LEAVE_ATTEMPTS:
                _press_party_key()
                pressed_p += 1
                time.sleep(PANEL_OPEN_WAIT_S)

        message = f"按 {keymap._key_label(_party_key())} 重试 {LEAVE_ATTEMPTS} 次，仍未识别到社区功能面板"
        with _lock:
            _state["error"] = message
        return {
            "ok": False,
            "msg": message,
            "attempts": LEAVE_ATTEMPTS,
            "pressed_p": pressed_p,
        }
    except Exception as e:  # noqa: BLE001
        message = f"{type(e).__name__}: {e}"
        with _lock:
            _state["error"] = message
        return {"ok": False, "msg": message}


def _confirm_left_and_close():
    """确认已经退出成功，再点右上角关闭；匹配不到就不关窗。"""
    for attempt in range(1, CLOSE_ATTEMPTS + 1):
        time.sleep(CLOSE_WAIT_S)
        frame = screen.grabber.snapshot()
        match = match_party_left_panel(frame)
        if match is None:
            with _lock:
                _state["left_panel_score"] = 0.0
                _state["left_panel_box"] = None
            continue

        score, x, y, width, height, scale = match
        with _lock:
            _state["left_panel_score"] = round(score, 3)
            _state["left_panel_box"] = [x, y, width, height]
        _click_close(frame, match)
        return {"ok": True, "attempts": attempt, "score": round(score, 3)}

    message = "已点击退出，但未识别到退出成功界面，面板未关闭"
    with _lock:
        _state["error"] = message
    return {"ok": False, "msg": message, "attempts": CLOSE_ATTEMPTS}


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


def _load_bot_cfg():
    from bot import config

    return config.load_cfg()


def _party_key():
    return _load_bot_cfg().get("party_key") or "KeyP"


def _press_party_key():
    sender = _input_sender()
    if sender is None or not callable(sender):
        raise RuntimeError("全局键鼠出口尚未初始化")
    key = _party_key()
    _focus_game()
    down = sender(key, True)
    try:
        if isinstance(down, tuple) and not down[0]:
            raise RuntimeError(str(down[1]) if len(down) > 1 else "按键发送失败")
    finally:
        sender(key, False)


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
            "请在 WebUI 启动页选择「软件模拟键鼠」后重试")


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


def click_point(point, kind, frame_point=None, frame=None, focus=True):
    """用挂机当前鼠标出口点击一次；point 是屏幕坐标。"""
    if point is None:
        raise RuntimeError("无法把按钮映射到屏幕坐标")
    _ensure_screen_point(point)
    x, y = frame_point if frame_point is not None else point
    width = frame.shape[1] if frame is not None else None
    height = frame.shape[0] if frame is not None else None

    if focus:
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


def _click_exit(frame, match):
    score, x, y, width, height, scale = match
    cx = x + EXIT_REL[0] * scale
    cy = y + EXIT_REL[1] * scale
    point = _screen_point(frame, cx, cy)
    route = click_point(point, "party-leave", (cx, cy), frame)
    with _lock:
        _state["leave_clicks"] += 1
        _state["leave_last_click"] = time.time()
        _state["error"] = ""
    print(f"[party] 识别到社区功能面板 score={score:.3f}，点击退出 "
          f"({point[0]}, {point[1]}) / {route}", flush=True)


def _click_close(frame, match):
    score, x, y, width, height, scale = match
    cx = x + CLOSE_REL[0] * scale
    cy = y + CLOSE_REL[1] * scale
    point = _screen_point(frame, cx, cy)
    route = click_point(point, "party-close", (cx, cy), frame)
    with _lock:
        _state["close_clicks"] += 1
        _state["close_last_click"] = time.time()
        _state["error"] = ""
    print(f"[party] 识别到退出成功界面 score={score:.3f}，点击关闭 "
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
