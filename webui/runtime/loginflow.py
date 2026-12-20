# -*- coding: utf-8 -*-
"""登录界面自动点击“连接”。

只有游戏画面命中纯登录背景时才扫描 sdologin 窗口；拿到登录窗口截图后
再匹配“连接”按钮，通过当前全局键鼠出口点一次。账号区在模板里已经挖空，
不依赖任何人的手机号。
"""
import ctypes
import os
import threading
import time

import win32con
import win32gui

from capture import login_overlay, screen
from infra import paths as apppaths
from infra.worker import Worker
from runtime import partyinvite, reconnect


CHECK_INTERVAL_S = 0.5
CLICK_COOLDOWN_S = 10.0

_lock = threading.RLock()
_state = {
    "last_score": 0.0,
    "last_box": None,
    "clicks": 0,
    "last_click": None,
    "error": "",
}
_worker = Worker("login-connect")


def status():
    with _lock:
        data = dict(_state)
    data["input"] = partyinvite.input_route()
    data["active"] = True
    return data


def _lie_running():
    try:
        from runtime import lie
        return bool(lie._state.get("running"))
    except Exception:  # noqa: BLE001
        return False


def _focus_login(hwnd):
    """登录框是游戏窗口的-owned popup；先把它抬到前台再点按钮。"""
    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    ctypes.windll.user32.SetForegroundWindow(int(hwnd))
    time.sleep(0.05)


def _click_connect(panel, rect, match):
    """把登录窗口里的按钮位置换算成屏幕坐标并点击一次。"""
    _score, x, y, width, height, _scale = match
    cx = x + width / 2.0
    cy = y + height / 2.0
    sx = rect["width"] / max(1, panel.shape[1])
    sy = rect["height"] / max(1, panel.shape[0])
    point = (int(round(rect["left"] + cx * sx)),
             int(round(rect["top"] + cy * sy)))
    route = partyinvite.click_point(
        point, "login-connect", frame_point=(cx, cy), frame=panel, focus=False)
    with _lock:
        _state["clicks"] += 1
        _state["last_click"] = time.time()
        _state["error"] = ""
    print(f"[login] 识别到连接按钮 score={match[0]:.3f}，点击 "
          f"({point[0]}, {point[1]}) / {route}", flush=True)
    return point, route


def _report_step(key, state, detail=""):
    try:
        reconnect.report_step(key, state, detail)
    except Exception:  # noqa: BLE001 步骤显示失败不影响登录
        pass


def _report_login_error(message):
    try:
        reconnect.report_login_error(message)
    except Exception:  # noqa: BLE001
        pass


def _verify_login_to_server(hwnd, timeout=reconnect.CONNECT_VERIFY_TIMEOUT_S):
    """确认登录窗口消失且选择服务器页面出现，才算第二步成功。"""
    deadline = time.monotonic() + timeout
    while True:
        current = login_overlay.login_hwnd()
        frame = screen.grabber.snapshot()
        reached = reconnect.match_login_header(frame)
        if not current and reached is not None:
            return True, "账号登录界面已消失，已进入选择服务器页面"
        if time.monotonic() >= deadline:
            if current:
                return False, "点击后登录窗口仍在"
            return False, "登录窗口已关闭，但没有出现选择服务器页面"
        time.sleep(reconnect.VERIFY_POLL_S)


def _record_miss():
    with _lock:
        _state["last_score"] = 0.0
        _state["last_box"] = None


def _loop():
    next_check = 0.0
    while not _worker.stopping.is_set():
        if apppaths.PROFILE_SWITCHING:
            time.sleep(0.05)
            continue
        if (not reconnect.is_enabled() or not reconnect.is_abnormal()
                or reconnect.is_retrying()):
            time.sleep(0.15)
            continue
        if not screen.grabber.window_found or _lie_running():
            time.sleep(0.15)
            continue
        now = time.monotonic()
        if now < next_check:
            time.sleep(0.1)
            continue
        try:
            frame = screen.grabber.snapshot()
            if not login_overlay.is_login_background(frame):
                login_overlay._stop_window_capture()
                _record_miss()
            else:
                hwnd = login_overlay.login_hwnd()
                if not hwnd:
                    _report_step("account_login", "running",
                                 "已识别账号登录背景，等待 sdologin.exe 登录窗口")
                    _record_miss()
                else:
                    _report_step("account_login", "running",
                                 "已找到账号登录窗口，正在确认“连接”按钮")
                    panel, rect = login_overlay.capture_login(hwnd)
                    panel_ok = login_overlay.login_panel_matched(hwnd, panel)
                    match = (login_overlay.match_connect_button(panel)
                             if panel_ok else None)
                    if not panel_ok:
                        _report_step("account_login", "failed",
                                     "登录木牌模板不匹配")
                        _record_miss()
                    elif match is None:
                        _report_step("account_login", "failed",
                                     "未识别到“连接”按钮")
                        _record_miss()
                    else:
                        with _lock:
                            _state["last_score"] = round(match[0], 3)
                            _state["last_box"] = [
                                match[1], match[2], match[3], match[4]]
                            last_click = _state["last_click"]
                        if not last_click or time.time() - last_click >= CLICK_COOLDOWN_S:
                            if partyinvite._uipi_would_block_click():
                                message = partyinvite._uipi_error_message()
                                _report_step("account_login", "failed", message)
                                with _lock:
                                    _state["error"] = message
                            else:
                                _report_step("account_login", "running",
                                             f"已识别“连接”按钮 score={match[0]:.3f}；正在点击")
                                _focus_login(hwnd)
                                _point, route = _click_connect(panel, rect, match)
                                ok, detail = _verify_login_to_server(hwnd)
                                if ok:
                                    _report_step(
                                        "account_login", "success",
                                        f"已点击连接 / {route}；{detail}")
                                else:
                                    _report_step("account_login", "failed", detail)
                                    with _lock:
                                        _state["error"] = detail
        except Exception as e:  # noqa: BLE001
            message = f"{type(e).__name__}: {e}"
            with _lock:
                _state["error"] = message
            _report_login_error(message)
        next_check = time.monotonic() + CHECK_INTERVAL_S


def start():
    if os.environ.get("MAPLE_HEADLESS") == "1":
        return
    _worker.start(_loop)


def stop():
    _worker.stop()
