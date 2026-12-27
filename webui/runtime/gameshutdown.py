# -*- coding: utf-8 -*-
"""定时优雅结束游戏：到点先停挂机/释放按键，再请求游戏窗口正常关闭。"""
import threading
import time

import win32gui

from capture import window
from infra.worker import Worker
from runtime import botrun, reconnect


MIN_MINUTES = 1
MAX_MINUTES = 720
DEFAULT_MINUTES = 30
POLL_INTERVAL_S = 0.5

_lock = threading.RLock()
_worker = Worker("game-shutdown")
_state = {
    "enabled": False,
    "minutes": DEFAULT_MINUTES,
    "end_at": None,
    "remaining_s": 0.0,
    "result": "",
    "error": "",
    "generation": 0,
}


def _format_remaining(seconds):
    seconds = max(0, int(seconds + 0.999))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}小时{minutes}分"
    if minutes:
        return f"{minutes}分{secs}秒"
    return f"{secs}秒"


def status():
    with _lock:
        end_at = _state["end_at"]
        remaining = max(0.0, end_at - time.time()) if end_at else 0.0
        return {
            "enabled": bool(_state["enabled"]),
            "minutes": int(_state["minutes"]),
            "end_at": end_at,
            "remaining_s": round(remaining, 1),
            "remaining_text": _format_remaining(remaining) if end_at else "",
            "result": _state["result"],
            "error": _state["error"],
        }


def configure(minutes):
    """设定或重设定时，单位分钟。"""
    if isinstance(minutes, bool):
        raise ValueError("定时分钟数必须是整数")
    try:
        value = int(minutes)
        if float(minutes) != value:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError("定时分钟数必须是整数") from None
    if isinstance(minutes, bool) or not (MIN_MINUTES <= value <= MAX_MINUTES):
        raise ValueError(f"定时分钟数需在 {MIN_MINUTES}~{MAX_MINUTES} 之间")
    with _lock:
        _state["enabled"] = True
        _state["minutes"] = value
        _state["end_at"] = time.time() + value * 60.0
        _state["remaining_s"] = value * 60.0
        _state["result"] = ""
        _state["error"] = ""
        _state["generation"] += 1
        _worker.start(_loop)
    return status()


def cancel():
    with _lock:
        _state["enabled"] = False
        _state["end_at"] = None
        _state["remaining_s"] = 0.0
        _state["result"] = "已取消定时结束游戏"
        _state["error"] = ""
        _state["generation"] += 1
    # 必须在锁外 join：_loop 醒来时要拿同一把锁，持锁 stop 会互相等待。
    if _worker.is_alive():
        _worker.stop()
    return status()


def start():
    """服务生命周期入口；只有用户设定定时后才真正启动工作线程。"""


def stop():
    cancel()


def _close_with_hid_alt_f4(hwnd):
    """WM_CLOSE 被 UIPI 拦截时，用硬件键盘切到游戏再发 Alt+F4。"""
    shared = getattr(getattr(botrun, "game_bot", None), "sender", None)
    owned = False
    try:
        if shared is not None and shared.active_route() == "hid":
            key_sender = shared
        else:
            from inputs import sender as input_sender
            key_sender = input_sender.Sender(mode="hid")
            owned = True
    except Exception as e:  # noqa: BLE001
        return False, f"CH9329 硬件通道不可用: {type(e).__name__}: {e}"
    try:
        for _ in range(3):
            if int(win32gui.GetForegroundWindow()) == int(hwnd):
                break
            ok, _ = key_sender.set_keys(("AltLeft", "Tab"), True)
            if not ok:
                return False, "硬件 Alt+Tab 切换失败: " + (getattr(key_sender, "err", "") or "未知原因")
            time.sleep(0.05)
            key_sender.set_keys(("Tab",), False)
            time.sleep(0.25)
            key_sender.set_keys(("AltLeft",), False)
            time.sleep(0.25)
        if int(win32gui.GetForegroundWindow()) != int(hwnd):
            return False, "硬件 Alt+Tab 未能切到游戏窗口，请手动点一下游戏窗口再试"
        ok, _ = key_sender.set_keys(("AltLeft", "F4"), True)
        if not ok:
            return False, "硬件 Alt+F4 发送失败: " + (getattr(key_sender, "err", "") or "未知原因")
        time.sleep(0.08)
        return True, "已通过硬件 Alt+F4 请求关闭游戏"
    except Exception as e:  # noqa: BLE001
        return False, f"硬件 Alt+F4 发送失败: {type(e).__name__}: {e}"
    finally:
        try:
            key_sender.set_keys(("AltLeft", "Tab", "F4"), False, force=True)
        except Exception:  # noqa: BLE001
            pass
        if owned:
            try:
                key_sender.close()
            except Exception:  # noqa: BLE001
                pass


def _loop():
    while True:
        if _worker.stopping.is_set():
            return
        with _lock:
            if not _state["enabled"] or _state["end_at"] is None:
                return
            generation = _state["generation"]
            remaining = _state["end_at"] - time.time()
        if remaining > 0:
            time.sleep(min(POLL_INTERVAL_S, remaining))
            continue

        try:
            botrun.stop_for_profile_switch()
            reconnect.set_enabled(False)
            ok, message = window.close_game_window(
                on_uipi_denied=_close_with_hid_alt_f4)
        except Exception as e:  # noqa: BLE001
            ok, message = False, f"结束游戏失败: {type(e).__name__}: {e}"

        with _lock:
            # 关闭窗口期间用户重新设定了定时，旧循环不能清掉新计划。
            if generation != _state["generation"]:
                return
            _state["enabled"] = False
            _state["end_at"] = None
            _state["remaining_s"] = 0.0
            _state["result"] = message
            _state["error"] = "" if ok else message
        return
