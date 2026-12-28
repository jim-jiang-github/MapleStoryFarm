# -*- coding: utf-8 -*-
"""手机横屏触控 -> CH9329F 硬件鼠标。

游戏在前台时映射到游戏客户区；没有游戏窗口或抓屏已切到桌面时，
映射到主显示器整屏，用于手机远程控制电脑。硬件优先复用挂机已打开的
CH9329 连接，没有时保持一个常驻的纯 hid 出口，避免每次移动重新开串口。
"""
import threading
import time

import win32gui

from capture import screen, window
from inputs import sender as input_sender
from inputs.screen_geometry import primary_monitor_rect
from runtime import botrun


_lock = threading.RLock()
_owned_sender = None


def start():
    """无后台线程；服务生命周期占位。"""


def stop():
    """服务关闭时释放手机控制持有的串口。"""
    global _owned_sender
    with _lock:
        mouse, _owned_sender = _owned_sender, None
    if mouse is not None:
        try:
            mouse.close()
        except Exception:  # noqa: BLE001
            pass


def _active_target():
    hwnd = window.find_game_window()
    if not hwnd:
        return None
    try:
        if win32gui.IsIconic(hwnd):
            return None
        foreground = int(win32gui.GetForegroundWindow())
    except Exception:  # noqa: BLE001
        return None
    if foreground != int(hwnd):
        return None
    return hwnd


def _primary_monitor_region():
    rect = primary_monitor_rect()
    if not rect:
        return None
    left, top, right, bottom = rect
    return {
        "left": int(left),
        "top": int(top),
        "width": max(1, int(right) - int(left)),
        "height": max(1, int(bottom) - int(top)),
    }


def _resolve_region():
    """按当前抓屏来源决定触控映射区域，返回 (region, target, ignored)。"""
    mode = getattr(screen.grabber, "mode", "")
    if mode == "desktop":
        return _primary_monitor_region(), "desktop", False
    if mode == "locked":
        return None, "locked", True
    if mode == "screen":
        return window.screen_region(), "screen", False
    if mode in ("game_shot", "window"):
        if not _active_target():
            # 抓屏仍保留游戏帧，但游戏不在前台：静默忽略，避免点在别的窗口上。
            return None, "game", True
        return window.game_client_region(), "game", False
    # 服务刚启动尚未抓到第一帧：有前台游戏就按游戏，否则按主屏桌面。
    if _active_target():
        return window.game_client_region(), "game", False
    return _primary_monitor_region(), "desktop", False


def _validate_point(nx, ny):
    try:
        nx = float(nx)
        ny = float(ny)
    except (TypeError, ValueError):
        raise ValueError("触控坐标必须是 0~1 的数字") from None
    if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
        raise ValueError("触控坐标必须在 0~1 之间")
    return nx, ny


def _mouse_sender():
    """返回可用的 CH9329 出口；优先复用挂机连接，否则懒创建一个常驻出口。"""
    global _owned_sender
    shared = getattr(botrun.game_bot, "sender", None)
    if shared is not None and shared.hardware_ready():
        return shared
    if _owned_sender is not None and _owned_sender.hardware_ready():
        return _owned_sender
    if _owned_sender is not None:
        try:
            _owned_sender.close()
        except Exception:  # noqa: BLE001
            pass
        _owned_sender = None
    mouse = input_sender.Sender(mode="hid")
    if not mouse.hardware_ready():
        message = getattr(mouse, "err", "") or "CH9329 未连接"
        try:
            mouse.close()
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(f"CH9329 硬件鼠标不可用: {message}")
    _owned_sender = mouse
    return mouse


def _locate(nx, ny):
    nx, ny = _validate_point(nx, ny)
    region, target, ignored = _resolve_region()
    if ignored or not region:
        return None, target, True
    x = int(round(region["left"] + nx * region["width"]))
    y = int(round(region["top"] + ny * region["height"]))
    return (x, y, region["width"], region["height"]), target, False


def move(nx, ny):
    """把手机触控位置映射为鼠标移动（不按键），用于滑动光标。"""
    with _lock:
        located, target, ignored = _locate(nx, ny)
        if ignored:
            return {"ok": True, "ignored": True, "target": target}
        x, y, width, height = located
        try:
            mouse = _mouse_sender()
            mouse.mouse_move_abs(x, y, width, height)
            return {"ok": True, "x": x, "y": y, "route": "hid", "target": target}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "msg": str(e)}


def tap(nx, ny, button="left"):
    """在预览画面相对坐标 (nx, ny) 处点击一次鼠标左键或右键。"""
    if button not in ("left", "right"):
        raise ValueError("button 只支持 left / right")
    with _lock:
        located, target, ignored = _locate(nx, ny)
        if ignored:
            return {"ok": True, "ignored": True, "target": target}
        x, y, width, height = located
        mouse = None
        pressed = False
        try:
            mouse = _mouse_sender()
            mouse.mouse_move_abs(x, y, width, height)
            pressed = True
            mouse.mouse_button(True, button=button)
            time.sleep(0.02)
            mouse.mouse_button(False, force=True, button=button)
            pressed = False
            return {
                "ok": True, "button": button, "x": x, "y": y,
                "route": "hid", "target": target,
            }
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "msg": str(e)}
        finally:
            if mouse is not None and pressed:
                try:
                    mouse.mouse_button(False, force=True, button=button)
                except Exception:  # noqa: BLE001
                    pass
