# -*- coding: utf-8 -*-
"""手机横屏触控 -> CH9329F 硬件鼠标与键盘。

游戏在前台时映射到游戏客户区；没有游戏窗口或抓屏已切到桌面时，
映射到主显示器整屏，用于手机远程控制电脑。硬件优先复用挂机已打开的
CH9329 连接，没有时保持一个常驻的纯 hid 出口，避免每次移动重新开串口。
"""
import math
import threading
import time

import win32gui

from capture import login_overlay, screen, window
from inputs import keymap
from inputs import sender as input_sender
from inputs.screen_geometry import cursor_pos, primary_monitor_rect
from runtime import botrun
from runtime import priority


_lock = threading.RLock()
_owned_sender = None
_move_remainder = (0.0, 0.0)
_move_region = None
_move_abs_cursor = None
_move_last_at = 0.0
_last_focus_attempt = 0.0
_cached_game_hwnd = 0
_cached_game_at = 0.0
_last_move_ms = 0.0
_last_move_at = 0.0
_last_move_mode = ""
_last_lookup_ms = 0.0
_last_hid_ms = 0.0
_last_target = ""
_phone_keys_down = set()
_phone_mouse_button = ""
_GAME_HWND_TTL_S = 30.0
# CH9329 串口写完到 Windows 处理完绝对 HID 报告有几十毫秒的延迟。
# 这段窗口内直接读 GetCursorPos 会拿到旧位置，把已移动的光标拉回去。
_MODEL_TRUST_S = 0.18


def start():
    """无后台线程；服务生命周期占位。"""


def stop():
    """服务关闭时释放手机控制持有的按键和串口。"""
    global _owned_sender, _move_remainder, _move_region
    global _move_abs_cursor, _move_last_at, _last_focus_attempt
    global _cached_game_hwnd, _cached_game_at, _phone_keys_down, _phone_mouse_button
    with _lock:
        mouse, _owned_sender = _owned_sender, None
        keys, _phone_keys_down = set(_phone_keys_down), set()
        held_button, _phone_mouse_button = _phone_mouse_button, ""
        _move_remainder = (0.0, 0.0)
        _move_region = None
        _move_abs_cursor = None
        _move_last_at = 0.0
        _last_focus_attempt = 0.0
        _cached_game_hwnd = 0
        _cached_game_at = 0.0
    senders = [mouse] if mouse is not None else []
    if keys or held_button:
        shared = getattr(botrun.game_bot, "sender", None)
        if (shared is not None and shared is not mouse
                and shared.hardware_ready()):
            senders.append(shared)
    if keys:
        for sender in senders:
            try:
                sender.set_hardware_keys(sorted(keys), False, force=True)
            except Exception:  # noqa: BLE001
                pass
    if held_button:
        for sender in senders:
            try:
                sender.mouse_button(
                    False, force=True, button=held_button, strict_hid=True)
            except Exception:  # noqa: BLE001
                pass
    if mouse is not None:
        try:
            mouse.close()
        except Exception:  # noqa: BLE001
            pass


def _active_target():
    """返回当前前台游戏窗口；短缓存避免每个鼠标事件都 EnumWindows。"""
    global _cached_game_hwnd, _cached_game_at
    now = time.monotonic()
    hwnd = int(_cached_game_hwnd or 0)
    if hwnd and now - _cached_game_at < _GAME_HWND_TTL_S:
        try:
            if not win32gui.IsWindow(hwnd) or win32gui.IsIconic(hwnd):
                hwnd = 0
        except Exception:  # noqa: BLE001
            hwnd = 0
    else:
        hwnd = 0
    if not hwnd:
        hwnd = int(window.find_game_window() or 0)
        _cached_game_hwnd = hwnd
        _cached_game_at = now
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


def _login_foreground():
    """登录窗口位于前台时，预览仍显示游戏客户区及其上叠加的登录窗口。"""
    try:
        foreground = int(win32gui.GetForegroundWindow())
        # 只认预览流程当前确认并脱敏的窗口，鼠标控制路径不自行扫描。
        hwnd = int(login_overlay.preview_hwnd())
        if not foreground or not hwnd:
            return False
        foreground_root = int(win32gui.GetAncestor(foreground, 2)) or foreground
        login_root = int(win32gui.GetAncestor(hwnd, 2)) or hwnd
        return foreground_root == login_root
    except Exception:  # noqa: BLE001 查询失败不能放开其他窗口
        return False


def _activate_phone_target():
    """手机开始操作时把游戏或已确认的登录窗口切到前台，并再次校验。"""
    global _last_focus_attempt, _cached_game_hwnd, _cached_game_at
    if _active_target() or _login_foreground():
        return True
    now = time.monotonic()
    if now - _last_focus_attempt < 1.0:
        return False
    _last_focus_attempt = now

    login_hwnd = login_overlay.preview_hwnd()
    if login_hwnd:
        try:
            if win32gui.IsIconic(login_hwnd):
                win32gui.ShowWindow(login_hwnd, 9)  # SW_RESTORE
            win32gui.SetForegroundWindow(login_hwnd)
            if _login_foreground():
                return True
        except Exception:  # noqa: BLE001 前置失败后仍可尝试游戏主窗口
            pass

    _cached_game_hwnd = 0
    _cached_game_at = 0.0
    if window.find_game_window():
        ok, _message = window.bring_to_front()
        if ok and _active_target():
            return True
    return False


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


def _resolve_region(allow_focus=False):
    """按当前抓屏来源决定触控映射区域，返回 (region, target, ignored)。"""
    mode = getattr(screen.grabber, "mode", "")
    if mode == "desktop":
        return _primary_monitor_region(), "desktop", False
    if mode == "locked":
        return None, "locked", True
    if mode == "screen":
        return window.screen_region(), "screen", False
    if mode in ("game_shot", "window"):
        hwnd = _active_target()
        active = bool(hwnd or _login_foreground())
        if not active and allow_focus:
            active = _activate_phone_target()
        if not active:
            # 抓屏仍保留游戏帧，但游戏和登录窗口都不在前台：静默忽略，
            # 避免点在别的窗口上。
            return None, "game", True
        return window.game_client_region(hwnd), "game", False
    # 服务刚启动尚未抓到第一帧：有前台游戏就按游戏，否则按主屏桌面。
    hwnd = _active_target()
    active = bool(hwnd or _login_foreground())
    if not active and allow_focus:
        active = _activate_phone_target()
    if active:
        return window.game_client_region(hwnd), "game", False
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


def _validate_delta(dx, dy):
    try:
        dx = float(dx)
        dy = float(dy)
    except (TypeError, ValueError):
        raise ValueError("滑动位移必须是数字") from None
    if not (math.isfinite(dx) and math.isfinite(dy)):
        raise ValueError("滑动位移必须是有效数字")
    # 单次事件最多跨一屏，避免异常触摸坐标让鼠标飞出屏幕。
    return max(-1.0, min(1.0, dx)), max(-1.0, min(1.0, dy))


def _validate_button(button):
    if button not in ("left", "right"):
        raise ValueError("button 只支持 left / right")
    return button


def _hardware_sender(label="硬件鼠标"):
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
    sender = input_sender.Sender(mode="hid")
    if not sender.hardware_ready():
        message = getattr(sender, "err", "") or "CH9329 未连接"
        try:
            sender.close()
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(f"CH9329 {label}不可用: {message}")
    _owned_sender = sender
    return sender


def _mouse_sender():
    return _hardware_sender("硬件鼠标")


def _lie_priority_active():
    return priority.paused()


_PHONE_DIRECTIONS = ("up", "down", "left", "right")
_PHONE_ACTIONS = ("jump", "skill")
_PHONE_TYPE_SPECIAL = {
    " ": "Space", chr(10): "Enter", chr(13): "Enter",
    chr(9): "Tab", chr(8): "Backspace",
}
_PHONE_TYPE_PUNCT = {
    "!": ("Digit1", True), "@": ("Digit2", True), "#": ("Digit3", True),
    "$": ("Digit4", True), "%": ("Digit5", True), "^": ("Digit6", True),
    "&": ("Digit7", True), "*": ("Digit8", True),
    "(": ("Digit9", True), ")": ("Digit0", True),
    chr(96): ("Backquote", False), chr(126): ("Backquote", True),
    "-": ("Minus", False), "_": ("Minus", True),
    "=": ("Equal", False), "+": ("Equal", True),
    "[": ("BracketLeft", False), "{": ("BracketLeft", True),
    "]": ("BracketRight", False), "}": ("BracketRight", True),
    chr(92): ("Backslash", False), "|": ("Backslash", True),
    ";": ("Semicolon", False), ":": ("Semicolon", True),
    chr(39): ("Quote", False), chr(34): ("Quote", True),
    ",": ("Comma", False), "<": ("Comma", True),
    ".": ("Period", False), ">": ("Period", True),
    "/": ("Slash", False), "?": ("Slash", True),
}
_PHONE_TYPE_MAX_CHARS = 128


def _phone_char_keys(char):
    """把手机输入的字符转成 CH9329 键名和是否需要 Shift。"""
    if char in _PHONE_TYPE_SPECIAL:
        return _PHONE_TYPE_SPECIAL[char], False
    if char in _PHONE_TYPE_PUNCT:
        return _PHONE_TYPE_PUNCT[char]
    if "a" <= char <= "z":
        return f"Key{char.upper()}", False
    if "A" <= char <= "Z":
        return f"Key{char}", True
    if "0" <= char <= "9":
        return f"Digit{char}", False
    return None


def _phone_key_map(cfg):
    """手机逻辑键映射：方向固定为键盘方向键，跳跃/技能读取挂机设置。"""
    mapping = {name: name for name in _PHONE_DIRECTIONS}
    jump = str((cfg or {}).get("jump_key") or "").strip()
    if jump in keymap.CODE_VK:
        mapping["jump"] = jump
    skills = (cfg or {}).get("skills") or []
    if skills and isinstance(skills[0], dict):
        skill = str(skills[0].get("key") or "").strip()
        if skill in keymap.CODE_VK:
            mapping["skill"] = skill
    return mapping


def _normalize_phone_keys(logical_keys):
    if isinstance(logical_keys, str):
        raw = [logical_keys]
    elif isinstance(logical_keys, (list, tuple, set)):
        raw = logical_keys
    else:
        raise ValueError("手机键盘状态必须是按键列表")
    out = []
    for item in raw:
        name = str(item or "").strip()
        if name in _PHONE_DIRECTIONS or name in _PHONE_ACTIONS:
            if name not in out:
                out.append(name)
    return out


def set_keys(logical_keys):
    """更新手机键盘按住状态；只走 CH9329，跳跃/技能按键按当前挂机配置解析。"""
    global _phone_keys_down
    requested = _normalize_phone_keys(logical_keys)
    cfg, _ = botrun.game_bot.snapshot()
    mapping = _phone_key_map(cfg)
    desired = {mapping[name] for name in requested if name in mapping}
    missing = [name for name in requested if name not in mapping]
    if desired and _lie_priority_active():
        return {"ok": False, "msg": "测谎正在进行，手机输入已暂停", "pressed": []}
    with _lock:
        old = set(_phone_keys_down)
        if cfg.get("on") and desired:
            return {
                "ok": False,
                "msg": "挂机运行中，请先停止挂机再使用手机键盘",
                "pressed": sorted(old),
            }
        if not desired and not old:
            result = {"ok": True, "pressed": []}
            if missing:
                result["missing"] = missing
            return result
        try:
            sender = _hardware_sender("硬件键盘")
            if not desired:
                ok, _route = sender.set_hardware_keys(
                    sorted(old), False, force=True)
                _phone_keys_down = set()
                if not ok:
                    return {"ok": False, "msg": getattr(sender, "err", "")
                            or "CH9329 键盘抬起失败"}
                return {"ok": True, "pressed": []}
            ok, _route = sender.set_hardware_keys(sorted(desired), True)
            if not ok:
                _phone_keys_down = set()
                return {"ok": False, "msg": getattr(sender, "err", "")
                        or "CH9329 键盘按下失败"}
            removed = old - desired
            if removed:
                ok, _route = sender.set_hardware_keys(
                    sorted(removed), False, force=True)
                if not ok:
                    _phone_keys_down = set()
                    return {"ok": False, "msg": getattr(sender, "err", "")
                            or "CH9329 键盘松开失败"}
            _phone_keys_down = set(desired)
            result = {"ok": True, "pressed": sorted(desired)}
            if missing:
                result["missing"] = missing
            return result
        except Exception as e:  # noqa: BLE001 硬件错误统一交给工作队列提示
            _phone_keys_down = set()
            return {"ok": False, "msg": str(e)}


def set_mouse_button(down, button="left", nx=None, ny=None):
    """按住或释放手机鼠标键；长按拖动期间移动消息只改光标，不重复按键。"""
    global _phone_mouse_button, _move_remainder, _move_region
    global _move_abs_cursor, _move_last_at
    button = _validate_button(button)
    down = bool(down)
    if down and _lie_priority_active():
        return {"ok": False, "msg": "测谎正在进行，手机输入已暂停"}
    with _lock:
        if not down:
            if not _phone_mouse_button:
                return {"ok": True, "button": button, "ignored": True}
            release_button = _phone_mouse_button
            try:
                mouse = _mouse_sender()
                mouse.mouse_button(False, force=True, button=release_button,
                                   strict_hid=True)
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "msg": str(e)}
            _phone_mouse_button = ""
            return {"ok": True, "button": release_button, "route": "hid"}
        if _phone_mouse_button == button:
            return {"ok": True, "button": button, "held": True}
        if _phone_mouse_button:
            return {"ok": False, "msg": "已有手机鼠标键按住，请先释放"}
        if nx is not None and ny is not None:
            located, target, ignored = _locate(nx, ny)
        else:
            region, target, ignored = _resolve_region(allow_focus=True)
            located = None
        if ignored:
            return {"ok": True, "ignored": True, "target": target}
        mouse = None
        try:
            mouse = _mouse_sender()
            if located is not None:
                x, y, width, height = located
                _move_remainder = (0.0, 0.0)
                _move_region = None
                mouse.mouse_move_abs(x, y, width, height, strict_hid=True)
                _move_abs_cursor = (x, y)
                _move_last_at = time.monotonic()
            mouse.mouse_button(True, button=button, strict_hid=True)
            _phone_mouse_button = button
            return {"ok": True, "button": button, "route": "hid", "target": target}
        except Exception as e:  # noqa: BLE001
            if mouse is not None:
                try:
                    mouse.mouse_button(False, force=True, button=button,
                                       strict_hid=True)
                except Exception:  # noqa: BLE001
                    pass
            return {"ok": False, "msg": str(e)}


def type_text(text):
    """把手机软键盘输入的文本逐字发成 CH9329 硬件按键，不回退软件注入。"""
    raw = "" if text is None else str(text)
    if raw and _lie_priority_active():
        return {"ok": False, "msg": "测谎正在进行，手机输入已暂停"}
    text = raw.replace(chr(13) + chr(10), chr(10)).replace(chr(13), chr(10))
    if len(text) > _PHONE_TYPE_MAX_CHARS:
        raise ValueError(f"单次最多输入 {_PHONE_TYPE_MAX_CHARS} 个字符")
    mapped = []
    for char in text:
        pair = _phone_char_keys(char)
        if pair is None:
            raise ValueError(f"键盘输入不支持字符: {char}")
        mapped.append(pair)
    if not mapped:
        return {"ok": True, "chars": 0}
    cfg, _ = botrun.game_bot.snapshot()
    with _lock:
        if cfg.get("on"):
            return {"ok": False, "msg": "挂机运行中，请先停止挂机再使用手机键盘输入"}
        if _phone_keys_down:
            return {"ok": False, "msg": "请先松开手机方向键和动作键再输入文字"}
        sender = _hardware_sender("硬件键盘")
        pressed = []
        try:
            for name, shift in mapped:
                keys = ["ShiftLeft", name] if shift else [name]
                ok, _route = sender.set_hardware_keys(keys, True)
                if not ok:
                    return {"ok": False, "msg": getattr(sender, "err", "")
                            or "CH9329 键盘按下失败"}
                pressed = keys
                time.sleep(0.012)
                ok, _route = sender.set_hardware_keys(keys, False, force=True)
                pressed = []
                if not ok:
                    return {"ok": False, "msg": getattr(sender, "err", "")
                            or "CH9329 键盘抬起失败"}
                time.sleep(0.008)
            return {"ok": True, "chars": len(mapped)}
        except Exception as e:  # noqa: BLE001 硬件错误统一交给工作队列提示
            return {"ok": False, "msg": str(e)}
        finally:
            if pressed:
                try:
                    sender.set_hardware_keys(pressed, False, force=True)
                except Exception:  # noqa: BLE001
                    pass


def diagnostics():
    """返回最近一次移动耗时和当前串口信息，供延迟排查。"""
    with _lock:
        sender = _owned_sender
        if sender is None:
            shared = getattr(botrun.game_bot, "sender", None)
            if shared is not None and shared.hardware_ready():
                sender = shared
        hid = getattr(sender, "hid", None) if sender is not None else None
        return {
            "move_ms": round(_last_move_ms, 2),
            "lookup_ms": round(_last_lookup_ms, 2),
            "hid_ms": round(_last_hid_ms, 2),
            "move_age_ms": (round((time.monotonic() - _last_move_at) * 1000, 1)
                            if _last_move_at else None),
            "move_mode": _last_move_mode,
            "target": _last_target,
            "capture_mode": getattr(screen.grabber, "mode", ""),
            "baud": getattr(hid, "baud", None),
            "hardware": bool(sender is not None and sender.hardware_ready()),
            "keys_down": sorted(_phone_keys_down),
            "mouse_button_down": _phone_mouse_button,
        }


def _locate(nx, ny):
    nx, ny = _validate_point(nx, ny)
    region, target, ignored = _resolve_region(allow_focus=True)
    if ignored or not region:
        return None, target, True
    x = int(round(region["left"] + nx * region["width"]))
    y = int(round(region["top"] + ny * region["height"]))
    return (x, y, region["width"], region["height"]), target, False


def cursor_position():
    """返回系统鼠标在远程控制区域内的归一化位置，供预览叠加光标。"""
    global _move_abs_cursor
    with _lock:
        region, target, ignored = _resolve_region(allow_focus=False)
        controllable = not ignored
        if ignored and target == "game":
            # 输入仍保持安全忽略，但预览需要继续显示真实光标位置。
            region = window.game_client_region()
        if not region:
            return None
        now = time.monotonic()
        if _move_abs_cursor is not None and now - _move_last_at < _MODEL_TRUST_S:
            x, y = _move_abs_cursor
        else:
            point = cursor_pos()
            if point is None:
                return None
            x, y = point
            _move_abs_cursor = (x, y)
        left, top = int(region["left"]), int(region["top"])
        width, height = max(1, int(region["width"])), max(1, int(region["height"]))
        if not (left <= x < left + width and top <= y < top + height):
            if target != "game":
                return None
            # 游戏抓屏一直在显示时，即使真实光标暂时在窗口外，也在游戏画面
            # 最近边缘显示橙色光标，让手机端知道需要继续滑动把它移回游戏。
            x = min(max(x, left), left + width - 1)
            y = min(max(y, top), top + height - 1)
            controllable = False
        return {
            "x": (x - left) / width,
            "y": (y - top) / height,
            "target": target,
            "controllable": controllable,
        }


def move(nx, ny):
    """把手机触控位置映射为鼠标移动（不按键），用于滑动光标。"""
    global _move_remainder, _move_region, _move_abs_cursor, _move_last_at
    global _last_move_ms, _last_move_at, _last_move_mode
    global _last_lookup_ms, _last_hid_ms, _last_target
    started = time.perf_counter()
    if _lie_priority_active():
        return {"ok": False, "msg": "测谎正在进行，手机输入已暂停"}
    with _lock:
        located, target, ignored = _locate(nx, ny)
        _last_target = target
        _last_lookup_ms = (time.perf_counter() - started) * 1000
        if ignored:
            _last_move_ms = (time.perf_counter() - started) * 1000
            _last_move_at = time.monotonic()
            _last_move_mode = "absolute"
            return {"ok": True, "ignored": True, "target": target}
        x, y, width, height = located
        _move_remainder = (0.0, 0.0)
        _move_region = None
        hid_started = None
        try:
            mouse = _mouse_sender()
            hid_started = time.perf_counter()
            mouse.mouse_move_abs(x, y, width, height, strict_hid=True)
            _last_hid_ms = (time.perf_counter() - hid_started) * 1000
            _move_abs_cursor = (x, y)
            _move_last_at = time.monotonic()
            _last_move_ms = (time.perf_counter() - started) * 1000
            _last_move_at = time.monotonic()
            _last_move_mode = "absolute"
            return {"ok": True, "x": x, "y": y, "route": "hid", "target": target}
        except Exception as e:  # noqa: BLE001
            _last_hid_ms = ((time.perf_counter() - hid_started) * 1000
                            if hid_started is not None else 0.0)
            _last_move_ms = (time.perf_counter() - started) * 1000
            _last_move_at = time.monotonic()
            _last_move_mode = "absolute"
            return {"ok": False, "msg": str(e)}


def move_relative(dx, dy):
    """按归一化手指位移移动鼠标，并累计不足 1 像素的余量。

    用服务端维护的绝对坐标发 HID，绕开 Windows 对相对鼠标的指针加速，
    让电脑光标与手机端线性预测严格 1:1 对应。
    """
    global _move_remainder, _move_region, _move_abs_cursor, _move_last_at
    global _last_move_ms, _last_move_at, _last_move_mode, _last_target
    started = time.perf_counter()
    if _lie_priority_active():
        return {"ok": False, "msg": "测谎正在进行，手机输入已暂停"}
    dx, dy = _validate_delta(dx, dy)
    with _lock:
        region, target, ignored = _resolve_region(allow_focus=True)
        _last_target = target
        if ignored or not region:
            _last_move_ms = (time.perf_counter() - started) * 1000
            _last_move_at = time.monotonic()
            _last_move_mode = "relative"
            return {"ok": True, "ignored": True, "target": target}
        region_key = (target, int(region["left"]), int(region["top"]),
                      int(region["width"]), int(region["height"]))
        if region_key != _move_region:
            _move_region = region_key
            _move_remainder = (0.0, 0.0)
        exact_x = dx * region["width"] + _move_remainder[0]
        exact_y = dy * region["height"] + _move_remainder[1]
        px = int(round(exact_x))
        py = int(round(exact_y))
        _move_remainder = (exact_x - px, exact_y - py)
        if not px and not py:
            _last_move_ms = (time.perf_counter() - started) * 1000
            _last_move_at = time.monotonic()
            _last_move_mode = "relative"
            return {"ok": True, "dx": 0, "dy": 0, "route": "hid", "target": target}
        left, top = int(region["left"]), int(region["top"])
        width, height = int(region["width"]), int(region["height"])
        now = time.monotonic()
        base = _move_abs_cursor
        # 长时间没滑动或外部动过真实鼠标时，以系统光标为准重新对齐。
        if base is None or now - _move_last_at > 0.5:
            base = cursor_pos() or base
        if base is None:
            base = (left + width // 2, top + height // 2)
        x = min(max(base[0] + px, left), left + width - 1)
        y = min(max(base[1] + py, top), top + height - 1)
        try:
            mouse = _mouse_sender()
            mouse.mouse_move_abs(x, y, width, height, strict_hid=True)
            _move_abs_cursor = (x, y)
            _move_last_at = now
            _last_move_ms = (time.perf_counter() - started) * 1000
            _last_move_at = time.monotonic()
            _last_move_mode = "relative"
            return {"ok": True, "dx": px, "dy": py, "route": "hid", "target": target}
        except Exception as e:  # noqa: BLE001
            _last_move_ms = (time.perf_counter() - started) * 1000
            _last_move_at = time.monotonic()
            _last_move_mode = "relative"
            return {"ok": False, "msg": str(e)}


def click(button="left"):
    """在当前光标位置点击，不把鼠标移动到手机触点。"""
    button = _validate_button(button)
    if _lie_priority_active():
        return {"ok": False, "msg": "测谎正在进行，手机输入已暂停"}
    with _lock:
        region, target, ignored = _resolve_region(allow_focus=True)
        if ignored or not region:
            return {"ok": True, "ignored": True, "target": target}
        mouse = None
        pressed = False
        try:
            mouse = _mouse_sender()
            pressed = True
            mouse.mouse_button(True, button=button, strict_hid=True)
            time.sleep(0.02)
            mouse.mouse_button(False, force=True, button=button, strict_hid=True)
            pressed = False
            return {
                "ok": True, "button": button, "route": "hid", "target": target,
            }
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "msg": str(e)}
        finally:
            if mouse is not None and pressed:
                try:
                    mouse.mouse_button(False, force=True, button=button, strict_hid=True)
                except Exception:  # noqa: BLE001
                    pass


def tap(nx, ny, button="left"):
    """在预览画面相对坐标 (nx, ny) 处点击一次鼠标左键或右键。"""
    global _move_remainder, _move_region, _move_abs_cursor, _move_last_at
    button = _validate_button(button)
    if _lie_priority_active():
        return {"ok": False, "msg": "测谎正在进行，手机输入已暂停"}
    with _lock:
        located, target, ignored = _locate(nx, ny)
        if ignored:
            return {"ok": True, "ignored": True, "target": target}
        x, y, width, height = located
        _move_remainder = (0.0, 0.0)
        _move_region = None
        mouse = None
        pressed = False
        try:
            mouse = _mouse_sender()
            mouse.mouse_move_abs(x, y, width, height, strict_hid=True)
            _move_abs_cursor = (x, y)
            _move_last_at = time.monotonic()
            pressed = True
            mouse.mouse_button(True, button=button, strict_hid=True)
            time.sleep(0.02)
            mouse.mouse_button(False, force=True, button=button, strict_hid=True)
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
                    mouse.mouse_button(False, force=True, button=button, strict_hid=True)
                except Exception:  # noqa: BLE001
                    pass
