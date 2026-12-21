# -*- coding: utf-8 -*-
"""锁屏后由 WebUI 按钮手动输入 Windows 密码解锁。

锁屏界面属于安全桌面，软件注入可能失效；CH9329 是真实 USB HID 键盘，锁屏
界面仍会接收它的按键。本模块按 WebUI 当前选择的输入出口发送按键，不强制
指定硬件或软件。本模块做四件事：

1. 通过输入桌面的名字判断电脑是否已经锁屏；
2. 只有用户点击“立即解锁”时才启动解锁，不在后台自动重试；
3. 解锁时独占全局输入出口，屏蔽挂机、Buff、自动补给和其他自动按键；
4. 记录并输出每个阶段，失败原因保留在状态接口和页面上。

密码保存在数据根目录的 autounlock.json，状态接口不会把它返回给前端。
"""
import ctypes
import json
import threading
import time
from ctypes import wintypes

from infra import jsonstore
from infra import paths as apppaths
from inputs.screen_geometry import primary_monitor_rect


CONFIG_FILE = apppaths.DATA_ROOT / "autounlock.json"
DEFAULTS = {
    "password": "",
    "click_x": 0.50,
    "click_y": 0.56,
}

KEY_DELAY_S = 0.03
ENTER_DELAY_S = 0.05
CLICK_DELAY_S = 0.04
CLICK_HOLD_S = 0.05
FOCUS_DELAY_S = 0.4
VERIFY_DELAY_S = 2.0
VERIFY_TIMEOUT_S = 8.0
TRACE_LIMIT = 40

# 字符 → (需要按住的修饰键, 主键名)。不支持的字符会让配置报错。
_SHIFTED = {
    "!": "Digit1", "@": "Digit2", "#": "Digit3", "$": "Digit4",
    "%": "Digit5", "^": "Digit6", "&": "Digit7", "*": "Digit8",
    "(": "Digit9", ")": "Digit0", "_": "Minus", "+": "Equal",
    "{": "BracketLeft", "}": "BracketRight", "|": "Backslash",
    ":": "Semicolon", '"': "Quote", "<": "Comma", ">": "Period",
    "?": "Slash", "~": "Backquote",
}
_PLAIN = {
    " ": "Space", "-": "Minus", "=": "Equal",
    "[": "BracketLeft", "]": "BracketRight", "\\": "Backslash",
    ";": "Semicolon", "'": "Quote", ",": "Comma", ".": "Period",
    "/": "Slash", "`": "Backquote",
}

_lock = threading.RLock()
_state = {
    "configured": False,
    "click_x": DEFAULTS["click_x"],
    "click_y": DEFAULTS["click_y"],
    "busy": False,
    "stage": "idle",
    "step": "",
    "trace": [],
    "last_result": "",
    "last_attempt": None,
    "error": "",
}
_unlock_gate = threading.Lock()


def _load_config():
    cfg = dict(DEFAULTS)
    try:
        if CONFIG_FILE.exists():
            raw = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            cfg.update({k: raw[k] for k in DEFAULTS if k in raw})
    except Exception:  # noqa: BLE001 配置损坏时退回默认，不把错误暴露给锁屏流程
        pass
    cfg["password"] = str(cfg["password"] or "")
    for key in ("click_x", "click_y"):
        try:
            cfg[key] = max(0.0, min(1.0, float(cfg.get(key, DEFAULTS[key]))))
        except (TypeError, ValueError):
            cfg[key] = DEFAULTS[key]
    return cfg


def _save_config(cfg):
    # 自动解锁已移除，顺手清掉旧配置里遗留的 enabled 字段。
    jsonstore.write_json(CONFIG_FILE, {
        "password": str(cfg.get("password") or ""),
        "click_x": max(0.0, min(1.0, float(cfg.get("click_x", DEFAULTS["click_x"])))),
        "click_y": max(0.0, min(1.0, float(cfg.get("click_y", DEFAULTS["click_y"])))),
    })


def _apply_config(cfg):
    with _lock:
        _state["configured"] = bool(cfg["password"])
        _state["click_x"] = cfg["click_x"]
        _state["click_y"] = cfg["click_y"]
        _state["error"] = ""


def configure(enabled=None, password=None, click_x=None, click_y=None):
    """保存手动解锁密码。enabled 仅为兼容旧请求保留，不再启用任何自动行为。"""
    _ = enabled
    cfg = _load_config()
    if password is not None:
        cfg["password"] = str(password)
        for index, char in enumerate(cfg["password"], 1):
            if char_keys(char) is None:
                raise ValueError(
                    f"密码第 {index} 个字符无法用键盘输入，请只用英文、数字和常见符号")
    if click_x is not None:
        cfg["click_x"] = max(0.0, min(1.0, float(click_x)))
    if click_y is not None:
        cfg["click_y"] = max(0.0, min(1.0, float(click_y)))
    _save_config(cfg)
    _apply_config(cfg)
    return status()


def status():
    with _lock:
        data = dict(_state)
        data["trace"] = [dict(item) for item in _state["trace"]]
    sender = _sender()
    data["route"] = sender.active_route() if sender is not None else "none"
    data["locked"] = is_locked()
    data["preview_error"] = ""
    if data["locked"]:
        try:
            from capture import screen
            data["preview_error"] = screen.grabber.locked_capture_error
        except Exception:  # noqa: BLE001 预览诊断失败不能影响解锁状态
            pass
    return data


def char_keys(char):
    """把一个 ASCII 字符转成 (修饰键元组, 主键名)；不支持返回 None。"""
    if "a" <= char <= "z":
        return (), "Key" + char.upper()
    if "A" <= char <= "Z":
        return ("ShiftLeft",), "Key" + char
    if "0" <= char <= "9":
        return (), "Digit" + char
    if char in _SHIFTED:
        return ("ShiftLeft",), _SHIFTED[char]
    if char in _PLAIN:
        return (), _PLAIN[char]
    return None


def is_locked():
    """输入桌面不是 Default 时认为已经锁屏（锁屏界面是 Winlogon 桌面）。"""
    user32 = ctypes.windll.user32
    desk = user32.OpenInputDesktop(0, False, 0x0001)
    if not desk:
        return True
    try:
        name = ctypes.create_unicode_buffer(256)
        size = wintypes.DWORD()
        if not user32.GetUserObjectInformationW(
                desk, 2, name, 512, ctypes.byref(size)):
            return False
        return name.value.lower() != "default"
    finally:
        user32.CloseDesktop(desk)


def _sender():
    try:
        from runtime import botrun
        sender = botrun.game_bot.sender
        return sender if sender is not None else None
    except Exception:  # noqa: BLE001
        return None


def _send_keys(sender, names, down):
    try:
        result = sender.set_keys(tuple(names), down, force=True)
    except TypeError:
        result = sender.set_keys(tuple(names), down)
    ok, _route = result
    if not ok:
        raise RuntimeError("输入出口发送失败")


def _release_automation_inputs(sender):
    """进入独占前松开挂机、自动补给等来源已经按住的键。"""
    try:
        from runtime import botrun
        botrun.game_bot.release_all()
    except Exception:  # noqa: BLE001 解锁优先，释放失败不能阻止输入密码
        pass
    release_all = getattr(sender, "release_all", None)
    if callable(release_all):
        try:
            release_all()
        except Exception:  # noqa: BLE001
            pass


def _record(stage, message, level="info"):
    """记录一个阶段到控制台和状态接口；调用方保证 message 不含密码。"""
    item = {
        "time": time.strftime("%H:%M:%S"),
        "stage": stage,
        "level": level,
        "message": str(message),
    }
    with _lock:
        _state["stage"] = stage
        _state["step"] = item["message"]
        trace = _state["trace"]
        trace.append(item)
        if len(trace) > TRACE_LIMIT:
            del trace[:-TRACE_LIMIT]
    print(f"[unlock] {item['message']}", flush=True)


def _reset_progress():
    with _lock:
        _state.update({
            "busy": True,
            "stage": "prepare",
            "step": "",
            "trace": [],
            "last_result": "",
            "last_attempt": None,
            "error": "",
        })
    _record("prepare", "开始手动解锁")


def _finish(ok, detail):
    detail = str(detail)
    with _lock:
        _state["last_attempt"] = time.time()
        _state["last_result"] = "success" if ok else "failed"
        _state["error"] = "" if ok else detail
    if ok:
        _record("success", "解锁成功", "ok")
    else:
        _record("failed", f"解锁失败：{detail}", "error")
    return bool(ok), detail


def _precheck_failure(detail):
    _reset_progress()
    ok, message = _finish(False, detail)
    with _lock:
        _state["busy"] = False
    return ok, message


def _click_login_input(sender):
    """点击锁屏登录界面的密码输入框，让它获得键盘焦点。"""
    rect = primary_monitor_rect()
    if not rect:
        raise RuntimeError("无法获取主显示器尺寸")
    left, top, right, bottom = rect
    width, height = max(1, right - left), max(1, bottom - top)
    with _lock:
        ratio_x = _state.get("click_x", DEFAULTS["click_x"])
        ratio_y = _state.get("click_y", DEFAULTS["click_y"])
    x = left + int(round((width - 1) * ratio_x))
    y = top + int(round((height - 1) * ratio_y))
    _record("focus", f"正在点击登录输入框 ({x}, {y})")
    try:
        route = sender.mouse_move_abs(x, y, width, height, force=True)
    except TypeError:
        route = sender.mouse_move_abs(x, y, width, height)
    time.sleep(CLICK_DELAY_S)
    for down in (True, False):
        try:
            sender.mouse_button(down, force=True)
        except TypeError:
            sender.mouse_button(down)
        if down:
            time.sleep(CLICK_HOLD_S)
    _record(
        "focus", f"已点击登录输入框，输入出口={route}，等待输入框获得焦点")
    time.sleep(FOCUS_DELAY_S)


def unlock_once(password):
    """用当前输入出口输入一次密码；记录每一步，但绝不把密码写进日志。"""
    if not _unlock_gate.acquire(blocking=False):
        return False, "解锁正在进行中"
    _reset_progress()
    exclusive_started = False
    try:
        sender = _sender()
        if sender is None:
            return _finish(
                False, "输入出口尚未初始化，请在启动页选择输入模式")

        begin = getattr(sender, "begin_exclusive", None)
        if callable(begin):
            _record("exclusive", "正在暂停自动输入并申请独占输入出口")
            try:
                acquired = bool(begin("autounlock"))
            except Exception as e:  # noqa: BLE001
                return _finish(
                    False, f"无法暂停自动输入: {type(e).__name__}: {e}")
            if not acquired:
                return _finish(False, "其他自动输入正在占用输入出口")
            exclusive_started = True

        _release_automation_inputs(sender)
        route = sender.active_route()
        _record("input", f"输入出口={route}，密码长度={len(password)}")

        try:
            _click_login_input(sender)

            _record("typing", f"开始输入密码，共 {len(password)} 个字符")
            for index, char in enumerate(password, 1):
                keys = char_keys(char)
                if keys is None:
                    return _finish(
                        False, f"密码第 {index} 个字符无法用键盘输入")
                modifiers, key = keys
                _record(
                    "typing", f"正在输入第 {index}/{len(password)} 个字符")
                _send_keys(sender, modifiers + (key,), True)
                time.sleep(KEY_DELAY_S)
                _send_keys(sender, modifiers + (key,), False)
                time.sleep(KEY_DELAY_S)

            _record("submit", "正在提交密码（Enter）")
            _send_keys(sender, ("Enter",), True)
            time.sleep(ENTER_DELAY_S)
            _send_keys(sender, ("Enter",), False)
            _record("submit", "密码已提交，等待 Windows 验证")
        except Exception as e:  # noqa: BLE001
            return _finish(False, f"输入失败: {type(e).__name__}: {e}")

        _record(
            "verify", f"等待 Windows 验证，最多 {VERIFY_TIMEOUT_S:.0f} 秒")
        deadline = time.monotonic() + VERIFY_TIMEOUT_S
        next_log = 0.0
        while time.monotonic() < deadline:
            if not is_locked():
                return _finish(True, "已解锁")
            elapsed = VERIFY_TIMEOUT_S - max(0.0, deadline - time.monotonic())
            if elapsed >= next_log:
                _record("verify", f"等待验证中：已等待 {elapsed:.1f} 秒")
                next_log += 1.0
            time.sleep(0.2)
        return _finish(
            False, f"等待 {VERIFY_TIMEOUT_S:.0f} 秒后仍处于锁屏状态")
    finally:
        if exclusive_started:
            end = getattr(sender, "end_exclusive", None)
            if callable(end):
                try:
                    ended = end("autounlock")
                    if ended is False:
                        _record("cleanup", "释放输入独占失败", "error")
                except Exception as e:  # noqa: BLE001
                    _record(
                        "cleanup",
                        f"释放输入独占异常: {type(e).__name__}: {e}",
                        "error")
        with _lock:
            _state["busy"] = False
        _unlock_gate.release()


def unlock_now():
    """手动触发一次解锁流程，不自动重试。"""
    with _lock:
        if _state["busy"]:
            return {"ok": False, "msg": "解锁正在进行中"}
    cfg = _load_config()
    if not cfg["password"]:
        _ok, message = _precheck_failure("还没有配置 Windows 密码")
        return {"ok": False, "msg": message}
    if not is_locked():
        _ok, message = _precheck_failure("当前没有锁屏，未发送密码")
        return {"ok": False, "msg": message}
    ok, detail = unlock_once(cfg["password"])
    if not (not ok and detail == "解锁正在进行中"):
        with _lock:
            _state["last_attempt"] = time.time()
            _state["last_result"] = "success" if ok else "failed"
            _state["error"] = "" if ok else detail
    return {"ok": ok, "msg": detail}


def start():
    """只加载密码配置；不再启动后台自动解锁循环。"""
    _apply_config(_load_config())


def stop():
    return None
