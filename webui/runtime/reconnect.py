# -*- coding: utf-8 -*-
"""断线弹窗检测与确认点击。

只在挂机运行时低频检查 assets/error.png 里的断线画面。命中后先关闭挂机、
释放所有按键，再通过当前全局输入出口点击弹窗中间的“确定”。
"""
import math
import os
import threading
import time

import cv2

from capture import screen
from infra import paths as apppaths
from infra.worker import Worker
from runtime import partyinvite


ROOT = apppaths.RES_DIR.parent
TEMPLATE_FILE = ROOT / "assets" / "error.png"
# 从 1366x768 截图里截取弹窗本体，避免整屏背景变化影响匹配。
DIALOG_BOX = (520, 255, 860, 460)
# “确定”按钮中心相对弹窗模板的位置。
CONFIRM_REL = (170.0, 166.0)
MATCH_DIFF_THRESH = 0.08
SCALES = (0.90, 0.95, 1.00, 1.05, 1.10)
CHECK_INTERVAL_S = 30.0
CLICK_COOLDOWN_S = 30.0

_lock = threading.RLock()
_state = {
    "last_score": 0.0,
    "last_box": None,
    "clicks": 0,
    "last_click": None,
    "error": "",
}
_worker = Worker("reconnect")
_template = None


def _load_template():
    global _template
    if _template is None:
        raw = cv2.imread(str(TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise RuntimeError(f"断线模板不存在: {TEMPLATE_FILE}")
        left, top, right, bottom = DIALOG_BOX
        crop = raw[top:bottom, left:right]
        if crop.ndim == 3 and crop.shape[2] == 4:
            crop = crop[:, :, :3]
        _template = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return _template


def match_disconnect(frame):
    """命中断线弹窗返回 (score, x, y, w, h, scale)，否则 None。"""
    if frame is None or min(frame.shape[:2]) < 64:
        return None
    template = _load_template()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    best = None
    for scale in SCALES:
        tw = max(1, int(round(template.shape[1] * scale)))
        th = max(1, int(round(template.shape[0] * scale)))
        if tw > gray.shape[1] or th > gray.shape[0]:
            continue
        tpl = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
        result = cv2.matchTemplate(gray, tpl, cv2.TM_SQDIFF_NORMED)
        diff, _, loc, _ = cv2.minMaxLoc(result)
        if not math.isfinite(diff):
            continue
        if best is None or diff < best[0]:
            best = (float(diff), int(loc[0]), int(loc[1]), tw, th, scale)
    if best is None or best[0] > MATCH_DIFF_THRESH:
        return None
    diff, x, y, tw, th, scale = best
    score = 1.0 - max(0.0, min(1.0, diff))
    return score, x, y, tw, th, scale


def _bot_on():
    try:
        from runtime import botrun
        cfg, _ = botrun.game_bot.snapshot()
        return bool(cfg.get("on"))
    except Exception:  # noqa: BLE001
        return False


def _stop_bot():
    """断线时先停挂机，释放所有按键，再允许自动点击。"""
    from runtime import botrun
    cfg, _ = botrun.game_bot.snapshot()
    if not cfg.get("on"):
        return False
    botrun.game_bot.set_on(False, save=True, source="disconnect")
    return True


def _screen_point(frame, x, y):
    return partyinvite._screen_point(frame, x, y)


def _click_confirm(frame, match):
    score, x, y, _width, _height, scale = match
    cx = x + CONFIRM_REL[0] * scale
    cy = y + CONFIRM_REL[1] * scale
    point = _screen_point(frame, cx, cy)
    if point is None:
        raise RuntimeError("无法把断线确认按钮映射到屏幕坐标")
    route = partyinvite.click_point(
        point, "reconnect-confirm", frame_point=(cx, cy), frame=frame)
    with _lock:
        _state["clicks"] += 1
        _state["last_click"] = time.time()
        _state["error"] = ""
    print(f"[reconnect] 检测到断线弹窗 score={score:.3f}，已停止挂机并点击确定 "
          f"({point[0]}, {point[1]}) / {route}", flush=True)
    return route


def status():
    with _lock:
        data = dict(_state)
    data["bot_on"] = _bot_on()
    data["active"] = True
    data["input"] = partyinvite.input_route()
    return data


def _lie_running():
    try:
        from runtime import lie
        return bool(lie._state.get("running"))
    except Exception:  # noqa: BLE001
        return False


def _loop():
    next_check = 0.0
    while not _worker.stopping.is_set():
        if apppaths.PROFILE_SWITCHING:
            time.sleep(0.05)
            continue
        if (not _bot_on() or not screen.grabber.window_found
                or _lie_running()):
            time.sleep(0.15)
            continue
        now = time.monotonic()
        if now < next_check:
            time.sleep(0.15)
            continue
        try:
            frame = screen.grabber.snapshot()
            match = match_disconnect(frame)
            if match is None:
                with _lock:
                    _state["last_score"] = 0.0
                    _state["last_box"] = None
            else:
                score, x, y, width, height, _scale = match
                last_click = None
                with _lock:
                    _state["last_score"] = round(score, 3)
                    _state["last_box"] = [x, y, width, height]
                    last_click = _state["last_click"]
                # 命中断线先停挂机，即使点击被权限拦住也不能继续按键。
                _stop_bot()
                if (not last_click
                        or time.time() - last_click >= CLICK_COOLDOWN_S):
                    if partyinvite._uipi_would_block_click():
                        message = partyinvite._uipi_error_message()
                        with _lock:
                            _state["error"] = message
                    else:
                        _click_confirm(frame, match)
            next_check = time.monotonic() + CHECK_INTERVAL_S
        except Exception as e:  # noqa: BLE001
            with _lock:
                _state["error"] = f"{type(e).__name__}: {e}"
            next_check = time.monotonic() + CHECK_INTERVAL_S
            time.sleep(0.15)


def start():
    if os.environ.get("MAPLE_HEADLESS") == "1":
        return
    _worker.start(_loop)


def stop():
    _worker.stop()
