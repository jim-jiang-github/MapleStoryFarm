# -*- coding: utf-8 -*-
"""升级技能提示弹窗识别与确认按钮点击。

弹窗中间的等级、技能名和说明每次都不同，模板用透明掩码挖掉这块区域，
只匹配标题、外框和固定的“确认”按钮。点击出口复用挂机当前配置：
鼠标出口跟随界面选中的全局键鼠入口。
"""
import os
import threading
import time

import cv2
import numpy as np

from capture import screen, window
from infra import paths as apppaths
from infra.worker import Worker
from runtime import partyinvite


ROOT = apppaths.RES_DIR.parent
TEMPLATE_FILE = ROOT / "assets" / "upgrade_template.png"
MATCH_DIFF_THRESH = 0.06
SCALES = (0.90, 0.95, 1.00, 1.05, 1.10)
CONFIRM_HITS = 2
CLICK_COOLDOWN_S = 1.0
CONFIRM_REL = (90.0, 112.0)

_lock = threading.RLock()
_state = {
    "last_score": 0.0,
    "last_box": None,
    "clicks": 0,
    "last_click": None,
    "error": "",
}
_worker = Worker("upgrade-confirm")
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


def match_upgrade(frame):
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
        result = cv2.matchTemplate(gray, tpl, cv2.TM_SQDIFF_NORMED, mask=msk)
        diff, _, loc, _ = cv2.minMaxLoc(result)
        if best is None or diff < best[0]:
            best = (float(diff), int(loc[0]), int(loc[1]), tw, th, scale)
    if best is None or best[0] > MATCH_DIFF_THRESH:
        return None
    diff, x, y, tw, th, scale = best
    score = 1.0 - max(0.0, min(1.0, diff))
    return score, x, y, tw, th, scale


def _bot_on():
    """挂机按钮是否开着，仅用于界面说明；自动升级不依赖这个开关。"""
    try:
        from runtime import botrun
        cfg, _ = botrun.game_bot.snapshot()
        return bool(cfg.get("on"))
    except Exception:  # noqa: BLE001
        return False


def status():
    with _lock:
        data = dict(_state)
    data["bot_on"] = _bot_on()
    # 升级确认是常驻能力，不再提供开关。抓到游戏窗口后循环会自动识别。
    data["active"] = True
    data["input"] = partyinvite.input_route()
    return data


def confirm_once():
    """手动识别当前帧并点击一次确认按钮。"""
    try:
        frame = screen.grabber.snapshot()
        match = match_upgrade(frame)
        if match is None:
            with _lock:
                _state["last_score"] = 0.0
                _state["last_box"] = None
            return {"ok": False, "msg": "当前画面未识别到升级提示"}

        score, x, y, width, height, scale = match
        with _lock:
            _state["last_score"] = round(score, 3)
            _state["last_box"] = [x, y, width, height]
            last_click = _state["last_click"]
        if last_click and time.time() - last_click < CLICK_COOLDOWN_S:
            return {"ok": False, "msg": "刚刚已点击，请稍等"}
        if partyinvite._uipi_would_block_click():
            message = partyinvite._uipi_error_message()
            with _lock:
                _state["error"] = message
            return {"ok": False, "msg": message}

        route = _click_confirm(frame, match)
        with _lock:
            return {
                "ok": True,
                "score": round(score, 3),
                "box": list(_state["last_box"] or []),
                "clicks": _state["clicks"],
                "input": route,
            }
    except Exception as e:  # noqa: BLE001
        message = f"{type(e).__name__}: {e}"
        with _lock:
            _state["error"] = message
        return {"ok": False, "msg": message}


def _screen_point(frame, x, y):
    return partyinvite._screen_point(frame, x, y)


def _click_confirm(frame, match):
    score, x, y, width, height, scale = match
    cx = x + CONFIRM_REL[0] * scale
    cy = y + CONFIRM_REL[1] * scale
    point = _screen_point(frame, cx, cy)
    if point is None:
        raise RuntimeError("无法把确认按钮映射到屏幕坐标")
    route = partyinvite.click_point(
        point, "upgrade-confirm", frame_point=(cx, cy), frame=frame)
    with _lock:
        _state["clicks"] += 1
        _state["last_click"] = time.time()
        _state["error"] = ""
    print(f"[upgrade] 识别到升级提示 score={score:.3f}，点击确认（{route}）",
          flush=True)
    return route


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
        if not _bot_on() or not screen.grabber.window_found or _lie_running():
            time.sleep(0.15)
            continue
        try:
            frame = screen.grabber.snapshot()
            match = match_upgrade(frame)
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
                    if partyinvite._uipi_would_block_click():
                        with _lock:
                            _state["error"] = partyinvite._uipi_error_message()
                        waiting_gone = True
                        hits = 0
                        time.sleep(1.0)
                        continue
                    try:
                        _click_confirm(frame, match)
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
    if os.environ.get("TIMESAVER_HEADLESS") == "1":
        return
    _worker.start(_loop)


def stop():
    _worker.stop()