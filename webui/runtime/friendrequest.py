# -*- coding: utf-8 -*-
"""好友申请识别与同意按钮点击，复用组队邀请的带掩码匹配和安全点击出口。"""
import os
import threading
import time

import cv2
import numpy as np

from capture import screen
from infra import paths as apppaths
from infra.worker import Worker
from runtime import partyinvite


ROOT = apppaths.RES_DIR.parent
TEMPLATE_FILE = ROOT / "assets" / "friend_request_template.png"
MATCH_DIFF_THRESH = 0.06
SCALES = (0.90, 0.95, 1.00, 1.05, 1.10)
CONFIRM_HITS = 2
CLICK_COOLDOWN_S = 2.0
# 橙色圆圈“O”（同意）按钮中心在模板里的位置，模板匹配后按比例换算。
ACCEPT_REL = (141.5, 9.0)

_bot_running = partyinvite._bot_running
_lie_running = partyinvite._lie_running

_lock = threading.RLock()
_state = {
    "enabled": True,
    "last_score": 0.0,
    "last_box": None,
    "clicks": 0,
    "last_click": None,
    "error": "",
}
_worker = Worker("friend-request")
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


def match_friend_request(frame):
    """返回 (score, x, y, w, h, scale)，没有命中返回 None。"""
    template, mask = _load_template()
    return partyinvite._match_template(frame, template, mask,
                                       SCALES, MATCH_DIFF_THRESH)


def status():
    with _lock:
        data = dict(_state)
    data["bot_running"] = _bot_running()
    data["detecting"] = (bool(data["enabled"])
                         and bool(data["bot_running"])
                         and not _lie_running())
    return data


def set_enabled(enabled):
    with _lock:
        _state["enabled"] = bool(enabled)
        _state["error"] = ""
    return status()


def accept_once():
    """手动识别当前帧并点击一次同意按钮。"""
    try:
        frame = screen.grabber.snapshot()
        match = match_friend_request(frame)
        if match is None:
            with _lock:
                _state["last_score"] = 0.0
                _state["last_box"] = None
            return {"ok": False, "msg": "当前画面未识别到好友申请"}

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


def _click_accept(frame, match):
    score, x, y, _width, _height, scale = match
    cx = x + ACCEPT_REL[0] * scale
    cy = y + ACCEPT_REL[1] * scale
    point = partyinvite._screen_point(frame, cx, cy)
    route = partyinvite.click_point(point, "friend-accept", (cx, cy), frame)
    with _lock:
        _state["clicks"] += 1
        _state["last_click"] = time.time()
        _state["error"] = ""
    print(f"[friend] 识别到好友申请 score={score:.3f}，点击同意 "
          f"({point[0]}, {point[1]}) / {route}", flush=True)


def _loop():
    hits = 0
    missing = 0
    waiting_gone = False
    while not _worker.stopping.wait(0.12):
        if _lie_running() or not _bot_running():
            hits = 0
            waiting_gone = False
            continue
        if not screen.grabber.window_found:
            time.sleep(0.15)
            continue
        with _lock:
            enabled = _state["enabled"]
        if not enabled:
            hits = 0
            waiting_gone = False
            continue
        try:
            frame = screen.grabber.snapshot()
            match = match_friend_request(frame)
            now = time.time()
            if match is not None:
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


def start():
    if os.environ.get("TIMESAVER_HEADLESS") == "1":
        return
    _worker.start(_loop)


def stop():
    _worker.stop()
