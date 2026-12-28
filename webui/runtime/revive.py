# -*- coding: utf-8 -*-
"""死亡复活弹窗识别与自动点击。

识别到游戏的原地/回城复活弹窗后，按配置点击对应按钮：
- 回城复活：点击「取消」（默认）
- 原地复活：点击「确定」

点击只走当前全局键鼠出口，并复用组队模块的坐标映射、鼠标落点校验和 UIPI
检查。每次点击后保留冷却时间，避免弹窗尚未消失时连续重复点击。
"""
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
# 死亡复活暂时屏蔽：保留内部实现便于恢复，不启动识别线程。
ENABLED = False
TEMPLATE_FILE = ROOT / "assets" / "revive_dialog_template.png"
SCALES = (0.90, 0.95, 1.00, 1.05, 1.10)
MATCH_DIFF_THRESH = 0.05

# 模板左上角到两个按钮中心的偏移（按 1366x768 原图测量）。
CONFIRM_REL = (113.26, 121.98)
CANCEL_REL = (169.06, 122.05)

MODES = ("town", "here")
MODE_LABELS = {"town": "回城复活", "here": "原地复活"}
MODE_ACTIONS = {"town": "取消", "here": "确定"}
DEFAULT_MODE = "town"

CHECK_INTERVAL_S = 0.35
CLICK_COOLDOWN_S = 2.0
# 死亡弹窗在屏幕居中区域；先按弹窗的大块固定蓝色背景做毫秒级粗筛，
# 命中后才在局部区域跑模板匹配，避免整屏多缩放匹配常驻占用 CPU。
CANDIDATE_ROI = (0.28, 0.12, 0.72, 0.58)
CANDIDATE_BLUE_LOW = (95, 80, 130)
CANDIDATE_BLUE_HIGH = (115, 240, 230)
CANDIDATE_MIN_AREA = 4000
CANDIDATE_MIN_WIDTH = 140
CANDIDATE_MIN_HEIGHT = 45
CANDIDATE_ASPECT = (2.0, 4.0)
CANDIDATE_MIN_FILL = 0.50

_lock = threading.RLock()
_state = {
    "mode": DEFAULT_MODE,
    "last_score": 0.0,
    "last_box": None,
    "clicks": 0,
    "last_click": None,
    "dialog_open": False,
    "error": "",
}
_worker = Worker("death-revive")
_template = None
_mask = None


def _load_saved_mode():
    try:
        from bot import config
        value = config.load_cfg().get("revive_mode", DEFAULT_MODE)
    except Exception:  # noqa: BLE001 配置损坏时仍使用默认回城复活
        return DEFAULT_MODE
    return value if value in MODES else DEFAULT_MODE


def _load_template():
    global _template, _mask
    if _template is None:
        raw = cv2.imread(str(TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3 or raw.shape[2] < 4:
            raise RuntimeError(f"透明复活弹窗模板不可用: {TEMPLATE_FILE}")
        _template = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
        _mask = (raw[:, :, 3] > 0).astype(np.uint8) * 255
    return _template, _mask


def _gray_frame(frame):
    if not isinstance(frame, np.ndarray) or min(frame.shape[:2]) < 64:
        return None
    image = frame[:, :, :3] if frame.ndim == 3 and frame.shape[2] >= 3 else frame
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _candidate_roi(frame):
    """检查居中区域是否存在与死亡弹窗一致的蓝色块，返回 ROI 坐标。"""
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
        return None
    height, width = frame.shape[:2]
    if width < 400 or height < 300:
        return None
    x0 = max(0, int(width * CANDIDATE_ROI[0]))
    y0 = max(0, int(height * CANDIDATE_ROI[1]))
    x1 = min(width, int(width * CANDIDATE_ROI[2]))
    y1 = min(height, int(height * CANDIDATE_ROI[3]))
    if x1 <= x0 or y1 <= y0:
        return None
    roi = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, CANDIDATE_BLUE_LOW, CANDIDATE_BLUE_HIGH)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(blue, 8)
    roi_h, roi_w = blue.shape[:2]
    for idx in range(1, count):
        bx, by, bw, bh, area = (int(v) for v in stats[idx])
        # 碰到 ROI 边缘的是大背景，不是独立的弹窗色块。
        if bx <= 0 or by <= 0 or bx + bw >= roi_w or by + bh >= roi_h:
            continue
        if (area < CANDIDATE_MIN_AREA or bw < CANDIDATE_MIN_WIDTH
                or bh < CANDIDATE_MIN_HEIGHT):
            continue
        aspect = bw / max(1, bh)
        fill = area / max(1, bw * bh)
        if (CANDIDATE_ASPECT[0] <= aspect <= CANDIDATE_ASPECT[1]
                and fill >= CANDIDATE_MIN_FILL):
            return x0, y0, x1, y1
    return None


def match_death_dialog(frame):
    """识别死亡复活弹窗，返回 (score, x, y, w, h, scale)，未命中返回 None。"""
    gray = _gray_frame(frame)
    if gray is None:
        return None
    roi = _candidate_roi(frame)
    if roi is None:
        return None
    x0, y0, x1, y1 = roi
    search = gray[y0:y1, x0:x1]
    template, mask = _load_template()
    best = None
    for scale in SCALES:
        tw = max(1, int(round(template.shape[1] * scale)))
        th = max(1, int(round(template.shape[0] * scale)))
        if tw > search.shape[1] or th > search.shape[0]:
            continue
        tpl = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
        msk = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
        result = cv2.matchTemplate(
            search, tpl, cv2.TM_SQDIFF_NORMED, mask=msk)
        diff, _, loc, _ = cv2.minMaxLoc(result)
        if not np.isfinite(diff):
            continue
        if best is None or diff < best[0]:
            best = (float(diff), int(loc[0]), int(loc[1]), tw, th, scale)
    if best is None or best[0] > MATCH_DIFF_THRESH:
        return None
    diff, x, y, tw, th, scale = best
    score = 1.0 - max(0.0, min(1.0, diff))
    return score, x0 + x, y0 + y, tw, th, scale


def status():
    with _lock:
        data = dict(_state)
    data["enabled"] = ENABLED
    data["mode_label"] = MODE_LABELS[data["mode"]]
    data["mode_action"] = MODE_ACTIONS[data["mode"]]
    data["input"] = partyinvite.input_route()
    return data


def _button_frame_point(match, mode):
    _score, x, y, _width, _height, scale = match
    rel = CONFIRM_REL if mode == "here" else CANCEL_REL
    return x + rel[0] * scale, y + rel[1] * scale


def _click_revive(frame, match, mode):
    """按当前模式点击确定/取消，并记录已点击次数。"""
    if mode not in MODES:
        raise ValueError(f"未知的复活方式: {mode}")
    score, x, y, width, height, _scale = match
    cx, cy = _button_frame_point(match, mode)
    point = partyinvite._screen_point(frame, cx, cy)
    if point is None:
        raise RuntimeError("无法把复活按钮映射到屏幕坐标")
    route = partyinvite.click_point(
        point, f"death-revive-{mode}", frame_point=(cx, cy), frame=frame)
    with _lock:
        _state["clicks"] += 1
        _state["last_click"] = time.time()
        _state["last_score"] = round(score, 3)
        _state["last_box"] = [x, y, width, height]
        _state["dialog_open"] = True
        _state["error"] = ""
    print(f"[revive] 识别到死亡弹窗 score={score:.3f}，"
          f"{MODE_LABELS[mode]}点击「{MODE_ACTIONS[mode]}」 "
          f"({point[0]}, {point[1]}) / {route}", flush=True)
    return route


def configure(mode=None):
    """切换回城/原地复活并写入当前角色配置。"""
    if mode not in MODES:
        raise ValueError("复活方式必须是 town（回城复活）或 here（原地复活）")
    with _lock:
        _state["mode"] = mode
        _state["error"] = ""
    try:
        from bot import config
        cfg = config.load_cfg()
        cfg["revive_mode"] = mode
        config.save_cfg(cfg)
    except Exception as e:  # noqa: BLE001
        with _lock:
            _state["error"] = f"复活设置保存失败: {type(e).__name__}: {e}"
    return status()


def set_mode(mode):
    return configure(mode=mode)


def _lie_running():
    try:
        from runtime import lie
        return bool(lie._state.get("running"))
    except Exception:  # noqa: BLE001
        return False


def _loop():
    if not ENABLED:
        return
    next_check = 0.0
    profile = apppaths.ACTIVE_PROFILE
    while not _worker.stopping.is_set():
        if apppaths.PROFILE_SWITCHING:
            time.sleep(0.05)
            continue
        if apppaths.ACTIVE_PROFILE != profile:
            profile = apppaths.ACTIVE_PROFILE
            saved = _load_saved_mode()
            with _lock:
                _state["mode"] = saved
                _state["error"] = ""
        if not screen.grabber.window_found or _lie_running():
            with _lock:
                _state["last_score"] = 0.0
                _state["last_box"] = None
                _state["dialog_open"] = False
            time.sleep(0.15)
            continue

        now = time.monotonic()
        if now < next_check:
            time.sleep(0.08)
            continue
        try:
            frame = screen.grabber.snapshot()
            match = match_death_dialog(frame)
            if match is None:
                with _lock:
                    _state["last_score"] = 0.0
                    _state["last_box"] = None
                    _state["dialog_open"] = False
            else:
                score, x, y, width, height, _scale = match
                with _lock:
                    _state["last_score"] = round(score, 3)
                    _state["last_box"] = [x, y, width, height]
                    _state["dialog_open"] = True
                    last_click = _state["last_click"]
                    mode = _state["mode"]
                if (not last_click
                        or time.time() - last_click >= CLICK_COOLDOWN_S):
                    if partyinvite._uipi_would_block_click():
                        with _lock:
                            _state["error"] = partyinvite._uipi_error_message()
                    else:
                        try:
                            _click_revive(frame, match, mode)
                        except Exception as e:  # noqa: BLE001
                            with _lock:
                                _state["error"] = f"{type(e).__name__}: {e}"
        except Exception as e:  # noqa: BLE001
            with _lock:
                _state["error"] = f"{type(e).__name__}: {e}"
        next_check = time.monotonic() + CHECK_INTERVAL_S


def start():
    if os.environ.get("TIMESAVER_HEADLESS") == "1" or not ENABLED:
        return
    saved = _load_saved_mode()
    with _lock:
        _state["mode"] = saved
    _worker.start(_loop)


def stop():
    _worker.stop()
