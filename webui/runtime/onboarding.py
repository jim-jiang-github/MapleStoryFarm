# -*- coding: utf-8 -*-
"""任务 1：灯泡接取任务 → 对话接受 → 书本交付 → 对话确认。

入口只由 WebUI 按钮触发，不在后台自行操作。当前资源包覆盖进入游戏后的
操作说明弹窗、任务提示气泡和对话“下一页”按钮。点击始终
走当前选中的全局键鼠出口，并复用组队模块的坐标映射、落点校验和 UIPI 检查。
"""
from __future__ import annotations

import math
import threading
import time

import cv2
import numpy as np

from capture import screen, window
from infra import paths as apppaths
from runtime import partyinvite


ROOT = apppaths.RES_DIR.parent
BASE_OPERATION_FILE = ROOT / "assets" / "onboarding" / "baseoperation.png"
STEP_ICON_FILE = ROOT / "assets" / "onboarding" / "step2_icon.png"
NEXT_BUTTON_FILE = ROOT / "assets" / "onboarding" / "next_button.png"
ACCEPT_BUTTONS_FILE = ROOT / "assets" / "onboarding" / "accept_buttons.png"
QUEST_CONFIRM_FILE = ROOT / "assets" / "onboarding" / "quest_confirm.png"
QUEST_COMPLETE_TOAST_FILE = ROOT / "assets" / "onboarding" / "quest_complete_toast.png"
BOOK_ICON_FILE = ROOT / "assets" / "onboarding" / "book_icon.png"

# 模板来自 1366x768 画面。常见分辨率按模板宽度比例缩放，同时保留常用
# 缩放档位，防止客户端 DPI / 截图缩放造成 1~2px 误差。
REFERENCE_WIDTH = 1366.0
SCALES = (0.50, 2.0 / 3.0, 0.75, 0.80, 0.90, 0.95, 1.00,
          1.05, 1.10, 1.25, 1.50)
MATCH_THRESH = 0.82
ICON_MATCH_THRESH = 0.80
NEXT_MATCH_THRESH = 0.84
ACCEPT_MATCH_THRESH = 0.90
QUEST_CONFIRM_MATCH_THRESH = 0.90
QUEST_TOAST_MATCH_THRESH = 0.88
BOOK_MATCH_THRESH = 0.80
MATCH_ROI = (0.12, 0.08, 0.88, 0.88)
NEXT_ROI = (0.05, 0.05, 0.98, 0.95)
TOAST_ROI = (0.65, 0.75, 0.96, 0.98)

# 模板左上角到“确定”按钮中心的偏移（在 517x263 模板内测得）。
CONFIRM_REL = (494.0, 251.0)
STEP_DELAY_S = 0.35
WAIT_TIMEOUT_S = 5.0
ICON_WAIT_S = 8.0
CLOSED_TIMEOUT_S = 3.0
CONFIRM_ATTEMPTS = 2
ICON_CLICK_REL = (35.0, 25.0)
NEXT_CLICK_REL = (24.5, 10.5)
ACCEPT_CLICK_REL = (30.0, 8.5)
QUEST_CONFIRM_CLICK_REL = (26.0, 8.0)
NEXT_CLICK_LIMIT = 30
FINAL_NEXT_LIMIT = 20
NEXT_STABLE_MISS = 3
NEXT_WAIT_S = 3.0
ACCEPT_WAIT_S = 3.0
TOAST_WAIT_S = 2.0
BOOK_WAIT_S = 6.0
BOOK_QUICK_WAIT_S = 1.5
BOOK_DIALOG_LIMIT = 3
NEXT_CLICK_DELAY_S = 0.25
TRACE_LIMIT = 40

STEP_DEFS = (
    ("focus", "前置游戏窗口"),
    ("base", "确认基础操作说明"),
    ("icon", "点击任务图标"),
    ("next", "连续点击下一页"),
    ("accept", "接受任务"),
    ("confirm", "点击确定"),
    ("finish", "领取完成"),
    ("book_icon", "点击书本图标"),
    ("book_next", "完成书本对话"),
    ("book_finish", "任务 1 完成"),
)

TASK_GROUPS = (
    ("task1", "任务 1",
     "灯泡接取 → 对话接受 → 书本交付 → 对话确认",
     ("focus", "base", "icon", "next", "accept", "confirm", "finish",
      "book_icon", "book_next", "book_finish")),
)


def _fresh_steps():
    return [
        {"key": key, "label": label, "state": "pending", "detail": ""}
        for key, label in STEP_DEFS
    ]

_lock = threading.RLock()
_state = {
    "running": False,
    "done": False,
    "step": "待机",
    "last_score": 0.0,
    "last_box": None,
    "clicks": 0,
    "last_click": None,
    "error": "",
    "toast_seen": False,
    "toast_score": 0.0,
    "steps": _fresh_steps(),
    "trace": [],
}
_templates = {}


def _set_step(key, state, detail=""):
    """更新单个步骤状态；所有 UI 状态都来自这份同一个列表。"""
    with _lock:
        for item in _state["steps"]:
            if item["key"] != key:
                continue
            item["state"] = state
            item["detail"] = str(detail or "")
            if state == "running":
                _state["step"] = item["label"]
            return item
    return None


def _fail_running_step(message):
    with _lock:
        for item in _state["steps"]:
            if item["state"] == "running":
                item["state"] = "failed"
                item["detail"] = str(message or "")
                break


def _load_template(name, path):
    if name not in _templates:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3:
            raise RuntimeError(f"模板不可用: {path}")
        bgr = raw[:, :, :3]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if raw.shape[2] >= 4:
            mask = raw[:, :, 3]
        else:
            mask = np.full(gray.shape, 255, dtype=np.uint8)
        _templates[name] = (gray, mask)
    return _templates[name]


def _record(stage, message, level="info"):
    item = {
        "time": time.strftime("%H:%M:%S"),
        "stage": stage,
        "level": level,
        "message": str(message),
    }
    with _lock:
        trace = _state["trace"]
        trace.append(item)
        if len(trace) > TRACE_LIMIT:
            del trace[:-TRACE_LIMIT]
    print(f"[onboarding] {item['message']}", flush=True)


def _gray_frame(frame):
    if not isinstance(frame, np.ndarray) or min(frame.shape[:2]) < 64:
        return None
    image = frame[:, :, :3] if frame.ndim == 3 and frame.shape[2] >= 3 else frame
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _scale_order(width, height):
    """按当前帧尺寸优先尝试基准缩放，再回退到通用档位。"""
    ratio = float(width) / REFERENCE_WIDTH if width > 0 else 0.0
    ordered = []
    if ratio > 0 and math.isfinite(ratio):
        ordered.append(ratio)
    for value in SCALES:
        if not any(abs(value - old) < 0.002 for old in ordered):
            ordered.append(value)
    return tuple(ordered)


def _scale_candidates(length, scale):
    exact = length * scale
    values = (
        max(1, int(round(exact))),
        max(1, int(math.floor(exact))),
        max(1, int(math.ceil(exact))),
    )
    return tuple(dict.fromkeys(values))


def _match_template(frame, name, path, threshold, roi=MATCH_ROI,
                    exact_only=False):
    """多缩放带掩码模板匹配，返回 (score, x, y, w, h, scale)。"""
    gray = _gray_frame(frame)
    if gray is None:
        return None
    template, mask = _load_template(name, path)
    height, width = gray.shape[:2]
    x0 = max(0, int(width * roi[0]))
    y0 = max(0, int(height * roi[1]))
    x1 = min(width, int(width * roi[2]))
    y1 = min(height, int(height * roi[3]))
    if x1 <= x0 or y1 <= y0:
        return None
    search = gray[y0:y1, x0:x1]
    best = None
    scale_order = _scale_order(width, height)
    if exact_only:
        scale_order = scale_order[:1]
    for scale_index, scale in enumerate(scale_order):
        for tw in _scale_candidates(template.shape[1], scale):
            if tw > search.shape[1]:
                continue
            for th in _scale_candidates(template.shape[0], scale):
                if th > search.shape[0]:
                    continue
                tpl = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
                msk = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
                result = cv2.matchTemplate(
                    search, tpl, cv2.TM_CCOEFF_NORMED, mask=msk)
                result = np.nan_to_num(result, nan=-1.0, posinf=-1.0,
                                       neginf=-1.0)
                _min, score, _minloc, loc = cv2.minMaxLoc(result)
                if not np.isfinite(score):
                    continue
                if best is None or score > best[0]:
                    best = (float(score), int(loc[0]), int(loc[1]),
                            tw, th, scale)
        # 基准比例命中时立即返回，避免一次点击扫描十几组尺寸。
        if scale_index == 0 and best is not None and best[0] >= threshold:
            break
    if best is None or best[0] < threshold:
        return None
    score, x, y, tw, th, scale = best
    return score, x0 + x, y0 + y, tw, th, scale


def match_baseoperation(frame):
    return _match_template(frame, "baseoperation", BASE_OPERATION_FILE,
                           MATCH_THRESH)


def match_step_icon(frame, exact_only=False):
    # step2_icon.png 的 alpha 只保留气泡与鼠标的稳定轮廓，灯泡发光和
    # 鼠标左键会闪烁，背景与下方人物也已从掩码中排除。
    return _match_template(frame, "step_icon", STEP_ICON_FILE,
                           ICON_MATCH_THRESH, exact_only=exact_only)


def match_next_button(frame):
    return _match_template(frame, "next_button", NEXT_BUTTON_FILE,
                           NEXT_MATCH_THRESH, roi=NEXT_ROI)


def match_accept_buttons(frame):
    # 同时匹配橙色「接受」和粉色「拒绝」，避免把其他橙色按钮误认成任务接受。
    return _match_template(frame, "accept_buttons", ACCEPT_BUTTONS_FILE,
                           ACCEPT_MATCH_THRESH, roi=NEXT_ROI)


def match_quest_confirm(frame):
    return _match_template(frame, "quest_confirm", QUEST_CONFIRM_FILE,
                           QUEST_CONFIRM_MATCH_THRESH, roi=NEXT_ROI)


def match_quest_complete_toast(frame):
    # 遮罩忽略任务名称，只识别右下角「任务完成！」头部和图标。
    return _match_template(frame, "quest_complete_toast",
                           QUEST_COMPLETE_TOAST_FILE,
                           QUEST_TOAST_MATCH_THRESH, roi=TOAST_ROI)


def match_book_icon(frame, exact_only=False):
    # 书本图标带固定鼠标提示，鼠标左键闪烁区域已在掩码中挖空。
    return _match_template(frame, "book_icon", BOOK_ICON_FILE,
                           BOOK_MATCH_THRESH, roi=MATCH_ROI,
                           exact_only=exact_only)


def _button_frame_point(match):
    _score, x, y, _width, _height, scale = match
    return x + CONFIRM_REL[0] * scale, y + CONFIRM_REL[1] * scale


def _relative_point(match, relative):
    _score, x, y, _width, _height, scale = match
    return x + relative[0] * scale, y + relative[1] * scale


def _click_match(frame, match, relative, kind):
    score, x, y, width, height, _scale = match
    cx, cy = _relative_point(match, relative)
    point = partyinvite._screen_point(frame, cx, cy)
    if point is None:
        raise RuntimeError(f"无法把 {kind} 映射到屏幕坐标")
    route = partyinvite.click_point(
        point, f"onboarding-{kind}", frame_point=(cx, cy), frame=frame)
    with _lock:
        _state["clicks"] += 1
        _state["last_click"] = time.time()
        _state["last_score"] = round(score, 3)
        _state["last_box"] = [x, y, width, height]
        _state["error"] = ""
    _record("click", f"点击 {kind} score={score:.3f} "
                      f"frame=({cx:.0f},{cy:.0f}) screen={point} / {route}")
    return route


def _click_confirm(frame, match):
    return _click_match(frame, match, CONFIRM_REL,
                        "baseoperation-confirm")


def _click_icon(frame, match):
    return _click_match(frame, match, ICON_CLICK_REL, "step-icon")


def _click_next(frame, match):
    return _click_match(frame, match, NEXT_CLICK_REL, "next-button")


def _click_accept(frame, match):
    return _click_match(frame, match, ACCEPT_CLICK_REL, "quest-accept")


def _click_quest_confirm(frame, match):
    return _click_match(frame, match, QUEST_CONFIRM_CLICK_REL,
                        "quest-confirm")


def _click_book(frame, match):
    return _click_match(frame, match, (19.0, 18.0), "book-icon")


def _lie_running():
    try:
        from runtime import lie
        return bool(lie._state.get("running"))
    except Exception:  # noqa: BLE001
        return False


def _focus_game():
    last_message = ""
    for _attempt in range(2):
        stamp = screen.grabber.stamp()
        ok, message = window.bring_to_front()
        if ok:
            if stamp > 0:
                screen.grabber.wait_fresh(stamp, 1.2)
            time.sleep(STEP_DELAY_S)
            return
        last_message = message
        time.sleep(0.2)
    raise RuntimeError(f"无法前置游戏窗口：{last_message}")


def _wait_for_dialog(timeout=WAIT_TIMEOUT_S):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frame = screen.grabber.snapshot()
        match = match_baseoperation(frame)
        if match is not None:
            with _lock:
                _state["last_score"] = round(match[0], 3)
                _state["last_box"] = [match[1], match[2], match[3], match[4]]
            return frame, match
        time.sleep(0.1)
    return None, None


def _wait_for_match(match_fn, timeout=WAIT_TIMEOUT_S):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frame = screen.grabber.snapshot()
        match = match_fn(frame)
        if match is not None:
            with _lock:
                _state["last_score"] = round(match[0], 3)
                _state["last_box"] = [match[1], match[2], match[3], match[4]]
            return frame, match
        time.sleep(0.1)
    return None, None


def _wait_for_dynamic_match(match_fn, timeout=ICON_WAIT_S,
                            frames_per_poll=12, frame_gap=0.05,
                            fallback_fn=None):
    """先连续截取一批帧，再逐帧匹配，避免慢速匹配错过闪烁画面。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frames = []
        for _ in range(frames_per_poll):
            frame = screen.grabber.snapshot()
            if frame is not None and (not frames or frame is not frames[-1]):
                frames.append(frame)
            time.sleep(frame_gap)
        for matcher, candidates in ((match_fn, frames),
                                    (fallback_fn, frames[:2])):
            if matcher is None:
                continue
            for frame in candidates:
                match = matcher(frame)
                if match is not None:
                    with _lock:
                        _state["last_score"] = round(match[0], 3)
                        _state["last_box"] = [match[1], match[2],
                                              match[3], match[4]]
                    return frame, match
        time.sleep(0.05)
    return None, None


def _wait_until_gone(match_fn, timeout=CLOSED_TIMEOUT_S):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frame = screen.grabber.snapshot()
        if match_fn(frame) is None:
            return True
        time.sleep(0.1)
    return False


def _accept_quest(frame, match):
    _set_step("accept", "success", f"识别分 {match[0]:.3f}")
    _click_accept(frame, match)
    time.sleep(STEP_DELAY_S)
    _note_toast(screen.grabber.snapshot())
    if not _wait_until_gone(match_accept_buttons, CLOSED_TIMEOUT_S):
        raise RuntimeError("点击接受后任务对话框没有关闭")
    _record("accept", "已接受任务", "ok")


def _note_toast_match(match):
    if match is None or _state.get("toast_seen"):
        return
    score = round(match[0], 3)
    with _lock:
        _state["toast_seen"] = True
        _state["toast_score"] = score
    _record("finish", f"识别到任务完成弹窗 score={score}", "ok")


def _note_toast(frame):
    _note_toast_match(match_quest_complete_toast(frame))


def _dialog_terminal_match(terminal, frame):
    if terminal == "accept":
        return match_accept_buttons(frame)
    return match_quest_confirm(frame)


def _dialog_terminal_click(terminal, frame, match):
    if terminal == "accept":
        return _click_accept(frame, match)
    return _click_quest_confirm(frame, match)


def _click_dialog_to_terminal(terminal, error_prefix="任务对话"):
    """通用对话推进：点下一页直到接受或确定，点击后确认对话框关闭。"""
    next_clicks = 0
    missing = 0
    frame = screen.grabber.snapshot()
    while next_clicks < FINAL_NEXT_LIMIT:
        terminal_match = _dialog_terminal_match(terminal, frame)
        if terminal_match is not None:
            _dialog_terminal_click(terminal, frame, terminal_match)
            time.sleep(STEP_DELAY_S)
            if not _wait_until_gone(
                    lambda value: _dialog_terminal_match(terminal, value),
                    CLOSED_TIMEOUT_S):
                label = "接受" if terminal == "accept" else "确定"
                raise RuntimeError(f"点击{label}后任务对话没有关闭")
            return next_clicks, terminal_match
        next_match = match_next_button(frame)
        if next_match is not None:
            missing = 0
            _click_next(frame, next_match)
            next_clicks += 1
            time.sleep(NEXT_CLICK_DELAY_S)
            frame = screen.grabber.snapshot()
            continue
        missing += 1
        if missing >= NEXT_STABLE_MISS:
            terminal_label = "接受" if terminal == "accept" else "确定"
            raise RuntimeError(
                f"{error_prefix}没有出现下一页或{terminal_label}按钮")
        time.sleep(0.1)
        frame = screen.grabber.snapshot()
    else:
        raise RuntimeError(f"{error_prefix}的下一页点击次数超过上限")


def _click_dialog_to_confirm(error_prefix="接受任务后"):
    return _click_dialog_to_terminal("confirm", error_prefix)


def _complete_book_quest(frame=None, match=None):
    """点击书本图标，完成NPC交付对话。"""
    _set_step("book_icon", "running")
    _record("book_icon", "等待任务完成书本图标")
    if match is None:
        frame, match = _wait_for_dynamic_match(
            lambda f: match_book_icon(f, exact_only=True), BOOK_WAIT_S,
            fallback_fn=match_book_icon)
    if match is None:
        _set_step("book_icon", "skipped", "当前未出现书本图标")
        _set_step("book_next", "skipped", "没有书本对话")
        _set_step("book_finish", "success", "无需书本收尾")
        _record("book_icon", "当前未出现书本图标，已跳过", "ok")
        return
    _set_step("book_icon", "success", f"识别分 {match[0]:.3f}")
    _click_book(frame, match)
    time.sleep(STEP_DELAY_S)
    _record("book_icon", "书本图标已点击", "ok")

    _set_step("book_next", "running")
    _record("book_next", "等待书本对话的下一页/确定按钮")
    next_clicks, confirm_match = _run_dialog_chain(
        "书本对话", BOOK_DIALOG_LIMIT, terminal="confirm")
    _set_step("book_next", "success",
              f"下一页 {next_clicks} 次，确定 {confirm_match[0]:.3f}")
    _set_step("book_finish", "success", "任务 1 完成")
    _record("book_next", f"书本对话完成，下一页点击 {next_clicks} 次", "ok")


def _run_dialog_chain(error_prefix="任务对话", limit=BOOK_DIALOG_LIMIT,
                      terminal="confirm"):
    """灯泡和书本共用：下一页 → 确定，直到不再出现这两个按钮。"""
    total_clicks = 0
    last_confirm = None
    for _ in range(limit):
        frame = screen.grabber.snapshot()
        if (_dialog_terminal_match(terminal, frame) is None
                and match_next_button(frame) is None):
            break
        clicks, confirm_match = _click_dialog_to_terminal(
            terminal, error_prefix)
        total_clicks += clicks
        last_confirm = confirm_match
    if last_confirm is None:
        label = "接受" if terminal == "accept" else "确定"
        raise RuntimeError(f"{error_prefix}没有出现{label}按钮")
    return total_clicks, last_confirm


def _complete_quest_dialog(optional=False):
    """接受任务后继续点下一页直到确定，并记录任务完成弹窗。"""
    frame = screen.grabber.snapshot()
    _note_toast(frame)
    if (optional and match_quest_confirm(frame) is None
            and match_next_button(frame) is None):
        return (0, bool(_state.get("toast_seen")),
                float(_state.get("toast_score") or 0.0))
    _set_step("confirm", "running")
    next_clicks, confirm_match = _run_dialog_chain("接受任务后",
                                                   BOOK_DIALOG_LIMIT)
    _set_step("confirm", "success", f"识别分 {confirm_match[0]:.3f}")
    _record("confirm", "已点击确定", "ok")
    _note_toast(screen.grabber.snapshot())
    if not _state.get("toast_seen"):
        frame, toast = _wait_for_match(match_quest_complete_toast,
                                       TOAST_WAIT_S)
        _note_toast_match(toast)
    return (next_clicks, bool(_state.get("toast_seen")),
            float(_state.get("toast_score") or 0.0))


def status():
    with _lock:
        data = dict(_state)
        data["steps"] = [dict(item) for item in _state["steps"]]
        data["trace"] = [dict(item) for item in _state["trace"]]
        data["tasks"] = _task_snapshot(
            {item["key"]: item for item in _state["steps"]})
    data["input"] = partyinvite.input_route()
    return data


def _task_snapshot(steps_by_key):
    """把零散的识别/点击步骤合并成任务 1 供 WebUI 显示。"""
    tasks = []
    for key, label, title, keys in TASK_GROUPS:
        substeps = [dict(steps_by_key[k]) for k in keys if k in steps_by_key]
        states = [item["state"] for item in substeps]
        if "failed" in states:
            state = "failed"
        elif "running" in states:
            state = "running"
        elif states and all(s in ("success", "skipped") for s in states):
            state = "success"
        elif any(s in ("success", "running") for s in states):
            state = "running"
        else:
            state = "pending"
        detail = next((item["detail"] for item in substeps
                       if item["state"] in ("failed", "running")), "")
        tasks.append({
            "key": key,
            "label": label,
            "title": title,
            "state": state,
            "detail": detail,
            "steps": substeps,
        })
    return tasks


def run_once():
    """一键执行当前已实现的新手任务步骤。"""
    with _lock:
        if _state["running"]:
            return {"ok": False, "msg": "新手任务正在执行中", **status()}
        _state.update({
            "running": True,
            "done": False,
            "step": "前置游戏窗口",
            "error": "",
            "last_score": 0.0,
            "last_box": None,
            "toast_seen": False,
            "toast_score": 0.0,
            "steps": _fresh_steps(),
            "trace": [],
        })
    try:
        _set_step("focus", "running")
        _record("start", "开始新手任务")
        if not screen.grabber.window_found:
            raise RuntimeError("未找到游戏窗口")
        if _lie_running():
            raise RuntimeError("测谎进行中，不能执行新手任务")
        _focus_game()
        _set_step("focus", "success", "游戏窗口已前置")
        if partyinvite._uipi_would_block_click():
            raise RuntimeError(partyinvite._uipi_error_message())
        _note_toast(screen.grabber.snapshot())

        _set_step("base", "running")
        _record("base", "等待基础操作说明弹窗")
        frame, match = _wait_for_dialog()
        if match is None:
            _set_step("base", "skipped", "当前画面未出现该弹窗，已跳过")
            _record("base", "当前画面未出现基础操作说明弹窗，已跳过", "ok")
        else:
            _set_step("base", "success", f"识别分 {match[0]:.3f}")
            for attempt in range(CONFIRM_ATTEMPTS):
                _click_confirm(frame, match)
                time.sleep(STEP_DELAY_S)
                if _wait_until_gone(match_baseoperation):
                    break
                if attempt + 1 >= CONFIRM_ATTEMPTS:
                    raise RuntimeError("点击确定后基础操作说明弹窗没有关闭")
                frame = screen.grabber.snapshot()
                match = match_baseoperation(frame)
                if match is None:
                    break
            _record("base", "基础操作说明已确认", "ok")

        clicks = 0
        post_next_clicks = 0
        toast_seen = False
        toast_score = 0.0
        confirm_done = False
        skip_task1_finish = False
        frame = screen.grabber.snapshot()
        accept_match = match_accept_buttons(frame)
        if accept_match is not None:
            _set_step("icon", "skipped", "当前已在接受任务对话框")
            _set_step("next", "skipped", "当前已在接受任务对话框")
            _set_step("accept", "running")
            _record("accept", "当前已在接受任务对话框，直接点击接受")
            _accept_quest(frame, accept_match)
            _set_step("confirm", "running")
            post_next_clicks, toast_seen, toast_score = (
                _complete_quest_dialog(optional=True))
            confirm_done = True
        elif (match_quest_confirm(frame) is not None
              or match_next_button(frame) is not None):
            _set_step("icon", "skipped", "当前已在任务对话页")
            _set_step("next", "skipped", "当前已在任务对话页")
            _set_step("accept", "skipped", "当前已在任务对话页")
            _set_step("confirm", "running")
            _record("confirm", "当前已在任务对话页，继续点下一页直到确定")
            post_next_clicks, toast_seen, toast_score = _complete_quest_dialog()
            confirm_done = True
        elif (book_result := _wait_for_dynamic_match(
                lambda f: match_book_icon(f, exact_only=True),
                BOOK_QUICK_WAIT_S))[1] is not None:
            book_frame, book_match = book_result
            for key in ("base", "icon", "next", "accept",
                        "confirm", "finish"):
                _set_step(key, "skipped", "任务 1 已完成")
            _record("book_icon", "当前已在任务 1 接取完成状态，直接执行交付")
            _complete_book_quest(book_frame, book_match)
            skip_task1_finish = True
            toast_seen = bool(_state.get("toast_seen"))
            toast_score = float(_state.get("toast_score") or 0.0)
        else:
            _set_step("icon", "running")
            _record("icon", "等待任务提示气泡")
            frame, match = _wait_for_dynamic_match(
                lambda f: match_step_icon(f, exact_only=True), ICON_WAIT_S,
                fallback_fn=match_step_icon)
            if match is None:
                raise RuntimeError("未识别到任务提示气泡和鼠标图标")
            _set_step("icon", "success", f"识别分 {match[0]:.3f}")
            _click_icon(frame, match)
            time.sleep(STEP_DELAY_S)
            _record("icon", "任务提示气泡已点击", "ok")

            _set_step("next", "running")
            _record("next", "等待对话“下一页”和“接受”按钮")
            clicks, accept_match = _run_dialog_chain("接受任务后", 1,
                                                     terminal="accept")
            _set_step("next", "success", f"共点击 {clicks} 次")
            _record("next", f"“下一页”共点击 {clicks} 次", "ok")
            _set_step("accept", "success",
                      f"识别分 {accept_match[0]:.3f}")
            _record("accept", "已接受任务", "ok")
            _set_step("confirm", "running")
            post_next_clicks, toast_seen, toast_score = (
                _complete_quest_dialog(optional=True))
            confirm_done = True

        if not skip_task1_finish:
            _set_step("finish", "running")
            if toast_seen:
                _set_step("finish", "success",
                          f"任务完成弹窗 score={toast_score}")
            elif confirm_done:
                _set_step("finish", "success", "确定已点击，对话已关闭")
            else:
                _set_step("finish", "success", "对话已结束")
            _complete_book_quest()
        with _lock:
            _state["done"] = True
            _state["step"] = "新手任务已完成"
            _state["error"] = ""
        _record("success",
                f"任务 1 完成：灯泡接取、书本交付 "
                f"（下一页点击 {clicks + post_next_clicks} 次）",
                "ok")
        return {"ok": True, **status()}
    except Exception as e:  # noqa: BLE001
        message = f"{type(e).__name__}: {e}"
        with _lock:
            _state["error"] = message
            _state["step"] = "失败"
        _fail_running_step(message)
        _record("failed", message, "error")
        return {"ok": False, "msg": message, **status()}
    finally:
        with _lock:
            _state["running"] = False


def reset():
    """清除最近一次执行结果，允许重新点击按钮尝试。"""
    with _lock:
        if _state["running"]:
            return status()
        _state.update({
            "done": False,
            "step": "待机",
            "last_score": 0.0,
            "last_box": None,
            "error": "",
            "toast_seen": False,
            "toast_score": 0.0,
            "steps": _fresh_steps(),
            "trace": [],
        })
    return status()
