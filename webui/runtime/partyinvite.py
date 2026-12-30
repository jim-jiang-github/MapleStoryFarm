# -*- coding: utf-8 -*-
"""组队邀请识别、接受按钮点击，以及社区功能面板的退出组队。

邀请框上方两行随机，面板里的队员、人数和滚动条也会变化；
两者都用透明掩码挖掉可变区域，只匹配固定边框和标题。
"""
import ctypes
import ctypes.wintypes
import math
import os
import threading
import time

import cv2
import numpy as np

from capture import screen, window
from infra import paths as apppaths
from infra.worker import Worker
from inputs import keymap
from inputs.mouse_motion import plan_human_move
from inputs.screen_geometry import cursor_pos, monitor_rect_for_point, virtual_screen


ROOT = apppaths.RES_DIR.parent
TEMPLATE_FILE = ROOT / "assets" / "group_template.png"
MATCH_DIFF_THRESH = 0.06  # 归一化像素差；越低越接近模板
SCALES = (0.90, 0.95, 1.00, 1.05, 1.10)
CONFIRM_HITS = 2
CLICK_COOLDOWN_S = 2.0
# 橙色圆圈按钮中心在原模板里的位置，模板匹配后按比例换算。
ACCEPT_REL = (190.5, 11.0)

PANEL_TEMPLATE_FILE = ROOT / "assets" / "party_panel_template.png"
PANEL_MATCH_DIFF_THRESH = 0.08
PANEL_SCALES = (0.90, 0.95, 1.00, 1.05, 1.10)
LEAVE_ATTEMPTS = 3
PANEL_OPEN_WAIT_S = 0.45
# 绿色“退出”按钮中心在面板模板里的位置。
EXIT_REL = (215.0, 368.5)
# 退出前“退出”按钮是亮黄绿色，退出成功后变成灰色；用色度确认按钮已变灰。
EXIT_BUTTON_HALF = (26.0, 10.0)
EXIT_GREY_MAX_SATURATION = 50.0

LEFT_PANEL_TEMPLATE_FILE = ROOT / "assets" / "party_panel_left_template.png"
# 退出前后只剩底部按钮颜色不同，阈值必须更严格，避免提前关窗。
LEFT_PANEL_MATCH_DIFF_THRESH = 0.02
CLOSE_ATTEMPTS = 3
CLOSE_WAIT_S = 0.25
# 右上角关闭按钮中心在退出成功模板里的位置。
CLOSE_REL = (294.5, 9.5)

# 右下角队伍条：每个成员一行血条槽，白色内边框 + 黑色外边框。
# 槽位总数=队伍人数，其中红色填充的槽位=有效（在线）人数。离线成员只留灰色空槽。
MEMBER_BAR_W_MIN = 45
MEMBER_BAR_W_MAX = 90
MEMBER_BAR_GAP_MIN = 6
MEMBER_BAR_GAP_MAX = 10
MEMBER_BAR_X_TOL = 4
MEMBER_BAR_WHITE = 220
MEMBER_BAR_DARK = 70
MEMBER_BAR_RED_MIN = 2
MEMBER_SEARCH_X0 = 0.85
MEMBER_SEARCH_Y0 = 0.30
MEMBER_SEARCH_Y1 = 0.88
MEMBER_CHECK_INTERVAL_S = 1.0
DEFAULT_LEAVE_BELOW = 2
DEFAULT_LEAVE_MINUTES = 2
AUTO_LEAVE_SUSTAIN_S = DEFAULT_LEAVE_MINUTES * 60.0
AUTO_LEAVE_COOLDOWN_S = 30.0

_lock = threading.RLock()
_cursor_move_lock = threading.RLock()
_state = {
    "enabled": True,
    "last_score": 0.0,
    "last_box": None,
    "clicks": 0,
    "last_click": None,
    "panel_score": 0.0,
    "panel_box": None,
    "leave_clicks": 0,
    "leave_last_click": None,
    "left_panel_score": 0.0,
    "left_panel_box": None,
    "close_clicks": 0,
    "close_last_click": None,
    "party_members": 0,
    "party_member_total": 0,
    "party_members_at": None,
    "leave_below": DEFAULT_LEAVE_BELOW,
    "leave_minutes": DEFAULT_LEAVE_MINUTES,
    "auto_leave_low_since": None,
    "auto_leaves": 0,
    "auto_leave_last": None,
    "error": "",
}
_worker = Worker("party-invite")
_template = None
_mask = None
_panel_template = None
_panel_mask = None
_left_template = None
_left_mask = None


def _load_template():
    global _template, _mask
    if _template is None:
        raw = cv2.imread(str(TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.shape[2] < 4:
            raise RuntimeError(f"透明模板不可用: {TEMPLATE_FILE}")
        _template = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
        _mask = (raw[:, :, 3] > 0).astype(np.uint8) * 255
    return _template, _mask


def _load_panel_template():
    global _panel_template, _panel_mask
    if _panel_template is None:
        raw = cv2.imread(str(PANEL_TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.shape[2] < 4:
            raise RuntimeError(f"透明面板模板不可用: {PANEL_TEMPLATE_FILE}")
        _panel_template = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
        _panel_mask = (raw[:, :, 3] > 0).astype(np.uint8) * 255
    return _panel_template, _panel_mask


def _load_left_template():
    global _left_template, _left_mask
    if _left_template is None:
        raw = cv2.imread(str(LEFT_PANEL_TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.shape[2] < 4:
            raise RuntimeError(f"透明退出面板模板不可用: {LEFT_PANEL_TEMPLATE_FILE}")
        _left_template = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
        _left_mask = (raw[:, :, 3] > 0).astype(np.uint8) * 255
    return _left_template, _left_mask


def match_party_invite(frame):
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
        # CCOEFF 遇到近乎纯色的候选区域时可能算出 NaN/Inf，导致误判。
        # 归一化像素差在 [0, 1] 内稳定，完美匹配接近 0。
        result = cv2.matchTemplate(gray, tpl, cv2.TM_SQDIFF_NORMED, mask=msk)
        diff, _, loc, _ = cv2.minMaxLoc(result)
        if best is None or diff < best[0]:
            best = (float(diff), int(loc[0]), int(loc[1]), tw, th, scale)
    if best is None or best[0] > MATCH_DIFF_THRESH:
        return None
    diff, x, y, tw, th, scale = best
    score = 1.0 - max(0.0, min(1.0, diff))
    return score, x, y, tw, th, scale


def _match_template(frame, template, mask, scales, threshold):
    """按多个缩放比做带掩码的归一化像素差匹配。"""
    if frame is None or min(frame.shape[:2]) < 64:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    best = None
    for scale in scales:
        tw = max(1, int(round(template.shape[1] * scale)))
        th = max(1, int(round(template.shape[0] * scale)))
        if tw > gray.shape[1] or th > gray.shape[0]:
            continue
        tpl = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
        msk = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
        result = cv2.matchTemplate(gray, tpl, cv2.TM_SQDIFF_NORMED, mask=msk)
        diff, _, loc, _ = cv2.minMaxLoc(result)
        if not np.isfinite(diff):
            continue
        if best is None or diff < best[0]:
            best = (float(diff), int(loc[0]), int(loc[1]), tw, th, scale)
    if best is None or best[0] > threshold:
        return None
    diff, x, y, tw, th, scale = best
    score = 1.0 - max(0.0, min(1.0, diff))
    return score, x, y, tw, th, scale


def match_party_panel(frame):
    """识别社区功能面板，返回 (score, x, y, w, h, scale)。"""
    template, mask = _load_panel_template()
    return _match_template(frame, template, mask,
                           PANEL_SCALES, PANEL_MATCH_DIFF_THRESH)


def match_party_left_panel(frame):
    """识别退出成功后的面板：退出按钮已经变灰。"""
    template, mask = _load_left_template()
    match = _match_template(frame, template, mask,
                            PANEL_SCALES, LEFT_PANEL_MATCH_DIFF_THRESH)
    if match is None or not _exit_button_is_grey(frame, match):
        return None
    return match


def _exit_button_is_grey(frame, match):
    """只在“退出”按钮已变灰时认为退队成功，避免按钮还亮着就提前关窗。"""
    if frame is None or min(frame.shape[:2]) < 32:
        return False
    _score, x, y, _width, _height, scale = match
    cx = x + EXIT_REL[0] * scale
    cy = y + EXIT_REL[1] * scale
    hx = max(4, int(round(EXIT_BUTTON_HALF[0] * scale)))
    hy = max(2, int(round(EXIT_BUTTON_HALF[1] * scale)))
    x1, x2 = max(0, int(round(cx - hx))), min(frame.shape[1], int(round(cx + hx)))
    y1, y2 = max(0, int(round(cy - hy))), min(frame.shape[0], int(round(cy + hy)))
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 1].mean()) <= EXIT_GREY_MAX_SATURATION


def party_member_counts(frame):
    """返回 {"total": 队伍总人数, "active": 有效在线人数}。

    每个成员占一行带白色内边框、黑色外边框的血条槽。红色填充即在线，
    哪怕只剩一点血也算有效；灰色空槽表示离线。截图里人工画的红框不会被
    当成血条，因为它没有这种白边 + 黑边的固定结构。
    """
    if frame is None or min(frame.shape[:2]) < 64:
        return {"total": 0, "active": 0}
    height, width = frame.shape[:2]
    full_frame = (width / max(1, height) > 1.4
                  and (width >= 400 or height >= 300))
    sx, sy = (width / 1366.0, height / 768.0) if full_frame else (1.0, 1.0)
    if full_frame:
        x0 = int(width * MEMBER_SEARCH_X0)
        x1 = width
        y0 = int(height * MEMBER_SEARCH_Y0)
        y1 = int(height * MEMBER_SEARCH_Y1)
    else:
        x0, x1, y0, y1 = 0, width, 0, height
    if x1 <= x0 or y1 <= y0:
        return {"total": 0, "active": 0}


    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white = gray[y0:y1, x0:x1] >= MEMBER_BAR_WHITE
    dark = gray[y0:y1, x0:x1] <= MEMBER_BAR_DARK
    red = (((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 170))
           & (hsv[:, :, 1] > 140) & (hsv[:, :, 2] > 130))

    min_w = max(1, int(round(MEMBER_BAR_W_MIN * sx)))
    max_w = max(min_w + 1, int(round(MEMBER_BAR_W_MAX * sx)))
    min_gap = max(2, int(round(MEMBER_BAR_GAP_MIN * sy)))
    max_gap = max(min_gap + 1, int(round(MEMBER_BAR_GAP_MAX * sy)))
    x_tol = max(2, int(round(MEMBER_BAR_X_TOL * sx)))

    runs_by_y = []
    white_runs = set()
    for row_y, row in enumerate(white):
        padded = np.concatenate(([0], row.astype(np.int8), [0]))
        delta = np.diff(padded)
        starts = np.where(delta == 1)[0] + x0
        ends = np.where(delta == -1)[0] + x0
        runs = [(int(a), int(b)) for a, b in zip(starts, ends)
                if min_w <= b - a <= max_w]
        if runs:
            absolute_y = row_y + y0
            runs_by_y.append((absolute_y, runs))
            white_runs.update((absolute_y, a, b) for a, b in runs)

    slots = []
    for row_y, runs in runs_by_y:
        for left, right in runs:
            for gap in range(min_gap, max_gap + 1):
                bottom_y = row_y + gap
                matched = False
                for dx_left in range(-x_tol, x_tol + 1):
                    for dx_right in range(-x_tol, x_tol + 1):
                        if (bottom_y, left + dx_left, right + dx_right) in white_runs:
                            matched = True
                            break
                    if matched:
                        break
                if not matched or bottom_y + 1 >= height:
                    continue
                local_y = row_y - y0
                local_bottom = bottom_y - y0
                local_x, local_right = left - x0, right - x0
                if local_y < 1 or local_bottom + 1 >= dark.shape[0]:
                    continue
                if (dark[local_y - 1, local_x:local_right].mean() > 0.7
                        and dark[local_bottom + 1,
                                 local_x:local_right].mean() > 0.7):
                    slots.append((left, row_y, right - left, gap + 1))
                    break

    if not slots:
        return {"total": 0, "active": 0}

    # 所有成员条左端对齐；先按出现次数最多的 x 去掉其它 UI 的相似白条。
    counts_by_x = {}
    for slot in slots:
        counts_by_x[slot[0]] = counts_by_x.get(slot[0], 0) + 1
    dominant_x = max(counts_by_x, key=counts_by_x.get)
    slots = [slot for slot in slots
             if abs(slot[0] - dominant_x) <= MEMBER_BAR_X_TOL * sx]

    active = 0
    inset_x = max(1, int(round(2 * sx)))
    inset_y = max(1, int(round(1 * sy)))
    red_min = max(1, int(round(MEMBER_BAR_RED_MIN * sx * sy)))
    for left, top, bar_w, bar_h in slots:
        ix0, ix1 = left + inset_x, left + bar_w - inset_x
        iy0, iy1 = top + inset_y, top + bar_h - inset_y
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        if int(red[iy0:iy1, ix0:ix1].sum()) >= red_min:
            active += 1
    return {"total": len(slots), "active": active}


def count_party_members(frame):
    """兼容旧调用：只返回有效在线人数。"""
    return party_member_counts(frame)["active"]


def _refresh_members(frame, now):
    try:
        counts = party_member_counts(frame)
    except Exception:  # noqa: BLE001 人数识别失败不能影响自动组队
        return None
    with _lock:
        _state["party_members"] = int(counts["active"])
        _state["party_member_total"] = int(counts["total"])
        _state["party_members_at"] = now
    return counts


def status():
    with _lock:
        data = dict(_state)
    data["bot_running"] = _bot_running()
    data["detecting"] = (bool(data["enabled"])
                         and bool(data["bot_running"])
                         and not _lie_running())
    wait = float(data.get("leave_minutes", DEFAULT_LEAVE_MINUTES)) * 60.0
    low_since = data.get("auto_leave_low_since")
    if low_since is None:
        elapsed = 0.0
        remaining = wait
    else:
        elapsed = max(0.0, time.monotonic() - float(low_since))
        remaining = max(0.0, wait - elapsed)
    data["auto_leave_counting"] = low_since is not None
    data["auto_leave_elapsed_s"] = round(elapsed, 1)
    data["auto_leave_remaining_s"] = round(remaining, 1)
    data["auto_leave_wait_s"] = wait
    return data


def set_enabled(enabled):
    with _lock:
        _state["enabled"] = bool(enabled)
        _state["error"] = ""
    return status()


def set_leave_below(value):
    """设置自动退队阈值（1~6 的整数）。"""
    if isinstance(value, bool):
        raise ValueError("自动退队阈值必须是 1~6 的整数")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("自动退队阈值必须是 1~6 的整数") from None
    if not number.is_integer() or not 1 <= int(number) <= 6:
        raise ValueError("自动退队阈值必须是 1~6 的整数")
    threshold = int(number)
    with _lock:
        _state["leave_below"] = threshold
        _state["error"] = ""
    try:
        # 必须同时更新挂机运行时的配置快照。只改磁盘文件的话，下一次
        # 其他挂机设置通过 game_bot.update_cfg 保存时，会用旧快照把这两个
        # 退队参数覆盖回去。
        from runtime import botrun
        botrun.game_bot.update_cfg(
            {"party_leave_below": threshold}, source="party-leave")
    except Exception as e:  # noqa: BLE001
        with _lock:
            _state["error"] = f"自动退队阈值保存失败: {type(e).__name__}: {e}"
    return status()


def set_leave_minutes(value):
    """设置自动退队持续时间（1~30 分钟的整数）。"""
    if isinstance(value, bool):
        raise ValueError("自动退队时长必须是 1~30 分钟的整数")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("自动退队时长必须是 1~30 分钟的整数") from None
    if not number.is_integer() or not 1 <= int(number) <= 30:
        raise ValueError("自动退队时长必须是 1~30 分钟的整数")
    minutes = int(number)
    with _lock:
        _state["leave_minutes"] = minutes
        _state["auto_leave_low_since"] = None
        _state["error"] = ""
    try:
        from runtime import botrun
        botrun.game_bot.update_cfg(
            {"party_leave_minutes": minutes}, source="party-leave")
    except Exception as e:  # noqa: BLE001
        with _lock:
            _state["error"] = f"自动退队时长保存失败: {type(e).__name__}: {e}"
    return status()


def join_once():
    """手动识别当前帧并点击一次加入按钮。"""
    try:
        frame = screen.grabber.snapshot()
        match = match_party_invite(frame)
        if match is None:
            with _lock:
                _state["last_score"] = 0.0
                _state["last_box"] = None
            return {"ok": False, "msg": "当前画面未识别到组队邀请"}

        score, x, y, width, height, scale = match
        with _lock:
            _state["last_score"] = round(score, 3)
            _state["last_box"] = [x, y, width, height]
            last_click = _state["last_click"]
        if last_click and time.time() - last_click < CLICK_COOLDOWN_S:
            return {"ok": False, "msg": "刚刚已点击，请稍等"}
        if _uipi_would_block_click():
            message = _uipi_error_message()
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


def leave_once():
    """找社区功能面板并点“退出”；找不到就按组队键后再找，共 3 次。"""
    try:
        if _uipi_would_block_click():
            message = _uipi_error_message()
            with _lock:
                _state["error"] = message
            return {"ok": False, "msg": message}

        pressed_p = 0
        for attempt in range(1, LEAVE_ATTEMPTS + 1):
            frame = screen.grabber.snapshot()
            match = match_party_panel(frame)
            if match is not None:
                score, x, y, width, height, scale = match
                with _lock:
                    _state["panel_score"] = round(score, 3)
                    _state["panel_box"] = [x, y, width, height]
                _click_exit(frame, match)
                closed = _confirm_left_and_close()
                return {
                    "ok": True,
                    "attempts": attempt,
                    "pressed_p": pressed_p,
                    "score": round(score, 3),
                    "box": [x, y, width, height],
                    "clicks": _state["leave_clicks"],
                    "closed": bool(closed.get("ok")),
                    "close_attempts": closed.get("attempts", 0),
                    "close_msg": closed.get("msg", ""),
                }

            with _lock:
                _state["panel_score"] = 0.0
                _state["panel_box"] = None
            if attempt < LEAVE_ATTEMPTS:
                _press_party_key()
                pressed_p += 1
                time.sleep(PANEL_OPEN_WAIT_S)

        message = f"按 {keymap._key_label(_party_key())} 重试 {LEAVE_ATTEMPTS} 次，仍未识别到社区功能面板"
        with _lock:
            _state["error"] = message
        return {
            "ok": False,
            "msg": message,
            "attempts": LEAVE_ATTEMPTS,
            "pressed_p": pressed_p,
        }
    except Exception as e:  # noqa: BLE001
        message = f"{type(e).__name__}: {e}"
        with _lock:
            _state["error"] = message
        return {"ok": False, "msg": message}


def _confirm_left_and_close():
    """确认已经退出成功，再点右上角关闭；匹配不到就不关窗。"""
    for attempt in range(1, CLOSE_ATTEMPTS + 1):
        time.sleep(CLOSE_WAIT_S)
        frame = screen.grabber.snapshot()
        match = match_party_left_panel(frame)
        if match is None:
            with _lock:
                _state["left_panel_score"] = 0.0
                _state["left_panel_box"] = None
            continue

        score, x, y, width, height, scale = match
        with _lock:
            _state["left_panel_score"] = round(score, 3)
            _state["left_panel_box"] = [x, y, width, height]
        _click_close(frame, match)
        return {"ok": True, "attempts": attempt, "score": round(score, 3)}

    message = "已点击退出，但未识别到退出成功界面，面板未关闭"
    with _lock:
        _state["error"] = message
    return {"ok": False, "msg": message, "attempts": CLOSE_ATTEMPTS}


def _frame_region(frame):
    prefer = screen.grabber.prefer
    if prefer == "screen":
        return window.screen_region()
    region = window.game_client_region()
    if region is None and screen.grabber.debug_frames is not None:
        region = window.game_client_region(window.find_debug_window())
    return region


def _screen_point(frame, x, y):
    region = _frame_region(frame)
    if not region:
        return None
    sx = region["width"] / max(1, frame.shape[1])
    sy = region["height"] / max(1, frame.shape[0])
    return (int(round(region["left"] + x * sx)),
            int(round(region["top"] + y * sy)))


def _bot_running():
    """只有挂机开启时才允许自动点击；手动按钮不受这个限制。"""
    try:
        from runtime import botrun
        cfg, _ = botrun.game_bot.snapshot()
        return bool(cfg.get("on"))
    except Exception:  # noqa: BLE001
        return False


def _input_sender():
    """使用界面选中的全局键鼠出口。"""
    try:
        from runtime import botrun
        return botrun.game_bot.sender
    except Exception:  # noqa: BLE001
        return None


def _hardware_mouse():
    """只为兼容旧调用；鼠标是否走硬件由全局 active_route() 决定。"""
    sender = _input_sender()
    if sender is None or getattr(sender, "active_route", lambda: "")() != "hid":
        return None
    hid = getattr(sender, "hid", None)
    alive = getattr(hid, "alive", False) if hid is not None else False
    try:
        alive = bool(alive() if callable(alive) else alive)
    except Exception:  # noqa: BLE001
        alive = False
    return hid if alive else None


def input_route():
    """返回界面配置下实际生效的全局鼠标出口。"""
    sender = _input_sender()
    if sender is not None and hasattr(sender, "active_route"):
        return sender.active_route()
    return "hid" if _hardware_mouse() is not None else "soft"


def _primary_screen_size():
    """CH9329 绝对坐标映射到主显示器，不是 Windows 的虚拟桌面。"""
    user32 = ctypes.windll.user32
    return max(1, user32.GetSystemMetrics(0)), max(1, user32.GetSystemMetrics(1))


def _park_point(point=None):
    """点击完把鼠标挪到点击所在屏幕的右上角，别压在游戏画面上。"""
    if point is not None:
        rect = monitor_rect_for_point(point[0], point[1])
        if rect:
            left, top, right, _ = rect
            return (max(left, right - 2), top + 1)
    width, _ = _primary_screen_size()
    return (max(0, width - 2), 1)


def park_cursor(point=None, direct=False):
    """把光标停到点击所在的显示器右上角，避免继续遮挡画面。"""
    return _move_cursor(_park_point(point), direct=direct)


def _ensure_screen_point(point):
    """拒绝虚拟桌面之外的点击目标。"""
    ox, oy, width, height = virtual_screen()
    x, y = point
    if not (ox <= x < ox + width and oy <= y < oy + height):
        raise RuntimeError(
            f"点击坐标超出虚拟桌面：{point}，范围 "
            f"[{ox},{oy},{width}x{height}]")


def _wait_cursor(point, timeout=0.12):
    """CH9329 写完串口后等一会儿再读光标，避免刚发完就误判失败。"""
    deadline = time.monotonic() + timeout
    last = None
    while True:
        last = cursor_pos()
        if last is None:
            return None
        if abs(last[0] - point[0]) <= 3 and abs(last[1] - point[1]) <= 3:
            return last
        if time.monotonic() >= deadline:
            return last
        time.sleep(0.01)


def _clamp_virtual_point(point):
    ox, oy, width, height = virtual_screen()
    return (max(ox, min(point[0], ox + width - 1)),
            max(oy, min(point[1], oy + height - 1)))


def _human_move_to(sender, target, width, height):
    """按随机弧线和末端晃动滑向目标，返回最后一次输入出口。"""
    target = (int(round(target[0])), int(round(target[1])))
    start = cursor_pos()
    if start is None:
        raise RuntimeError("无法读取鼠标当前位置")
    target_bounds = monitor_rect_for_point(target[0], target[1])
    start_bounds = monitor_rect_for_point(start[0], start[1])
    bounds = target_bounds
    if target_bounds and start_bounds:
        bounds = (min(target_bounds[0], start_bounds[0]),
                  min(target_bounds[1], start_bounds[1]),
                  max(target_bounds[2], start_bounds[2]),
                  max(target_bounds[3], start_bounds[3]))
    samples = plan_human_move(start, target, bounds=bounds)
    started = time.perf_counter()
    planned = 0.0
    route = sender.active_route() if hasattr(sender, "active_route") else "hid"
    for sample in samples:
        planned += sample.delay_s
        wait = started + planned - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        route = sender.mouse_move_abs(
            int(round(sample.x)), int(round(sample.y)), width, height)
    return route


def _direct_move_to(sender, target, width, height):
    return sender.mouse_move_abs(target[0], target[1], width, height)


def _move_cursor(point, direct=False):
    with _cursor_move_lock:
        return _move_cursor_impl(point, direct=direct)


def _move_cursor_impl(point, direct=False):
    sender = _input_sender()
    if sender is None or not hasattr(sender, "mouse_move_abs"):
        raise RuntimeError("全局键鼠出口尚未初始化")
    width, height = _primary_screen_size()
    target = (int(point[0]), int(point[1]))
    move = (_direct_move_to if direct else _human_move_to)
    route = move(sender, target, width, height)
    actual = _wait_cursor(target, timeout=0.22)
    if actual is None or (abs(actual[0] - target[0]) <= 3
                          and abs(actual[1] - target[1]) <= 3):
        return route
    if route != "hid":
        raise RuntimeError(
            f"鼠标没有移到目标位置：目标 {target}，实际 {actual}")

    # 硬件绝对坐标可能在目标机上存在固定偏移或比例误差。用第一次落点
    # 做满量修正，再用两次落点拟合线性关系反算真正要发的坐标。
    corrected = _clamp_virtual_point((
        target[0] - (actual[0] - target[0]),
        target[1] - (actual[1] - target[1])))
    route = move(sender, corrected, width, height)
    actual2 = _wait_cursor(target, timeout=0.22)
    if actual2 is None or (abs(actual2[0] - target[0]) <= 3
                           and abs(actual2[1] - target[1]) <= 3):
        return route
    if corrected == target:
        raise RuntimeError(
            f"鼠标没有移到目标位置：目标 {target}，实际 {actual2}")

    def solve(axis):
        x0, x1 = target[axis], corrected[axis]
        a0, a1 = actual[axis], actual2[axis]
        denominator = x1 - x0
        if not denominator:
            return None
        scale = (a1 - a0) / denominator
        if not math.isfinite(scale) or abs(scale) < 0.5 or abs(scale) > 2.0:
            return None
        offset = a0 - scale * x0
        return int(round((target[axis] - offset) / scale))

    sx, sy = solve(0), solve(1)
    if sx is None or sy is None:
        raise RuntimeError(
            f"鼠标没有移到目标位置：目标 {target}，实际 {actual2}")
    final = _clamp_virtual_point((sx, sy))
    if final != corrected:
        route = move(sender, final, width, height)
        actual3 = _wait_cursor(target, timeout=0.22)
        if actual3 is None or (abs(actual3[0] - target[0]) <= 3
                               and abs(actual3[1] - target[1]) <= 3):
            return route
        actual2 = actual3
    print(f"[input] CH9329 鼠标校正后仍有偏差：目标 {target}，实际 {actual2}",
          flush=True)
    raise RuntimeError(
        f"鼠标没有移到目标位置：目标 {target}，实际 {actual2}")


def _mouse_button(down):
    sender = _input_sender()
    if sender is None or not hasattr(sender, "mouse_button"):
        raise RuntimeError("全局键鼠出口尚未初始化")
    return sender.mouse_button(down)


def _load_bot_cfg():
    from bot import config

    return config.load_cfg()


def _load_saved_leave_below():
    try:
        value = int(_load_bot_cfg().get("party_leave_below", DEFAULT_LEAVE_BELOW))
    except Exception:  # noqa: BLE001 配置损坏时退回默认值
        return DEFAULT_LEAVE_BELOW
    return min(6, max(1, value))


def _load_saved_leave_minutes():
    try:
        value = int(_load_bot_cfg().get("party_leave_minutes", DEFAULT_LEAVE_MINUTES))
    except Exception:  # noqa: BLE001 配置损坏时退回默认值
        return DEFAULT_LEAVE_MINUTES
    return min(30, max(1, value))


def _party_key():
    return _load_bot_cfg().get("party_key") or "KeyP"


def _press_party_key():
    sender = _input_sender()
    if sender is None or not callable(sender):
        raise RuntimeError("全局键鼠出口尚未初始化")
    key = _party_key()
    _focus_game()
    down = sender(key, True)
    try:
        if isinstance(down, tuple) and not down[0]:
            raise RuntimeError(str(down[1]) if len(down) > 1 else "按键发送失败")
    finally:
        sender(key, False)


def _pid_of_window(hwnd):
    pid = ctypes.wintypes.DWORD()
    ctypes.windll.user32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(pid))
    return pid.value


def _process_elevated(pid):
    """返回进程是否管理员；查不到时返回 None。"""
    if not pid:
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (ctypes.wintypes.DWORD, ctypes.wintypes.BOOL,
                                     ctypes.wintypes.DWORD)
    kernel32.OpenProcess.restype = ctypes.wintypes.HANDLE
    kernel32.CloseHandle.argtypes = (ctypes.wintypes.HANDLE,)
    advapi32.OpenProcessToken.argtypes = (
        ctypes.wintypes.HANDLE, ctypes.wintypes.DWORD,
        ctypes.POINTER(ctypes.wintypes.HANDLE))
    advapi32.GetTokenInformation.argtypes = (
        ctypes.wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
        ctypes.wintypes.DWORD, ctypes.POINTER(ctypes.wintypes.DWORD))

    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    token = ctypes.wintypes.HANDLE()
    if not advapi32.OpenProcessToken(handle, 0x0008, ctypes.byref(token)):
        kernel32.CloseHandle(handle)
        return None
    elevated = ctypes.wintypes.DWORD()
    returned = ctypes.wintypes.DWORD()
    ok = advapi32.GetTokenInformation(
        token, 20, ctypes.byref(elevated), ctypes.sizeof(elevated),
        ctypes.byref(returned))
    kernel32.CloseHandle(token)
    kernel32.CloseHandle(handle)
    return bool(elevated.value) if ok else None


def _uipi_would_block_click():
    """软件注入才受 UIPI 限制；CH9329 发的是硬件 HID 事件。"""
    if input_route() != "soft":
        return False
    hwnd = window.find_game_window()
    if not hwnd:
        return False
    game_admin = _process_elevated(_pid_of_window(hwnd))
    service_admin = _process_elevated(os.getpid())
    return game_admin is True and service_admin is False


def _uipi_error_message():
    return ("游戏以管理员运行，而服务不是管理员；鼠标点击会被 Windows 拦截。"
            "请在 WebUI 启动页选择「软件模拟键鼠」后重试")


def _focus_game():
    hwnd = window.find_game_window()
    if not hwnd:
        return
    try:
        ctypes.windll.user32.SetForegroundWindow(int(hwnd))
    except Exception:  # noqa: BLE001
        pass


def _record_click(kind, x, y, width, height, route):
    try:
        from web.routes.input_test import record_mouse_event
        record_mouse_event({"x": x, "y": y, "kind": kind, "input": route},
                           width, height)
    except Exception:  # noqa: BLE001
        pass


def click_point(point, kind, frame_point=None, frame=None, focus=True, park=True,
                settle_s=0.04, hold_s=0.05, snap_first=False):
    """用挂机当前鼠标出口点击一次；point 是屏幕坐标。"""
    if point is None:
        raise RuntimeError("无法把按钮映射到屏幕坐标")
    _ensure_screen_point(point)
    x, y = frame_point if frame_point is not None else point
    width = frame.shape[1] if frame is not None else None
    height = frame.shape[0] if frame is not None else None

    if focus:
        _focus_game()
    if snap_first:
        route = _move_cursor(point, direct=True)
    else:
        route = _move_cursor(point)
    time.sleep(max(0.0, float(settle_s)))
    _mouse_button(True)
    time.sleep(max(0.02, float(hold_s)))
    _mouse_button(False)

    time.sleep(0.02)
    if park:
        park_cursor(point)

    _record_click(kind, x, y, width, height, route)
    return route


def _click_accept(frame, match):
    score, x, y, width, height, scale = match
    cx = x + ACCEPT_REL[0] * scale
    cy = y + ACCEPT_REL[1] * scale
    point = _screen_point(frame, cx, cy)
    route = click_point(point, "party-invite", (cx, cy), frame)
    with _lock:
        _state["clicks"] += 1
        _state["last_click"] = time.time()
        _state["error"] = ""
    print(f"[party] 识别到组队邀请 score={score:.3f}，点击 "
          f"({point[0]}, {point[1]}) / {route}", flush=True)


def _click_exit(frame, match):
    score, x, y, width, height, scale = match
    cx = x + EXIT_REL[0] * scale
    cy = y + EXIT_REL[1] * scale
    point = _screen_point(frame, cx, cy)
    route = click_point(point, "party-leave", (cx, cy), frame)
    with _lock:
        _state["leave_clicks"] += 1
        _state["leave_last_click"] = time.time()
        _state["error"] = ""
    print(f"[party] 识别到社区功能面板 score={score:.3f}，点击退出 "
          f"({point[0]}, {point[1]}) / {route}", flush=True)


def _click_close(frame, match):
    score, x, y, width, height, scale = match
    cx = x + CLOSE_REL[0] * scale
    cy = y + CLOSE_REL[1] * scale
    point = _screen_point(frame, cx, cy)
    route = click_point(point, "party-close", (cx, cy), frame)
    with _lock:
        _state["close_clicks"] += 1
        _state["close_last_click"] = time.time()
        _state["error"] = ""
    print(f"[party] 识别到退出成功界面 score={score:.3f}，点击关闭 "
          f"({point[0]}, {point[1]}) / {route}", flush=True)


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
    next_members = 0.0
    low_since = None
    last_leave_below = None
    last_leave_minutes = None
    auto_leave_block_until = 0.0
    profile = apppaths.ACTIVE_PROFILE
    with _lock:
        _state["auto_leave_low_since"] = None

    def set_low_since(value):
        nonlocal low_since
        low_since = value
        with _lock:
            _state["auto_leave_low_since"] = value

    while not _worker.stopping.is_set():
        if apppaths.PROFILE_SWITCHING:
            set_low_since(None)
            time.sleep(0.05)
            continue
        if apppaths.ACTIVE_PROFILE != profile:
            profile = apppaths.ACTIVE_PROFILE
            with _lock:
                _state["leave_below"] = _load_saved_leave_below()
                _state["leave_minutes"] = _load_saved_leave_minutes()
        lie_running = _lie_running()
        bot_on = _bot_running()
        # 只有真正挂机时才读画面、识别邀请和队伍人数。
        if not bot_on or lie_running:
            set_low_since(None)
            with _lock:
                _state["party_members"] = 0
                _state["party_member_total"] = 0
            time.sleep(0.15)
            continue
        now = time.monotonic()
        frame = None
        if not screen.grabber.window_found:
            set_low_since(None)
            with _lock:
                _state["party_members"] = 0
                _state["party_member_total"] = 0
            time.sleep(0.15)
            continue
        counts = None
        if now >= next_members:
            try:
                frame = screen.grabber.snapshot()
                counts = _refresh_members(frame, now)
            except Exception:  # noqa: BLE001 人数刷新失败不影响邀请检测
                pass
            next_members = now + MEMBER_CHECK_INTERVAL_S
        # 有效人数连续达到设定分钟数且小于等于阈值才真正退出，避免短暂掉人或误识别就退队。
        if counts is not None:
            with _lock:
                leave_below = int(_state.get("leave_below", DEFAULT_LEAVE_BELOW))
                leave_minutes = int(_state.get("leave_minutes", DEFAULT_LEAVE_MINUTES))
            if leave_below != last_leave_below or leave_minutes != last_leave_minutes:
                last_leave_below = leave_below
                last_leave_minutes = leave_minutes
                set_low_since(None)
            below = (counts["total"] > 0
                     and counts["active"] <= leave_below)
            if not below:
                set_low_since(None)
            else:
                if low_since is None:
                    set_low_since(now)
                low_elapsed = now - low_since
                if (low_elapsed >= leave_minutes * 60.0
                        and now >= auto_leave_block_until):
                    auto_leave_block_until = now + AUTO_LEAVE_COOLDOWN_S
                    print(f"[party] 有效人数 {counts['active']}/{counts['total']} "
                          f"连续 {low_elapsed / 60.0:.1f} 分钟小于等于 "
                          f"{leave_below}，自动退出组队", flush=True)
                    result = leave_once()
                    if result.get("ok"):
                        set_low_since(None)
                        with _lock:
                            _state["auto_leaves"] += 1
                            _state["auto_leave_last"] = time.time()
                            _state["error"] = ""
                    time.sleep(0.15)
                    continue
        with _lock:
            enabled = _state["enabled"]
        if not enabled or not bot_on or lie_running:
            time.sleep(0.15)
            continue
        try:
            if frame is None:
                frame = screen.grabber.snapshot()
            match = match_party_invite(frame)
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
                    if _uipi_would_block_click():
                        with _lock:
                            _state["error"] = _uipi_error_message()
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
        time.sleep(0.12)


def start():
    if os.environ.get("TIMESAVER_HEADLESS") == "1":
        return
    with _lock:
        _state["leave_below"] = _load_saved_leave_below()
        _state["leave_minutes"] = _load_saved_leave_minutes()
    _worker.start(_loop)


def stop():
    _worker.stop()
