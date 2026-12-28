# -*- coding: utf-8 -*-
"""断线重连五步流程的状态与页面识别。

流程：服务器错误弹窗 → 账号登录 → 选择服务器 → 选择频道 → 开始游戏。每一步
都必须确认上一个界面消失、下一个界面出现才算成功；前两步由本模块和 loginflow
自动点击，后三步按配置选择服务器、频道并点击开始游戏。

正常运行时只读取血条识别状态，不抓帧也不做模板匹配。启动后从未识别到血条时
直接进入异常模式；已正常识别过血条、运行中再次丢失时等待 10 秒才进入异常模式
检查上述页面。血条重新识别到作为真正回到游戏的最终证据。
"""
import math
import os
import threading
import time

import cv2
import numpy as np

from capture import login_overlay, screen, window
from infra import paths as apppaths
from infra.worker import Worker
from runtime import partyinvite
from vision import statusbars


ROOT = apppaths.RES_DIR.parent
TEMPLATE_FILE = ROOT / "assets" / "error.png"
SERVER_PAGE_FILE = ROOT / "assets" / "server.png"
CHANNEL_PAGE_FILE = ROOT / "assets" / "select_channel.png"
CHAR_TEMPLATE_FILE = ROOT / "assets" / "select_char.png"
# 从 1366x768 截图里截取弹窗本体，避免整屏背景变化影响匹配。
DIALOG_BOX = (520, 255, 860, 460)
# “确定”按钮中心相对弹窗模板的位置。
CONFIRM_REL = (170.0, 166.0)
MATCH_DIFF_THRESH = 0.025
SCALES = (0.90, 0.95, 1.00, 1.05, 1.10)
DIALOG_CENTER = (0.505, 0.465)
DIALOG_CENTER_TOL = (0.12, 0.15)
# 两个页面都用左上角“选择频道”标签做稳定锚点；频道弹窗单独用内部木牌识别。
SERVER_HEADER_BOX = (4, 36, 152, 92)
CHANNEL_PANEL_BOX = (470, 306, 922, 558)
CHANNEL_BEIGE_BOX = (500, 360, 850, 540)
TEMPLATE_FRAME_SIZE = (1366, 768)
PAGE_SCALES = (0.90, 0.95, 1.00, 1.05, 1.10)
HEADER_MATCH_DIFF_THRESH = 0.05
CHANNEL_MATCH_DIFF_THRESH = 0.025
CHANNEL_BEIGE_MIN_RATIO = 0.50
CHANNEL_BEIGE_LOW = (5, 25, 150)
CHANNEL_BEIGE_HIGH = (40, 110, 255)
CHECK_INTERVAL_S = 30.0
FOCUS_COOLDOWN_S = 2.0
NORMAL_POLL_S = 0.25
FLOW_POLL_S = 1.0
RETRY_POLL_S = 0.25
# 任一步骤失败后等 10 秒，再把流程清空从头识别，失败可无限重试。
FAILURE_RETRY_S = 10.0
# 正常时只读血条状态；曾识别到 HP、运行中再连续缺失这么久才进入异常模式。
HP_LOST_ENTER_ABNORMAL_S = 10.0
HP_STATE_FRESH_S = 2.0
CLICK_COOLDOWN_S = FAILURE_RETRY_S
CONFIRM_VERIFY_TIMEOUT_S = 8.0
CONNECT_VERIFY_TIMEOUT_S = 8.0
VERIFY_POLL_S = 0.15

STEP_DEFS = (
    ("error_dialog", "服务器错误"),
    ("account_login", "账号登录"),
    ("server_select", "选择服务器"),
    ("channel_select", "选择频道"),
    ("start_game", "开始游戏"),
)
SERVER_NAMES = ("蓝蜗牛", "蘑菇仔", "绿水晶", "漂漂猪", "小白兔", "红螃蟹")
DEFAULT_SERVER = SERVER_NAMES[0]
# 从 1366x768 的服务器选择页量出的按钮中心，按比例换算到当前画面。
SERVER_POINTS = {
    "蓝蜗牛": (496 / 1366.0, 168 / 768.0),
    "蘑菇仔": (615 / 1366.0, 168 / 768.0),
    "绿水晶": (735 / 1366.0, 168 / 768.0),
    "漂漂猪": (855 / 1366.0, 168 / 768.0),
    "小白兔": (975 / 1366.0, 168 / 768.0),
    "红螃蟹": (496 / 1366.0, 192 / 768.0),
}
SERVER_CLICK_COOLDOWN_S = 10.0
SERVER_VERIFY_TIMEOUT_S = 8.0
CHANNEL_NUMBERS = tuple(range(1, 21))
DEFAULT_CHANNEL = 1
ACCOUNT_NUMBERS = tuple(range(1, 6))
DEFAULT_ACCOUNT = 1
CHANNEL_COLUMNS = (555.0, 648.0, 741.0, 834.0)
CHANNEL_ROWS = (380.0, 411.0, 442.0, 473.0, 504.0)
CHANNEL_POINTS = {
    number: (CHANNEL_COLUMNS[(number - 1) % 4] / 1366.0,
             CHANNEL_ROWS[(number - 1) // 4] / 768.0)
    for number in CHANNEL_NUMBERS
}
CHANNEL_CONFIRM_POINT = (831.0 / 1366.0, 338.0 / 768.0)
CHANNEL_CLICK_COOLDOWN_S = 10.0
CHANNEL_VERIFY_TIMEOUT_S = 8.0
CHANNEL_CONFIRM_DELAY_S = 0.25
CHAR_MATCH_DIFF_THRESH = 0.08
CHAR_HEADER_BOX = (0, 30, 150, 92)
CHAR_SIGN_BOX = (950, 250, 1080, 410)
CHAR_ANCHORS = (
    (CHAR_HEADER_BOX,
     ((CHAR_HEADER_BOX[0] + CHAR_HEADER_BOX[2]) / 2.0 / 1366.0,
      (CHAR_HEADER_BOX[1] + CHAR_HEADER_BOX[3]) / 2.0 / 768.0)),
    (CHAR_SIGN_BOX,
     ((CHAR_SIGN_BOX[0] + CHAR_SIGN_BOX[2]) / 2.0 / 1366.0,
      (CHAR_SIGN_BOX[1] + CHAR_SIGN_BOX[3]) / 2.0 / 768.0)),
)
CHAR_ANCHOR_TOL = (0.08, 0.12)
START_GAME_POINT = (1015.0 / 1366.0, 282.0 / 768.0)
START_GAME_CLICK_COOLDOWN_S = 10.0
START_GAME_VERIFY_TIMEOUT_S = 8.0
LOGIN_STEP_KEYS = ("account_login",)
STEP_PREVIOUS = {
    "account_login": "error_dialog",
    "server_select": "account_login",
    "channel_select": "server_select",
    "start_game": "channel_select",
}


def _new_steps():
    return [
        {"key": key, "label": label, "state": "pending",
         "detail": "", "at": None}
        for key, label in STEP_DEFS
    ]


def _load_saved_server():
    try:
        from bot import config
        value = config.load_cfg().get("reconnect_server", DEFAULT_SERVER)
    except Exception:  # noqa: BLE001 配置损坏时仍用默认服务器
        return DEFAULT_SERVER
    return value if value in SERVER_NAMES else DEFAULT_SERVER


def _load_saved_channel():
    try:
        from bot import config
        value = int(config.load_cfg().get("reconnect_channel", DEFAULT_CHANNEL))
    except Exception:  # noqa: BLE001 配置损坏时仍用默认频道
        return DEFAULT_CHANNEL
    return min(20, max(1, value))


def _load_saved_account():
    try:
        from bot import config
        value = int(config.load_cfg().get("reconnect_account", DEFAULT_ACCOUNT))
    except Exception:  # noqa: BLE001 配置损坏时仍用列表第一个账号
        return DEFAULT_ACCOUNT
    return min(ACCOUNT_NUMBERS[-1], max(ACCOUNT_NUMBERS[0], value))


_lock = threading.RLock()
_state = {
    "enabled": False,
    "server": _load_saved_server(),
    "server_clicks": 0,
    "last_server_click": None,
    "channel": _load_saved_channel(),
    "account": _load_saved_account(),
    "account_clicks": 0,
    "last_account_click": None,
    "channel_clicks": 0,
    "last_channel_click": None,
    "channel_confirm_clicks": 0,
    "last_channel_confirm_click": None,
    "start_clicks": 0,
    "last_start_click": None,
    "last_score": 0.0,
    "last_box": None,
    "clicks": 0,
    "last_click": None,
    "error": "",
    "flow_active": False,
    "flow_started_at": None,
    "flow_finished_at": None,
    "abnormal": False,
    "hp_missing_since": None,
    "retry_at": None,
    "retry_count": 0,
    "focus_ok": False,
    "focus_msg": "",
    "last_focus": None,
    "steps": _new_steps(),
}
_worker = Worker("reconnect")
_template = None
_page_templates = None
_char_template = None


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
    if not isinstance(frame, np.ndarray) or min(frame.shape[:2]) < 64:
        return None
    template = _load_template()
    gray = _gray_frame(frame)
    if gray is None:
        return None
    best = None
    for scale in SCALES:
        tw = max(1, int(round(template.shape[1] * scale)))
        th = max(1, int(round(template.shape[0] * scale)))
        if tw > gray.shape[1] or th > gray.shape[0]:
            continue
        tpl = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
        result = cv2.matchTemplate(gray, tpl, cv2.TM_SQDIFF_NORMED)
        xs = np.arange(result.shape[1], dtype=np.float64) + tw / 2.0
        ys = np.arange(result.shape[0], dtype=np.float64) + th / 2.0
        in_center = (
            (np.abs(xs / gray.shape[1] - DIALOG_CENTER[0])
             <= DIALOG_CENTER_TOL[0])[None, :]
            & (np.abs(ys / gray.shape[0] - DIALOG_CENTER[1])
               <= DIALOG_CENTER_TOL[1])[:, None]
        )
        candidates = np.where(in_center, result, np.inf)
        diff, _, loc, _ = cv2.minMaxLoc(candidates)
        if not math.isfinite(diff):
            continue
        if best is None or diff < best[0]:
            best = (float(diff), int(loc[0]), int(loc[1]), tw, th, scale)
    if best is None or best[0] > MATCH_DIFF_THRESH:
        return None
    diff, x, y, tw, th, scale = best
    score = 1.0 - max(0.0, min(1.0, diff))
    return score, x, y, tw, th, scale


def _gray_frame(frame):
    if not isinstance(frame, np.ndarray) or min(frame.shape[:2]) < 64:
        return None
    image = frame[:, :, :3] if frame.ndim == 3 and frame.shape[2] >= 3 else frame
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _load_page_templates():
    global _page_templates
    if _page_templates is None:
        server = cv2.imread(str(SERVER_PAGE_FILE), cv2.IMREAD_COLOR)
        channel = cv2.imread(str(CHANNEL_PAGE_FILE), cv2.IMREAD_COLOR)
        if server is None or channel is None:
            raise RuntimeError(
                f"重连页面模板不存在: {SERVER_PAGE_FILE} / {CHANNEL_PAGE_FILE}")
        x1, y1, x2, y2 = SERVER_HEADER_BOX
        header = cv2.cvtColor(server[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        x1, y1, x2, y2 = CHANNEL_PANEL_BOX
        panel = cv2.cvtColor(channel[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        _page_templates = (header, panel)
    return _page_templates


def _match_template(frame, template, threshold):
    gray = _gray_frame(frame)
    if gray is None:
        return None
    best = None
    for scale in PAGE_SCALES:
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
    if best is None or best[0] > threshold:
        return None
    diff, x, y, tw, th, scale = best
    return 1.0 - diff, x, y, tw, th, scale


def _load_char_template():
    global _char_template
    if _char_template is None:
        raw = cv2.imread(str(CHAR_TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.shape[2] < 4:
            raise RuntimeError(f"角色选择模板不可用: {CHAR_TEMPLATE_FILE}")
        templates = []
        for box, _center in CHAR_ANCHORS:
            x1, y1, x2, y2 = box
            crop = raw[y1:y2, x1:x2]
            if crop.shape[2] < 3 or not np.any(crop[:, :, 3] > 0):
                raise RuntimeError(f"角色选择模板挖空区域异常: {CHAR_TEMPLATE_FILE}")
            templates.append(cv2.cvtColor(crop[:, :, :3], cv2.COLOR_BGR2GRAY))
        _char_template = tuple(templates)
    return _char_template


def _match_template_roi(frame, template, threshold, center):
    gray = _gray_frame(frame)
    if gray is None:
        return None
    height, width = gray.shape
    x1 = max(0, int(round((center[0] - CHAR_ANCHOR_TOL[0]) * width)))
    x2 = min(width, int(round((center[0] + CHAR_ANCHOR_TOL[0]) * width)))
    y1 = max(0, int(round((center[1] - CHAR_ANCHOR_TOL[1]) * height)))
    y2 = min(height, int(round((center[1] + CHAR_ANCHOR_TOL[1]) * height)))
    roi = gray[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    best = None
    for scale in SCALES:
        tw = max(1, int(round(template.shape[1] * scale)))
        th = max(1, int(round(template.shape[0] * scale)))
        if tw > roi.shape[1] or th > roi.shape[0]:
            continue
        tpl = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
        result = cv2.matchTemplate(roi, tpl, cv2.TM_SQDIFF_NORMED)
        finite = np.where(np.isfinite(result), result, np.inf)
        diff, _, loc, _ = cv2.minMaxLoc(finite)
        if not math.isfinite(diff):
            continue
        if best is None or diff < best[0]:
            best = (float(diff), int(loc[0]) + x1, int(loc[1]) + y1,
                    tw, th, scale)
    if best is None or best[0] > threshold:
        return None
    diff, x, y, tw, th, scale = best
    return 1.0 - diff, x, y, tw, th, scale


def match_char_page(frame):
    """识别角色选择页；角色、姓名、属性和世界频道文字都已挖空。"""
    templates = _load_char_template()
    matches = []
    for template, (_box, center) in zip(templates, CHAR_ANCHORS):
        found = _match_template_roi(
            frame, template, CHAR_MATCH_DIFF_THRESH, center)
        if found is None:
            return None
        matches.append(found)
    return max(matches, key=lambda item: item[0])


def match_login_header(frame):
    """服务器选择和频道选择共用的左上角“选择频道”标签。"""
    header, _panel = _load_page_templates()
    return _match_template(frame, header, HEADER_MATCH_DIFF_THRESH)


def match_channel_page(frame):
    """识别选择频道时弹出的世界/频道木牌。"""
    gray = _gray_frame(frame)
    if gray is None or match_login_header(frame) is None:
        return None
    # 木牌标题、服务器名和频道人数会变，但中间一大片羊皮纸底色是固定的。
    height, width = gray.shape
    x1, y1, x2, y2 = CHANNEL_BEIGE_BOX
    sx = width / TEMPLATE_FRAME_SIZE[0]
    sy = height / TEMPLATE_FRAME_SIZE[1]
    box = (int(round(x1 * sx)), int(round(y1 * sy)),
           int(round(x2 * sx)), int(round(y2 * sy)))
    image = frame[:, :, :3] if frame.ndim == 3 else cv2.cvtColor(
        frame, cv2.COLOR_GRAY2BGR)
    roi = image[box[1]:box[3], box[0]:box[2]]
    if roi.size:
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        beige = cv2.inRange(
            hsv, np.array(CHANNEL_BEIGE_LOW, dtype=np.uint8),
            np.array(CHANNEL_BEIGE_HIGH, dtype=np.uint8))
        ratio = float((beige > 0).mean())
        if ratio >= CHANNEL_BEIGE_MIN_RATIO:
            return ratio, box[0], box[1], box[2] - box[0], box[3] - box[1], 1.0
    _header, panel = _load_page_templates()
    return _match_template(frame, panel, CHANNEL_MATCH_DIFF_THRESH)


def match_server_page(frame):
    """识别选择服务器页面；频道弹窗出现后不算这一页。"""
    if match_channel_page(frame) is not None:
        return None
    return match_login_header(frame)


def is_game_frame(frame):
    """已知登录前置页面全部消失时，才认为已经进入游戏。"""
    return (match_disconnect(frame) is None
            and match_login_header(frame) is None
            and match_channel_page(frame) is None
            and match_char_page(frame) is None
            and not login_overlay.is_login_background(frame))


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


def _click_server(frame, name):
    """按截图量出的服务器按钮比例点击；name 已由配置校验过。"""
    nx, ny = SERVER_POINTS[name]
    cx = nx * frame.shape[1]
    cy = ny * frame.shape[0]
    point = _screen_point(frame, cx, cy)
    if point is None:
        raise RuntimeError("无法把服务器按钮映射到屏幕坐标")
    route = partyinvite.click_point(
        point, "reconnect-server", frame_point=(cx, cy), frame=frame)
    with _lock:
        _state["server_clicks"] += 1
        _state["last_server_click"] = time.time()
    print(f"[reconnect] 选择服务器 {name} ({point[0]}, {point[1]}) / {route}",
          flush=True)
    return route


def _click_channel(frame, number):
    """按频道面板的 4 列 × 5 行坐标点击 1~20 中的一个频道。"""
    if number not in CHANNEL_POINTS:
        raise ValueError(f"频道必须在 1~20 之间: {number}")
    nx, ny = CHANNEL_POINTS[number]
    cx = nx * frame.shape[1]
    cy = ny * frame.shape[0]
    point = _screen_point(frame, cx, cy)
    if point is None:
        raise RuntimeError("无法把频道按钮映射到屏幕坐标")
    route = partyinvite.click_point(
        point, "reconnect-channel", frame_point=(cx, cy), frame=frame)
    with _lock:
        _state["channel_clicks"] += 1
        _state["last_channel_click"] = time.time()
    print(f"[reconnect] 选择频道 {number} ({point[0]}, {point[1]}) / {route}",
          flush=True)
    return route


def _click_channel_confirm(frame):
    """点击频道面板右上角“到选择的世界去”。"""
    nx, ny = CHANNEL_CONFIRM_POINT
    cx = nx * frame.shape[1]
    cy = ny * frame.shape[0]
    point = _screen_point(frame, cx, cy)
    if point is None:
        raise RuntimeError("无法把“到选择的世界去”按钮映射到屏幕坐标")
    route = partyinvite.click_point(
        point, "reconnect-channel-confirm",
        frame_point=(cx, cy), frame=frame)
    with _lock:
        _state["channel_confirm_clicks"] += 1
        _state["last_channel_confirm_click"] = time.time()
    print(f"[reconnect] 点击“到选择的世界去” ({point[0]}, {point[1]}) / {route}",
          flush=True)
    return route


def _click_start_game(frame):
    """角色选择页固定在右侧木牌“开始游戏”，直接按比例坐标点击。"""
    nx, ny = START_GAME_POINT
    cx = nx * frame.shape[1]
    cy = ny * frame.shape[0]
    point = _screen_point(frame, cx, cy)
    if point is None:
        raise RuntimeError("无法把“开始游戏”按钮映射到屏幕坐标")
    route = partyinvite.click_point(
        point, "reconnect-start-game", frame_point=(cx, cy), frame=frame)
    with _lock:
        _state["start_clicks"] += 1
        _state["last_start_click"] = time.time()
    print(f"[reconnect] 点击“开始游戏” ({point[0]}, {point[1]}) / {route}",
          flush=True)
    return route


def _set_step_locked(key, state, detail=""):
    steps = []
    found = False
    now = time.time()
    for step in _state["steps"]:
        if step["key"] == key:
            unchanged = (step["state"] == state and step["detail"] == detail)
            steps.append({
                **step,
                "state": state,
                "detail": detail,
                "at": step.get("at") if unchanged else (
                    None if state == "pending" else now),
            })
            found = True
        else:
            steps.append(dict(step))
    _state["steps"] = steps
    if state == "failed" and _state.get("retry_at") is None:
        _state["retry_at"] = time.time() + FAILURE_RETRY_S
        _state["retry_count"] = int(_state.get("retry_count") or 0) + 1
    return found


def _set_step(key, state, detail=""):
    with _lock:
        return _set_step_locked(key, state, detail)


def _begin_flow(score, box):
    with _lock:
        _state["steps"] = _new_steps()
        _state["flow_active"] = True
        _state["flow_started_at"] = time.time()
        _state["flow_finished_at"] = None
        _state["retry_at"] = None
        _state["error"] = ""
        _set_step_locked(
            "error_dialog", "running",
            f"已识别服务器错误弹窗 score={score:.3f} box={list(box)}")


def report_step(key, state, detail=""):
    """由登录流程回传步骤状态；只在断线重连流程激活时更新。"""
    with _lock:
        if not _state.get("enabled") or not _state.get("flow_active"):
            return False
        if _retry_pending_locked():
            return False
        previous = STEP_PREVIOUS.get(key)
        if previous is not None:
            done = next((s for s in _state["steps"]
                         if s["key"] == previous and s["state"] == "success"),
                        None)
            if done is None:
                return False
        if state == "success":
            _state["error"] = ""
        return _set_step_locked(key, state, detail)


def report_login_error(message):
    """把登录阶段异常记到当前尚未成功的第一个登录步骤上。"""
    with _lock:
        if not _state.get("enabled") or not _state.get("flow_active"):
            return False
        if _retry_pending_locked():
            return False
        _state["error"] = message
        for key in LOGIN_STEP_KEYS:
            step = next((s for s in _state["steps"] if s["key"] == key), None)
            if step is not None and step["state"] in ("running", "pending"):
                return _set_step_locked(key, "failed", message)
        return False


def finish_flow():
    with _lock:
        _state["flow_active"] = False
        _state["flow_finished_at"] = time.time()


def _verify_error_to_login(timeout=CONFIRM_VERIFY_TIMEOUT_S):
    """确认弹窗消失且账号登录窗口出现，才算第一步成功。"""
    deadline = time.monotonic() + timeout
    while True:
        frame = screen.grabber.snapshot()
        match = match_disconnect(frame)
        background = login_overlay.is_login_background(frame)
        hwnd = login_overlay.login_hwnd() if background else 0
        if match is None and background and hwnd:
            return True, "服务器错误弹窗已消失，账号登录界面已出现"
        if time.monotonic() >= deadline:
            if match is not None:
                return False, f"点击后服务器错误弹窗仍在 (score={match[0]:.3f})"
            if not background:
                return False, "弹窗已消失，但没有出现账号登录界面"
            return False, "账号登录背景已出现，但登录窗口还没有出现"
        time.sleep(VERIFY_POLL_S)


def _verify_server_to_channel(timeout=SERVER_VERIFY_TIMEOUT_S):
    """确认服务器列表页消失且频道选择弹窗出现，才算第三步成功。"""
    deadline = time.monotonic() + timeout
    while True:
        frame = screen.grabber.snapshot()
        channel = match_channel_page(frame)
        server = match_server_page(frame)
        if channel is not None and server is None:
            return True, "服务器列表页已消失，频道选择界面已出现"
        if time.monotonic() >= deadline:
            if channel is not None:
                return False, "频道选择界面已出现，但服务器列表页仍在"
            return False, "点击后未出现频道选择界面"
        time.sleep(VERIFY_POLL_S)


def _verify_channel_to_char(timeout=CHANNEL_VERIFY_TIMEOUT_S):
    """确认频道面板消失且角色选择页出现，才算第四步成功。"""
    deadline = time.monotonic() + timeout
    while True:
        frame = screen.grabber.snapshot()
        if (match_channel_page(frame) is None
                and match_char_page(frame) is not None):
            return True, "频道选择页已消失，角色选择页已出现"
        if time.monotonic() >= deadline:
            if match_channel_page(frame) is not None:
                return False, "点击后频道选择面板仍在"
            if match_char_page(frame) is None:
                return False, "频道选择面板已消失，但没有出现角色选择页"
            return False, "频道选择面板和角色选择页仍未正确切换"
        time.sleep(VERIFY_POLL_S)


def _verify_char_to_game(timeout=START_GAME_VERIFY_TIMEOUT_S):
    """确认血条重新被识别到，才算第五步成功并真正进入游戏。"""
    deadline = time.monotonic() + timeout
    while True:
        if _hp_valid():
            return True, "血条已重新识别，已进入游戏"
        if time.monotonic() >= deadline:
            return False, "点击后仍未重新识别到血条"
        time.sleep(VERIFY_POLL_S)


def _mark_step_running(key, detail):
    """只有仍可执行时才把步骤显示成进行中，失败状态留给人工处理。"""
    with _lock:
        step = next((s for s in _state["steps"] if s["key"] == key), None)
        if step is not None and step["state"] in ("pending", "running"):
            _set_step_locked(key, "running", detail)
        _state["flow_active"] = True


def _mark_step_success(key, detail):
    with _lock:
        step = next((s for s in _state["steps"] if s["key"] == key), None)
        if step is not None and step["state"] != "success":
            _set_step_locked(key, "success", detail)
        _state["flow_active"] = True


def _track_pages(frame, dialog_match=None):
    """五步各自按当前画面识别，看到哪一页就处理哪一步。"""
    with _lock:
        if not _state["enabled"] or _retry_pending_locked():
            return
        states = {s["key"]: s["state"] for s in _state["steps"]}
        selected_server = _state["server"]
        last_server_click = _state["last_server_click"]
        selected_channel = _state["channel"]
        last_channel_click = _state["last_channel_click"]
        last_start_click = _state["last_start_click"]
    channel_match = match_channel_page(frame)
    char_match = None if channel_match is not None else match_char_page(frame)
    server_match = (
        None if channel_match is not None or char_match is not None
        else match_server_page(frame))
    login_background = login_overlay.is_login_background(frame)
    login_hwnd = login_overlay.login_hwnd() if login_background else 0
    dialog = dialog_match if dialog_match is not None else match_disconnect(frame)

    if channel_match is not None:
        _mark_step_success("error_dialog",
                           "服务器错误弹窗已消失，账号登录界面已出现")
        _mark_step_success("account_login",
                           "账号登录界面已消失，已进入服务器选择阶段")
        _mark_step_success("server_select",
                           "服务器列表已消失，已进入选择频道页面")
        if states.get("channel_select") in ("success", "failed"):
            return
        if (last_channel_click
                and time.time() - last_channel_click < CHANNEL_CLICK_COOLDOWN_S):
            _mark_step_running(
                "channel_select",
                f"已识别频道选择页，等待重试频道 {selected_channel}")
            return
        if not _focus_before_click("channel_select"):
            return
        if partyinvite._uipi_would_block_click():
            message = partyinvite._uipi_error_message()
            _set_step("channel_select", "failed", message)
            with _lock:
                _state["error"] = message
            return
        _mark_step_running(
            "channel_select",
            f"已识别频道选择页，正在选择频道 {selected_channel}")
        try:
            channel_route = _click_channel(frame, selected_channel)
            time.sleep(CHANNEL_CONFIRM_DELAY_S)
            confirm_route = _click_channel_confirm(frame)
        except Exception as e:  # noqa: BLE001
            message = f"{type(e).__name__}: {e}"
            _set_step("channel_select", "failed", message)
            with _lock:
                _state["error"] = message
            return
        _mark_step_running(
            "channel_select",
            f"已点击频道 {selected_channel} / {channel_route}，"
            f"并点击“到选择的世界去” / {confirm_route}；等待进入游戏")
        ok, detail = _verify_channel_to_char()
        if ok:
            _mark_step_success("channel_select", detail)
            _mark_step_running("start_game", "已进入角色选择页，等待点击“开始游戏”")
        else:
            _set_step("channel_select", "failed", detail)
            with _lock:
                _state["error"] = detail
        return

    if char_match is not None:
        _mark_step_success("error_dialog",
                           "服务器错误弹窗已消失，账号登录界面已出现")
        _mark_step_success("account_login",
                           "账号登录界面已消失，已进入服务器选择阶段")
        _mark_step_success("server_select",
                           "服务器列表已消失，已进入选择频道页面")
        _mark_step_success("channel_select",
                           "频道选择页已消失，角色选择页已出现")
        if states.get("start_game") in ("success", "failed"):
            return
        if (last_start_click
                and time.time() - last_start_click < START_GAME_CLICK_COOLDOWN_S):
            _mark_step_running("start_game",
                               "已识别角色选择页，等待重试“开始游戏”")
            return
        if not _focus_before_click("start_game"):
            return
        if partyinvite._uipi_would_block_click():
            message = partyinvite._uipi_error_message()
            _set_step("start_game", "failed", message)
            with _lock:
                _state["error"] = message
            return
        _mark_step_running("start_game",
                           "已识别角色选择页，正在点击“开始游戏”")
        try:
            route = _click_start_game(frame)
        except Exception as e:  # noqa: BLE001
            message = f"{type(e).__name__}: {e}"
            _set_step("start_game", "failed", message)
            with _lock:
                _state["error"] = message
            return
        _mark_step_running(
            "start_game",
            f"已点击“开始游戏” / {route}；等待进入游戏")
        ok, detail = _verify_char_to_game()
        if ok:
            _mark_step_success("start_game", detail)
            finish_flow()
        else:
            _set_step("start_game", "failed", detail)
            with _lock:
                _state["error"] = detail
        return

    if server_match is not None:
        _mark_step_success("error_dialog",
                           "服务器错误弹窗已消失，账号登录界面已出现")
        _mark_step_success("account_login",
                           "账号登录界面已消失，已进入服务器选择页面")
        if states.get("server_select") in ("success", "failed"):
            return
        if (last_server_click
                and time.time() - last_server_click < SERVER_CLICK_COOLDOWN_S):
            _mark_step_running(
                "server_select", f"已识别服务器页，等待重试 {selected_server}")
            return
        if not _focus_before_click("server_select"):
            return
        if partyinvite._uipi_would_block_click():
            message = partyinvite._uipi_error_message()
            _set_step("server_select", "failed", message)
            with _lock:
                _state["error"] = message
            return
        _mark_step_running(
            "server_select", f"已识别服务器页，正在选择 {selected_server}")
        try:
            route = _click_server(frame, selected_server)
        except Exception as e:  # noqa: BLE001
            message = f"{type(e).__name__}: {e}"
            _set_step("server_select", "failed", message)
            with _lock:
                _state["error"] = message
            return
        _mark_step_running(
            "server_select",
            f"已点击 {selected_server} / {route}；等待频道选择界面")
        ok, detail = _verify_server_to_channel()
        if ok:
            _mark_step_success("server_select", detail)
            _mark_step_running("channel_select", "等待选择频道并进入游戏")
        else:
            _set_step("server_select", "failed", detail)
            with _lock:
                _state["error"] = detail
        return

    if login_background and login_hwnd:
        _mark_step_success("error_dialog",
                           "服务器错误弹窗已消失，账号登录界面已出现")
        _mark_step_running("account_login",
                           "已识别账号登录界面，等待点击“连接”")
        return

    if dialog is not None:
        _mark_step_running("error_dialog", "已识别服务器错误弹窗")
        return

    if (states.get("channel_select") == "success"
            and states.get("start_game") == "running"
            and _hp_valid()):
        _mark_step_success("start_game",
                           "血条已重新识别，已进入游戏")
        finish_flow()


def status():
    with _lock:
        data = dict(_state)
        data["steps"] = [dict(step) for step in _state["steps"]]
    now = time.time()
    retry_at = data.get("retry_at")
    data["retrying"] = bool(retry_at)
    data["retry_in_s"] = (round(max(0.0, retry_at - now), 1)
                          if retry_at else 0.0)
    data["abnormal"] = bool(data.get("abnormal"))
    data["hp_valid"] = _hp_valid()
    data["hp_active"] = statusbars.hp_active()
    missing_since = data.get("hp_missing_since")
    monotonic_now = time.monotonic()
    if missing_since is None or data["abnormal"]:
        data["hp_missing_for_s"] = 0.0
        data["hp_abnormal_in_s"] = 0.0
    else:
        elapsed = max(0.0, monotonic_now - float(missing_since))
        data["hp_missing_for_s"] = round(elapsed, 1)
        data["hp_abnormal_in_s"] = round(
            max(0.0, HP_LOST_ENTER_ABNORMAL_S - elapsed), 1)
    data["abnormal_threshold_s"] = HP_LOST_ENTER_ABNORMAL_S
    data["bot_on"] = _bot_on()
    data["active"] = True
    data["input"] = partyinvite.input_route()
    return data


def set_enabled(enabled):
    return configure(enabled=enabled)


def is_enabled():
    with _lock:
        return bool(_state["enabled"])


def is_abnormal():
    with _lock:
        return bool(_state.get("abnormal"))


def is_retrying():
    with _lock:
        return _retry_pending_locked()


def _retry_pending_locked():
    retry_at = _state.get("retry_at")
    # 到点后由 _check_retry 统一清空并重开流程，避免其他线程抢先改旧步骤。
    return bool(retry_at)


def _restart_flow_locked():
    """失败等待结束：清空五步进度，从第一页重新识别。"""
    _state["steps"] = _new_steps()
    _state["flow_active"] = False
    _state["flow_started_at"] = None
    _state["flow_finished_at"] = None
    _state["retry_at"] = None
    _state["error"] = ""
    _state["last_score"] = 0.0
    _state["last_box"] = None
    _state["last_focus"] = None
    _state["focus_ok"] = False
    _state["focus_msg"] = ""


def _check_retry():
    """返回 wait / restarted / none，供主循环决定等待或重新开始。"""
    with _lock:
        retry_at = _state.get("retry_at")
        if not retry_at:
            return "none"
        if time.time() < retry_at:
            return "wait"
        _restart_flow_locked()
        count = int(_state.get("retry_count") or 0)
    print(f"[reconnect] 流程失败等待结束，开始第 {count} 次从头重试",
          flush=True)
    return "restarted"


def _set_hp_missing_since(stamp):
    """把血条缺失起点公开给状态接口，供 WebUI 显示倒计时。"""
    with _lock:
        _state["hp_missing_since"] = stamp


def selected_account():
    """断线重连登录时使用的账号序号，从账号列表顶部算起。"""
    with _lock:
        return int(_state.get("account") or DEFAULT_ACCOUNT)


def configure(enabled=None, server=None, channel=None, account=None):
    """更新断线重连开关、服务器、频道和登录账号；选择写入 botconf 持久化。"""
    if server is not None and server not in SERVER_NAMES:
        raise ValueError("服务器必须是 " + "、".join(SERVER_NAMES))
    if channel is not None:
        if isinstance(channel, bool):
            raise ValueError("频道必须是 1~20 的整数")
        try:
            channel = int(channel)
        except (TypeError, ValueError):
            raise ValueError("频道必须是 1~20 的整数") from None
        if channel not in CHANNEL_POINTS:
            raise ValueError("频道必须是 1~20 的整数")
    if account is not None:
        if isinstance(account, bool):
            raise ValueError("登录账号序号必须是 1~5 的整数")
        try:
            account = int(account)
        except (TypeError, ValueError):
            raise ValueError("登录账号序号必须是 1~5 的整数") from None
        if account not in ACCOUNT_NUMBERS:
            raise ValueError("登录账号序号必须是 1~5 的整数")
    with _lock:
        if enabled is not None:
            _state["enabled"] = bool(enabled)
            if not _state["enabled"]:
                _state["abnormal"] = False
                _state["hp_missing_since"] = None
                _state["flow_active"] = False
                _state["retry_at"] = None
                _state["retry_count"] = 0
                _state["steps"] = _new_steps()
                _state["flow_started_at"] = None
                _state["flow_finished_at"] = None
        if server is not None:
            _state["server"] = server
        if channel is not None:
            _state["channel"] = channel
        if account is not None:
            _state["account"] = account
        _state["error"] = ""
    updates = {}
    if server is not None:
        updates["reconnect_server"] = server
    if channel is not None:
        updates["reconnect_channel"] = channel
    if account is not None:
        updates["reconnect_account"] = account
    if updates:
        try:
            from bot import config
            cfg = config.load_cfg()
            cfg.update(updates)
            config.save_cfg(cfg)
        except Exception as e:  # noqa: BLE001
            with _lock:
                _state["error"] = f"重连设置保存失败: {type(e).__name__}: {e}"
    return status()


def set_server(server):
    return configure(server=server)


def set_channel(channel):
    return configure(channel=channel)


def set_account(account):
    return configure(account=account)


def _lie_running():
    try:
        from runtime import lie
        return bool(lie._state.get("running"))
    except Exception:  # noqa: BLE001
        return False


def _desktop_busy():
    """锁屏/桌面预览时没有游戏画面，所有断线判断都必须暂停。"""
    return bool(getattr(screen.grabber, "desktop_mode", False))


def _focus_game_for_flow(force=False):
    """重连前像挂机一样把游戏窗口拉到前台，失败也要记在步骤里。"""
    now = time.time()
    with _lock:
        last = _state.get("last_focus")
        if (not force and last is not None
                and now - float(last) < FOCUS_COOLDOWN_S):
            return bool(_state.get("focus_ok")), str(_state.get("focus_msg") or "")
        _state["last_focus"] = now
    ok, msg = window.bring_to_front()
    with _lock:
        _state["focus_ok"] = bool(ok)
        _state["focus_msg"] = str(msg or "")
        if not ok:
            _state["error"] = f"游戏窗口前置失败: {msg}"
        elif str(_state.get("error") or "").startswith("游戏窗口前置失败:"):
            _state["error"] = ""
    return bool(ok), str(msg or "")


def _focus_before_click(step_key):
    """每次点击前确认游戏在前台；失败直接写入该步骤，不盲点。"""
    ok, msg = _focus_game_for_flow()
    if not ok:
        message = f"游戏窗口前置失败: {msg}"
        _set_step(step_key, "failed", message)
        with _lock:
            _state["error"] = message
    return ok


def _hp_valid():
    """血条线程最近一次测量是否仍有效（过期的旧值不算数）。"""
    try:
        with statusbars.bar_lock:
            valid = bool(statusbars.bar_state.get("valid", {}).get("hp"))
            value = statusbars.bar_state.get("values", {}).get("hp")
            updated = float(statusbars.bar_state.get("updated") or 0.0)
    except Exception:  # noqa: BLE001
        return False
    if not valid or value is None or updated <= 0.0:
        return False
    return time.time() - updated <= HP_STATE_FRESH_S


def _enter_abnormal(initial_missing=False):
    """开始抓帧检查登录相关页面；启动时从未见过血条则无需等待。"""
    with _lock:
        if _state.get("abnormal"):
            return
        _state["abnormal"] = True
        _state["hp_missing_since"] = None
        _state["steps"] = _new_steps()
        _state["flow_active"] = False
        _state["flow_started_at"] = None
        _state["flow_finished_at"] = None
        _state["error"] = ""
        _state["retry_at"] = None
        _state["retry_count"] = 0
        _state["last_score"] = 0.0
        _state["last_box"] = None
        _state["last_focus"] = None
        _state["focus_ok"] = False
        _state["focus_msg"] = ""
    if initial_missing:
        print("[reconnect] 启动后未识别到血条，直接进入异常检测模式", flush=True)
    else:
        print(f"[reconnect] 血条连续 {HP_LOST_ENTER_ABNORMAL_S:g} 秒未识别，"
              f"进入异常检测模式", flush=True)


def _leave_abnormal():
    """HP 重新识别到：这是已回到游戏的最终证据，收尾并退出异常模式。"""
    with _lock:
        _state["abnormal"] = False
        _state["hp_missing_since"] = None
        _state["retry_at"] = None
        _state["retry_count"] = 0
        active = bool(_state.get("flow_active"))
        progressed = any(step["state"] != "pending"
                         for step in _state["steps"])
        if active or progressed:
            now = time.time()
            for step in _state["steps"]:
                if step["state"] != "success":
                    step["state"] = "success"
                    step["detail"] = "血条已重新识别，已进入游戏"
                    step["at"] = now
            _state["flow_active"] = False
            _state["flow_finished_at"] = now
            _state["error"] = ""
    print("[reconnect] 血条已重新识别，退出异常检测模式", flush=True)


def _loop():
    next_check = 0.0
    hp_missing_since = None
    # 只有本轮真正读到过血条，后续丢失才属于“运行中掉线”，需要等待阈值。
    hp_seen = False
    while not _worker.stopping.is_set():
        if apppaths.PROFILE_SWITCHING:
            time.sleep(0.05)
            continue
        with _lock:
            enabled = _state["enabled"]
        if (not enabled or _desktop_busy() or not screen.grabber.window_found
                or _lie_running()):
            hp_missing_since = None
            _set_hp_missing_since(None)
            time.sleep(0.15)
            continue

        hp_valid = _hp_valid()
        abnormal = is_abnormal()
        if hp_valid:
            hp_seen = True
        if not abnormal:
            if hp_valid:
                hp_missing_since = None
                _set_hp_missing_since(None)
                time.sleep(NORMAL_POLL_S)
                continue
            if not hp_seen:
                # 启动时就在登录页/选服页：没有“正常游戏后掉线”的阶段，
                # 不等待 10 秒，也不要求挂机先运行。
                hp_missing_since = None
                _enter_abnormal(initial_missing=True)
            elif not _bot_on():
                # 已正常读到过血条；关闭挂机时不把普通画面变化当作断线。
                hp_missing_since = None
                _set_hp_missing_since(None)
                time.sleep(NORMAL_POLL_S)
                continue
            else:
                now = time.monotonic()
                if hp_missing_since is None:
                    hp_missing_since = now
                    _set_hp_missing_since(now)
                if now - hp_missing_since < HP_LOST_ENTER_ABNORMAL_S:
                    time.sleep(NORMAL_POLL_S)
                    continue
                _enter_abnormal()
                hp_missing_since = None
        elif hp_valid:
            _leave_abnormal()
            hp_missing_since = None
            _set_hp_missing_since(None)
            next_check = 0.0
            time.sleep(NORMAL_POLL_S)
            continue

        retry = _check_retry()
        if retry == "wait":
            time.sleep(RETRY_POLL_S)
            continue
        if retry == "restarted":
            next_check = 0.0

        now = time.monotonic()
        if now < next_check:
            time.sleep(0.15)
            continue
        try:
            _focus_game_for_flow()
            frame = screen.grabber.snapshot()
            match = match_disconnect(frame)
            if match is None:
                with _lock:
                    _state["last_score"] = 0.0
                    _state["last_box"] = None
                _track_pages(frame, match)
            else:
                score, x, y, width, height, _scale = match
                last_click = None
                with _lock:
                    _state["last_score"] = round(score, 3)
                    _state["last_box"] = [x, y, width, height]
                    last_click = _state["last_click"]
                    flow_active = _state["flow_active"]
                    first_state = next(
                        (s["state"] for s in _state["steps"]
                         if s["key"] == "error_dialog"), "pending")
                can_retry = (not last_click
                             or time.time() - last_click >= CLICK_COOLDOWN_S)
                should_begin = (
                    not flow_active or first_state in ("success", "pending")
                    or (first_state == "failed" and can_retry))
                if should_begin:
                    _begin_flow(score, (x, y, width, height))
                elif first_state == "failed":
                    next_check = time.monotonic() + FLOW_POLL_S
                    continue
                # 命中断线先停挂机，即使点击被权限拦住也不能继续按键。
                _set_step("error_dialog", "running",
                          "正在停止挂机并点击“确定”")
                stop_ok = False
                try:
                    changed = _stop_bot()
                    if _bot_on():
                        raise RuntimeError("挂机仍处于开启状态")
                    _set_step(
                        "error_dialog", "running",
                        ("已停止挂机并释放按键；正在点击“确定”" if changed
                         else "挂机原本已关闭；正在点击“确定”"))
                    stop_ok = True
                except Exception as e:  # noqa: BLE001
                    message = f"{type(e).__name__}: {e}"
                    _set_step("error_dialog", "failed", message)
                    with _lock:
                        _state["error"] = message
                if (stop_ok and (not last_click
                                 or time.time() - last_click >= CLICK_COOLDOWN_S)):
                    if not _focus_before_click("error_dialog"):
                        pass
                    elif partyinvite._uipi_would_block_click():
                        message = partyinvite._uipi_error_message()
                        _set_step("error_dialog", "failed", message)
                        with _lock:
                            _state["error"] = message
                    else:
                        _set_step("error_dialog", "running",
                                  "已发送点击，等待弹窗关闭且账号登录界面出现")
                        try:
                            route = _click_confirm(frame, match)
                        except Exception as e:  # noqa: BLE001
                            message = f"{type(e).__name__}: {e}"
                            _set_step("error_dialog", "failed", message)
                            with _lock:
                                _state["error"] = message
                        else:
                            _set_step("error_dialog", "running",
                                      f"已点击确定 / {route}；等待账号登录界面")
                            ok, detail = _verify_error_to_login()
                            if ok:
                                _set_step("error_dialog", "success", detail)
                            else:
                                _set_step("error_dialog", "failed", detail)
                                with _lock:
                                    _state["error"] = detail
            next_check = time.monotonic() + FLOW_POLL_S
        except Exception as e:  # noqa: BLE001
            with _lock:
                _state["error"] = f"{type(e).__name__}: {e}"
            next_check = time.monotonic() + CHECK_INTERVAL_S
            time.sleep(0.15)


def start():
    if os.environ.get("TIMESAVER_HEADLESS") == "1":
        return
    _worker.start(_loop)


def stop():
    _worker.stop()
