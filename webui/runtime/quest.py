# -*- coding: utf-8 -*-
"""材料委托流程。

优先直接识别人物脸部；脸部被遮挡时，再用房屋屋顶或右上方稳定建筑区域
换算人物坐标。目标锁定后直接按该坐标移动并点击，不在鼠标移动后重新识别，
避免手形光标遮挡目标。随后按对话框按钮完成物品选择与交换。
"""
from __future__ import annotations

import math
import os
import threading
import time

import cv2
import numpy as np

from capture import screen, window
from infra import paths as apppaths
from runtime import partyinvite


ROOT = apppaths.RES_DIR.parent
FACE_FILE = ROOT / "assets" / "quest_vendor_face.png"
BUILDING_FILE = ROOT / "assets" / "quest_vendor_building.png"
ROOF_TOP_FILE = ROOT / "assets" / "quest_vendor_roof_top.png"
ROOF_EAVE_FILE = ROOT / "assets" / "quest_vendor_roof_eave.png"
UPPER_ANCHOR_FILE = ROOT / "assets" / "quest_vendor_upper_anchor.png"
NEXT_BUTTON_FILE = ROOT / "assets" / "quest_dialog_next.png"
YES_BUTTON_FILE = ROOT / "assets" / "quest_dialog_yes.png"
END_BUTTON_FILE = ROOT / "assets" / "quest_dialog_end.png"
INSUFFICIENT_PREFIX_FILE = ROOT / "assets" / "quest_insufficient_prefix.png"
DONE_SOUND_FILE = ROOT / "assets" / "quest_done.wav"

REFERENCE_WIDTH = 1366.0
BUILDING_THRESHOLD = 0.82
FACE_THRESHOLD = 0.86
ROOF_THRESHOLD = 0.82
BUTTON_THRESHOLD = 0.88
INSUFFICIENT_THRESHOLD = 0.86

# 对话框文字是逐字显示的，不能把对话框正文当作识别区域。按钮位置固定，
# 只需在 1366x768 基准图的这两个按钮小区块里匹配。
# 对话框会随内容行数改变高度：短对白按钮约在 y=460，物品列表会下移到
# y=520。ROI 覆盖按钮可能出现的纵向范围，仍远小于整张画面。
RIGHT_BUTTON_ROI = (790.0, 350.0, 980.0, 550.0)
END_BUTTON_ROI = (390.0, 420.0, 570.0, 560.0)
INSUFFICIENT_TEXT_ROI = (450.0, 300.0, 920.0, 405.0)
LIST_END_MIN_Y = 495.0

# 交换物品列表。名称来自游戏界面，界面上数量统一是 100 个，
# 配置下拉只显示名称，不把固定数量带进参数。
ITEM_NAMES = (
    "独角狮硬角",
    "星光精灵的星块",
    "独眼蝙蝠之翼",
    "食人花的种子",
    "小猎犬的尖牙",
    "月光精灵的月块",
    "黑食人花的种子",
    "小白雪人皮",
    "火精灵的火精",
    "日光精灵的日块",
    "红独角狮尾",
    "黄独角狮尾",
    "蓝独角狮尾",
    "野狼之尾",
    "小黑雪人皮",
    "僵尸丢失的白齿",
    "白狼之尾",
    "企鹅王的嘴",
    "黑企鹅王的嘴",
    "白雪人角",
    "黑雪人的角",
    "猎犬的尖牙",
    "狼人脚趾甲",
    "白狼人脚趾甲",
    "火焰猎犬的项链",
)
ITEM_INDEX = {name: index for index, name in enumerate(ITEM_NAMES)}

CATEGORY_SERGEANT_CHARLIE = "sergeant_charlie"
DEFAULT_CATEGORY = CATEGORY_SERGEANT_CHARLIE
QUEST_CATEGORIES = (
    {
        "id": CATEGORY_SERGEANT_CHARLIE,
        "name": "查理中士的任务",
        "items": ITEM_NAMES,
    },
)
_CATEGORY_BY_ID = {item["id"]: item for item in QUEST_CATEGORIES}

# 偏移都以 1366x768 原图为基准，匹配到其它缩放时按匹配比例放大。
# 模板左上角 -> 人物可点击区域；下项/是模板左上角 -> 按钮中心。
# 目标人物戴护目镜的头部；旁边白色雪人属于其他玩家宠物，不能点到它身上。
FACE_CLICK_OFFSET = (18.0, 18.0)
ROOF_CLICK_OFFSETS = {
    "building": (20.0, 273.0),
    "roof_top": (-15.0, 290.0),
    "roof_eave": (55.0, 160.0),
    "upper_anchor": (-295.0, 322.0),
}
VENDOR_CLICK_OFFSET = ROOF_CLICK_OFFSETS["building"]
# 屋顶模板可能被聊天横幅局部遮住；按命中分数选择最稳的一块。
ROOF_ANCHORS = (
    ("roof_top", ROOF_TOP_FILE),
    ("upper_anchor", UPPER_ANCHOR_FILE),
    ("roof_eave", ROOF_EAVE_FILE),
    ("building", BUILDING_FILE),
)
NEXT_CLICK_OFFSET = (25.0, 12.0)
YES_CLICK_OFFSET = (24.0, 11.0)
END_CLICK_OFFSET = (42.0, 9.0)

# 以下坐标都相对于“结束对话”按钮模板的左上角。列表弹窗尺寸变化时，
# 按钮和对白正文会一起移动，所以相对坐标比全屏绝对坐标稳定。
# 列表每项行距 18px，滚动条拖动行程 171px，对应内容行程 280px。
ITEM_ROW_SPACING = 18.0
ITEM_1_UNSCROLLED_REL_Y = -218.0
SCROLL_PIXEL_RANGE = 280.0
SCROLL_THUMB_TOP_CENTER_REL_Y = -250.5
SCROLL_THUMB_BOTTOM_CENTER_REL_Y = -79.5
SCROLL_THUMB_TRAVEL = (SCROLL_THUMB_BOTTOM_CENTER_REL_Y
                       - SCROLL_THUMB_TOP_CENTER_REL_Y)
SCROLL_CONTENT_PER_THUMB_PX = SCROLL_PIXEL_RANGE / SCROLL_THUMB_TRAVEL
SCROLLBAR_X_REL = 497.0
ITEM_CLICK_X_REL = 220.0
SCROLL_ROW_IDEAL_REL_Y = -150.0
SCROLL_VISIBLE_MIN_REL_Y = -270.0
SCROLL_VISIBLE_MAX_REL_Y = -45.0
SCROLL_TRACK_MIN_REL_Y = -264.0
SCROLL_TRACK_MAX_REL_Y = -66.0

DIALOG_WAIT_S = 5.0
BUTTON_WAIT_S = 3.5
SUCCESS_WAIT_S = 4.0
POLL_S = 0.001
# 拟人轨迹结束后，游戏还需要一帧把光标位置更新为可点击的悬停状态。
CLICK_SETTLE_S = 0.08
CLICK_HOLD_S = 0.05
ITEM_CONFIRM_WAIT_S = 1.2
ITEM_CONFIRM_EXTRA_WAIT_S = 3.0
ITEM_PROBE_FRESH_WAIT_S = 0.5

_lock = threading.RLock()
_stop_event = threading.Event()
_first_move_pending = False
_templates = {}
_scaled_templates = {}
_trace = []
_state = {
    "running": False,
    "done": False,
    "stopped": False,
    "step": "待机",
    "error": "",
    "last_score": 0.0,
    "last_box": None,
    "click_point": None,
    "category": DEFAULT_CATEGORY,
    "item": "",
    "loops": 1,
    "completed": 0,
    "human_mouse": True,
    "insufficient": False,
}


def _category_catalog():
    return [
        {
            "id": item["id"],
            "name": item["name"],
            "items": list(item["items"]),
        }
        for item in QUEST_CATEGORIES
    ]


def _category_by_id(category_id):
    selected = str(category_id or DEFAULT_CATEGORY).strip()
    category = _CATEGORY_BY_ID.get(selected)
    if category is None:
        raise ValueError("未知的委托大类")
    return category


def _category_for_item(item):
    selected = str(item)
    for category in QUEST_CATEGORIES:
        if selected in category["items"]:
            return category
    raise ValueError("未知的任务物品")


def _active_category():
    with _lock:
        category_id = _state.get("category") or DEFAULT_CATEGORY
    return _CATEGORY_BY_ID.get(category_id, _CATEGORY_BY_ID[DEFAULT_CATEGORY])


class _QuestStopped(Exception):
    """用户要求停止委托流程。"""


class _QuestInsufficient(Exception):
    """当前材料不足 100 个，按正常结束处理。"""


def _load_template(path):
    key = str(path)
    if key not in _templates:
        raw = cv2.imread(key, cv2.IMREAD_GRAYSCALE)
        if raw is None or raw.size == 0:
            raise RuntimeError(f"模板不可用: {path}")
        _templates[key] = raw
    return _templates[key]


def _frame_scale(width):
    """当前帧相对 1366 像素基准画面的统一缩放比例。"""
    if not width or width <= 0:
        return None
    ratio = float(width) / REFERENCE_WIDTH
    return ratio if math.isfinite(ratio) and ratio > 0 else None


def _gray(frame):
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    image = frame[:, :, :3] if frame.ndim == 3 and frame.shape[2] >= 3 else frame
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image.astype(np.uint8, copy=False), cv2.COLOR_BGR2GRAY)


def _scaled_template(path, scale):
    raw = _load_template(path)
    width = max(1, int(round(raw.shape[1] * scale)))
    height = max(1, int(round(raw.shape[0] * scale)))
    if (width, height) == (raw.shape[1], raw.shape[0]):
        return raw, width, height
    key = (str(path), width, height)
    template = _scaled_templates.get(key)
    if template is None:
        template = cv2.resize(raw, (width, height), interpolation=cv2.INTER_AREA)
        _scaled_templates[key] = template
    return template, width, height


def _match_gray(gray, path, threshold, scale, origin=(0, 0)):
    """在已转好的灰度图上按当前画面比例匹配一次。"""
    template, width, height = _scaled_template(path, scale)
    if (gray is None or gray.shape[0] < height
            or gray.shape[1] < width):
        return None
    result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
    _min_value, score, _min_loc, loc = cv2.minMaxLoc(result)
    if not np.isfinite(score) or score < threshold:
        return None
    patch = gray[loc[1]:loc[1] + height, loc[0]:loc[0] + width]
    if patch.size == 0 or float(patch.std()) < 2.0:
        return None
    return (float(score), origin[0] + int(loc[0]), origin[1] + int(loc[1]),
            int(width), int(height), float(scale))


def _match_roi(frame, path, threshold, roi):
    """只在基准画面中的固定 ROI 内匹配，避免扫描对话框正文区域。"""
    if not isinstance(frame, np.ndarray) or frame.ndim < 2 or frame.size == 0:
        return None
    scale = _frame_scale(frame.shape[1])
    if scale is None:
        return None
    height, width = frame.shape[:2]
    x0 = max(0, int(math.floor(roi[0] * scale)))
    y0 = max(0, int(math.floor(roi[1] * scale)))
    x1 = min(width, int(math.ceil(roi[2] * scale)))
    y1 = min(height, int(math.ceil(roi[3] * scale)))
    if x1 <= x0 or y1 <= y0:
        return None
    gray = _gray(frame[y0:y1, x0:x1])
    return _match_gray(gray, path, threshold, scale, origin=(x0, y0))


def _match(frame, path, threshold, roi=None):
    """返回 (score, x, y, w, h, scale)，坐标基于输入帧。"""
    if not isinstance(frame, np.ndarray) or frame.ndim < 2 or frame.size == 0:
        return None
    if roi is not None:
        return _match_roi(frame, path, threshold, roi)
    scale = _frame_scale(frame.shape[1])
    if scale is None:
        return None
    return _match_gray(_gray(frame), path, threshold, scale)


def match_vendor_building(frame):
    """识别人物上方建筑，避开被玩家遮挡的人物本体。"""
    return _match(frame, BUILDING_FILE, BUILDING_THRESHOLD)


def locate_vendor(frame):
    """先识别人物脸部；脸部被遮挡时返回得分最高的屋顶锚点。"""
    if not isinstance(frame, np.ndarray) or frame.ndim < 2 or frame.size == 0:
        return None
    scale = _frame_scale(frame.shape[1])
    if scale is None:
        return None
    gray = _gray(frame)
    face = _match_gray(gray, FACE_FILE, FACE_THRESHOLD, scale)
    if face is not None:
        return "face", face

    best = None
    for kind, path in ROOF_ANCHORS:
        candidate = _match_gray(gray, path, ROOF_THRESHOLD, scale)
        if candidate is None:
            continue
        if best is None or candidate[0] > best[1][0]:
            best = (kind, candidate)
    return best


def match_dialog_next(frame):
    return _match_roi(frame, NEXT_BUTTON_FILE, BUTTON_THRESHOLD,
                      RIGHT_BUTTON_ROI)


def match_dialog_yes(frame):
    return _match_roi(frame, YES_BUTTON_FILE, BUTTON_THRESHOLD,
                      RIGHT_BUTTON_ROI)


def match_dialog_end(frame):
    """识别左下角“结束对话”；列表页和交换成功页都会有这个按钮。"""
    return _match_roi(frame, END_BUTTON_FILE, BUTTON_THRESHOLD, END_BUTTON_ROI)


def match_insufficient_items(frame):
    """识别“你确定有100个……”提示的固定前缀，忽略后面的蓝色物品名。"""
    return _match_roi(frame, INSUFFICIENT_PREFIX_FILE, INSUFFICIENT_THRESHOLD,
                      INSUFFICIENT_TEXT_ROI)


def _dialog_button_matches(frame):
    """一次读取同一帧里三类按钮的结果，不识别任何对白文字。"""
    return (match_dialog_next(frame), match_dialog_yes(frame),
            match_dialog_end(frame))


def _offset_point(match, offset):
    _score, x, y, _width, _height, scale = match
    return int(round(x + offset[0] * scale)), int(round(y + offset[1] * scale))


def vendor_click_point(match, kind="building"):
    """把脸部或屋顶模板命中位置换算成人物可点击的画面坐标。"""
    offset = (FACE_CLICK_OFFSET if kind == "face"
              else ROOF_CLICK_OFFSETS.get(kind))
    if offset is None:
        raise ValueError(f"未知的人物定位方式: {kind}")
    return _offset_point(match, offset)


def next_click_point(match):
    return _offset_point(match, NEXT_CLICK_OFFSET)


def yes_click_point(match):
    return _offset_point(match, YES_CLICK_OFFSET)


def end_click_point(match):
    return _offset_point(match, END_CLICK_OFFSET)


def _item_list_thumb(frame, end_match):
    """列表比普通对白更高；再结合滑块，避免动画帧里的蓝色像素误报。"""
    if frame is None or end_match is None:
        return None
    _score, _x, y, _width, _height, scale = end_match
    if y < LIST_END_MIN_Y * scale:
        return None
    return _thumb_center_rel(frame, end_match)


def _is_item_list(frame, end_match):
    return _item_list_thumb(frame, end_match) is not None


def _thumb_center_rel(frame, end_match):
    """在列表右侧滚动条里找蓝色滑块，返回相对结束按钮锚点的中心 Y。"""
    if frame is None or end_match is None:
        return None
    _score, ex, ey, _ew, _eh, scale = end_match
    height, width = frame.shape[:2]
    x0 = max(0, int(round(ex + 484 * scale)))
    x1 = min(width, int(round(ex + 509 * scale)))
    y0 = max(0, int(round(ey - 282 * scale)))
    y1 = min(height, int(round(ey - 54 * scale)))
    if x1 - x0 < 5 or y1 - y0 < 10:
        return None
    crop = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop.astype(np.uint8), cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 112)
            & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 90)).astype(np.uint8) * 255
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for index in range(1, count):
        cx, cy, cw, ch, area = (int(value) for value in stats[index])
        if cw < max(4, int(round(5 * scale))) or ch < max(10, int(round(14 * scale))):
            continue
        if cw > max(12, int(round(15 * scale))) or area < int(60 * scale * scale):
            continue
        candidate = (area, y0 + cy + ch / 2.0)
        if best is None or candidate[0] > best[0]:
            best = candidate
    if best is None:
        return None
    return (best[1] - ey) / float(scale)


def item_scroll_ratio(thumb_center_rel):
    """滚动条实际滑块位置 → 相对列表顶部的滚动像素。"""
    ratio = (float(thumb_center_rel) - SCROLL_THUMB_TOP_CENTER_REL_Y) / SCROLL_THUMB_TRAVEL
    ratio = max(0.0, min(1.0, ratio))
    return ratio * SCROLL_PIXEL_RANGE


def item_row_rel_y(index, thumb_center_rel):
    """当前滚动位置下，目标物品行中心相对“结束对话”锚点的 Y。"""
    unscrolled = ITEM_1_UNSCROLLED_REL_Y + float(index) * ITEM_ROW_SPACING
    return unscrolled - item_scroll_ratio(thumb_center_rel)


def target_thumb_rel_y(index):
    """让目标行尽量靠近列表视口中部的滚动滑块目标。"""
    unscrolled = ITEM_1_UNSCROLLED_REL_Y + float(index) * ITEM_ROW_SPACING
    wanted = (unscrolled - SCROLL_ROW_IDEAL_REL_Y) / SCROLL_CONTENT_PER_THUMB_PX
    target = SCROLL_THUMB_TOP_CENTER_REL_Y + wanted
    return max(SCROLL_THUMB_TOP_CENTER_REL_Y,
               min(SCROLL_THUMB_BOTTOM_CENTER_REL_Y, target))


def item_row_click_point(end_match, row_rel_y):
    _score, ex, ey, _ew, _eh, scale = end_match
    return (int(round(ex + ITEM_CLICK_X_REL * scale)),
            int(round(ey + row_rel_y * scale)))


def scrollbar_click_point(end_match, thumb_rel_y):
    _score, ex, ey, _ew, _eh, scale = end_match
    y = max(SCROLL_TRACK_MIN_REL_Y, min(SCROLL_TRACK_MAX_REL_Y, thumb_rel_y))
    return (int(round(ex + SCROLLBAR_X_REL * scale)),
            int(round(ey + y * scale)))


def _record(step, message, level="info"):
    trace = {
        "time": time.strftime("%H:%M:%S"),
        "step": step,
        "level": level,
        "message": str(message),
    }
    with _lock:
        _trace.append(trace)
        del _trace[:-60]
    print(f"[quest] {message}", flush=True)


def _play_done_sound():
    """全部委托完成后在服务所在电脑播放一次提示音。"""
    if os.environ.get("TIMESAVER_HEADLESS") == "1":
        return
    try:
        import winsound
    except Exception:  # noqa: BLE001  非 Windows 环境不影响委托结果
        return
    try:
        if DONE_SOUND_FILE.is_file():
            winsound.PlaySound(
                str(DONE_SOUND_FILE),
                winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
            )
        else:
            winsound.MessageBeep(winsound.MB_ICONASTERISK)
    except Exception:  # noqa: BLE001  提示音失败不能把已完成的委托改判为失败
        pass


def _set_step(step, error=""):
    with _lock:
        _state["step"] = str(step)
        _state["error"] = str(error or "")


def _note_match(match):
    # locate_vendor 返回 (定位方式, 6 元组匹配结果)。
    if (isinstance(match, tuple) and len(match) == 2
            and isinstance(match[0], str)):
        match = match[1]
    if match is None:
        return
    with _lock:
        _state["last_score"] = round(float(match[0]), 3)
        _state["last_box"] = [int(match[1]), int(match[2]),
                              int(match[3]), int(match[4])]


def _bot_running():
    try:
        from runtime import botrun
        cfg, _status = botrun.game_bot.snapshot()
        return bool(cfg.get("on"))
    except Exception:  # noqa: BLE001
        return False


def _check_stop():
    if _stop_event.is_set():
        raise _QuestStopped()


def _sleep(seconds):
    """等待期间响应停止请求。"""
    if _stop_event.wait(max(0.0, float(seconds))):
        raise _QuestStopped()


def _focus_game():
    _check_stop()
    # 与挂机启动共用同一套窗口恢复逻辑，处理 Windows 前台锁、最小化和
    # 被浏览器遮挡等情况。游戏的鼠标/键盘业务输入仍只走 CH9329。
    ok, message = window.bring_to_front()
    if not ok:
        raise RuntimeError(f"无法将游戏窗口切到前台：{message}")


def _wait_for_new_capture(previous_stamp, deadline):
    """等到抓屏线程产出下一帧；不做固定时长的盲等。"""
    while screen.grabber.stamp() <= previous_stamp:
        if time.monotonic() >= deadline:
            return False
        _check_stop()
        _sleep(POLL_S)
    return True


def _frame_with_timeout(matcher, timeout):
    deadline = time.monotonic() + max(0.05, float(timeout))
    last = None
    previous_stamp = None
    while True:
        _check_stop()
        if (previous_stamp is not None
                and not _wait_for_new_capture(previous_stamp, deadline)):
            return last, None
        last = screen.grabber.snapshot()
        previous_stamp = screen.grabber.stamp()
        _check_stop()
        match = matcher(last)
        _check_stop()
        if match is not None:
            _note_match(match)
            return last, match
        if time.monotonic() >= deadline:
            return last, None


def _wait_until_gone(matcher, timeout):
    deadline = time.monotonic() + max(0.05, float(timeout))
    previous_stamp = None
    while True:
        _check_stop()
        if (previous_stamp is not None
                and not _wait_for_new_capture(previous_stamp, deadline)):
            return False
        frame = screen.grabber.snapshot()
        previous_stamp = screen.grabber.stamp()
        if matcher(frame) is None:
            return True
        _check_stop()
        if time.monotonic() >= deadline:
            return False


def _click(frame, point, kind, park=False):
    global _first_move_pending
    _check_stop()
    # 每次点击前确认游戏仍在前台，避免焦点被切走后把硬件点击发到浏览器。
    _focus_game()
    if partyinvite._uipi_would_block_click():
        raise RuntimeError(partyinvite._uipi_error_message())
    frame_point = (int(round(point[0])), int(round(point[1])))
    screen_point = partyinvite._screen_point(frame, *frame_point)
    if screen_point is None:
        raise RuntimeError("无法把画面坐标转换为屏幕坐标")
    with _lock:
        snap_first = _first_move_pending or not _state.get("human_mouse", True)
        _first_move_pending = False
    route = partyinvite.click_point(
        screen_point, kind, frame_point=frame_point, frame=frame,
        settle_s=CLICK_SETTLE_S, hold_s=CLICK_HOLD_S, park=park,
        snap_first=snap_first)
    with _lock:
        _state["click_point"] = [int(screen_point[0]), int(screen_point[1])]
    _check_stop()
    return route


def _fresh_state():
    return {
        "running": False,
        "done": False,
        "stopped": False,
        "step": "待机",
        "error": "",
        "last_score": 0.0,
        "last_box": None,
        "click_point": None,
        "category": DEFAULT_CATEGORY,
        "item": "",
        "loops": 1,
        "completed": 0,
        "human_mouse": True,
        "insufficient": False,
    }


def status():
    with _lock:
        data = dict(_state)
        data["trace"] = [dict(item) for item in _trace]
    active = _CATEGORY_BY_ID.get(
        data.get("category"), _CATEGORY_BY_ID[DEFAULT_CATEGORY])
    data["category"] = active["id"]
    data["category_name"] = active["name"]
    data["categories"] = _category_catalog()
    data["items"] = list(active["items"])
    data["input"] = partyinvite.input_route()
    return data


def reset():
    global _first_move_pending
    with _lock:
        if _state["running"]:
            return status()
        _stop_event.clear()
        _first_move_pending = False
        _state.update(_fresh_state())
        _trace.clear()
    return status()


def stop():
    """请求正在执行的委托尽快停止；接口立即返回，不等待当前点击结束。"""
    with _lock:
        if _state["running"]:
            _stop_event.set()
            _state["step"] = "正在停止…"
    return status()


def _dialog_visible(frame):
    for match in _dialog_button_matches(frame):
        if match is not None:
            return match
    return None


def _match_item_list(frame):
    """只有展开后的列表位置和滚动条同时成立时，才确认进入物品列表。"""
    end_match = match_dialog_end(frame)
    if end_match is None:
        return None
    return (end_match if _item_list_thumb(frame, end_match) is not None
            else None)


def _match_confirm_or_insufficient(frame):
    yes_match = match_dialog_yes(frame)
    if yes_match is not None:
        return ("yes", yes_match)
    insufficient_match = match_insufficient_items(frame)
    if insufficient_match is not None:
        return ("insufficient", insufficient_match)
    return None


def _match_list_or_insufficient(frame):
    end_match = _match_item_list(frame)
    if end_match is not None:
        return ("list", end_match)
    insufficient_match = match_insufficient_items(frame)
    if insufficient_match is not None:
        return ("insufficient", insufficient_match)
    return None


def _finish_insufficient_dialog(frame, match=None):
    """材料不足提示：点“结束对话”收尾，然后结束整个委托。"""
    if match is not None:
        _note_match(match)
    _record("insufficient", "识别到材料不足提示，结束当前委托", "info")
    end_match = match_dialog_end(frame)
    if end_match is None:
        frame, end_match = _frame_with_timeout(match_dialog_end, 1.0)
    if end_match is not None:
        _set_step("材料不足，结束对话")
        point = end_click_point(end_match)
        route = _click(frame, point, "quest-dialog-end")
        _record("insufficient-end", f"点击结束对话 {point} / {route}", "info")
        if not _wait_until_gone(_dialog_visible, 2.5):
            _record("insufficient-close", "材料不足提示未能自动关闭", "info")
    raise _QuestInsufficient()


def _accept_confirm_outcome(frame, outcome):
    if outcome is None:
        return None
    kind, match = outcome
    if kind == "insufficient":
        _finish_insufficient_dialog(frame, match)
    return match


def _click_next_then_yes(frame, next_match):
    """识别到“下项”立即点击，只等下一屏固定的“是”按钮。"""
    insufficient_match = match_insufficient_items(frame)
    if insufficient_match is not None:
        _finish_insufficient_dialog(frame, insufficient_match)
    _set_step("点击下项")
    _note_match(next_match)
    point = next_click_point(next_match)
    route = _click(frame, point, "quest-dialog-next")
    _record("dialog-next", f"点击下项 {point} / {route}", "info")
    frame, outcome = _frame_with_timeout(_match_confirm_or_insufficient,
                                         BUTTON_WAIT_S)
    yes_match = _accept_confirm_outcome(frame, outcome)
    if yes_match is None:
        raise RuntimeError("点击“下项”后没有出现“是”按钮")
    return _click_yes_then_wait_list(frame, yes_match)


def _click_yes_then_wait_list(frame, yes_match):
    """识别到“是”立即点击，并直接等待固定出现的物品列表。"""
    _set_step("确认开始交换")
    _note_match(yes_match)
    point = yes_click_point(yes_match)
    route = _click(frame, point, "quest-start-yes")
    _record("dialog-yes", f"点击‘是’ {point} / {route}", "info")
    frame, outcome = _frame_with_timeout(_match_list_or_insufficient,
                                         BUTTON_WAIT_S)
    if outcome is not None and outcome[0] == "insufficient":
        _finish_insufficient_dialog(frame, outcome[1])
    end_match = outcome[1] if outcome is not None else None
    thumb = _item_list_thumb(frame, end_match) if end_match is not None else None
    if end_match is None or thumb is None:
        raise RuntimeError("点击“是”后没有出现物品选择列表")
    _record("list",
            f"识别物品选择列表，滚动条中心 y={thumb:.1f}", "ok")
    return frame, end_match, thumb


def _ensure_selection_list():
    """从任意对话阶段推进到物品选择列表。"""
    frame = screen.grabber.snapshot()
    for _attempt in range(12):
        _check_stop()
        next_match, yes_match, end_match = _dialog_button_matches(frame)
        insufficient_match = match_insufficient_items(frame)
        if insufficient_match is not None:
            _finish_insufficient_dialog(frame, insufficient_match)
        if end_match is not None:
            _note_match(end_match)
            thumb = _item_list_thumb(frame, end_match)
            if thumb is not None:
                _record("list",
                        f"识别物品选择列表，滚动条中心 y={thumb:.1f}", "ok")
                return frame, end_match, thumb

        # 普通对话通常同时有“结束对话”和“下项”；必须优先推进到下一屏。
        if next_match is not None:
            return _click_next_then_yes(frame, next_match)

        if yes_match is not None:
            return _click_yes_then_wait_list(frame, yes_match)

        if end_match is not None:
            # 只有“结束对话”且没有列表滚动条：上一轮交换成功页。先收尾，
            # 再点人物开新轮。
            _set_step("结束上一轮对话")
            point = end_click_point(end_match)
            route = _click(frame, point, "quest-dialog-end")
            _record("dialog-end", f"点击结束对话 {point} / {route}", "info")
            # 关闭动画里“结束对话”会先消失，但“下项”可能还停留在过渡帧。
            # 必须等所有对话按钮都退场，否则下一轮会把旧按钮当成可点击目标。
            if not _wait_until_gone(_dialog_visible, 2.5):
                raise RuntimeError("点击“结束对话”后对话框没有关闭")
            frame = screen.grabber.snapshot()
            continue

        _set_step("定位委托人物")
        frame, located = _frame_with_timeout(locate_vendor, 2.0)
        if located is None:
            raise RuntimeError(
                "当前画面没有识别到人物或稳定建筑区域，请先把人物移到画面内")
        kind, anchor = located
        target = vendor_click_point(anchor, kind)
        _record("anchor",
                f"人物定位={kind} score={anchor[0]:.3f} "
                f"box={anchor[1:5]} → 画面坐标 {target}",
                "ok")
        # 此处只点击刚锁定的坐标；鼠标移动到目标后不再抓帧或重新识别。
        _set_step("直接点击委托人物")
        route = _click(frame, target, "quest-vendor")
        _record("vendor",
                f"已按锁定坐标直接点击人物 {target} / {route}", "ok")
        frame, next_match = _frame_with_timeout(match_dialog_next,
                                                DIALOG_WAIT_S)
        if next_match is None:
            # 人物可能被其他玩家短暂挡住；回到外层重新定位并点击。
            continue
        return _click_next_then_yes(frame, next_match)
    raise RuntimeError("没有进入物品选择列表：对话按钮识别或点击未生效")


def _scroll_to_item(index, item_names=ITEM_NAMES):
    """通过点击滚动条把目标物品滚进可视区域，返回当前帧、锚点和行坐标。"""
    item_name = item_names[index]
    target_thumb = target_thumb_rel_y(index)
    frame = None
    for attempt in range(7):
        _check_stop()
        if frame is None:
            frame = screen.grabber.snapshot()
        end_match = match_dialog_end(frame)
        if end_match is None:
            raise RuntimeError(f"滚动时物品列表消失：{item_name}")
        thumb = _thumb_center_rel(frame, end_match)
        if thumb is None:
            raise RuntimeError("没有识别到物品列表的滚动条滑块")
        row_rel_y = item_row_rel_y(index, thumb)
        if SCROLL_VISIBLE_MIN_REL_Y <= row_rel_y <= SCROLL_VISIBLE_MAX_REL_Y:
            return frame, end_match, row_rel_y, thumb

        if attempt == 0:
            click_thumb = target_thumb
        elif target_thumb < thumb:
            click_thumb = max(SCROLL_TRACK_MIN_REL_Y, min(target_thumb, thumb - 28.0))
        else:
            click_thumb = min(SCROLL_TRACK_MAX_REL_Y, max(target_thumb, thumb + 28.0))
        point = scrollbar_click_point(end_match, click_thumb)
        _record("scroll",
                f"滚动条 {thumb:.1f} → 目标 {target_thumb:.1f}，点击 {point}",
                "info")
        _click(frame, point, "quest-list-scrollbar")
        # 不按固定时长盲等：持续看抓屏结果，滑块位置一变就进入下一次判断。
        deadline = time.monotonic() + BUTTON_WAIT_S
        observed_stamp = screen.grabber.stamp()
        moved_frame = None
        while time.monotonic() < deadline:
            _check_stop()
            if observed_stamp > 0:
                if not _wait_for_new_capture(observed_stamp, deadline):
                    break
                observed_stamp = screen.grabber.stamp()
            else:
                _sleep(POLL_S)
            candidate = screen.grabber.snapshot()
            candidate_end = match_dialog_end(candidate)
            if candidate_end is None:
                raise RuntimeError(f"滚动时物品列表消失：{ITEM_NAMES[index]}")
            candidate_thumb = _thumb_center_rel(candidate, candidate_end)
            if candidate_thumb is None:
                raise RuntimeError("没有识别到物品列表的滚动条滑块")
            if abs(candidate_thumb - thumb) >= 0.75:
                moved_frame = candidate
                break
        if moved_frame is None:
            raise RuntimeError("点击滚动条后滑块位置没有变化")
        frame = moved_frame
    raise RuntimeError(f"滚动条没有把“{item_name}”滚进列表可视区域")


def _wait_for_success_dialog():
    deadline = time.monotonic() + SUCCESS_WAIT_S
    last = None
    previous_stamp = None
    while True:
        _check_stop()
        if (previous_stamp is not None
                and not _wait_for_new_capture(previous_stamp, deadline)):
            return last, None
        last = screen.grabber.snapshot()
        previous_stamp = screen.grabber.stamp()
        _check_stop()
        end_match = match_dialog_end(last)
        if end_match is not None and _item_list_thumb(last, end_match) is None:
            _note_match(end_match)
            return last, end_match
        if time.monotonic() >= deadline:
            return last, None


def _complete_one(item):
    _check_stop()
    item_names = _active_category()["items"]
    index = item_names.index(item)
    _set_step(f"选择物品：{item}")
    _ensure_selection_list()

    frame, end_match, row_rel_y, thumb = _scroll_to_item(index, item_names)
    _record("item",
            f"“{item}”可见：滚动条 y={thumb:.1f}，行 y={row_rel_y:.1f}",
            "ok")
    point = item_row_click_point(end_match, row_rel_y)
    _check_stop()
    confirm_frame = frame
    confirm_match = None
    for attempt in range(2):
        _click(frame, point, "quest-select-item")
        confirm_frame, outcome = _frame_with_timeout(
            _match_confirm_or_insufficient,
            ITEM_CONFIRM_WAIT_S if attempt == 0 else BUTTON_WAIT_S)
        confirm_match = _accept_confirm_outcome(confirm_frame, outcome)
        if confirm_match is not None:
            break
        # 先等一帧新的画面再判断：超时那一刻抓到的最新帧可能仍是点击前的
        # 旧列表，单看它会把已经弹出的确认页误判成“没点中”。
        _wait_for_new_capture(screen.grabber.stamp(),
                              time.monotonic() + ITEM_PROBE_FRESH_WAIT_S)
        probe = screen.grabber.snapshot()
        insufficient_match = match_insufficient_items(probe)
        if insufficient_match is not None:
            _finish_insufficient_dialog(probe, insufficient_match)
        end_match = match_dialog_end(probe)
        thumb = _item_list_thumb(probe, end_match) if end_match is not None else None
        if thumb is not None:
            # 列表还停在原位置，说明这一下没有命中物品行；沿用已经算好的
            # 行坐标补点一次，不重新识别物品文字。
            row_rel_y = item_row_rel_y(index, thumb)
            row_visible = (SCROLL_VISIBLE_MIN_REL_Y <= row_rel_y
                           <= SCROLL_VISIBLE_MAX_REL_Y)
            if attempt == 1 or not row_visible:
                break
            point = item_row_click_point(end_match, row_rel_y)
            frame = probe
            _record("item-retry", f"“{item}”确认框未出现，按原行坐标补点 {point}",
                    "info")
            continue
        # 物品列表已经切走，说明物品点击生效了，画面正在进入交换确认页。
        # 按钮可能比列表晚一帧或受抓屏延迟影响，继续等待，不能在这里判失败。
        _record("confirm-wait", f"“{item}”列表已切换，继续等待交换确认按钮",
                "info")
        confirm_frame, outcome = _frame_with_timeout(
            _match_confirm_or_insufficient, ITEM_CONFIRM_EXTRA_WAIT_S)
        confirm_match = _accept_confirm_outcome(confirm_frame, outcome)
        break
    if confirm_match is None:
        raise RuntimeError(f"点击“{item}”后没有出现交换确认框")
    _record("confirm",
            f"识别交换确认 yes score={confirm_match[0]:.3f}", "ok")
    _click(confirm_frame, yes_click_point(confirm_match),
           "quest-confirm-exchange")

    success_frame, success_end = _wait_for_success_dialog()
    if success_end is None:
        raise RuntimeError("确认交换后没有识别到交换成功对话")
    _record("success", f"“{item}”交换成功", "ok")
    _click(success_frame, end_click_point(success_end), "quest-dialog-end")
    if not _wait_until_gone(_dialog_visible, 2.5):
        raise RuntimeError("交换完成后无法关闭对话")


def run_once(item=None, loops=1, human_mouse=True, category=None):
    """按所选物品执行指定循环次数；每轮结束后会重新点击人物。"""
    global _first_move_pending
    selected_category = (
        _category_by_id(category) if category is not None
        else _category_for_item(item) if item is not None
        else _category_by_id(DEFAULT_CATEGORY)
    )
    item_names = selected_category["items"]
    selected = item_names[0] if item is None else str(item)
    human = bool(human_mouse)
    if selected not in item_names:
        raise ValueError("该委托大类下没有这个任务物品")
    try:
        count = int(loops)
    except (TypeError, ValueError):
        raise ValueError("循环次数必须是 1~999 的整数") from None
    if not 1 <= count <= 999:
        raise ValueError("循环次数必须是 1~999 的整数")

    with _lock:
        if _state["running"]:
            return {"ok": False, "msg": "委托流程正在执行中", **status()}
        _stop_event.clear()
        _state.update(_fresh_state())
        _state["running"] = True
        _state["category"] = selected_category["id"]
        _state["item"] = selected
        _state["loops"] = count
        _state["human_mouse"] = human
        _trace.clear()
        _first_move_pending = True

    ok = True
    message = ""
    try:
        _check_stop()
        if _bot_running():
            raise RuntimeError("请先关闭挂机，再执行委托流程")
        _focus_game()
        _record("mode", "鼠标移动：模拟人操作" if human else "鼠标移动：瞬间定位",
                "info")
        _record("category", f"委托大类：{selected_category['name']}", "info")
        for index in range(count):
            _check_stop()
            with _lock:
                _state["completed"] = index
            _record("loop", f"开始第 {index + 1}/{count} 轮：{selected}", "info")
            _complete_one(selected)
            with _lock:
                _state["completed"] = index + 1
            _check_stop()
            if index + 1 < count:
                _focus_game()

        # 所有交换步骤结束后才把光标移出画面，中间步骤不来回跳动。
        if human:
            partyinvite.park_cursor()
        else:
            partyinvite.park_cursor(direct=True)
        with _lock:
            _state["done"] = True
            _state["step"] = f"已完成 {count} 轮"
            _state["error"] = ""
        _record("done", f"{selected} 已完成 {count} 轮交换", "ok")
        _play_done_sound()
    except _QuestStopped:
        with _lock:
            completed = int(_state["completed"])
            _state["stopped"] = True
            _state["done"] = False
            _state["error"] = ""
            _state["step"] = "已停止"
        _record("stopped", f"委托流程已停止，已完成 {completed} 轮", "info")
    except _QuestInsufficient:
        with _lock:
            completed = int(_state["completed"])
        try:
            if human:
                partyinvite.park_cursor()
            else:
                partyinvite.park_cursor(direct=True)
        except Exception:  # noqa: BLE001  收尾移鼠标失败不影响提前结束
            pass
        with _lock:
            _state["done"] = True
            _state["stopped"] = False
            _state["insufficient"] = True
            _state["error"] = ""
            _state["step"] = f"材料不足，已结束（完成 {completed} 轮）"
        _record("insufficient", f"材料不足，提前结束委托，已完成 {completed} 轮",
                "info")
        _play_done_sound()
    except Exception as exc:  # noqa: BLE001
        ok = False
        message = f"{type(exc).__name__}: {exc}"
        with _lock:
            _state["error"] = message
            _state["step"] = "失败"
        _record("failed", message, "error")
    finally:
        with _lock:
            _state["running"] = False

    result = {"ok": ok, **status()}
    if message:
        result["msg"] = message
    return result

