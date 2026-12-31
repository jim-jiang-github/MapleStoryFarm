# -*- coding: utf-8 -*-
"""游戏内切换频道：固定 UI 的透明模板识别、点击和配置。

流程：右下角「菜单」按钮 → 游戏菜单里的「切换频道」 → 频道弹窗里选择频道 →
弹窗里的「切换频道」确认按钮。模板只保留固定边框和按钮，频道格、服务器名、
滚动条等可变内容都挖空，避免不同服务器或当前频道影响匹配。
"""
import math
import threading
import time

import cv2
import numpy as np

from capture import screen, window
from infra import paths as apppaths
from runtime import partyinvite


ROOT = apppaths.RES_DIR.parent
MENU_BUTTON_FILE = ROOT / "assets" / "channel_menu_button_template.png"
GAME_MENU_FILE = ROOT / "assets" / "channel_menu_template.png"
DIALOG_FILE = ROOT / "assets" / "channel_dialog_template.png"

# 模板来自 2049x1152 的截图；1366x768 正好是它的 2/3。比例必须包含
# 这个精确值，否则菜单标题和弹窗边框会整体错几像素，匹配直接超阈值。
SCALES = (0.50, 0.625, 2.0 / 3.0, 0.75, 0.80, 0.90, 0.95,
          1.00, 1.05, 1.10, 1.25)
MATCH_DIFF_THRESH = 0.06
TEMPLATE_BASE_SIZE = (2049, 1152)

# 模板左上角到固定按钮中心的偏移。
MENU_BUTTON_REL = (64.5, 28.5)
MENU_SWITCH_REL = (75.5, 55.0)
CONFIRM_REL = (500.0, 284.0)

# 频道弹窗是 6 列 × 5 行，编号 1~30。
CHANNEL_COLS = (62.0, 167.0, 272.0, 377.0, 482.0, 587.0)
CHANNEL_ROWS = (106.0, 139.0, 172.0, 205.0, 238.0)
MAX_CHANNEL = len(CHANNEL_COLS) * len(CHANNEL_ROWS)

STEP_DELAY_S = 0.35
WAIT_TIMEOUT_S = 4.0
CONFIRM_ATTEMPTS = 3
CONFIRM_WAIT_S = 2.0

_lock = threading.RLock()
_state = {
    "channel": 1,
    "human_mouse": True,
    "busy": False,
    "last_action": "",
    "last_score": 0.0,
    "last_box": None,
    "clicks": 0,
    "last_click": None,
    "error": "",
}
_cache = {}


def _load_saved_channel():
    try:
        from bot import config
        value = int(config.load_cfg().get("switch_channel", 1))
    except Exception:  # noqa: BLE001 配置损坏时仍用默认频道
        return 1
    return min(MAX_CHANNEL, max(1, value))


def _load_saved_human_mouse():
    try:
        from bot import config
        return bool(config.load_cfg().get("switch_channel_human_mouse", True))
    except Exception:  # noqa: BLE001 配置损坏时保持拟人鼠标
        return True


def _load_template(name, path):
    if name not in _cache:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3 or raw.shape[2] < 4:
            raise RuntimeError(f"透明频道模板不可用: {path}")
        gray = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
        mask = (raw[:, :, 3] > 0).astype(np.uint8) * 255
        _cache[name] = (gray, mask)
    return _cache[name]


def _gray_frame(frame):
    if not isinstance(frame, np.ndarray) or min(frame.shape[:2]) < 64:
        return None
    image = frame[:, :, :3] if frame.ndim == 3 and frame.shape[2] >= 3 else frame
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _match_template(frame, name, path):
    """返回 (score, x, y, w, h, scale)，未命中返回 None。"""
    gray = _gray_frame(frame)
    if gray is None:
        return None
    template, mask = _load_template(name, path)
    best = None
    scales = _scale_order(gray.shape[1], gray.shape[0])
    for scale_index, scale in enumerate(scales):
        # 像 151 * 2/3 = 100.67 这样的模板，游戏实际可能渲染成 100 px，
        # 也可能按整帧缩放成 101 px。两种取整尺寸都要试，避免菜单明明弹出
        # 却因为一列像素的宽度差被判成未出现。
        widths = _scale_candidates(template.shape[1], scale)
        heights = _scale_candidates(template.shape[0], scale)
        for tw in widths:
            if tw > gray.shape[1]:
                continue
            for th in heights:
                if th > gray.shape[0]:
                    continue
                tpl = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
                msk = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
                result = cv2.matchTemplate(
                    gray, tpl, cv2.TM_SQDIFF_NORMED, mask=msk)
                # 带掩码的归一化平方差在纯色/空区域可能产生 NaN/Inf；
                # 直接交给 minMaxLoc 会被这些值污染，先清理成有限值。
                result = np.nan_to_num(result, nan=1.0, posinf=1.0, neginf=0.0)
                diff, _, loc, _ = cv2.minMaxLoc(result)
                if not np.isfinite(diff):
                    continue
                if best is None or diff < best[0]:
                    best = (float(diff), int(loc[0]), int(loc[1]), tw, th, scale)
        # 模板和截图都来自同一套 16:9 客户端，按当前帧尺寸推算出的第一个
        # 缩放比命中后就不必再扫描其余比例，避免每次识别多花一两秒。
        if scale_index == 0 and best is not None and best[0] <= MATCH_DIFF_THRESH:
            break
    if best is None or best[0] > MATCH_DIFF_THRESH:
        return None
    diff, x, y, tw, th, scale = best
    score = 1.0 - max(0.0, min(1.0, diff))
    return score, x, y, tw, th, scale


def _scale_candidates(length, scale):
    exact = length * scale
    values = (
        max(1, int(round(exact))),
        max(1, int(math.floor(exact))),
        max(1, int(math.ceil(exact))),
    )
    return tuple(dict.fromkeys(values))


def _scale_order(width, height):
    """按当前 16:9 帧尺寸推算缩放比；非标准比例才回退到通用表。"""
    base_width, base_height = TEMPLATE_BASE_SIZE
    scale_x = width / base_width if width > 0 else 0.0
    scale_y = height / base_height if height > 0 else 0.0
    if scale_x > 0 and scale_y > 0:
        relative_gap = abs(scale_x - scale_y) / max(scale_x, scale_y)
        if relative_gap <= 0.02:
            return ((scale_x + scale_y) / 2.0,)
    ordered = []
    for value in (scale_x, scale_y):
        if value <= 0 or any(abs(value - old) < 0.002 for old in ordered):
            continue
        ordered.append(value)
    for value in SCALES:
        if any(abs(value - old) < 0.002 for old in ordered):
            continue
        ordered.append(value)
    return tuple(ordered)


def match_menu_button(frame):
    return _match_template(frame, "menu_button", MENU_BUTTON_FILE)


def match_game_menu(frame):
    return _match_template(frame, "game_menu", GAME_MENU_FILE)


def match_channel_dialog(frame):
    return _match_template(frame, "dialog", DIALOG_FILE)


def status():
    with _lock:
        data = dict(_state)
    data["input"] = partyinvite.input_route()
    return data


def configure(channel=None, human_mouse=None):
    """保存目标频道和是否模拟人鼠标；切换频道按钮也会用这些设置。"""
    value = None
    if channel is not None:
        try:
            value = int(channel)
        except (TypeError, ValueError):
            raise ValueError(f"频道必须是 1~{MAX_CHANNEL} 的整数") from None
        if not 1 <= value <= MAX_CHANNEL:
            raise ValueError(f"频道必须是 1~{MAX_CHANNEL} 的整数")
    human = None if human_mouse is None else bool(human_mouse)
    if value is None and human is None:
        raise ValueError("没有需要保存的设置")
    with _lock:
        if value is not None:
            _state["channel"] = value
        if human is not None:
            _state["human_mouse"] = human
        _state["error"] = ""
    try:
        from bot import config
        cfg = config.load_cfg()
        if value is not None:
            cfg["switch_channel"] = value
        if human is not None:
            cfg["switch_channel_human_mouse"] = human
        config.save_cfg(cfg)
    except Exception as e:  # noqa: BLE001
        with _lock:
            _state["error"] = f"频道设置保存失败: {type(e).__name__}: {e}"
    return status()


def _channel_relative(channel):
    index = channel - 1
    return (CHANNEL_COLS[index % len(CHANNEL_COLS)],
            CHANNEL_ROWS[index // len(CHANNEL_COLS)])


def _click_match(frame, match, relative, kind, park=True, human_mouse=True):
    score, x, y, width, height, scale = match
    cx = x + relative[0] * scale
    cy = y + relative[1] * scale
    point = partyinvite._screen_point(frame, cx, cy)
    if point is None:
        raise RuntimeError(f"无法把 {kind} 映射到屏幕坐标")
    route = partyinvite.click_point(
        point, f"channel-switch-{kind}", frame_point=(cx, cy), frame=frame,
        park=park, snap_first=not bool(human_mouse))
    with _lock:
        _state["clicks"] += 1
        _state["last_click"] = time.time()
        _state["last_action"] = kind
        _state["last_score"] = round(score, 3)
        _state["last_box"] = [x, y, width, height]
        _state["error"] = ""
    print(f"[channel] 点击 {kind} ({point[0]}, {point[1]}) / {route}", flush=True)
    return route


def _wait_for_match(name, path, timeout=WAIT_TIMEOUT_S):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frame = screen.grabber.snapshot()
        match = _match_template(frame, name, path)
        if match is not None:
            return frame, match
        time.sleep(0.1)
    time.sleep(0.1)
    return None, None


def _dialog_closed(timeout=WAIT_TIMEOUT_S):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frame = screen.grabber.snapshot()
        if match_channel_dialog(frame) is None:
            return True
        time.sleep(0.1)
    return False


def _lie_running():
    try:
        from runtime import lie
        return bool(lie._state.get("running"))
    except Exception:  # noqa: BLE001
        return False


def _focus_game():
    """把游戏置顶并等拿到前置后的新画面；前台锁偶尔需要再试一次。"""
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


def switch_once(channel=None, human_mouse=None):
    """执行一遍切换频道流程，返回最新状态。

    这一步是用户点按钮触发的手动操作，不启动后台线程；真实点击只走当前选择的
    全局键鼠出口。
    """
    with _lock:
        if _state["busy"]:
            return {"ok": False, "msg": "切换频道正在进行中", **status()}
        _state["busy"] = True
        _state["error"] = ""
        selected = _state["channel"] if channel is None else channel
        selected_human = (
            bool(human_mouse) if human_mouse is not None
            else bool(_state.get("human_mouse", True)))
    clicked = False
    parked = False
    try:
        if channel is not None or human_mouse is not None:
            configure(channel, human_mouse)
        selected = int(selected)
        if not 1 <= selected <= MAX_CHANNEL:
            raise ValueError(f"频道必须是 1~{MAX_CHANNEL} 的整数")
        if not screen.grabber.window_found:
            raise RuntimeError("未找到游戏窗口")
        if _lie_running():
            raise RuntimeError("测谎进行中，不能切换频道")
        _focus_game()
        if partyinvite._uipi_would_block_click():
            raise RuntimeError(partyinvite._uipi_error_message())

        frame = screen.grabber.snapshot()
        dialog = match_channel_dialog(frame)
        if dialog is None:
            menu = match_game_menu(frame)
            if menu is None:
                button = match_menu_button(frame)
                if button is None:
                    raise RuntimeError("没找到菜单按钮、游戏菜单或切换频道弹窗")
                _click_match(frame, button, MENU_BUTTON_REL, "menu-button",
                             park=False, human_mouse=selected_human)
                clicked = True
                time.sleep(STEP_DELAY_S)
                frame, menu = _wait_for_match("game_menu", GAME_MENU_FILE)
                if menu is None:
                    raise RuntimeError("点击菜单后没有出现游戏菜单")
            _click_match(frame, menu, MENU_SWITCH_REL, "menu-switch",
                         park=False, human_mouse=selected_human)
            clicked = True
            time.sleep(STEP_DELAY_S)
            frame, dialog = _wait_for_match("dialog", DIALOG_FILE)
            if dialog is None:
                raise RuntimeError("点击切换频道后没有出现频道弹窗")

        _click_match(frame, dialog, _channel_relative(selected), "channel",
                     park=False, human_mouse=selected_human)
        clicked = True
        time.sleep(STEP_DELAY_S)
        # 选中频道后必须再点橙色“切换频道”按钮。光标要留在按钮上等游戏
        # 处理点击，不能刚抬起就归位；弹窗没关时再点确认按钮，最多 3 次。
        for attempt in range(CONFIRM_ATTEMPTS):
            _click_match(
                frame, dialog, CONFIRM_REL, "confirm", park=False,
                human_mouse=selected_human)
            clicked = True
            time.sleep(0.2)
            if _dialog_closed(timeout=CONFIRM_WAIT_S):
                break
            if attempt + 1 < CONFIRM_ATTEMPTS:
                print(
                    f"[channel] 弹窗仍在，重新点击确认按钮 "
                    f"({attempt + 2}/{CONFIRM_ATTEMPTS})", flush=True)
        else:
            raise RuntimeError(
                f"点击切换频道按钮后弹窗没有关闭（已重试 {CONFIRM_ATTEMPTS} 次）")
        parked = True
        try:
            if selected_human:
                partyinvite.park_cursor()
            else:
                partyinvite.park_cursor(direct=True)
        except Exception as e:  # noqa: BLE001 频道已切换成功，归位失败不回滚
            print(f"[channel] 光标归位失败: {type(e).__name__}: {e}",
                  flush=True)
        with _lock:
            _state["error"] = ""
        return {"ok": True, **status()}
    except Exception as e:  # noqa: BLE001
        message = f"{type(e).__name__}: {e}"
        with _lock:
            _state["error"] = message
        print(f"[channel] 切换失败: {message}", flush=True)
        return {"ok": False, "msg": message, **status()}
    finally:
        if clicked and not parked:
            try:
                if selected_human:
                    partyinvite.park_cursor()
                else:
                    partyinvite.park_cursor(direct=True)
            except Exception as e:  # noqa: BLE001
                print(f"[channel] 光标归位失败: {type(e).__name__}: {e}",
                      flush=True)
        with _lock:
            _state["busy"] = False


_state["channel"] = _load_saved_channel()
_state["human_mouse"] = _load_saved_human_mouse()

