# -*- coding: utf-8 -*-
"""Standalone minimap tracking for HUD, player dot, and viewport.

This runtime only needs the basic minimap resources. Full navigation maps,
footholds, ropes, and the navigation debugger thread are optional.
"""
import math
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

import bot as botmod
from infra import jsonstore
from infra import paths as apppaths


# 1366x768 客户端小地图标题栏的最大范围（实际宽度按蓝色标题栏动态检测）
NAME_BOX_1366 = (45, 26, 260, 62)
NAME_SIG_SIZE = (128, 32)
NAME_TEXT_THRESHOLD = 110
NAME_DIFF_PIXELS = 60
BLACK_LUMA_THRESHOLD = 30
BLACK_COVER_THRESHOLD = 0.85
BLACK_SETTLE_SECONDS = 0.35
MAP_CHECK_MIN_INTERVAL = 2.0
MAP_CHECK_FRAME_STRIDE = 20

mm_lock = threading.Lock()
mm_state = {
    "dot": None,
    "px": None,
    "view": None,
    "hud": None,
    "ts": 0.0,
    "conf": 0.0,
    "map_id": None,
    "source": None,
    "frame_size": None,
}
# dot = [u, v]：完整小地图 HUD 内的归一化坐标；px = 全画面像素坐标。
# view = 当前游戏视野的整帧归一化框；hud = 完整小地图 HUD 的原帧像素框。
# 范围线、黄点和怪物投影都必须使用同一套 HUD 坐标，不能拿模板匹配时
# 临时裁出来的 match_hud 当坐标基准。

_cfg_source = [lambda: {}]
_frame_source = [lambda: None]
_frame_waiter = [None]
_player_screen_x_source = [lambda: None]
_map_check_callback = [None]
_black_clear_callback = [None]
_runtime_lock = threading.RLock()
_runtime = {"locator": None, "key": None, "box": None,
            "config_cache": None, "failed_key": None}
_change_state = {"name_sig": None, "size": None,
                 "pending_after_black": False, "black_at": 0.0,
                 "black_cleared": False,
                 "last_check": 0.0, "frame_count": 0,
                 "retry_pending": False, "checking": False,
                 "startup_checked": False}


def set_config_source(fn):
    """注入「取当前 bot 配置」的函数；只用它读取范围配置。"""
    _cfg_source[0] = fn


def set_frame_source(fn):
    """注入「取最新游戏帧」的函数。"""
    _frame_source[0] = fn


def set_frame_waiter(fn):
    """注入「等待下一张共享帧」的函数，返回 ``(序号, 帧)`` 或 ``None``。"""
    _frame_waiter[0] = fn


def set_player_screen_x_source(fn):
    """注入当前人物在整帧中的实际屏幕 X（取不到时返回 ``None``）。"""
    _player_screen_x_source[0] = fn or (lambda: None)


def set_map_check_callback(fn):
    """注入切图复检函数，接收共享帧；由装配层提供，避免直接写配置。"""
    _map_check_callback[0] = fn


def set_black_clear_callback(fn):
    """注入黑屏清理函数；由装配层清掉已保存的框选和匹配配置。"""
    _black_clear_callback[0] = fn


def _clear_for_black():
    """黑屏时清掉小地图的识别缓存，并通知装配层清掉框选配置。"""
    global _last_direct_dot
    with _runtime_lock:
        _runtime["locator"] = None
        _runtime["key"] = None
        _runtime["box"] = None
        _runtime["config_cache"] = None
        _runtime["failed_key"] = None
        _change_state["name_sig"] = None
    _last_direct_dot = None
    with mm_lock:
        for key, value in (
            ("dot", None), ("px", None), ("view", None), ("hud", None),
            ("ts", 0.0), ("conf", 0.0), ("map_id", None), ("source", None),
            ("frame_size", None),
        ):
            mm_state[key] = value
    cb = _black_clear_callback[0]
    if cb is not None:
        try:
            cb()
        except Exception as exc:                              # noqa: BLE001
            print(f"[minimap] 黑屏清理小地图失败：{exc}", flush=True)


def _name_signature(frame):
    """标题栏地图名的二值文字签名，切图时变化，走动时保持不变。"""
    box = _scale_box(NAME_BOX_1366, frame, (1366, 768))
    if box is None:
        return None
    x0, y0, x1, y1 = box
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    # 标题栏蓝色底按列统计，先裁掉不同地图宽度不同的空白/背景。
    strip = crop[2:-2, :].astype(np.int16) if crop.ndim == 3 else None
    if strip is not None:
        blue = ((strip[:, :, 0] - strip[:, :, 2] > 25)
                & (strip[:, :, 0] > 110) & (strip[:, :, 1] > 90))
        columns = np.where(blue.mean(0) > 0.35)[0]
        right = int(columns.max()) + 1 if len(columns) else crop.shape[1]
        crop = crop[:, :max(40, right - 2)]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    text = (gray < NAME_TEXT_THRESHOLD).astype(np.uint8)
    return cv2.resize(text, NAME_SIG_SIZE, interpolation=cv2.INTER_NEAREST)


def _is_black_frame(frame):
    """切换地图瞬间的全屏黑屏闪帧。"""
    # 隔行隔列稀疏抽样即可判断整屏是否全黑，避免每帧 resize 整张 1366x768。
    sample = frame[::32, ::64]
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY) if sample.ndim == 3 else sample
    return (float(gray.mean()) < BLACK_LUMA_THRESHOLD
            and float((gray < BLACK_LUMA_THRESHOLD + 8).mean()) >= BLACK_COVER_THRESHOLD)


def _check_map_change(frame):
    """基于地图名变化和黑屏闪帧触发一次正式的小地图重匹配。

    返回当前帧是否为黑屏，供调用方跳过旧框识别。
    """
    cb = _map_check_callback[0]
    if frame is None:
        return
    size = (frame.shape[1], frame.shape[0])
    if _change_state["size"] != size:
        _change_state.update(name_sig=None, size=size,
                             pending_after_black=False, black_at=0.0,
                             black_cleared=False,
                             frame_count=0, retry_pending=False,
                             startup_checked=_change_state.get("startup_checked", False))
    _change_state["frame_count"] += 1
    # 黑屏抽样仅 0.006ms，每帧都看，避免漏掉只持续一两帧的切图闪屏。
    black = _is_black_frame(frame)
    now = time.monotonic()
    if black:
        _change_state["pending_after_black"] = True
        _change_state["black_at"] = now
        if not _change_state["black_cleared"]:
            _change_state["black_cleared"] = True
            _clear_for_black()
        return True
    _change_state["black_cleared"] = False
    if cb is None or _change_state["checking"]:
        return False
    eligible = False
    sig = None
    if _change_state["pending_after_black"]:
        if now - _change_state["black_at"] >= BLACK_SETTLE_SECONDS:
            eligible = True
    elif _change_state["frame_count"] % MAP_CHECK_FRAME_STRIDE == 0:
        sig = _name_signature(frame)
        if sig is None:
            return False
        if not _change_state["startup_checked"]:
            # 服务启动时磁盘里可能有上次的 map_id，但不能把它当成本局已验证。
            _change_state["startup_checked"] = True
            _change_state["retry_pending"] = True
        current_map = str(_profile_runtime_cfg().get("map_id") or "").strip()
        if not current_map:
            _change_state["retry_pending"] = True
        previous = _change_state["name_sig"]
        if previous is None:
            _change_state["name_sig"] = sig
            if not _change_state["retry_pending"]:
                return
            eligible = True
        else:
            diff = int(np.count_nonzero(sig ^ previous))
            if diff > NAME_DIFF_PIXELS or _change_state["retry_pending"]:
                eligible = True
            else:
                _change_state["name_sig"] = sig
                return False
    if not eligible:
        return False
    if not _change_state["pending_after_black"] and now - _change_state["last_check"] < MAP_CHECK_MIN_INTERVAL:
        return False
    _change_state["checking"] = True
    _change_state["last_check"] = now
    try:
        result = cb(frame)
    finally:
        _change_state["checking"] = False
    _change_state["pending_after_black"] = False
    matched = bool(isinstance(result, dict) and result.get("ok")
                   and str(result.get("map_id") or "").strip())
    if matched:
        _change_state["retry_pending"] = False
        # 黑屏恢复后的首帧签名可能还在渲染，先留空，下个采样帧重新建立基线。
        _change_state["name_sig"] = sig
    else:
        # 识别失败或上一次识别还在占用时保留旧基线，下个周期继续重试。
        _change_state["retry_pending"] = True
    return False


def _player_screen_x(frame):
    """读取名牌给出的屏幕 X，无效时不做锚定并退回默认相机模型。"""
    try:
        value = _player_screen_x_source[0]()
        x = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or frame is None:
        return None
    w = frame.shape[1]
    return x if 0.0 <= x <= float(w) else None


def _bot_cfg():
    return _cfg_source[0]() or {}


def _as_box(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x0, y0, x1, y1 = [int(round(float(v))) for v in value]
    except (TypeError, ValueError, OverflowError):
        return None
    if x1 - x0 < 40 or y1 - y0 < 30:
        return None
    return [x0, y0, x1, y1]


def _as_size(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        width, height = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(width) and math.isfinite(height)) or width <= 0 or height <= 0:
        return None
    return (width, height)


def _scale_box(box, frame, source_size):
    """Scale a box saved at an older game-frame size to the current frame."""
    box = _as_box(box)
    if box is None or frame is None:
        return box
    size = _as_size(source_size)
    if size is None:
        return box
    h, w = frame.shape[:2]
    src_w, src_h = size
    if abs(src_w - w) < 1 and abs(src_h - h) < 1:
        return box
    scaled = [
        box[0] * w / src_w, box[1] * h / src_h,
        box[2] * w / src_w, box[3] * h / src_h,
    ]
    result = _as_box(scaled)
    if result is None:
        return None
    x0, y0 = max(0, result[0]), max(0, result[1])
    x1, y1 = min(w, result[2]), min(h, result[3])
    if x1 - x0 < 40 or y1 - y0 < 30:
        return None
    return [x0, y0, x1, y1]


def _profile_runtime_cfg():
    """Read the selected profile's nav configuration with a small mtime cache."""
    path = Path(apppaths.DATA_DIR) / "navdbg.json"
    try:
        stat = path.stat()
        signature = (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        signature = (str(path), None, None)
    cached = _runtime.get("config_cache")
    if cached is not None and cached[0] == signature:
        return dict(cached[1])
    data = jsonstore.read_json(path, {}) if signature[1] is not None else {}
    if not isinstance(data, dict):
        data = {}
    _runtime["config_cache"] = (signature, dict(data))
    return data


def _runtime_map_box(cfg, frame):
    # 与主页绿色框保持同一优先级：自动刷新写入的 refined 是实际小地图内容
    # 区域，manual 可能还是旧地图/旧尺寸留下的种子框。之前这里反着取，会让
    # 黄点、范围线和预览视野使用不同宽度的 HUD，右侧看起来先越界。
    box = _as_box(cfg.get("hud_box_refined")) or _as_box(cfg.get("hud_box_manual"))
    if box is None:
        return None
    return _scale_box(box, frame, cfg.get("hud_box_frame"))


def _get_locator(map_id, hud_box):
    """Build/reuse the lightweight locator for the selected profile map."""
    map_id = str(map_id or "").strip()
    if not map_id:
        return None
    key = (map_id, tuple(hud_box))
    if _runtime.get("key") == key and _runtime.get("locator") is not None:
        return _runtime["locator"]
    failed = _runtime.get("failed_key")
    if isinstance(failed, tuple) and failed[0] == key and time.monotonic() - failed[1] < 2.0:
        return None
    try:
        from nav.minilocator import MinimapLocator

        locator = MinimapLocator(map_id, quiet=True)
        ok, msg = locator.set_hud_box(hud_box)
        if not ok:
            raise ValueError(msg)
    except Exception:
        _runtime["locator"] = None
        _runtime["key"] = key
        _runtime["box"] = list(hud_box)
        _runtime["failed_key"] = (key, time.monotonic())
        return None
    _runtime["locator"] = locator
    _runtime["key"] = key
    _runtime["box"] = list(hud_box)
    _runtime["failed_key"] = None
    return locator


def _locator_dot(frame, locator, mini):
    """Convert the locator dot to the full visible HUD and full-frame pixels.

    ``match_hud`` may be smaller than the configured HUD because template
    matching trims padding or aligns the minimap canvas.  ``mm_zone`` is
    stored in the full HUD coordinate system (the same box used by monster
    projection and drawn by the UI), so normalize against ``hud`` here.
    """
    match_hud = _as_box(mini.get("match_hud"))
    hud_box = _as_box(mini.get("hud")) or match_hud
    dot = mini.get("dot")
    if (not match_hud or not hud_box
            or not isinstance(dot, (list, tuple)) or len(dot) < 2):
        return None, None
    h, w = frame.shape[:2]
    mx0, my0, mx1, my1 = match_hud
    mx0, my0 = max(0, mx0), max(0, my0)
    mx1, my1 = min(w, mx1), min(h, my1)
    if mx1 - mx0 < 20 or my1 - my0 < 20:
        return None, None
    crop = frame[my0:my1, mx0:mx1]
    try:
        target_w, target_h = locator._target_size(crop)
        match_u = float(dot[0]) / float(target_w)
        match_v = float(dot[1]) / float(target_h)
    except (AttributeError, TypeError, ValueError, ZeroDivisionError):
        return None, None
    if not (0.0 <= match_u <= 1.0 and 0.0 <= match_v <= 1.0):
        return None, None
    abs_x = mx0 + match_u * (mx1 - mx0)
    abs_y = my0 + match_v * (my1 - my0)
    hx0, hy0, hx1, hy1 = hud_box
    hx0, hy0 = max(0, hx0), max(0, hy0)
    hx1, hy1 = min(w, hx1), min(h, hy1)
    if hx1 <= hx0 or hy1 <= hy0:
        return None, None
    u = (abs_x - hx0) / float(hx1 - hx0)
    v = (abs_y - hy0) / float(hy1 - hy0)
    return [u, v], [abs_x, abs_y]


def _fallback_view_from_direct_dot(frame, locator, mini, px, anchor_x=None):
    """Estimate the game viewport when minimap template matching misses.

    小地图偶尔会被特效或浮层干扰。模板匹配置信度不足时，黄点仍足以判断
    当前所在范围；这里直接以黄点的真实像素位置和人物当前屏幕 X 反推视野
    框。旧的 match_hud 可能来自失败前的错框，不能再拿它换算坐标。
    """
    if frame is None or locator is None or not px:
        return None
    from nav.minilocator import minimap_view_from_dot_px

    view = minimap_view_from_dot_px(frame, locator, px, anchor_x=anchor_x)
    return [float(v) for v in view] if view else None


def _detect_independent(frame):
    """Run one standalone detection using only the basic minimap resource."""
    with _runtime_lock:
        cfg = _profile_runtime_cfg()
        map_id = str(cfg.get("map_id") or "").strip() or None
        hud = _runtime_map_box(cfg, frame)
        if hud is None:
            _runtime["locator"] = None
            _runtime["key"] = None
            _runtime["box"] = None
            _runtime["failed_key"] = None
            return {"dot": None, "px": None, "hud": None, "view": None,
                    "conf": 0.0, "map_id": map_id, "source": "basic",
                    "frame_size": [frame.shape[1], frame.shape[0]]}

        locator = _get_locator(map_id, hud)
        if locator is not None:
            try:
                mini = locator.locate(frame)
            except Exception:
                mini = {}
            if mini.get("ok"):
                dot, px = _locator_dot(frame, locator, mini)
                if dot is not None:
                    from nav.minilocator import minimap_view_from_dot_px

                    # 范围线和怪物/人物身宽都要按完整屏幕视野换算。
                    # 横向以人物实际屏幕位置为锚，地图边缘相机被钳住时
                    # 也不会把范围线整体投影到错误的一侧。
                    view = minimap_view_from_dot_px(
                        frame, locator, px, anchor_x=_player_screen_x(frame))
                    view = [float(v) for v in view] if view else None
                    return {
                        "dot": dot,
                        "px": px,
                        "hud": _as_box(mini.get("hud")) or list(hud),
                        "view": view,
                        "conf": float(mini.get("conf") or 0.0),
                        "map_id": map_id,
                        "source": "minimap",
                        "frame_size": [frame.shape[1], frame.shape[0]],
                    }

        found = _direct_dot(hud, frame=frame)
        if found:
            dot, px = found
            fallback = mini if locator is not None and isinstance(mini, dict) else {}
            view = _fallback_view_from_direct_dot(
                frame, locator, fallback, px, anchor_x=_player_screen_x(frame))
            return {"dot": dot, "px": px, "hud": list(hud), "view": view,
                    "conf": 0.0, "map_id": map_id, "source": "dot",
                    "frame_size": [frame.shape[1], frame.shape[0]]}
        return {"dot": None, "px": None, "hud": list(hud), "view": None,
                "conf": 0.0, "map_id": map_id, "source": "basic",
                "frame_size": [frame.shape[1], frame.shape[0]]}


def _nav_mini():
    """Compatibility reader for callers/tests that still expose navdbg state."""
    try:
        from navui import feature as navfeature
    except Exception:
        return {"dot": None, "hud": None, "px": None, "view": None}
    dbg_mod = getattr(navfeature, "navdbg", None)
    dbg = getattr(dbg_mod, "dbg", None) if dbg_mod is not None else None
    if dbg is None:
        return {"dot": None, "hud": None, "px": None, "view": None}
    if hasattr(dbg, "_last_localization_at"):
        last_at = dbg._last_localization_at
        if last_at <= 0.0 or time.monotonic() - last_at > 0.5:
            return {"dot": None, "hud": None, "px": None, "view": None}
    try:
        with dbg.lock:
            st = getattr(dbg, "_last_st", None) or {}
            mini = st.get("mini") or {}
            info = getattr(dbg, "info", {}) or {}
            hud = list(mini["hud"]) if mini.get("hud") else None
            match_hud = (list(mini["match_hud"])
                         if mini.get("match_hud") else hud)
            px = ([float(v) for v in info["mini_dot_px"]]
                  if info.get("mini_dot_px") else None)
            view = ([float(v) for v in info["mini_view_norm"]]
                    if info.get("mini_view_norm") else None)
            dot = None
            # 对外仍以完整小地图 HUD 为范围坐标基准；match_hud 只用于
            # 旧定位结果的内部兼容，不能改变 mm_zone 的单位。
            coord_hud = hud or match_hud
            if mini.get("ok") and coord_hud and px and len(coord_hud) >= 4:
                w = float(coord_hud[2]) - float(coord_hud[0])
                h = float(coord_hud[3]) - float(coord_hud[1])
                if w > 0 and h > 0:
                    dot = [(px[0] - float(coord_hud[0])) / w,
                           (px[1] - float(coord_hud[1])) / h]
            return {"dot": dot, "hud": hud, "px": px, "view": view}
    except Exception:
        return {"dot": None, "hud": None, "px": None, "view": None}


# 小地图玩家黄点：颜色阈值与导航定位器保持一致。
_DOT_R_MIN = 230
_DOT_G_MIN = 200
_DOT_B_MAX = 110
_DOT_AREA_MIN = 6
_last_direct_dot = None


def _direct_dot(hud_box, frame=None):
    """从 HUD 像素直接找玩家黄点，返回 (归一化坐标, 全屏像素坐标)。"""
    global _last_direct_dot
    if frame is None:
        try:
            frame = _frame_source[0]()
        except Exception:
            return None
    if frame is None or not hud_box or len(hud_box) < 4:
        return None
    try:
        x0, y0, x1, y1 = [int(round(float(v))) for v in hud_box[:4]]
    except (TypeError, ValueError):
        return None
    fh, fw = frame.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(fw, x1), min(fh, y1)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    crop = frame[y0:y1, x0:x1]
    try:
        b, g, r = cv2.split(crop.astype(np.int16))
        mask = ((r > _DOT_R_MIN) & (g > _DOT_G_MIN)
                & (b < _DOT_B_MAX)).astype(np.uint8) * 255
        count, _, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    except Exception:
        return None
    cands = []
    for i in range(1, count):
        area, cw, ch = int(stats[i, 4]), int(stats[i, 2]), int(stats[i, 3])
        if _DOT_AREA_MIN <= area <= 120 and cw <= 20 and ch <= 20:
            cands.append((float(cents[i, 0]), float(cents[i, 1]), area))
    if not cands:
        _last_direct_dot = None
        return None
    if _last_direct_dot is None:
        cx, cy, _ = max(cands, key=lambda c: c[2])
    else:
        px, py = _last_direct_dot
        near = min(cands,
                   key=lambda c: (x0 + c[0] - px) ** 2 + (y0 + c[1] - py) ** 2)
        if (x0 + near[0] - px) ** 2 + (y0 + near[1] - py) ** 2 <= 18.0 ** 2:
            cx, cy, _ = near
        else:
            cx, cy, _ = max(cands, key=lambda c: c[2])
    abs_x, abs_y = x0 + cx, y0 + cy
    _last_direct_dot = (abs_x, abs_y)
    dot = [(abs_x - x0) / float(x1 - x0), (abs_y - y0) / float(y1 - y0)]
    return dot, [abs_x, abs_y]


def _resolve_nav(nav):
    """导航黄点优先；模板定位失败时用 HUD 像素兜底。"""
    if nav.get("dot") and nav.get("hud"):
        return nav
    found = _direct_dot(nav.get("hud"))
    if not found:
        return nav
    dot, px = found
    return {**nav, "dot": dot, "px": px}


from infra.worker import Worker

_worker = Worker("mm")
stop = _worker.stop


def _publish_detection(nav):
    """发布一次检测；任何失败都立刻清掉旧黄点和旧视口。"""
    hud = list(nav["hud"]) if nav.get("hud") else None
    if nav.get("dot") and nav.get("px") and hud:
        view = list(nav["view"]) if nav.get("view") else None
        with mm_lock:
            mm_state["dot"] = list(nav["dot"])
            mm_state["px"] = list(nav["px"])
            mm_state["view"] = view
            mm_state["hud"] = hud
            mm_state["ts"] = time.time()
            mm_state["conf"] = float(nav.get("conf") or 0.0)
            mm_state["map_id"] = nav.get("map_id")
            mm_state["source"] = nav.get("source")
            mm_state["frame_size"] = (list(nav["frame_size"])
                                      if nav.get("frame_size") else None)
        return True
    with mm_lock:
        mm_state["dot"] = None
        mm_state["px"] = None
        mm_state["view"] = None
        mm_state["hud"] = hud
        mm_state["ts"] = 0.0
        mm_state["conf"] = float(nav.get("conf") or 0.0)
        mm_state["map_id"] = nav.get("map_id")
        mm_state["source"] = nav.get("source")
        mm_state["frame_size"] = (list(nav["frame_size"])
                                  if nav.get("frame_size") else None)
    return False


def mm_loop():
    """跟随共享抓屏的新帧更新小地图，不再单独维护轮询帧率。"""
    waiter = _frame_waiter[0]
    last_seq = 0
    while not _worker.stopping.is_set():
        try:
            if waiter is not None:
                item = waiter(last_seq, 0.1)
                if item is None:
                    continue
                last_seq, frame = item
            else:
                # 仅兼容只注入了单帧来源的调试/测试调用。正式运行时由
                # 抓屏线程通过 waiter 触发，不进入这条轮询路径。
                frame = _frame_source[0]()
                if _worker.stopping.wait(0.1):
                    break
            if _check_map_change(frame):
                continue
            _publish_detection({} if frame is None
                               else _detect_independent(frame))
        except Exception:
            _publish_detection({})
            if _worker.stopping.wait(0.1):
                break


def start():
    """启动基础小地图跟踪线程。"""
    _worker.start(mm_loop)


def reset_profile_state():
    """Clear map-specific caches and published values after profile changes."""
    global _last_direct_dot
    with _runtime_lock:
        _runtime["locator"] = None
        _runtime["key"] = None
        _runtime["box"] = None
        _runtime["config_cache"] = None
        _runtime["failed_key"] = None
        _change_state.update(name_sig=None, size=None,
                             pending_after_black=False, black_at=0.0,
                             black_cleared=False,
                             last_check=0.0, frame_count=0,
                             retry_pending=False, checking=False,
                             startup_checked=False)
    _last_direct_dot = None
    with mm_lock:
        for key, value in (
            ("dot", None), ("px", None), ("view", None), ("hud", None),
            ("ts", 0.0), ("conf", 0.0), ("map_id", None), ("source", None),
            ("frame_size", None),
        ):
            mm_state[key] = value


def reload_profile():
    """配置写入后只重置地图定位缓存，保留切图检测和重试状态。"""
    global _last_direct_dot
    with _runtime_lock:
        _runtime["locator"] = None
        _runtime["key"] = None
        _runtime["box"] = None
        _runtime["config_cache"] = None
        _runtime["failed_key"] = None
    _last_direct_dot = None
    with mm_lock:
        for key, value in (
            ("dot", None), ("px", None), ("view", None), ("hud", None),
            ("ts", 0.0), ("conf", 0.0), ("map_id", None), ("source", None),
            ("frame_size", None),
        ):
            mm_state[key] = value


def mm_info():
    """小地图范围当前状态（/api/stats、/api/mm、叠加层共用）。"""
    zone = list(_bot_cfg().get("mm_zone") or [])
    with mm_lock:
        dot = list(mm_state["dot"]) if mm_state["dot"] else None
        px = list(mm_state["px"]) if mm_state["px"] else None
        view = list(mm_state["view"]) if mm_state.get("view") else None
        hud = list(mm_state["hud"]) if mm_state.get("hud") else None
        ts = mm_state["ts"]
        conf = float(mm_state.get("conf") or 0.0)
        map_id = mm_state.get("map_id")
        source = mm_state.get("source")
        frame_size = list(mm_state["frame_size"]) if mm_state.get("frame_size") else None

    # Compatibility with external navigation tests and old tooling. The
    # background loop itself never calls this and remains independent.
    if dot is None and hud is None:
        legacy = _nav_mini()
        if legacy.get("dot") or legacy.get("hud"):
            dot = legacy.get("dot")
            px = legacy.get("px")
            view = legacy.get("view")
            hud = legacy.get("hud")
            if dot:
                ts = time.time()
            source = "navigation"

    fresh = dot is not None and ts > 0 and time.time() - ts <= botmod.MM_DOT_STALE
    in_zone = bool(fresh and len(zone) >= 4
                   and zone[0] <= dot[0] <= zone[2])
    dot_norm = None
    if fresh and px and frame_size and frame_size[0] and frame_size[1]:
        dot_norm = [px[0] / float(frame_size[0]), px[1] / float(frame_size[1])]
    return {
        "available": True,
        "ok": bool(fresh),
        "map_id": map_id,
        "source": source,
        "zone": zone,
        "hud": hud,
        "hud_box": hud,
        "u": dot[0] if fresh else None,
        "v": dot[1] if fresh else None,
        "dot": dot if fresh else None,
        "dot_norm": dot_norm,
        "in_zone": in_zone if fresh and zone else None,
        "px": px if fresh else None,
        "view": view if fresh else None,
        "hud_state": hud if fresh else None,
        "age_ms": round((time.time() - ts) * 1000, 0) if ts else -1,
        "conf": conf,
        "frame_size": frame_size,
    }


MM_ZONE_COLOR = (60, 220, 60)     # BGR 绿：活动范围左右边界
MM_DOT_COLOR = (255, 80, 255)     # BGR 品红：黄点当前位置


def overlay_minimap(img):
    """只在画面上画两条范围竖线（和黄点），不再画小地图框。"""
    info = mm_info()
    zone = info["zone"]
    hud = info["hud"]
    if not zone or len(zone) < 4 or not hud:
        return img
    h, w = img.shape[:2]
    x1, y1 = int(hud[0]), int(hud[1])
    x2, y2 = int(hud[2]), int(hud[3])
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 3:
        return img
    zx1 = int(x1 + zone[0] * (x2 - x1))
    zx2 = int(x1 + zone[2] * (x2 - x1))
    zx1 = max(0, min(w - 1, zx1))
    zx2 = max(0, min(w - 1, zx2))
    cv2.line(img, (zx1, y1), (zx1, y2), MM_ZONE_COLOR, 2)
    cv2.line(img, (zx2, y1), (zx2, y2), MM_ZONE_COLOR, 2)
    if info["px"]:
        cv2.circle(img, (int(info["px"][0]), int(info["px"][1])),
                   3, MM_DOT_COLOR, -1)
    return img
