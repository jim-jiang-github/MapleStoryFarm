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


MM_FPS = 10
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
_runtime_lock = threading.RLock()
_runtime = {"locator": None, "key": None, "box": None,
            "config_cache": None, "failed_key": None}


def set_config_source(fn):
    """注入「取当前 bot 配置」的函数；只用它读取范围配置。"""
    _cfg_source[0] = fn


def set_frame_source(fn):
    """注入「取最新游戏帧」的函数。"""
    _frame_source[0] = fn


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
    box = _as_box(cfg.get("hud_box_manual")) or _as_box(cfg.get("hud_box_refined"))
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


def _fallback_view_from_direct_dot(frame, locator, mini, px):
    """Estimate the game viewport when minimap template matching misses.

    小地图偶尔会被特效或浮层干扰。模板匹配置信度不足时，黄点仍足以判断
    当前所在范围；这里按定位器保存的“玩家约在画面 48.5%/50.5%”相机模型
    估算视野框，让大图上的两条范围线也能继续显示。
    """
    if frame is None or locator is None or not px:
        return None
    match_hud = _as_box((mini or {}).get("match_hud"))
    visible_hud = _as_box((mini or {}).get("hud"))
    if match_hud is None:
        match_hud = visible_hud
    if match_hud is None:
        return None
    h, w = frame.shape[:2]
    mx0, my0, mx1, my1 = match_hud
    if mx1 <= mx0 or my1 <= my0 or w <= 0 or h <= 0:
        return None
    px_x, px_y = float(px[0]), float(px[1])
    if not (mx0 <= px_x <= mx1 and my0 <= px_y <= my1):
        return None
    local_u = (px_x - mx0) / float(mx1 - mx0)
    local_v = (px_y - my0) / float(my1 - my0)
    try:
        crop = frame[my0:my1, mx0:mx1]
        target_w, target_h = locator._target_size(crop)
        previous = getattr(locator, "_last_win", None)
        if isinstance(previous, (list, tuple)) and len(previous) >= 2:
            win_x, win_y = float(previous[0]), float(previous[1])
        else:
            win_x, win_y = 0.0, 0.0
        canvas_x = win_x + local_u * float(target_w)
        canvas_y = win_y + local_v * float(target_h)
        wx, wy = locator.canvas_to_world(canvas_x, canvas_y)
        fx, fy = locator.player_frac
        cam_M = [[1.0, 0.0, float(wx) - float(fx) * w],
                 [0.0, 1.0, float(wy) - float(fy) * h]]
        view_mini = {
            "match_hud": list(match_hud),
            "win": [win_x, win_y],
            "camera_M": cam_M,
        }
        from nav.minilocator import minimap_view_norm

        view = minimap_view_norm(frame, locator, view_mini, cam_M, clip=False)
        return [float(v) for v in view] if view else None
    except (AttributeError, TypeError, ValueError, ZeroDivisionError):
        return None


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
                    from nav.minilocator import minimap_view_norm

                    view = minimap_view_norm(
                        frame, locator, mini, mini.get("camera_M"))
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
            view = _fallback_view_from_direct_dot(frame, locator, fallback, px)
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
    """10Hz 独立更新小地图黄点；不再等待寻路线程或范围配置。"""
    interval = 1.0 / MM_FPS
    while not _worker.stopping.is_set():
        started = time.perf_counter()
        try:
            frame = _frame_source[0]()
            if frame is None:
                _publish_detection({})
            else:
                _publish_detection(_detect_independent(frame))
        except Exception:
            _publish_detection({})
        spare = interval - (time.perf_counter() - started)
        if spare > 0 and _worker.stopping.wait(spare):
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
    _last_direct_dot = None
    with mm_lock:
        for key, value in (
            ("dot", None), ("px", None), ("view", None), ("hud", None),
            ("ts", 0.0), ("conf", 0.0), ("map_id", None), ("source", None),
            ("frame_size", None),
        ):
            mm_state[key] = value


def reload_profile():
    reset_profile_state()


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
