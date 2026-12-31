# -*- coding: utf-8 -*-
"""Basic minimap, HUD setup, and range-line routes.

These endpoints only depend on basic minimap resources. Full navigation maps
use their own /api/navdbg and /api/maptool routes.
"""
import asyncio
import json
import math
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse

from capture import screen
from infra import jsonstore
from infra import paths as apppaths
from nav.minidata import load_minimap_meta, minimap_dir, minimap_root
from nav.minilocator import (HUD_REF_SIZE, hud_automatic_seed_box,
                             hud_automatic_seed_point, hud_seed_box_from_point,
                             refine_hud_content_box)

from runtime import botrun
from vision import minimap
from bot import config as botconfig

router = APIRouter()
_identifier_lock = threading.Lock()
_identify_lock = threading.Lock()
_identifier_state = {"signature": None, "identifier": None}
_hud_box_listeners = []
_hud_box_clear_listeners = []
_warm_lock = threading.Lock()
_warm_started = False
_HUD_CLEAR_KEYS = ("map_id", "hud_box_manual", "hud_box_refined",
                   "hud_box_frame", "hud_seed_point", "hud_seed_frame")


def set_hud_box_listener(fn):
    """注册小地图框刷新通知；基础路由不直接依赖完整寻路模块。"""
    if fn is not None and fn not in _hud_box_listeners:
        _hud_box_listeners.append(fn)


def set_hud_box_clear_listener(fn):
    """注册小地图框清理通知；黑屏或删除框选时同步寻路状态。"""
    if fn is not None and fn not in _hud_box_clear_listeners:
        _hud_box_clear_listeners.append(fn)


def clear_minimap():
    """黑屏时清掉已保存的小地图框选和地图匹配，恢复后由 dynamic_check 重新识别。"""
    with _identify_lock:
        cfg = _load_cfg()
        cfg.update({key: ("" if key == "map_id" else None)
                    for key in _HUD_CLEAR_KEYS})
        try:
            _save_cfg(cfg)
        except OSError as exc:
            print(f"[minimap] 黑屏清理配置失败：{exc}", flush=True)
        minimap.reload_profile()
        for listener in tuple(_hud_box_clear_listeners):
            try:
                listener()
            except Exception as exc:                           # noqa: BLE001
                print(f"[minimap] 同步导航清理失败：{exc}", flush=True)


def _as_box(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x0, y0, x1, y1 = [int(round(float(v))) for v in value]
    except (TypeError, ValueError):
        return None
    if x1 - x0 < 40 or y1 - y0 < 30:
        return None
    return [x0, y0, x1, y1]


def _as_point(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)) or x < 0 or y < 0:
        return None
    return [x, y]


def _as_size(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        width, height = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    return [width, height] if width > 0 and height > 0 else None


def _current_frame():
    try:
        frame = screen.grabber.snapshot()
    except Exception:
        return None
    return frame if frame is not None else None


def _frame_size(frame):
    return [int(frame.shape[1]), int(frame.shape[0])]


def _scale_point(point, frame, source_size):
    size = _as_size(source_size)
    if size is None:
        return point
    height, width = frame.shape[:2]
    return [point[0] * width / size[0], point[1] * height / size[1]]


def _scale_box(box, frame, source_size):
    box = _as_box(box)
    size = _as_size(source_size)
    if box is None or size is None:
        return box
    height, width = frame.shape[:2]
    if abs(size[0] - width) < 1 and abs(size[1] - height) < 1:
        return box
    scaled = [box[0] * width / size[0], box[1] * height / size[1],
              box[2] * width / size[0], box[3] * height / size[1]]
    result = _as_box(scaled)
    if result is None:
        return None
    x0, y0 = max(0, result[0]), max(0, result[1])
    x1, y1 = min(width, result[2]), min(height, result[3])
    return [x0, y0, x1, y1] if x1 - x0 >= 40 and y1 - y0 >= 30 else None


def _cfg_file():
    return Path(apppaths.DATA_DIR) / "navdbg.json"


def _load_cfg():
    value = jsonstore.read_json(_cfg_file(), {})
    return value if isinstance(value, dict) else {}


def _save_cfg(cfg):
    jsonstore.write_json(_cfg_file(), cfg)


def _map_identifier():
    """Lazily build the basic minimap index; full navigation maps are not used."""
    from nav.mapid import MapIdentifier

    root = minimap_root()
    try:
        signature = (str(root), root.stat().st_mtime_ns,
                     len(list(root.iterdir())))
    except OSError:
        signature = (str(root), None, 0)
    with _identifier_lock:
        if (_identifier_state["identifier"] is None
                or _identifier_state["signature"] != signature):
            _identifier_state["identifier"] = MapIdentifier(
                quiet=True, fingerprint_only=True)
            _identifier_state["signature"] = signature
            from nav import nearby_maps
            nearby_maps.invalidate_cache()
        return _identifier_state["identifier"]


def warm_map_identifier():
    """Build the basic fingerprint index in the background after startup."""
    global _warm_started
    with _warm_lock:
        if _warm_started:
            return
        _warm_started = True

    def run():
        global _warm_started
        try:
            _map_identifier()._ensure_entries()
        except Exception as exc:                              # noqa: BLE001
            print(f"[minimap] 指纹索引预热失败：{exc}", flush=True)
            with _warm_lock:
                _warm_started = False

    threading.Thread(target=run, name="minimap-fingerprints",
                     daemon=True).start()


def _identify_basic_map(frame, box):
    """Return the best minimap-only map match, or None when nothing matches."""
    try:
        from nav.minimatch import identify_map_fingerprint

        best = identify_map_fingerprint(frame, box, _map_identifier())
    except Exception:
        return None
    if best is None:
        return None
    score, crop_box, result = best
    candidates = result.get("candidates") or []
    if not candidates:
        return None
    top = dict(candidates[0])
    top["score"] = round(float(score), 3)
    top["box"] = crop_box
    top["method"] = result.get("method", "fingerprint")
    top["ms"] = result.get("ms", 0.0)
    return top


@router.get("/api/mm")
async def mm_get():
    """小地图范围/黄点当前位置（面板状态行用）。"""
    return JSONResponse(minimap.mm_info())


@router.get("/api/mm/setup")
async def mm_setup():
    """Return basic HUD setup in the shape shared with the minimap overlay."""
    cfg = _load_cfg()
    info = minimap.mm_info()
    frame = _current_frame()
    frame_size = _frame_size(frame) if frame is not None else info.get("frame_size")
    manual = _as_box(cfg.get("hud_box_manual"))
    if manual is not None and frame is not None:
        manual = _scale_box(manual, frame, cfg.get("hud_box_frame"))
    refined = info.get("hud") or manual
    map_id = str(cfg.get("map_id") or info.get("map_id") or "").strip()
    meta = load_minimap_meta(minimap_dir(map_id), map_id=map_id) if map_id else None
    overlay_info = {
        "mini_ok": bool(info.get("ok")),
        "mini_hud": refined,
        "mini_dot_norm": info.get("dot_norm"),
        "mini_view_norm": info.get("view"),
        "map_street": "",
        "map_name": (meta or {}).get("name", ""),
    }
    return JSONResponse({
        "ok": True,
        "available": True,
        "mode": "basic",
        "map_id": map_id,
        "cfg": {
            **cfg,
            "map_id": map_id,
            "hud_box_manual": manual,
            "hud_box_refined": refined,
            "hud_box_frame": frame_size,
        },
        "info": overlay_info,
        "setup": {"ready": refined is not None},
        "minimap": info,
    })


@router.get("/api/mm/dot")
async def mm_dot():
    info = minimap.mm_info()
    return JSONResponse({
        "ok": bool(info.get("ok")),
        "dot": info.get("dot_norm"),
        "view": info.get("view"),
        "hud": info.get("hud"),
        "px": info.get("px"),
        "map_id": info.get("map_id"),
        "source": info.get("source"),
        "conf": info.get("conf"),
    })


def _detect_hud_sync(body, *, identify=True, expected_map_id=None,
                     skip_if_unchanged=False, frame=None,
                     preserve_on_failure=False, min_score=0.0,
                     nonblocking=False):
    if nonblocking:
        if not _identify_lock.acquire(blocking=False):
            return JSONResponse({"ok": False, "busy": True, "retry": True,
                                 "msg": "地图识别正在进行中"}, status_code=200)
    else:
        _identify_lock.acquire()
    try:
        return _detect_hud_sync_locked(
            body, identify=identify, expected_map_id=expected_map_id,
            skip_if_unchanged=skip_if_unchanged, frame=frame,
            preserve_on_failure=preserve_on_failure, min_score=min_score)
    finally:
        _identify_lock.release()


def _detect_hud_sync_locked(body, *, identify=True, expected_map_id=None,
                            skip_if_unchanged=False, frame=None,
                            preserve_on_failure=False, min_score=0.0):
    cfg = _load_cfg()
    if frame is None:
        frame = _current_frame()
    if frame is None:
        return JSONResponse({"ok": False, "msg": "当前没有可用画面"}, status_code=400)
    frame_size = _frame_size(frame)
    previous_box = _scale_box(cfg.get("hud_box_manual"), frame,
                              cfg.get("hud_box_frame"))
    previous_size = _as_size(cfg.get("hud_box_frame"))
    same_size = (previous_size is not None
                 and abs(previous_size[0] - frame_size[0]) < 1
                 and abs(previous_size[1] - frame_size[1]) < 1)
    body = body or {}
    has_point = body.get("point") is not None
    if has_point:
        point = _as_point(body.get("point"))
        if point is None:
            return JSONResponse(
                {"ok": False, "msg": "指定的坐标无效"}, status_code=400)
        current_point = _scale_point(point, frame, body.get("frame"))
        seed = hud_seed_box_from_point(current_point, frame=frame)
    else:
        seed = hud_automatic_seed_box(frame)
        current_point = hud_automatic_seed_point(frame)
    if seed is None:
        return JSONResponse({"ok": False, "msg": "当前画面尺寸无效"},
                            status_code=400)
    refined = _as_box(refine_hud_content_box(
        frame, seed,
        scan_x=HUD_REF_SIZE[0] + 32,
        scan_y=HUD_REF_SIZE[1] + 32))
    if refined is None:
        return JSONResponse(
            {"ok": False, "msg": "左上角没有找到小地图白色边框"},
            status_code=400)
    if refined[2] - refined[0] < 80 or refined[3] - refined[1] < 40:
        return JSONResponse(
            {"ok": False, "msg": "识别出的左上角小地图区域太小"},
            status_code=400)
    match = None
    if identify:
        match = _identify_basic_map(frame, refined)
    matched_map_id = str(match.get("map_id") or "") if match else ""
    match_score = float(match.get("score") or 0.0) if match else 0.0
    if identify and (not matched_map_id or match_score < float(min_score)):
        if preserve_on_failure:
            return JSONResponse({
                "ok": False, "retry": True, "box": refined,
                "map_id": "", "match": match,
                "msg": "地图识别暂未命中，保留上一次匹配并重试",
            }, status_code=200)
        matched_map_id = ""
    if not identify:
        matched_map_id = str(expected_map_id or cfg.get("map_id") or "").strip()
    if (skip_if_unchanged and previous_box == refined and same_size
            and matched_map_id == str(cfg.get("map_id") or "").strip()):
        return JSONResponse({
            "ok": True, "box": refined, "source_box": seed,
            "point": [int(round(v)) for v in current_point],
            "frame": frame_size,
            "map_id": matched_map_id,
            "match": match,
            "automatic": not has_point,
            "unchanged": True,
        })
    cfg.update({
        "map_id": matched_map_id,
        "hud_box_manual": refined,
        "hud_box_refined": refined,
        "hud_box_frame": frame_size,
        "hud_seed_point": [int(round(v)) for v in current_point],
        "hud_seed_frame": frame_size,
    })
    try:
        _save_cfg(cfg)
    except OSError as exc:
        return JSONResponse({"ok": False, "msg": f"保存失败：{exc}"}, status_code=500)
    minimap.reload_profile()
    for listener in tuple(_hud_box_listeners):
        try:
            listener(refined, frame_size, map_id=matched_map_id)
        except Exception as exc:                               # noqa: BLE001
            print(f"[minimap] 同步导航框选失败：{exc}", flush=True)
    print(f"[minimap] 自动刷新 box={refined} point={[int(round(v)) for v in current_point]} "
          f"map={matched_map_id or '-'} automatic={not has_point}", flush=True)
    return JSONResponse({
        "ok": True, "box": refined, "source_box": seed,
        "point": [int(round(v)) for v in current_point],
        "frame": frame_size,
        "map_id": matched_map_id,
        "match": match,
        "automatic": not has_point,
        "unchanged": False,
    })


@router.post("/api/mm/detect_hud_box")
async def mm_detect_hud_box(request: Request):
    body = await request.json()
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "msg": "请求格式不正确"}, status_code=400)
    return await asyncio.to_thread(_detect_hud_sync, body)


def dynamic_check(frame):
    """共享帧触发的动态小地图复检，命中变化才更新配置和导航监听。"""
    response = _detect_hud_sync(
        {}, identify=True, skip_if_unchanged=True, frame=frame,
        preserve_on_failure=True, min_score=0.55, nonblocking=True)
    try:
        data = json.loads(response.body)
    except (ValueError, TypeError, AttributeError):
        return None
    return data if data.get("ok") else None


@router.post("/api/mm/hud_box")
async def mm_set_hud_box(body: dict = Body(...)):
    """Save or clear the basic minimap HUD box."""
    raw_box = body.get("box")
    if raw_box is None:
        with _identify_lock:
            cfg = _load_cfg()
            cfg.update({key: ("" if key == "map_id" else None)
                        for key in _HUD_CLEAR_KEYS})
            try:
                _save_cfg(cfg)
            except OSError as exc:
                return JSONResponse({"ok": False, "msg": f"保存失败：{exc}"},
                                    status_code=500)
            minimap.reload_profile()
            for listener in tuple(_hud_box_clear_listeners):
                try:
                    listener()
                except Exception as exc:                       # noqa: BLE001
                    print(f"[minimap] 同步导航清理失败：{exc}", flush=True)
            return JSONResponse({"ok": True, "cfg": cfg,
                                 "msg": "已删除小地图设置"})

    cfg = _load_cfg()
    frame = _current_frame()
    source_size = _as_size(body.get("frame"))
    box = _scale_box(raw_box, frame, source_size) if frame is not None else _as_box(raw_box)
    if box is None:
        return JSONResponse({"ok": False, "msg": "box 需要 [x0,y0,x1,y1]"},
                            status_code=400)
    frame_size = _frame_size(frame) if frame is not None else source_size
    cfg.update({
        "hud_box_manual": box,
        "hud_box_refined": None,
        "hud_box_frame": frame_size,
        "hud_seed_point": [int(round((box[0] + box[2]) / 2)),
                           int(round((box[1] + box[3]) / 2))],
        "hud_seed_frame": frame_size,
        "map_id": "",
    })
    try:
        _save_cfg(cfg)
    except OSError as exc:
        return JSONResponse({"ok": False, "msg": f"保存失败：{exc}"}, status_code=500)
    minimap.reload_profile()
    return JSONResponse({"ok": True, "box": box, "cfg": cfg,
                         "msg": "小地图区域已保存"})


@router.post("/api/mm/zone")
async def mm_set_zone(body: dict = Body(...)):
    """保存活动范围（只用 x1/x2，y 固定 0/1）；范围必须存在，不能清空。"""
    zone = body.get("zone")
    if isinstance(zone, list) and len(zone) == 4:
        try:
            zone = [max(0.0, min(1.0, float(v))) for v in zone]
        except (TypeError, ValueError):
            zone = []
    zone = botconfig._clamp_rect01(zone, [])
    if not zone:
        return JSONResponse({"error": "范围不能为空，请在小地图上重新圈选范围"}, status_code=400)
    cfg = botrun.game_bot.update_cfg({"mm_zone": zone})
    return JSONResponse({"ok": True, "zone": cfg["mm_zone"]})
