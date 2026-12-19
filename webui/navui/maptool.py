# -*- coding: utf-8 -*-
"""手动小地图标注工具：抓帧 → 框选 HUD → 白边吸附 → 匹配 nav/data 大地图。"""
from __future__ import annotations

import asyncio
import json
import math
import sys
import subprocess
import threading
import urllib.request
from pathlib import Path

import cv2
from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_WEBUI = Path(__file__).resolve().parents[1]
if str(_WEBUI) not in sys.path:
    sys.path.insert(0, str(_WEBUI))
from infra import jsonstore                                      # noqa: E402
from infra import paths as apppaths                                          # noqa: E402
from nav.mapdata import fullmap_path                             # noqa: E402
from nav.mapid import MapIdentifier                               # noqa: E402
from capture import screen                                       # noqa: E402
from nav.minilocator import (HUD_REF_SIZE, hud_seed_box_from_point,  # noqa: E402
                             refine_hud_content_box)

PAGE = _WEBUI / "maptool.html"
CFG_FILE = apppaths.DATA_DIR / "navdbg.json"
MAP_DATA_DIR = apppaths.mapdata_dir()
MAP_FILES = ("annotations.json", "minimap.png")
router = APIRouter()
app = FastAPI(title="MapleStory Farm Map Tool", docs_url=None, redoc_url=None)
_mapid = None


def reload_profile(cfg_file):
    global CFG_FILE
    CFG_FILE = cfg_file


def get_mapid():
    global _mapid
    if _mapid is None:
        _mapid = MapIdentifier(quiet=True)
        threading.Thread(target=_mapid._ensure_entries, daemon=True).start()
    return _mapid


def _load_cfg():
    return jsonstore.read_json(CFG_FILE, {})


def _save_cfg(cfg):
    jsonstore.write_json(CFG_FILE, cfg)


def _as_box(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x0, y0, x1, y1 = [int(round(float(v))) for v in value]
    except (TypeError, ValueError):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def _as_point(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        x, y = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)) or x < 0 or y < 0:
        return None
    return [x, y]


def _scale_point(point, frame, src_size):
    if not isinstance(src_size, (list, tuple)) or len(src_size) != 2:
        return point
    try:
        rw, rh = float(src_size[0]), float(src_size[1])
    except (TypeError, ValueError):
        return point
    h, w = frame.shape[:2]
    if rw <= 0 or rh <= 0 or (abs(rw - w) < 1 and abs(rh - h) < 1):
        return point
    return [point[0] * w / rw, point[1] * h / rh]


def _current_frame():
    """用 WebUI 当前帧，所有画面来源都走同一条链路。"""
    try:
        img = screen.grabber.snapshot()
    except Exception as e:  # noqa: BLE001
        return None, f"抓帧失败：{e}"
    if img is None:
        return None, "当前没有可用画面"
    return img, None


def _frame_size(frame):
    return [frame.shape[1], frame.shape[0]]


def _scale_box(box, frame, cfg):
    """框选是浏览器预览坐标，匹配时用当前帧尺寸换算。"""
    ref = cfg.get("hud_box_frame")
    if not isinstance(ref, (list, tuple)) or len(ref) != 2:
        return box
    try:
        rw, rh = float(ref[0]), float(ref[1])
    except (TypeError, ValueError):
        return box
    h, w = frame.shape[:2]
    if rw <= 0 or rh <= 0 or (abs(rw - w) < 1 and abs(rh - h) < 1):
        return box
    return _as_box([box[0] * w / rw, box[1] * h / rh,
                    box[2] * w / rw, box[3] * h / rh]) or box


def _sync_refined_box(box, *, seed_point=None, seed_frame=None, frame=None):
    box = [int(v) for v in box]
    cfg = _load_cfg()
    cfg["hud_box_manual"] = box
    if seed_point is not None:
        cfg["hud_seed_point"] = [int(round(v)) for v in seed_point]
        cfg["hud_seed_frame"] = ([int(v) for v in seed_frame]
                                 if seed_frame is not None else None)
    if frame is None:
        frame, err = _current_frame()
        if not err:
            cfg["hud_box_frame"] = _frame_size(frame)
    else:
        cfg["hud_box_frame"] = _frame_size(frame)
    _save_cfg(cfg)
    try:
        from navui import debugger as navdbg_module
        dbg = getattr(navdbg_module, "dbg", None)
        if dbg is not None and getattr(dbg, "grabber", None) is not None:
            with dbg.lock:
                dbg.cfg["hud_box_manual"] = box
                if seed_point is not None:
                    dbg.cfg["hud_seed_point"] = [int(round(v)) for v in seed_point]
                    dbg.cfg["hud_seed_frame"] = ([int(v) for v in seed_frame]
                                                 if seed_frame is not None else None)
                if dbg.nav is not None:
                    dbg.nav.set_hud_box(box)
            return
    except Exception:                                         # noqa: BLE001
        pass
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:8765/api/navdbg/hud_box",
            data=json.dumps({"box": box}).encode(), method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            if resp.status != 200:
                return
    except Exception:                                         # noqa: BLE001
        return


def _content_box_candidates(box):
    """从白框内边再向内收几档，给地图识别生成候选内容区。

    白框内边还包含一圈 HUD 底框；直接拿它匹配地图会识别成尺寸相近的
    其它地图。这里按实测的几种边框厚度生成候选，匹配时取置信度最高的。
    """
    x0, y0, x1, y1 = [int(v) for v in box]
    width, height = x1 - x0, y1 - y0
    if width <= 0 or height <= 0:
        return []

    def inset(span, fraction):
        if fraction <= 0:
            return 0
        return max(1, int(round(span * fraction)))

    variants = (
        (0.088, 0.018, 0.054),
        (0.100, 0.020, 0.075),
        (0.110, 0.010, 0.020),
        (0.100, 0.020, 0.050),
        (0.080, 0.040, 0.040),
        (0.120, 0.000, 0.030),
        (0.060, 0.020, 0.060),
        (0.100, 0.060, 0.075),
    )
    out = []
    seen = set()
    for top_frac, bottom_frac, side_frac in variants:
        dx = inset(width, side_frac)
        dy_top = inset(height, top_frac)
        dy_bottom = inset(height, bottom_frac)
        candidate = [x0 + dx, y0 + dy_top,
                     x1 - dx, y1 - dy_bottom]
        if (candidate[2] - candidate[0] < max(60, width * 0.45)
                or candidate[3] - candidate[1] < max(40, height * 0.45)):
            continue
        key = tuple(candidate)
        if key in seen:
            continue
        seen.add(key)
        out.append(candidate)
    return out


def _identify_best_crop(frame, box, mapid=None, stop_at=0.80):
    """在白框内边和几档内容区里选地图匹配置信度最高的裁剪。"""
    identifier = mapid or get_mapid()
    best = None
    for candidate in [list(box)] + _content_box_candidates(box):
        crop, _ = identifier.hud_crop(frame, box=candidate, normalize=False)
        if crop is None:
            continue
        result = identifier.identify(hud=crop, top_k=3)
        candidates = result.get("candidates") or []
        score = float(candidates[0].get("conf") or 0.0) if candidates else 0.0
        if best is None or score > best[0]:
            best = (score, candidate, result)
        if score >= stop_at:
            break
    return best


def _has_new_format(map_id):
    d = MAP_DATA_DIR / str(map_id)
    return (all((d / name).is_file() for name in MAP_FILES)
            and fullmap_path(d).is_file())


@router.get("/maptool", response_class=HTMLResponse)
async def page():
    return PAGE.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
async def index():
    return await page()


@router.get("/api/maptool/frame")
async def frame():
    img, err = _current_frame()
    if err:
        return JSONResponse({"ok": False, "msg": err}, status_code=400)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return JSONResponse({"ok": False, "msg": "编码失败"}, status_code=500)
    return Response(
        content=buf.tobytes(), media_type="image/jpeg",
        headers={"X-Frame-W": str(img.shape[1]), "X-Frame-H": str(img.shape[0])})


def _detect_hud_box_sync(d):
    cfg = _load_cfg()
    has_point = d.get("point") is not None
    raw_point = d.get("point") if has_point else cfg.get("hud_seed_point")
    point = _as_point(raw_point)
    if point is None:
        return JSONResponse(
            {"ok": False, "msg": "请先在预览画面上点选小地图内部位置"}, status_code=400)
    src_size = d.get("frame") if has_point else cfg.get("hud_seed_frame")
    if not has_point and src_size is None:
        src_size = cfg.get("hud_box_frame")
    img, err = _current_frame()
    if err:
        return JSONResponse({"ok": False, "msg": err}, status_code=400)
    current_point = _scale_point(point, img, src_size)
    seed = hud_seed_box_from_point(current_point, frame=img)
    if seed is None:
        return JSONResponse({"ok": False, "msg": "点选位置不在当前画面内"}, status_code=400)
    frame_size = _frame_size(img)
    refined = _as_box(refine_hud_content_box(
        img, seed,
        scan_x=HUD_REF_SIZE[0] + 32,
        scan_y=HUD_REF_SIZE[1] + 32))
    if refined is None:
        return JSONResponse(
            {"ok": False, "msg": "没有找到小地图白色边框，请点在深色地图内容区"}, status_code=400)
    if refined[2] - refined[0] < 80 or refined[3] - refined[1] < 40:
        return JSONResponse(
            {"ok": False, "msg": "识别出的区域太小，请点在深色地图内容区"}, status_code=400)
    _sync_refined_box(refined, seed_point=current_point,
                      seed_frame=frame_size, frame=img)
    return JSONResponse({"ok": True, "box": refined, "source_box": seed,
                         "point": [int(round(v)) for v in current_point],
                         "frame": frame_size})


@router.post("/api/maptool/detect_hud_box")
async def detect_hud_box(request: Request):
    d = await request.json()
    if not isinstance(d, dict):
        return JSONResponse({"ok": False, "msg": "请求格式不正确"}, status_code=400)
    return await asyncio.to_thread(_detect_hud_box_sync, d)


def _match_sync(d):
    box = _as_box(d.get("box"))
    if box is None:
        return JSONResponse({"ok": False, "msg": "请先框选小地图深色内容区"}, status_code=400)
    img, err = _current_frame()
    if err:
        return JSONResponse({"ok": False, "msg": err}, status_code=400)
    cfg = _load_cfg()
    box = _scale_box(box, img, cfg)
    refined = _as_box(refine_hud_content_box(
        img, box,
        scan_x=HUD_REF_SIZE[0] + 32,
        scan_y=HUD_REF_SIZE[1] + 32))
    match_box = refined or box
    if match_box != box:
        _sync_refined_box(match_box)
    cfg["hud_box_frame"] = _frame_size(img)
    _save_cfg(cfg)
    try:
        best = _identify_best_crop(img, match_box)
        if best is None:
            return JSONResponse({"ok": False, "msg": "框选区域太小，请包含完整小地图内容"}, status_code=400)
        _, identify_box, r = best
        auto_ok = bool(r.get("ok"))
        candidates = r.get("candidates") or []
        if candidates:
            r["ok"] = True
            r["auto_accepted"] = auto_ok
            if not auto_ok:
                best = candidates[0]
                r["msg"] = (f"最高分候选 {best['map_id']}（{best['conf']:.1%}）"
                            "未达自动确认阈值，请手动确认后应用")
    except Exception as e:                                    # noqa: BLE001
        return JSONResponse({"ok": False, "msg": f"识别失败：{e}"}, status_code=500)
    return JSONResponse({"ok": bool(r.get("candidates")), "result": r,
                         "box": match_box, "identify_box": identify_box,
                         "source_box": box, "refined": match_box != box})


@router.post("/api/maptool/match")
async def match(request: Request):
    d = await request.json()
    if not isinstance(d, dict):
        return JSONResponse({"ok": False, "msg": "请求格式不正确"}, status_code=400)
    return await asyncio.to_thread(_match_sync, d)


@router.get("/api/maptool/maps")
async def maps():
    out = []
    if MAP_DATA_DIR.is_dir():
        for d in MAP_DATA_DIR.iterdir():
            if not d.is_dir():
                continue
            if not _has_new_format(d.name):
                continue
            name = ""
            try:
                name = json.loads((d / "annotations.json").read_text(encoding="utf-8")).get("name", "")
            except (OSError, json.JSONDecodeError):
                pass
            out.append({"id": d.name, "name": name})
    cfg = _load_cfg()
    return JSONResponse({"ok": True, "maps": out,
                         "hud_box": cfg.get("hud_box_manual"),
                         "map_id": cfg.get("map_id")})


@router.post("/api/maptool/apply")
async def apply(request: Request):
    d = await request.json()
    mid = str(d.get("map_id") or "").strip()
    if not mid:
        return JSONResponse({"ok": False, "msg": "map_id 不能为空"})
    if not _has_new_format(mid):
        return JSONResponse({"ok": False, "msg": f"地图 {mid} 缺少新格式三文件数据"})
    cfg = _load_cfg()
    cfg["map_id"] = mid
    _save_cfg(cfg)
    msg = "已写入导航配置"
    same_process = False
    try:
        from navui import debugger as navdbg_module
        same_process = getattr(navdbg_module.dbg, "grabber", None) is not None
        if same_process:
            with navdbg_module.dbg.lock:
                ok, switch_msg = navdbg_module.dbg.set_map(mid)
            if ok:
                msg = "已切换地图"
            else:
                msg = f"已写入配置，但导航侧暂未切换：{switch_msg}"
    except Exception:                                        # noqa: BLE001
        msg = "已写入导航配置；导航服务启动后会读取"
    if not same_process:
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:8765/api/navdbg/map",
                data=json.dumps({"map_id": mid}).encode(), method="POST",
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                if resp.status != 200:
                    msg += "，但导航服务返回非 200"
        except Exception:                                    # noqa: BLE001
            msg += "，导航服务未启动也没关系，启动后会读取此地图"
    return JSONResponse({"ok": True, "map_id": mid, "msg": msg})


@router.post("/api/maptool/hud_box")
async def set_hud_box(request: Request):
    d = await request.json()
    box = d.get("box")
    if box is not None:
        box = _as_box(box)
        if box is None:
            return JSONResponse({"ok": False, "msg": "box 需要 [x0,y0,x1,y1]"})
    cfg = _load_cfg()
    cfg["hud_box_manual"] = box
    if box is None:
        cfg["hud_seed_point"] = None
        cfg["hud_seed_frame"] = None
    cfg["map_id"] = ""
    _save_cfg(cfg)
    try:
        from navui import debugger as navdbg_module
        if getattr(navdbg_module.dbg, "grabber", None) is not None:
            with navdbg_module.dbg.lock:
                navdbg_module.dbg.cfg["hud_box_manual"] = box
                if box is None:
                    navdbg_module.dbg.cfg["hud_seed_point"] = None
                    navdbg_module.dbg.cfg["hud_seed_frame"] = None
                navdbg_module.dbg.cfg["map_id"] = ""
                navdbg_module.dbg._halt("重新框选小地图，等待重新匹配")
                navdbg_module.dbg.nav = None
                navdbg_module.dbg.graph = None
                navdbg_module.dbg.ov = None
                navdbg_module.dbg.stab = None
                navdbg_module.dbg.steps = []
                navdbg_module.dbg.ids = []
                navdbg_module.dbg.step_i = 0
                navdbg_module.dbg.route = None
                navdbg_module.dbg.trail.clear()
                navdbg_module.dbg._auto_plan_done = False
                navdbg_module.dbg.goal = None
                navdbg_module.dbg.err = "已保存框选，请重新匹配地图"
    except Exception:                                        # noqa: BLE001
        pass
    return JSONResponse({"ok": True, "box": box, "msg": "已保存框选，请重新匹配地图"})


app.include_router(router)

get_mapid()

