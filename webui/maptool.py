# -*- coding: utf-8 -*-
"""手动小地图标注工具：抓帧 → 框选 HUD → 白边吸附 → 匹配 nav/data 大地图。"""
from __future__ import annotations

import json
import os
import sys
import subprocess
import threading
import urllib.request
from pathlib import Path

import cv2
from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_WEBUI = Path(__file__).resolve().parent
if str(_WEBUI) not in sys.path:
    sys.path.insert(0, str(_WEBUI))
from infra import paths as apppaths                                          # noqa: E402
from nav.mapid import MapIdentifier                               # noqa: E402
from nav import wincap                                            # noqa: E402
from nav.minilocator import HUD_REF_SIZE, refine_hud_box           # noqa: E402

PAGE = Path(__file__).with_name("maptool.html")
CFG_FILE = apppaths.DATA_DIR / "navdbg.json"
MAP_DATA_DIR = ROOT / "mapdata"
MAP_FILES = ("annotations.json", "fullmap_nobg.png", "minimap.png")
router = APIRouter()
app = FastAPI(title="MapleStory Farm Map Tool", docs_url=None, redoc_url=None)
_mapid = None


def get_mapid():
    global _mapid
    if _mapid is None:
        _mapid = MapIdentifier(quiet=True)
        threading.Thread(target=_mapid._ensure_entries, daemon=True).start()
    return _mapid


def _load_cfg():
    try:
        return json.loads(CFG_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_cfg(cfg):
    tmp = CFG_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    os.replace(tmp, CFG_FILE)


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


def _sync_refined_box(box):
    box = [int(v) for v in box]
    cfg = _load_cfg()
    cfg["hud_box_manual"] = box
    _save_cfg(cfg)
    try:
        try:
            from . import navdebug as navdbg_module
        except ImportError:
            import navdebug as navdbg_module
        dbg = getattr(navdbg_module, "dbg", None)
        if dbg is not None and getattr(dbg, "grabber", None) is not None:
            with dbg.lock:
                dbg.cfg["hud_box_manual"] = box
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


def _has_new_format(map_id):
    d = MAP_DATA_DIR / str(map_id)
    return all((d / name).is_file() for name in MAP_FILES)


@router.get("/maptool", response_class=HTMLResponse)
async def page():
    return PAGE.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
async def index():
    return await page()


@router.get("/api/maptool/frame")
async def frame():
    hwnd = wincap.find_window()
    if not hwnd:
        return JSONResponse({"ok": False, "msg": "没有找到游戏窗口"}, status_code=400)
    try:
        img = wincap.grab_frame(hwnd)
    except Exception as e:                                # noqa: BLE001
        return JSONResponse({"ok": False, "msg": f"抓帧失败：{e}"}, status_code=400)
    if img is None:
        return JSONResponse({"ok": False, "msg": "抓帧失败"}, status_code=400)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return JSONResponse({"ok": False, "msg": "编码失败"}, status_code=500)
    return Response(
        content=buf.tobytes(), media_type="image/jpeg",
        headers={"X-Frame-W": str(img.shape[1]), "X-Frame-H": str(img.shape[0])})


@router.post("/api/maptool/match")
async def match(request: Request):
    d = await request.json()
    box = _as_box(d.get("box"))
    if box is None:
        return JSONResponse({"ok": False, "msg": "请先框选小地图深色内容区"}, status_code=400)
    hwnd = wincap.find_window()
    if not hwnd:
        return JSONResponse({"ok": False, "msg": "没有找到游戏窗口"}, status_code=400)
    try:
        img = wincap.grab_frame(hwnd)
    except Exception as e:                                # noqa: BLE001
        return JSONResponse({"ok": False, "msg": f"抓帧失败：{e}"}, status_code=400)
    if img is None:
        return JSONResponse({"ok": False, "msg": "抓帧失败"}, status_code=400)
    refined = _as_box(refine_hud_box(
        img, box,
        scan_x=HUD_REF_SIZE[0] + 32,
        scan_y=HUD_REF_SIZE[1] + 32))
    match_box = refined or box
    if match_box != box:
        _sync_refined_box(match_box)
    try:
        crop, _ = get_mapid().hud_crop(img, box=match_box, normalize=False)
        if crop is None:
            return JSONResponse({"ok": False, "msg": "框选区域太小，请包含完整小地图内容"}, status_code=400)
        r = get_mapid().identify(hud=crop, top_k=5)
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
                         "box": match_box, "source_box": box,
                         "refined": match_box != box})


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
        try:
            from . import navdebug as navdbg_module
        except ImportError:
            import navdebug as navdbg_module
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
    cfg["map_id"] = ""
    _save_cfg(cfg)
    try:
        try:
            from . import navdebug as navdbg_module
        except ImportError:
            import navdebug as navdbg_module
        if getattr(navdbg_module.dbg, "grabber", None) is not None:
            with navdbg_module.dbg.lock:
                navdbg_module.dbg.cfg["hud_box_manual"] = box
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

