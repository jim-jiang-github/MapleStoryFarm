# -*- coding: utf-8 -*-
"""小地图限位接口。"""
from fastapi import Body
from fastapi.responses import Response, JSONResponse
from fastapi import APIRouter

from capture import screen
from runtime import botrun
from vision import minimap
from vision import render
from bot import config as botconfig

router = APIRouter()


@router.get("/api/mm")
async def mm_get():
    """小地图限位：范围/小地图框/黄点当前位置（面板状态行用）。"""
    return JSONResponse(minimap.mm_info())


@router.post("/api/mm/box")
async def mm_set_box(body: dict = Body(...)):
    """设置小地图在画面上的位置（归一化 x1,y1,x2,y2）。换了框黄点跟踪重置。"""
    box = botconfig._clamp_rect01(body.get("box"), list(botconfig.DEFAULTS["mm_box"]))
    cfg = botrun.game_bot.update_cfg({"mm_box": box})
    return JSONResponse({"ok": True, "box": cfg["mm_box"]})


@router.post("/api/mm/zone")
async def mm_set_zone(body: dict = Body(...)):
    """圈/清活动范围（在 mm_box 里归一化 x1,y1,x2,y2；空数组 = 关掉限位）。"""
    zone = body.get("zone")
    if isinstance(zone, list) and len(zone) == 4:
        # 在整帧预览上拖的框经常比小地图框大一圈（手抖出界几个像素很正常）：
        # 先裁剪进小地图框再校验。以前一出界 _clamp_rect01 就整个判废存成空，
        # 接口还回 ok:true、页面弹「已保存」——实际存了个空范围，状态永远
        # 「未启用」，看着就是保存不生效。
        try:
            zone = [max(0.0, min(1.0, float(v))) for v in zone]
        except (TypeError, ValueError):
            zone = []
    zone = botconfig._clamp_rect01(zone, [])
    if body.get("zone") and not zone:
        return JSONResponse({"error": "范围拖太小或没圈到小地图上，重圈一次"}, status_code=400)
    cfg = botrun.game_bot.update_cfg({"mm_zone": zone})
    return JSONResponse({"ok": True, "zone": cfg["mm_zone"]})


@router.get("/api/mm/crop")
async def mm_crop():
    """当前小地图那块的截图（面板圈范围弹窗里当底图画框）。"""
    cfg, _ = botrun.game_bot.snapshot()
    box = cfg.get("mm_box") or []
    if not screen.grabber.window_found or len(box) != 4:
        return JSONResponse({"detail": "没有画面，先开一次游戏窗口"}, status_code=400)
    frame = screen.grabber.snapshot()
    r = minimap._mm_box_px(box, frame)
    if r is None:
        return JSONResponse({"detail": "小地图框太小，先调一下「小地图框」"}, status_code=400)
    x1, y1, x2, y2 = r
    jpg = render.encode(frame[y1:y2, x1:x2])
    return Response(content=jpg, media_type="image/jpeg")
