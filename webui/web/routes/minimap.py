# -*- coding: utf-8 -*-
"""小地图范围线接口。小地图框已经移除，黄点来自导航定位。"""
from fastapi import Body
from fastapi.responses import JSONResponse
from fastapi import APIRouter

from runtime import botrun
from vision import minimap
from bot import config as botconfig

router = APIRouter()


@router.get("/api/mm")
async def mm_get():
    """小地图范围/黄点当前位置（面板状态行用）。"""
    return JSONResponse(minimap.mm_info())


@router.post("/api/mm/zone")
async def mm_set_zone(body: dict = Body(...)):
    """圈/清活动范围（只用 x1/x2，y 固定 0/1）。"""
    zone = body.get("zone")
    if isinstance(zone, list) and len(zone) == 4:
        try:
            zone = [max(0.0, min(1.0, float(v))) for v in zone]
        except (TypeError, ValueError):
            zone = []
    zone = botconfig._clamp_rect01(zone, [])
    if body.get("zone") and not zone:
        return JSONResponse({"error": "范围拖太小或没圈到小地图上，重圈一次"}, status_code=400)
    cfg = botrun.game_bot.update_cfg({"mm_zone": zone})
    return JSONResponse({"ok": True, "zone": cfg["mm_zone"]})
