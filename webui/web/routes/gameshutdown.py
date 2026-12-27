# -*- coding: utf-8 -*-
"""定时结束游戏接口。"""
from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse

from runtime import gameshutdown


router = APIRouter()


@router.get("/api/game-shutdown/status")
async def game_shutdown_status():
    return JSONResponse(gameshutdown.status())


@router.post("/api/game-shutdown/set")
async def game_shutdown_set(payload: dict = Body(...)):
    data = payload or {}
    if data.get("enabled") is False or data.get("minutes") is None:
        return JSONResponse(gameshutdown.cancel())
    try:
        return JSONResponse(gameshutdown.configure(data.get("minutes")))
    except ValueError as e:
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)
