# -*- coding: utf-8 -*-
"""死亡复活方式接口。"""
from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse

from runtime import revive


router = APIRouter()


@router.get("/api/revive/status")
async def revive_status():
    return JSONResponse(revive.status())


@router.post("/api/revive/set")
async def revive_set(payload: dict = Body(...)):
    if not revive.ENABLED:
        return JSONResponse({"ok": False, "msg": "死亡复活功能已暂时屏蔽",
                             **revive.status()})
    mode = (payload or {}).get("mode")
    if mode is None:
        return JSONResponse(
            {"ok": False, "msg": "缺少 mode"}, status_code=400)
    try:
        updated = revive.configure(mode=str(mode))
    except ValueError as e:
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)
    return JSONResponse({"ok": True, **updated})
