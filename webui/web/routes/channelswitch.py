# -*- coding: utf-8 -*-
"""游戏内切换频道接口。"""
from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse

from runtime import channelswitch


router = APIRouter()


@router.get("/api/channel-switch/status")
async def channel_switch_status():
    return JSONResponse(channelswitch.status())


@router.post("/api/channel-switch/set")
async def channel_switch_set(payload: dict = Body(...)):
    channel = (payload or {}).get("channel")
    if channel is None:
        return JSONResponse({"ok": False, "msg": "缺少 channel"}, status_code=400)
    try:
        updated = channelswitch.configure(channel)
    except ValueError as e:
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)
    return JSONResponse({"ok": True, **updated})


@router.post("/api/channel-switch/switch")
async def channel_switch_switch(payload: dict = Body(default={})):
    channel = (payload or {}).get("channel")
    return JSONResponse(channelswitch.switch_once(channel))


