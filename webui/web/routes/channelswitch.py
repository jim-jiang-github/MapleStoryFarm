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
    data = payload or {}
    channel = data.get("channel")
    human_mouse = data.get("human_mouse")
    if channel is None and human_mouse is None:
        return JSONResponse({"ok": False, "msg": "缺少频道设置"}, status_code=400)
    try:
        updated = channelswitch.configure(channel, human_mouse)
    except ValueError as e:
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)
    return JSONResponse({"ok": True, **updated})


@router.post("/api/channel-switch/switch")
async def channel_switch_switch(payload: dict = Body(default={})):
    data = payload or {}
    arguments = []
    if "channel" in data:
        arguments.append(data.get("channel"))
    if "human_mouse" in data:
        if not arguments:
            arguments.append(None)
        arguments.append(data.get("human_mouse"))
    return JSONResponse(channelswitch.switch_once(*arguments))


