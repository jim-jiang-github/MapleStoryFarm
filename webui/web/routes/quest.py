# -*- coding: utf-8 -*-
"""材料委托流程接口。"""
import asyncio

from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse

from runtime import quest


router = APIRouter()


@router.get("/api/quest/status")
async def quest_status():
    return JSONResponse(quest.status())


@router.post("/api/quest/run")
async def quest_run(payload: dict = Body(default={})):
    # 识别和真实点击会等待画面变化，放到线程里，避免阻塞其余 WebUI 接口。
    data = payload or {}
    arguments = [
        data.get("item"),
        data.get("loops", 1),
        data.get("human_mouse", True),
    ]
    if data.get("category") is not None:
        arguments.append(data.get("category"))
    try:
        result = await asyncio.to_thread(quest.run_once, *arguments)
    except ValueError as exc:
        return JSONResponse({"ok": False, "msg": str(exc)}, status_code=400)
    return JSONResponse(result)


@router.post("/api/quest/reset")
async def quest_reset():
    return JSONResponse({"ok": True, **quest.reset()})


@router.post("/api/quest/stop")
async def quest_stop():
    # 停止信号必须立刻返回；正在等待截图或点击的工作线程会自行退出。
    return JSONResponse({"ok": True, **quest.stop()})

