# -*- coding: utf-8 -*-
"""新手任务一键执行接口。"""
import asyncio

from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse

from runtime import onboarding


router = APIRouter()


@router.get("/api/onboarding/status")
async def onboarding_status():
    return JSONResponse(onboarding.status())


@router.post("/api/onboarding/run")
async def onboarding_run(payload: dict = Body(default={})):
    # 任务包含多轮截图、匹配和真实输入等待；放到线程里，避免整个 WebUI
    # 在运行期间无法刷新状态和预览画面。
    task = str((payload or {}).get("task") or "").strip().lower() or None
    return JSONResponse(await asyncio.to_thread(onboarding.run_once, task))


@router.post("/api/onboarding/reset")
async def onboarding_reset():
    return JSONResponse({"ok": True, **onboarding.reset()})
