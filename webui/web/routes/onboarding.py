# -*- coding: utf-8 -*-
"""新手任务一键执行接口。"""
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from runtime import onboarding


router = APIRouter()


@router.get("/api/onboarding/status")
async def onboarding_status():
    return JSONResponse(onboarding.status())


@router.post("/api/onboarding/run")
async def onboarding_run():
    return JSONResponse(onboarding.run_once())


@router.post("/api/onboarding/reset")
async def onboarding_reset():
    return JSONResponse({"ok": True, **onboarding.reset()})
