# -*- coding: utf-8 -*-
"""测谎仪接口：状态、开关/参数、手动启停、日志。"""
from fastapi import Body
from fastapi.responses import JSONResponse
from fastapi import APIRouter

from runtime import lie

router = APIRouter()


@router.get("/api/lie/status")
async def lie_status():
    return JSONResponse(lie.status())


@router.post("/api/lie/set")
async def lie_set(payload: dict = Body(...)):
    return JSONResponse(lie.set_config(payload or {}))


@router.post("/api/lie/start")
async def lie_start(force: int = 1):
    # 前端「启动测谎」主要用于测试：默认强制触发，跳过开始画面等待。
    return JSONResponse(lie.start_tracker("前端启动", force=bool(force)))


@router.post("/api/lie/stop")
async def lie_stop():
    return JSONResponse(lie.stop_tracker())


@router.post("/api/lie/release_mouse")
async def lie_release_mouse():
    """Yield mouse control while tracking and evidence capture continue."""
    return JSONResponse(lie.release_mouse())


@router.get("/api/lie/log")
async def lie_log(clear: int = 0):
    lines = lie.recent_log()
    if clear:
        lie.clear_log()
    return JSONResponse({"lines": lines, "file": str(lie.LOG_FILE), "cleared": bool(clear)})
