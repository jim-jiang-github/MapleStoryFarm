# -*- coding: utf-8 -*-
"""锁屏手动解锁接口。密码只写不读，状态接口不返回密码。"""
import asyncio

from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse

from runtime import autounlock


router = APIRouter()


@router.get("/api/autounlock/status")
async def autounlock_status():
    return JSONResponse(autounlock.status())


@router.post("/api/autounlock/set")
async def autounlock_set(payload: dict = Body(...)):
    data = payload or {}
    # enabled 只用于兼容旧页面请求，后端不会再启动任何自动解锁。
    if not any(key in data for key in ("enabled", "password")):
        return JSONResponse(
            {"ok": False, "msg": "缺少 enabled 或 password"},
            status_code=400)
    try:
        updated = autounlock.configure(
            enabled=data.get("enabled"),
            password=data.get("password"),
        )
    except ValueError as e:
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)
    return JSONResponse({"ok": True, **updated})


@router.post("/api/autounlock/unlock")
async def autounlock_unlock():
    # 解锁包含多段等待和真实输入，不能同步阻塞事件循环，否则页面既看不到
    # 过程状态，也会在等待验证期间被误认为整个服务卡死。
    return JSONResponse(await asyncio.to_thread(autounlock.unlock_now))
