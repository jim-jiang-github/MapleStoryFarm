# -*- coding: utf-8 -*-
"""Bark 推送配置接口。"""
from __future__ import annotations

from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse

from runtime import push_service


router = APIRouter()


@router.get("/api/push")
async def push_get():
    return JSONResponse(push_service.status())


@router.post("/api/push/set")
async def push_set(payload: dict = Body(...)):
    try:
        result = push_service.configure(payload)
    except (TypeError, ValueError) as exc:
        return JSONResponse({"ok": False, "msg": str(exc)}, status_code=400)
    except OSError as exc:
        return JSONResponse(
            {"ok": False, "msg": f"保存推送设置失败: {exc}"}, status_code=500)
    return JSONResponse(result)
