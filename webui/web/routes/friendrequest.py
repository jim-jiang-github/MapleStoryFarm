# -*- coding: utf-8 -*-
"""好友申请自动同意接口。"""
from fastapi import Body
from fastapi.responses import JSONResponse
from fastapi import APIRouter

from runtime import friendrequest

router = APIRouter()


@router.get("/api/friend-request/status")
async def friend_request_status():
    return JSONResponse(friendrequest.status())


@router.post("/api/friend-request/set")
async def friend_request_set(payload: dict = Body(...)):
    if "enabled" not in payload and "on" not in payload:
        return JSONResponse({"error": "缺少 enabled"}, status_code=400)
    enabled = payload.get("enabled", payload.get("on"))
    if enabled is None:
        return JSONResponse({"error": "缺少 enabled"}, status_code=400)
    return JSONResponse(friendrequest.set_enabled(bool(enabled)))


@router.post("/api/friend-request/accept")
async def friend_request_accept():
    return JSONResponse(friendrequest.accept_once())
