# -*- coding: utf-8 -*-
"""组队邀请自动接受与退出组队接口。"""
from fastapi import Body
from fastapi.responses import JSONResponse
from fastapi import APIRouter

from runtime import partyinvite

router = APIRouter()


@router.get("/api/party-invite/status")
async def party_invite_status():
    return JSONResponse(partyinvite.status())


@router.post("/api/party-invite/set")
async def party_invite_set(payload: dict = Body(...)):
    enabled = payload.get("enabled")
    if enabled is None:
        enabled = payload.get("on")
    if enabled is None:
        return JSONResponse({"error": "缺少 enabled"}, status_code=400)
    return JSONResponse(partyinvite.set_enabled(bool(enabled)))


@router.post("/api/party-invite/join")
async def party_invite_join():
    return JSONResponse(partyinvite.join_once())


@router.post("/api/party-invite/leave")
async def party_invite_leave():
    return JSONResponse(partyinvite.leave_once())
