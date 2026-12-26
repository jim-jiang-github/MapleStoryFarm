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
    changed = False
    if "enabled" in payload or "on" in payload:
        enabled = payload.get("enabled", payload.get("on"))
        if enabled is None:
            return JSONResponse({"error": "缺少 enabled"}, status_code=400)
        partyinvite.set_enabled(bool(enabled))
        changed = True
    if "leave_below" in payload:
        try:
            partyinvite.set_leave_below(payload["leave_below"])
        except ValueError as e:
            return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)
        changed = True
    if "leave_minutes" in payload:
        try:
            partyinvite.set_leave_minutes(payload["leave_minutes"])
        except ValueError as e:
            return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)
        changed = True
    if not changed:
        return JSONResponse(
            {"error": "缺少 enabled、leave_below 或 leave_minutes"},
            status_code=400)
    return JSONResponse(partyinvite.status())


@router.post("/api/party-invite/join")
async def party_invite_join():
    return JSONResponse(partyinvite.join_once())


@router.post("/api/party-invite/leave")
async def party_invite_leave():
    return JSONResponse(partyinvite.leave_once())
