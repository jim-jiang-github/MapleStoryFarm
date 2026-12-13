# -*- coding: utf-8 -*-
"""升级技能提示自动确认接口。"""
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from runtime import upgrade

router = APIRouter()


@router.get("/api/upgrade/status")
async def upgrade_status():
    return JSONResponse(upgrade.status())
