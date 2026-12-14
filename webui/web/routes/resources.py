# -*- coding: utf-8 -*-
"""Import optional resource packs from the web UI."""
from __future__ import annotations

import zipfile

from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse

from infra import resources
from vision import detector

router = APIRouter()


@router.get("/api/resources")
async def resource_status():
    status = resources.status()
    return JSONResponse({
        "ok": True,
        "status": status,
        "restart_required_for_mapdata": bool(status["mapdata"]["installed"]),
    })


@router.post("/api/resources/import")
async def resource_import(file: UploadFile = File(...)):
    try:
        installed = resources.import_zip(file.file)
    except zipfile.BadZipFile:
        return JSONResponse({"ok": False, "msg": "\u4e0d\u662f\u6709\u6548\u7684 zip \u6587\u4ef6"}, status_code=400)
    except ValueError as exc:
        return JSONResponse({"ok": False, "msg": str(exc)}, status_code=400)
    except OSError as exc:
        return JSONResponse({"ok": False, "msg": f"\u5199\u5165\u8d44\u6e90\u5931\u8d25: {exc}"}, status_code=500)
    finally:
        await file.close()

    detector.invalidate_models()
    try:
        from runtime import lie
        lie.invalidate_model()
    except Exception:  # noqa: BLE001  lie module may be unavailable in slim tests
        pass

    msg = ("\u8d44\u6e90\u5df2\u5bfc\u5165\u3002\u6a21\u578b\u4e0b\u6b21\u68c0\u6d4b\u65f6\u751f\u6548\uff1b"
           "\u5730\u56fe\u6570\u636e\u9700\u91cd\u542f\u670d\u52a1\u540e\u751f\u6548\u3002")
    return JSONResponse({
        "ok": True,
        "installed": installed,
        "status": resources.status(),
        "restart_required_for_mapdata": bool(installed["mapdata"]),
        "msg": msg,
    })
