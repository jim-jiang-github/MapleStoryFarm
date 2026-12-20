# -*- coding: utf-8 -*-
"""Import model and map resource packs from the WebUI."""
from __future__ import annotations

import threading
import zipfile

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from infra import model_catalog
from infra import resources
from vision import detector

router = APIRouter()

_IMPORT_LOCK = threading.Lock()
_IMPORT_STATE = {
    "active": False,
    "stage": "idle",
    "done": 0,
    "total": 0,
    "percent": 0,
    "msg": "",
}
_STAGE_RANGES = {
    "inspect": (20, 25),
    "extract": (25, 90),
    "install": (90, 99),
}
_STAGE_MESSAGES = {
    "inspect": "正在检查资源包…",
    "extract": "正在解压资源…",
    "install": "正在安装模型和地图…",
    "validate": "正在校验资源文件…",
}


def _stage_percent(stage, done, total):
    if stage == "idle":
        return 0
    if stage == "done":
        return 100
    if stage in _STAGE_RANGES:
        low, high = _STAGE_RANGES[stage]
        ratio = 0.0 if total <= 0 else max(0.0, min(1.0, done / total))
        return int(round(low + (high - low) * ratio))
    return 99


def _progress_snapshot():
    with _IMPORT_LOCK:
        return dict(_IMPORT_STATE)


def _begin_import():
    with _IMPORT_LOCK:
        if _IMPORT_STATE["active"]:
            return False
        _IMPORT_STATE.update({
            "active": True,
            "stage": "inspect",
            "done": 0,
            "total": 0,
            "percent": 20,
            "msg": _STAGE_MESSAGES["inspect"],
        })
        return True


def _set_import_progress(stage, done=0, total=0, msg=None):
    with _IMPORT_LOCK:
        _IMPORT_STATE.update({
            "active": True,
            "stage": stage,
            "done": max(0, int(done)),
            "total": max(0, int(total)),
            "percent": _stage_percent(stage, done, total),
            "msg": msg if msg is not None else _STAGE_MESSAGES.get(stage, ""),
        })


def _complete_import(message):
    with _IMPORT_LOCK:
        _IMPORT_STATE.update({
            "active": False,
            "stage": "done",
            "done": 1,
            "total": 1,
            "percent": 100,
            "msg": message,
        })


def _fail_import(message):
    with _IMPORT_LOCK:
        _IMPORT_STATE.update({
            "active": False,
            "stage": "error",
            "msg": message,
        })


def _deactivate_import():
    with _IMPORT_LOCK:
        _IMPORT_STATE["active"] = False


@router.get("/api/resources")
async def resource_status():
    status = resources.status()
    return JSONResponse({
        "ok": True,
        "ready": bool(status["ready"]),
        "status": status,
        "restart_required_for_mapdata": bool(status["mapdata"]["installed"]),
        "restart_required_for_navdata": bool(status["mapdata"]["navigation_maps"]),
    })


@router.get("/api/resources/import-progress")
async def resource_import_progress():
    return JSONResponse({"ok": True, **_progress_snapshot()})


@router.post("/api/resources/import")
async def resource_import(request: Request, file: UploadFile = File(...)):
    if not _begin_import():
        await file.close()
        return JSONResponse({
            "ok": False,
            "msg": "已有资源包正在导入，请等待当前导入完成。",
        }, status_code=409)

    def report(stage, done, total):
        _set_import_progress(stage, done, total)

    try:
        installed = await run_in_threadpool(resources.import_zip, file.file, report)
        _set_import_progress("validate", 0, 1)

        model_catalog.refresh()
        detector.invalidate_models()
        try:
            from runtime import lie
            lie.invalidate_model()
        except Exception:  # noqa: BLE001  lie module may be unavailable in slim tests
            pass

        status = resources.status()
        if installed["mapdata"] or installed["navdata"]:
            # Navigation availability is decided when the process imports the
            # feature module.  A pack installed after boot must trigger the
            # launcher's normal restart path instead of silently staying off.
            request.app.state.resources_ready_at_boot = False
        if status["ready"]:
            msg = "资源数据包已导入，全部必要文件校验通过。"
        else:
            msg = "资源数据包已导入，但仍有必要文件缺失，请检查缺失列表。"
        _complete_import(msg)
        return JSONResponse({
            "ok": True,
            "ready": bool(status["ready"]),
            "installed": installed,
            "status": status,
            "restart_required_for_mapdata": bool(installed["mapdata"]),
            "restart_required_for_navdata": bool(installed["navdata"]),
            "msg": msg,
        })
    except zipfile.BadZipFile:
        msg = "不是有效的 zip 文件"
        _fail_import(msg)
        return JSONResponse({"ok": False, "msg": msg}, status_code=400)
    except ValueError as exc:
        msg = str(exc)
        _fail_import(msg)
        return JSONResponse({"ok": False, "msg": msg}, status_code=400)
    except OSError as exc:
        msg = f"写入资源失败: {exc}"
        _fail_import(msg)
        return JSONResponse({"ok": False, "msg": msg}, status_code=500)
    except Exception as exc:  # noqa: BLE001  report archive and runtime failures to the UI
        msg = f"资源导入失败: {exc}"
        _fail_import(msg)
        return JSONResponse({"ok": False, "msg": msg}, status_code=500)
    finally:
        await file.close()
        _deactivate_import()
