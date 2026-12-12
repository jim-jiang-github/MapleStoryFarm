"""角色配置选择与运行时切换。"""

import uuid

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from infra import paths, profile_runtime, profiles

router = APIRouter()
restart_service = None
instance_id = uuid.uuid4().hex


def _status():
    data = profiles.read(paths.DATA_ROOT)
    return {
        "active": paths.ACTIVE_PROFILE,
        "selected": data["selected"],
        "instance": instance_id,
        "profiles": [
            {"id": key, "name": name} for key, name in data["profiles"].items()
        ],
    }


def _status_with_stopped(stopped):
    data = _status()
    data["stopped"] = stopped or []
    return data


@router.get("/api/profiles")
async def list_profiles():
    return JSONResponse(_status())


@router.post("/api/profiles")
async def create_profile(payload: dict):
    try:
        name = payload.get("name")
        if not isinstance(name, str):
            return JSONResponse({"error": "请输入角色名称"}, status_code=400)
        profile_id = profiles.create(paths.DATA_ROOT, name)
        stopped = profile_runtime.switch_profile(profile_id)
        return JSONResponse(_status_with_stopped(stopped))
    except profile_runtime.ProfileSwitchBusy as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)
    except OSError as exc:
        return JSONResponse({"error": f"保存角色失败: {exc}"}, status_code=500)


@router.post("/api/profiles/select")
async def select_profile(payload: dict):
    try:
        profile_id = payload.get("id")
        if not isinstance(profile_id, str):
            return JSONResponse({"error": "请选择角色"}, status_code=400)
        stopped = profile_runtime.switch_profile(profile_id)
        return JSONResponse(_status_with_stopped(stopped))
    except profile_runtime.ProfileSwitchBusy as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)
    except OSError as exc:
        return JSONResponse({"error": f"保存角色选择失败: {exc}"}, status_code=500)


@router.post("/api/profiles/delete")
async def delete_profile(payload: dict):
    try:
        profile_id = payload.get("id")
        if not isinstance(profile_id, str):
            return JSONResponse({"error": "请选择要删除的角色"}, status_code=400)
        stopped = profile_runtime.delete_profile(profile_id)
        return JSONResponse(_status_with_stopped(stopped))
    except profile_runtime.ProfileSwitchBusy as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)
    except OSError as exc:
        return JSONResponse({"error": f"删除角色失败: {exc}"}, status_code=500)


@router.post("/api/service/restart")
async def restart(request: Request):
    from navui import feature as navfeature
    from runtime import botrun

    if restart_service is None:
        return JSONResponse({"error": "当前启动方式不支持重启"}, status_code=503)
    cfg, _ = botrun.game_bot.snapshot()
    if cfg["on"] or cfg.get("auto_supplies"):
        return JSONResponse({"error": "请先停止挂机和自动补给"}, status_code=409)
    if navfeature.available:
        dbg = navfeature.navdbg.dbg
        with dbg.lock:
            if dbg.mode != "idle" or dbg.auto_run or dbg.calib["running"]:
                return JSONResponse({"error": "请先停止寻路和标定"}, status_code=409)
    request.app.state.restart_pending = True
    try:
        restart_service()
    except Exception:
        request.app.state.restart_pending = False
        raise
    return JSONResponse({"ok": True})
