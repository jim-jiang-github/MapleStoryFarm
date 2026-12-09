"""角色配置选择与运行时切换。"""

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from infra import paths, profile_runtime, profiles

router = APIRouter()


def _status():
    data = profiles.read(paths.DATA_ROOT)
    return {
        "active": paths.ACTIVE_PROFILE,
        "selected": data["selected"],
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
