"""循环刷怪配置与控制接口。"""
from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse

from runtime import farm_cycle

router = APIRouter()


def _controller():
    ctl = farm_cycle.controller
    if ctl is None:
        raise RuntimeError("循环协调器尚未装配")
    return ctl


@router.get("/api/farm-cycle")
async def get_farm_cycle():
    try:
        ctl = _controller()
        return JSONResponse({"ok": True, "config": ctl.config(),
                             "state": ctl.state()})
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)}, status_code=503)


@router.post("/api/farm-cycle/config")
async def set_farm_cycle_config(payload: dict = Body(default=None)):
    try:
        data = dict(payload or {})
        cfg = _controller().set_config(data.get("areas") or [])
        return JSONResponse({"ok": True, "config": cfg})
    except ValueError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=409)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)


@router.post("/api/farm-cycle/start")
async def start_farm_cycle():
    try:
        ok, msg = _controller().start()
        return JSONResponse({"ok": ok, "error": "" if ok else msg,
                             "state": _controller().state()},
                            status_code=200 if ok else 409)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)}, status_code=503)


@router.post("/api/farm-cycle/stop")
async def stop_farm_cycle():
    try:
        return JSONResponse({"ok": True,
                             "state": _controller().stop("已手动停止循环")})
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)}, status_code=503)
