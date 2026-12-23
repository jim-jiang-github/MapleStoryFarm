# -*- coding: utf-8 -*-
"""测谎仪接口：状态、开关/参数、手动启停、日志。"""
from fastapi import Body
from fastapi.responses import FileResponse, JSONResponse
from fastapi import APIRouter
from starlette.concurrency import run_in_threadpool

from runtime import lie
from runtime import lie_validation

router = APIRouter()


@router.get("/api/lie/status")
async def lie_status():
    return JSONResponse(lie.status())


@router.get("/api/lie/escape-event")
async def lie_escape_event():
    """WebUI 轻量轮询：有新的全局 Esc 事件时触发按钮高亮。"""
    return JSONResponse(lie.escape_event())


@router.post("/api/lie/set")
async def lie_set(payload: dict = Body(...)):
    return JSONResponse(lie.set_config(payload or {}))


@router.post("/api/lie/start")
async def lie_start(force: int = 1):
    # 前端「启动测谎」主要用于测试：默认强制触发，跳过开始画面等待。
    return JSONResponse(lie.start_tracker("前端启动", force=bool(force)))


@router.post("/api/lie/stop")
async def lie_stop():
    return JSONResponse(lie.stop_tracker())


@router.post("/api/lie/benchmark")
async def lie_benchmark(payload: dict = Body(default={})):
    """采集所选测谎模型在当前设备上的真实推理帧率与波动。"""
    data = payload or {}
    result = await run_in_threadpool(
        lie.benchmark_model, data.get("model_mode"), data.get("seconds", 10.0)
    )
    return JSONResponse(result, status_code=200 if result.get("ok") else 400)


@router.post("/api/lie/release_mouse")
async def lie_release_mouse():
    """Yield mouse control while tracking and evidence capture continue."""
    return JSONResponse(lie.release_mouse())


@router.get("/api/lie/log")
async def lie_log(clear: int = 0):
    lines = lie.recent_log()
    if clear:
        lie.clear_log()
    return JSONResponse({"lines": lines, "file": str(lie.active_log_file()), "cleared": bool(clear)})

@router.get("/api/lie/validation/config")
async def lie_validation_config():
    return JSONResponse(lie_validation.config())


@router.get("/api/lie/validation/sessions")
async def lie_validation_sessions(root: str = "", weights: str = ""):
    try:
        return JSONResponse({"ok": True, "sessions": lie_validation.list_sessions(root, weights)})
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "msg": str(e), "sessions": []}, status_code=400)


@router.post("/api/lie/validation/run")
async def lie_validation_run(payload: dict = Body(...)):
    data = payload or {}
    result = lie_validation.start_validation(
        data.get("root", ""), data.get("weights", ""), data.get("folders")
    )
    return JSONResponse(result, status_code=200 if result.get("ok") else 400)


@router.get("/api/lie/validation/status")
async def lie_validation_status():
    return JSONResponse(lie_validation.status())


@router.get("/api/lie/validation/report")
async def lie_validation_report():
    return JSONResponse({"report": lie_validation.latest_report()})


@router.get("/api/lie/validation/video/{name}")
async def lie_validation_video(name: str):
    path = lie_validation.video_path(name)
    if path is None:
        return JSONResponse({"ok": False, "msg": "视频不存在"}, status_code=404)
    return FileResponse(str(path), media_type="video/mp4", filename=path.name)
