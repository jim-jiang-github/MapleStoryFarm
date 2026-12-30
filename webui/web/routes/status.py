# -*- coding: utf-8 -*-
"""运行状态接口：/api/stats、/api/startup、/api/motion。"""
import os
import time

from fastapi.responses import JSONResponse, Response
from fastapi import APIRouter, Body, Request

from infra import launcher
from infra import paths as apppaths
from capture import screen
from capture import window
from runtime import botrun, lie, reconnect
from runtime import autounlock
from runtime import priority
from vision import charfinder
from vision import detector
from vision import minimap
from vision import motion
from vision import render
from vision import statusbars
import bot as botmod
from navui import feature as navfeature

router = APIRouter()

# 同一个服务进程内保持不变；页面刷新不会重复计入“启动耗时”样本。
_APP_INSTANCE = f"{os.getpid()}-{time.time_ns()}"


def launch_mode_for(app):
    """返回当前服务进程已经选定的启动方式。"""
    mode = getattr(app.state, "launch_mode", "")
    return mode if mode in launcher.MODES else launcher.launch_mode_from_argv()


@router.get("/api/startup")
async def startup_status(request: Request):
    """首屏加载页使用的真实启动状态。"""
    started = detector.det_state["preload_t0"]
    elapsed_ms = ((time.perf_counter() - started) * 1000) if started else 0
    stage = detector.det_state["stage"]
    lie_preload = lie.preload_status()
    return JSONResponse({
        "instance": _APP_INSTANCE,
        "launch_mode": launch_mode_for(request.app),
        "debug_available": not apppaths.FROZEN,
        "admin": launcher.is_admin(),
        "detector": {
            "started": detector.det_state["preload_started"],
            "done": detector.det_state["preload_done"],
            "preloaded": detector.det_state["preloaded"],
            "stage": stage,
            "label": detector.DET_STAGES.get(stage, "准备中"),
            "elapsed_ms": round(elapsed_ms),
            "error": detector.det_state["preload_error"],
        },
        "lie": lie_preload,
        "capture": {
            "frame_ready": screen.grabber.last_frame_ts > 0,
            "window_found": screen.grabber.window_found,
        },
        "motion_ready": motion.motion_state["ready"],
        "nav_available": navfeature.info().get("available", False),
    })


@router.get("/api/frame.jpg")
async def frame_snapshot():
    """页面刷新时先显示一张当前帧快照，MJPEG 流接上后再替换。"""
    while priority.paused():
        await asyncio.sleep(0.05)
    frame = screen.grabber.snapshot()
    if frame is None:
        return Response(status_code=503)
    jpg = render.encode(frame, width=1366, quality=90)
    if not jpg:
        return Response(status_code=503)
    return Response(content=jpg, media_type="image/jpeg")


@router.get("/api/reconnect/status")
async def reconnect_status():
    return JSONResponse(reconnect.status())


@router.post("/api/reconnect/set")
async def reconnect_set(payload: dict = Body(...)):
    data = dict(payload or {})
    if "enabled" in data or "on" in data:
        data["enabled"] = data.get("enabled", data.get("on"))
    elif not any(key in data for key in ("server", "channel", "account")):
        return JSONResponse(
            {"ok": False, "msg": "缺少 enabled、server、channel 或 account"},
            status_code=400)
    try:
        updated = reconnect.configure(enabled=(
            bool(data["enabled"]) if "enabled" in data else None),
            server=data.get("server"), channel=data.get("channel"),
            account=data.get("account"))
    except ValueError as e:
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)
    return JSONResponse({"ok": True, **updated})


@router.get("/api/motion")
async def api_motion():
    with motion._move_lock:
        return JSONResponse({
            "score": motion.motion_state["score"],
            "moving": motion.motion_state["moving"],
            "idle_sec": motion.motion_state["idle_sec"],
            "hist": list(motion.motion_state["hist"]),
            "ready": motion.motion_state["ready"],
        })


@router.get("/api/capture/mode")
async def capture_mode(m: str = "auto"):
    """auto/window=游戏窗口；game_shot=游戏绘制表面；screen=屏幕区域。"""
    val = screen.grabber.set_prefer(m)
    return JSONResponse({"prefer": val, "mode": screen.grabber.mode})


@router.get("/api/capture/fps")
async def capture_fps_limit(v: int = -1):
    """限制抓屏线程帧率，立即生效并同步收紧输出帧率上限。"""
    if v >= 0:
        try:
            cfg = screen.grabber.set_capture_fps(v)
        except ValueError as e:
            return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)
        detector.clamp_max_fps_to_capture(cfg["capture_fps_limit"])
    else:
        cfg = {"capture_fps_limit": int(screen.grabber.target_fps)}
    return JSONResponse({"ok": True, **cfg,
                         "stream_fps_limit": int(screen.grabber.stream_fps_limit),
                         "max_fps": int(detector.det_state["max_fps"])})


@router.get("/api/capture/offset")
async def capture_offset(x: int = 0, y: int = 0):
    """微调屏幕区域左上角坐标；改完立即生效，并自动写回配置文件。"""
    try:
        cfg = screen.grabber.set_screen_offset(x, y)
    except (TypeError, ValueError):
        return JSONResponse({"ok": False, "msg": "x / y 必须是整数"}, status_code=400)
    return JSONResponse({"ok": True, **cfg,
                         "screen_capture": window.screen_capture_info()})


@router.get("/api/stats")
async def stats():
    age = (time.time() - screen.grabber.last_frame_ts) * 1000 if screen.grabber.last_frame_ts else -1
    # 没人看流时 /stream 的计时循环不跑，stream_fps 会冻在上次的值上（看着像"还在推 30 帧"）。
    # 用最后一帧发出的时间判断新鲜度，超过 1.5 秒就当 0。
    sent_age = time.time() - screen.grabber.last_sent_wall if screen.grabber.last_sent_wall else -1
    stream_fps = round(screen.grabber.stream_fps, 1) if 0 <= sent_age < 1.5 else 0.0
    with detector.det_lock:
        counts = dict(detector.det_state["counts"])
    dp = detector.det_progress()
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:4]
    hp_active = statusbars.hp_active()
    bars = (dict(statusbars.bar_state.get("display_values",
                                          statusbars.bar_state["values"]))
            if hp_active else {kind: None for kind in statusbars.BAR_KINDS})
    return JSONResponse({
        "window_found": screen.grabber.window_found,
        "desktop_locked": autounlock.is_locked(),
        "locked_capture_error": screen.grabber.locked_capture_error,
        "window_minimized": screen.grabber.window_minimized,
        "client_size": list(screen.grabber.client_size),
        "capture_mode": screen.grabber.mode,
        "capture_prefer": screen.grabber.prefer,
        **screen.grabber.debug_info(),
        "screen_capture": window.screen_capture_info(),
        "capture_fps": round(screen.grabber.capture_fps, 1),
        "capture_fps_limit": int(screen.grabber.target_fps),
        "stream_fps": stream_fps,
        "stream_fps_limit": int(screen.grabber.stream_fps_limit),
        "frame_age_ms": round(age, 0),
        "error": screen.grabber.error,
        "detect_enabled": detector.det_state["enabled"],
        "detect_loading": detector.det_state["loading"],
        "detect_ready": detector.det_state["ready"],
        "detect_stage": dp["stage"],
        "detect_stage_label": dp["label"],
        "detect_progress": dp["pct"],
        "detect_elapsed_ms": dp["elapsed_ms"],
        "detect_waiting": dp["waiting"],
        "infer_ms": round(detector.det_state["infer_ms"], 0),
        "det_fps": round(detector.det_state["det_fps"], 1),
        "targets": sum(counts.values()),
        "show_conf": detector.det_state["show_conf"],
        "show_hits": detector.det_state["show_hits"],
        "max_fps": detector.det_state["max_fps"],
        "bot_on": botrun.game_bot.snapshot()[0]["on"],
        "auto_supplies_on": botrun.game_bot.snapshot()[0].get("auto_supplies", False),
        "mm": minimap.mm_info(),
        "nav": navfeature.info(),
        "pending": detector.tracker.pending,
        "top_classes": [f"{k}×{v}" for k, v in top],
        "detect_error": detector.det_state["error"],
        "detect_preloaded": detector.det_state["preloaded"],
        "detect_preload_error": detector.det_state["preload_error"],
        "filter": "",  # 保留旧客户端响应字段；名称筛选已停用
        "lock": detector.det_state["lock"],
        "mode": detector.det_state["mode"],
        "mode_label": (detector.MODES.get(detector.det_state["mode"])
                       or detector.MODES.get(detector.DEFAULT_MODE) or {}).get("label", ""),
        "mask": detector.det_state["mask"],
        "only_mob": detector.det_state["only_mob"],
        "species": dict(detector.det_state.get("species") or {}),
        "bars": bars,
        "hp_active": hp_active,
        "bars_fps": round(statusbars.bar_state["fps"], 1),
        "char": {
            "has_tpl": charfinder.char_state["tpl"] is not None,
            "enabled": charfinder.char_state["enabled"],
            "thresh": charfinder.char_state["thresh"],
            "score": charfinder.char_state["score"],
            "age": (round(time.time() - charfinder.char_state["ts"], 2)
                    if charfinder.char_state["ts"] else None),
            "size": list(charfinder.char_state["size"]),
            "dir": charfinder.char_state["dir"],
            "scale": charfinder.char_state["scale"],
            "guard": charfinder.char_state["guard"],   # >0：疑似跳变，正在攒帧确认
            # 最近一轮找人抛的异常（页面直接显示出来）：以前它只躺在接口里，
            # 页面上只有「框没了」，分不清是没认到还是线程在报错。
            "error": charfinder.char_state["error"],
            "box": list(charfinder.char_state["box"]) if charfinder.char_state["box"] else None,
            # 身体中心（全分辨率像素）：技能范围框以它为锚点，前端画布编辑用
            "body_c": (lambda b: [round((b[0] + b[2]) / 2, 1), round((b[1] + b[3]) / 2, 1)]
                       )(botmod.char_body_box(charfinder.char_state["box"]))
                      if charfinder.char_state["box"] else None,
        },
    })
