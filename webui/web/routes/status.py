# -*- coding: utf-8 -*-
"""运行状态接口：/api/stats、/api/startup、/api/motion。"""
import os
import time

from fastapi.responses import JSONResponse
from fastapi import APIRouter

from capture import screen
from capture import window
from runtime import botrun
from vision import charfinder
from vision import detector
from vision import minimap
from vision import motion
from vision import statusbars
import bot as botmod
from navui import feature as navfeature

router = APIRouter()

# 同一个服务进程内保持不变；页面刷新不会重复计入“启动耗时”样本。
_APP_INSTANCE = f"{os.getpid()}-{time.time_ns()}"


@router.get("/api/startup")
async def startup_status():
    """首屏加载页使用的真实启动状态。"""
    started = detector.det_state["preload_t0"]
    elapsed_ms = ((time.perf_counter() - started) * 1000) if started else 0
    stage = detector.det_state["stage"]
    return JSONResponse({
        "instance": _APP_INSTANCE,
        "detector": {
            "started": detector.det_state["preload_started"],
            "done": detector.det_state["preload_done"],
            "preloaded": detector.det_state["preloaded"],
            "stage": stage,
            "label": detector.DET_STAGES.get(stage, "准备中"),
            "elapsed_ms": round(elapsed_ms),
            "error": detector.det_state["preload_error"],
        },
        "capture": {
            "frame_ready": screen.grabber.last_frame_ts > 0,
            "window_found": screen.grabber.window_found,
        },
        "motion_ready": motion.motion_state["ready"],
        "nav_available": navfeature.info().get("available", False),
    })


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
    """udp=VM 内推流；auto/window/screen=宿主机抓窗口的兼容策略。"""
    val = screen.grabber.set_prefer(m)
    return JSONResponse({"prefer": val, "mode": screen.grabber.mode})


@router.get("/api/capture/fps")
async def capture_fps_limit(v: int = -1):
    """限制抓屏线程帧率，立即生效并写回 captureconf.json。"""
    if v >= 0:
        try:
            cfg = screen.grabber.set_capture_fps(v)
        except ValueError as e:
            return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)
    else:
        cfg = {"capture_fps_limit": int(screen.grabber.target_fps)}
    return JSONResponse({"ok": True, **cfg,
                         "stream_fps_limit": int(screen.grabber.stream_fps_limit)})


@router.get("/api/capture/offset")
async def capture_offset(x: int = 0, y: int = 0):
    """微调屏幕区域左上角坐标；改完立即生效，并自动写回配置文件。"""
    try:
        cfg = screen.grabber.set_screen_offset(x, y)
    except (TypeError, ValueError):
        return JSONResponse({"ok": False, "msg": "x / y 必须是整数"}, status_code=400)
    return JSONResponse({"ok": True, **cfg,
                         "capture": window.capture_info(),
                         "screen_capture": window.screen_capture_info()})


@router.get("/api/capture/vms")
async def capture_vms():
    """列出当前可见的虚拟机窗口和已选中的窗口标题。"""
    return JSONResponse({"windows": window.list_vm_windows(),
                         "selected": window.WINDOW_TITLE})


@router.get("/api/capture/vm")
async def capture_vm(title: str = ""):
    """选择要抓取的虚拟机窗口，立即生效并自动保存。"""
    cfg = screen.grabber.set_vm_window(title)
    if cfg is None:
        return JSONResponse({"ok": False, "msg": "虚拟机窗口标题无效"}, status_code=400)
    return JSONResponse({"ok": True, "capture": cfg})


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
    return JSONResponse({
        "window_found": screen.grabber.window_found,
        "window_minimized": screen.grabber.window_minimized,
        "window_title": window.WINDOW_TITLE,
        "client_size": list(screen.grabber.client_size),
        "capture_mode": screen.grabber.mode,
        "capture_prefer": screen.grabber.prefer,
        **screen.grabber.debug_info(),
        "screen_capture": window.screen_capture_info(),
        "vm_capture": window.capture_info(),
        "vm_windows": window.list_vm_windows(),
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
        "filter": detector.det_state["filter"],
        "lock": detector.det_state["lock"],
        "mode": detector.det_state["mode"],
        "mode_label": detector.MODES.get(detector.det_state["mode"],
                                         detector.MODES[detector.DEFAULT_MODE])["label"],
        "mask": detector.det_state["mask"],
        "only_mob": detector.det_state["only_mob"],
        "bars": dict(statusbars.bar_state.get("display_values",
                                              statusbars.bar_state["values"])),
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
