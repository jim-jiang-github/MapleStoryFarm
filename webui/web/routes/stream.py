# -*- coding: utf-8 -*-
"""画面接口：快照、MJPEG 实时流、窗口前置。"""
import asyncio
import math
import time

import cv2
from fastapi.responses import StreamingResponse, Response, JSONResponse
from fastapi import APIRouter

from capture import screen
from capture import window
from capture import login_overlay
from vision import charfinder
from vision import detector
from vision import render
from vision import statusbars
from navui import feature as navfeature
import settings

router = APIRouter()


def _parse_crop(raw):
    """解析归一化裁剪框 x0,y0,x1,y1；非法值直接忽略。"""
    if not raw:
        return None
    try:
        values = [float(part) for part in str(raw).split(",")]
    except (TypeError, ValueError):
        return None
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        return None
    x0, y0, x1, y1 = (max(0.0, min(1.0, v)) for v in values)
    if x1 - x0 < 0.01 or y1 - y0 < 0.01:
        return None
    return x0, y0, x1, y1


def _crop_and_scale(frame, crop, width=None):
    """裁出小地图区域；预览宽度更大时放大，避免浏览器把小图拉糊。"""
    if crop is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
        return frame
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = crop
    left = max(0, min(w - 1, int(round(x0 * w))))
    top = max(0, min(h - 1, int(round(y0 * h))))
    right = max(left + 1, min(w, int(round(x1 * w))))
    bottom = max(top + 1, min(h, int(round(y1 * h))))
    cropped = frame[top:bottom, left:right]
    if width and cropped.shape[1] < width:
        out_w = max(1, int(width))
        out_h = max(1, int(round(cropped.shape[0] * out_w / cropped.shape[1])))
        cropped = cv2.resize(cropped, (out_w, out_h),
                             interpolation=cv2.INTER_CUBIC)
    return cropped


@router.get("/api/window/focus")
async def window_focus():
    """把游戏窗口抬到前台（前端按钮 / 脚本截图前调用）。"""
    ok, msg = await asyncio.to_thread(window.bring_to_front)
    return JSONResponse({"ok": ok, "msg": msg, "window_found": screen.grabber.window_found})


@router.get("/api/snapshot")
async def snapshot(focus: int = 0, fresh: int = 1, bars: int = 0,
                   w: int = 0, q: int = 0):
    """抓一张当前画面。

    focus=1 先前置游戏窗口，然后等到一帧"前置之后"的新画面再返回——否则拿到的
    是上一秒的旧帧（挡住时的画面），这是最容易踩的坑。
    """
    focus_msg = ""
    focus_ok = False
    if focus:
        stamp = screen.grabber.stamp()
        focus_ok, focus_msg = await asyncio.to_thread(window.bring_to_front)
        if fresh and focus_ok:
            await asyncio.to_thread(screen.grabber.wait_fresh, stamp, 1.5)
    frame = screen.grabber.snapshot()
    hp_on = statusbars.hp_active() and not screen.grabber.desktop_mode
    if bars and hp_on:
        frame = await asyncio.to_thread(statusbars.bars_overlay_frame, frame)
    if hp_on:
        frame = render.overlay_char(frame)
        frame = await asyncio.to_thread(login_overlay.overlay_frame, frame)
    jpg = render.encode(frame, width=(w or None), quality=(q or 92))
    # 响应头只能是 latin-1，所以这里放英文状态；中文说明走 /api/window/focus 的 JSON
    state = "skip" if not focus else ("ok" if focus_ok else "fail")
    return Response(content=jpg, media_type="image/jpeg",
                    headers={"Content-Disposition": "inline; filename=snapshot.jpg",
                             "X-Focus": state})


@router.get("/api/stream/fps")
async def stream_fps_limit(v: int = -1):
    """限制 MJPEG 预览帧率，立即生效并写回 captureconf.json。"""
    if v >= 0:
        try:
            cfg = screen.grabber.set_stream_fps(v)
        except ValueError as e:
            return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)
    else:
        cfg = {"stream_fps_limit": int(screen.grabber.stream_fps_limit)}
    return JSONResponse({"ok": True, **cfg,
                         "capture_fps_limit": int(screen.grabber.target_fps)})


@router.get("/stream")
async def stream(bars: int = 0, w: int = 0, q: int = 0, nav: int = 0,
                bg: int = 1, fps: int = 0, raw: int = 0, raw_bars: int = 0,
                crop: str = ""):
    """MJPEG 实时画面（本地 / 局域网用）。

    w / q 由前端按"实际显示尺寸"给：原始画面 1366x768 每帧 200KB 以上，
    浏览器每帧都要完整解一次，本机同时跑游戏和检测时就会掉帧、看着一顿一顿。
    按显示尺寸推（一般 1000px 左右）+ q85，体积降到 1/3，速度反而提上来。

    bg=0：不显示游戏画面，黑底上只留标注（识别框 / 人物 / 状态条 / 地形线）。
    raw=1：只给当前客户端发送原始画面，不影响识别或其他客户端。
    raw_bars=1：原始画面额外显示状态条标注，需同时传 bars=1。
    crop=x0,y0,x1,y1：按归一化坐标裁切并放大，手机端用来单独查看小地图。
    """
    async def gen():
        count, t0 = 0, time.perf_counter()
        width = w if 320 <= w <= 4096 else None
        target_fps = fps if 1 <= fps <= 120 else screen.grabber.stream_fps_limit
        quality = q if 40 <= q <= 95 else settings.JPEG_STREAM_Q
        crop_box = _parse_crop(crop)
        # 按目标时间戳排帧：以前是"编完再睡 1/30"，编码本身的 5~8ms 白搭进去，
        # 26fps 上不去。改成先算好下一帧该发的时刻，耗时就补差值，能稳在 30。
        nxt = time.perf_counter()
        while True:
            # 血条没识别到之前，画面上的识别结果都属于异常状态，一层都不画。
            hp_on = statusbars.hp_active() and not screen.grabber.desktop_mode
            if raw:
                src = screen.grabber.snapshot()
                if hp_on and raw_bars and bars:
                    src = await asyncio.to_thread(statusbars.bars_overlay_frame, src)
                if hp_on and nav:
                    src = await asyncio.to_thread(navfeature.terrain_overlay, src)
                if hp_on and crop_box is None:
                    src = await asyncio.to_thread(login_overlay.overlay_frame, src)
                if crop_box is not None:
                    src = await asyncio.to_thread(
                        _crop_and_scale, src, crop_box, width)
                jpg = await asyncio.to_thread(render.encode, src, width, quality)
            else:
                ann = None
                base = None
                if hp_on:
                    with detector.det_lock:
                        ann = (detector.det_state["annotated"]
                               if detector.det_state["enabled"] else None)
                        base = detector.det_state["base"] if ann is not None else None
                if ann is not None:
                    src = ann.copy() if charfinder.char_state["box"] is not None else ann
                else:
                    src = screen.grabber.snapshot()
                    base = src.copy() if not bg else None
                if hp_on:
                    src = render.overlay_char(src)
                    if bars:
                        src = await asyncio.to_thread(statusbars.bars_overlay_frame, src)
                    if nav:
                        src = await asyncio.to_thread(navfeature.terrain_overlay, src)
                    if bg:
                        src = await asyncio.to_thread(login_overlay.overlay_frame, src)
                if crop_box is not None:
                    src = await asyncio.to_thread(
                        _crop_and_scale, src, crop_box, width)
                if not bg and crop_box is None:
                    jpg = await asyncio.to_thread(render.encode_annotations_only,
                                                  src, base, width, quality)
                else:
                    jpg = await asyncio.to_thread(render.encode, src, width, quality)
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            screen.grabber.note_sent()
            count += 1
            dt = time.perf_counter() - t0
            if dt >= 1.0:
                screen.grabber.stream_fps, count, t0 = count / dt, 0, time.perf_counter()
            nxt += 1.0 / target_fps
            delay = nxt - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            else:
                nxt = time.perf_counter()      # 落后了就别补帧，重新对齐

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})
