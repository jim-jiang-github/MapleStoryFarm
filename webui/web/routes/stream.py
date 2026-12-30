# -*- coding: utf-8 -*-
"""画面接口：快照、MJPEG 实时流、窗口前置。"""
import asyncio
import ipaddress
import math
import os
import re
import threading
import time

import cv2
from fastapi.responses import StreamingResponse, Response, JSONResponse
from fastapi import APIRouter, Body, Request

from capture import screen
from capture import window
from capture import login_overlay
from vision import charfinder
from vision import detector
from vision import render
from vision import statusbars
from navui import feature as navfeature
from runtime import loginflow, phonecontrol
from runtime import priority
import settings

router = APIRouter()

MOBILE_FPS = 10
PHONE_PORTRAIT_H = 720
PHONE_PORTRAIT_Q = 86
PHONE_PORTRAIT_CROP_W = 720
PHONE_FAST_W = 960
PHONE_FAST_Q = 80
PHONE_FAST_FPS = MOBILE_FPS
# 外网上传通常远低于局域网，而且高 RTT 下大帧会互相排队。
# 外网只保证能看清和操作，优先低带宽、低延迟；本机/局域网保持上面那套档位。
EXTERNAL_W = 720
EXTERNAL_Q = 62
EXTERNAL_FPS = MOBILE_FPS
EXTERNAL_FAST_W = 640
EXTERNAL_FAST_Q = 55
EXTERNAL_FAST_FPS = MOBILE_FPS
_PHONE_PROFILE_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_PHONE_PROFILE_LOCK = threading.Lock()
_PHONE_PROFILES = {}
_PHONE_PROFILE_TTL = 12 * 60 * 60


def _ip_is_external(host):
    host = str(host or "").strip()
    if not host:
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return True
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return not (addr.is_loopback or addr.is_private
                or addr.is_link_local or addr.is_unspecified
                or addr.is_multicast or addr.is_reserved)


def _is_external_client(request):
    """按客户端 IP 判断是否外网。直连 uvicorn 的局域网/回环地址不算外网。

    反代/内网穿透若带 X-Forwarded-For，按其中第一个地址判断；
    不带该头且服务端只看到本机地址时，可用
    TIMESAVER_STREAM_NETWORK=external 强制走省流档，=lan 则强制按局域网处理。
    """
    override = (os.environ.get("TIMESAVER_STREAM_NETWORK") or "").strip().lower()
    if override in ("external", "wan", "1", "true"):
        return True
    if override in ("lan", "local", "0", "false"):
        return False
    client = getattr(request, "client", None)
    if client is None:
        return False
    host = str(getattr(client, "host", "") or "").strip()
    if not host:
        return True
    headers = getattr(request, "headers", None)
    forwarded = headers.get("x-forwarded-for") if headers is not None else None
    if forwarded:
        first = str(forwarded).split(",")[0].strip()
        if first and first.lower() != "unknown":
            return _ip_is_external(first)
    return _ip_is_external(host)


@router.get("/api/stream/network")
async def stream_network(request: Request):
    """给前端查询当前连接是否要走外网省流档。"""
    return JSONResponse({"ok": True, "external": _is_external_client(request)})


def set_phone_preview_profile(client, fast):
    """记录某个手机页面的画面档位；它只影响该页面自己的 /stream。"""
    key = str(client or "")
    if not _PHONE_PROFILE_RE.fullmatch(key):
        raise ValueError("client 必须是 8~64 位字母、数字、下划线或连字符")
    now = time.monotonic()
    with _PHONE_PROFILE_LOCK:
        stale = [name for name, (_flag, _w, stamp) in _PHONE_PROFILES.items()
                 if now - stamp > _PHONE_PROFILE_TTL]
        for name in stale:
            _PHONE_PROFILES.pop(name, None)
        old = _PHONE_PROFILES.get(key)
        portrait_h = PHONE_PORTRAIT_H if old is None else old[1]
        _PHONE_PROFILES[key] = (bool(fast), portrait_h, now)
    return bool(fast)


def set_phone_portrait_height(client, height):
    """设置手机竖屏目标高度（360/540/720），不重连当前 MJPEG。"""
    key = str(client or "")
    if not _PHONE_PROFILE_RE.fullmatch(key):
        raise ValueError("client 必须是 8~64 位字母、数字、下划线或连字符")
    try:
        val = int(height)
    except (TypeError, ValueError):
        raise ValueError("竖屏清晰度必须是整数") from None
    if val < 240 or val > 2160:
        raise ValueError("竖屏目标高度必须在 240~2160 之间")
    now = time.monotonic()
    with _PHONE_PROFILE_LOCK:
        fast, _old_h, _stamp = _PHONE_PROFILES.get(
            key, (False, PHONE_PORTRAIT_H, now))
        _PHONE_PROFILES[key] = (fast, val, now)
    return val


def _phone_preview_profile(client):
    key = str(client or "")
    if not _PHONE_PROFILE_RE.fullmatch(key):
        return False, PHONE_PORTRAIT_H
    now = time.monotonic()
    with _PHONE_PROFILE_LOCK:
        item = _PHONE_PROFILES.get(key)
        if item is None:
            return False, PHONE_PORTRAIT_H
        fast, portrait_h, stamp = item
        if now - stamp > _PHONE_PROFILE_TTL:
            _PHONE_PROFILES.pop(key, None)
            return False, PHONE_PORTRAIT_H
        # 活跃页面每次读取都续期，关闭超过半天的条目下次写入时清理。
        _PHONE_PROFILES[key] = (fast, portrait_h, now)
        return fast, portrait_h


def _phone_preview_profile_fast(client):
    return _phone_preview_profile(client)[0]


def _portrait_output_width(height):
    """把目标高度按实际画面比例换算成输出宽度，720 表示 720p。"""
    height = max(1, int(height or PHONE_PORTRAIT_H))
    try:
        src_w, src_h = (int(v) for v in screen.grabber.client_size[:2])
    except (TypeError, ValueError):
        src_w, src_h = 0, 0
    if src_w > 0 and src_h > 0:
        return min(src_w, max(320, int(round(src_w * height / src_h))))
    presets = {360: 640, 540: 960, 720: 1280}
    return presets.get(height, max(320, int(round(height * 16 / 9))))


@router.post("/api/stream/profile")
async def phone_stream_profile(payload: dict = Body(...)):
    data = payload or {}
    try:
        fast = set_phone_preview_profile(data.get("client"), data.get("fast"))
        if data.get("portrait_h") is not None:
            set_phone_portrait_height(data.get("client"), data.get("portrait_h"))
    except ValueError as e:
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=400)
    return JSONResponse({"ok": True, "fast": fast,
                         "portrait_h": _phone_preview_profile(data.get("client"))[1]})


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


def _overlay_remote_cursor(src, enabled):
    """手机横屏远控时把真实系统光标叠加进预览，失败不能影响推流。"""
    if not enabled or not hasattr(src, "shape"):
        return src
    try:
        point = phonecontrol.cursor_position()
        if point:
            return render.overlay_cursor(src, point["x"], point["y"])
    except Exception:  # noqa: BLE001
        pass
    return src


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
    while priority.paused():
        await asyncio.sleep(0.05)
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
        frame = await asyncio.to_thread(login_overlay.overlay_cached_frame, frame)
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
async def stream(request: Request, bars: int = 0, w: int = 0, q: int = 0, nav: int = 0,
                bg: int = 1, fps: int = 0, raw: int = 0, raw_bars: int = 0,
                crop: str = "", client: str = "", remote_cursor: int = 1):
    """MJPEG 实时画面（本地 / 局域网用）。

    w / q 由前端按"实际显示尺寸"给：原始画面 1366x768 每帧 200KB 以上，
    浏览器每帧都要完整解一次，本机同时跑游戏和检测时就会掉帧、看着一顿一顿。
    按显示尺寸推（一般 1000px 左右）+ q85，体积降到 1/3，速度反而提上来。

    bg=0：不显示游戏画面，黑底上只留标注（识别框 / 人物 / 状态条 / 地形线）。
    raw=1：只给当前客户端发送原始画面，不影响识别或其他客户端。
    raw_bars=1：原始画面额外显示状态条标注，需同时传 bars=1。
    crop=x0,y0,x1,y1：按归一化坐标裁切并放大，手机端用来单独查看小地图。
    client：手机页面标识；横屏档位由 /api/stream/profile 在现有长连接内切换。
    remote_cursor=0：手机已在本地绘制预测光标，服务端不再重复画进 JPEG。
    """
    external = _is_external_client(request)
    # 手机帧率封顶 10fps，且任何情况下都不能超过 WebUI 渲染帧率设置。
    configured_fps = max(1, int(screen.grabber.stream_fps_limit))
    requested_fps = fps if 1 <= fps <= 120 else configured_fps
    user_fps = min(requested_fps, configured_fps)
    base_width = w if 320 <= w <= 4096 else None
    base_quality = q if 40 <= q <= 95 else settings.JPEG_STREAM_Q
    fps_cap = EXTERNAL_FPS if external else (MOBILE_FPS if client else None)
    base_fps = min(user_fps, fps_cap) if fps_cap else user_fps
    crop_box = _parse_crop(crop)

    async def gen():
        count, t0 = 0, time.perf_counter()
        width = base_width
        target_fps = base_fps
        quality = base_quality
        fast_profile = None
        # 按目标时间戳排帧：先算好下一帧该发的时刻，耗时就补差值，不额外堆叠帧。
        nxt = time.perf_counter()
        while True:
            # MJPEG 编码完全由客户端连接按需驱动。浏览器切后台、关闭或断开后，
            # 在采帧和 JPEG 编码之前退出，不能继续白算下一帧。
            if await request.is_disconnected():
                break
            if priority.paused():
                while priority.paused():
                    if await request.is_disconnected():
                        return
                    await asyncio.sleep(0.05)
                nxt = time.perf_counter()
            want_fast, portrait_h = _phone_preview_profile(client)
            if want_fast != fast_profile:
                if want_fast:
                    if external:
                        width = (min(base_width, EXTERNAL_FAST_W)
                                 if base_width else EXTERNAL_FAST_W)
                        quality = min(base_quality, EXTERNAL_FAST_Q)
                        target_fps = min(user_fps, EXTERNAL_FAST_FPS)
                    else:
                        width = min(base_width, PHONE_FAST_W) if base_width else PHONE_FAST_W
                        quality = min(base_quality, PHONE_FAST_Q)
                        target_fps = min(user_fps, PHONE_FAST_FPS)
                else:
                    width = base_width
                    quality = base_quality
                    target_fps = base_fps
                fast_profile = want_fast
                # 切档时重新对齐节奏，避免沿用旧档的下一帧时间。
                nxt = time.perf_counter()
            if client and not want_fast:
                # 手机竖屏按用户选择的目标高度（360p/540p/720p）换算宽度，
                # 改动立即在下一帧生效，不重连；小地图裁切保留 720 宽。
                cap_w = (PHONE_PORTRAIT_CROP_W if crop_box is not None
                         else _portrait_output_width(portrait_h))
                width = min(base_width, cap_w) if base_width else cap_w
                quality = min(base_quality, PHONE_PORTRAIT_Q)
            elif external and not want_fast:
                width = min(base_width, EXTERNAL_W) if base_width else EXTERNAL_W
                quality = min(base_quality, EXTERNAL_Q)

            # 血条没识别到之前，画面上的识别结果都属于异常状态，一层都不画。
            hp_on = statusbars.hp_active() and not screen.grabber.desktop_mode
            login_watch = loginflow.is_detecting()
            if raw:
                src = screen.grabber.snapshot()
                if hp_on and raw_bars and bars:
                    src = await asyncio.to_thread(statusbars.bars_overlay_frame, src)
                if hp_on and nav:
                    src = await asyncio.to_thread(navfeature.terrain_overlay, src)
                # 手机横屏且当前没有有效血条时，独立按需抓取登录窗口供手动操作。
                # 自动登录异常模式优先复用其缓存，缓存为空时仍要按需抓一次，
                # 否则自动登录切换/清空缓存的间隙会让登录窗口从预览里消失。
                if crop_box is None and want_fast and not hp_on:
                    if login_watch:
                        overlaid = await asyncio.to_thread(
                            login_overlay.overlay_cached_frame, src)
                        if overlaid is src:
                            overlaid = await asyncio.to_thread(
                                login_overlay.overlay_live_frame, src)
                        src = overlaid
                    else:
                        src = await asyncio.to_thread(
                            login_overlay.overlay_live_frame, src)
                src = _overlay_remote_cursor(
                    src, bool(want_fast) and bool(remote_cursor))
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
                    # 手机远控会写入光标，不能改识别线程缓存的那张 annotated 帧。
                    src = (ann.copy() if (charfinder.char_state["box"] is not None
                                          or want_fast) else ann)
                else:
                    src = screen.grabber.snapshot()
                    base = src.copy() if not bg else None
                if hp_on:
                    src = render.overlay_char(src)
                    if bars:
                        src = await asyncio.to_thread(statusbars.bars_overlay_frame, src)
                    if nav:
                        src = await asyncio.to_thread(navfeature.terrain_overlay, src)
                if bg and crop_box is None and want_fast and not hp_on:
                    if login_watch:
                        overlaid = await asyncio.to_thread(
                            login_overlay.overlay_cached_frame, src)
                        if overlaid is src:
                            overlaid = await asyncio.to_thread(
                                login_overlay.overlay_live_frame, src)
                        src = overlaid
                    else:
                        src = await asyncio.to_thread(
                            login_overlay.overlay_live_frame, src)
                src = _overlay_remote_cursor(
                    src, bool(want_fast) and bool(remote_cursor))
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
