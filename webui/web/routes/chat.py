# -*- coding: utf-8 -*-
"""底部对所有人说话栏的单帧与实时裁剪接口。"""
from __future__ import annotations

import asyncio

import cv2
from fastapi import APIRouter, Body, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from capture import screen
from runtime import chat as chat_runtime
from runtime import priority
from vision import render
from vision.chat import crop_chat_text


router = APIRouter()


async def _wait_until_active():
    while priority.paused():
        await asyncio.sleep(0.05)


def _encode_png(frame, scale):
    crop = crop_chat_text(frame, scale=scale)
    ok, encoded = cv2.imencode(".png", crop)
    return encoded.tobytes() if ok else b""


def _encode_jpeg(frame, scale):
    crop = crop_chat_text(frame, scale=scale)
    return render.encode(crop, quality=95)


@router.get("/api/chat/history")
async def chat_history(limit: int = 80):
    """按时间倒序返回去重后的聊天截图。"""
    return JSONResponse(chat_runtime.history_status(limit))


@router.get("/api/chat/history/{entry_id}/image")
async def chat_history_image(entry_id: str):
    path = chat_runtime.history_image(entry_id)
    if path is None:
        return JSONResponse({"ok": False, "msg": "聊天截图不存在"}, status_code=404)
    return FileResponse(
        str(path),
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.post("/api/chat/send")
async def chat_send(payload: dict = Body(...)):
    """前置游戏，按对所有人说话快捷键，粘贴文本后按回车。"""
    try:
        result = await asyncio.to_thread(
            chat_runtime.send_message, payload.get("text"))
    except ValueError as exc:
        return JSONResponse({"ok": False, "msg": str(exc)}, status_code=400)
    except chat_runtime.ChatSendError as exc:
        return JSONResponse(
            {"ok": False, "msg": str(exc)}, status_code=exc.status_code)
    except Exception as exc:  # noqa: BLE001 窗口和剪贴板错误统一反馈给页面
        return JSONResponse(
            {"ok": False, "msg": f"{type(exc).__name__}: {exc}"},
            status_code=502,
        )
    return JSONResponse(result)


@router.get("/api/chat/frame.png")
async def chat_frame(scale: float = Query(1.0, ge=0.5, le=6.0)):
    """返回当前聊天栏裁剪图，保留无损 PNG 供 OCR 接口读取。"""
    await _wait_until_active()
    if screen.grabber.last_frame_ts <= 0:
        return Response(status_code=503)
    frame = screen.grabber.snapshot()
    png = _encode_png(frame, scale)
    if not png:
        return Response(status_code=503)
    return Response(
        content=png,
        media_type="image/png",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": "inline; filename=chat-bar.png",
            "X-Frame-Seq": str(screen.grabber.frame_seq),
        },
    )


@router.get("/api/chat/stream")
async def chat_stream(
    request: Request,
    fps: int = 10,
    scale: float = Query(1.0, ge=0.5, le=6.0),
):
    """实时输出聊天栏裁剪帧，供外部文字识别服务连续消费。"""
    fps = max(1, min(30, int(fps)))
    await _wait_until_active()
    if screen.grabber.last_frame_ts <= 0:
        return Response(status_code=503)

    async def frames():
        interval = 1.0 / fps
        while not await request.is_disconnected():
            await _wait_until_active()
            if screen.grabber.last_frame_ts > 0:
                jpg = _encode_jpeg(screen.grabber.snapshot(), scale)
                if jpg:
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpg)).encode("ascii")
                        + b"\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
            await asyncio.sleep(interval)

    return StreamingResponse(
        frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
