# -*- coding: utf-8 -*-
"""手机鼠标的 WebRTC DataChannel 信令与接收端。

移动走不可靠、无序的 DataChannel，丢包时不等 TCP 重传；点击和光标校正
走可靠有序通道。浏览器不支持或 NAT 无法打洞时，前端继续使用 WebSocket。
"""
import asyncio
import importlib.util
import json
import math
import os
import struct
import time
import uuid
from collections import deque
from contextlib import suppress

from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse

from web.routes.phonecontrol_worker import PhoneControlWorker


router = APIRouter()

_DEFAULT_STUN = (
    "stun:stun.miwifi.com:3478",
    "stun:stun.qq.com:3478",
)
_WEBRTC_PEERS = {}
_WEBRTC_EVENTS = deque(maxlen=40)


def _record_event(kind, **details):
    _WEBRTC_EVENTS.append({
        "at": time.monotonic(),
        "kind": kind,
        **details,
    })


def _sdp_candidate_types(sdp):
    counts = {}
    for line in str(sdp or "").splitlines():
        low = line.strip().lower()
        if not low.startswith("a=candidate:"):
            continue
        parts = low.split()
        try:
            typ = parts[parts.index("typ") + 1]
        except (ValueError, IndexError):
            typ = "unknown"
        counts[typ] = counts.get(typ, 0) + 1
    return counts


def _ice_servers_json():
    """返回浏览器 RTCConfiguration 可直接使用的 ICE 列表。"""
    raw = (os.environ.get("TIMESAVER_WEBRTC_ICE_SERVERS") or "").strip()
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return parsed
        except (TypeError, ValueError):
            pass
        urls = [part.strip() for part in raw.split(",") if part.strip()]
        return [{"urls": urls}] if urls else []
    return [{"urls": list(_DEFAULT_STUN)}]


def _load_aiortc():
    try:
        from aiortc import (
            RTCConfiguration,
            RTCIceServer,
            RTCPeerConnection,
            RTCSessionDescription,
        )
    except Exception:  # noqa: BLE001 缺少依赖时保留 WebSocket 回退
        return None
    return (RTCPeerConnection, RTCSessionDescription, RTCConfiguration, RTCIceServer)


def _aiortc_ice_servers(RTCIceServer):
    servers = []
    for item in _ice_servers_json():
        if not isinstance(item, dict):
            continue
        urls = item.get("urls") or item.get("url")
        if not urls:
            continue
        kwargs = {"urls": urls}
        if item.get("username"):
            kwargs["username"] = str(item["username"])
        if item.get("credential") is not None:
            kwargs["credential"] = str(item["credential"])
        if item.get("credentialType"):
            kwargs["credentialType"] = str(item["credentialType"])
        try:
            servers.append(RTCIceServer(**kwargs))
        except TypeError:
            kwargs.pop("credentialType", None)
            servers.append(RTCIceServer(**kwargs))
    return servers


async def _close_peer(session_id):
    entry = _WEBRTC_PEERS.pop(session_id, None)
    if not entry:
        return
    entry["closed"] = True
    worker = entry.get("worker")
    if worker is not None:
        with suppress(Exception):
            await worker.close()
    with suppress(Exception):
        await entry["pc"].close()


def diagnostics():
    entries = list(_WEBRTC_PEERS.values())
    now = time.monotonic()
    control_open = sum(
        1 for entry in entries
        if entry.get("control") is not None
        and entry["control"].readyState == "open"
    )
    move_open = sum(
        1 for entry in entries
        for channel in entry.get("move_channels", ())
        if channel.readyState == "open"
    )
    return {
        "peers": len(entries),
        "control_open": control_open,
        "move_open": move_open,
        "states": [
            {
                "connection": entry["pc"].connectionState,
                "ice": entry["pc"].iceConnectionState,
                "opened": bool(entry.get("opened")),
            }
            for entry in entries
        ],
        "events": [
            {
                **{k: v for k, v in event.items() if k != "at"},
                "age_ms": round((now - event["at"]) * 1000, 1),
            }
            for event in list(_WEBRTC_EVENTS)[-20:]
        ],
    }


@router.get("/api/phone-control/webrtc/config")
async def phone_control_webrtc_config():
    available = importlib.util.find_spec("aiortc") is not None
    return JSONResponse({
        "ok": True,
        "available": available,
        "iceServers": _ice_servers_json(),
    })


@router.post("/api/phone-control/webrtc/offer")
async def phone_control_webrtc_offer(payload: dict = Body(...)):
    aiortc = _load_aiortc()
    if aiortc is None:
        return JSONResponse(
            {"ok": False, "msg": "服务端 WebRTC 组件不可用"},
            status_code=503,
        )
    data = payload or {}
    sdp = str(data.get("sdp") or "")
    offer_type = str(data.get("type") or "offer")
    if not sdp or offer_type != "offer":
        return JSONResponse(
            {"ok": False, "msg": "无效的 WebRTC offer"},
            status_code=400,
        )
    _record_event(
        "offer",
        sdp_chars=len(sdp),
        candidates=_sdp_candidate_types(sdp),
    )

    RTCPeerConnection, RTCSessionDescription, RTCConfiguration, RTCIceServer = aiortc
    configuration = RTCConfiguration(
        iceServers=_aiortc_ice_servers(RTCIceServer))
    pc = RTCPeerConnection(configuration)
    session_id = uuid.uuid4().hex
    entry = {
        "pc": pc,
        "worker": None,
        "control": None,
        "move_channels": set(),
        "opened": False,
        "closed": False,
    }

    async def send_json(message):
        channel = entry.get("control")
        if (not entry["closed"] and channel is not None
                and channel.readyState == "open"):
            channel.send(json.dumps(message, ensure_ascii=False))

    worker = PhoneControlWorker(send_json)
    entry["worker"] = worker
    _WEBRTC_PEERS[session_id] = entry

    @pc.on("datachannel")
    def on_datachannel(channel):
        # aiortc 触发 datachannel 时通道通常已经进入 open，不能再等 open 事件。
        entry["opened"] = True
        _record_event("channel_open", label=channel.label)

        @channel.on("open")
        def on_open():
            entry["opened"] = True

        if channel.label == "phone-move":
            entry["move_channels"].add(channel)

            @channel.on("message")
            def on_move(message):
                if not isinstance(message, (bytes, bytearray)) or len(message) < 12:
                    return
                try:
                    seq, x, y = struct.unpack("<Iff", bytes(message[:12]))
                except struct.error:
                    return
                if not (math.isfinite(x) and math.isfinite(y)):
                    return
                worker.submit_move_abs(seq, x, y)

            @channel.on("close")
            def on_move_close():
                entry["move_channels"].discard(channel)

        elif channel.label == "phone-control":
            entry["control"] = channel

            @channel.on("message")
            def on_control(message):
                try:
                    if isinstance(message, (bytes, bytearray)):
                        message = bytes(message).decode("utf-8")
                    parsed = json.loads(message)
                except (TypeError, ValueError, UnicodeDecodeError):
                    return
                worker.submit(parsed)

            @channel.on("close")
            def on_control_close():
                if entry.get("control") is channel:
                    entry["control"] = None

    @pc.on("connectionstatechange")
    def on_connection_state():
        _record_event(
            "connection_state",
            state=pc.connectionState,
            ice=pc.iceConnectionState,
        )
        if pc.connectionState in ("failed", "closed"):
            asyncio.create_task(_close_peer(session_id))

    gathered = asyncio.Event()

    @pc.on("icegatheringstatechange")
    def on_gathering_state():
        _record_event("ice_gathering", state=pc.iceGatheringState)
        if pc.iceGatheringState == "complete":
            gathered.set()

    try:
        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=sdp, type=offer_type))
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(gathered.wait(), timeout=2.0)
    except Exception as e:  # noqa: BLE001
        _record_event("offer_error", error=str(e))
        _WEBRTC_PEERS.pop(session_id, None)
        entry["closed"] = True
        await worker.close()
        with suppress(Exception):
            await pc.close()
        return JSONResponse(
            {"ok": False, "msg": f"WebRTC 协商失败: {e}"},
            status_code=400,
        )

    async def expire_unopened():
        await asyncio.sleep(15.0)
        current = _WEBRTC_PEERS.get(session_id)
        if (current is not None and not current.get("opened")
                and current["pc"].connectionState != "connected"):
            _record_event(
                "expired",
                state=current["pc"].connectionState,
                ice=current["pc"].iceConnectionState,
            )
            await _close_peer(session_id)

    asyncio.create_task(expire_unopened())
    return JSONResponse({
        "ok": True,
        "session_id": session_id,
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type,
    })


@router.post("/api/phone-control/webrtc/close")
async def phone_control_webrtc_close(payload: dict = Body(...)):
    session_id = str((payload or {}).get("session_id") or "")
    if session_id:
        await _close_peer(session_id)
    return JSONResponse({"ok": True})


async def close_all():
    """服务关闭时释放所有 WebRTC peer。"""
    for session_id in list(_WEBRTC_PEERS):
        await _close_peer(session_id)
