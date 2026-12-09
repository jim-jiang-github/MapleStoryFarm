# -*- coding: utf-8 -*-
"""FastAPI 应用与访问口令门。"""
import ipaddress

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

import settings


app = FastAPI(title="Capture Preview")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _is_loopback(host):
    return host in ("127.0.0.1", "::1", "localhost")


def _is_lan(host):
    """本机回环或私网地址（含 IPv6 ULA/链路本地）：这些都不该要口令。"""
    if _is_loopback(host):
        return True
    try:
        ip = ipaddress.ip_address((host or "").split("%", 1)[0])
    except ValueError:
        return False  # 解析不出来的按"不是局域网"处理，宁可多问一次口令
    return ip.is_private or ip.is_link_local


@app.middleware("http")
async def _token_gate(request, call_next):
    if (
        getattr(request.app.state, "restart_pending", False)
        and request.url.path.startswith("/api/")
        and not (request.url.path == "/api/profiles" and request.method == "GET")
    ):
        return Response("服务正在重启", status_code=503)
    if not settings.PREVIEW_TOKEN or _is_lan(getattr(request.client, "host", "")):
        return await call_next(request)
    if request.query_params.get("k") == settings.PREVIEW_TOKEN:
        resp = await call_next(request)
        resp.set_cookie(
            "pv",
            settings.PREVIEW_TOKEN,
            max_age=7 * 86400,
            httponly=True,
            samesite="lax",
        )
        return resp
    if request.cookies.get("pv") == settings.PREVIEW_TOKEN:
        return await call_next(request)
    return Response("需要访问口令：在地址后面加 ?k=你的口令 再打开一次", status_code=401,
                    media_type="text/plain; charset=utf-8")
