# -*- coding: utf-8 -*-
"""FastAPI 应用与生命周期。"""
import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from infra.profile_wiring import build_profile_service

logger = logging.getLogger("timesaver.web")


def _is_client_disconnect(context):
    """Windows asyncio 在客户端先断开时，清理 socket 会抛 10054。"""
    exc = context.get("exception")
    if not isinstance(exc, (ConnectionResetError, BrokenPipeError)):
        return False
    handle = context.get("handle")
    callback = getattr(handle, "_callback", None)
    name = getattr(callback, "__qualname__", "") or repr(callback)
    message = str(context.get("message") or "")
    return "_call_connection_lost" in (name + " " + message)


def _loop_exception_handler(loop, context, previous):
    if _is_client_disconnect(context):
        logger.info("客户端已断开，忽略连接清理异常")
        return
    if previous is not None:
        previous(loop, context)
    else:
        loop.default_exception_handler(context)


def create_app(services, profile_service=None, *, auto_start=True):
    @asynccontextmanager
    async def lifespan(app):
        loop = asyncio.get_running_loop()
        previous = loop.get_exception_handler()
        loop.set_exception_handler(
            lambda current, context: _loop_exception_handler(current, context, previous))
        if auto_start:
            services.start()
        try:
            yield
        finally:
            loop.set_exception_handler(previous)
            services.stop()

    app = FastAPI(title="Time Saver", lifespan=lifespan)
    app.state.services = services
    app.state.profile_service = profile_service or build_profile_service()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app
