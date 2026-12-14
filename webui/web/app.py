# -*- coding: utf-8 -*-
"""FastAPI 应用与生命周期。"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from infra.profile_wiring import build_profile_service


def create_app(services, profile_service=None, *, auto_start=True):
    @asynccontextmanager
    async def lifespan(app):
        if auto_start:
            services.start()
        try:
            yield
        finally:
            services.stop()

    app = FastAPI(title="Capture Preview", lifespan=lifespan)
    app.state.services = services
    app.state.profile_service = profile_service or build_profile_service()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app
