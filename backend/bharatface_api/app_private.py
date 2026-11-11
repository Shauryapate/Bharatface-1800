"""Private local app. Run: ``uvicorn bharatface_api.app_private:app``. Bind to 127.0.0.1 only."""

from __future__ import annotations

from fastapi import FastAPI

from bharatface.config import load_settings

from .factory import build_app
from .routers.common import health
from .routers.private import system


def create_app() -> FastAPI:
    settings = load_settings()
    app = build_app(
        title="BharatFace-1800 (private)",
        mode="private",
        cors_origins=settings.api.cors_origins,
        docs=True,
    )
    app.include_router(health.router)
    app.include_router(system.router)
    return app


app = create_app()
