"""Public demo app. Run: ``uvicorn bharatface_api.app_demo:app``.

Imports only ``routers.common`` and ``routers.demo``. Importing anything from
``routers.private`` here is a defect; ``tests/test_api.py`` checks it.
"""

from __future__ import annotations

import os

from fastapi import FastAPI

from .factory import build_app
from .routers.common import health
from .routers.demo import info


def create_app() -> FastAPI:
    origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]
    app = build_app(
        title="BharatFace-1800 demo",
        mode="demo",
        cors_origins=origins or ["http://127.0.0.1:5173", "http://localhost:5173"],
        docs=False,
    )
    app.include_router(health.router)
    app.include_router(info.router)
    return app


app = create_app()
