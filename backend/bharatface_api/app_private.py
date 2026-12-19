"""Private local app. Run: ``uvicorn bharatface_api.app_private:app``. Bind to 127.0.0.1 only.

Phase 6 adds the owner's login and the review routes. Everything that returns
data derived from employees sits behind ``require_session``.
"""

from __future__ import annotations

from fastapi import FastAPI

from bharatface.config import load_settings

from .factory import build_app
from .routers.common import health
from .routers.private import auth, review, system
from .security import LoginThrottle, SessionStore


def create_app() -> FastAPI:
    settings = load_settings()
    app = build_app(
        title="BharatFace-1800 (private)",
        mode="private",
        cors_origins=settings.api.cors_origins,
        # No Swagger UI: it loads unpinned scripts from a CDN on the origin that
        # holds the session cookie.
        docs=False,
    )
    app.state.private_root = settings.paths.private_root
    app.state.sessions = SessionStore()
    app.state.throttle = LoginThrottle()
    app.include_router(health.router)
    app.include_router(system.router)
    app.include_router(auth.router)
    app.include_router(review.router)
    return app


app = create_app()
