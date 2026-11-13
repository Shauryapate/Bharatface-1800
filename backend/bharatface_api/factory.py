"""Shared FastAPI construction: middleware and error handling, no routes."""

from __future__ import annotations

from collections.abc import Iterable

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from bharatface import __version__


def build_app(*, title: str, mode: str, cors_origins: Iterable[str], docs: bool) -> FastAPI:
    app = FastAPI(
        title=title,
        version=__version__,
        docs_url="/docs" if docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if docs else None,
        # FastAPI can export traces to an OpenTelemetry endpoint named by
        # environment variables. This project sends nothing anywhere, so that
        # is pinned off in code, whatever the environment says (A79).
        telemetry={"auto_configure": False},
    )
    app.state.mode = mode
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors_origins),
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Content-Type", "X-BF-Request"],
        allow_credentials=mode == "private",
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(Exception)
    async def unhandled(_request: Request, _exc: Exception):  # pragma: no cover - safety net
        # Never echo exception text: it could contain a path or an identifier.
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    return app
