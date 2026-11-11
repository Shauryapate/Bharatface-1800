from __future__ import annotations

from fastapi import APIRouter, Request

from bharatface import __version__

from ...schemas import Health

router = APIRouter(prefix="/api/v1", tags=["health"])


@router.get("/health", response_model=Health)
def health(request: Request) -> Health:
    return Health(status="ok", mode=request.app.state.mode, version=__version__)
