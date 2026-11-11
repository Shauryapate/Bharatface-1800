from __future__ import annotations

from fastapi import APIRouter

from ...schemas import DemoInfo

router = APIRouter(prefix="/api/v1/demo", tags=["demo"])


@router.get("/info", response_model=DemoInfo)
def info() -> DemoInfo:
    return DemoInfo(
        mode="demo",
        data="synthetic",
        note="Public demonstration. Contains no real people, photos or identifiers.",
    )
