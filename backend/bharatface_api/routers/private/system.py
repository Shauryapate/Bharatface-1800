"""System status for the private app.

Exposes configuration *flags* only (never paths). Authentication is
added in phase 6, before any route that returns data derived from employees.
"""

from __future__ import annotations

from fastapi import APIRouter

from bharatface.config import load_settings

from ...schemas import SystemInfo

router = APIRouter(prefix="/api/v1", tags=["system"])

CURRENT_PHASE = 3  # last completed phase of 08_DEVELOPMENT_PLAN.md


@router.get("/system", response_model=SystemInfo)
def system() -> SystemInfo:
    settings = load_settings()
    return SystemInfo(
        mode="private",
        max_workers=settings.resources.max_workers,
        memory_limit_gb=settings.resources.memory_limit_gb,
        dataset_configured=settings.paths.dataset_root is not None,
        private_root_configured=True,
        phase=CURRENT_PHASE,
    )
