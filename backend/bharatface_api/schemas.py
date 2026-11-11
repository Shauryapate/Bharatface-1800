"""Response models shared by both apps. The OpenAPI schema is the frontend contract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class Health(BaseModel):
    status: Literal["ok"]
    mode: Literal["private", "demo"]
    version: str


class SystemInfo(BaseModel):
    mode: Literal["private"]
    max_workers: int
    memory_limit_gb: float
    dataset_configured: bool
    private_root_configured: bool
    phase: int


class DemoInfo(BaseModel):
    mode: Literal["demo"]
    data: Literal["synthetic"]
    note: str
