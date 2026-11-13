"""Response models shared by both apps. The OpenAPI schema is the frontend contract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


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


# --------------------------------------------------------------------- phase 6: auth and review


class LoginRequest(BaseModel):
    password: str = Field(min_length=1, max_length=256)


class SessionState(BaseModel):
    authenticated: bool
    password_set: bool


class ReviewQueueEntry(BaseModel):
    item: int
    kind: Literal["identity", "pair"]
    photos: int
    decided: bool


class ReviewQueue(BaseModel):
    items: int
    decided: int
    entries: list[ReviewQueueEntry]


class ReviewPhoto(BaseModel):
    index: int
    role: Literal["registration", "punch"]
    url: str


class ReviewSide(BaseModel):
    label: str
    code: str  # first characters of the pseudonymous id; never an employee id
    photos: list[ReviewPhoto]


class ReviewDecision(BaseModel):
    verdict: str
    marked: list[int]


class DecisionRequest(BaseModel):
    verdict: str = Field(min_length=1, max_length=40)
    marked: list[int] = Field(default_factory=list, max_length=100)


class ReviewItem(BaseModel):
    item: int
    items: int
    kind: Literal["identity", "pair"]
    question: str
    verdicts: list[str]
    sides: list[ReviewSide]
    decision: ReviewDecision | None
