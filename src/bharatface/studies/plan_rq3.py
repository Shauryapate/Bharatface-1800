"""The frozen phase-8 analysis plan for RQ3 (``plan_rq3.yaml``).

Kept apart from the phase-7 plan (``plan.yaml``, ``plan.py``), which is not
touched. The mechanism is the same: the file's SHA-256 is a constant here and
:func:`load` refuses a plan whose hash differs, so an analysis choice changed
after a result was seen leaves a visible trace. Every fitted model and every
run records the hash, and a model fitted under another plan hash is refused.
"""

from __future__ import annotations

import hashlib
from functools import cache
from importlib import resources
from typing import Any

import yaml

from .plan import PlanError

PLAN_FILE = "plan_rq3.yaml"
PLAN_SHA256 = "26efb963b85177db98bf20dac34b35149d09ea3b909e09d5e12a6c02e1c53901"


def plan_bytes() -> bytes:
    return resources.files(__package__).joinpath(PLAN_FILE).read_bytes()


def sha256() -> str:
    return hashlib.sha256(plan_bytes()).hexdigest()


@cache
def load() -> dict[str, Any]:
    digest = sha256()
    if digest != PLAN_SHA256:
        raise PlanError(
            "the RQ3 analysis plan differs from its frozen hash; an analysis choice was "
            "changed - record the change as a decision and update PLAN_SHA256"
        )
    plan = yaml.safe_load(plan_bytes())
    plan["sha256"] = digest
    return plan


def appendix_complete(plan: dict[str, Any]) -> bool:
    """The train-only precision appendix is filled in (required before validation)."""
    appendix = plan["rq3"].get("precision_appendix") or {}
    return appendix.get("status") == "complete" and bool(appendix.get("values"))
