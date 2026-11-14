"""The frozen phase-7 analysis plan (``plan.yaml``).

Every study parameter - lists, pipelines, bins, the rolling-template size,
decision rules - is read from ``plan.yaml``. The file's SHA-256 is recorded
here, and :func:`load` refuses a plan whose hash differs: a change after a
result has been seen cannot happen silently. Each run writes the hash into its
``metrics.json``.
"""

from __future__ import annotations

import hashlib
from functools import cache
from importlib import resources
from typing import Any

import yaml

from ..errors import BharatFaceError

PLAN_FILE = "plan.yaml"
PLAN_SHA256 = "10f322281481de3f90d2e2de227908ce907d20a42f36dc1ef6536ef82127ea6f"


class PlanError(BharatFaceError):
    pass


def plan_bytes() -> bytes:
    return resources.files(__package__).joinpath(PLAN_FILE).read_bytes()


def sha256() -> str:
    return hashlib.sha256(plan_bytes()).hexdigest()


@cache
def load() -> dict[str, Any]:
    digest = sha256()
    if digest != PLAN_SHA256:
        raise PlanError(
            "the phase-7 analysis plan differs from its frozen hash; an analysis choice "
            "was changed - record the change as a decision and update PLAN_SHA256"
        )
    plan = yaml.safe_load(plan_bytes())
    plan["sha256"] = digest
    return plan
