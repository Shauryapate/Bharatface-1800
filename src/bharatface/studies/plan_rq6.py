"""The frozen phase-9 analysis plan for RQ6 (``plan_rq6.yaml``) and its appendix.

The plan's SHA-256 is pinned below (frozen 2026-11-18, A108); :func:`load`
refuses any other file. The training-only appendix (``plan_rq6_appendix.yaml``)
has its own hash and is never written by code:

* ``load()`` checks the plan only, so the plan loads while the appendix is pending;
* ``study rq6`` calls :func:`require_appendix`, which refuses until the owner has
  approved the completed appendix and its hash is pinned in ``APPENDIX_SHA256``.

The training steps R0 (``fusion embed``) and R1 (``fusion fit``) never read this
plan or ``plan_rq3.yaml``: they call :func:`load_training`, which reads the
training-only configuration ``plan_rq6_train.yaml`` and nothing else (A110). That
file holds no validation or test value, so the steps cannot reach one through it.
"""

from __future__ import annotations

import hashlib
from functools import cache
from importlib import resources
from typing import Any

import yaml

from .plan import PlanError

PLAN_FILE = "plan_rq6.yaml"
APPENDIX_FILE = "plan_rq6_appendix.yaml"
TRAIN_CONFIG_FILE = "plan_rq6_train.yaml"
TRAIN_CONFIG_SHA256 = "452944d854f320e2c647d2d7acb67403289072acb59a1fd5e77f12e658b6fd97"
TRAIN_CONFIG_VERSION = "rq6-train/v1"
PLAN_SHA256 = "b42dc7c68aa8b773cb9addb9dd481a4db1591e02b0a8ff9fbf06c0029e5919a3"
# Set by hand only after the owner approves the completed appendix (step R2) and a
# decision records its hash. None means pending: 'study rq6' refuses to run.
APPENDIX_SHA256: str | None = None
TRAINING_SECTIONS = (
    "precision_projection",
    "delta",
    "q_maps",
    "thinning",
    "folds",
    "fits",
    "models",
)


def _bytes(name: str) -> bytes:
    return resources.files(__package__).joinpath(name).read_bytes()


def sha256() -> str:
    return hashlib.sha256(_bytes(PLAN_FILE)).hexdigest()


@cache
def load() -> dict[str, Any]:
    digest = sha256()
    if digest != PLAN_SHA256:
        raise PlanError(
            "the RQ6 analysis plan differs from its frozen hash; an analysis choice was "
            "changed - record the change as a decision and update PLAN_SHA256"
        )
    plan = yaml.safe_load(_bytes(PLAN_FILE))
    plan["sha256"] = digest
    return plan


@cache
def load_training() -> dict[str, Any]:
    """The training-only configuration for R0 and R1; the plans are not read.

    Refuses any file whose SHA-256 differs from the pinned value, so a changed
    training field leaves the same visible trace as a changed plan.
    """
    data = _bytes(TRAIN_CONFIG_FILE)
    digest = hashlib.sha256(data).hexdigest()
    if digest != TRAIN_CONFIG_SHA256:
        raise PlanError(
            "the RQ6 training configuration differs from its frozen hash; record the "
            "change as a decision and update TRAIN_CONFIG_SHA256"
        )
    cfg = yaml.safe_load(data)
    if cfg.get("version") != TRAIN_CONFIG_VERSION:
        raise PlanError("the RQ6 training configuration has another version")
    cfg["sha256"] = digest
    return cfg


def read_appendix() -> tuple[dict[str, Any], str]:
    """The appendix and its SHA-256, read only (it may be pending)."""
    data = _bytes(APPENDIX_FILE)
    return yaml.safe_load(data), hashlib.sha256(data).hexdigest()


def appendix_problems(appendix: dict[str, Any], digest: str, approved: str | None) -> list[str]:
    problems = []
    if approved is None:
        problems.append("the appendix has not been approved (APPENDIX_SHA256 is not set)")
    elif digest != approved:
        problems.append("the appendix differs from its approved hash")
    if appendix.get("status") != "complete":
        problems.append("the appendix status is not 'complete'")
    if appendix.get("plan") != PLAN_SHA256:
        problems.append("the appendix does not name the frozen plan hash")
    pending = [s for s in TRAINING_SECTIONS if (appendix.get(s) or {}).get("status") != "complete"]
    if pending:
        problems.append("appendix sections not complete: " + ", ".join(pending))
    return problems


def require_appendix() -> dict[str, Any]:
    """The approved, complete appendix; refuses otherwise (before validation is read)."""
    appendix, digest = read_appendix()
    problems = appendix_problems(appendix, digest, APPENDIX_SHA256)
    if problems:
        raise PlanError(
            "study rq6 refuses to run: " + "; ".join(problems) + ". The appendix is filled "
            "from 'fusion fit' output only after owner review, then hash-pinned (R2)"
        )
    appendix["sha256"] = digest
    return appendix
