"""Shared machinery for the phase-7 studies.

* **Gate.** No study, P4 list or sensitivity list is built on the private
  folder until phase 6 is complete: the ArcFace exclusion list must be
  ``final`` (every review item decided, then ``noise freeze``). Synthetic tests
  switch the gate off explicitly.
* **Lists.** Each study runs on several list variants (raw, clean,
  clean-sface). A clean variant is refused if it was built from an exclusion
  list that is provisional or no longer the current one.
* **Verdicts.** Interval rules from the plan, and the cross-list rule: a
  verdict stands only if every deciding list gives it.
* **Runs.** ``runs/study-<rq>-<split>-<timestamp>/metrics.json`` and
  ``report.md``: aggregates only, identity counts under 10 written as "<10",
  checked by the export gate in the tests.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .. import benchmark
from ..errors import BharatFaceError
from ..metrics import bootstrap
from ..metrics.verification import VerificationData
from ..noise import audit, clean
from ..protocols import build as protocols
from ..store import embeddings as store

RUNS_DIR = benchmark.RUNS_DIR
SUPPORTED = "supported"
NOT_SUPPORTED = "not supported"
INCONCLUSIVE = "inconclusive"
people = benchmark.people


class StudyError(BharatFaceError):
    pass


# --------------------------------------------------------------------- gate


def require_phase6_final(private_root: Path) -> dict[str, Any]:
    """Refuse unless the phase-6 exclusion list exists and is final."""
    meta_file = private_root / audit.NOISE_DIR / clean.CLEAN_META
    if not meta_file.is_file():
        raise StudyError("phase 6 is not complete: no exclusion list ('noise freeze')")
    meta = json.loads(meta_file.read_text())
    if meta.get("status") != "final":
        raise StudyError(
            "phase 6 is not complete: the exclusion list is provisional; finish the "
            "owner's review, then run 'noise freeze'"
        )
    return meta


# --------------------------------------------------------------------- lists


def load_list(
    private_root: Path, split: str, variant: str, *, require_final: bool
) -> tuple[dict[str, pa.Table], dict[str, Any]]:
    """Frozen protocol tables of one variant, checked against its exclusion list."""
    tables, meta = protocols.load(private_root, split, variant)
    if variant != "raw":
        _, current = clean.read_exclusions(private_root, clean.EXCLUSION_DIRS[variant])
        used = meta.get("exclusions") or {}
        if used.get("sha256") != current.get("exclusions_sha256"):
            raise StudyError(
                f"the {variant} lists were built from an older exclusion list; rebuild them"
            )
        if require_final and used.get("status") != "final":
            raise StudyError(f"the {variant} lists come from a provisional exclusion list")
    return tables, meta


def open_stores(private_root: Path, pipelines: Sequence[str]) -> dict[str, store.Store]:
    out = {}
    for name in pipelines:
        model, crops = benchmark.parse_pipeline(name)
        out[name] = store.open_store(store.store_dir(private_root, model, crops))
    return out


def restrict(table: pa.Table, pids: Sequence[str]) -> pa.Table:
    return table.filter(pc.is_in(table.column("pid"), value_set=pa.array(list(pids))))


# --------------------------------------------------------------------- statistics


def fnmr_key(fmr: float) -> str:
    return f"fnmr@fmr={fmr:g}"


def rate(vd: VerificationData, fmr: float, weights: np.ndarray) -> tuple[float | None, np.ndarray]:
    """FNMR at FMR = ``fmr``: point value and one value per replicate (NaN if undefined)."""
    if not vd.estimable(fmr):
        return None, np.full(len(weights), np.nan)
    key = fnmr_key(fmr)
    point = vd.summary((fmr,))[key]
    reps = bootstrap.replicate(lambda w: {"v": vd.summary((fmr,), w)[key]}, weights)
    return point, reps.get("v", np.full(len(weights), np.nan))


def estimate(value: float | None, reps: np.ndarray, digits: int = 6) -> dict[str, Any]:
    ci = bootstrap.interval(reps) if value is not None else None
    return {
        "value": None if value is None else round(float(value), digits),
        "ci95": None
        if ci is None
        else {
            "low": None if ci["low"] is None else round(ci["low"], digits),
            "high": None if ci["high"] is None else round(ci["high"], digits),
            "replicates": ci["replicates"],
        },
    }


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    out = np.full(a.shape, np.nan)
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
    out[ok] = a[ok] / b[ok]
    return out


def interval_verdict(
    entry: dict[str, Any],
    *,
    supported_low: float | None = None,
    supported_high: float | None = None,
    not_low: float | None = None,
    not_high: float | None = None,
) -> str:
    """Verdict from an estimate's interval.

    ``supported_low``: supported if low >= it. ``supported_high``: supported if
    high < it. ``not_low``: not supported if low > it. ``not_high``: not
    supported if high < it.
    """
    ci = entry.get("ci95") or {}
    low, high = ci.get("low"), ci.get("high")
    if entry.get("value") is None or low is None or high is None:
        return INCONCLUSIVE
    if supported_low is not None and low >= supported_low:
        return SUPPORTED
    if supported_high is not None and high < supported_high:
        return SUPPORTED
    if not_low is not None and low > not_low:
        return NOT_SUPPORTED
    if not_high is not None and high < not_high:
        return NOT_SUPPORTED
    return INCONCLUSIVE


def combine(verdicts: dict[str, str], decide: Sequence[str]) -> dict[str, Any]:
    """The cross-list rule: a verdict stands only if every deciding list gives it."""
    used = {v: verdicts[v] for v in decide if v in verdicts}
    if len(used) != len(decide):
        missing = [v for v in decide if v not in verdicts]
        return {"verdict": INCONCLUSIVE, "reason": f"lists not evaluated: {', '.join(missing)}"}
    values = set(used.values())
    if len(values) == 1:
        return {"verdict": values.pop(), "reason": "the same on every deciding list"}
    return {
        "verdict": INCONCLUSIVE,
        "reason": "depends on the cleaning model: "
        + ", ".join(f"{k}: {v}" for k, v in used.items()),
    }


# --------------------------------------------------------------------- runs


def write_run(
    private_root: Path, study: str, split: str, metrics: dict[str, Any], report: str
) -> str:
    started = datetime.now(tz=UTC)
    name = f"study-{study}-{split}-{started.strftime('%Y-%m-%dT%H-%M-%S')}"
    directory = private_root / RUNS_DIR / name
    directory.mkdir(parents=True, exist_ok=False)
    directory.chmod(0o700)
    (directory / "metrics.json").write_text(json.dumps({"run": name, **metrics}, indent=2))
    (directory / "report.md").write_text(report)
    for f in directory.iterdir():
        f.chmod(0o600)
    return name


def run_header(
    plan: dict[str, Any],
    study: str,
    split: str,
    lists: Sequence[str],
    *,
    replicates: int,
    seed: int,
) -> dict:
    """The run's header. ``replicates`` and ``seed`` are the values actually used
    (an override included), never the plan's alone (F10); with the plan's values
    the header is byte-identical to before."""
    return {
        "study": study,
        "split": split,
        "lists": list(lists),
        "created": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "plan": {"version": plan["version"], "sha256": plan["sha256"]},
        "bootstrap": {
            "unit": "identity",
            **plan["bootstrap"],
            "replicates": int(replicates),
            "seed": int(seed),
        },
        "operating_point_fmr": plan["operating_point_fmr"],
    }


def pct(entry: dict[str, Any] | None, digits: int = 2) -> str:
    if not entry or entry.get("value") is None:
        return "not estimable"
    ci = entry.get("ci95") or {}
    value = f"{100 * entry['value']:.{digits}f} %"
    if ci.get("low") is None:
        return value
    return f"{value} ({100 * ci['low']:.{digits}f}–{100 * ci['high']:.{digits}f})"


def num(entry: dict[str, Any] | None, digits: int = 3) -> str:
    if not entry or entry.get("value") is None:
        return "not estimable"
    ci = entry.get("ci95") or {}
    value = f"{entry['value']:.{digits}f}"
    if ci.get("low") is None:
        return value
    return f"{value} ({ci['low']:.{digits}f} to {ci['high']:.{digits}f})"


def table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)
