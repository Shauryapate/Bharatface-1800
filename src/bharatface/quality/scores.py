"""P1 template scores for RQ3: one genuine comparison per probe, and thresholds
that read impostor comparisons only.

**One label per probe.** In P1 every punch probe is compared with every
person's *template*, the maximum similarity over that person's registration
photos (protocols/v1). An acquired probe of an enrolled person therefore has
exactly one genuine score, and one failure label. Probes outside that set are
counted, not labelled:

* ``failure_to_acquire``: the probe has no embedding for this pipeline;
* ``failure_to_enrol``: the person has registration photos but none with an
  embedding;
* ``no_registration``: the person has no registration photo in the list.

**Thresholds.** With ``N`` impostor scores and ``k = floor(fmr * N)``, accept
iff ``score > s_(k+1)``, the (k+1)-th largest impostor score: the most
permissive rule with FMR <= fmr, ties never split. Every genuine score gets the
same decision as under the phase-4/7 convention (``Curve.at_fmr``; a test
checks this), but no genuine score is read. For cross-validation fold ``k`` the
impostors are restricted to comparisons whose probe person *and* template
person are both outside fold ``k``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa

from .. import benchmark
from ..metrics.verification import MIN_EXPECTED_ERRORS
from ..store import embeddings as store


@dataclass
class P1Scores:
    """Template scores of one pipeline on one P1 list."""

    matrix: np.ndarray  # acquired probes x enrolled templates, float32
    row_pid: list[str]  # person of each matrix row
    col_pid: list[str]  # person of each template column
    own_col: np.ndarray  # own template column per row, -1 if not enrolled
    image_id: list[str] = field(default_factory=list)  # eligible probes
    pid: list[str] = field(default_factory=list)
    genuine: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    row: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # matrix row
    counts: dict[str, int] = field(default_factory=dict)


def p1_scores(table: pa.Table, st: store.Store) -> P1Scores:
    rows = table.to_pylist()
    probes = [r for r in rows if r["side"] == "probe"]
    refs = [r for r in rows if r["side"] == "reference"]
    p_vec, p_found = benchmark._vectors(st, [r["image_id"] for r in probes])
    r_vec, r_found = benchmark._vectors(st, [r["image_id"] for r in refs])
    pids = sorted({r["pid"] for r in rows})
    index = {p: k for k, p in enumerate(pids)}
    if not r_found.any() or not p_found.any():
        raise ValueError("P1 has no acquired probes or references for this pipeline")
    r_group = np.array([index[r["pid"]] for r in refs], np.int64)
    matrix, columns = benchmark._templates(p_vec[p_found] @ r_vec[r_found].T, r_group[r_found])
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    col_of = {int(g): c for c, g in enumerate(columns)}
    acquired = [r for r, f in zip(probes, p_found, strict=True) if f]
    own = np.array([col_of.get(index[r["pid"]], -1) for r in acquired], np.int64)
    eligible = np.flatnonzero(own >= 0)
    with_reference = {r["pid"] for r in refs}
    not_acquired = [r for r, f in zip(probes, p_found, strict=True) if not f]
    counts = {
        "probes": len(probes),
        "eligible": int(len(eligible)),
        "failure_to_acquire": sum(1 for r in not_acquired if r["pid"] in with_reference),
        "failure_to_enrol": sum(
            1 for r, o in zip(acquired, own, strict=True) if o < 0 and r["pid"] in with_reference
        ),
        "no_registration": sum(1 for r in probes if r["pid"] not in with_reference),
    }
    return P1Scores(
        matrix=matrix,
        row_pid=[r["pid"] for r in acquired],
        col_pid=[pids[int(g)] for g in columns],
        own_col=own,
        image_id=[acquired[i]["image_id"] for i in eligible],
        pid=[acquired[i]["pid"] for i in eligible],
        genuine=matrix[eligible, own[eligible]].astype(np.float32),
        row=eligible.astype(np.int64),
        counts=counts,
    )


def impostors(s: P1Scores, row_ok: np.ndarray | None = None, col_ok: np.ndarray | None = None):
    """Impostor scores of the selected rows and template columns (own template left out)."""
    rows = np.arange(s.matrix.shape[0]) if row_ok is None else np.flatnonzero(row_ok)
    cols = np.arange(s.matrix.shape[1]) if col_ok is None else np.flatnonzero(col_ok)
    sub = s.matrix[np.ix_(rows, cols)]
    keep = np.ones(sub.shape, dtype=bool)
    position = {int(c): j for j, c in enumerate(cols)}
    for i, r in enumerate(rows):
        j = position.get(int(s.own_col[r]))
        if j is not None:
            keep[i, j] = False
    return sub[keep]


def impostor_threshold(values: np.ndarray, fmr: float) -> dict[str, Any]:
    """Threshold t (accept iff score >= t) from impostor scores alone; None if not estimable."""
    values = np.asarray(values, dtype=np.float32)
    n = len(values)
    if n * fmr < MIN_EXPECTED_ERRORS:
        return {"threshold": None, "impostor_comparisons": n, "estimable": False}
    k = int(math.floor(fmr * n + 1e-9))
    cut = np.partition(values, n - k - 1)[n - k - 1]  # the (k+1)-th largest
    t = np.nextafter(np.float32(cut), np.float32(np.inf))
    return {
        "threshold": float(t),
        "impostor_comparisons": n,
        "achieved_fmr": float(np.count_nonzero(values >= t) / n),
        "estimable": True,
    }


def failures(genuine: np.ndarray, threshold: float) -> np.ndarray:
    """1 where the genuine comparison fails (score < threshold), else 0."""
    return (np.asarray(genuine, np.float32) < np.float32(threshold)).astype(np.int8)


def list_threshold(s: P1Scores, fmr: float) -> dict[str, Any]:
    return impostor_threshold(impostors(s), fmr)


def fold_thresholds(s: P1Scores, fold_of: dict[str, int], n_folds: int, fmr: float):
    """Per fold k: threshold from impostors whose probe and template people are not in fold k."""
    row_fold = np.array([fold_of[p] for p in s.row_pid])
    col_fold = np.array([fold_of[p] for p in s.col_pid])
    return {
        k: impostor_threshold(impostors(s, row_fold != k, col_fold != k), fmr)
        for k in range(n_folds)
    }
