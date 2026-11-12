"""The identity bootstrap (decision A10).

Comparisons that share a person are correlated: one hard-to-recognise employee
produces many failed comparisons at once. Resampling *comparisons* would treat
them as independent evidence and give intervals that are too narrow. So a
replicate resamples **identities** with replacement, and every comparison
inherits the multiplicity of the identities it belongs to (see
``verification.py``).

**Paired comparisons.** Two methods are compared on the *same* replicates:
:func:`draws` is generated once from a fixed seed and passed to both, so
the difference in each replicate is measured on the same people. The
interval of that difference answers "is A better than B on this population?";
two separate intervals that overlap do not.

Percentile intervals (2.5 % and 97.5 %) are used; a replicate in which a
metric is undefined (for example no genuine weight drawn) is dropped and
counted.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

DEFAULT_REPLICATES = 1000
DEFAULT_SEED = 20261112


def draws(n_groups: int, replicates: int, seed: int = DEFAULT_SEED) -> np.ndarray:
    """``replicates`` x ``n_groups`` multiplicities: how often each identity was drawn."""
    if n_groups < 1 or replicates < 1:
        raise ValueError("need at least one identity and one replicate")
    rng = np.random.default_rng(seed)
    out = np.empty((replicates, n_groups), np.int32)
    for r in range(replicates):
        out[r] = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
    return out


def interval(values: np.ndarray, level: float = 0.95) -> dict[str, float | int | None]:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return {"low": None, "high": None, "replicates": 0}
    alpha = (1 - level) / 2
    low, high = np.percentile(finite, [100 * alpha, 100 * (1 - alpha)])
    return {"low": float(low), "high": float(high), "replicates": int(len(finite))}


def replicate(
    statistic: Callable[[np.ndarray], dict[str, float | None]],
    weights: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate ``statistic(identity_weights)`` on every row of ``weights``.

    A replicate where the statistic is undefined (raises ``ValueError``, or
    returns ``None`` for a metric) contributes NaN, which :func:`interval` drops.
    """
    results: list[dict[str, float | None]] = []
    for row in weights:
        try:
            results.append(statistic(row))
        except ValueError:  # e.g. a replicate that drew no genuine weight
            results.append({})
    names = sorted({name for result in results for name in result})
    return {
        name: np.array(
            [np.nan if r.get(name) is None else float(r[name]) for r in results], np.float64
        )
        for name in names
    }


def with_intervals(
    point: dict[str, float | None], replicated: dict[str, np.ndarray]
) -> dict[str, Any]:
    """``{metric: {"value": v, "ci95": {...}}}`` for every metric in ``point``."""
    out: dict[str, Any] = {}
    for name, value in point.items():
        out[name] = {
            "value": value,
            "ci95": interval(replicated[name])
            if value is not None and name in replicated
            else None,
        }
    return out


def paired_difference(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Interval of ``a - b`` over the same replicates, and whether it excludes zero."""
    diff = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    ci = interval(diff)
    excludes_zero = (
        ci["low"] is not None and ci["high"] is not None and (ci["low"] > 0 or ci["high"] < 0)
    )
    return {"ci95": ci, "excludes_zero": bool(excludes_zero)}
