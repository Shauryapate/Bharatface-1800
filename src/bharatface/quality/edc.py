"""The error-versus-discard curve (EDC) and its normalised partial area (RQ3).

For probes with a quality score ``q`` (higher = better), a failure label ``y``
(1 = the genuine comparison failed) and a weight ``w`` (1 for the point
estimate; the number of times the probe's person was drawn in an identity
bootstrap replicate), the share ``a`` of the total weight with the lowest
quality is discarded and

    FNMR(a) = remaining failure weight / remaining weight.

**Ties.** Equal scores form one *block*. Whole blocks are discarded from the
lowest upward; the block that straddles the cut loses the same fraction of
every member's weight. This equals the average over every order of the tied
probes, so the curve never depends on input order. A constant score is one
block: FNMR(a) = F at every ``a``, which is also the expectation of a random
discard order - the random reference, nAUC = 1.

**Area.** The curve is evaluated on a fixed grid (0 to 0.20 in steps of 0.001,
201 points) and integrated by the trapezoid rule; the mean height over the
range divided by F = FNMR(0) is the normalised area ``nAUC``. Lower is better.
It is undefined when F = 0.

**Oracle.** Discarding failures first gives FNMR(a) = max(0, F - a) / (1 - a),
whose exact area over [0, A] is min(F, A) + (1 - F) ln(1 - min(F, A)). No
order can do better at any ``a``: at most ``aW`` failure weight can be removed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DISCARD_MAX = 0.20
GRID_STEP = 0.001


def grid(discard_max: float = DISCARD_MAX, step: float = GRID_STEP) -> np.ndarray:
    n = int(round(discard_max / step))
    return np.arange(n + 1, dtype=np.float64) * step


GRID = grid()


@dataclass(frozen=True)
class Ranking:
    """A score's tie blocks, computed once and reused for every replicate."""

    block: np.ndarray  # block index per probe, 0 = lowest quality
    n_blocks: int

    @classmethod
    def of(cls, q: np.ndarray) -> Ranking:
        q = np.asarray(q, dtype=np.float64)
        if q.ndim != 1 or len(q) == 0:
            raise ValueError("need a non-empty vector of scores")
        if not np.all(np.isfinite(q)):
            raise ValueError("scores must be finite (missing scores are excluded, not filled)")
        values, block = np.unique(q, return_inverse=True)
        return cls(block=block.astype(np.int64), n_blocks=len(values))


def curve(
    ranking: Ranking,
    y: np.ndarray,
    w: np.ndarray | None = None,
    alphas: np.ndarray = GRID,
) -> np.ndarray | None:
    """FNMR at each discard share in ``alphas``; None when no weight or no failure weight."""
    y = np.asarray(y, dtype=np.float64)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    if len(y) != len(ranking.block) or len(w) != len(y):
        raise ValueError("scores, labels and weights must have one entry per probe")
    bw = np.bincount(ranking.block, weights=w, minlength=ranking.n_blocks)
    be = np.bincount(ranking.block, weights=w * y, minlength=ranking.n_blocks)
    total, errors = float(bw.sum()), float(be.sum())
    if total <= 0 or errors <= 0:
        return None
    cw = np.concatenate([[0.0], np.cumsum(bw)])  # weight below block j: cw[j]
    ce = np.concatenate([[0.0], np.cumsum(be)])
    discard = np.asarray(alphas, dtype=np.float64) * total
    # j = the block straddling the cut: cw[j] <= discard < cw[j + 1]
    j = np.searchsorted(cw, discard, side="right") - 1
    j = np.clip(j, 0, ranking.n_blocks - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(bw[j] > 0, (discard - cw[j]) / bw[j], 0.0)
    frac = np.clip(frac, 0.0, 1.0)
    removed_errors = ce[j] + frac * be[j]
    remaining = total - discard
    return (errors - removed_errors) / remaining


def area(fnmr: np.ndarray, alphas: np.ndarray = GRID) -> float:
    """Trapezoid area under the curve over the grid."""
    fnmr = np.asarray(fnmr, dtype=np.float64)
    return float(np.sum((fnmr[1:] + fnmr[:-1]) * np.diff(alphas)) / 2)


def nauc(fnmr: np.ndarray | None, alphas: np.ndarray = GRID) -> float | None:
    """Mean height of the curve over the range, divided by F = FNMR(0)."""
    if fnmr is None or fnmr[0] <= 0:
        return None
    span = float(alphas[-1] - alphas[0])
    return area(fnmr, alphas) / span / float(fnmr[0])


def oracle_curve(f: float, alphas: np.ndarray = GRID) -> np.ndarray:
    alphas = np.asarray(alphas, dtype=np.float64)
    return np.maximum(0.0, f - alphas) / (1.0 - alphas)


def oracle_area_exact(f: float, discard_max: float = DISCARD_MAX) -> float:
    """Exact integral of the oracle curve over [0, discard_max] (closed form)."""
    if not 0 < f < 1:
        raise ValueError("F must lie strictly between 0 and 1")
    m = min(f, discard_max)
    return m + (1 - f) * math.log(1 - m)


def oracle_nauc_exact(f: float, discard_max: float = DISCARD_MAX) -> float:
    return oracle_area_exact(f, discard_max) / discard_max / f


def oracle_nauc(f: float, alphas: np.ndarray = GRID) -> float | None:
    """The oracle's nAUC on the same grid and integration rule as every score."""
    if not 0 < f < 1:
        return None
    return nauc(oracle_curve(f, alphas), alphas)


def gain(value: float | None, oracle: float | None) -> float | None:
    """Share of the best possible improvement over random: (1 - nAUC) / (1 - nAUC_oracle)."""
    if value is None or oracle is None or oracle >= 1:
        return None
    return (1 - value) / (1 - oracle)


def estimable(y: np.ndarray, group: np.ndarray, min_failures: int, min_groups: int) -> bool:
    """At least ``min_failures`` failing probes from at least ``min_groups`` people."""
    y = np.asarray(y).astype(bool)
    return int(y.sum()) >= min_failures and len(np.unique(np.asarray(group)[y])) >= min_groups


def replicate_naucs(
    ranking: Ranking, y: np.ndarray, probe_weights: np.ndarray, alphas: np.ndarray = GRID
) -> np.ndarray:
    """nAUC per replicate (rows of ``probe_weights``); NaN where no failure weight was drawn."""
    out = np.full(len(probe_weights), np.nan)
    for r, w in enumerate(probe_weights):
        value = nauc(curve(ranking, y, w, alphas), alphas)
        if value is not None:
            out[r] = value
    return out
