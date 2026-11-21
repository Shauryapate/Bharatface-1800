"""Calibration metrics in bits: Cllr, exact Cllr_min, the bounded PAV map (RQ6, A108).

Everything here works in float64 and never casts scores (the calibration path
of plan_rq6.yaml). Weights are per comparison; Cllr weighs each class to half.

* :func:`cllr` - 0.5 [mean_gen log2(1 + e^-L) + mean_imp log2(1 + e^L)].
* :class:`CllrMin` - exact Cllr_min: weighted PAV on tie groups of exactly equal
  scores. Sorting and grouping are done once; consecutive groups holding one
  class only are merged into runs (mixed groups never). This equals PAV on all
  tie groups for any non-negative weights: inside a one-class run the cumulative
  diagram is a straight line, so the greatest convex minorant has no vertex there.
* :class:`PavMap` - the calibration map Q: PAV with class-balanced weights
  (0.5 / N_gen, 0.5 / N_imp), posteriors bounded to [eps, 1 - eps], lookup by the
  block of the largest fitted score at or below a score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

LOG2 = float(np.log(2.0))


def _arrays(scores, is_gen, weights) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(is_gen, dtype=bool)
    w = np.ones(len(s)) if weights is None else np.asarray(weights, dtype=np.float64)
    if not (len(s) == len(y) == len(w)):
        raise ValueError("scores, labels and weights need the same length")
    return s, y, w


def cllr(llr, is_gen, weights=None) -> float:
    """Cllr in bits; NaN when either class has no weight."""
    s, y, w = _arrays(llr, is_gen, weights)
    wg, wi = w[y], w[~y]
    tg, ti = wg.sum(), wi.sum()
    if tg <= 0 or ti <= 0:
        return float("nan")
    lg = np.logaddexp(0.0, -s[y]) / LOG2
    li = np.logaddexp(0.0, s[~y]) / LOG2
    return float(0.5 * (wg @ lg / tg + wi @ li / ti))


def pav(gen_mass: np.ndarray, imp_mass: np.ndarray) -> np.ndarray:
    """Weighted PAV of y on ordered points; returns the fitted posterior per point.

    Points with no mass take their block's value (NaN if the block has none).
    """
    a = np.asarray(gen_mass, np.float64)
    b = np.asarray(imp_mass, np.float64)
    blk_a: list[float] = []
    blk_b: list[float] = []
    blk_n: list[int] = []
    for ak, bk in zip(a.tolist(), b.tolist(), strict=True):
        ca, cb, cn = ak, bk, 1
        while blk_a:
            pa_, pb_ = blk_a[-1], blk_b[-1]
            if pa_ + pb_ <= 0 or (ca + cb > 0 and pa_ * (ca + cb) > ca * (pa_ + pb_)):
                ca, cb, cn = ca + pa_, cb + pb_, cn + blk_n[-1]
                blk_a.pop()
                blk_b.pop()
                blk_n.pop()
            else:
                break
        blk_a.append(ca)
        blk_b.append(cb)
        blk_n.append(cn)
    out = np.empty(len(a))
    pos = 0
    for ca, cb, cn in zip(blk_a, blk_b, blk_n, strict=True):
        out[pos : pos + cn] = ca / (ca + cb) if ca + cb > 0 else np.nan
        pos += cn
    return out


def _loss(gen_mass: np.ndarray, imp_mass: np.ndarray, fit: np.ndarray) -> float:
    tg, ti = gen_mass.sum(), imp_mass.sum()
    if tg <= 0 or ti <= 0:
        return float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.where(gen_mass > 0, gen_mass * -np.log2(fit), 0.0)
        li = np.where(imp_mass > 0, imp_mass * -np.log2(1.0 - fit), 0.0)
    return float(0.5 * (lg.sum() / tg + li.sum() / ti))


class CllrMin:
    """Exact Cllr_min for one fixed set of scores and labels, any weights."""

    def __init__(self, scores, is_gen):
        s, y, _ = _arrays(scores, is_gen, None)
        if not np.all(np.isfinite(s)):
            raise ValueError("Cllr_min needs finite scores (calibration path)")
        self.order = np.argsort(s, kind="stable")
        sorted_s = s[self.order]
        self.gen_sorted = y[self.order]
        new = np.r_[True, sorted_s[1:] != sorted_s[:-1]] if len(s) else np.zeros(0, bool)
        self.group = np.cumsum(new) - 1
        self.n_groups = int(self.group[-1]) + 1 if len(s) else 0
        has_g = np.bincount(self.group, self.gen_sorted.astype(float), self.n_groups) > 0
        has_i = np.bincount(self.group, (~self.gen_sorted).astype(float), self.n_groups) > 0
        kind = np.where(has_g & has_i, 2, np.where(has_g, 1, 0))
        start = np.r_[True, (kind[1:] != kind[:-1]) | (kind[1:] == 2) | (kind[:-1] == 2)]
        run_of_group = np.cumsum(start) - 1
        self.run = run_of_group[self.group]
        self.n_runs = int(run_of_group[-1]) + 1 if self.n_groups else 0

    def _masses(self, weights, unit, n) -> tuple[np.ndarray, np.ndarray]:
        w = np.ones(len(self.order)) if weights is None else np.asarray(weights, np.float64)
        ws = w[self.order]
        g = np.bincount(unit, np.where(self.gen_sorted, ws, 0.0), n)
        i = np.bincount(unit, np.where(self.gen_sorted, 0.0, ws), n)
        return g, i

    def value(self, weights=None, *, compressed: bool = True) -> float:
        """Cllr_min in bits; NaN when either class has no weight."""
        unit, n = (self.run, self.n_runs) if compressed else (self.group, self.n_groups)
        g, i = self._masses(weights, unit, n)
        tg, ti = g.sum(), i.sum()
        if tg <= 0 or ti <= 0:
            return float("nan")
        return _loss(g, i, pav(0.5 * g / tg, 0.5 * i / ti))


def bounded_logit(p, eps: float) -> np.ndarray:
    q = np.clip(np.asarray(p, np.float64), eps, 1.0 - eps)
    return np.log(q) - np.log1p(-q)


@dataclass(frozen=True)
class PavMap:
    """Q: score -> class-balanced posterior, piecewise constant, fitted by PAV."""

    starts: np.ndarray  # first (smallest) fitted score of each block, ascending
    posterior: np.ndarray  # unbounded PAV posterior of each block
    n_genuine: int
    n_impostor: int

    @classmethod
    def fit(cls, scores, is_gen) -> PavMap:
        s, y, _ = _arrays(scores, is_gen, None)
        n_gen, n_imp = int(y.sum()), int((~y).sum())
        if n_gen == 0 or n_imp == 0:
            raise ValueError("a calibration map needs both classes")
        if not np.all(np.isfinite(s)):
            raise ValueError("a calibration map needs finite scores")
        order = np.argsort(s, kind="stable")
        ss, ys = s[order], y[order]
        new = np.r_[True, ss[1:] != ss[:-1]]
        group = np.cumsum(new) - 1
        n = int(group[-1]) + 1
        g = np.bincount(group, ys * (0.5 / n_gen), n)
        i = np.bincount(group, (~ys) * (0.5 / n_imp), n)
        fit = pav(g, i)
        uniq = ss[new]
        block_start = np.r_[True, fit[1:] != fit[:-1]]
        return cls(uniq[block_start], fit[block_start], n_gen, n_imp)

    def posterior_of(self, scores) -> np.ndarray:
        s = np.asarray(scores, np.float64)
        k = np.searchsorted(self.starts, s, side="right") - 1
        return self.posterior[np.clip(k, 0, len(self.starts) - 1)]

    def llr(self, scores, eps: float) -> np.ndarray:
        return bounded_logit(self.posterior_of(scores), eps)

    def outside_range(self, scores, upper: float) -> float:
        """Share of scores below the first or above ``upper`` (the largest fitted score)."""
        s = np.asarray(scores, np.float64)
        if len(s) == 0:
            return 0.0
        return float(((s < self.starts[0]) | (s > upper)).mean())

    def as_dict(self) -> dict[str, Any]:
        return {
            "starts": [float(v) for v in self.starts],
            "posterior": [float(v) for v in self.posterior],
            "n_genuine": self.n_genuine,
            "n_impostor": self.n_impostor,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PavMap:
        return cls(
            np.asarray(d["starts"], np.float64),
            np.asarray(d["posterior"], np.float64),
            int(d["n_genuine"]),
            int(d["n_impostor"]),
        )


def reliability(llr, is_gen, bins: int = 10) -> list[dict[str, float]]:
    """Equal-count bins of the LLR: mean predicted vs observed class-balanced posterior."""
    s, y, _ = _arrays(llr, is_gen, None)
    n_gen, n_imp = int(y.sum()), int((~y).sum())
    if n_gen == 0 or n_imp == 0 or len(s) < bins:
        return []
    order = np.argsort(s, kind="stable")
    out = []
    for part in np.array_split(order, bins):
        g = y[part].sum() / n_gen
        i = (~y[part]).sum() / n_imp
        pred = 1.0 / (1.0 + np.exp(-s[part]))
        out.append(
            {
                "llr_low": float(s[part].min()),
                "llr_high": float(s[part].max()),
                "predicted": float(pred.mean()),
                "observed": float(g / (g + i)) if g + i > 0 else float("nan"),
            }
        )
    return out
