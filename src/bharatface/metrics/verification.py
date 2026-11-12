"""Verification metrics with identity weights, built for fast bootstrapping.

Every comparison belongs to identities: a genuine comparison to one identity,
an impostor comparison to two (the probe's and the reference's), or to one in
the one-sided case (open-set identification, where an impostor "comparison" is
one non-mated search). A bootstrap replicate draws identities with replacement;
an identity drawn *k* times gives each of its comparisons weight *k*, and an
impostor comparison between identities drawn *k* and *l* times gets weight
*k* x *l*. Plain point estimates are the special case "every weight is 1".

The expensive part, sorting all scores, is done **once** in
:class:`VerificationData`. Each replicate is then a gather, a cumulative sum
and a few binary searches: linear in the number of comparisons, so 1,000
replicates over millions of impostor scores take seconds to minutes.

The error curve is evaluated at every distinct score value ``v`` (accept when
score >= v), plus the "accept nothing" point (FMR 0, FNMR 1). FMR rises and
FNMR falls as ``v`` decreases, so both are monotone along the curve.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

DEFAULT_TARGETS = (1e-2, 1e-3, 1e-4)
MIN_EXPECTED_ERRORS = 10


@dataclass
class Curve:
    thresholds: np.ndarray  # descending; index 0 is +inf ("accept nothing")
    fmr: np.ndarray
    fnmr: np.ndarray
    impostor_weight: float
    genuine_weight: float

    def at_fmr(self, target: float) -> tuple[float, float]:
        """(FNMR, threshold) at the most permissive threshold with FMR <= target."""
        i = int(np.searchsorted(self.fmr, target, side="right")) - 1
        return float(self.fnmr[i]), float(self.thresholds[i])

    def at_threshold(self, threshold: float) -> tuple[float, float]:
        """(FMR, FNMR) when accepting scores >= threshold."""
        # thresholds descend; the last point whose threshold is still >= the given one
        i = int(np.searchsorted(-self.thresholds, -threshold, side="right")) - 1
        return float(self.fmr[i]), float(self.fnmr[i])

    def eer(self) -> float:
        """Equal error rate, linearly interpolated where FNMR crosses FMR."""
        diff = self.fnmr - self.fmr  # +1 at the start, falls monotonically
        k = int(np.argmax(diff <= 0)) if (diff <= 0).any() else len(diff) - 1
        if k == 0:
            return float(self.fmr[0])
        d0, d1 = diff[k - 1], diff[k]
        t = d0 / (d0 - d1) if d0 != d1 else 0.0
        return float(self.fmr[k - 1] + t * (self.fmr[k] - self.fmr[k - 1]))


class VerificationData:
    """Genuine and impostor scores with the identities each comparison belongs to.

    ``genuine_group``: identity index per genuine score.
    ``impostor_groups``: one array (one-sided) or two arrays (two-sided) of
    identity indices per impostor score.

    Two evaluation paths give identical answers (a test checks this on random
    data with ties and weights):

    * :meth:`curve` builds the whole error curve; used for point estimates of
      thresholds and the DET curve.
    * :meth:`summary` uses genuine and impostor scores sorted separately, one
      cumulative sum of the impostor weights and binary searches. This is the
      path every bootstrap replicate takes: about ten times faster on millions
      of impostor comparisons.
    """

    def __init__(
        self,
        genuine: np.ndarray,
        genuine_group: np.ndarray,
        impostor: np.ndarray,
        impostor_groups: Sequence[np.ndarray],
        n_groups: int,
    ):
        genuine = np.asarray(genuine, dtype=np.float32)
        impostor = np.asarray(impostor, dtype=np.float32)
        if len(genuine) == 0 or len(impostor) == 0:
            raise ValueError("need at least one genuine and one impostor score")
        mismatched = any(len(g) != len(impostor) for g in impostor_groups)
        if len(genuine_group) != len(genuine) or mismatched:
            raise ValueError("every score needs its identity index")
        if len(impostor_groups) not in (1, 2):
            raise ValueError("impostor comparisons belong to one or two identities")
        self.n_groups = n_groups
        self.n_genuine = len(genuine)
        self.n_impostor = len(impostor)
        self.genuine_mean = float(genuine.mean())
        self.impostor_mean = float(impostor.mean())

        g_order = np.argsort(genuine, kind="stable")  # ascending
        self._gen = genuine[g_order]
        self._gen_group = np.asarray(genuine_group, dtype=np.int32)[g_order]
        i_order = np.argsort(-impostor, kind="stable")  # descending
        self._imp = impostor[i_order]
        self._neg_imp = -self._imp  # ascending, for binary search
        self._imp_groups = [np.asarray(g, dtype=np.int32)[i_order] for g in impostor_groups]

    # ----------------------------------------------------------------- weights

    def _weights(self, identity_weights: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        if identity_weights is None:
            return np.ones(self.n_genuine, np.float64), np.ones(self.n_impostor, np.float64)
        w = np.asarray(identity_weights, dtype=np.float64)
        gen = w[self._gen_group]
        imp = w[self._imp_groups[0]]
        if len(self._imp_groups) == 2:
            imp = imp * w[self._imp_groups[1]]
        return gen, imp

    # ----------------------------------------------------------------- full curve

    def curve(self, identity_weights: np.ndarray | None = None) -> Curve:
        gen_w, imp_w = self._weights(identity_weights)
        scores = np.concatenate([self._gen, self._imp])
        order = np.argsort(-scores, kind="stable")
        ordered = scores[order]
        is_gen = order < self.n_genuine
        cum_gen = np.where(is_gen, np.concatenate([gen_w, np.zeros(self.n_impostor)])[order], 0)
        cum_imp = np.where(~is_gen, np.concatenate([np.zeros(self.n_genuine), imp_w])[order], 0)
        np.cumsum(cum_gen, out=cum_gen)
        np.cumsum(cum_imp, out=cum_imp)
        total_gen, total_imp = cum_gen[-1], cum_imp[-1]
        if total_gen <= 0 or total_imp <= 0:
            raise ValueError("a replicate without genuine or impostor weight")
        # the last index of every run of equal scores: the only valid cut points
        ends = np.append(np.flatnonzero(ordered[1:] != ordered[:-1]), len(ordered) - 1)
        return Curve(
            thresholds=np.concatenate([[np.inf], ordered[ends]]),
            fmr=np.concatenate([[0.0], cum_imp[ends] / total_imp]),
            fnmr=np.concatenate([[1.0], 1.0 - cum_gen[ends] / total_gen]),
            impostor_weight=float(total_imp),
            genuine_weight=float(total_gen),
        )

    # ----------------------------------------------------------------- fast path

    def _fast(self, identity_weights: np.ndarray | None) -> _Fast:
        gen_w, imp_w = self._weights(identity_weights)
        cum_gen = np.cumsum(gen_w)
        cum_imp = np.cumsum(imp_w)
        if cum_gen[-1] <= 0 or cum_imp[-1] <= 0:
            raise ValueError("a replicate without genuine or impostor weight")
        return _Fast(self, cum_gen, cum_imp)

    # ----------------------------------------------------------------- summary

    def estimable(self, target: float) -> bool:
        return self.n_impostor * target >= MIN_EXPECTED_ERRORS

    def summary(
        self,
        targets: Sequence[float] = DEFAULT_TARGETS,
        identity_weights: np.ndarray | None = None,
    ) -> dict[str, float | None]:
        fast = self._fast(identity_weights)
        out: dict[str, float | None] = {"eer": fast.eer()}
        for t in targets:
            out[f"fnmr@fmr={t:g}"] = fast.fnmr_at_fmr(t) if self.estimable(t) else None
        return out

    def det_points(self, n: int = 60) -> list[dict[str, float]]:
        """A compact DET curve for later charts: FNMR at log-spaced FMR values."""
        c = self.curve()
        lowest = max(1.0 / self.n_impostor, 1e-6)
        points = []
        for fmr in np.logspace(np.log10(lowest), 0, n):
            fnmr, threshold = c.at_fmr(float(fmr))
            finite = bool(np.isfinite(threshold))
            points.append(
                {
                    "fmr": float(fmr),
                    "fnmr": fnmr,
                    "threshold": round(threshold, 5) if finite else None,
                }
            )
        return points


class _Fast:
    """Rates from separately sorted scores and cumulative weights (see summary)."""

    def __init__(self, data: VerificationData, cum_gen: np.ndarray, cum_imp: np.ndarray):
        self.d = data
        self.cum_gen = cum_gen  # over genuine scores, ascending
        self.cum_imp = cum_imp  # over impostor scores, descending
        self.total_gen = float(cum_gen[-1])
        self.total_imp = float(cum_imp[-1])

    # Search values are float32 like the arrays: a Python float would make numpy
    # upcast the whole array to float64 on every search (measured: 8 ms per
    # call on 8 million scores, the dominant cost of a replicate).

    def _gen_at_most(self, value: np.float32) -> float:
        k = int(np.searchsorted(self.d._gen, np.float32(value), side="right"))
        return float(self.cum_gen[k - 1]) / self.total_gen if k else 0.0

    def _gen_below(self, value: np.float32) -> float:
        k = int(np.searchsorted(self.d._gen, np.float32(value), side="left"))
        return float(self.cum_gen[k - 1]) / self.total_gen if k else 0.0

    def _imp_at_least(self, value: np.float32) -> float:
        k = int(np.searchsorted(self.d._neg_imp, -np.float32(value), side="right"))
        return float(self.cum_imp[k - 1]) / self.total_imp if k else 0.0

    def _imp_above(self, value: np.float32) -> float:
        k = int(np.searchsorted(self.d._neg_imp, -np.float32(value), side="left"))
        return float(self.cum_imp[k - 1]) / self.total_imp if k else 0.0

    def fnmr_at_fmr(self, target: float) -> float:
        # the first impostor (in descending order) whose inclusion exceeds the
        # allowance; the threshold must sit just above its value, so every
        # genuine score at or below that value is a miss
        allowed = target * self.total_imp * (1 + 1e-12)
        k = int(np.searchsorted(self.cum_imp, allowed, side="right"))
        if k >= self.d.n_impostor:
            return 0.0
        return self._gen_at_most(self.d._imp[k])

    def eer(self) -> float:
        imp = self.d._imp

        def gap(k: int) -> float:  # FNMR - FMR when accepting scores >= imp[k]
            v = imp[k]
            return self._gen_below(v) - self._imp_at_least(v)

        lo, hi = 0, self.d.n_impostor - 1  # gap(hi) <= 0: FMR is 1 there
        if gap(lo) > 0:
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if gap(mid) > 0:
                    lo = mid
                else:
                    hi = mid
            k = hi
        else:
            k = 0
        v = imp[k]
        fmr_before = self._imp_above(v)  # threshold just above v
        fnmr_before = self._gen_at_most(v)
        if fnmr_before <= fmr_before:  # crossed while only genuine scores changed
            return fmr_before
        fmr_after, fnmr_after = self._imp_at_least(v), self._gen_below(v)
        d0, d1 = fnmr_before - fmr_before, fnmr_after - fmr_after
        t = d0 / (d0 - d1) if d0 != d1 else 0.0
        return fmr_before + t * (fmr_after - fmr_before)


def simple(genuine: Sequence[float], impostor: Sequence[float]) -> VerificationData:
    """Unweighted data with one identity per comparison: for tests and small checks."""
    genuine = np.asarray(genuine, np.float32)
    impostor = np.asarray(impostor, np.float32)
    return VerificationData(
        genuine, np.zeros(len(genuine), np.int64), impostor, [np.zeros(len(impostor), np.int64)], 1
    )
