"""Identification metrics: rank-k (closed set) and FNIR at FPIR (open set).

Input is a score matrix ``probes x gallery identities`` (an identity's score
is already the best over its gallery images) and, per probe, the column of its
mate or a marker:

* ``>= 0``     the mate's column (a *mated* search);
* ``NOT_ENROLLED`` (-2) a mated search whose mate has no usable gallery image
  for this pipeline: a miss in every open-set rate (end to end);
* ``NON_MATED`` (-1) the person is not in the gallery at all.

**Rank** is pessimistic: other identities with a score *equal* to the mate's
are ranked ahead of it. **Open set** (NIST FRVT convention, rank 1):

* FPIR(t): share of non-mated searches whose best score is >= t.
* FNIR(t): share of mated searches that do *not* return the mate at rank 1
  with a score >= t.

FNIR at FPIR = x is therefore FNMR at FMR = x on a curve whose "genuine"
scores are the mate's score when it ranks first (otherwise a score below any
threshold) and whose "impostor" scores are the non-mated top scores: the
verification machinery, including the identity bootstrap, is reused as is.
Impostor weights are one-sided here: a non-mated search belongs to one person.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .verification import VerificationData

NON_MATED = -1
NOT_ENROLLED = -2
MISS_SCORE = -2.0  # below any cosine similarity
FPIR_TARGETS = (0.1, 0.01)


@dataclass
class IdentificationData:
    rank: np.ndarray  # per mated search; a huge number when the mate is not enrolled
    mate_score: np.ndarray  # per mated search; MISS_SCORE when not enrolled
    mated_group: np.ndarray
    nonmated_top: np.ndarray
    nonmated_group: np.ndarray
    n_groups: int

    @property
    def enrolled(self) -> np.ndarray:
        return self.mate_score > MISS_SCORE

    def rank_rates(
        self, ks: Sequence[int] = (1, 5), identity_weights: np.ndarray | None = None
    ) -> dict[str, float | None]:
        """Closed-set hit rate at rank k, over mated searches whose mate is enrolled."""
        mask = self.enrolled
        if identity_weights is None:
            w = np.ones(int(mask.sum()))
        else:
            w = identity_weights[self.mated_group[mask]]
        total = float(w.sum())
        if total <= 0:
            raise ValueError("no mated weight in this replicate")
        ranks = self.rank[mask]
        return {f"rank{k}": float(w[ranks <= k].sum() / total) for k in ks}

    def open_set(self) -> VerificationData:
        first = (self.rank == 1) & self.enrolled
        genuine = np.where(first, self.mate_score, MISS_SCORE).astype(np.float32)
        return VerificationData(
            genuine,
            self.mated_group,
            self.nonmated_top,
            [self.nonmated_group],
            self.n_groups,
        )


def from_scores(
    scores: np.ndarray, mate_column: np.ndarray, probe_group: np.ndarray, n_groups: int
) -> IdentificationData:
    scores = np.asarray(scores, dtype=np.float32)
    mate_column = np.asarray(mate_column, dtype=np.int64)
    probe_group = np.asarray(probe_group, dtype=np.int64)
    if scores.ndim != 2 or len(scores) != len(mate_column) or scores.shape[1] == 0:
        raise ValueError("scores must be probes x gallery, with one mate entry per probe")

    mated = mate_column != NON_MATED
    enrolled = mate_column >= 0
    rows = np.flatnonzero(enrolled)
    mate_score = np.full(len(mate_column), MISS_SCORE, np.float32)
    mate_score[rows] = scores[rows, mate_column[rows]]
    rank = np.full(len(mate_column), np.iinfo(np.int32).max, np.int64)
    # pessimistic: count every gallery identity scoring at least the mate's score
    rank[rows] = (scores[rows] >= mate_score[rows, None]).sum(axis=1)

    non = ~mated
    return IdentificationData(
        rank=rank[mated],
        mate_score=mate_score[mated],
        mated_group=probe_group[mated],
        nonmated_top=scores[non].max(axis=1) if non.any() else np.zeros(0, np.float32),
        nonmated_group=probe_group[non],
        n_groups=n_groups,
    )
