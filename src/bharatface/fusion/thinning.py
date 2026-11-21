"""Person folds and deterministic impostor thinning (plan_rq6.yaml).

* fold of a person: ``int(sha256("rq6-folds/v1:" + pid)[:16], 16) mod 5``;
* thinning of a fitting set's impostors: every impostor with cosine >= tau is
  kept with weight 1, tau = the ceil(0.99 N)-th smallest impostor cosine; below
  tau an impostor is kept iff ``int(sha256("rq6-imp/v1:" + probe image_id + ":" +
  template pid)[:16], 16) mod 100 == 0``, with weight W_STAR.

The hash reads identifiers in memory only; nothing here is written anywhere.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

N_FOLDS = 5
FOLD_SALT = "rq6-folds/v1"
IMP_SALT = "rq6-imp/v1"
KEEP_MOD = 100
TAIL_SHARE = 0.99
# P(h mod 100 == 0) for uniform 64-bit h is (2^64 + 84) / (100 * 2^64); its inverse
# 100 * 2^64 / (2^64 + 84) = 100 - 4.55e-16 rounds to exactly 100.0 in float64.
W_STAR = float(100 * 2**64 / (2**64 + 84))


def _h(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def fold_of(pid: str) -> int:
    return _h(f"{FOLD_SALT}:{pid}") % N_FOLDS


def keep_matrix(probe_image_ids: Sequence[str], template_pids: Sequence[str]) -> np.ndarray:
    """probes x templates: True where the remainder rule keeps the pair."""
    out = np.zeros((len(probe_image_ids), len(template_pids)), dtype=bool)
    for r, image_id in enumerate(probe_image_ids):
        prefix = f"{IMP_SALT}:{image_id}:"
        out[r] = [_h(prefix + pid) % KEEP_MOD == 0 for pid in template_pids]
    return out


def tau(impostor_scores: np.ndarray) -> float:
    """The ceil(0.99 N)-th smallest impostor score (1-based, no interpolation)."""
    n = len(impostor_scores)
    if n == 0:
        raise ValueError("no impostor comparisons to thin")
    k = math.ceil(TAIL_SHARE * n) - 1
    return float(np.partition(np.asarray(impostor_scores), k)[k])


def select(scores: np.ndarray, kept_by_hash: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Indices and weights of the thinned impostor sample, with the reported counts."""
    scores = np.asarray(scores)
    t = tau(scores)
    tail = scores >= t
    keep = tail | kept_by_hash
    idx = np.flatnonzero(keep)
    weights = np.where(tail[idx], 1.0, W_STAR)
    n_tail, n_kept = int(tail.sum()), int((keep & ~tail).sum())
    n_hat = n_tail + W_STAR * n_kept
    report: dict[str, Any] = {
        "impostors": int(len(scores)),
        "tau": t,
        "tail": n_tail,
        "ties_at_tau": int((scores == t).sum()),
        "remainder": int(len(scores) - n_tail),
        "kept_from_remainder": n_kept,
        "keep_rate": n_kept / max(1, len(scores) - n_tail),
        "n_hat": n_hat,
        "n_hat_over_n": n_hat / len(scores),
    }
    return idx, weights, report
