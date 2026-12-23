"""Partial-gap cases (only dP1 or only dP2 estimable), synthetic lab, old vs new."""

from __future__ import annotations

import numpy as np
import pytest
from test_rq6_study import lab  # noqa: F401
from test_verify_a139_equivalence import OLD, _check, _run, new

from bharatface.metrics import verification as ver
from bharatface.studies import common


def _which(lab):  # noqa: F811
    seen = {}
    orig = ver.VerificationData.estimable

    def spy(self, t):
        seen[self.n_impostor] = seen.get(self.n_impostor, 0) + 1
        return orig(self, t)

    ver.VerificationData.estimable = spy
    try:
        _run(new, lab)
    finally:
        ver.VerificationData.estimable = orig
    return sorted(seen), ver.MIN_EXPECTED_ERRORS


def test_impostor_counts(lab):  # noqa: F811
    print("n_impostor counts, MIN:", _which(lab))


@pytest.mark.parametrize("keep", ["P1only", "P2only"])
def test_partial_gap(lab, keep):  # noqa: F811
    """Force exactly one protocol's rates to be not estimable (both versions alike)."""
    counts, _ = _which(lab)
    small, large = counts[0], counts[-1]
    # estimable iff n_impostor is the chosen one
    chosen = {"P1only": None, "P2only": None}
    # decide by identity of protocol via impostor count: smaller count -> one protocol
    allowed = {small} if keep == "P1only" else {large}

    orig_rate = common.rate

    def patched(vd, fmr, weights):
        if vd.n_impostor not in allowed:
            return None, np.full(len(weights), np.nan)
        return orig_rate(vd, fmr, weights)

    def wrap(mod):
        inner = mod.evaluate_list

        def ev(*a, **k):
            common.rate = patched
            try:
                return inner(*a, **k)
            finally:
                common.rate = orig_rate

        return inner, ev

    saved = []
    try:
        for mod in (OLD, new):
            inner, ev = wrap(mod)
            saved.append((mod, inner))
            mod.evaluate_list = ev
        old = _run(OLD, lab)
        new_ = _run(new, lab)
    finally:
        for mod, inner in saved:
            mod.evaluate_list = inner
    _check(old, new_)
    shapes = {}
    for v, byp in new_["results"].items():
        for pipe, r in byp.items():
            g = r["gap"]
            shapes[(v, pipe)] = (sorted(g), sorted(old["results"][v][pipe]["gap"]))
            assert "estimable" not in g and "applicable" not in g
            assert old["results"][v][pipe]["gap"] == {}
    print(keep, chosen, shapes)
    assert new_["phase10_inputs"] == old["phase10_inputs"]
    assert new_["verdict"] == old["verdict"]
