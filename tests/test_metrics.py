"""Metrics against hand-computed answers and brute force (plan §10, metric correctness)."""

from __future__ import annotations

import numpy as np
import pytest

from bharatface.metrics import bootstrap
from bharatface.metrics import identification as ident
from bharatface.metrics.verification import VerificationData, simple

# --------------------------------------------------------------------- verification, by hand

GEN = [0.9, 0.8, 0.7, 0.2]
IMP = [0.1, 0.3, 0.5, 0.75]


def test_rates_at_a_threshold_by_hand():
    c = simple(GEN, IMP).curve()
    assert c.at_threshold(0.75) == (0.25, 0.5)  # 0.75 >= 0.75 matches; 0.7 and 0.2 miss
    assert c.at_threshold(0.95) == (0.0, 1.0)
    assert c.at_threshold(0.0) == (1.0, 0.0)


def test_fnmr_at_fmr_takes_the_most_permissive_threshold():
    c = simple(GEN, IMP).curve()
    # FMR <= 0.25 holds down to threshold 0.7 (only 0.75 matches), not at 0.5
    assert c.at_fmr(0.25) == pytest.approx((0.25, 0.7))
    # FMR = 0 holds down to 0.8: genuine 0.7 and 0.2 miss
    assert c.at_fmr(0.0) == pytest.approx((0.5, 0.8))
    assert c.at_fmr(1.0)[0] == 0.0


def test_eer_by_hand():
    # the curve crosses at threshold 0.7, where FMR = FNMR = 0.25
    assert simple(GEN, IMP).curve().eer() == pytest.approx(0.25)


def test_eer_interpolates_between_points():
    # a genuine and an impostor tie at 0.5: in one step FMR goes 0 -> 0.5 and
    # FNMR 0.5 -> 0, so the straight line between the two points crosses at 0.25
    assert simple([0.9, 0.5], [0.5, 0.1]).curve().eer() == pytest.approx(0.25)


def test_ties_in_impostor_scores_are_never_split():
    c = simple([0.5, 0.9], [0.5, 0.5, 0.5, 0.1]).curve()
    # accepting 0.5 gives FMR 0.75 > 0.5, so the threshold must stay above 0.5
    fnmr, threshold = c.at_fmr(0.5)
    assert threshold == pytest.approx(0.9) and fnmr == 0.5


def test_brute_force_agreement_on_random_scores():
    rng = np.random.default_rng(1)
    gen = rng.normal(0.6, 0.15, 400).round(3)  # rounding creates ties on purpose
    imp = rng.normal(0.1, 0.12, 5000).round(3)
    c = simple(gen, imp).curve()
    for target in (0.0, 0.001, 0.01, 0.1, 0.5):
        best = None
        for t in np.unique(np.concatenate([gen, imp, [np.inf]])):
            if (imp >= t).mean() <= target:
                fnmr = (gen < t).mean()
                best = fnmr if best is None else min(best, fnmr)
        assert c.at_fmr(target)[0] == pytest.approx(best), target


def test_estimability_rule():
    data = simple([0.9] * 5, list(np.linspace(0, 0.5, 500)))
    out = data.summary((1e-1, 1e-2, 1e-3))
    assert out["fnmr@fmr=0.1"] is not None  # 50 expected false matches
    assert out["fnmr@fmr=0.01"] is None  # 5 expected: below 10
    assert out["fnmr@fmr=0.001"] is None


def test_empty_inputs_are_refused():
    with pytest.raises(ValueError):
        simple([], [0.1])
    with pytest.raises(ValueError):
        VerificationData(np.ones(2), np.zeros(1), np.ones(2), [np.zeros(2)], 1)


# --------------------------------------------------------------------- weights


def test_identity_weights_equal_duplicated_comparisons():
    """Drawing identity 1 twice must equal listing its comparisons twice."""
    gen, gen_g = np.array([0.9, 0.6, 0.4]), np.array([0, 1, 2])
    imp = np.array([0.2, 0.5, 0.3, 0.7])
    a, b = np.array([0, 1, 1, 2]), np.array([1, 0, 2, 0])
    weighted = VerificationData(gen, gen_g, imp, [a, b], 3).curve(np.array([1, 2, 0]))

    # identity 2 drawn 0 times, identity 1 twice: weights gen [1,2,0], imp [2,2,0,0]
    dup = simple([0.9, 0.6, 0.6], [0.2, 0.2, 0.5, 0.5])
    plain = dup.curve()
    for t in (0.95, 0.65, 0.55, 0.3, 0.0):
        assert weighted.at_threshold(t) == pytest.approx(plain.at_threshold(t))


def test_one_sided_weights():
    data = VerificationData(
        np.array([0.9]), np.array([0]), np.array([0.5, 0.6]), [np.array([0, 1])], 2
    )
    c = data.curve(np.array([1, 3]))  # the 0.6 impostor counts three times
    assert c.at_threshold(0.55)[0] == pytest.approx(0.75)


# --------------------------------------------------------------------- bootstrap


def test_draws_are_reproducible_and_complete():
    a = bootstrap.draws(50, 20, seed=7)
    assert a.shape == (20, 50) and (a.sum(axis=1) == 50).all()
    assert np.array_equal(a, bootstrap.draws(50, 20, seed=7))
    assert not np.array_equal(a, bootstrap.draws(50, 20, seed=8))


def test_interval_and_paired_difference():
    values = np.arange(1001, dtype=float)
    ci = bootstrap.interval(values)
    assert ci["low"] == pytest.approx(25.0) and ci["high"] == pytest.approx(975.0)
    same = bootstrap.paired_difference(values, values)
    assert same["ci95"]["low"] == 0 and not same["excludes_zero"]
    shifted = bootstrap.paired_difference(values + 5, values)
    assert shifted["excludes_zero"]
    assert bootstrap.interval(np.array([np.nan]))["low"] is None


def test_replicate_marks_undefined_replicates_as_missing():
    def stat(w):
        if w[0] == 0:
            raise ValueError("undefined")
        return {"x": float(w[0])}

    out = bootstrap.replicate(stat, np.array([[1, 0], [0, 2], [2, 0]]))
    assert np.isnan(out["x"][1]) and out["x"][0] == 1 and out["x"][2] == 2


def test_identity_bootstrap_is_wider_than_pair_bootstrap():
    """The reason for A10: correlated comparisons. One identity fails everything."""
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(40), 25)
    gen = np.where(groups < 4, 0.2, 0.8) + rng.normal(0, 0.02, len(groups))
    imp = rng.normal(0.1, 0.05, 20000)
    imp_g = rng.integers(0, 40, len(imp))
    data = VerificationData(gen, groups, imp, [imp_g], 40)
    by_identity = bootstrap.replicate(
        lambda w: {"f": data.curve(w).at_fmr(0.01)[0]}, bootstrap.draws(40, 300, 1)
    )["f"]
    rng2 = np.random.default_rng(2)
    by_pair = [(gen[rng2.integers(0, len(gen), len(gen))] < 0.5).mean() for _ in range(300)]
    assert np.std(by_identity) > 2 * np.std(by_pair)


# --------------------------------------------------------------------- identification


def _id_data():
    scores = np.array(
        [
            [0.9, 0.2, 0.1],  # mate 0, rank 1
            [0.5, 0.5, 0.1],  # mate 1, tie with column 0 -> pessimistic rank 2
            [0.3, 0.2, 0.8],  # mate 1, rank 3
            [0.4, 0.6, 0.1],  # non-mated, top 0.6
            [0.1, 0.2, 0.3],  # non-mated, top 0.3
            [0.0, 0.0, 0.0],  # mated, mate not enrolled
        ],
        np.float32,
    )
    mate = np.array([0, 1, 1, ident.NON_MATED, ident.NON_MATED, ident.NOT_ENROLLED])
    groups = np.array([0, 1, 1, 2, 3, 4])
    return ident.from_scores(scores, mate, groups, 5)


def test_ranks_are_pessimistic_and_rates_by_hand():
    data = _id_data()
    assert data.rank[:3].tolist() == [1, 2, 3]
    rates = data.rank_rates((1, 2, 5))
    assert rates == {"rank1": pytest.approx(1 / 3), "rank2": pytest.approx(2 / 3), "rank5": 1.0}
    assert data.nonmated_top.tolist() == pytest.approx([0.6, 0.3])


def test_open_set_fnir_at_fpir_by_hand():
    curve = _id_data().open_set().curve()
    # FPIR 0.5 allows threshold 0.6 (one of two non-mated tops); only the first
    # search returns its mate at rank 1 with score >= 0.6. Four mated searches,
    # including the one whose mate is not enrolled: FNIR = 3/4.
    fnir, threshold = curve.at_fmr(0.5)
    assert threshold == pytest.approx(0.6) and fnir == pytest.approx(0.75)
    assert curve.at_fmr(0.0)[0] == pytest.approx(0.75)  # threshold 0.9 still finds it


def test_identification_rejects_bad_shapes():
    with pytest.raises(ValueError):
        ident.from_scores(np.zeros((2, 0)), np.array([0, 0]), np.array([0, 1]), 2)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_fast_path_equals_the_full_curve(seed):
    """summary() (bootstrap path) and curve() must agree exactly, ties and weights included."""
    rng = np.random.default_rng(seed)
    n_id = 25
    gen = rng.normal(0.5, 0.2, 300).round(2)  # coarse rounding: many ties, also across sets
    imp = rng.normal(0.2, 0.2, 4000).round(2)
    data = VerificationData(
        gen,
        rng.integers(0, n_id, len(gen)),
        imp,
        [rng.integers(0, n_id, len(imp)), rng.integers(0, n_id, len(imp))],
        n_id,
    )
    for weights in (None, *bootstrap.draws(n_id, 5, seed)):
        curve = data.curve(weights)
        fast = data.summary((0.001, 0.01, 0.1, 0.5), weights)
        assert fast["eer"] == pytest.approx(curve.eer(), abs=1e-12)
        for target in (0.01, 0.1, 0.5):
            assert fast[f"fnmr@fmr={target:g}"] == pytest.approx(curve.at_fmr(target)[0], abs=1e-12)
