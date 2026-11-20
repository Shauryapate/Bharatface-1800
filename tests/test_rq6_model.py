"""Phase 9 (RQ6): folds, thinning, C1 and F1 fits - synthetic data only."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bharatface.fusion import model as fm
from bharatface.fusion import thinning as th
from bharatface.metrics.verification import VerificationData
from bharatface.quality import model as rq3_model

# --------------------------------------------------------------------- folds and thinning


def test_fold_rule_is_the_planned_hash_and_differs_from_rq3():
    import hashlib

    pids = [f"p{k:04d}" for k in range(400)]
    for pid in pids[:20]:
        expect = int(hashlib.sha256(f"rq6-folds/v1:{pid}".encode()).hexdigest()[:16], 16) % 5
        assert th.fold_of(pid) == expect
    assert any(th.fold_of(p) != rq3_model.fold_of(p) for p in pids)
    assert (
        set(np.bincount([th.fold_of(p) for p in pids])) and len({th.fold_of(p) for p in pids}) == 5
    )


def test_inclusion_probability_and_weight_constants():
    residue_zero = 2**64 // 100 + (1 if 2**64 % 100 > 0 else 0)
    assert residue_zero == 184467440737095517
    assert residue_zero * 100 == 2**64 + 84
    assert th.W_STAR == 100.0


def test_keep_rule_is_deterministic_and_about_one_percent():
    probes = [f"img-{k}" for k in range(300)]
    templates = [f"pid-{k}" for k in range(200)]
    a = th.keep_matrix(probes, templates)
    assert np.array_equal(a, th.keep_matrix(probes, templates))
    assert 0.007 < a.mean() < 0.013


def test_tau_tail_and_weights():
    scores = np.arange(1000, dtype=np.float32) / 1000
    assert th.tau(scores) == pytest.approx(scores[math.ceil(0.99 * 1000) - 1])
    ties = np.r_[np.zeros(990), np.full(10, 0.5)].astype(np.float32)
    assert th.tau(ties) == 0.0  # the 990th smallest is 0: every score >= tau is in the tail
    keep = np.zeros(1000, bool)
    keep[[3, 500]] = True
    idx, w, rep = th.select(scores, keep)
    assert set(idx[w == 1.0]) == set(np.flatnonzero(scores >= th.tau(scores)))
    assert set(idx[w == th.W_STAR]) == {3, 500}
    assert rep["n_hat"] == rep["tail"] + 2 * th.W_STAR and rep["impostors"] == 1000


# --------------------------------------------------------------------- C1


def _rows(gen, imp, wgen=None):
    s = np.r_[gen, imp].astype(float)
    y = np.r_[np.ones(len(gen), bool), np.zeros(len(imp), bool)]
    w = fm.balanced_weights(y, np.ones(len(imp)))
    if wgen is not None:
        w[: len(gen)] = wgen
    return s, y, w


RNG = np.random.default_rng(0)


@pytest.mark.parametrize(
    "gen, imp, wgen, reason",
    [
        (RNG.uniform(0.5, 0.9, 200), RNG.uniform(-0.3, 0.4, 2000), None, "separation"),
        (
            np.r_[0.4, RNG.uniform(0.5, 0.9, 199)],
            np.r_[0.4, RNG.uniform(-0.3, 0.3, 1999)],
            None,
            "separation",
        ),
        (RNG.uniform(-0.3, 0.1, 200), RNG.uniform(0.2, 0.6, 2000), None, "separation"),
        (
            np.r_[0.2, RNG.uniform(-0.3, 0.1, 199)],
            np.r_[0.2, RNG.uniform(0.25, 0.6, 1999)],
            None,
            "separation",
        ),
        (
            np.r_[0.1, RNG.uniform(0.5, 0.9, 199)],
            RNG.uniform(-0.3, 0.4, 2000),
            np.r_[0.0, np.full(199, 0.5 / 199)],
            "separation",
        ),
        (np.full(50, 0.3), np.full(500, 0.3), None, "constant score"),
        (np.zeros(0), RNG.uniform(0, 1, 100), None, "only one class"),
    ],
)
def test_c1_refuses_data_without_a_finite_fit(gen, imp, wgen, reason):
    s, y, w = _rows(gen, imp, wgen)
    with pytest.raises(fm.Refused) as e:
        fm.fit_c1(s, y, w)
    assert e.value.reason == reason and e.value.kind == fm.DEGENERACY


def test_c1_fits_minimal_overlap_and_typical_data():
    gen = np.r_[0.1, RNG.uniform(0.5, 0.9, 199)]
    imp = np.r_[0.6, RNG.uniform(-0.3, 0.4, 1999)]
    c1 = fm.fit_c1(*_rows(gen, imp))
    assert c1.b > 0 and c1.fit["max_gradient"] < fm.TOL
    typical = fm.fit_c1(*_rows(RNG.normal(0.55, 0.15, 500), RNG.normal(0.0, 0.09, 5000)))
    assert 10 < typical.b < 100 and typical.fit["iterations"] <= 20


def test_c1_negative_slope_is_refused_as_numerical():
    s, y, w = _rows(RNG.normal(0.0, 0.1, 500), RNG.normal(0.1, 0.1, 5000))
    with pytest.raises(fm.Refused) as e:
        fm.fit_c1(s, y, w)
    assert e.value.reason == "non-positive C1 slope" and e.value.kind == fm.NUMERICAL


# --------------------------------------------------------------------- F1


def _world(n_probes=600, n_templates=40, effect=0.35, seed=1):
    """Probe quality q lowers genuine scores only; impostors do not depend on q."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(0, 1, n_probes)
    x = np.column_stack([q, rng.normal(size=n_probes), np.full(n_probes, 2.0)])
    gen = 0.6 - effect * q + rng.normal(0, 0.06, n_probes)
    imp = rng.normal(0.0, 0.08, (n_probes, n_templates - 1))
    return x, gen, imp


def _fit_rows(x, gen, imp):
    n, m = imp.shape
    s = np.r_[gen, imp.ravel()]
    xr = np.r_[x, np.repeat(x, m, axis=0)]
    y = np.r_[np.ones(n, bool), np.zeros(n * m, bool)]
    w = fm.balanced_weights(y, np.ones(n * m))
    mean, sd = fm.standardiser(x, np.full(n, m + 1))
    return s, (xr - mean) / sd, y, w, mean, sd


def test_standardiser_weights_rows_and_handles_constant_features():
    x = np.array([[0.0, 1.0], [2.0, 1.0]])
    mean, sd = fm.standardiser(x, np.array([3, 1]))
    assert mean[0] == pytest.approx(0.5) and sd[0] == pytest.approx(np.sqrt(0.75))
    assert sd[1] == 1.0
    with pytest.raises(fm.Refused, match="no usable feature"):
        fm.standardiser(np.ones((4, 2)), np.ones(4))


def test_f1_gradient_and_hessian_match_finite_differences():
    rng = np.random.default_rng(7)
    n, d = 300, 3
    x, s = rng.normal(size=(n, d)), rng.normal(0.3, 0.3, n)
    y, w = rng.random(n) < 0.3, rng.uniform(0.1, 1, n)
    value, grad_hess = fm.f1_functions(s, x, y, w, 0.1)
    theta = rng.normal(0, 0.3, 2 * d + 2)
    g, h = grad_hess(theta)
    eps = 1e-6
    for k in range(len(theta)):
        e = np.zeros_like(theta)
        e[k] = eps
        num_g = (value(theta + e)[0] - value(theta - e)[0]) / (2 * eps)
        num_h = (grad_hess(theta + e)[0] - grad_hess(theta - e)[0]) / (2 * eps)
        assert num_g == pytest.approx(g[k], abs=1e-6)
        assert np.allclose(num_h, h[:, k], atol=1e-6)
    assert np.allclose(h, h.T)


def test_f1_converges_and_lowers_fnmr_on_planted_quality_effect():
    x, gen, imp = _world()
    s, xs, y, w, mean, sd = _fit_rows(x, gen, imp)
    c1 = fm.fit_c1(s, y, w)
    f1 = fm.fit_f1(s, xs, y, w, 0.01, c1, mean, sd)
    assert f1.fit["max_gradient"] < fm.TOL and f1.fit["iterations"] <= 30
    xt, gt, it = _world(seed=2)
    n, m = it.shape
    groups = np.arange(n)
    b0 = VerificationData(gt, groups, it.ravel(), [np.repeat(groups, m)], n)
    off, eta = f1.parts(xt)
    zi = (off[:, None] + np.exp(eta)[:, None] * it).ravel()
    fused = VerificationData(f1.z(gt, xt), groups, zi, [np.repeat(groups, m)], n)
    key = "fnmr@fmr=0.01"
    base, fused_rate = b0.summary((0.01,))[key], fused.summary((0.01,))[key]
    assert base >= 0.01 and fused_rate < 0.5 * base
    again = fm.F1.from_dict(f1.as_dict())
    assert np.allclose(again.z(gt, xt), f1.z(gt, xt))


def test_f1_slope_is_always_positive_and_p2_transfer_is_symmetric():
    x, gen, imp = _world(n_probes=200)
    s, xs, y, w, mean, sd = _fit_rows(x, gen, imp)
    f1 = fm.fit_f1(s, xs, y, w, 1.0, fm.fit_c1(s, y, w), mean, sd)
    _, eta = f1.parts(x)
    assert np.all(np.exp(eta) > 0)
    a, b = x[:5], x[5:10]
    sv = np.linspace(-0.2, 0.8, 5)
    assert np.allclose(f1.z_pair(sv, a, b), f1.z_pair(sv, b, a))
    assert np.allclose(f1.z_pair(sv, a, a), f1.z(sv, a))


# --------------------------------------------------------------------- refusal labels


def _newton(value, grad_hess):
    with pytest.raises(fm.Refused) as e:
        fm.newton(value, grad_hess, np.zeros(2))
    return e.value


def test_every_numerical_refusal_is_reachable():
    gh = lambda t: (np.array([1.0, 0.0]), np.eye(2))  # noqa: E731
    assert _newton(lambda t: (float("nan"), 0.0), gh).reason == "non-finite value"
    assert _newton(lambda t: (0.0, 60.0), gh).reason == "|eta| bound"
    neg = lambda t: (np.array([1.0, 0.0]), -1e4 * np.eye(2))  # noqa: E731
    assert _newton(lambda t: (0.0, 0.0), neg).reason == "damping exhausted"
    rising = lambda t: (float(np.abs(t).sum()), 0.0)  # noqa: E731
    assert _newton(rising, gh).reason == "line search failed"
    slow = lambda t: (float(t[0]), 0.0)  # noqa: E731  descends forever
    assert _newton(slow, gh).reason == "iteration cap"
    for r in ("non-finite value", "|eta| bound", "damping exhausted", "iteration cap"):
        assert fm.Refused(r, fm.NUMERICAL).kind == fm.NUMERICAL
