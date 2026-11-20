"""Phase 9 (RQ6): plan loader and calibration metrics - synthetic data only."""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

import numpy as np
import pytest

from bharatface.metrics import calibration as cal
from bharatface.studies import plan as phase7_plan
from bharatface.studies import plan_rq3, plan_rq6
from bharatface.studies.plan import PlanError

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------- plan and appendix


def test_rq6_plan_is_frozen_and_earlier_plans_untouched():
    plan = plan_rq6.load()
    assert plan["sha256"] == plan_rq6.PLAN_SHA256 == plan_rq6.sha256()
    assert plan["rq6"]["pipelines"] == {"primary": "sface@scrfd", "secondary": "arcface_r50@scrfd"}
    assert plan["test_split"] == "sealed" and plan["train_split"] == "train"
    assert phase7_plan.sha256() == phase7_plan.PLAN_SHA256
    assert plan_rq3.sha256() == plan_rq3.PLAN_SHA256


def test_changed_plan_is_refused(monkeypatch):
    plan_rq6.load.cache_clear()
    monkeypatch.setattr(plan_rq6, "PLAN_SHA256", "0" * 64)
    with pytest.raises(PlanError, match="frozen hash"):
        plan_rq6.load()
    plan_rq6.load.cache_clear()


def test_plan_loads_while_the_appendix_is_pending():
    appendix, digest = plan_rq6.read_appendix()
    assert appendix["status"] == "pending" and plan_rq6.APPENDIX_SHA256 is None
    assert plan_rq6.load()["version"] == "rq6/v1"
    assert len(digest) == 64


def test_study_refuses_while_the_appendix_is_not_approved():
    with pytest.raises(PlanError, match="not been approved"):
        plan_rq6.require_appendix()


def _complete():
    a = {"status": "complete", "plan": plan_rq6.PLAN_SHA256}
    a.update({s: {"status": "complete"} for s in plan_rq6.TRAINING_SECTIONS})
    return a


def test_appendix_rules():
    good = _complete()
    assert plan_rq6.appendix_problems(good, "h", "h") == []
    assert "differs from its approved hash" in plan_rq6.appendix_problems(good, "h", "x")[0]
    for broken in ({"status": "pending"}, {"plan": "other"}, {"delta": {"status": "pending"}}):
        assert plan_rq6.appendix_problems({**good, **broken}, "h", "h")


def test_approved_complete_appendix_is_accepted(monkeypatch):
    import yaml

    data = yaml.safe_dump(_complete()).encode()
    monkeypatch.setattr(plan_rq6, "read_appendix", lambda: (yaml.safe_load(data), "d"))
    monkeypatch.setattr(plan_rq6, "APPENDIX_SHA256", "d")
    assert plan_rq6.require_appendix()["sha256"] == "d"
    monkeypatch.setattr(plan_rq6, "APPENDIX_SHA256", hashlib.sha256(b"x").hexdigest())
    with pytest.raises(PlanError, match="approved hash"):
        plan_rq6.require_appendix()


def test_no_code_writes_the_appendix():
    src = ROOT / "src" / "bharatface"
    for path in src.rglob("*.py"):
        text = path.read_text()
        assert "APPENDIX_FILE" not in text or path.name == "plan_rq6.py", path
    assert "write" not in (src / "studies" / "plan_rq6.py").read_text().replace("written", "")


def test_plan_files_ship_with_the_package():
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
    data = cfg["tool"]["setuptools"]["package-data"]["bharatface.studies"]
    assert {"plan_rq6.yaml", "plan_rq6_appendix.yaml"} <= set(data)


# --------------------------------------------------------------------- Cllr


def test_cllr_hand_values():
    y = np.array([True, False])
    assert cal.cllr([0.0, 0.0], y) == pytest.approx(1.0)
    assert cal.cllr([50.0, -50.0], y) == pytest.approx(0.0, abs=1e-12)
    # genuine LLR ln 3 -> log2(1 + 1/3); impostor LLR 0 -> 1 bit
    assert cal.cllr([np.log(3), 0.0], y) == pytest.approx(0.5 * (np.log2(4 / 3) + 1.0))
    assert np.isnan(cal.cllr([1.0, 2.0], [True, True]))


def test_cllr_weights_equal_duplication():
    rng = np.random.default_rng(1)
    s, y = rng.normal(size=40), rng.random(40) < 0.4
    w = rng.integers(0, 4, 40)
    dup = np.repeat(np.arange(40), w)
    assert cal.cllr(s, y, w) == pytest.approx(cal.cllr(s[dup], y[dup]))


def test_cllr_min_hand_values():
    assert cal.CllrMin([1.0, 0.0], [True, False]).value() == pytest.approx(0.0)
    # one tie group holding both classes: posterior 1/2 for everyone -> 1 bit
    assert cal.CllrMin([0.5, 0.5], [True, False]).value() == pytest.approx(1.0)
    assert np.isnan(cal.CllrMin([0.1, 0.2], [True, True]).value())


def test_cllr_min_is_at_most_cllr_of_any_monotone_transform():
    rng = np.random.default_rng(2)
    s = np.r_[rng.normal(1, 1, 300), rng.normal(0, 1, 3000)]
    y = np.r_[np.ones(300, bool), np.zeros(3000, bool)]
    best = cal.CllrMin(s, y).value()
    for a, b in ((0, 1), (-0.5, 1.2), (-1, 2)):
        assert best <= cal.cllr(a + b * s, y) + 1e-12


def test_compressed_cllr_min_equals_brute_force():
    rng = np.random.default_rng(3)
    worst = 0.0
    for case in range(120):
        n = int(rng.integers(5, 300))
        s = np.round(rng.normal(size=n), int(rng.integers(0, 3)))  # heavy ties
        y = rng.random(n) < rng.uniform(0.02, 0.9)
        if y.all() or (~y).all():
            continue
        w = rng.integers(0, 4, n).astype(float) if case % 2 else rng.uniform(0, 2, n)
        m = cal.CllrMin(s, y)
        a, b = m.value(w), m.value(w, compressed=False)
        assert np.isnan(a) == np.isnan(b)
        if not np.isnan(a):
            worst = max(worst, abs(a - b))
    assert worst < 1e-9


def test_pav_matches_a_naive_reference():
    rng = np.random.default_rng(4)
    for _ in range(50):
        a, b = rng.uniform(0, 1, 30), rng.uniform(0, 1, 30)
        fit = cal.pav(a, b)
        assert np.all(np.diff(fit) >= -1e-12)
        blocks = [[a[k], b[k], [k]] for k in range(30)]
        changed = True
        while changed:
            changed = False
            for k in range(len(blocks) - 1):
                (a1, b1, i1), (a2, b2, i2) = blocks[k], blocks[k + 1]
                if a1 * (a2 + b2) > a2 * (a1 + b1):
                    blocks[k : k + 2] = [[a1 + a2, b1 + b2, i1 + i2]]
                    changed = True
                    break
        ref = np.empty(30)
        for ca, cb, idx in blocks:
            ref[idx] = ca / (ca + cb)
        assert np.allclose(fit, ref)


def test_calibration_path_refuses_non_finite_scores():
    with pytest.raises(ValueError):
        cal.CllrMin([0.1, -np.inf], [True, False])
    with pytest.raises(ValueError):
        cal.PavMap.fit([0.1, np.nan], [True, False])


# --------------------------------------------------------------------- PAV map


def test_pav_map_lookup_bounds_and_round_trip():
    s = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([False, False, True, False, True, True])
    q = cal.PavMap.fit(s, y)
    post = q.posterior_of(s)
    assert np.all(np.diff(post) >= 0)
    assert q.posterior_of([-10.0])[0] == post[0]  # below range -> lowest block
    assert q.posterior_of([99.0])[0] == post[-1]  # above range -> highest block
    assert q.posterior_of([2.5])[0] == q.posterior_of([2.0])[0]  # largest fitted score <= x
    eps = 1e-4
    llr = q.llr(s, eps)
    assert np.max(np.abs(llr)) <= np.log((1 - eps) / eps) + 1e-12
    again = cal.PavMap.from_dict(q.as_dict())
    assert np.array_equal(again.llr(s, eps), llr)


def test_pav_map_is_class_balanced():
    # 1 genuine and 3 impostors in one tie group: balanced posterior is 1/2
    q = cal.PavMap.fit([0.5, 0.5, 0.5, 0.5], [True, False, False, False])
    assert q.posterior_of([0.5])[0] == pytest.approx(0.5)


def test_reliability_bins():
    rng = np.random.default_rng(5)
    llr = rng.normal(size=500)
    y = rng.random(500) < 1 / (1 + np.exp(-llr))
    bins = cal.reliability(llr, y)
    assert len(bins) == 10 and all(0 <= b["predicted"] <= 1 for b in bins)
