"""Phase 9 (RQ6): comparisons, populations and internal sets - synthetic data only."""

from __future__ import annotations

import numpy as np
import pytest
from conftest_quality import build_quality_lists, make_quality_world

from bharatface import benchmark
from bharatface.fusion import data as fd
from bharatface.quality import features as qf
from bharatface.studies import common
from bharatface.studies import quality as rq3
from bharatface.studies.cross_quality import common_identities

FMR = 0.001


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("rq6-data")
    w = make_quality_world(root, train=30, val=24, punches=8, seed=3)
    build_quality_lists(root, w)
    feats = qf.compute(
        root, w["catalog"], w["research"], w["splits"], qf.read_detections(root), "val"
    )
    names = rq3.model_features(
        {
            "rq3": {
                "models": {
                    "M-primary": ["pixel", "geometry"],
                    "M-full": ["pixel"],
                    "M-pair": ["blur"],
                }
            }
        }
    )
    xmap = fd.complete_features(feats, names["M-primary"])
    tables, _ = common.load_list(root, "val", "raw", require_final=False)
    st = common.open_stores(root, ["sface@scrfd"])["sface@scrfd"]
    return {"root": root, "tables": tables, "st": st, "xmap": xmap}


def test_p1_reproduces_phase4_exactly(world):
    t, st = world["tables"], world["st"]
    pids = common_identities(t)
    p1t = common.restrict(t["P1"], pids)
    ref, _ = benchmark.prepare_p1(p1t, st, {p: k for k, p in enumerate(pids)})
    p1 = fd.P1(p1t, st, pids, world["xmap"])
    it = p1.internal(np.ones(p1.n, bool))
    mine = p1.verification(it, it.gen_s, it.imp_s)
    for a, b in ((mine, ref["end_to_end"]),):
        assert (a.n_genuine, a.n_impostor) == (b.n_genuine, b.n_impostor)
        assert a.summary((FMR, 0.01)) == b.summary((FMR, 0.01))


def test_internal_sets_never_cross(world):
    t, st = world["tables"], world["st"]
    pids = sorted(set(t["P1"].column("pid").to_pylist()))
    p1 = fd.P1(t["P1"], st, pids, world["xmap"])
    half = np.arange(p1.n) % 2 == 0
    a, b = p1.internal(half), p1.internal(~half)
    for it, people in ((a, half), (b, ~half)):
        assert people[p1.acq_group[it.imp_r]].all() and people[p1.col_group[it.imp_c]].all()
        assert people[p1.group[it.gen_rows]].all()
        assert (p1.acq_group[it.imp_r] != p1.col_group[it.imp_c]).all()
    full = p1.internal(np.ones(p1.n, bool))
    assert a.n_impostor + b.n_impostor < full.n_impostor
    assert len(a.gen_rows) + len(b.gen_rows) == len(full.gen_rows)


def test_point_failure_count_equals_the_point_fnmr(world):
    t, st = world["tables"], world["st"]
    pids = common_identities(t)
    p1 = fd.P1(common.restrict(t["P1"], pids), st, pids, world["xmap"])
    it = p1.internal(np.ones(p1.n, bool))
    vd = p1.verification(it, it.gen_s, it.imp_s)
    checked = [f for f in (FMR, 0.01, 0.05) if vd.estimable(f)]
    assert checked
    for fmr in checked:
        n_fail, people = fd.failures(it.gen_s, p1.group[it.gen_rows], it.imp_s, fmr)
        key = f"fnmr@fmr={fmr:g}"
        assert n_fail / vd.n_genuine == pytest.approx(vd.summary((fmr,))[key])
        assert people <= n_fail


def test_ties_at_the_threshold_count_as_failures():
    imp = np.array([0.9] + [0.1] * 999, np.float32)
    n, _ = fd.failures(np.array([0.1, 0.2]), np.array([0, 1]), imp, FMR)
    assert n == 1  # 0.1 equals the (k+1)-th largest impostor: rejected


def test_blocked_p2_counts_equal_the_full_computation(world):
    t, st = world["tables"], world["st"]
    pids = common_identities(t)
    p2t = common.restrict(t["P2"], pids)
    full = fd.P2(p2t, st, pids, world["xmap"])
    n_fail, people = fd.failures(full.gen_s, full.gen_group, full.imp_s, FMR)
    blocked = fd.p2_failures_blocked(p2t, st, pids, FMR, block=7)
    assert (blocked["failures"], blocked["failing_people"]) == (n_fail, people)
    assert blocked["impostors"] == len(full.imp_s) and blocked["genuine"] == len(full.gen_s)


def test_population_m_drops_feature_incomplete_punches(world):
    t, xmap = world["tables"], world["xmap"]
    a, probes, m, tm = fd.population_m(t, xmap)
    assert m == a  # every synthetic punch has features
    drop = set(probes[:5])
    _, _, m2, tm2 = fd.population_m(t, {k: v for k, v in xmap.items() if k not in drop})
    kept = set(tm2["P1"].column("image_id").to_pylist()) | set(
        tm2["P2"].column("image_id").to_pylist()
    )
    assert not (drop & kept) and set(m2) <= set(a)
    fp, ft = fd.population_f(t["P1"], {k: v for k, v in xmap.items() if k not in drop})
    assert not drop & set(ft.column("image_id").to_pylist()) and fp
