"""Phase 9 (RQ6): comparisons, populations and internal sets - synthetic data only."""

from __future__ import annotations

import numpy as np
import pytest
from conftest_quality import build_quality_lists, make_quality_world

from bharatface import benchmark
from bharatface.fusion import data as fd
from bharatface.metrics import identification as ident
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


@pytest.mark.parametrize(
    "per_person, expected",
    [
        ([10] + [1] * 9, (19, 10)),
        ([12] + [1] * 8, (20, 9)),
        ([11] + [1] * 9, (20, 10)),
    ],
    ids=["19-from-10", "20-from-9", "20-from-10"],
)
def test_failure_and_failing_person_counts_at_the_minimum(per_person, expected):
    imp = np.array([0.9] + [0.5] * 999, np.float32)  # threshold 0.5 at FMR 0.001
    assert fd.point_threshold(imp, FMR) == 0.5
    gen, groups = [], []
    for person, n in enumerate(per_person):
        # Ties and lower scores both fail; one pass per failing person changes nothing.
        gen += [0.5, 0.25][: min(n, 2)] + [0.25] * max(n - 2, 0) + [0.75]
        groups += [person] * (n + 1)
    for person in range(100, 105):  # people who never fail are never counted
        gen += [0.75, 0.875]
        groups += [person] * 2
    assert fd.failures(np.array(gen), np.array(groups), imp, FMR) == expected
    order = np.random.default_rng(0).permutation(len(gen))
    assert fd.failures(np.array(gen)[order], np.array(groups)[order], imp, FMR) == expected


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


# --------------------------------------------------------------------- B2: misses are -inf


class HiddenStore:
    """A store with some images missing, as when R0 never embedded them (no crop):
    the lookup (``positions``) no longer finds them. Nothing on disk changes."""

    def __init__(self, st, hidden):
        self._st, self._hidden, self.vectors = st, set(hidden), st.vectors

    def positions(self) -> dict[str, int]:
        return {k: v for k, v in self._st.positions().items() if k not in self._hidden}


def _p1_inputs(world):
    t = world["tables"]
    pids = common_identities(t)
    return common.restrict(t["P1"], pids), pids


def _image(p1t, side: str, pid: str) -> str:
    return next(r["image_id"] for r in p1t.to_pylist() if r["side"] == side and r["pid"] == pid)


def test_b2_a_miss_is_minus_inf_and_the_phase7_sentinel_is_unchanged():
    assert np.isneginf(fd.MISS)
    assert ident.MISS_SCORE == -2.0  # phase 7 (benchmark, identification) keeps -2.0


@pytest.mark.parametrize("missing", ["registration", "probe"])
def test_b2_a_missed_genuine_attempt_is_an_end_to_end_failure_never_a_comparison(world, missing):
    """A person whose registration has no vector is not enrolled; a probe without a
    vector is not acquired. Either attempt is -inf: it fails at every threshold and
    no comparison-level consumer sees it."""
    p1t, pids = _p1_inputs(world)
    who = pids[0]
    image = _image(p1t, "reference" if missing == "registration" else "probe", who)
    p1 = fd.P1(p1t, HiddenStore(world["st"], {image}), pids, world["xmap"])
    it = p1.internal(np.ones(p1.n, bool))
    probes = [r for r in p1t.to_pylist() if r["side"] == "probe"]
    if missing == "registration":  # every attempt of that person
        expected = p1.group[it.gen_rows] == pids.index(who)
    else:  # that one probe
        expected = np.array([probes[k]["image_id"] == image for k in it.gen_rows])
    assert expected.sum() >= 1
    assert np.isneginf(it.gen_s[expected]).all()
    assert np.isfinite(it.gen_s[~expected]).all()
    # end to end: every miss fails, whatever the threshold
    n_fail, _ = fd.failures(it.gen_s[expected], p1.group[it.gen_rows][expected], it.imp_s, FMR)
    assert n_fail == expected.sum()
    vd = p1.verification(it, it.gen_s, it.imp_s)
    assert vd.n_genuine == len(it.gen_s)  # misses stay in the end-to-end denominator
    # comparison level: the acquired, enrolled genuine comparisons only
    pos, s = p1.genuine_acquired(it)
    assert len(s) == (~expected).sum() and np.isfinite(s).all() and (pos >= 0).all()


def test_b2_a_missed_p2_photo_fails_end_to_end_and_leaves_the_comparison_counts(world):
    t = world["tables"]
    pids = common_identities(t)
    p2t = common.restrict(t["P2"], pids)
    photo = next(r["image_id"] for r in p2t.to_pylist() if r["day"] is not None)
    hidden = HiddenStore(world["st"], {photo})
    p2 = fd.P2(p2t, hidden, pids, world["xmap"])
    miss = np.isneginf(p2.gen_s)
    assert miss.sum() >= 1 and np.isfinite(p2.gen_s[~miss]).all()
    full = fd.failures(p2.gen_s, p2.gen_group, p2.imp_s, FMR)
    blocked = fd.p2_failures_blocked(p2t, hidden, pids, FMR, block=7)
    assert (blocked["failures"], blocked["failing_people"]) == full
    assert blocked["genuine"] == len(p2.gen_s)
    assert blocked["failures"] - blocked["failures_comparison"] == miss.sum()


@pytest.mark.parametrize("side", ["probe", "reference"])
def test_b2_no_acquired_probes_or_references_refuses(world, side):
    p1t, pids = _p1_inputs(world)
    every = {r["image_id"] for r in p1t.to_pylist() if r["side"] == side}
    with pytest.raises(common.StudyError, match="no acquired probes or references"):
        fd.P1(p1t, HiddenStore(world["st"], every), pids, world["xmap"])
