"""Phase 7: frozen plan, gate, RQ1, RQ2, RQ4, P4, SFace sensitivity list - synthetic only."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
from conftest_studies import (
    build_lists,
    make_study_world,
    write_detections,
    write_exclusions,
    write_study_embeddings,
)

from bharatface.noise import audit, clean, review
from bharatface.privacy import export, forget
from bharatface.protocols import build as protocols
from bharatface.studies import common, cross_quality, longitudinal, models, sensitivity
from bharatface.studies import plan as study_plan

PIPES = ("arcface_r50@scrfd", "sface@scrfd", "sface@yunet")
REPS = 100


def _world(
    tmp_path, name="w", *, exclusions=None, status="final", detections=True, val=40, **per_pipe
):
    root = tmp_path / name
    world = make_study_world(root, val=val)
    for k, pipe in enumerate(PIPES):
        model, crops = pipe.split("@")
        kw = {"seed": k + 1, **per_pipe.get(pipe, {})}
        write_study_embeddings(root, world, model=model, crops=crops, **kw)
    if detections:
        write_detections(root, world)
    build_lists(root, world, exclusions or {"clean": set(), "clean-sface": set()}, status)
    return root, world


def _tables(root, variant="clean"):
    return protocols.load(root, "val", variant)[0]


# --------------------------------------------------------------------- T1 plan


def test_plan_is_frozen_and_complete():
    plan = study_plan.load()
    assert plan["sha256"] == study_plan.PLAN_SHA256 == study_plan.sha256()
    assert plan["split"] == "val" and plan["lists"]["decide"] == ["clean", "clean-sface"]
    for rq in ("rq1", "rq2", "rq4"):
        assert plan[rq]["hypothesis"] and plan[rq]["question"]
    assert "rq7" not in plan  # skipped by the owner


def test_a_changed_plan_is_refused(monkeypatch):
    original = study_plan.plan_bytes()
    monkeypatch.setattr(study_plan, "plan_bytes", lambda: original.replace(b"2.0", b"1.5"))
    study_plan.load.cache_clear()
    try:
        with pytest.raises(study_plan.PlanError):
            study_plan.load()
    finally:
        monkeypatch.undo()
        study_plan.load.cache_clear()
    assert study_plan.load()["version"] == "studies/v1"


# --------------------------------------------------------------------- T2 gate, lists, verdicts


def test_phase6_gate(tmp_path):
    with pytest.raises(common.StudyError, match="no exclusion list"):
        common.require_phase6_final(tmp_path)
    write_exclusions_dir = tmp_path / audit.NOISE_DIR
    write_exclusions_dir.mkdir()
    (write_exclusions_dir / clean.CLEAN_META).write_text(json.dumps({"status": "provisional"}))
    with pytest.raises(common.StudyError, match="provisional"):
        common.require_phase6_final(tmp_path)
    (write_exclusions_dir / clean.CLEAN_META).write_text(json.dumps({"status": "final"}))
    assert common.require_phase6_final(tmp_path)["status"] == "final"


def test_every_real_entry_point_is_gated(tmp_path):
    root, world = _world(tmp_path, status="provisional")
    for call in (
        lambda: cross_quality.run(root, replicates=5),
        lambda: models.run(root, replicates=5),
        lambda: longitudinal.run(root, world["catalog"], replicates=5),
        lambda: longitudinal.build_p4(root, world["catalog"], "val", "clean"),
        lambda: sensitivity.build(root, world["catalog"], world["research"], world["splits"]),
    ):
        with pytest.raises(common.StudyError, match="phase 6 is not complete"):
            call()
    assert not (root / common.RUNS_DIR).exists()


def test_lists_from_a_stale_or_provisional_exclusion_list_are_refused(tmp_path):
    root, world = _world(tmp_path, status="provisional")
    with pytest.raises(common.StudyError, match="provisional"):
        common.load_list(root, "val", "clean", require_final=True)
    common.load_list(root, "val", "clean", require_final=False)
    one = world["catalog"].column("image_id")[5].as_py()
    write_exclusions(root, "clean", {one}, "final")  # the list changed after the build
    with pytest.raises(common.StudyError, match="older exclusion list"):
        common.load_list(root, "val", "clean", require_final=False)


def test_interval_verdicts_and_the_cross_list_rule():
    e = lambda v, lo, hi: {"value": v, "ci95": {"low": lo, "high": hi}}  # noqa: E731
    assert common.interval_verdict(e(3, 2.1, 4), supported_low=2, not_high=2) == "supported"
    assert common.interval_verdict(e(1, 0.5, 1.9), supported_low=2, not_high=2) == "not supported"
    assert common.interval_verdict(e(2, 1.5, 3), supported_low=2, not_high=2) == "inconclusive"
    assert common.interval_verdict({"value": None}, supported_low=2) == "inconclusive"
    same = common.combine(
        {"clean": "supported", "clean-sface": "supported", "raw": "x"}, ["clean", "clean-sface"]
    )
    assert same["verdict"] == "supported"
    split = common.combine(
        {"clean": "supported", "clean-sface": "not supported"}, ["clean", "clean-sface"]
    )
    assert split["verdict"] == "inconclusive" and "cleaning model" in split["reason"]
    assert common.combine({"clean": "supported"}, ["clean", "clean-sface"])["verdict"] == (
        "inconclusive"
    )


def test_ratio_drops_undefined_replicates():
    r = common.ratio(np.array([0.2, 0.1, np.nan]), np.array([0.1, 0.0, 0.1]))
    assert r[0] == pytest.approx(2.0) and np.isnan(r[1]) and np.isnan(r[2])


# --------------------------------------------------------------------- T3 RQ1


def test_rq1_uses_only_people_on_both_sides(tmp_path):
    root, world = _world(tmp_path)
    pids = cross_quality.common_identities(_tables(root))
    val = {r["pid"] for r in world["splits"].to_pylist() if r["split"] == "val"}
    assert len(pids) == len(val) - 1  # the identity without a registration is out


def test_rq1_finds_a_planted_cross_quality_gap(tmp_path):
    planted = {"bad_registration": 0.5, "hard_punch": 0.03}
    root, _ = _world(tmp_path, **{p: planted for p in PIPES})
    stores = common.open_stores(root, PIPES)
    res = cross_quality.evaluate(_tables(root), stores, study_plan.load(), replicates=REPS, seed=1)
    e = res["pipelines"]["arcface_r50@scrfd"]["end_to_end"]
    assert e["cross_quality_fnmr"]["value"] > 2 * e["same_quality_fnmr"]["value"]
    assert e["ratio"]["ci95"]["low"] >= 2 and e["verdict"] == "supported"
    assert e["difference"]["excludes_zero"]


def test_rq1_refutes_when_registrations_are_as_good_as_punches(tmp_path):
    root, _ = _world(tmp_path, **{p: {"hard_punch": 0.08} for p in PIPES})
    stores = common.open_stores(root, PIPES)
    res = cross_quality.evaluate(_tables(root), stores, study_plan.load(), replicates=REPS, seed=1)
    e = res["pipelines"]["arcface_r50@scrfd"]["end_to_end"]
    assert e["ratio"]["ci95"]["high"] < 2 and e["verdict"] == "not supported"


def test_rq1_zero_same_quality_misses_is_inconclusive(tmp_path):
    root, _ = _world(tmp_path)  # clean world: no misses at all
    stores = common.open_stores(root, PIPES[:1])
    res = cross_quality.evaluate(_tables(root), stores, study_plan.load(), replicates=20, seed=1)
    assert res["pipelines"]["arcface_r50@scrfd"]["end_to_end"]["verdict"] == "inconclusive"


def test_rq1_run_writes_a_gated_reproducible_report(tmp_path):
    planted = {"bad_registration": 0.5, "hard_punch": 0.03}
    root, _ = _world(tmp_path, **{p: planted for p in PIPES})
    name, m = cross_quality.run(root, replicates=30, require_final=False)
    _, again = cross_quality.run(root, replicates=30, require_final=False)
    assert m["results"] == again["results"]
    assert m["plan"]["sha256"] == study_plan.PLAN_SHA256
    assert set(m["results"]) == {"raw", "clean", "clean-sface"}
    assert m["verdict"]["verdict"] == "supported"
    _assert_private_safe(root, name)


# --------------------------------------------------------------------- T4 RQ2


def test_rq2_permissive_pipeline_worse_mainly_on_cross_quality(tmp_path):
    root, _ = _world(
        tmp_path,
        **{
            "arcface_r50@scrfd": {"hard_punch": 0.03, "ms": 400},
            "sface@scrfd": {"hard_punch": 0.03, "bad_registration": 0.2, "ms": 20},
            "sface@yunet": {"hard_punch": 0.03, "bad_registration": 0.5, "ms": 20},
        },
    )
    stores = common.open_stores(root, PIPES)
    res = models.evaluate(
        _tables(root),
        stores,
        study_plan.load(),
        replicates=REPS,
        seed=1,
        detections=models.read_detections(root),
    )
    h = res["hypothesis"]
    assert h["H2a_P1_gap"]["verdict"] == h["H2b_gap_of_gaps"]["verdict"] == "supported"
    assert h["verdict"] == "supported"
    p = res["pipelines"]
    assert p["arcface_r50@scrfd"]["cost"]["recogniser_ms"] == 400
    assert 55 < p["arcface_r50@scrfd"]["cost"]["detector_ms"] < 65
    assert 5 < p["sface@yunet"]["cost"]["detector_ms"] < 11
    assert p["sface@yunet"]["cost"]["face_found"]["registration"] < 1.0
    assert p["sface@scrfd"]["cost"]["face_found"]["registration"] == 1.0
    assert {c["question"] for c in res["comparisons"]} >= {
        "licence cost: research-only vs permissive model",
        "detector choice: YuNet vs SCRFD crops, same model",
    }


def test_rq2_not_supported_when_the_permissive_pipeline_is_better(tmp_path):
    root, _ = _world(
        tmp_path,
        **{
            "arcface_r50@scrfd": {"bad_registration": 0.5, "hard_punch": 0.03},
            "sface@yunet": {"hard_punch": 0.03},
        },
    )
    stores = common.open_stores(root, PIPES)
    res = models.evaluate(_tables(root), stores, study_plan.load(), replicates=REPS, seed=1)
    assert res["hypothesis"]["verdict"] == "not supported"
    assert res["pipelines"]["sface@scrfd"]["cost"]["detector_ms"] is None  # no detections given


def test_pareto_front():
    front = models.pareto({"a": (400, 0.02), "b": (80, 0.10), "c": (90, 0.20), "d": (None, 0.1)})
    assert front == {"a": True, "b": True, "c": False, "d": None}


def test_rq2_run_disagreeing_cleaners_are_inconclusive(tmp_path):
    # ArcFace's cleaner removes the people whose registration ArcFace cannot match;
    # the SFace cleaner keeps them. The two lists then disagree on RQ2.
    world_kw = {
        "arcface_r50@scrfd": {"bad_registration": 0.5, "hard_punch": 0.03, "seed": 9},
        "sface@yunet": {"bad_registration": 0.3, "hard_punch": 0.03, "seed": 4},
    }
    root, world = _world(tmp_path, val=70, **world_kw)
    st = common.open_stores(root, ["arcface_r50@scrfd"])["arcface_r50@scrfd"]
    rows = world["catalog"].to_pylist()
    pos = st.positions()
    hard = set()
    for r in rows:
        if r["role"] == "registration" and r["image_id"] in pos:
            reg = np.asarray(st.vectors[pos[r["image_id"]]], np.float32)
            own = [
                pos[x["image_id"]] for x in rows if x["pid"] == r["pid"] and x["role"] == "punch"
            ]
            if float(np.median(np.asarray(st.vectors[own], np.float32) @ reg)) < 0.5:
                hard.add(r["pid"])
    assert hard
    build_lists(
        root,
        world,
        {"clean": {r["image_id"] for r in rows if r["pid"] in hard}, "clean-sface": set()},
    )
    name, m = models.run(root, replicates=REPS, require_final=False)
    assert m["verdict"]["by_list"]["clean"] == "supported"
    assert m["verdict"]["by_list"]["clean-sface"] == "not supported"
    assert m["verdict"]["verdict"] == "inconclusive"
    assert "cleaning model" in m["verdict"]["reason"]
    _assert_private_safe(root, name)


# --------------------------------------------------------------------- P4 list


def test_p4_elapsed_days_bins_and_exclusions(tmp_path):
    root, world = _world(tmp_path)
    meta = longitudinal.build_p4(root, world["catalog"], "val", "clean", require_final=False)
    c = meta["counts"]
    assert c["probes_before_registration"] == 1
    assert c["probes_of_identities_without_registration"] == 12
    assert sum(c["probes_by_bin"].values()) == c["probes"] == 39 * 12
    assert list(c["probes_by_bin"]) == ["0-30 d", "30-90 d", "90-180 d", "180+ d"]
    table, _ = longitudinal.load_p4(
        root, "val", "clean", protocols.load(root, "val", "clean")[1]["hashes"]["P1"]
    )
    e = np.array(table.column("elapsed_days").to_pylist())
    assert e.min() >= 0 and e.max() == pytest.approx(240 + 8 / 24)
    b = np.array(table.column("bin").to_pylist())
    assert ((e < 30) == (b == 0)).all() and ((e >= 180) == (b == 3)).all()
    assert longitudinal.build_p4(root, world["catalog"], "val", "clean", require_final=False)[
        "unchanged"
    ]


def test_p4_is_refused_after_p1_changes_and_test_split_is_refused(tmp_path):
    root, world = _world(tmp_path)
    longitudinal.build_p4(root, world["catalog"], "val", "clean", require_final=False)
    one = next(r["image_id"] for r in world["catalog"].to_pylist() if r["role"] == "punch")
    build_lists(root, world, {"clean": {one}})
    p1_hash = protocols.load(root, "val", "clean")[1]["hashes"]["P1"]
    with pytest.raises(common.StudyError, match="different P1"):
        longitudinal.load_p4(root, "val", "clean", p1_hash)
    with pytest.raises(protocols.ProtocolError, match="phase 11"):
        longitudinal.build_p4(root, world["catalog"], "test", "raw", require_final=False)
    with pytest.raises(protocols.ProtocolError, match="phase 11"):
        cross_quality.run(root, "test", ["raw"], replicates=5, require_final=False)


# --------------------------------------------------------------------- RQ4 maths


def test_fixed_effects_recovers_a_within_person_slope():
    rng = np.random.default_rng(0)
    group = np.repeat(np.arange(30), 8)
    t = rng.uniform(0, 3, len(group))
    q = rng.normal(size=len(group))
    intercept = rng.normal(size=30)[group] * 5  # people differ a lot; must not matter
    y = intercept - 0.04 * t + 0.2 * q
    fe = longitudinal.FixedEffects(y, np.column_stack([t, q]), group, 30)
    assert fe.coef() == pytest.approx([-0.04, 0.2])
    # weight 2 on a person == that person's rows twice
    w = np.ones(30)
    w[3] = 2
    dup = np.r_[np.arange(len(group)), np.flatnonzero(group == 3)]
    noisy = y + rng.normal(0, 0.01, len(y))
    fe_w = longitudinal.FixedEffects(noisy, np.column_stack([t, q]), group, 30)
    fe_d = longitudinal.FixedEffects(noisy[dup], np.column_stack([t, q])[dup], group[dup], 30)
    assert fe_w.coef(w) == pytest.approx(fe_d.coef())


def test_rolling_window_uses_only_the_k_latest_earlier_days():
    probes = np.eye(4, dtype=np.float32)[[0, 3]]  # probe 0 looks like punch 0, probe 1 like punch 3
    vecs = np.eye(4, dtype=np.float32)  # four punches on days 1, 2, 3, 4
    days = np.array([1, 2, 3, 4])
    pool = {0: (vecs, days)}
    out = longitudinal._rolling_scores(probes, np.array([4, 5]), pool, np.array([0]), 2)
    # probe on day 4 sees punches of days 2 and 3 only (k=2, strictly earlier)
    assert out[0, 0] == 0.0
    # probe on day 5 sees days 3 and 4 -> matches punch 3
    assert out[1, 0] == 1.0
    none = longitudinal._rolling_scores(probes, np.array([1, 1]), pool, np.array([0]), 2)
    assert np.isneginf(none).all()


def _rq4_world(tmp_path, drift):
    root = tmp_path / f"rq4-{drift}"
    world = make_study_world(root)
    for k, m in enumerate(("arcface_r50", "sface")):
        write_study_embeddings(root, world, model=m, drift=drift, hard_punch=0.02, seed=k + 1)
    write_detections(root, world)
    build_lists(root, world, {"clean": set(), "clean-sface": set()})
    for v in ("raw", "clean", "clean-sface"):
        longitudinal.build_p4(root, world["catalog"], "val", v, require_final=False)
    return root, world


def test_rq4_finds_planted_ageing_and_rolling_recovery(tmp_path):
    root, world = _rq4_world(tmp_path, drift=1.6)
    name, m = longitudinal.run(root, world["catalog"], replicates=REPS, require_final=False)
    r = m["results"]["clean"]["arcface_r50@scrfd"]
    assert r["slope_per_100_days"]["adjusted_for_quality"]["ci95"]["high"] < 0
    assert r["loss"]["ci95"]["low"] > 0
    assert r["recovery"]["ci95"]["low"] >= 0.5
    assert r["verdicts"] == {
        "H4a_slope": "supported",
        "H4b_rolling": "supported",
        "overall": "supported",
    }
    assert m["verdict"]["verdict"] == "supported"
    last = r["by_bin"][-1]
    assert last["fnmr_rolling"]["value"] < last["fnmr_registration"]["value"]
    _assert_private_safe(root, name)


def test_rq4_without_drift_says_no_ageing(tmp_path):
    root, world = _rq4_world(tmp_path, drift=0.0)
    _, m = longitudinal.run(
        root, world["catalog"], lists=["clean", "clean-sface"], replicates=REPS, require_final=False
    )
    v = m["results"]["clean"]["arcface_r50@scrfd"]["verdicts"]
    assert v["H4a_slope"] == "not supported" and v["H4b_rolling"].startswith("not testable")
    assert m["verdict"]["verdict"] == "not supported"


def test_rq4_small_bins_are_not_reported(tmp_path):
    root = tmp_path / "small"
    world = make_study_world(root, val=8, train=1, test=1)
    write_study_embeddings(root, world, model="arcface_r50", drift=1.0, seed=1)
    build_lists(root, world, {"clean": set()})
    longitudinal.build_p4(root, world["catalog"], "val", "clean", require_final=False)
    tables, meta = protocols.load(root, "val", "clean")
    p4, _ = longitudinal.load_p4(root, "val", "clean", meta["hashes"]["P1"])
    st = common.open_stores(root, ["arcface_r50@scrfd"])["arcface_r50@scrfd"]
    with pytest.raises(common.StudyError, match="impostor"):
        longitudinal.evaluate(
            tables, p4, st, study_plan.load(), replicates=5, seed=1, detections=None, captured={}
        )


# --------------------------------------------------------------------- SFace sensitivity list


def _digest(path):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(path.iterdir())}


def test_sface_list_leaves_phase6_untouched_and_applies_owner_decisions(tmp_path):
    root = tmp_path / "s"
    world = make_study_world(root, val=40, train=10)
    cat = world["catalog"].to_pylist()
    punch = [r for r in cat if r["role"] == "punch"]
    wrong = {punch[k]["image_id"]: punch[k + 40]["pid"] for k in range(0, 200, 13)}
    for k, m in enumerate(("arcface_r50", "sface")):
        write_study_embeddings(root, world, model=m, wrong=wrong, seed=k + 1)
    protocols.build(root, world["catalog"], world["research"], world["splits"], "val")
    audit.run(root, world["catalog"], world["research"], world["splits"])
    review.build(root, size=12, controls=2, pair_items=0)
    q = review.Queue(root)
    first = sorted(q.items)[0]
    review.record(root, q, first, "all_same_person", [])
    clean.freeze(root)
    before_noise, before_review = _digest(root / "noise"), _digest(root / "review")

    out = sensitivity.build(
        root, world["catalog"], world["research"], world["splits"], require_final=False
    )
    assert _digest(root / "noise") == before_noise
    assert _digest(root / "review") == before_review
    t = out["thresholds"]
    assert t["same_person_pair"] == pytest.approx(t["same_person"] + 0.20)
    assert t["near_duplicate"] == 0.90 and out["pipeline"] == "sface@scrfd"
    assert out["exclusions"]["owner_overrides"]["items_applied"] == 1
    assert out["exclusions"]["status"] == "provisional"
    assert out["agreement_with_arcface"]["photos_excluded_by_both"] > 0
    excluded = set(
        pq.read_table(root / "noise-sface" / "exclusions.parquet").column("image_id").to_pylist()
    )
    val = {r["pid"] for r in world["splits"].to_pylist() if r["split"] == "val"}
    pid_of = {r["image_id"]: r["pid"] for r in cat}
    planted_val = {i for i in wrong if pid_of[i] in val}
    assert planted_val & excluded  # SFace also catches planted wrong-person photos
    tables, meta = protocols.load(root, "val", "clean-sface")
    assert (
        meta["exclusions"]["sha256"]
        == clean.read_exclusions(root, "noise-sface")[1]["exclusions_sha256"]
    )
    assert not set(tables["P1"].column("image_id").to_pylist()) & excluded
    assert audit.read(root)[3]["pipeline"] == "arcface_r50@scrfd"


def test_forget_reaches_the_sface_audit_and_p4(tmp_path):
    root, world = _world(tmp_path)
    longitudinal.build_p4(root, world["catalog"], "val", "clean", require_final=False)
    pid = world["splits"].column("pid")[0].as_py()
    one = next(r["image_id"] for r in world["catalog"].to_pylist() if r["pid"] == pid)
    write_exclusions(root, "clean-sface", {one}, "final")
    result = forget.forget(root, pid, confirm=True)
    assert result.rows_removed.get("noise-sface/exclusions.parquet") == 1
    assert result.rows_removed.get("protocols/*/P*.parquet", 0) > 0
    p4 = pq.read_table(root / "protocols" / "val-clean" / "P4.parquet")
    assert pid not in p4.column("pid").to_pylist()


# --------------------------------------------------------------------- privacy of outputs


def _assert_private_safe(root, run_name):
    directory = root / common.RUNS_DIR / run_name
    files = sorted(directory.iterdir())
    assert [f.name for f in files] == ["metrics.json", "report.md"]
    assert all(f.stat().st_mode & 0o077 == 0 for f in files)
    result = export.gate(files, directory)
    assert not result.refused, result.refused
    text = "\n".join(f.read_text() for f in files)
    catalog = pq.read_table(root / "catalog.parquet").to_pylist()
    for r in catalog:
        assert r["image_id"] not in text and r["pid"] not in text
    assert str(root) not in text


def test_rq4_a_list_that_is_not_estimable_is_recorded_not_fatal(tmp_path):
    root = tmp_path / "tiny"
    world = make_study_world(root, val=8, train=1, test=1)
    for k, m in enumerate(("arcface_r50", "sface")):
        write_study_embeddings(root, world, model=m, seed=k + 1)
    build_lists(root, world, {"clean": set()})
    longitudinal.build_p4(root, world["catalog"], "val", "clean", require_final=False)
    name, m = longitudinal.run(
        root, world["catalog"], lists=["clean"], replicates=5, require_final=False
    )
    r = m["results"]["clean"]["arcface_r50@scrfd"]
    assert "impostor" in r["not_estimable"] and r["verdicts"]["overall"] == "inconclusive"
    assert m["verdict"]["verdict"] == "inconclusive"
    _assert_private_safe(root, name)
