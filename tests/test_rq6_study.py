"""Phase 9 (RQ6): fit, appendix proposal, validation study and gates - synthetic data only."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest_quality import build_quality_lists, make_quality_world
from conftest_rq6 import (
    FileWatch,
    allowed,
    build_train_stores,
    lock_down,
    training_config_for,
)

from bharatface.data.hashing import file_digest
from bharatface.fusion import embed as fe
from bharatface.fusion import thinning
from bharatface.privacy import export, forget
from bharatface.protocols import build as protocols
from bharatface.quality import features as qf
from bharatface.quality import scores as qs
from bharatface.store import embeddings as store
from bharatface.studies import common, cross_quality, plan_rq3, plan_rq6
from bharatface.studies import fusion as rq6
from bharatface.studies import plan as phase7_plan
from bharatface.studies import quality as rq3
from bharatface.studies.plan import PlanError

TCFG = plan_rq6.load_training()
SMALL = {
    "fmr": 0.05,
    "lambdas": (0.01, 1.0),
    "min_fold_impostors": 300,
    "min_failures": 3,
    "min_failing_people": 2,
}
REPS = 30
PIPES = ("sface@scrfd", "arcface_r50@scrfd")


def _features(root, world):
    for split in ("train", "val"):
        t = qf.compute(
            root,
            world["catalog"],
            world["research"],
            world["splits"],
            qf.read_detections(root),
            split,
        )
        qf.write(root, split, t)


def _reference(root, lists=("raw", "clean", "clean-sface")) -> tuple[str, str]:
    """A phase-7-style RQ1 run on the synthetic world, written as the gate's reference."""
    stores = common.open_stores(root, PIPES)
    results = {}
    for v in lists:
        tables, _ = common.load_list(root, "val", v, require_final=True)
        results[v] = cross_quality.evaluate(
            tables, stores, phase7_plan.load(), replicates=REPS, seed=7
        )
    name = "study-rq1-val-synthetic"
    d = root / common.RUNS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    body = json.dumps(
        rq6._clean({"bootstrap": {"replicates": REPS, "seed": 7}, "results": results})
    )
    (d / "metrics.json").write_text(body)
    return name, hashlib.sha256(body.encode()).hexdigest()


@pytest.fixture(scope="module")
def lab(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("rq6-study")
    # 80 training people: with 60 the smallest fold held fewer than the 10 people
    # the export gate requires, so the outputs were (rightly) refused.
    world = make_quality_world(root, train=80, val=40, punches=10, seed=5)
    train = [r["pid"] for r in world["splits"].to_pylist() if r["split"] == "train"]
    sizes = Counter(thinning.fold_of(p) for p in train)
    assert min(sizes[f] for f in range(thinning.N_FOLDS)) >= 10, sizes
    build_quality_lists(root, world)
    _features(root, world)
    monkeypatch = pytest.MonkeyPatch()
    request.addfinalizer(monkeypatch.undo)
    embedded = build_train_stores(root, world, TCFG, monkeypatch)
    appendix_before = plan_rq6.read_appendix()[1]
    fitted = rq6.fit(root, replicates=REPS, require_input_hashes=False, config=SMALL)
    reference = _reference(root)
    name, metrics = rq6.run(
        root,
        replicates=REPS,
        require_appendix=False,
        require_input_hashes=False,
        reference=reference,
        config=SMALL,
    )
    return {
        "root": root,
        "world": world,
        "embedded": embedded,
        "fitted": fitted,
        "reference": reference,
        "name": name,
        "metrics": metrics,
        "appendix_before": appendix_before,
    }


def _ids(world) -> export.KnownIds:
    cat = world["catalog"]
    return export.KnownIds(cat.column("pid").to_pylist() + cat.column("image_id").to_pylist())


# --------------------------------------------------------------------- fit


def test_fit_refuses_other_splits_before_reading(tmp_path):
    for split in ("val", "test"):
        with pytest.raises((common.StudyError, protocols.ProtocolError, ValueError)):
            rq6.fit(tmp_path / "nothing", split=split)


def test_fit_refuses_inputs_whose_hash_differs_from_the_pins(lab):
    with pytest.raises(common.StudyError, match="pinned hash"):
        rq6.fit(lab["root"], ["raw"], replicates=REPS, config=SMALL)


def test_fit_freezes_six_models_and_proposes_the_appendix(lab):
    root, fitted = lab["root"], lab["fitted"]
    assert len(fitted["models"]) == 6
    for key, m in fitted["models"].items():
        assert m["final"] == "fitted" and m["lambda"] in SMALL["lambdas"]
        p = json.loads(rq6.model_path(root, *key.split("/")).read_text())
        assert p["sha256"] == m["sha256"]
        assert p["training_config_sha256"] == TCFG["sha256"] == plan_rq6.TRAIN_CONFIG_SHA256
        assert "plan_sha256" not in p
        assert p["calibration"]["status"] == "fitted" and len(p["calibration"]["folds_used"]) >= 3
        assert set(p["calibration"]["delta"]) == {"0.0001", "1e-05", "0.001"}
        assert p["precision"]["counts"]["P1_end_to_end"]["failures"] >= 0
        assert "oof_D" in p["precision"]
    proposal = json.loads((root / rq6.FUSION_DIR / rq6.PROPOSAL_FILE).read_text())
    assert proposal["status"] == "proposed" and proposal["plan"] == plan_rq6.PLAN_SHA256
    assert proposal["training_config"] == TCFG["sha256"]
    for section in plan_rq6.TRAINING_SECTIONS:
        assert len(proposal[section]["values"]) == 6
        want = "training_side_only" if section == "precision_projection" else "complete"
        assert proposal[section]["status"] == want, section
    assert "deferred" in proposal["precision_projection"]["validation_size_step"]


def test_fit_never_touches_the_appendix(lab):
    assert plan_rq6.read_appendix()[1] == lab["appendix_before"]
    assert plan_rq6.read_appendix()[0]["status"] == "pending"


def test_refit_is_deterministic(lab):
    again = rq6.fit(lab["root"], replicates=REPS, require_input_hashes=False, config=SMALL)
    for key, m in again["models"].items():
        assert m["sha256"] == lab["fitted"]["models"][key]["sha256"]


def test_models_and_proposal_hold_no_identifier(lab):
    known = _ids(lab["world"])
    files = sorted((lab["root"] / rq6.FUSION_DIR).rglob("*.json"))
    assert len(files) == 7
    for f in files:
        assert export.check_file(f, f.read_bytes(), known) == [], f.name


# --------------------------------------------------------------------- run gates


def test_run_refuses_without_an_approved_appendix(lab):
    with pytest.raises(PlanError, match="not been approved"):
        rq6.run(lab["root"], replicates=REPS, config=SMALL)


def test_run_refuses_train_and_test(lab):
    for split in ("train", "test"):
        with pytest.raises((common.StudyError, protocols.ProtocolError, ValueError)):
            rq6.run(lab["root"], split, require_appendix=False)


def _approved(lab, monkeypatch, tamper=None):
    """The appendix the owner would write: the proposal plus the deferred step done."""
    proposal = json.loads((lab["root"] / rq6.FUSION_DIR / rq6.PROPOSAL_FILE).read_text())
    appendix = {**proposal, "status": "complete", "plan": plan_rq6.PLAN_SHA256}
    appendix["precision_projection"] = {
        **appendix["precision_projection"],
        "status": "complete",  # completed by the separately approved validation-size step
    }
    if tamper:
        tamper(appendix)
    monkeypatch.setattr(plan_rq6, "read_appendix", lambda: (appendix, "approved"))
    monkeypatch.setattr(plan_rq6, "APPENDIX_SHA256", "approved")


def test_run_accepts_only_the_models_the_approved_appendix_lists(lab, monkeypatch):
    key = "sface@scrfd/raw"

    def tamper(a):
        a["models"]["values"][key] = "0" * 64

    _approved(lab, monkeypatch, tamper)
    with pytest.raises(common.StudyError, match="approved appendix lists"):
        rq6.run(
            lab["root"],
            lists=["raw"],
            replicates=REPS,
            require_input_hashes=False,
            reference=lab["reference"],
            config=SMALL,
        )


def test_run_with_the_approved_appendix(lab, monkeypatch):
    _approved(lab, monkeypatch)
    name, m = rq6.run(
        lab["root"],
        replicates=REPS,
        require_input_hashes=False,
        reference=lab["reference"],
        config=SMALL,
    )
    assert m["appendix_sha256"] == "approved" and name.startswith("study-rq6-val-")


def test_reproduction_gate_stops_on_a_changed_reference(lab, tmp_path):
    name, digest = lab["reference"]
    with pytest.raises(common.StudyError, match="pinned hash"):
        rq6.run(
            lab["root"],
            replicates=REPS,
            require_appendix=False,
            require_input_hashes=False,
            reference=(name, "0" * 64),
            config=SMALL,
        )
    path = lab["root"] / common.RUNS_DIR / name / "metrics.json"
    original = path.read_text()
    body = json.loads(original)
    body["results"]["clean"]["pipelines"]["sface@scrfd"]["end_to_end"]["cross_quality_fnmr"][
        "value"
    ] += 0.001
    text = json.dumps(body)
    path.write_text(text)
    try:
        with pytest.raises(common.StudyError, match="reproduction gate failed"):
            rq6.run(
                lab["root"],
                replicates=REPS,
                require_appendix=False,
                require_input_hashes=False,
                reference=(name, hashlib.sha256(text.encode()).hexdigest()),
                config=SMALL,
            )
    finally:
        path.write_text(original)


def test_tampered_model_is_refused(lab):
    path = rq6.model_path(lab["root"], "sface@scrfd", "clean")
    original = path.read_text()
    body = json.loads(original)
    body["final"]["lambda"] = 123.0
    path.write_text(json.dumps(body))
    try:
        with pytest.raises(common.StudyError, match="does not match its hash"):
            rq6.run(
                lab["root"],
                replicates=REPS,
                require_appendix=False,
                require_input_hashes=False,
                reference=lab["reference"],
                config=SMALL,
            )
    finally:
        path.write_text(original)


# --------------------------------------------------------------------- results


def test_run_reports_every_planned_quantity(lab):
    m = lab["metrics"]
    assert m["verdict"]["pipeline"] == "sface@scrfd"
    assert m["secondary_verdict"]["pipeline"] == "arcface_r50@scrfd"
    assert len(m["reproduction_gate"]["matched"]) == 6
    for v in ("raw", "clean", "clean-sface"):
        for p in PIPES:
            r = m["results"][v][p]
            assert set(r["genuine_failure_minimum"]) == {"P1", "P2"}
            assert r["H6a"]["verdict"] in (
                common.SUPPORTED,
                common.NOT_SUPPORTED,
                common.INCONCLUSIVE,
            )
            assert "cllr_cal@0.0001" in r["H6b"] and "cllr_cal@1e-05" in r["H6b"]
            assert {"G_B0", "G_F1", "dP1", "dP2"} <= set(r["gap"])
            assert "c1_invariance" in r["descriptive"]
    assert set(m["phase10_inputs"]) == {"model", "target", "condition_1", "condition_2"}
    assert m["phase10_inputs"]["model"] == "arcface_r50@scrfd"


def test_run_outputs_pass_the_export_gate(lab):
    d = lab["root"] / common.RUNS_DIR / lab["name"]
    known = _ids(lab["world"])
    for f in ("metrics.json", "report.md"):
        assert export.check_file(d / f, (d / f).read_bytes(), known) == []


def test_genuine_failure_minimum_makes_h6a_inconclusive(lab):
    cfg = {**SMALL, "min_failures": 10**6}
    _, m = rq6.run(
        lab["root"],
        lists=["clean", "clean-sface"],
        replicates=REPS,
        require_appendix=False,
        require_input_hashes=False,
        reference=lab["reference"],
        config=cfg,
    )
    for v in ("clean", "clean-sface"):
        r = m["results"][v]["sface@scrfd"]
        assert r["H6a"]["verdict"] == common.INCONCLUSIVE
        assert "minimum" in r["H6a"]["reason"]
        assert r["gap"]["applicable"] is False
    assert m["verdict"]["verdict"] == common.INCONCLUSIVE


# --------------------------------------------------------------------- verdict rules


def _e(value, low, high):
    return {"value": value, "ci95": {"low": low, "high": high, "replicates": 100}}


def test_h6a_and_h6b_interval_rules():
    assert rq6._below_zero(_e(-0.02, -0.04, -0.001)) == common.SUPPORTED
    assert rq6._below_zero(_e(0.02, 0.001, 0.04)) == common.NOT_SUPPORTED
    assert rq6._below_zero(_e(0.0, -0.01, 0.01)) == common.INCONCLUSIVE
    assert rq6._within(_e(0.01, 0.0, 0.02), 0.02) == common.SUPPORTED  # high <= delta
    assert rq6._within(_e(0.05, 0.03, 0.07), 0.02) == common.NOT_SUPPORTED
    assert rq6._within(_e(0.02, 0.01, 0.03), 0.02) == common.INCONCLUSIVE
    assert rq6._within(_e(0.02, 0.01, 0.03), None) == common.INCONCLUSIVE


def test_phase10_conditions_are_ratio_free_and_need_both_lists():
    plan = plan_rq6.load()

    def res(g_f1_low, applicable, l_low):
        gap = {"G_F1": _e(0.02, g_f1_low, 0.05), "applicable": applicable}
        if applicable:
            gap["L"] = _e(0.01, l_low, 0.03)
        return {"arcface_r50@scrfd": {"gap": gap}}

    both = {"clean": res(0.01, True, 0.001), "clean-sface": res(0.01, True, 0.002)}
    assert rq6.phase10_inputs(plan, both) == {
        "model": "arcface_r50@scrfd",
        "target": "none set",
        "condition_1": "met",
        "condition_2": "met",
    }
    one = {"clean": res(0.01, True, 0.001), "clean-sface": res(-0.01, True, -0.002)}
    out = rq6.phase10_inputs(plan, one)
    assert out["condition_1"] == "not established" and out["condition_2"] == "not established"
    na = {"clean": res(0.01, False, None), "clean-sface": res(0.01, True, 0.1)}
    assert rq6.phase10_inputs(plan, na)["condition_2"] == rq6.NOT_APPLICABLE


def test_l_is_positive_exactly_when_less_than_half_is_recovered():
    rng = np.random.default_rng(0)
    g_b0 = rng.uniform(0.01, 0.1, 1000)
    g_f1 = rng.uniform(-0.05, 0.1, 1000)
    recovered = (g_b0 - g_f1) / g_b0
    assert np.array_equal(g_f1 - 0.5 * g_b0 > 0, recovered < 0.5)


# --------------------------------------------------------------------- forget


def test_forget_makes_fit_and_study_refuse(lab, tmp_path):
    root = tmp_path / "copy"
    shutil.copytree(lab["root"], root)
    pid = pq.read_table(root / "splits.parquet").to_pylist()[0]["pid"]
    forget.forget(root, pid, confirm=True)
    with pytest.raises((common.StudyError, protocols.ProtocolError, qf.FeatureError)):
        rq6.fit(root, ["raw"], replicates=REPS, require_input_hashes=False, config=SMALL)
    with pytest.raises((common.StudyError, protocols.ProtocolError, qf.FeatureError)):
        rq6.run(
            root,
            replicates=REPS,
            require_appendix=False,
            require_input_hashes=False,
            reference=lab["reference"],
            config=SMALL,
        )


def test_refused_fits_propagate_to_inconclusive_results(tmp_path, monkeypatch):
    root = tmp_path / "refused"
    world = make_quality_world(root, train=30, val=24, punches=8, seed=9)
    build_quality_lists(root, world)
    _features(root, world)
    build_train_stores(root, world, plan_rq6.load_training(), monkeypatch)
    cfg = {**SMALL, "min_fold_impostors": 10**9}
    fitted = rq6.fit(root, replicates=REPS, require_input_hashes=False, config=cfg)
    for m in fitted["models"].values():
        assert m["final"] == "refused" and m["delta"]["0.0001"] is None
    p = json.loads(rq6.model_path(root, "sface@scrfd", "clean").read_text())
    assert p["calibration"]["status"] == "Q not estimable"
    assert all(o["status"] == "fold not usable" for o in p["outer"].values())
    _, m = rq6.run(
        root,
        replicates=REPS,
        require_appendix=False,
        require_input_hashes=False,
        reference=_reference(root),
        config=cfg,
    )
    for v in ("clean", "clean-sface"):
        r = m["results"][v]["sface@scrfd"]
        assert r["H6a"]["verdict"] == common.INCONCLUSIVE and "refused" in r["H6a"]["reason"]
        assert r["H6b"]["verdict"] == common.INCONCLUSIVE
    assert m["verdict"]["verdict"] == common.INCONCLUSIVE
    assert m["phase10_inputs"]["condition_2"] == rq6.NOT_APPLICABLE


def _rq1_entry():
    """A phase-7 RQ1 pipeline entry with no shared sub-objects."""

    def est():
        return {"value": 0.0123, "ci95": {"low": 0.01, "high": 0.015, "replicates": 1000}}

    def level():
        return {
            "cross_quality_fnmr": est(),
            "same_quality_fnmr": est(),
            "ratio": {**est(), "replicates_without_ratio": 0},
            "difference": {
                "value": 0.001,
                "ci95": {"low": -0.0039974565, "high": 0.0072266721, "replicates": 1000},
                "excludes_zero": False,
            },
            "verdict": "inconclusive",
        }

    return {"facts": {"P1_genuine_attempts": 100}, "end_to_end": level(), "comparison": level()}


def test_gate_compares_values_and_bounds_at_six_decimals_only():
    import copy

    ref = _rq1_entry()
    assert len(rq6.gate_numbers(ref)) == 2 * 4 * 3  # levels x quantities x (value, low, high)
    ignored = copy.deepcopy(ref)
    ignored["facts"]["P1_genuine_attempts"] = 999
    ignored["end_to_end"]["verdict"] = "supported"
    ignored["end_to_end"]["difference"]["excludes_zero"] = True
    ignored["end_to_end"]["ratio"]["replicates_without_ratio"] = 3
    ignored["comparison"]["difference"]["ci95"]["high"] += 1e-12  # below 6 decimals
    assert rq6.gate_mismatches(ignored, ref) == []
    for level in rq6.GATE_LEVELS:
        for quantity in rq6.GATE_QUANTITIES:
            for part in ("value", "low", "high"):
                changed = copy.deepcopy(ref)
                target = changed[level][quantity]
                if part == "value":
                    target["value"] += 2e-6
                else:
                    target["ci95"] = {**target["ci95"], part: target["ci95"][part] + 2e-6}
                assert rq6.gate_mismatches(changed, ref) == [f"{level}/{quantity}/{part}"]


def test_gate_ignores_fields_outside_the_frozen_rule(lab):
    name, _ = lab["reference"]
    path = lab["root"] / common.RUNS_DIR / name / "metrics.json"
    original = path.read_text()
    body = json.loads(original)
    entry = body["results"]["clean"]["pipelines"]["sface@scrfd"]
    entry["facts"]["P1_genuine_attempts"] += 1
    entry["end_to_end"]["verdict"] = "changed"
    entry["comparison"]["difference"]["excludes_zero"] = not entry["comparison"]["difference"][
        "excludes_zero"
    ]
    text = json.dumps(body)
    path.write_text(text)
    try:
        _, m = rq6.run(
            lab["root"],
            lists=["clean"],
            replicates=REPS,
            require_appendix=False,
            require_input_hashes=False,
            reference=(name, hashlib.sha256(text.encode()).hexdigest()),
            config=SMALL,
        )
        assert m["reproduction_gate"]["rule"] == "value and 95 % bounds, 6 decimals"
        assert len(m["reproduction_gate"]["matched"]) == 2
    finally:
        path.write_text(original)


def test_the_proposal_alone_cannot_complete_the_appendix(lab, monkeypatch):
    """R1 leaves the projection training-side only, so the appendix stays incomplete."""
    proposal = json.loads((lab["root"] / rq6.FUSION_DIR / rq6.PROPOSAL_FILE).read_text())
    appendix = {**proposal, "status": "complete", "plan": plan_rq6.PLAN_SHA256}
    monkeypatch.setattr(plan_rq6, "read_appendix", lambda: (appendix, "approved"))
    monkeypatch.setattr(plan_rq6, "APPENDIX_SHA256", "approved")
    with pytest.raises(PlanError, match="precision_projection"):
        plan_rq6.require_appendix()


# --------------------------------------------------------------------- R1 input checks


def test_fit_refuses_a_p2_table_that_was_changed(lab, tmp_path, monkeypatch):
    root = tmp_path / "p2"
    shutil.copytree(lab["root"], root)
    pinned = training_config_for(root)
    monkeypatch.setattr(plan_rq6, "load_training", lambda: pinned)
    path = fe.list_path(root, "train", "P2")
    table = pq.read_table(path)
    rows = table.to_pylist()
    for broken in (rows[1:], rows + [rows[0]], [{**rows[0], "day": rows[0]["day"] + 1}, *rows[1:]]):
        pq.write_table(pa.Table.from_pylist(broken, schema=table.schema), path)
        with pytest.raises(common.StudyError, match="pinned content hash|not a P1 probe"):
            rq6.fit(root, ["raw"], replicates=REPS, config=SMALL, expected_counts={})
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)


def test_fit_accepts_the_same_p2_rows_in_another_order(lab, tmp_path):
    root = tmp_path / "order"
    shutil.copytree(lab["root"], root)
    path = fe.list_path(root, "train", "P2")
    table = pq.read_table(path)
    rows = table.to_pylist()
    pq.write_table(pa.Table.from_pylist(rows[::-1], schema=table.schema), path)
    before = training_config_for(root)["lists"]["raw"]["p2_sha256"]
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    assert training_config_for(root)["lists"]["raw"]["p2_sha256"] == before


def test_fit_refuses_a_p2_photo_that_is_not_a_p1_probe(lab, tmp_path):
    root = tmp_path / "member"
    shutil.copytree(lab["root"], root)
    path = fe.list_path(root, "train", "P2")
    table = pq.read_table(path)
    rows = table.to_pylist()
    rows[0] = {**rows[0], "pid": "nobody"}
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    with pytest.raises(common.StudyError, match="not a P1 probe"):
        rq6.fit(root, ["raw"], replicates=REPS, require_input_hashes=False, config=SMALL)


def test_fit_reproduces_rq3_training_counts_and_refuses_when_they_differ(lab):
    root = lab["root"]
    tcfg = plan_rq6.load_training()
    feats, _ = qf.load(root, "train")
    p1 = pq.read_table(fe.list_path(root, "train", "P1"))
    st = store.open_store(root / store.EMBEDDINGS_DIR / tcfg["stores"]["sface@scrfd"]["directory"])
    counts = rq6.rq3_training_counts(p1, st, feats, tcfg["operating_point_fmr"])
    assert set(counts) >= {
        "training_probes",
        "training_people",
        "training_failures",
        "training_failing_people",
    }
    key = "sface@scrfd/raw"
    good = {k: v for k, v in counts.items() if k != "eligible_probes"}
    rq6.fit(
        root,
        ["raw"],
        replicates=REPS,
        require_input_hashes=False,
        config=SMALL,
        expected_counts={key: good},
    )
    with pytest.raises(common.StudyError, match="does not reproduce RQ3's frozen counts"):
        rq6.fit(
            root,
            ["raw"],
            replicates=REPS,
            require_input_hashes=False,
            config=SMALL,
            expected_counts={key: {**good, "training_failures": good["training_failures"] + 1}},
        )


def test_the_count_check_uses_rq3s_own_definition(lab):
    """The four counts equal the ones RQ3's own fit records on the same world."""
    root = lab["root"]
    feats, _ = qf.load(root, "train")
    p1 = pq.read_table(fe.list_path(root, "train", "P1"))
    shared = common.open_stores(root, ["sface@scrfd"])["sface@scrfd"]
    mine = rq6.rq3_training_counts(p1, shared, feats, 0.05)
    s = qs.p1_scores(p1, shared)
    pop = rq3.population(s, feats)
    y = qs.failures(pop.genuine, qs.list_threshold(s, 0.05)["threshold"])
    assert mine["training_probes"] == len(pop)
    assert mine["training_people"] == len(set(pop.pid))
    assert mine["training_failures"] == int(y.sum())
    assert mine["eligible_probes"] == s.counts["eligible"]


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("model_sha256", "0" * 64, "model_sha256 is not the pinned one"),
        ("version", "other/v1", "another store version"),
        ("split", "val", "not built on the training split"),
        ("vectors_sha256", "0" * 64, "vectors file does not match"),
        ("dim", 7, "its dimension differs"),
        ("model", "arcface_r50", "another recogniser"),
    ],
)
def test_fit_refuses_a_store_whose_record_is_wrong(lab, tmp_path, field, value, message):
    root = tmp_path / f"store-{field}"
    shutil.copytree(lab["root"], root)
    tcfg = plan_rq6.load_training()
    path = (
        root / store.EMBEDDINGS_DIR / tcfg["stores"]["sface@scrfd"]["directory"] / store.META_FILE
    )
    meta = json.loads(path.read_text())
    path.write_text(json.dumps({**meta, field: value}))
    with pytest.raises(common.StudyError, match=message):
        rq6.fit(root, ["raw"], replicates=REPS, require_input_hashes=False, config=SMALL)


def test_fit_refuses_a_store_that_is_missing_a_feature_complete_punch(lab, tmp_path):
    root = tmp_path / "coverage"
    shutil.copytree(lab["root"], root)
    tcfg = plan_rq6.load_training()
    directory = root / store.EMBEDDINGS_DIR / tcfg["stores"]["sface@scrfd"]["directory"]
    st = store.open_store(directory)
    rows = st.index.to_pylist()
    drop = next(k for k, r in enumerate(rows) if r["role"] == "punch")
    keep = [k for k in range(len(rows)) if k != drop]
    index = pa.Table.from_pylist([rows[k] for k in keep], schema=store.INDEX_SCHEMA)
    vectors = np.asarray(st.vectors)[keep]
    meta = {**st.meta, "rows": len(keep)}
    store.write(directory.with_name("tmp-store"), index, vectors, meta)
    shutil.rmtree(directory)
    (directory.parent / "tmp-store").rename(directory)
    fresh = json.loads((directory / store.META_FILE).read_text())
    (directory / store.META_FILE).write_text(
        json.dumps(
            {
                **fresh,
                "index_sha256": file_digest(directory / store.INDEX_FILE),
                "vectors_sha256": file_digest(directory / store.VECTORS_FILE),
            }
        )
    )
    with pytest.raises(common.StudyError, match="feature-complete training punch"):
        rq6.fit(root, ["raw"], replicates=REPS, require_input_hashes=False, config=SMALL)


def test_fit_refuses_stores_that_hold_different_images(lab, tmp_path, monkeypatch):
    root = tmp_path / "mismatch"
    shutil.copytree(lab["root"], root)
    tcfg = plan_rq6.load_training()
    directory = root / store.EMBEDDINGS_DIR / tcfg["stores"]["arcface_r50@scrfd"]["directory"]
    st = store.open_store(directory)
    rows = st.index.to_pylist()
    keep = [k for k, r in enumerate(rows) if r["role"] != "registration"][1:]
    index = pa.Table.from_pylist([rows[k] for k in keep], schema=store.INDEX_SCHEMA)
    shutil.rmtree(directory)
    store.write(directory, index, np.asarray(st.vectors)[keep], {**st.meta, "rows": len(keep)})
    fresh = json.loads((directory / store.META_FILE).read_text())
    (directory / store.META_FILE).write_text(
        json.dumps(
            {
                **fresh,
                "index_sha256": file_digest(directory / store.INDEX_FILE),
                "vectors_sha256": file_digest(directory / store.VECTORS_FILE),
            }
        )
    )
    with pytest.raises(common.StudyError, match="feature-complete training punch|same images"):
        rq6.fit(root, ["raw"], replicates=REPS, require_input_hashes=False, config=SMALL)


# --------------------------------------------------------------------- isolation


def test_fit_outputs_carry_no_validation_quantity(lab):
    root = lab["root"]
    for key in lab["fitted"]["models"]:
        payload = json.loads(rq6.model_path(root, *key.split("/")).read_text())
        text = json.dumps(payload)
        assert "validation_people" not in text and "projected_validation" not in text
        assert payload["precision"]["status"] == "training_side_only"
        assert payload["precision"]["validation_size_step"] == "deferred (A110)"
    proposal = json.loads((root / rq6.FUSION_DIR / rq6.PROPOSAL_FILE).read_text())
    assert "validation_people" not in json.dumps(proposal)


def test_people_counts_under_ten_are_written_as_a_small_group(lab):
    payload = json.loads(rq6.model_path(lab["root"], "arcface_r50@scrfd", "clean").read_text())
    counts = payload["precision"]["counts"]
    for entry in counts.values():
        people = entry["failing_people"]
        assert people == "<10" or (isinstance(people, int) and people >= 10)
    assert payload["rq3_training_counts"]["training_people"] not in range(1, 10)


# --------------------------------------------------------------------- audit fixes (R1)


def _store_dir(root, pipeline):
    return root / store.EMBEDDINGS_DIR / TCFG["stores"][pipeline]["directory"]


def _rewrite_store(directory, *, drop=None, meta_updates=None, skipped=None):
    """Rewrite a training store as R0 would have written it, then apply ``meta_updates``.

    ``drop``: a predicate on index rows; dropped rows leave the index, the
    vectors, the embedded counts, the embedded manifest and the crop-hash count
    consistently, so only the check under test can fail.
    """
    st = store.open_store(directory)
    rows = st.index.to_pylist()
    keep = [k for k, r in enumerate(rows) if not (drop and drop(r))]
    kept = [rows[k] for k in keep]
    vectors = np.asarray(st.vectors)[keep]
    meta = json.loads(json.dumps(st.meta))
    embedded = {}
    for r in kept:
        embedded[r["role"]] = embedded.get(r["role"], 0) + 1
    meta["counts"]["embedded"] = embedded
    meta["embedded_manifest_sha256"] = fe.manifest_sha256(
        [fe.Item(r["image_id"], r["pid"], r["role"]) for r in kept]
    )
    meta["crops_hashed"] = len(kept)
    if skipped is not None:
        meta["counts"]["skipped"] = skipped
    for f in (store.INDEX_FILE, store.VECTORS_FILE, store.META_FILE):
        (directory / f).unlink()
    store._atomic_save_array(directory / store.VECTORS_FILE, vectors.astype(np.float16))
    store._atomic_write_table(
        directory / store.INDEX_FILE, pa.Table.from_pylist(kept, schema=store.INDEX_SCHEMA)
    )
    meta["rows"] = len(kept)
    meta["index_sha256"] = fe.file_sha256(directory / store.INDEX_FILE)
    meta["vectors_sha256"] = fe.file_sha256(directory / store.VECTORS_FILE)
    for key, value in (meta_updates or {}).items():
        meta[key] = value
    store._atomic_write_json(directory / store.META_FILE, meta)
    return kept


def _one_registration(root):
    rows = store.open_store(_store_dir(root, "sface@scrfd")).index.to_pylist()
    return next(r["image_id"] for r in rows if r["role"] == "registration")


def _fit_raw(root, **kw):
    return rq6.fit(root, ["raw"], replicates=REPS, require_input_hashes=False, config=SMALL, **kw)


@pytest.mark.parametrize(
    "skipped, message",
    [
        ({"unreadable": {"registration": 1}}, "reason other than a missing crop"),
        ({"invalid_shape": {"registration": 1}}, "reason other than a missing crop"),
        ({}, "not exactly the images R0 reported without a crop"),
        ({"no_crop": {"registration": 2}}, "not exactly the images R0 reported without a crop"),
    ],
)
def test_h1_a_missing_registration_must_be_explained_by_no_crop(lab, tmp_path, skipped, message):
    root = tmp_path / "h1"
    shutil.copytree(lab["root"], root)
    gone = _one_registration(root)
    _rewrite_store(
        _store_dir(root, "sface@scrfd"), drop=lambda r: r["image_id"] == gone, skipped=skipped
    )
    with pytest.raises(common.StudyError, match=message):
        _fit_raw(root)


def test_h1_a_registration_without_a_crop_is_accepted_in_both_stores(lab, tmp_path):
    root = tmp_path / "h1-ok"
    shutil.copytree(lab["root"], root)
    shutil.rmtree(root / rq6.FUSION_DIR)  # this temporary copy refits from changed stores
    gone = _one_registration(root)
    for pipeline in TCFG["pipelines"]:
        _rewrite_store(
            _store_dir(root, pipeline),
            drop=lambda r: r["image_id"] == gone,
            skipped={"no_crop": {"registration": 1}},
        )
    out = _fit_raw(root)
    assert len(out["models"]) == 2


@pytest.mark.parametrize(
    "field, value",
    [
        ("crops_sha256", "0" * 64),
        ("training_config_sha256", "0" * 64),
        ("source_lists", {"raw": "x"}),
        ("implementation", {"files": {}}),
    ],
)
def test_m1_the_two_stores_must_share_their_inputs(lab, tmp_path, field, value):
    root = tmp_path / f"m1-{field}"
    shutil.copytree(lab["root"], root)
    _rewrite_store(_store_dir(root, "arcface_r50@scrfd"), meta_updates={field: value})
    with pytest.raises(common.StudyError, match=f"not built from the same inputs.*{field}"):
        _fit_raw(root)


def test_m1_identical_metadata_is_not_enough_if_rows_differ(lab, tmp_path):
    root = tmp_path / "m1-rows"
    shutil.copytree(lab["root"], root)
    stores = {p: store.open_store(_store_dir(root, p)) for p in TCFG["pipelines"]}
    rq6.compare_stores(stores)  # the stores R0 built are identical in every shared field
    sface_meta = json.loads((_store_dir(root, "sface@scrfd") / store.META_FILE).read_text())
    gone = _one_registration(root)
    _rewrite_store(
        _store_dir(root, "arcface_r50@scrfd"),
        drop=lambda r: r["image_id"] == gone,
        meta_updates={f: sface_meta[f] for f in rq6.SHARED_STORE_FIELDS if f != "rows"},
    )
    stores = {p: store.open_store(_store_dir(root, p)) for p in TCFG["pipelines"]}
    with pytest.raises(common.StudyError, match="index rows"):
        rq6.compare_stores(stores)


@pytest.mark.parametrize(
    "field, message",
    [
        ("manifest_sha256", "requested manifest differs"),
        ("embedded_manifest_sha256", "embedded manifest differs"),
        ("crops_hashed", "crop-hash count differs"),
    ],
)
def test_m2_manifests_are_recomputed_not_trusted(lab, tmp_path, field, message):
    root = tmp_path / f"m2-{field}"
    shutil.copytree(lab["root"], root)
    value = 0 if field == "crops_hashed" else "f" * 64
    _rewrite_store(_store_dir(root, "sface@scrfd"), meta_updates={field: value})
    with pytest.raises(common.StudyError, match=message):
        _fit_raw(root)


def test_m2_counts_are_recomputed_not_trusted(lab, tmp_path):
    root = tmp_path / "m2-counts"
    shutil.copytree(lab["root"], root)
    directory = _store_dir(root, "sface@scrfd")
    counts = json.loads((directory / store.META_FILE).read_text())["counts"]
    for key, message in (
        ("embedded", "embedded counts disagree"),
        ("requested", "requested counts disagree"),
    ):
        bad = {**counts, key: {"punch": 1}}
        _rewrite_store(directory, meta_updates={"counts": bad})
        with pytest.raises(common.StudyError, match=message):
            _fit_raw(root)


def test_l3_rq3_counts_use_the_frozen_rate_not_a_fitting_override(lab):
    """SMALL overrides the fitting FMR to 0.05; the RQ3 check must stay at 0.001."""
    root = lab["root"]
    feats, _ = qf.load(root, "train")
    p1 = pq.read_table(fe.list_path(root, "train", "P1"))
    st = store.open_store(_store_dir(root, "sface@scrfd"))
    frozen = rq6.rq3_training_counts(p1, st, feats, TCFG["operating_point_fmr"])
    override = rq6.rq3_training_counts(p1, st, feats, SMALL["fmr"])
    assert frozen != override  # the rate matters on this world
    want = {k: v for k, v in frozen.items() if k != "eligible_probes"}
    _fit_raw(root, expected_counts={"sface@scrfd/raw": want})


def test_l4_an_explicit_empty_mapping_replaces_the_frozen_counts(tmp_path, monkeypatch):
    root = tmp_path / "l4"
    world = make_quality_world(root, train=40, val=8, punches=8, seed=21)
    build_quality_lists(root, world)
    _features(root, world)
    pinned = training_config_for(root)
    pinned["rq3_training_evidence"] = {
        f"{p}/{v}": {"training_probes": -1} for p in pinned["pipelines"] for v in pinned["lists"]
    }
    monkeypatch.setattr(plan_rq6, "load_training", lambda: pinned)
    build_train_stores(root, world, pinned, monkeypatch, require_pins=True)
    with pytest.raises(common.StudyError, match="does not reproduce RQ3's frozen counts"):
        rq6.fit(root, ["raw"], replicates=REPS, config=SMALL)
    out = rq6.fit(root, ["raw"], replicates=REPS, config=SMALL, expected_counts={})
    assert len(out["models"]) == 2


def test_l5_a_store_of_the_wrong_recogniser_dimension_is_refused(lab, tmp_path):
    root = tmp_path / "l5"
    shutil.copytree(lab["root"], root)
    directory = _store_dir(root, "sface@scrfd")
    st = store.open_store(directory)
    wide = np.concatenate([np.asarray(st.vectors)] * 2, axis=1)
    meta = json.loads(json.dumps(st.meta))
    for f in (store.VECTORS_FILE, store.META_FILE):
        (directory / f).unlink()
    store._atomic_save_array(directory / store.VECTORS_FILE, wide.astype(np.float16))
    meta.update(dim=wide.shape[1], vectors_sha256=fe.file_sha256(directory / store.VECTORS_FILE))
    store._atomic_write_json(directory / store.META_FILE, meta)
    with pytest.raises(common.StudyError, match=r"differs from the recogniser's \(128\)"):
        _fit_raw(root)


def test_unknown_list_is_refused_before_any_read(lab):
    with pytest.raises(common.StudyError, match="no list 'nope'"):
        rq6.fit(lab["root"], ["nope"], replicates=REPS, require_input_hashes=False, config=SMALL)


# --------------------------------------------------------------------- isolation (R1)


def _r1_allowed(root):
    tcfg = TCFG
    files = {
        fe.list_path(root, e["directory"], t).resolve()
        for e in tcfg["lists"].values()
        for t in ("P1", "P2")
    }
    files |= {qf.table_path(root, "train").resolve(), qf.meta_path(root, "train").resolve()}
    dirs = {_store_dir(root, p).resolve() for p in tcfg["pipelines"]}
    dirs.add((root / rq6.FUSION_DIR).resolve())
    return files, dirs


FORBIDDEN_PACKAGE_FILES = ("plan_rq6.yaml", "plan_rq3.yaml", "plan.yaml", "plan_rq6_appendix.yaml")
REAL_PRIVATE = str(Path("~/bharatface-private").expanduser().resolve())


def _no_plan(*a, **k):
    pytest.fail("a training step read a full plan")


def test_r1_reads_only_its_training_inputs(lab, tmp_path, monkeypatch):
    """R1 under a mode-000 lockdown of everything else, with every read channel watched."""
    root = (tmp_path / "isolated").resolve()
    shutil.copytree(lab["root"], root)
    files, dirs = _r1_allowed(root)
    for module in (plan_rq6, plan_rq3, phase7_plan):
        monkeypatch.setattr(module, "load", _no_plan)
    plan_rq6.load_training.cache_clear()  # so its read is observed below
    try:
        with lock_down(root, files, dirs) as locked, FileWatch(monkeypatch) as watch:
            out = rq6.fit(root, replicates=REPS, require_input_hashes=False, config=SMALL)
    finally:
        plan_rq6.load_training.cache_clear()
    assert len(out["models"]) == 6
    # 1. nothing outside the allowed inputs and outputs, through any channel
    seen = watch.under(root)
    assert seen and not [p for p in seen if not allowed(p, files, dirs)]
    # 2. the lockdown really covered the forbidden material
    names = {str(p.relative_to(root)) for p in locked}
    for must in (
        "splits.parquet",
        "catalog.parquet",
        "research_set.parquet",
        "detections.parquet",
        "crops",
        "noise",
        "noise-sface",
        "protocols/val",
        "protocols/val-clean",
        "protocols/val-clean-sface",
        "protocols/train/meta.json",
        "protocols/train/P3.parquet",
        "protocols/train-clean-sface/meta.json",
        "quality/features-val.parquet",
        "quality/features-val.json",
        "embeddings/sface__scrfd",
        "embeddings/arcface_r50__scrfd",
    ):
        assert must in names, must
    # 3. positive controls: every read channel did observe the expected inputs
    kinds = {}
    for kind, path in watch.events:
        kinds.setdefault(kind, set()).add(path)
    parquet = kinds.get("pyarrow.parquet.read_table", set())
    for e in TCFG["lists"].values():
        for t in ("P1", "P2"):
            p = str(fe.list_path(root, e["directory"], t).resolve())
            assert p in parquet, p
            assert sum(1 for k, q in watch.events if q == p and k.startswith("pyarrow")) == 1
    assert str(qf.table_path(root, "train").resolve()) in parquet
    opened = kinds.get("open", set())
    assert str(qf.meta_path(root, "train").resolve()) in opened  # JSON through Python I/O
    for p in TCFG["pipelines"]:
        assert str(_store_dir(root, p) / store.VECTORS_FILE) in opened  # np.load
        assert str(_store_dir(root, p) / store.META_FILE) in opened
    assert any(x.endswith(plan_rq6.TRAIN_CONFIG_FILE) for x in opened)  # YAML read observed
    # 4. no full plan file, nothing of the real private folder
    for path in watch.paths():
        assert not path.endswith(FORBIDDEN_PACKAGE_FILES), path
        assert not path.startswith(REAL_PRIVATE), path


def test_r1_isolation_test_detects_a_forbidden_read(lab, tmp_path, monkeypatch):
    """Negative control: the same harness catches a fit that reads a forbidden file."""
    root = (tmp_path / "leaky").resolve()
    shutil.copytree(lab["root"], root)
    files, dirs = _r1_allowed(root)
    original = rq6.rq3_training_counts

    def leaky(*args, **kwargs):
        pq.read_table(root / "splits.parquet")
        return original(*args, **kwargs)

    monkeypatch.setattr(rq6, "rq3_training_counts", leaky)
    with lock_down(root, files, dirs), FileWatch(monkeypatch) as watch, pytest.raises(OSError):
        rq6.fit(root, ["raw"], replicates=REPS, require_input_hashes=False, config=SMALL)
    assert str(root / "splits.parquet") in watch.paths()
