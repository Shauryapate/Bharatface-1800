"""Phase 9 (RQ6): fit, appendix proposal, validation study and gates - synthetic data only."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import shutil
import stat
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
from bharatface.fusion import data as fd
from bharatface.fusion import embed as fe
from bharatface.fusion import model as fm
from bharatface.fusion import thinning
from bharatface.metrics import bootstrap
from bharatface.metrics import calibration as cal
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


@pytest.mark.parametrize(
    ("pinned", "message"),
    [
        (("features",), "refusing to run: clean exclusion list hash differs from the plan"),
        (("exclusion",), "refusing to run: features-val hash differs from the plan"),
        (("features", "exclusion"), None),
    ],
    ids=["features", "exclusion", "both"],
)
def test_run_input_check_names_each_mismatch_and_passes_when_pinned(
    lab, monkeypatch, pinned, message
):
    root = lab["root"]
    # A deep copy: load() is cached, so a shallow one would change the frozen plan.
    plan = copy.deepcopy(plan_rq6.load())
    inputs = plan["rq6"]["inputs"]
    if "features" in pinned:
        inputs["features"]["tables"]["features-val"] = qf.load(root, "val")[1]["sha256"]
    if "exclusion" in pinned:
        _, meta = common.load_list(root, "val", "clean", require_final=True)
        inputs["exclusions"]["clean"] = meta["exclusions"]["sha256"]
    monkeypatch.setattr(plan_rq6, "load", lambda: plan)
    # The changed reference stops a run that passes the check before it scores anything.
    with pytest.raises(common.StudyError) as e:
        rq6.run(
            root,
            lists=["clean"],
            replicates=REPS,
            require_appendix=False,
            reference=(lab["reference"][0], "0" * 64),
            config=SMALL,
        )
    if message is None:
        assert "pinned hash" in str(e.value)
        assert "refusing" not in str(e.value)
    else:
        assert str(e.value) == message


def _approved(lab, monkeypatch, tamper=None, plan_bootstrap=True):
    """The appendix the owner would write: the proposal plus the deferred step done.

    The lab's models are fitted with REPS replicates (fast); F9 lets an approved
    study use only models fitted with the plan's own bootstrap, so the test plan
    states REPS (``plan_bootstrap=False`` keeps the frozen 1000, which must refuse)."""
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
    if plan_bootstrap:
        real_load = plan_rq6.load

        def load_with_the_fits_bootstrap():
            plan = dict(real_load())
            plan["bootstrap"] = {**plan["bootstrap"], "replicates": REPS}
            return plan

        monkeypatch.setattr(plan_rq6, "load", load_with_the_fits_bootstrap)


def test_f9_an_approved_study_refuses_models_fitted_with_another_bootstrap(lab, monkeypatch):
    _approved(lab, monkeypatch, plan_bootstrap=False)  # the frozen 1000; the lab used REPS
    with pytest.raises(common.StudyError, match="plan's bootstrap replicates and seed"):
        rq6.run(
            lab["root"],
            replicates=REPS,
            require_input_hashes=False,
            reference=lab["reference"],
            config=SMALL,
        )


def test_f9_each_model_records_the_bootstrap_it_was_fitted_with(lab):
    seed = TCFG["bootstrap"]["seed"]
    proposal = json.loads((lab["root"] / rq6.FUSION_DIR / rq6.PROPOSAL_FILE).read_text())
    for key in lab["fitted"]["models"]:
        payload = json.loads(rq6.model_path(lab["root"], *key.split("/")).read_text())
        want = {"unit": "identity", "replicates": REPS, "seed": seed}
        assert payload["bootstrap"] == want  # inside the model's own hash
        assert proposal["fits"]["values"][key]["bootstrap"] == want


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
    assert m["bootstrap"]["replicates"] == REPS  # F10: the value used, not the plan's alone


@pytest.mark.parametrize("load", [phase7_plan.load, plan_rq3.load, plan_rq6.load])
def test_f10_the_header_records_the_bootstrap_actually_used(load):
    plan = load()
    boot = plan["bootstrap"]
    pinned = common.run_header(
        plan, "rqx", "val", ["raw"], replicates=boot["replicates"], seed=boot["seed"]
    )
    before = {"unit": "identity", **boot}  # what the header held before F10
    assert json.dumps(pinned["bootstrap"]) == json.dumps(before)  # byte-identical, same order
    over = common.run_header(plan, "rqx", "val", ["raw"], replicates=200, seed=7)
    assert over["bootstrap"]["replicates"] == 200 and over["bootstrap"]["seed"] == 7
    with pytest.raises(TypeError):
        common.run_header(plan, "rqx", "val", ["raw"])  # the values used are required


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


def test_q_not_estimable_with_a_fitted_final_model_completes_the_run(lab, monkeypatch):
    """A129 (3): F1_final fitted but Q not estimable (as fit records it: no q, no
    q_range). The run completes (it once raised UnboundLocalError on `iw`); H6b of
    that pipeline and list is inconclusive (h6b_calibration.inconclusive), H6a and
    the comparison-level descriptive outputs are those of the fitted-Q run."""
    pipe, variant = "sface@scrfd", "clean"
    load = rq6.load_model

    def q_not_estimable(root, p, v, plan, appendix):
        payload = load(root, p, v, plan, appendix)
        if (p, v) != (pipe, variant):
            return payload
        assert payload["final"]["status"] == "fitted"
        assert payload["calibration"]["status"] == "fitted"  # not vacuous
        payload = copy.deepcopy(payload)
        calib = payload["calibration"]
        calib["status"] = "Q not estimable"
        del calib["q"], calib["q_range"]
        return payload

    monkeypatch.setattr(rq6, "load_model", q_not_estimable)
    _, m = rq6.run(
        lab["root"],
        replicates=REPS,
        require_appendix=False,
        require_input_hashes=False,
        reference=lab["reference"],
        config=SMALL,
    )
    before = lab["metrics"]["results"]
    r, r0 = m["results"][variant][pipe], before[variant][pipe]
    h6b = r["H6b"]
    assert h6b["verdict"] == common.INCONCLUSIVE
    delta = h6b["delta"]
    assert delta == r0["H6b"]["delta"]
    expected = "delta not estimable" if delta is None else "Q not estimable or F1_final refused"
    assert h6b["reason"] == expected
    assert not any(k.startswith("cllr_cal@") for k in h6b)
    assert "P2_cllr_cal_transfer_estimate" not in h6b
    # H6a, the gap and every descriptive output (the comparison level needs `iw`)
    # do not depend on Q
    assert r["H6a"] == r0["H6a"]
    if not r["flags"] and r["genuine_failure_minimum"]["P1"]["met"]:
        assert r["H6a"]["verdict"] == rq6._below_zero(r["H6a"]["D"])
    assert r["gap"] == r0["gap"]
    for k in ("comparison_level_P1", "H6a_D_comparison_level", "c1_invariance"):
        assert r["descriptive"][k] == r0["descriptive"][k]
    assert r["descriptive"]["comparison_level_P1"]["B0"] is not None
    assert set(r["descriptive"]["c1_invariance"]) >= {"P1_comparison", "P2_comparison"}
    # the other pipelines and lists are untouched
    for v in m["results"]:
        for p in PIPES:
            if (p, v) != (pipe, variant):
                assert m["results"][v][p] == before[v][p]
    # the verdict follows the existing per-list and decide-list rules
    plan = plan_rq6.load()
    for key, p in (("verdict", PIPES[0]), ("secondary_verdict", PIPES[1])):
        by_list = {}
        for v in m["results"]:
            a, b = m["results"][v][p]["H6a"]["verdict"], m["results"][v][p]["H6b"]["verdict"]
            if a == b == common.SUPPORTED:
                by_list[v] = common.SUPPORTED
            elif common.NOT_SUPPORTED in (a, b):
                by_list[v] = common.NOT_SUPPORTED
            else:
                by_list[v] = common.INCONCLUSIVE
        combined = common.combine(by_list, plan["rq6"]["lists"]["decide"])
        assert m[key] == rq6._clean({"pipeline": p, "by_list": by_list, **combined})
    assert m["verdict"]["by_list"][variant] != common.SUPPORTED
    assert m["verdict"]["verdict"] != common.SUPPORTED
    assert m["secondary_verdict"] == lab["metrics"]["secondary_verdict"]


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
        gap = {"G_F1": _e(0.02, g_f1_low, 0.05), "applicable": applicable, "estimable": True}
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
    with _proposal_aside(root):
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


@pytest.fixture(scope="module")
def counts_world(tmp_path_factory, request):
    """One deterministic synthetic world with both shared phase-4 stores, final
    lists, the training feature table, R0's two training-only stores (the real
    ``fusion embed`` code, weights check and model loader stubbed) and RQ3's own
    six fitted model files. RQ3's fit needs a world it can fit, so this uses the
    RQ3 tests' world (``make_quality_world`` defaults) rather than the RQ6 lab."""
    root = tmp_path_factory.mktemp("rq6-counts")
    world = make_quality_world(root)
    build_quality_lists(root, world)
    _features(root, world)
    monkeypatch = pytest.MonkeyPatch()
    request.addfinalizer(monkeypatch.undo)
    build_train_stores(root, world, TCFG, monkeypatch)
    rq3.fit(root, replicates=REPS)  # source 3 writes its frozen model payloads here
    return root


@pytest.fixture(scope="module")
def evidence_world(tmp_path_factory):
    """A world whose training configuration pins its own real hashes (every pin
    on, as the real R1 runs), R0 stores built under that configuration, and the
    RQ3 training evidence of all six pipeline/list entries computed from those
    stores with RQ3's own count code - never typed in."""
    root = tmp_path_factory.mktemp("rq6-evidence")
    world = make_quality_world(root)
    build_quality_lists(root, world)
    _features(root, world)
    pinned = training_config_for(root)  # evidence emptied by the helper
    with pytest.MonkeyPatch.context() as m:
        build_train_stores(root, world, pinned, m, require_pins=True)
    feats, _ = qf.load(root, "train")
    evidence = {}
    for pipeline in pinned["pipelines"]:
        st = store.open_store(root / store.EMBEDDINGS_DIR / pinned["stores"][pipeline]["directory"])
        for variant, entry in pinned["lists"].items():
            p1 = pq.read_table(fe.list_path(root, entry["directory"], "P1"))
            counts = rq6.rq3_training_counts(p1, st, feats, pinned["operating_point_fmr"])
            assert counts is not None, (pipeline, variant)  # estimable on this world
            evidence[f"{pipeline}/{variant}"] = {
                k: counts[k]
                for k in (
                    "training_probes",
                    "training_people",
                    "training_failures",
                    "training_failing_people",
                )
            }
    assert len(evidence) == 6
    return root, pinned, evidence


def _pinned_fit(root, tmp_path, monkeypatch, tcfg):
    """R1 on a copy of the world, every pin on, with ``tcfg`` as the configuration."""
    copy_root = shutil.copytree(root, tmp_path / "copy")
    monkeypatch.setattr(plan_rq6, "load_training", lambda: tcfg)
    return copy_root, lambda: rq6.fit(copy_root, ["raw"], replicates=REPS, config=SMALL)


@pytest.mark.parametrize("missing", ["sface@scrfd/raw", "arcface_r50@scrfd/raw"])
def test_a_missing_rq3_training_evidence_entry_refuses(
    evidence_world, tmp_path, monkeypatch, missing
):
    """LOW-2: with every pin on, an entry absent from rq3_training_evidence refuses,
    naming it - the count check is never skipped. (The first entry refuses before
    any model; the second after the first pipeline's model, never writing its own.)"""
    root, pinned, evidence = evidence_world
    tcfg = {**pinned, "rq3_training_evidence": {k: v for k, v in evidence.items() if k != missing}}
    copy_root, fit = _pinned_fit(root, tmp_path, monkeypatch, tcfg)
    with pytest.raises(common.StudyError, match=f"has no RQ3 training evidence for {missing}"):
        fit()
    pipeline = missing.split("/")[0]
    assert not rq6.model_path(copy_root, pipeline, "raw").exists()
    assert not (copy_root / rq6.FUSION_DIR / rq6.PROPOSAL_FILE).exists()


def test_complete_rq3_training_evidence_is_verified_and_the_fit_succeeds(
    evidence_world, tmp_path, monkeypatch
):
    """All six entries present (computed from the world's own stores): the fit
    succeeds; the same evidence with one count changed refuses - so the entries
    are really compared, not merely present."""
    root, pinned, evidence = evidence_world
    copy_root, fit = _pinned_fit(
        root, tmp_path, monkeypatch, {**pinned, "rq3_training_evidence": evidence}
    )
    out = fit()
    assert set(out["models"]) == {"sface@scrfd/raw", "arcface_r50@scrfd/raw"}
    for key in out["models"]:
        payload = json.loads(rq6.model_path(copy_root, *key.split("/")).read_text())
        assert {
            k: payload["rq3_training_counts"][k] for k in ("training_probes", "training_failures")
        } == {k: evidence[key][k] for k in ("training_probes", "training_failures")}
    wrong = {**evidence, "sface@scrfd/raw": {**evidence["sface@scrfd/raw"]}}
    wrong["sface@scrfd/raw"]["training_failures"] += 1
    monkeypatch.setattr(
        plan_rq6, "load_training", lambda: {**pinned, "rq3_training_evidence": wrong}
    )
    with pytest.raises(common.StudyError, match="does not reproduce RQ3's frozen counts"):
        rq6.fit(copy_root, ["raw"], replicates=REPS, config=SMALL)


def _set(field, value):
    return lambda e: {**e, field: value}


def _drop(field):
    return lambda e: {k: v for k, v in e.items() if k != field}


@pytest.mark.parametrize(
    "malform, match",
    [
        # empty, partial, extra
        (lambda e: {}, r"must hold exactly .*missing: training_failing_people"),
        (_drop("training_failing_people"), r"missing: training_failing_people; extra: none"),
        (_drop("training_probes"), r"missing: training_probes; extra: none"),
        (_set("eligible_probes", 5), r"missing: none; extra: eligible_probes"),
        # not a mapping
        (lambda e: list(e.values()), "is not a mapping"),
        (lambda e: "training_probes=1", "is not a mapping"),
        (lambda e: None, "is not a mapping"),
        (lambda e: 7, "is not a mapping"),
        # wrong types (a bool is never an integer here; 286.0 == 286 would compare equal)
        (_set("training_failures", True), "non-integer counts: training_failures"),
        (_set("training_people", False), "non-integer counts: training_people"),
        (lambda e: {**e, "training_probes": str(e["training_probes"])}, "non-integer"),
        (lambda e: {**e, "training_failures": float(e["training_failures"])}, "non-integer"),
        (_set("training_failing_people", None), "non-integer counts: training_failing_people"),
        (_set("training_probes", [1]), "non-integer counts: training_probes"),
    ],
)
def test_a_malformed_rq3_training_evidence_entry_refuses(
    evidence_world, tmp_path, monkeypatch, malform, match
):
    """LOW-5: with every pin on, the first entry fitted (sface/raw) malformed in
    any way refuses before any model or the proposal is written - no field can
    escape the exact comparison."""
    root, pinned, evidence = evidence_world
    key = "sface@scrfd/raw"
    bad = {**evidence, key: malform(evidence[key])}
    copy_root, fit = _pinned_fit(
        root, tmp_path, monkeypatch, {**pinned, "rq3_training_evidence": bad}
    )
    with pytest.raises(common.StudyError, match=f"RQ3 training evidence for {key}.*{match}"):
        fit()
    for pipeline in PIPES:
        assert not rq6.model_path(copy_root, pipeline, "raw").exists()
    assert not (copy_root / rq6.FUSION_DIR / rq6.PROPOSAL_FILE).exists()


def test_a_malformed_later_entry_refuses_before_its_own_model(
    evidence_world, tmp_path, monkeypatch
):
    """The second entry fitted (arcface/raw) with a bool count: the first
    pipeline's model may be written, the affected one never is."""
    root, pinned, evidence = evidence_world
    key = "arcface_r50@scrfd/raw"
    bad = {**evidence, key: {**evidence[key], "training_probes": True}}
    copy_root, fit = _pinned_fit(
        root, tmp_path, monkeypatch, {**pinned, "rq3_training_evidence": bad}
    )
    with pytest.raises(common.StudyError, match=f"evidence for {key} has non-integer counts"):
        fit()
    assert not rq6.model_path(copy_root, "arcface_r50@scrfd", "raw").exists()
    assert not (copy_root / rq6.FUSION_DIR / rq6.PROPOSAL_FILE).exists()


# --------------------------------------------------------------------- feature order (LOW-1)

ORDER_PIPE, ORDER_LIST = "sface@scrfd", "raw"


def _model_with_features(lab, tmp_path, change) -> Path:
    """A copy of the lab whose sface/raw model has its 'features' changed by
    ``change(payload)`` and its own hash recomputed, so only the order guard can refuse."""
    copy_root = shutil.copytree(lab["root"], tmp_path / "copy")
    path = rq6.model_path(copy_root, ORDER_PIPE, ORDER_LIST)
    payload = json.loads(path.read_text())
    change(payload)
    payload["sha256"] = rq6.qm.canonical_hash(payload)
    path.write_text(json.dumps(payload))
    return copy_root


def _swap_first_two(p):
    p["features"][0], p["features"][1] = p["features"][1], p["features"][0]


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda p: p.pop("features"), "missing or malformed"),
        (lambda p: p.update(features=None), "missing or malformed"),
        (lambda p: p.update(features=",".join(p["features"])), "missing or malformed"),
        (lambda p: p.update(features={n: i for i, n in enumerate(p["features"])}), "malformed"),
        (lambda p: p["features"].__setitem__(0, 7), "missing or malformed"),
        (lambda p: p.update(features=[]), "differs from the RQ3 M-primary"),
        (lambda p: p["features"].pop(), "differs from the RQ3 M-primary"),  # one missing
        (lambda p: p["features"].append("blur_log_lap_var"), "differs"),  # one extra
        (_swap_first_two, "differs from the RQ3 M-primary"),  # reordered
        (lambda p: p["features"].__setitem__(-1, p["features"][0]), "differs"),  # duplicate
        (lambda p: p.update(features=[n.upper() for n in p["features"]]), "differs"),
    ],
)
def test_a_model_with_another_feature_order_is_refused(lab, tmp_path, change, match):
    """LOW-1: R3 builds features in feature_names() order; a model whose stored
    sequence is missing, malformed or different in any way is refused on load."""
    copy_root = _model_with_features(lab, tmp_path, change)
    with pytest.raises(common.StudyError, match=f"refusing the frozen RQ6 model: .*{match}"):
        rq6.load_model(copy_root, ORDER_PIPE, ORDER_LIST, plan_rq6.load(), None)


def test_a_correctly_ordered_model_still_loads(lab):
    """The fitted models record exactly feature_names(), and load unchanged."""
    for pipeline in PIPES:
        payload = rq6.load_model(lab["root"], pipeline, ORDER_LIST, plan_rq6.load(), None)
        assert tuple(payload["features"]) == rq6.feature_names()
        assert len(payload["features"]) == 17


def test_a_reordered_model_is_refused_before_anything_is_scored(lab, tmp_path, monkeypatch):
    """The whole study stops at loading: neither the reproduction gate nor any
    evaluation runs, and no run is written."""
    copy_root = _model_with_features(lab, tmp_path, _swap_first_two)

    def must_not_run(*_a, **_k):
        raise AssertionError("a mismatched model reached scoring")

    monkeypatch.setattr(rq6, "reproduction_gate", must_not_run)
    monkeypatch.setattr(rq6, "evaluate_list", must_not_run)
    runs_before = sorted(p.name for p in (copy_root / common.RUNS_DIR).iterdir())
    with pytest.raises(common.StudyError, match="feature order differs"):
        rq6.run(
            copy_root,
            replicates=REPS,
            require_appendix=False,
            require_input_hashes=False,
            reference=lab["reference"],
            config=SMALL,
        )
    assert sorted(p.name for p in (copy_root / common.RUNS_DIR).iterdir()) == runs_before


def test_r0_store_shared_store_and_rq3s_own_fit_give_the_same_training_counts(counts_world):
    """The assumption R1's count check rests on (phase 8 + 9 integration review,
    MEDIUM-1): for every pipeline and list, the four RQ3 training counts are the
    same from three independent sources -
      1. ``rq6.rq3_training_counts`` on the **R0 training-only store** (built by the
         real ``fusion embed`` code; only weights and model loader are stubbed),
      2. ``rq6.rq3_training_counts`` on the **shared phase-4 store**,
      3. the counts **RQ3's own fit** writes into its frozen model payload (its
         own code path: ``fit_pipeline`` -> ``_counts``, on the shared stores),
    at the frozen operating point (FMR 0.001, what R1 uses). Exact equality."""
    root = copy_root = counts_world
    fmr = TCFG["operating_point_fmr"]
    assert fmr == plan_rq3.load()["operating_point_fmr"]  # RQ3's fit uses the same rate
    feats, _ = qf.load(root, "train")
    shared = common.open_stores(root, PIPES)

    compared = 0
    for pipeline in PIPES:
        r0_dir, shared_dir = _store_dir(root, pipeline), shared[pipeline].directory
        r0 = store.open_store(r0_dir)
        # the two stores are genuinely different: other folder, R0 built for train
        # only (fewer rows), and every R0 row is a shared row (same image ids)
        assert r0_dir != shared_dir
        assert r0.meta["split"] == "train" and r0.meta["pipeline"] == pipeline
        r0_ids = set(r0.index.column("image_id").to_pylist())
        shared_ids = set(shared[pipeline].index.column("image_id").to_pylist())
        assert r0_ids < shared_ids
        for variant, entry in sorted(TCFG["lists"].items()):
            p1 = pq.read_table(fe.list_path(root, entry["directory"], "P1"))
            from_r0 = rq6.rq3_training_counts(p1, r0, feats, fmr)  # source 1
            from_shared = rq6.rq3_training_counts(p1, shared[pipeline], feats, fmr)  # source 2
            assert from_r0 is not None and from_shared is not None, (pipeline, variant)
            assert from_r0 == from_shared, (pipeline, variant)  # all five fields, exact

            payload = json.loads(rq3.model_path(copy_root, pipeline, variant).read_text())
            recorded = payload["counts"]  # source 3
            assert payload["split"] == "train" and payload["list"] == variant
            assert from_r0["training_probes"] == recorded["included_probes"]
            assert from_r0["training_failures"] == recorded["failures"]
            assert from_r0["eligible_probes"] == recorded["eligible_probes"]
            # RQ3 writes people counts masked (under 10 -> "<10"); compare masked
            assert common.people(from_r0["training_people"]) == recorded["identities"]
            assert (
                common.people(from_r0["training_failing_people"])
                == (recorded["failing_identities"])
            )
            assert from_r0["training_failures"] > 0  # the comparison is not vacuous
            compared += 1
    assert compared == len(PIPES) * len(TCFG["lists"]) == 6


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


@contextlib.contextmanager
def _proposal_aside(root):
    """F12: a fit of fewer lists never replaces a full proposal. A test that refits
    one list in the shared lab moves the proposal aside first, as the owner would,
    and puts it back afterwards (the one-list proposal is test output only)."""
    proposal = root / rq6.FUSION_DIR / rq6.PROPOSAL_FILE
    aside = proposal.with_name("proposal-aside.json")
    proposal.rename(aside)
    try:
        yield
    finally:
        proposal.unlink(missing_ok=True)
        aside.rename(proposal)


def test_f12_a_fit_of_fewer_lists_never_replaces_the_full_proposal(lab):
    proposal = lab["root"] / rq6.FUSION_DIR / rq6.PROPOSAL_FILE
    before = proposal.read_bytes()
    with pytest.raises(common.StudyError, match="a different appendix proposal exists"):
        _fit_raw(lab["root"])
    assert proposal.read_bytes() == before
    assert not proposal.with_name(proposal.name + ".tmp").exists()


def test_f12_an_identical_refit_keeps_the_proposal_and_its_bytes(lab):
    proposal = lab["root"] / rq6.FUSION_DIR / rq6.PROPOSAL_FILE
    before, mtime = proposal.read_bytes(), proposal.stat().st_mtime_ns
    rq6.fit(lab["root"], replicates=REPS, require_input_hashes=False, config=SMALL)
    assert proposal.read_bytes() == before and proposal.stat().st_mtime_ns == mtime


def test_f12_the_proposal_writer_refuses_links_drafts_and_differences(tmp_path):
    path = tmp_path / "fusion" / rq6.PROPOSAL_FILE
    assert rq6.write_proposal(path, {"a": 1}) is True
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert rq6.write_proposal(path, {"a": 1}) is False  # identical: nothing written
    with pytest.raises(common.StudyError, match="a different appendix proposal exists"):
        rq6.write_proposal(path, {"a": 2})
    assert json.loads(path.read_text()) == {"a": 1}
    other = tmp_path / "other" / rq6.PROPOSAL_FILE
    other.parent.mkdir()
    other.with_name(other.name + ".tmp").write_text("interrupted")
    with pytest.raises(common.StudyError, match="draft from an interrupted fit"):
        rq6.write_proposal(other, {"a": 1})
    assert not other.exists()
    link = tmp_path / "link" / rq6.PROPOSAL_FILE
    link.parent.mkdir()
    link.symlink_to(path)
    with pytest.raises(common.StudyError, match="not a regular file"):
        rq6.write_proposal(link, {"a": 1})
    assert json.loads(path.read_text()) == {"a": 1}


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
    with _proposal_aside(root):
        _fit_raw(root, expected_counts={"sface@scrfd/raw": want})


def test_l4_an_explicit_empty_mapping_replaces_the_frozen_counts(tmp_path, monkeypatch):
    root = tmp_path / "l4"
    world = make_quality_world(root, train=40, val=8, punches=8, seed=21)
    build_quality_lists(root, world)
    _features(root, world)
    pinned = training_config_for(root)
    pinned["rq3_training_evidence"] = {  # complete entries (LOW-5) that cannot match
        f"{p}/{v}": dict.fromkeys(rq6.EVIDENCE_FIELDS, -1)
        for p in pinned["pipelines"]
        for v in pinned["lists"]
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


# --------------------------------------------------------------------- nested-CV isolation

# The plan's own six-value lambda grid, so that the lambda choice is sensitive.
ISO_CFG = rq6.Config(
    fmr=0.05,
    lambdas=tuple(float(v) for v in TCFG["fit"]["lambda_grid"]),
    epsilon=1e-4,
    min_fold_impostors=100,
)


@pytest.fixture(scope="module")
def iso_p1(tmp_path_factory):
    """One synthetic training P1 (population F) with features, its keep matrix and
    the person fold of each P1 person. Deterministic: fixed seeds throughout."""
    root = tmp_path_factory.mktemp("rq6-isolation")
    world = make_quality_world(root, train=60, val=8, test=2, punches=8, seed=5, base=0.08)
    build_quality_lists(root, world)
    table = qf.compute(
        root,
        world["catalog"],
        world["research"],
        world["splits"],
        qf.read_detections(root),
        "train",
    )
    qf.write(root, "train", table)
    feats, _ = qf.load(root, "train")
    xmap = fd.complete_features(feats, rq6.feature_names())
    tables, _ = common.load_list(root, "train", "raw", require_final=False)
    st = common.open_stores(root, ["sface@scrfd"])["sface@scrfd"]
    pids, t = fd.population_f(tables["P1"], xmap)
    p1 = fd.P1(t, st, pids, xmap)
    keep = thinning.keep_matrix(p1.acq_image, p1.col_pid)
    fold = np.array([thinning.fold_of(p) for p in p1.pids])
    assert set(fold.tolist()) == set(rq6.FOLDS)  # every outer fold is represented
    return p1, keep, fold


def _with_fold_changed(p1: fd.P1, fold: np.ndarray, k: int) -> fd.P1:
    """A copy of ``p1`` in which only fold k's data differ: every cosine whose probe
    person or template person is in fold k, and the features of fold k's probes.
    Nothing of the other four folds' internal comparisons is touched."""
    changed = copy.deepcopy(p1)
    row_k = fold[changed.acq_group] == k  # acquired probes of fold-k people
    col_k = fold[changed.col_group] == k  # templates of fold-k people
    touch = row_k[:, None] | col_k[None, :]
    scores = changed.scores.astype(np.float64)
    scores[touch] = 0.95 * scores[touch] - 0.02  # small, stays inside [-1, 1]
    changed.scores = scores.astype(p1.scores.dtype)
    changed.x = changed.x.copy()
    changed.x[row_k] += 0.05 * np.where(changed.x[row_k] != 0, np.abs(changed.x[row_k]), 1.0)
    return changed


def _q_k(tr: rq6.Trainer, k: int) -> cal.PavMap:
    """Fold k's calibration map Q_k, rebuilt from the trainer's own public steps:
    inner models of t_k minus j, scored on each usable inner fold j (as Trainer.train)."""
    t_k = tuple(f for f in rq6.FOLDS if f != k)
    inner = []
    for j in t_k:
        if not tr.usable(j):
            continue
        u = tuple(f for f in t_k if f != j)
        lam, _ = tr.select(u)
        inner.append(tr.comparison_scores(tr.fit(u, lam), tr.held(j)))
    return cal.PavMap.fit(
        np.concatenate([z for z, _ in inner]), np.concatenate([y for _, y in inner])
    )


@pytest.mark.parametrize("k", rq6.FOLDS)
def test_an_outer_fold_never_influences_the_model_that_evaluates_it(iso_p1, k):
    """Nested cross-validation isolation (phase 9 review, MEDIUM-1): changing only
    fold k's data leaves fold k's lambda, F1 and calibration map Q_k exactly
    unchanged, changes fold k's held-out calibration loss, and does change the
    models that are allowed to see fold k (so the change is not vacuous)."""
    p1, keep, fold = iso_p1
    base_tr = rq6.Trainer(p1, keep, ISO_CFG)
    mod_tr = rq6.Trainer(_with_fold_changed(p1, fold, k), keep, ISO_CFG)
    base, mod = base_tr.train(), mod_tr.train()
    key, t_k = str(k), tuple(f for f in rq6.FOLDS if f != k)

    # the baseline really fits fold k, with a Q_k, so the assertions below bite
    assert base["outer"][key]["status"] == "fitted" and base["outer"][key]["q_k_blocks"] > 0

    # rows(t_k): no probe of fold k; the comparisons behind them have no fold-k
    # template either; and the fitting rows are bit-identical after the change
    rows_b, rows_m = base_tr.rows(t_k), mod_tr.rows(t_k)
    assert not (fold[p1.acq_group[rows_b["probe"]]] == k).any()
    it = p1.internal(np.isin(fold, t_k))
    assert not (fold[p1.acq_group[it.imp_r]] == k).any()
    assert not (fold[p1.col_group[it.imp_c]] == k).any()
    assert not (fold[p1.group[it.gen_rows]] == k).any()
    for name in ("s", "probe", "y", "w", "mean", "sd"):
        assert np.array_equal(rows_b[name], rows_m[name]), name

    # lam_k, f1_k and the inner models behind Q_k: exactly identical
    ob, om = base["outer"][key], mod["outer"][key]
    assert om["status"] == "fitted"
    assert om["lambda"] == ob["lambda"]
    assert om["f1"] == ob["f1"]
    assert om["inner"] == ob["inner"]
    assert om["q_k_blocks"] == ob["q_k_blocks"]
    lam_b, _ = base_tr.select(t_k)
    lam_m, _ = mod_tr.select(t_k)
    assert lam_b == lam_m == ob["lambda"]
    assert base_tr.fit(t_k, lam_b).as_dict() == mod_tr.fit(t_k, lam_m).as_dict()
    q_b, q_m = _q_k(base_tr, k), _q_k(mod_tr, k)
    assert np.array_equal(q_b.starts, q_m.starts)
    assert np.array_equal(q_b.posterior, q_m.posterior)
    assert len(q_b.starts) == ob["q_k_blocks"]  # the rebuilt map is the trainer's own

    # fold k's held-out data and calibration loss do change
    assert not np.array_equal(base_tr.held(k).gen_s, mod_tr.held(k).gen_s)
    eps = rq6._key(ISO_CFG.epsilon)
    loss_b = base["calibration"]["loss_k"][eps][key]
    loss_m = mod["calibration"]["loss_k"][eps][key]
    assert loss_b is not None and loss_m is not None and loss_m != loss_b

    # the change is visible where fold k is allowed: the final model (all folds)
    # and every other outer fold whose fitting set contains fold k
    assert mod["final"]["f1"] != base["final"]["f1"]
    for j in t_k:
        if base["outer"][str(j)]["status"] == "fitted":
            assert mod["outer"][str(j)]["f1"] != base["outer"][str(j)]["f1"], j


def test_every_model_selection_in_training_uses_the_planned_fold_sets(iso_p1, monkeypatch):
    """The lambda choices themselves, recorded call by call (a leak that happened
    to pick the same lambda would change no output): once on all five folds (the
    final model), once on each outer fitting set t_k, and once on each inner set
    t_k minus j - never a set holding the fold it is evaluated on."""
    p1, keep, fold = iso_p1
    calls: list[tuple] = []
    original = rq6.Trainer.select

    def recording(self, folds):
        calls.append(tuple(folds))
        return original(self, folds)

    monkeypatch.setattr(rq6.Trainer, "select", recording)
    tr = rq6.Trainer(p1, keep, ISO_CFG)
    out = tr.train()
    usable = [k for k in rq6.FOLDS if tr.usable(k)]
    assert usable == list(rq6.FOLDS)  # every fold usable, so the expectation is exact
    assert all(out["outer"][str(k)]["status"] == "fitted" for k in rq6.FOLDS)
    expected = Counter({rq6.FOLDS: 1})
    for k in rq6.FOLDS:
        t_k = tuple(f for f in rq6.FOLDS if f != k)
        expected[t_k] += 1
        for j in t_k:
            expected[tuple(f for f in t_k if f != j)] += 1
    assert Counter(calls) == expected


# ======================================================================= §10 gaps A1-A5
# Planted worlds, the genuine-failure minimum's boundaries, representations, the
# gap's branches and the study-side input-hash refusal - generated data only.

DECIDE = ("clean", "clean-sface")


def _planted(tmp_path_factory, name: str, *, separated: bool = False, **world):
    """A planted world (the lab's sizes and seed, one knob changed), fitted and run.

    Everything happens here, inside two patch contexts that are undone before this
    returns: the world's noise constants (separated only) and R0's two seams (the
    weights check and the model loader). No patch outlives the fixture, so the
    other tests of this module see exactly what they saw before.
    """
    import conftest_quality

    root = tmp_path_factory.mktemp(f"rq6-planted-{name}")
    with pytest.MonkeyPatch.context() as planted:
        if separated:  # every image of a person gets that person's identity vector
            planted.setattr(conftest_quality, "GOOD", 0.0)
            planted.setattr(conftest_quality, "BAD", 0.0)
        w = make_quality_world(root, train=80, val=40, punches=10, seed=5, **world)
    with pytest.MonkeyPatch.context() as seams:
        build_quality_lists(root, w)
        _features(root, w)
        build_train_stores(root, w, TCFG, seams)
        fitted = rq6.fit(root, replicates=REPS, require_input_hashes=False, config=SMALL)
        _, metrics = rq6.run(
            root,
            replicates=REPS,
            require_appendix=False,
            require_input_hashes=False,
            reference=_reference(root),
            config=SMALL,
        )
    return {"root": root, "fitted": fitted, "metrics": metrics}


@pytest.fixture(scope="module")
def no_signal(tmp_path_factory):
    # hard punches at random, independent of the dark (flagged) ones: quality is no cue
    return _planted(tmp_path_factory, "no-signal", p_hard=0.0, base=0.3)


@pytest.fixture(scope="module")
def miscalibrated(tmp_path_factory):
    # validation holds far more hard punches than training: Q no longer fits
    return _planted(tmp_path_factory, "miscalibrated", val_base=0.5)


@pytest.fixture(scope="module")
def separated(tmp_path_factory):
    return _planted(tmp_path_factory, "separated", separated=True)


# --------------------------------------------------------------------- A1 planted worlds


def test_a1_a_planted_quality_effect_gives_h6a_supported_through_run(lab):
    """The lab world plants quality-dependent failures (dark punches are the hard
    ones). §10 asks for H6a here; H6b and the overall verdict are not asserted."""
    m = lab["metrics"]
    for v in DECIDE:
        r = m["results"][v]["sface@scrfd"]
        assert r["genuine_failure_minimum"]["P1"]["met"] and not r["flags"]
        assert r["H6a"]["verdict"] == common.SUPPORTED
        assert r["H6a"]["D"]["ci95"]["high"] < 0  # the whole interval of D is below 0
    assert m["verdict"]["by_list"].keys() >= set(DECIDE)


def test_a1_no_signal_is_never_supported_through_run(no_signal):
    """Quality is no cue: H6a is not supported or inconclusive, decided by its own
    interval (the genuine-failure minimum is met, nothing is flagged)."""
    m = no_signal["metrics"]
    for v in DECIDE:
        r = m["results"][v]["sface@scrfd"]
        assert r["genuine_failure_minimum"]["P1"]["met"] and not r["flags"]
        assert r["H6a"]["verdict"] in (common.NOT_SUPPORTED, common.INCONCLUSIVE)
        assert "reason" not in r["H6a"]  # not the gate, not a refusal
        assert r["H6a"]["D"]["ci95"]["high"] >= 0  # never entirely below 0
    assert m["verdict"]["verdict"] != common.SUPPORTED


def test_a1_miscalibration_makes_h6b_not_supported_through_run(miscalibrated):
    m = miscalibrated["metrics"]
    for v in DECIDE:
        h6b = m["results"][v]["sface@scrfd"]["H6b"]
        assert h6b["delta"] is not None
        assert h6b["verdict"] == common.NOT_SUPPORTED
        assert h6b[f"cllr_cal@{rq6._key(1e-4)}"]["ci95"]["low"] > h6b["delta"]
    assert m["verdict"]["verdict"] == common.NOT_SUPPORTED


def test_a1_separated_data_is_refused_and_inconclusive_through_run(separated):
    for key, model in separated["fitted"]["models"].items():
        assert model["final"] == "refused", key
        assert all(d is None for d in model["delta"].values()), key
    m = separated["metrics"]
    for v in DECIDE:
        r = m["results"][v]["sface@scrfd"]
        assert "F1_final refused" in r["flags"]
        assert r["H6a"]["verdict"] == common.INCONCLUSIVE
        assert "F1_final refused" in r["H6a"]["reason"]
        assert r["H6b"]["verdict"] == common.INCONCLUSIVE
    assert m["verdict"]["verdict"] == common.INCONCLUSIVE


# --------------------------------------------------------------------- evaluate_list helpers


def _list_inputs(lab, variant: str = "clean", pipe: str = "sface@scrfd"):
    root = lab["root"]
    plan = plan_rq6.load()
    tables, _ = common.load_list(root, "val", variant, require_final=True)
    st = common.open_stores(root, [pipe])[pipe]
    payload = rq6.load_model(root, pipe, variant, plan, None)
    feats, _ = qf.load(root, "val")
    xmap = fd.complete_features(feats, rq6.feature_names())
    return plan, tables, st, payload, xmap


def _evaluate(lab, **config):
    """evaluate_list on the lab's clean list; ``config`` overrides SMALL (a key set
    to None falls back to the plan's own value)."""
    plan, tables, st, payload, xmap = _list_inputs(lab)
    merged = {k: v for k, v in {**SMALL, **config}.items() if v is not None}
    cfg = rq6.Config.from_plan(plan, **merged)
    return rq6.evaluate_list(tables, st, payload, xmap, cfg, replicates=REPS, seed=7)


# --------------------------------------------------------------------- A2 failure minimum


@pytest.fixture(scope="module")
def val_inputs(lab):
    """evaluate_list's inputs on the lab's clean list, built once per pipeline:
    ``{pipeline: (tables, st, payload, xmap)}``."""
    root = lab["root"]
    tables, _ = common.load_list(root, "val", "clean", require_final=True)
    stores = common.open_stores(root, PIPES)
    xmap = fd.complete_features(qf.load(root, "val")[0], rq6.feature_names())
    plan = plan_rq6.load()
    return {
        p: (tables, stores[p], rq6.load_model(root, p, "clean", plan, None), xmap) for p in PIPES
    }


def _minimum_cfg() -> rq6.Config:
    """SMALL without its two minimum keys: the plan's own 20 and 10 apply."""
    keep = {k: v for k, v in SMALL.items() if k not in ("min_failures", "min_failing_people")}
    return rq6.Config.from_plan(plan_rq6.load(), **keep)


@pytest.fixture(scope="module")
def h6b_at_real_counts(val_inputs):
    r = rq6.evaluate_list(*val_inputs["sface@scrfd"], _minimum_cfg(), replicates=REPS, seed=7)
    return rq6._clean(r["H6b"])


MINIMUM_NOT_MET = rq6.NOT_APPLICABLE + ": genuine-failure minimum not met"


@pytest.mark.parametrize(
    "p1, p2",
    [
        ((19, 10), (20, 10)),
        ((20, 9), (20, 10)),
        ((20, 10), (20, 10)),
        ((20, 10), (19, 10)),
        ((20, 10), (20, 9)),
    ],
    ids=["p1-19-failures", "p1-9-people", "both-met", "p2-19-failures", "p2-9-people"],
)
def test_failure_minimum_boundaries_and_p1_p2_separation(
    val_inputs, h6b_at_real_counts, monkeypatch, p1, p2
):
    """Only the counts are scripted (P1 first, then P2); the rule, H6a and the gap
    are the real code."""
    cfg = _minimum_cfg()
    assert (cfg.min_failures, cfg.min_failing_people) == (20, 10)
    script, calls = [p1, p2], []

    def scripted(*args):
        calls.append(args)
        return script.pop(0)

    monkeypatch.setattr(fd, "failures", scripted)
    r = rq6.evaluate_list(*val_inputs["sface@scrfd"], cfg, replicates=REPS, seed=7)
    assert len(calls) == 2 and not script
    assert r["flags"] == []  # otherwise the flags, not the minimum, would decide H6a
    u7, h6a, gap = r["genuine_failure_minimum"], r["H6a"], r["gap"]
    for name, (n, k) in (("P1", p1), ("P2", p2)):
        assert u7[name]["failures"] == n
        assert u7[name]["failing_people"] == (k if k >= 10 else "<10")
        assert u7[name]["met"] is (n >= 20 and k >= 10), name
    if u7["P1"]["met"]:  # H6a never reads the P2 count
        assert "reason" not in h6a
        assert h6a["verdict"] == rq6._below_zero(h6a["D"])
    else:
        assert h6a["verdict"] == common.INCONCLUSIVE
        assert h6a["reason"] == "genuine-failure minimum not met"
    if u7["P1"]["met"] and u7["P2"]["met"]:
        assert gap.get("status") != MINIMUM_NOT_MET
    else:  # the gap needs each count on its own
        assert gap["applicable"] is False and gap["status"] == MINIMUM_NOT_MET
        assert "L" not in gap and "R_descriptive" not in gap
    assert rq6._clean(r["H6b"]) == h6b_at_real_counts  # H6b is exempt


def test_failure_minimum_is_counted_on_b0_scores(val_inputs, monkeypatch):
    tables, st, payload, xmap = val_inputs["sface@scrfd"]
    cfg = rq6.Config.from_plan(plan_rq6.load(), **SMALL)
    real, calls = fd.failures, []

    def spy(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(fd, "failures", spy)
    r = rq6.evaluate_list(tables, st, payload, xmap, cfg, replicates=REPS, seed=7)
    monkeypatch.undo()
    # B0 rebuilt here: plain cosines on M, before any fitted model is applied.
    _, _, m, tm = fd.population_m(tables, xmap)
    p1 = fd.P1(tm["P1"], st, m, xmap)
    it = p1.internal(np.ones(p1.n, bool))
    p2 = fd.P2(tm["P2"], st, m, xmap)
    expected = {
        "P1": (it.gen_s, p1.group[it.gen_rows], it.imp_s),
        "P2": (p2.gen_s, p2.gen_group, p2.imp_s),
    }
    assert len(calls) == len(expected)
    for (name, arrays), (*seen, fmr) in zip(expected.items(), calls, strict=True):
        for a, b in zip(arrays, seen, strict=True):
            assert np.array_equal(a, b), name
        assert fmr == cfg.fmr, name
        n, k = real(*arrays, cfg.fmr)
        assert n > 0, name  # not vacuous
        u7 = r["genuine_failure_minimum"][name]
        assert (u7["failures"], u7["failing_people"]) == (n, common.people(k)), name
    # Without a fitted F1 the counts are the same: they never depend on it.
    refused = copy.deepcopy(payload)
    refused["final"]["status"] = "refused"
    r2 = rq6.evaluate_list(tables, st, refused, xmap, cfg, replicates=REPS, seed=7)
    assert "F1_final refused" in r2["flags"] and "F1_final refused" not in r["flags"]
    assert r2["genuine_failure_minimum"] == r["genuine_failure_minimum"]


# --------------------------------------------------------------------- A3 representations


def test_a3_float32_merges_are_counted_and_the_calibration_path_is_never_cast(lab, monkeypatch):
    seen: list[tuple[str, np.dtype]] = []
    floors: list[np.ndarray] = []
    init, cllr, llr = cal.CllrMin.__init__, cal.cllr, cal.PavMap.llr

    def spy_init(self, scores, is_gen):
        arr = np.asarray(scores)
        seen.append(("CllrMin", arr.dtype))
        floors.append(arr.copy())
        init(self, scores, is_gen)

    def spy_cllr(scores, is_gen, weights=None):
        seen.append(("cllr", np.asarray(scores).dtype))
        return cllr(scores, is_gen, weights)

    def spy_llr(self, scores, eps):
        seen.append(("PavMap.llr", np.asarray(scores).dtype))
        return llr(self, scores, eps)

    monkeypatch.setattr(cal.CllrMin, "__init__", spy_init)
    monkeypatch.setattr(cal, "cllr", spy_cllr)
    monkeypatch.setattr(cal.PavMap, "llr", spy_llr)
    r = _evaluate(lab)
    assert {name for name, _ in seen} == {"CllrMin", "cllr", "PavMap.llr"}
    assert all(dtype == np.float64 for _, dtype in seen), sorted(set(seen))
    z = floors[0]  # the first floor is H6b's, on the F1 scores of P1
    merges = len(np.unique(z)) - len(np.unique(z.astype(np.float32)))
    assert r["float32_merges"] == merges
    assert merges > 0  # the planted world does merge, so the count is not vacuous
    # the calibration path keeps the scores float32 would merge apart
    kept = cal.CllrMin.__new__(cal.CllrMin)
    init(kept, z, np.r_[np.ones(len(z) // 2, bool), np.zeros(len(z) - len(z) // 2, bool)])
    assert kept.n_groups == len(np.unique(z)) > len(np.unique(z.astype(np.float32)))


def test_a3_scores_closer_than_float32_stay_distinct_in_calibration():
    s = np.array([0.5, 0.5 + 1e-10, 0.75, 0.75 + 1e-10])
    y = np.array([False, True, False, True])  # inside each pair the genuine score is higher
    assert len(np.unique(s.astype(np.float32))) == 2  # float32 would merge each pair
    assert cal.CllrMin(s, y).n_groups == 4
    assert cal.CllrMin(s, y).value() < cal.CllrMin(s.astype(np.float32), y).value()
    q = cal.PavMap.fit(s, y)
    assert q.starts.dtype == np.float64 and q.llr(s, 1e-4).dtype == np.float64


SHIFT = 2.0**16  # float32 resolves only 2**-7 there, float64 about 1.5e-11


def _float32_exact(a: np.ndarray) -> bool:
    return bool(np.array_equal(a, a.astype(np.float32).astype(np.float64)))


def _lost_to_float32(a: np.ndarray) -> int:
    return len(np.unique(a)) - len(np.unique(a.astype(np.float32)))


def _must_merge(a: np.ndarray) -> bool:
    """More distinct values than float32 has between min and max (near SHIFT)."""
    return len(np.unique(a)) > (a.max() - a.min()) * 2**7 + 1


def _record_cllr_min(monkeypatch) -> list[tuple[np.ndarray, np.ndarray]]:
    """Every (scores, labels) handed to cal.CllrMin, as the caller passed them."""
    seen: list[tuple[np.ndarray, np.ndarray]] = []

    class Recording(cal.CllrMin):
        def __init__(self, scores, is_gen):
            seen.append((np.asarray(scores), np.asarray(is_gen)))  # before any cast inside
            super().__init__(scores, is_gen)

    monkeypatch.setattr(cal, "CllrMin", Recording)
    return seen


@pytest.mark.parametrize("pipe", PIPES)
def test_float32_merges_are_counted_and_the_calibration_path_is_never_cast(
    lab, val_inputs, monkeypatch, pipe
):
    tables, st, payload, xmap = val_inputs[pipe]
    baseline = lab["metrics"]["results"]["clean"][pipe]["H6b"]["cllr_min"]
    assert baseline is not None  # Q was fitted, so the calibration path runs
    # The same fitted models with both intercepts moved to 2**16: the order of the
    # scores is unchanged, and float32 can no longer hold them all apart.
    shifted = copy.deepcopy(payload)
    shifted["final"]["f1"]["b0"] += SHIFT
    shifted["final"]["c1"]["a"] += SHIFT
    original = cal.CllrMin
    seen = _record_cllr_min(monkeypatch)
    cfg = rq6.Config.from_plan(plan_rq6.load(), **SMALL)
    r = rq6.evaluate_list(tables, st, shifted, xmap, cfg, replicates=REPS, seed=7)
    monkeypatch.undo()
    # the floors of F1 on P1, F1 on P2, C1 on P1 and C1 on P2 (A139), in that order
    assert len(seen) == 4
    (z, y), _, (s_all, _), _ = seen

    # float32 merges counted: the F1 scores the verification cast makes equal
    assert _must_merge(z)
    assert r["float32_merges"] == _lost_to_float32(z) > 0

    # calibration path never cast: float64 in, finer than float32, ties only when equal
    assert all(scores.dtype == np.float64 for scores, _ in seen)
    assert not _float32_exact(z)
    assert original(z.astype(np.float32), y).n_groups < original(z, y).n_groups
    assert r["H6b"]["cllr_min"] == pytest.approx(baseline, abs=1e-6)

    # the cosines enter as float32 promoted exactly; C1's scores lose to the cast too
    assert _float32_exact(s_all)
    c1_llr = fm.C1.from_dict(shifted["final"]["c1"]).llr(s_all)
    assert _must_merge(c1_llr)
    lost = r["descriptive"]["c1_invariance"]["distinct_scores_lost_to_float32"]
    assert lost == _lost_to_float32(c1_llr) > 0


def test_training_calibration_path_is_float64_and_never_cast(iso_p1, monkeypatch):
    p1, keep, _ = iso_p1
    fits: list[np.ndarray] = []
    fit = cal.PavMap.fit

    def recording_fit(cls, scores, is_gen):
        fits.append(np.asarray(scores))
        return fit(scores, is_gen)

    monkeypatch.setattr(cal.PavMap, "fit", classmethod(recording_fit))
    seen = _record_cllr_min(monkeypatch)
    out = rq6.Trainer(p1, keep, ISO_CFG).train()
    floors = [scores for scores, _ in seen]
    with_q_k = [k for k, o in out["outer"].items() if "q_k_blocks" in o]
    c1_losses = out["calibration"]["c1_loss_k"]
    assert with_q_k and c1_losses and out["calibration"]["status"] == "fitted"  # not vacuous

    assert all(a.dtype == np.float64 for a in fits + floors)
    # Q_k of every fold, then Q: fitted on F1 scores that float32 could not hold
    assert len(fits) == len(with_q_k) + 1
    assert not any(_float32_exact(a) for a in fits)
    # the floors: F1's held-out scores (never cast) and C1's cosines (float32, promoted)
    assert sum(not _float32_exact(a) for a in floors) == len(with_q_k)
    assert sum(_float32_exact(a) for a in floors) == len(c1_losses)


# --------------------------------------------------------------------- A4 gap


ARCFACE = "arcface_r50@scrfd"  # the pipeline phase10_inputs reads


def _fake_rates(*pairs):
    """Stands in for common.rate: ``(point, replicates)`` pairs handed out in
    evaluate_list's call order - B0 on P1, B0 on P2, F1 on P1, F1 on P2. Later
    calls (the descriptive comparison-level D, A139) get the real rate and are not
    counted."""
    queue = [(point, np.asarray(reps, np.float64)) for point, reps in pairs]
    assert all(reps.shape == (REPS,) for _, reps in queue)
    real = common.rate

    def fake(*args):
        if not queue:
            return real(*args)
        fake.calls += 1
        return queue.pop(0)

    fake.calls = 0
    return fake


def _flat(point: float):
    return point, np.full(REPS, point)


def _spread(point: float, half_width: float):
    return point, point + np.linspace(-half_width, half_width, REPS)


def _gap_cfg() -> rq6.Config:
    """Both failure minimums always met: only the G_B0 interval decides the gap."""
    return rq6.Config.from_plan(
        plan_rq6.load(), **{**SMALL, "min_failures": 0, "min_failing_people": 0}
    )


@pytest.mark.parametrize(
    "f1_p1, l_point, r_point, condition_2",
    [(0.27, 0.05, 0.25, "met"), (0.17, -0.05, 0.75, "not established")],
    ids=["less_than_half", "more_than_half"],
)
def test_gap_interval_above_zero_computes_l_and_r(
    val_inputs, monkeypatch, f1_p1, l_point, r_point, condition_2
):
    """Only the four rates are scripted; the gap arithmetic is the real code."""
    point, reps = _spread(0.30, 0.01)
    reps[0] = np.nan  # an undefined replicate
    reps[1] = 0.10  # a replicate with G_B0 == 0: counted, gives no R
    b0_p1, b0_p2 = (point, reps), _flat(0.10)
    f1 = _spread(f1_p1, 0.005), _flat(0.12)
    fake = _fake_rates(b0_p1, b0_p2, *f1)
    monkeypatch.setattr(common, "rate", fake)
    r = rq6.evaluate_list(*val_inputs[ARCFACE], _gap_cfg(), replicates=REPS, seed=0)
    assert fake.calls == 4
    gap = r["gap"]
    assert gap["applicable"] is True and "status" not in gap
    assert gap["G_B0"]["value"] == pytest.approx(0.2) and gap["G_B0"]["ci95"]["low"] > 0
    g_b0, g_f1 = b0_p1[1] - b0_p2[1], f1[0][1] - f1[1][1]
    ci = bootstrap.interval(g_f1 - 0.5 * g_b0)
    assert gap["L"]["value"] == pytest.approx(l_point, abs=1e-6)
    assert gap["L"]["ci95"] == {
        "low": round(ci["low"], 6),
        "high": round(ci["high"], 6),
        "replicates": REPS - 1,
    }
    rd = gap["R_descriptive"]
    assert rd["value"] == pytest.approx(r_point, abs=1e-5)
    assert rd["replicates_without_R"] == 2 and rd["ci95"]["replicates"] == REPS - 2
    assert (gap["L"]["value"] > 0) == (rd["value"] < 0.5)  # L > 0 iff under half recovered
    assert gap["transfer_flag"] is True  # dP2 is +0.02 in every replicate
    plan = plan_rq6.load()
    results = {v: {ARCFACE: {"gap": gap}} for v in plan["rq6"]["lists"]["decide"]}
    p10 = rq6.phase10_inputs(plan, results)
    assert p10["model"] == ARCFACE
    assert (p10["condition_1"], p10["condition_2"]) == ("met", condition_2)


@pytest.mark.parametrize(
    "b0_p1, why",
    [(_spread(0.10, 0.05), ""), (_spread(0.02, 0.01), ": cross-quality matching is not harder")],
    ids=["includes_zero", "below_zero"],
)
def test_gap_interval_including_or_below_zero_is_not_applicable(
    val_inputs, monkeypatch, b0_p1, why
):
    fake = _fake_rates(b0_p1, _flat(0.10), _flat(0.10), _flat(0.10))
    monkeypatch.setattr(common, "rate", fake)
    r = rq6.evaluate_list(*val_inputs[ARCFACE], _gap_cfg(), replicates=REPS, seed=0)
    assert fake.calls == 4
    u7, gap = r["genuine_failure_minimum"], r["gap"]
    assert u7["P1"]["met"] and u7["P2"]["met"]  # so it is the interval that decides
    ci = gap["G_B0"]["ci95"]
    assert ci["high"] < 0 if why else ci["low"] < 0 < ci["high"]
    assert gap["applicable"] is False and gap["status"] == rq6.NOT_APPLICABLE + why
    assert "L" not in gap and "R_descriptive" not in gap
    assert {"G_B0", "G_F1", "dP1", "dP2"} <= set(gap)
    assert gap["transfer_flag"] is False  # dP2 is 0 in every replicate


def _gap_above_zero(monkeypatch):
    """Scripted rates whose G_B0 and G_F1 intervals both lie above 0."""
    rates = (_spread(0.30, 0.01), _flat(0.10), _spread(0.27, 0.005), _flat(0.12))
    monkeypatch.setattr(common, "rate", _fake_rates(*rates))


def _phase10(gap_row):
    plan = plan_rq6.load()
    return rq6.phase10_inputs(plan, {v: {ARCFACE: gap_row} for v in plan["rq6"]["lists"]["decide"]})


def test_gap_failure_minimum_unmet_on_p2_leaves_condition_1_not_established(
    val_inputs, monkeypatch
):
    """c15: genuine_failure_minimum.applies_to - G_F1 needs the P2 count too; 20
    failures from 9 people on P2 make it not estimable even with its interval above 0."""
    counts = iter([(20, 10), (20, 9)])  # gate order: P1, then P2
    monkeypatch.setattr(fd, "failures", lambda *a: next(counts))
    _gap_above_zero(monkeypatch)
    cfg = rq6.Config.from_plan(
        plan_rq6.load(), **{**SMALL, "min_failures": 20, "min_failing_people": 10}
    )
    r = rq6.evaluate_list(*val_inputs[ARCFACE], cfg, replicates=REPS, seed=0)
    u7, gap = r["genuine_failure_minimum"], r["gap"]
    assert u7["P1"]["met"] and not u7["P2"]["met"]
    assert gap["G_F1"]["ci95"]["low"] > 0 and {"dP1", "dP2"} <= set(gap)
    assert gap["estimable"] is False and "minimum not met (P2)" in gap["not_estimable"]
    assert gap["applicable"] is False and "L" not in gap
    p10 = _phase10({"gap": gap, "flags": r["flags"]})
    assert (p10["condition_1"], p10["condition_2"]) == ("not established", rq6.NOT_APPLICABLE)


def test_gap_on_a_list_missing_features_leaves_condition_1_not_established(val_inputs, monkeypatch):
    """c15: more than 1 % of acquired punches without features makes the list
    inconclusive, so its G_B0 and G_F1 are not estimable (populations.missing_features)."""
    tables, st, payload, xmap = val_inputs[ARCFACE]
    _, a_probes, _, _ = fd.population_m(tables, xmap)
    pos = st.positions()
    acquired = [i for i in a_probes if i in pos and i in xmap]
    drop = set(acquired[: max(2, len(acquired) // 20)])
    thin = {k: v for k, v in xmap.items() if k not in drop}
    _gap_above_zero(monkeypatch)
    r = rq6.evaluate_list(tables, st, payload, thin, _gap_cfg(), replicates=REPS, seed=0)
    gap = r["gap"]
    assert "more than 1 % of acquired punches lack features" in r["flags"]
    assert r["genuine_failure_minimum"]["P1"]["met"] and r["genuine_failure_minimum"]["P2"]["met"]
    assert gap["G_F1"]["ci95"]["low"] > 0 and gap["estimable"] is False
    assert gap["applicable"] is True and gap["L"]["ci95"]["low"] > 0
    p10 = _phase10({"gap": gap, "flags": r["flags"]})
    assert (p10["condition_1"], p10["condition_2"]) == ("not established", "not established")


def test_gap_estimable_on_every_decide_list_keeps_condition_1_met(val_inputs, monkeypatch):
    """c15 control: both minimums met and no flag - the conditions are decided as before."""
    _gap_above_zero(monkeypatch)
    r = rq6.evaluate_list(*val_inputs[ARCFACE], _gap_cfg(), replicates=REPS, seed=0)
    assert r["flags"] == [] and r["gap"]["estimable"] is True
    assert "not_estimable" not in r["gap"]
    p10 = _phase10({"gap": r["gap"], "flags": r["flags"]})
    assert (p10["condition_1"], p10["condition_2"]) == ("met", "met")


def test_phase10_flagged_list_is_not_established_whatever_its_g_f1_interval():
    """c15 at the condition check itself: an inconclusive list (flags) with its G_F1
    and L intervals above 0 and no 'estimable' key leaves both conditions open."""
    gap = {"G_F1": _e(0.02, 0.01, 0.05), "applicable": True, "L": _e(0.01, 0.005, 0.03)}
    p10 = _phase10({"gap": gap, "flags": ["more than 1 % of acquired punches lack features"]})
    assert (p10["condition_1"], p10["condition_2"]) == ("not established", "not established")


def test_report_gap_column_says_not_estimable_for_an_inconclusive_list():
    """c15: the report's gap column follows gap.estimable, not gap.applicable alone."""
    v = {"verdict": "x", "reason": "y", "pipeline": ARCFACE}
    row = {
        "people_M": 3,
        "H6a": {"verdict": "x"},
        "H6b": {"verdict": "x", "delta": None},
        "genuine_failure_minimum": {"P1": {"met": True}},
    }
    gaps = {"a": {"applicable": True, "estimable": False}, "b": {"applicable": True}}
    m = {
        "split": "val",
        "question": "q",
        "hypothesis": "h",
        "verdict": v,
        "secondary_verdict": v,
        "reproduction_gate": {"matched": [], "reference_run": "r"},
        "results": {k: {ARCFACE: {**row, "gap": g}} for k, g in gaps.items()},
        "phase10_inputs": {},
    }
    table = {
        ln.split("|")[1].strip(): ln
        for ln in rq6.render(m).splitlines()
        if ln[:3] in ("| a", "| b")
    }
    assert table["a"].rstrip(" |").endswith("not estimable")
    assert table["b"].rstrip(" |").endswith("yes")


# --------------------------------------------------------------------- A5 study-side input hashes


def test_a5_the_study_refuses_inputs_whose_hash_differs_from_the_plan(lab, monkeypatch):
    """require_input_hashes (the default, as the CLI runs it): the synthetic world's
    features and exclusion lists are not the plan's, so run() refuses before it loads
    a model or writes a run. It refuses on the first list with a problem; the clean
    list carries both pins (raw has no exclusion list)."""
    runs = lab["root"] / common.RUNS_DIR
    before = sorted(p.name for p in runs.iterdir())

    def no_model(*a, **k):
        raise AssertionError("a model was loaded before the input check")

    monkeypatch.setattr(rq6, "load_model", no_model)
    for lists, problems in (
        (None, ["features-val hash differs from the plan"]),  # raw first: features only
        (
            ["clean"],
            [
                "features-val hash differs from the plan",
                "clean exclusion list hash differs from the plan",
            ],
        ),
    ):
        with pytest.raises(common.StudyError) as e:
            rq6.run(
                lab["root"],
                lists=lists,
                replicates=REPS,
                require_appendix=False,
                reference=lab["reference"],
                config=SMALL,
            )
        assert str(e.value) == "refusing to run: " + "; ".join(problems)
    assert sorted(p.name for p in runs.iterdir()) == before


# ======================================================================= B2: misses (-inf)


class _HiddenStore:
    """A store with some images missing (R0 never embedded them: no crop). Only the
    lookup changes; nothing on disk does."""

    def __init__(self, st, hidden):
        self._st, self._hidden, self.vectors = st, set(hidden), st.vectors

    def positions(self) -> dict[str, int]:
        return {k: v for k, v in self._st.positions().items() if k not in self._hidden}


def _misses_of(tables, xmap):
    """Two misses in population M: the registration of its first person (not
    enrolled) and one probe of its second person (not acquired)."""
    _, _, m, tm = fd.population_m(tables, xmap)
    rows = tm["P1"].to_pylist()
    reg = next(r["image_id"] for r in rows if r["side"] == "reference" and r["pid"] == m[0])
    probe = next(r["image_id"] for r in rows if r["side"] == "probe" and r["pid"] == m[1])
    return {reg, probe}


def _recording_vds(monkeypatch) -> list:
    """Every VerificationData built (end to end or comparison level), as built."""
    built = []
    original = fd.VerificationData

    def recording(genuine, *args, **kwargs):
        built.append(np.asarray(genuine, np.float64))
        return original(genuine, *args, **kwargs)

    monkeypatch.setattr(fd, "VerificationData", recording)
    return built


def test_b2_misses_fail_end_to_end_and_stay_out_of_every_comparison_level_quantity(
    lab, monkeypatch
):
    plan, tables, st, payload, xmap = _list_inputs(lab)
    hidden = _HiddenStore(st, _misses_of(tables, xmap))
    _, _, m, tm = fd.population_m(tables, xmap)
    p1 = fd.P1(tm["P1"], hidden, m, xmap)
    it = p1.internal(np.ones(p1.n, bool))
    n_miss = int(np.isneginf(it.gen_s).sum())
    n_gen = len(it.gen_s)
    assert n_miss >= 2  # all of the first person's attempts, and the probe
    # the hidden probe is a punch, so it is a P2 photo too: its P2 pairs are misses
    p2 = fd.P2(tm["P2"], hidden, m, xmap)
    p2_miss, p2_gen = int(np.isneginf(p2.gen_s).sum()), len(p2.gen_s)
    assert p2_miss >= 1 and p2_gen not in (n_gen, n_gen - n_miss)
    built = _recording_vds(monkeypatch)
    floors = []
    init = cal.CllrMin.__init__

    def spy_init(self, scores, is_gen):
        floors.append((np.asarray(scores), np.asarray(is_gen)))
        init(self, scores, is_gen)

    monkeypatch.setattr(cal.CllrMin, "__init__", spy_init)
    cfg = rq6.Config.from_plan(plan, **SMALL)
    r = rq6.evaluate_list(tables, hidden, payload, xmap, cfg, replicates=REPS, seed=7)
    monkeypatch.undo()
    assert payload["final"]["status"] == "fitted" and not r["flags"]
    # end to end (B0, F1 and C1 on P1): exactly the misses are -inf, so they fail
    e2e = [g for g in built if len(g) == n_gen]
    assert len(e2e) == 3
    for g in e2e:
        assert int(np.isneginf(g).sum()) == n_miss and int(np.isfinite(g).sum()) == n_gen - n_miss
    # comparison level (descriptive B0, F1 and the C1 invariance cell): misses dropped
    comparison = [g for g in built if len(g) == n_gen - n_miss]
    assert len(comparison) == 3 and all(np.isfinite(g).all() for g in comparison)
    # end to end on P2 (B0 and F1 rates; C1 and B0 of the invariance cell, A139)
    p2_e2e = [g for g in built if len(g) == p2_gen]
    assert len(p2_e2e) == 4
    assert all(int(np.isneginf(g).sum()) == p2_miss for g in p2_e2e)
    # comparison level on P2 (C1 and B0 of the invariance cell, A139): misses dropped
    assert p2_gen - p2_miss not in (n_gen, n_gen - n_miss, p2_gen)
    p2_comparison = [g for g in built if len(g) == p2_gen - p2_miss]
    assert len(p2_comparison) == 2 and all(np.isfinite(g).all() for g in p2_comparison)
    # nothing unaccounted
    assert len(built) == len(e2e) + len(comparison) + len(p2_e2e) + len(p2_comparison)
    # H6b and the C1 comparison: finite scores, genuine rows without the misses
    assert len(floors) == 4  # F1 on P1, F1 on P2, C1 on P1, C1 on P2
    h6b_z, h6b_y = floors[0]
    assert np.isfinite(h6b_z).all() and int(h6b_y.sum()) == n_gen - n_miss
    c1_s, c1_y = floors[2]
    assert np.isfinite(c1_s).all() and int(c1_y.sum()) == n_gen - n_miss
    for k in (1, 3):  # P2 floors (F1 transfer, C1): finite, without the P2 misses
        z2, y2 = floors[k]
        assert np.isfinite(z2).all() and int(y2.sum()) == p2_gen - p2_miss
    assert r["validation_quantiles"] and all(np.isfinite(q) for q in r["validation_quantiles"])
    # the end-to-end FNMR of B0 counts every miss as a failure
    assert r["H6a"]["fnmr_B0"]["value"] >= n_miss / n_gen - 1e-6


@pytest.fixture(scope="module")
def iso_missing(tmp_path_factory):
    """The isolation world's training P1 with two misses in it (one person not
    enrolled, one probe not acquired), for the training side."""
    root = tmp_path_factory.mktemp("rq6-isolation-missing")
    world = make_quality_world(root, train=60, val=8, test=2, punches=8, seed=5, base=0.08)
    build_quality_lists(root, world)
    qf.write(
        root,
        "train",
        qf.compute(
            root,
            world["catalog"],
            world["research"],
            world["splits"],
            qf.read_detections(root),
            "train",
        ),
    )
    xmap = fd.complete_features(qf.load(root, "train")[0], rq6.feature_names())
    tables, _ = common.load_list(root, "train", "raw", require_final=False)
    st = common.open_stores(root, ["sface@scrfd"])["sface@scrfd"]
    hidden = _HiddenStore(st, _misses_of(tables, xmap))
    pids, t = fd.population_f(tables["P1"], xmap)
    p1 = fd.P1(t, hidden, pids, xmap)
    keep = thinning.keep_matrix(p1.acq_image, p1.col_pid)
    return {
        "p1": p1,
        "keep": keep,
        "tables": tables,
        "store": hidden,
        "full_store": st,
        "xmap": xmap,
    }


def test_b2_training_fits_and_calibrates_on_comparisons_only(iso_missing, monkeypatch):
    p1, keep = iso_missing["p1"], iso_missing["keep"]
    it = p1.internal(np.ones(p1.n, bool))
    n_miss = int(np.isneginf(it.gen_s).sum())
    assert n_miss >= 2
    tr = rq6.Trainer(p1, keep, ISO_CFG)
    rows = tr.rows(rq6.FOLDS)  # a not-acquired probe once gave index -1 here
    assert np.isfinite(rows["s"]).all() and (rows["probe"] >= 0).all()
    assert int(rows["y"].sum()) == len(it.gen_s) - n_miss
    seen = []
    fit, init = cal.PavMap.fit, cal.CllrMin.__init__

    def spy_fit(cls, scores, is_gen):
        seen.append(np.asarray(scores))
        return fit(scores, is_gen)

    def spy_init(self, scores, is_gen):
        seen.append(np.asarray(scores))
        init(self, scores, is_gen)

    monkeypatch.setattr(cal.PavMap, "fit", classmethod(spy_fit))
    monkeypatch.setattr(cal.CllrMin, "__init__", spy_init)
    out = tr.train()
    monkeypatch.undo()
    assert out["final"]["status"] == "fitted"
    assert out["calibration"]["status"] == "fitted" and seen  # not vacuous
    assert all(np.isfinite(a).all() for a in seen)  # Q_k, Q, Cllr_min: never a miss
    for o in out["outer"].values():
        if o.get("oof_quantiles"):
            assert all(np.isfinite(q) for q in o["oof_quantiles"])


def test_b2_the_precision_comparison_counts_leave_out_the_misses(iso_missing):
    """End to end, every miss is a failure; at comparison level it is no comparison."""
    tables, st, xmap = iso_missing["tables"], iso_missing["store"], iso_missing["xmap"]
    _, _, m, tm = fd.population_m(tables, xmap)
    it = fd.P1(tm["P1"], st, m, xmap).internal(np.ones(len(m), bool))
    n_miss = int(np.isneginf(it.gen_s).sum())
    cfg = rq6.Config.from_plan(plan_rq6.load(), **SMALL)
    out = rq6.precision(tables, st, xmap, {}, cfg, replicates=REPS, seed=7)
    c = out["counts"]
    assert n_miss >= 2
    assert c["P1_end_to_end"]["failures"] - c["P1_comparison"]["failures"] == n_miss
    # P2: the hidden probe is a punch, so its P2 pairs are misses too - each one an
    # end-to-end failure and no comparison, so the two counts differ by exactly them
    p2_miss = int(np.isneginf(fd.P2(tm["P2"], st, m, xmap).gen_s).sum())
    assert p2_miss >= 1
    p2_e2e, p2_comp = c["P2_end_to_end"]["failures"], c["P2_comparison"]["failures"]
    assert p2_e2e - p2_comp == p2_miss


# ======================================================================= B1: refusal reasons


def _refusing(reason: str, kind: str):
    def refuse(*args, **kwargs):
        raise fm.Refused(reason, kind)

    return refuse


def _assert_refused_as(out, reason: str, kind: str) -> None:
    assert out["final"] == {"status": "refused", "reason": reason, "kind": kind}
    refused = [o for o in out["outer"].values() if o["status"] == "refused"]
    assert refused, out["outer"]
    assert all((o["reason"], o["kind"]) == (reason, kind) for o in refused)
    assert all((e["reason"], e["kind"]) == (reason, kind) for e in out["refusals"])
    assert out["calibration"]["status"] == "Q not estimable"


@pytest.mark.parametrize(
    "reason, kind",
    [
        ("separation", fm.DEGENERACY),
        ("only one class", fm.DEGENERACY),
        ("constant score", fm.DEGENERACY),
        ("non-positive C1 slope", fm.NUMERICAL),
    ],
)
def test_b1_a_c1_refusal_keeps_its_reason_and_kind(iso_p1, monkeypatch, reason, kind):
    """plan_rq6.yaml: a refused C1 refuses F1 on the same S with the same reason."""
    p1, keep, _ = iso_p1
    monkeypatch.setattr(rq6.fm, "fit_c1", _refusing(reason, kind))
    _assert_refused_as(rq6.Trainer(p1, keep, ISO_CFG).train(), reason, kind)


def test_b1_a_standardiser_degeneracy_keeps_its_reason_and_kind(iso_p1, monkeypatch):
    p1, keep, _ = iso_p1
    monkeypatch.setattr(rq6.fm, "standardiser", _refusing("no usable feature", fm.DEGENERACY))
    _assert_refused_as(rq6.Trainer(p1, keep, ISO_CFG).train(), "no usable feature", fm.DEGENERACY)


def test_b1_a_numerical_f1_failure_is_still_reported_as_numerical(iso_p1, monkeypatch):
    """C1 fits; F1 fails for every lambda: the generic numerical refusal stands."""
    p1, keep, _ = iso_p1
    monkeypatch.setattr(rq6.fm, "fit_f1", _refusing("iteration cap", fm.NUMERICAL))
    out = rq6.Trainer(p1, keep, ISO_CFG).train()
    _assert_refused_as(out, "no lambda could be fitted on every usable fold", fm.NUMERICAL)


def test_b1_separated_data_records_separation_in_the_frozen_models(separated):
    """End to end, no patch: the real prechecks refuse C1 for separation."""
    for p in PIPES:
        for v in ("raw", "clean", "clean-sface"):
            payload = json.loads(rq6.model_path(separated["root"], p, v).read_text())
            assert payload["final"]["status"] == "refused"
            assert (payload["final"]["reason"], payload["final"]["kind"]) == (
                "separation",
                fm.DEGENERACY,
            ), (p, v)
            for o in payload["outer"].values():
                if o["status"] == "refused":
                    assert (o["reason"], o["kind"]) == ("separation", fm.DEGENERACY), (p, v)


# ======================================================================= B2 end to end (on disk)


def _strict_json(text: str):
    """JSON that holds no NaN or Infinity (Python's json would accept them)."""

    def refuse(constant):
        raise AssertionError(f"non-finite JSON constant {constant}")

    return json.loads(text, parse_constant=refuse)


def _drop_from_shared_store(root, pipeline: str, gone: set[str]) -> None:
    """The validation (research-scope) store as written without ``gone``: those
    images then have no vector, as for a crop that was never embedded."""
    model, crops = pipeline.split("@")
    directory = store.store_dir(root, model, crops)
    st = store.open_store(directory)
    rows = st.index.to_pylist()
    keep = [k for k, r in enumerate(rows) if r["image_id"] not in gone]
    assert len(keep) == len(rows) - len(gone)
    meta = {k: st.meta[k] for k in ("model", "model_sha256", "crops", "scope")}
    fresh = directory.with_name(directory.name + "-fresh")
    store.write(
        fresh,
        pa.Table.from_pylist([rows[k] for k in keep], schema=store.INDEX_SCHEMA),
        np.asarray(st.vectors)[keep],
        meta,
    )
    shutil.rmtree(directory)
    fresh.rename(directory)


@pytest.fixture(scope="module")
def missing_on_disk(lab, tmp_path_factory):
    """A copy of the lab whose stores lack, on disk:
    * training (R0) stores: one registration, recorded by R0 as 'no crop' (H1);
    * validation stores: one registration and one punch of population M.
    Then fit() writes the models, which run() reloads and evaluates."""
    root = tmp_path_factory.mktemp("rq6-missing-on-disk") / "lab"
    shutil.copytree(lab["root"], root)
    shutil.rmtree(root / rq6.FUSION_DIR)  # refit from the changed stores
    gone_train = _one_registration(root)
    for pipeline in TCFG["pipelines"]:
        _rewrite_store(
            _store_dir(root, pipeline),
            drop=lambda r: r["image_id"] == gone_train,
            skipped={"no_crop": {"registration": 1}},
        )
    tables, _ = common.load_list(root, "val", "clean", require_final=True)
    xmap = fd.complete_features(qf.load(root, "val")[0], rq6.feature_names())
    gone_val = _misses_of(tables, xmap)
    for pipeline in PIPES:
        _drop_from_shared_store(root, pipeline, gone_val)
    fitted = rq6.fit(root, replicates=REPS, require_input_hashes=False, config=SMALL)
    name, metrics = rq6.run(
        root,
        replicates=REPS,
        require_appendix=False,
        require_input_hashes=False,
        reference=_reference(root),
        config=SMALL,
    )
    return {"root": root, "fitted": fitted, "name": name, "metrics": metrics}


def test_b2_on_disk_models_are_valid_json_hash_and_reload(missing_on_disk):
    root = missing_on_disk["root"]
    plan = plan_rq6.load()
    for p in PIPES:
        for v in ("raw", "clean", "clean-sface"):
            payload = _strict_json(rq6.model_path(root, p, v).read_text())
            assert payload["sha256"] == rq6.qm.canonical_hash(payload)
            assert payload["final"]["status"] == "fitted", (p, v)
            assert rq6.load_model(root, p, v, plan, None)["sha256"] == payload["sha256"]
    _strict_json((root / rq6.FUSION_DIR / rq6.PROPOSAL_FILE).read_text())


def test_b2_on_disk_training_fits_on_comparisons_and_counts_misses_end_to_end(missing_on_disk):
    """Each model's precision counts, recomputed here from the on-disk stores: the
    unenrolled person's attempts fail end to end and are no comparison."""
    root = missing_on_disk["root"]
    feats = qf.load(root, "train")[0]
    xmap = fd.complete_features(feats, rq6.feature_names())
    lists = rq6.training_lists(root, TCFG, ["raw", "clean", "clean-sface"], require_pins=False)
    seen_miss = 0
    for p in PIPES:
        st = store.open_store(_store_dir(root, p))
        for v, entry in lists.items():
            _, _, m, tm = fd.population_m(entry, xmap)
            it = fd.P1(tm["P1"], st, m, xmap).internal(np.ones(len(m), bool))
            n_miss = int(np.isneginf(it.gen_s).sum())
            seen_miss += n_miss
            counts = _strict_json(rq6.model_path(root, p, v).read_text())["precision"]["counts"]
            e2e, comp = counts["P1_end_to_end"]["failures"], counts["P1_comparison"]["failures"]
            assert e2e - comp == n_miss, (p, v)
    assert seen_miss > 0  # the dropped registration's person is in the training lists


def test_b2_on_disk_run_counts_misses_end_to_end_and_never_at_comparison_level(
    lab, missing_on_disk
):
    """run() on the on-disk world, checked against an independent recomputation:
    B0 end to end counts the misses as failures; comparison level and H6b's
    Cllr_min use only the acquired, enrolled comparisons."""
    root, m = missing_on_disk["root"], missing_on_disk["metrics"]
    xmap = fd.complete_features(qf.load(root, "val")[0], rq6.feature_names())
    tables, _ = common.load_list(root, "val", "clean", require_final=True)
    fmr, key = SMALL["fmr"], common.fnmr_key(SMALL["fmr"])
    for p in PIPES:
        st = common.open_stores(root, [p])[p]
        _, _, people, tm = fd.population_m(tables, xmap)
        p1 = fd.P1(tm["P1"], st, people, xmap)
        it = p1.internal(np.ones(p1.n, bool))
        miss = np.isneginf(it.gen_s)
        fin = ~miss
        assert miss.sum() >= 2 and np.isfinite(it.gen_s[fin]).all(), p
        groups = p1.group[it.gen_rows]
        imp_groups = [p1.acq_group[it.imp_r], p1.col_group[it.imp_c]]
        r = m["results"]["clean"][p]
        # the genuine-failure minimum, end to end on B0: misses are failures
        n_all, _ = fd.failures(it.gen_s, groups, it.imp_s, fmr)
        n_comp, _ = fd.failures(it.gen_s[fin], groups[fin], it.imp_s, fmr)
        assert r["genuine_failure_minimum"]["P1"]["failures"] == n_all == n_comp + int(miss.sum())
        # B0 end to end (H6a) against B0 at comparison level (descriptive)
        e2e = fd.VerificationData(it.gen_s, groups, it.imp_s, imp_groups, p1.n)
        comparison = fd.VerificationData(it.gen_s[fin], groups[fin], it.imp_s, imp_groups, p1.n)
        assert r["H6a"]["fnmr_B0"]["value"] == round(e2e.summary((fmr,))[key], 6)
        assert r["descriptive"]["comparison_level_P1"]["B0"] == round(
            comparison.summary((fmr,))[key], 6
        )
        assert r["H6a"]["fnmr_B0"]["value"] > r["descriptive"]["comparison_level_P1"]["B0"]
        # H6b's floor: Cllr_min on the F1 scores of the comparisons only
        payload = rq6.load_model(root, p, "clean", plan_rq6.load(), None)
        f1 = fm.F1.from_dict(payload["final"]["f1"])
        off, eta = f1.parts(p1.x)
        gp = p1.acq_pos[it.gen_rows[fin]]
        gen_z = off[gp] + np.exp(eta[gp]) * it.gen_s[fin]
        imp_z = off[it.imp_r] + np.exp(eta[it.imp_r]) * it.imp_s.astype(np.float64)
        y = np.r_[np.ones(len(gen_z), bool), np.zeros(len(imp_z), bool)]
        floor = cal.CllrMin(np.r_[gen_z, imp_z], y).value()
        assert r["H6b"]["cllr_min"] == pytest.approx(round(floor, 6), abs=1e-6), p
    run_dir = root / common.RUNS_DIR / missing_on_disk["name"]
    _strict_json((run_dir / "metrics.json").read_text())
    body = (run_dir / "metrics.json").read_bytes()
    assert export.check_file(run_dir / "metrics.json", body, _ids(lab["world"])) == []


# ======================================================================= all-miss folds: Q guard

# Every held-out fold estimable, as the plan's 10,000-impostor rule guarantees on
# real data (the isolation world's folds are small, so a wider FMR stands in).
ESTIMABLE_CFG = rq6.Config(
    fmr=0.1,
    lambdas=ISO_CFG.lambdas,
    epsilon=ISO_CFG.epsilon,
    min_fold_impostors=ISO_CFG.min_fold_impostors,
)


@pytest.fixture(scope="module")
def all_miss_folds(iso_missing):
    return _all_miss_in(iso_missing, (0, 1, 2))


def _all_miss_in(iso_missing, folds: tuple[int, ...]):
    """Valid inputs only. In ``folds``, every other person has no registration crop
    (not enrolled; their punches are probes) and the rest have punches without
    features (dropped from population F: enrolled, no probe). Those folds keep
    their impostor comparisons, so they stay usable, but each genuine attempt in
    them is a miss."""
    tables, xmap, st = iso_missing["tables"], iso_missing["xmap"], iso_missing["full_store"]
    rows = tables["P1"].to_pylist()
    people = sorted({r["pid"] for r in rows if thinning.fold_of(r["pid"]) in folds})
    unenrolled, probeless = set(people[0::2]), set(people[1::2])
    regs = {r["image_id"] for r in rows if r["side"] == "reference" and r["pid"] in unenrolled}
    no_features = {r["image_id"] for r in rows if r["side"] == "probe" and r["pid"] in probeless}
    x2 = {k: v for k, v in xmap.items() if k not in no_features}
    pids, t = fd.population_f(tables["P1"], x2)
    p1 = fd.P1(t, _HiddenStore(st, regs), pids, x2)
    return p1, thinning.keep_matrix(p1.acq_image, p1.col_pid)


def test_two_classes_needs_genuine_and_impostor_labels():
    assert rq6._two_classes(np.array([True, False]))
    assert not rq6._two_classes(np.array([True, True]))
    assert not rq6._two_classes(np.array([False, False]))
    assert not rq6._two_classes(np.zeros(0, bool))


def test_all_miss_folds_stay_usable_and_q_is_not_estimable_without_an_error(all_miss_folds):
    """This raised 'a calibration map needs both classes' from the pooled Q fit."""
    p1, keep = all_miss_folds
    tr = rq6.Trainer(p1, keep, ESTIMABLE_CFG)
    all_miss = [k for k in rq6.FOLDS if not np.isfinite(tr.held(k).gen_s).any()]
    assert all_miss == [0, 1, 2]
    # the documented rule is kept: >= 1 end-to-end genuine attempt and the impostors
    assert all(tr.usable(k) for k in rq6.FOLDS)
    out = tr.train()
    assert out["calibration"]["status"] == "Q not estimable"
    assert "q" not in out["calibration"]
    oof_folds = out["calibration"]["folds_used"]
    assert len(oof_folds) >= ESTIMABLE_CFG.min_outer  # the guard, not the fold count, decided
    pooled = [out["outer"][str(k)] for k in oof_folds]
    assert all(o["status"] == "fitted" for o in pooled)


def test_a_held_out_fold_of_misses_has_no_loss_while_q_k_and_the_other_folds_fit(iso_missing):
    """Only fold 0 is all misses: its inner pool holds both classes, so Q_k is
    fitted, but it has no comparison to score - its losses are None (no error, no
    finite number), and delta comes from the other folds alone."""
    p1, keep = _all_miss_in(iso_missing, (0,))
    tr = rq6.Trainer(p1, keep, ESTIMABLE_CFG)
    assert [k for k in rq6.FOLDS if not np.isfinite(tr.held(k).gen_s).any()] == [0]
    out = tr.train()
    calib = out["calibration"]
    assert all(o["status"] == "fitted" and o["q_k_blocks"] > 0 for o in out["outer"].values())
    assert calib["status"] == "fitted" and calib["folds_used"] == list(rq6.FOLDS)
    assert calib["c1_loss_k"]["0"] is None
    for eps in ESTIMABLE_CFG.epsilons:
        losses = dict(calib["loss_k"][rq6._key(eps)])
        assert losses.pop("0") is None
        assert len(losses) == len(rq6.FOLDS) - 1
        assert all(v is not None and np.isfinite(v) for v in losses.values())
        assert calib["delta"][rq6._key(eps)] == rq6._num(np.mean(list(losses.values())))


def test_one_class_inner_pools_skip_q_k_and_one_class_oof_makes_q_not_estimable(
    iso_p1, monkeypatch
):
    """Both guards on otherwise ordinary data: every held-out comparison set loses
    its genuine rows, so no Q_k and no Q can be fitted - and neither raises."""
    p1, keep, _ = iso_p1
    scores = rq6.Trainer.comparison_scores

    def impostors_only(self, f1, it):
        z, y = scores(self, f1, it)
        return z[~y], y[~y]

    monkeypatch.setattr(rq6.Trainer, "comparison_scores", impostors_only)
    out = rq6.Trainer(p1, keep, ISO_CFG).train()
    fitted = [o for o in out["outer"].values() if o["status"] == "fitted"]
    assert fitted and all("q_k_blocks" not in o for o in fitted)  # Q_k not estimable
    assert out["calibration"]["status"] == "Q not estimable"
    assert out["calibration"]["loss_k"] == {}
    assert all(d is None for d in out["calibration"]["delta"].values())


def test_two_class_q_and_q_k_still_fit(iso_p1):
    p1, keep, _ = iso_p1
    out = rq6.Trainer(p1, keep, ISO_CFG).train()
    calib = out["calibration"]
    assert calib["status"] == "fitted" and calib["q"]["starts"]
    fitted = [o for o in out["outer"].values() if o["status"] == "fitted"]
    assert fitted and all(o["q_k_blocks"] > 0 for o in fitted)
    assert all(d is not None for d in calib["delta"].values())


def test_an_unrelated_calibration_error_is_not_swallowed(iso_p1, monkeypatch):
    """The guard tests the labels; it catches nothing. Any other failure of the
    calibration fit on two-class data still propagates."""
    p1, keep, _ = iso_p1

    def broken(cls, scores, is_gen):
        raise ValueError("an unrelated calibration failure")

    monkeypatch.setattr(cal.PavMap, "fit", classmethod(broken))
    with pytest.raises(ValueError, match="an unrelated calibration failure"):
        rq6.Trainer(p1, keep, ISO_CFG).train()


# ---------------------------------------------------------- A138 (G2): verdict across lists


def _g2_run(lab, monkeypatch, outcome, lists=("raw", "clean", "clean-sface")):
    """run() with each list's (H6a, H6b) verdicts scripted per list; everything
    else - the per-pipeline rule and common.combine - is run()'s own code."""
    real_results = lab["metrics"]["results"]
    by_sha = {sha: key.split("/") for key, sha in lab["metrics"]["models"].items()}

    def scripted(tables, st, payload, xmap, cfg, *, replicates, seed):
        p, v = by_sha[payload["sha256"]]
        out = copy.deepcopy(real_results[v][p])
        a, b = outcome[v]
        out["H6a"]["verdict"], out["H6b"]["verdict"] = a, b
        return out

    monkeypatch.setattr(rq6, "evaluate_list", scripted)
    monkeypatch.setattr(common, "write_run", lambda *a, **k: "study-rq6-val-g2")
    _, m = rq6.run(
        lab["root"],
        lists=list(lists),
        replicates=REPS,
        require_appendix=False,
        require_input_hashes=False,
        reference=lab["reference"],
        config=SMALL,
    )
    return m


S, N, INC = common.SUPPORTED, common.NOT_SUPPORTED, common.INCONCLUSIVE


@pytest.mark.parametrize(
    "clean, clean_sface, by_list",
    [
        ((S, S), (N, S), (S, N)),  # supported / not supported (H6a decides the second)
        ((N, S), (S, S), (N, S)),
        ((S, N), (INC, INC), (N, INC)),  # not supported (H6b) / inconclusive
        ((INC, S), (S, N), (INC, N)),
        ((S, S), (S, INC), (S, INC)),  # supported / inconclusive
        ((INC, INC), (S, S), (INC, S)),
    ],
)
def test_a138_disagreeing_decide_lists_give_inconclusive_through_run(
    lab, monkeypatch, clean, clean_sface, by_list
):
    # raw is descriptive: give it the opposite of the clean list to show it is ignored
    outcome = {
        "clean": clean,
        "clean-sface": clean_sface,
        "raw": (N, N) if by_list[0] == S else (S, S),
    }
    m = _g2_run(lab, monkeypatch, outcome)
    for key in ("verdict", "secondary_verdict"):
        v = m[key]
        assert v["by_list"]["clean"] == by_list[0] and v["by_list"]["clean-sface"] == by_list[1]
        assert v["verdict"] == common.INCONCLUSIVE
        assert v["reason"] == (
            f"depends on the cleaning model: clean: {by_list[0]}, clean-sface: {by_list[1]}"
        )
    assert m["verdict"]["pipeline"] == "sface@scrfd"


@pytest.mark.parametrize("both, want", [((S, S), S), ((N, INC), N), ((INC, S), INC)])
def test_a138_agreeing_decide_lists_give_their_verdict_through_run(lab, monkeypatch, both, want):
    """The control: the same path gives a verdict when both decide lists agree."""
    m = _g2_run(lab, monkeypatch, {"clean": both, "clean-sface": both, "raw": (INC, INC)})
    assert m["verdict"]["verdict"] == want
    assert m["verdict"]["reason"] == "the same on every deciding list"


@pytest.mark.parametrize("present", ["clean", "clean-sface"])
def test_a138_a_decide_list_not_evaluated_gives_inconclusive_through_run(lab, monkeypatch, present):
    missing = "clean-sface" if present == "clean" else "clean"
    m = _g2_run(lab, monkeypatch, {present: (S, S), "raw": (S, S)}, lists=("raw", present))
    for key in ("verdict", "secondary_verdict"):
        assert m[key]["by_list"][present] == S and missing not in m[key]["by_list"]
        assert m[key]["verdict"] == common.INCONCLUSIVE
        assert m[key]["reason"] == f"lists not evaluated: {missing}"


# ---------------------------------------------------------- A139 (G3): descriptive outputs


def _a139_inputs(world, p):
    """Independent rebuild of population M for one pipeline on the clean list."""
    root = world["root"]
    xmap = fd.complete_features(qf.load(root, "val")[0], rq6.feature_names())
    tables, _ = common.load_list(root, "val", "clean", require_final=True)
    st = common.open_stores(root, [p])[p]
    _, _, people, tm = fd.population_m(tables, xmap)
    p1 = fd.P1(tm["P1"], st, people, xmap)
    it = p1.internal(np.ones(p1.n, bool))
    p2 = fd.P2(tm["P2"], st, people, xmap)
    payload = rq6.load_model(root, p, "clean", plan_rq6.load(), None)
    r = world["metrics"]["results"]["clean"][p]
    weights = bootstrap.draws(p1.n, REPS, plan_rq6.load()["bootstrap"]["seed"])
    return p1, it, p2, payload, r, weights


def _p1_f1_scores(p1, it, f1):
    fin = np.isfinite(it.gen_s)
    off, eta = f1.parts(p1.x)
    gp = p1.acq_pos[it.gen_rows[fin]]
    gen_z = off[gp] + np.exp(eta[gp]) * it.gen_s[fin]
    imp_z = off[it.imp_r] + np.exp(eta[it.imp_r]) * it.imp_s.astype(np.float64)
    return gen_z, imp_z


def _point(vd):
    key = common.fnmr_key(SMALL["fmr"])
    return vd.summary((SMALL["fmr"],))[key]


def _lost_by_hand(a):
    a = np.asarray(a, np.float64)
    return len(np.unique(a)) - len(np.unique(a.astype(np.float32)))


@pytest.mark.parametrize("p", PIPES)
def test_a139_1_c1_invariance_in_all_four_cells(missing_on_disk, p):
    p1, it, p2, payload, r, _ = _a139_inputs(missing_on_disk, p)
    c1 = fm.C1.from_dict(payload["final"]["c1"])
    fin, p2f = np.isfinite(it.gen_s), np.isfinite(p2.gen_s)
    g, ig = p1.group[it.gen_rows], [p1.acq_group[it.imp_r], p1.col_group[it.imp_c]]
    cg, ci = c1.llr(it.gen_s), c1.llr(it.imp_s)
    qg, qi = c1.llr(p2.gen_s), c1.llr(p2.imp_s)
    vd = fd.VerificationData
    p1_lost, p2_lost = _lost_by_hand(np.r_[cg[fin], ci]), _lost_by_hand(np.r_[qg[p2f], qi])
    cells = {
        "P1_end_to_end": (vd(cg, g, ci, ig, p1.n), vd(it.gen_s, g, it.imp_s, ig, p1.n), p1_lost),
        "P1_comparison": (
            vd(cg[fin], g[fin], ci, ig, p1.n),
            vd(it.gen_s[fin], g[fin], it.imp_s, ig, p1.n),
            p1_lost,
        ),
        "P2_end_to_end": (
            vd(qg, p2.gen_group, qi, p2.imp_groups, p2.n),
            vd(p2.gen_s, p2.gen_group, p2.imp_s, p2.imp_groups, p2.n),
            p2_lost,
        ),
        "P2_comparison": (
            vd(qg[p2f], p2.gen_group[p2f], qi, p2.imp_groups, p2.n),
            vd(p2.gen_s[p2f], p2.gen_group[p2f], p2.imp_s, p2.imp_groups, p2.n),
            p2_lost,
        ),
    }
    inv = r["descriptive"]["c1_invariance"]
    assert inv["distinct_scores_lost_to_float32"] == p1_lost  # kept as before
    assert (~fin).any() and (~p2f).any()  # misses present: the two levels differ
    for name, (c1v, b0v, lost) in cells.items():
        e = inv[name]
        assert e["C1"] == round(_point(c1v), 6), (p, name)
        assert e["B0"] == round(_point(b0v), 6), (p, name)
        assert e["difference"] == pytest.approx(_point(c1v) - _point(b0v), abs=1e-6), name
        assert e["distinct_scores_lost_to_ties"] == lost, name
    # the comparison-level B0 cell is the existing descriptive comparison-level value
    assert inv["P1_comparison"]["B0"] == r["descriptive"]["comparison_level_P1"]["B0"]
    assert inv["P1_end_to_end"]["B0"] == r["H6a"]["fnmr_B0"]["value"]


def test_a139_1_lost_to_ties_counts_float32_merges():
    base = np.float64(np.float32(0.5))
    close = np.array([base, base + 1e-12, base + 2e-12, 0.25, 0.25])
    assert rq6._lost(close) == 2  # three float64 values become one float32
    assert rq6._lost(np.array([0.25, 0.5])) == 0
    assert rq6._diff(0.3, None) is None and rq6._diff(0.3, 0.1) == pytest.approx(0.2)


@pytest.mark.parametrize("p", PIPES)
def test_a139_2_h6a_d_at_comparison_level_on_m_is_paired(missing_on_disk, p):
    p1, it, _, payload, r, weights = _a139_inputs(missing_on_disk, p)
    f1 = fm.F1.from_dict(payload["final"]["f1"])
    gen_z, imp_z = _p1_f1_scores(p1, it, f1)
    fin = np.isfinite(it.gen_s)
    g, ig = p1.group[it.gen_rows][fin], [p1.acq_group[it.imp_r], p1.col_group[it.imp_c]]
    b = common.rate(
        fd.VerificationData(it.gen_s[fin], g, it.imp_s, ig, p1.n), SMALL["fmr"], weights
    )
    f = common.rate(fd.VerificationData(gen_z, g, imp_z, ig, p1.n), SMALL["fmr"], weights)
    want = rq6._clean(common.estimate(f[0] - b[0], f[1] - b[1]))
    got = r["descriptive"]["H6a_D_comparison_level"]
    assert got == {"population": "M, P1, comparison level", **want}
    assert got["ci95"]["low"] is not None  # not vacuous
    assert "H6a_D_comparison_level" not in r["H6a"]  # H6a is decided end to end only


@pytest.mark.parametrize("p", PIPES)
def test_a139_3_comparison_level_failure_counts_and_h6b_exclusions(missing_on_disk, p):
    p1, it, p2, _, r, _ = _a139_inputs(missing_on_disk, p)
    fmr, fin, p2f = SMALL["fmr"], np.isfinite(it.gen_s), np.isfinite(p2.gen_s)
    g = p1.group[it.gen_rows]
    desc = r["descriptive"]
    want = {
        "P1": fd.failures(it.gen_s[fin], g[fin], it.imp_s, fmr),
        "P2": fd.failures(p2.gen_s[p2f], p2.gen_group[p2f], p2.imp_s, fmr),
    }
    for name, (n, k) in want.items():
        assert desc["failure_counts_comparison_level"][name] == {
            "failures": n,
            "failing_people": common.people(k),
        }, name
        assert "met" not in desc["failure_counts_comparison_level"][name]  # gates nothing
    assert desc["h6b_excluded_genuine"] == {"P1": int((~fin).sum()), "P2": int((~p2f).sum())}
    assert desc["h6b_excluded_genuine"]["P1"] > 0
    # the end-to-end gate is unchanged: misses count there and only there
    e2e = r["genuine_failure_minimum"]["P1"]["failures"]
    assert e2e == want["P1"][0] + desc["h6b_excluded_genuine"]["P1"]
    assert desc["role"].startswith("descriptive")


@pytest.mark.parametrize("p", PIPES)
def test_a139_4_and_5_p2_cllr_cal_interval_and_c1_on_p2(missing_on_disk, p):
    _, _, p2, payload, r, weights = _a139_inputs(missing_on_disk, p)
    f1 = fm.F1.from_dict(payload["final"]["f1"])
    q = cal.PavMap.from_dict(payload["calibration"]["q"])
    fin = np.isfinite(p2.gen_s)
    z = np.r_[
        f1.z_pair(p2.gen_s[fin], p2.x[p2.gi[fin]], p2.x[p2.gj[fin]]),
        f1.z_pair(p2.imp_s, p2.x[p2.ii], p2.x[p2.ij]),
    ]
    y = np.r_[np.ones(int(fin.sum()), bool), np.zeros(len(p2.imp_s), bool)]
    llr = q.llr(z, 1e-4)
    reps = []
    for w in weights:
        cw = np.r_[w[p2.gen_group[fin]], w[p2.imp_groups[0]] * w[p2.imp_groups[1]]]
        cw = cw.astype(np.float64)
        reps.append(cal.cllr(llr, y, cw) - cal.CllrMin(z, y).value(cw))
    point = cal.cllr(llr, y) - cal.CllrMin(z, y).value()
    want = rq6._clean(common.estimate(point, np.asarray(reps)))
    got = r["H6b"]["P2_cllr_cal_transfer_estimate"]
    assert got == {**want, "role": "descriptive (transfer)"}
    assert got["value"] == r["H6b"]["P2_cllr_cal_transfer"]  # the existing point, unchanged
    assert got["ci95"]["low"] is not None
    # (5) C1 on P2, as C1 on P1 (point)
    c1 = fm.C1.from_dict(payload["final"]["c1"])
    s = np.r_[p2.gen_s[fin], p2.imp_s.astype(np.float64)]
    c1_p2 = cal.cllr(c1.llr(s), y) - cal.CllrMin(s, y).value()
    assert r["H6b"]["C1_P2_cllr_cal"] == pytest.approx(round(c1_p2, 6), abs=1e-6)
    assert "C1_cllr_cal" in r["H6b"]  # C1 on P1 kept
    assert r["H6b"]["C1_P2_cllr_cal_role"] == rq6.C1_P2_ROLE
    assert rq6.C1_P2_ROLE.startswith("descriptive") and "decides nothing" in rq6.C1_P2_ROLE
    assert "C1_cllr_cal_role" not in r["H6b"]  # the existing C1 on P1 entry is untouched


_NONE = (None, np.full(REPS, np.nan))


@pytest.mark.parametrize(
    "rates, present",
    [
        ((_spread(0.30, 0.01), _NONE, _spread(0.27, 0.005), _flat(0.12)), "dP1"),
        ((_NONE, _flat(0.10), _flat(0.20), _spread(0.12, 0.01)), "dP2"),
    ],
    ids=["p2_baseline_not_estimable", "p1_baseline_not_estimable"],
)
def test_a139_7_dp1_and_dp2_are_reported_whenever_their_own_rates_are(
    val_inputs, monkeypatch, rates, present
):
    fake = _fake_rates(*rates)
    monkeypatch.setattr(common, "rate", fake)
    r = rq6.evaluate_list(*val_inputs[ARCFACE], _gap_cfg(), replicates=REPS, seed=0)
    assert fake.calls == 4
    gap = r["gap"]
    # no G_B0, G_F1, L, R, estimable or applicable flag; labelled descriptive (A139)
    assert set(gap) == {present, "role"}
    assert gap["role"] == rq6.PARTIAL_GAP_ROLE and gap["role"].startswith("descriptive")
    assert "decides nothing" in gap["role"]
    (b0, b0r), (f1, f1r) = (rates[0], rates[2]) if present == "dP1" else (rates[1], rates[3])
    assert gap[present] == common.estimate(f1 - b0, f1r - b0r)
    p10 = _phase10(r)
    assert (p10["condition_1"], p10["condition_2"]) == ("not established", rq6.NOT_APPLICABLE)
    if present == "dP2":
        assert r["H6a"]["verdict"] == common.INCONCLUSIVE  # H6a still needs its own rates


def test_a139_a_full_gap_carries_no_partial_gap_label(val_inputs, monkeypatch):
    """With all four rates the gap block is as before: no A139 role label."""
    rates = (_spread(0.30, 0.01), _flat(0.10), _spread(0.27, 0.005), _flat(0.12))
    monkeypatch.setattr(common, "rate", _fake_rates(*rates))
    r = rq6.evaluate_list(*val_inputs[ARCFACE], _gap_cfg(), replicates=REPS, seed=0)
    assert {"G_B0", "G_F1", "dP1", "dP2", "estimable"} <= set(r["gap"])
    assert "role" not in r["gap"]


def test_a139_report_names_the_descriptive_outputs(lab):
    """The rendered report has a descriptive section naming where each new output
    sits in metrics.json and stating that none decides anything."""
    text = rq6.render(lab["metrics"])
    head, sep, section = text.partition("## Descriptive outputs (A139)")
    assert sep and "Phase-10 inputs" in head  # after the verdict table and phase-10 line
    assert "decide nothing" in section
    for name in (
        "results.<list>.<pipeline>",
        "descriptive.role",
        "failure_counts_comparison_level",
        "h6b_excluded_genuine",
        "H6a_D_comparison_level",
        "c1_invariance",
        "P1_end_to_end",
        "P1_comparison",
        "P2_end_to_end",
        "P2_comparison",
        "H6b.P2_cllr_cal_transfer_estimate",
        "H6b.C1_P2_cllr_cal_role",
        "gap.dP1",
        "gap.dP2",
        "gap.role",
        "docs/phases/A139_OPEN_READINGS.md",
    ):
        assert f"{name}" in section, name
    # every label the section points to is present in this run's metrics
    for by_p in lab["metrics"]["results"].values():
        for r in by_p.values():
            if "C1_P2_cllr_cal" in r["H6b"]:
                assert r["H6b"]["C1_P2_cllr_cal_role"] == rq6.C1_P2_ROLE
            if r["descriptive"]:
                assert r["descriptive"]["role"].startswith("descriptive")
