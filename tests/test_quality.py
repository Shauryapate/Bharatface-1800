"""Phase 8 (RQ3): features, discard curve, model, thresholds, study - synthetic data only."""

from __future__ import annotations

import contextlib
import json
import math
import shutil

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
from conftest_quality import build_quality_lists, make_quality_world, texture

from bharatface.metrics.verification import VerificationData
from bharatface.privacy import export, forget
from bharatface.protocols import build as protocols
from bharatface.quality import edc
from bharatface.quality import features as qf
from bharatface.quality import model as qm
from bharatface.quality import scores as qs
from bharatface.studies import common, plan_rq3
from bharatface.studies import plan as phase7_plan
from bharatface.studies import quality as rq3

PHASE7_PLAN_SHA256 = "10f322281481de3f90d2e2de227908ce907d20a42f36dc1ef6536ef82127ea6f"
FIT_REPS = 50
RUN_REPS = 200


def _lab(root, *, exclusions=None, fit=True, **world_kw):
    world = make_quality_world(root, **world_kw)
    build_quality_lists(root, world, exclusions)
    for split in ("train", "val"):
        table = qf.compute(
            root,
            world["catalog"],
            world["research"],
            world["splits"],
            qf.read_detections(root),
            split,
        )
        qf.write(root, split, table)
    if fit:
        rq3.fit(root, replicates=FIT_REPS, validation_people=world_kw.get("val", 100))
    return world


def bound_plan(models_root):
    """TEST ONLY: the real frozen plan, with its completed appendix re-pointed at the
    synthetic models fitted in ``models_root`` (each one's own hash, and the plan
    hash they were fitted under). The plan file is never read differently or
    written; real appendix values other than the bindings are kept. With no
    fitted models, the real plan is returned unchanged."""
    plan = plan_rq3.load()
    appendix = plan["rq3"]["precision_appendix"]
    values, fitted_under = {}, set()
    pipelines = plan["rq3"]["pipelines"]
    for pipeline in (pipelines["primary"], pipelines["secondary"]):
        for variant in plan["rq3"]["lists"]["report"]:
            path = rq3.model_path(models_root, pipeline, variant)
            if path.is_file():
                payload = json.loads(path.read_text())
                key = f"{pipeline}/{variant}"
                values[key] = {**appendix["values"].get(key, {}), "model_sha256": payload["sha256"]}
                fitted_under.add(payload["plan_sha256"])
    if not values:
        return plan
    assert len(fitted_under) == 1, "synthetic models fitted under several plan hashes"
    bound = {**appendix, "values": values, "models_fitted_under_plan_sha256": fitted_under.pop()}
    return {**plan, "rq3": {**plan["rq3"], "precision_appendix": bound}}


@contextlib.contextmanager
def bound_appendix(models_root):
    """TEST ONLY: while active, ``plan_rq3.load`` returns ``bound_plan(models_root)``."""
    plan = bound_plan(models_root)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(plan_rq3, "load", lambda: plan)
        yield plan


def _run(root, bind_from=None, **kw):
    """The study on a synthetic lab, its appendix bound to the models fitted in
    ``bind_from`` (default: ``root``). A tampered copy is bound from the original,
    so the tampering is what the study sees."""
    with bound_appendix(bind_from or root):
        return rq3.run(root, replicates=RUN_REPS, require_appendix=False, **kw)


@pytest.fixture(scope="module")
def supported_lab(tmp_path_factory):
    root = tmp_path_factory.mktemp("rq3-supported")
    world = _lab(root)
    name, metrics = _run(root)
    return root, world, name, metrics


# --------------------------------------------------------------------- plan


def test_rq3_plan_is_frozen_separately_and_phase7_plan_is_untouched():
    plan = plan_rq3.load()
    assert plan["sha256"] == plan_rq3.PLAN_SHA256 == plan_rq3.sha256()
    assert phase7_plan.sha256() == phase7_plan.PLAN_SHA256 == PHASE7_PLAN_SHA256
    assert "rq3" not in phase7_plan.load()
    assert plan["split"] == "val" and plan["train_split"] == "train"
    assert plan["bootstrap"]["replicates"] == 1000 and plan["bootstrap"]["seed"] == 20261112
    assert plan_rq3.appendix_complete(plan)  # filled from the R4 training-only fit (A106)


def test_precision_appendix_is_complete_and_leaves_the_rules_unchanged():
    cfg = plan_rq3.load()["rq3"]
    appendix = cfg["precision_appendix"]
    assert cfg["estimability"]["min_failures"] == 20
    assert cfg["estimability"]["min_failing_identities"] == 10
    expected = {
        f"{p}/{v}"
        for p in ("arcface_r50@scrfd", "sface@scrfd")
        for v in ("raw", "clean", "clean-sface")
    }
    assert set(appendix["values"]) == expected
    assert len(appendix["models_fitted_under_plan_sha256"]) == 64
    for entry in appendix["values"].values():
        assert len(entry["model_sha256"]) == 64
        projected = entry["projected_validation_failures"] >= 20 and (
            entry["projected_validation_failing_people"] >= 10
        )
        assert entry["projected_estimable"] is projected
    assert "Low statistical power" in appendix["power_note"]


def test_a_changed_rq3_plan_is_refused(monkeypatch):
    plan_rq3.load.cache_clear()
    monkeypatch.setattr(plan_rq3, "plan_bytes", lambda: b"version: tampered\n")
    with pytest.raises(phase7_plan.PlanError):
        plan_rq3.load()
    plan_rq3.load.cache_clear()


def test_plan_feature_definitions_match_the_code_and_exclude_comparators():
    cfg = plan_rq3.load()["rq3"]
    for family, names in qf.FAMILIES.items():
        assert tuple(cfg["features"][family]) == names
    primary = set(rq3.model_features(plan_rq3.load())["M-primary"])
    comparators = set(qf.BLUR) | set(qf.CONFIDENCE)
    assert primary.isdisjoint(comparators)
    assert not any("score" in n or "blur" in n or "lap" in n for n in primary)
    assert set(rq3.model_features(plan_rq3.load())["M-pair"]) == comparators
    assert set(rq3.model_features(plan_rq3.load())["M-full"]) == set(qf.ALL_FEATURES)
    assert rq3.baseline_feature(plan_rq3.load(), "blur") == "blur_log_lap_var"
    assert rq3.baseline_feature(plan_rq3.load(), "detector_confidence") == "det_scrfd_score"


# --------------------------------------------------------------------- features


def test_brightness_clipping_and_contrast_match_hand_calculations():
    flat = np.full((32, 32), 100, np.uint8)
    lum = qf.as_luminance(flat)
    assert qf.brightness(lum) == pytest.approx(
        {"lum_p05": 100 / 255, "lum_p50": 100 / 255, "lum_p95": 100 / 255}
    )
    half = np.zeros((32, 32), np.uint8)
    half[:, 16:] = 255
    lum = qf.as_luminance(half)
    assert qf.clipping(lum) == {"clip_dark": 0.5, "clip_bright": 0.5}
    assert qf.contrast(lum) == pytest.approx(0.5)
    levels = np.full((20, 20), 10, np.uint8)
    levels[:, 10:] = 245
    assert qf.clipping(qf.as_luminance(levels)) == {"clip_dark": 0.5, "clip_bright": 0.5}
    levels[:, :10] = 11
    assert qf.clipping(qf.as_luminance(levels))["clip_dark"] == 0.0


def test_lighting_asymmetry_is_detected():
    img = np.full((40, 41), 50, np.uint8)
    img[:, 21:] = 150
    img[:, 20] = 255  # odd centre column is dropped
    assert qf.lr_asymmetry(qf.as_luminance(img)) == pytest.approx(100 / 255)
    rng = np.random.default_rng(1)
    even = texture(rng)
    lit = even.astype(np.int16)
    lit[:, :56] -= 40
    lit = np.clip(lit, 0, 255).astype(np.uint8)
    a0 = qf.pixel_features(even)["lr_asymmetry"]
    a1 = qf.pixel_features(lit)["lr_asymmetry"]
    assert a0 < 0.02 < 0.1 < a1


def test_noise_estimate_tracks_added_noise_and_ignores_edges():
    rng = np.random.default_rng(2)
    flat = np.full((112, 112), 128.0)
    for sigma in (5.0, 10.0, 20.0):
        noisy = np.clip(flat + rng.normal(0, sigma, flat.shape), 0, 255).astype(np.uint8)
        assert qf.noise_sigma(qf.as_luminance(noisy)) * 255 == pytest.approx(sigma, rel=0.2)
    step = np.zeros((112, 112), np.uint8)
    step[:, 56:] = 200  # a clean edge, no noise
    assert qf.noise_sigma(qf.as_luminance(step)) == pytest.approx(0.0, abs=1e-12)


def test_increasing_blur_lowers_every_blur_measure_monotonically():
    rng = np.random.default_rng(3)
    base = texture(rng)
    values = []
    for sigma in (0.0, 0.8, 1.5, 3.0, 5.0):
        img = base if sigma == 0 else cv2.GaussianBlur(base, (0, 0), sigma)
        values.append(qf.blur_measures(qf.as_luminance(img)))
    for name in ("blur_log_lap_var", "blur_log_grad_energy"):  # the deciding baseline first
        seq = [v[name] for v in values]
        assert all(a > b for a, b in zip(seq, seq[1:], strict=False)), name
    # The high-frequency *share* falls while image detail dominates; under heavy
    # blur 8-bit quantisation noise (flat spectrum) dominates and the ratio
    # rises again - a documented limitation of that comparator measure.
    seq = [v["blur_hf_share"] for v in values[:3]]
    assert all(a > b for a, b in zip(seq, seq[1:], strict=False))
    assert values[-1]["blur_hf_share"] < values[0]["blur_hf_share"]


def test_features_are_deterministic_and_colour_order_is_fixed():
    rng = np.random.default_rng(4)
    img = texture(rng)
    a, b = qf.pixel_features(img), qf.pixel_features(img.copy())
    assert a == b and set(a) == set(qf.PIXEL) | set(qf.BLUR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert qf.pixel_features(gray) == a


@pytest.mark.parametrize(
    "bad",
    [
        [[1, 2], [3, 4]],
        np.zeros((32, 32), np.float32),
        np.zeros((8, 32), np.uint8),
        np.zeros((32, 32, 4), np.uint8),
        np.zeros((0, 0), np.uint8),
        np.zeros((32,), np.uint8),
    ],
)
def test_invalid_images_are_rejected(bad):
    with pytest.raises(qf.FeatureError):
        qf.pixel_features(bad)


def _record(**kw):
    base = {
        "iod_px": 50.0,
        "face_frac": 0.3,
        "roll_deg": -3.0,
        "yaw_proxy": -0.1,
        "align_residual": 2.0,
        "scrfd_score": 0.9,
        "scrfd_n_faces": 1,
        "second_area_ratio": None,
        "second_score": None,
        "yunet_run": True,
        "yunet_found": True,
        "yunet_score": 0.8,
        "detectors_nme": 0.05,
    }
    return {**base, **kw}


def test_record_features_definitions_and_missing_values():
    ms = 1_760_000_000_000
    status, f = qf.record_features(_record(), ms)
    assert status == qf.OK
    assert f["abs_roll"] == 3.0 and f["abs_yaw"] == pytest.approx(0.1)
    assert f["log_iod"] == pytest.approx(math.log(50)) and f["second_area_ratio"] == 0.0
    assert f["det_second_score"] == 0.0 and f["det_disagree_nme"] == pytest.approx(0.05)
    hour = qf.ist_hour(ms)
    assert f["hour_sin"] == pytest.approx(math.sin(2 * math.pi * hour / 24))
    assert qf.record_features(_record(detectors_nme=3.0), ms)[1]["det_disagree_nme"] == 1.0
    two = _record(scrfd_n_faces=2, second_area_ratio=0.2, second_score=0.6)
    assert qf.record_features(two, ms)[1]["second_area_ratio"] == 0.2
    assert qf.record_features(_record(scrfd_n_faces=2), ms)[0] == "geometry_missing"
    assert qf.record_features(_record(iod_px=None), ms)[0] == "geometry_missing"
    assert qf.record_features(_record(iod_px=0.0), ms)[0] == "geometry_missing"
    assert qf.record_features(_record(face_frac=float("nan")), ms)[0] == "geometry_missing"
    assert qf.record_features(_record(yunet_found=False, detectors_nme=None), ms)[0] == (
        "no_yunet_face"
    )
    assert qf.record_features(_record(), None)[0] == "no_capture_time"
    assert qf.record_features(_record(yunet_found=False), ms)[1] == {}


def test_feature_job_reads_only_the_requested_split_and_refuses_test(tmp_path):
    root = tmp_path / "p"
    world = make_quality_world(root, train=12, val=10, test=4, punches=4)
    opened = []

    def read(path):
        opened.append(path)
        return cv2.imread(str(path), cv2.IMREAD_COLOR)

    det = qf.read_detections(root)
    with pytest.raises(protocols.ProtocolError):
        qf.compute(
            root, world["catalog"], world["research"], world["splits"], det, "test", read=read
        )
    assert opened == []
    with pytest.raises(protocols.ProtocolError):
        qf.table_path(root, "test")
    table = qf.compute(
        root, world["catalog"], world["research"], world["splits"], det, "val", read=read
    )
    split_of = {r["pid"]: r["split"] for r in world["splits"].to_pylist()}
    assert len(opened) == table.num_rows == 40
    assert {split_of[p.parent.name] for p in opened} == {"val"}
    assert set(table.column("status").to_pylist()) == {qf.OK}


def _val_pids(world) -> set[str]:
    # the split is read from the splits table, never from the pid's text
    return {r["pid"] for r in world["splits"].to_pylist() if r["split"] == "val"}


def test_feature_job_records_missing_crops_and_never_fills_them(tmp_path):
    root = tmp_path / "p"
    world = make_quality_world(root, train=4, val=10, test=2, punches=4)
    val_punch = [
        r
        for r in world["catalog"].to_pylist()
        if r["role"] == "punch" and r["pid"] in _val_pids(world)
    ]
    from bharatface.vision import alignment

    gone = val_punch[0]
    alignment.crop_path(root, gone["pid"], gone["image_id"], "scrfd").unlink()
    garbled = val_punch[1]
    alignment.crop_path(root, garbled["pid"], garbled["image_id"], "scrfd").write_bytes(b"x")
    table = qf.compute(
        root, world["catalog"], world["research"], world["splits"], qf.read_detections(root), "val"
    )
    rows = {r["image_id"]: r for r in table.to_pylist()}
    assert rows[gone["image_id"]]["status"] == "no_crop"
    assert rows[garbled["image_id"]]["status"] == "unreadable_crop"
    for image_id in (gone["image_id"], garbled["image_id"]):
        assert all(rows[image_id][n] is None for n in qf.ALL_FEATURES)
    meta = qf.write(root, "val", table)
    assert meta["missing_by_reason"] == {"no_crop": 1, "unreadable_crop": 1}
    text = json.dumps(meta)
    assert "qva" not in text and "img-" not in text  # aggregates only
    assert qf.write(root, "val", table)["unchanged"] is True
    with pytest.raises(qf.FeatureError):
        qf.write(root, "val", table.slice(1))


# --------------------------------------------------------------------- error-versus-discard


def test_edc_hand_calculated_curve():
    r = edc.Ranking.of(np.array([1.0, 2.0, 3.0, 4.0]))
    y = np.array([1, 0, 1, 0])
    out = edc.curve(r, y, alphas=np.array([0.0, 0.25, 0.5]))
    assert out == pytest.approx([0.5, 1 / 3, 0.5])


def test_edc_ties_are_split_proportionally_and_ignore_input_order():
    alphas = np.array([0.0, 0.25, 0.5])
    q = np.array([1.0, 1.0, 2.0, 2.0])
    y = np.array([1, 0, 0, 0])
    out = edc.curve(edc.Ranking.of(q), y, alphas=alphas)
    assert out == pytest.approx([0.25, 0.5 / 3, 0.0])
    rng = np.random.default_rng(0)
    q = rng.integers(0, 5, 200).astype(float)
    y = (rng.random(200) < 0.2).astype(int)
    base = edc.curve(edc.Ranking.of(q), y)
    for _ in range(5):
        p = rng.permutation(200)
        assert edc.curve(edc.Ranking.of(q[p]), y[p]) == pytest.approx(base, abs=1e-12)


def test_constant_score_is_the_random_reference_and_random_orders_average_one():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.1).astype(int)
    assert edc.nauc(edc.curve(edc.Ranking.of(np.zeros(2000)), y)) == pytest.approx(1.0)
    values = [edc.nauc(edc.curve(edc.Ranking.of(rng.random(2000)), y)) for _ in range(400)]
    assert np.mean(values) == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("f", [0.01, 0.05, 0.12, 0.2, 0.35])
def test_oracle_matches_its_closed_form_and_no_ranking_beats_it(f):
    n = 4000
    y = np.zeros(n, int)
    y[: int(round(f * n))] = 1
    f = y.mean()
    oracle = edc.curve(edc.Ranking.of(1.0 - y), y)
    assert oracle == pytest.approx(edc.oracle_curve(f), abs=1e-12)
    assert edc.nauc(oracle) == pytest.approx(edc.oracle_nauc_exact(f), abs=2e-5)
    assert edc.oracle_nauc(f) == pytest.approx(edc.nauc(oracle), abs=1e-12)
    rng = np.random.default_rng(2)
    for _ in range(50):
        q = rng.random(n) - 0.5 * y * rng.random()  # rankings of every quality
        c = edc.curve(edc.Ranking.of(q), y)
        assert np.all(c >= edc.oracle_curve(f) - 1e-12)
        assert edc.nauc(c) >= edc.nauc(oracle) - 1e-12
    assert edc.gain(edc.nauc(oracle), edc.oracle_nauc(f)) == pytest.approx(1.0)
    assert edc.gain(1.0, edc.oracle_nauc(f)) == pytest.approx(0.0)


def test_oracle_closed_form_hand_values():
    f = 0.1
    assert edc.oracle_area_exact(f) == pytest.approx(0.1 + 0.9 * math.log(0.9))
    f = 0.4
    assert edc.oracle_area_exact(f) == pytest.approx(0.2 + 0.6 * math.log(0.8))
    assert edc.oracle_nauc(0.0) is None and edc.gain(None, 0.5) is None


def test_identity_weights_equal_duplicated_people():
    rng = np.random.default_rng(3)
    n_people, per = 30, 6
    group = np.repeat(np.arange(n_people), per)
    q = rng.integers(0, 12, len(group)).astype(float)
    y = (rng.random(len(group)) < 0.2).astype(int)
    w_people = rng.integers(0, 4, n_people)
    weighted = edc.curve(edc.Ranking.of(q), y, w_people[group].astype(float))
    reps = np.repeat(np.arange(len(group)), w_people[group])
    duplicated = edc.curve(edc.Ranking.of(q[reps]), y[reps])
    assert weighted == pytest.approx(duplicated, abs=1e-12)


def test_no_failures_is_not_estimable_and_the_minimum_rule():
    r = edc.Ranking.of(np.arange(50.0))
    assert edc.curve(r, np.zeros(50)) is None and edc.nauc(None) is None
    y = np.zeros(100, int)
    y[:20] = 1
    many = np.arange(100) % 20  # 20 failures, 20 people
    assert edc.estimable(y, many, 20, 10)
    assert not edc.estimable(y, np.arange(100) % 5, 20, 10)  # 5 failing people
    y[0] = 0
    assert not edc.estimable(y, many, 20, 10)  # 19 failures
    with pytest.raises(ValueError):
        edc.Ranking.of(np.array([1.0, np.nan]))


def test_bootstrap_is_deterministic_and_counts_zero_failure_replicates():
    rng = np.random.default_rng(4)
    pids = [f"p{k % 40}" for k in range(400)]
    y = np.zeros(400, int)
    y[[0, 1]] = 1  # two failures, one person: many replicates draw no failure
    q = {
        "M-primary": rng.random(400),
        "blur": rng.random(400),
        "detector_confidence": rng.random(400),
    }
    a = rq3.compare(q, y, pids, replicates=100, seed=7)
    b = rq3.compare(q, y, pids, replicates=100, seed=7)
    assert a == b
    assert a["replicates_without_failures"] > 0
    assert (
        a["scores"]["blur"]["nauc"]["ci95"]["replicates"] == 100 - a["replicates_without_failures"]
    )


# --------------------------------------------------------------------- model


def _planted(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3)) * [1.0, 2.0, 1.0] + [0.0, 5.0, 0.0]
    z = -2.0 + 1.5 * x[:, 0] - 0.5 * (x[:, 1] - 5.0)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return x, y


def test_logistic_recovers_planted_relationships_deterministically():
    x, y = _planted()
    m1 = qm.fit_model("m", x, y, ["a", "b", "c"], 1e-4)
    m2 = qm.fit_model("m", x, y, ["a", "b", "c"], 1e-4)
    assert np.array_equal(m1.fit.beta, m2.fit.beta) and m1.fit.intercept == m2.fit.intercept
    beta = m1.fit.beta / m1.scaler.sd  # back to raw units
    assert beta[0] == pytest.approx(1.5, rel=0.15)
    assert beta[1] == pytest.approx(-0.5, rel=0.2)
    assert abs(beta[2]) < 0.15
    q = m1.score(x)
    assert q[y == 1].mean() < q[y == 0].mean()  # failures get lower quality
    restored = qm.QualityModel.from_dict("m", json.loads(json.dumps(m1.to_dict())))
    assert np.array_equal(restored.score(x), q)


def test_logistic_convergence_failure_and_bad_input_raise():
    x, y = _planted()
    with pytest.raises(qm.ModelError, match="did not converge"):
        qm.fit_model("m", x, y, ["a", "b", "c"], 1e-4, max_iterations=1)
    with pytest.raises(qm.ModelError):
        qm.fit_model("m", x, np.zeros(len(y)), ["a", "b", "c"], 1e-4)
    with pytest.raises(qm.ModelError):
        qm.fit_model("m", np.where(np.eye(len(y), 3) > 0, np.nan, x), y, ["a", "b", "c"], 1)
    with pytest.raises(qm.ModelError):
        qm.fit_logistic(x, y, 0.0)


def test_standardiser_handles_constant_features():
    x = np.column_stack([np.ones(10), np.arange(10.0)])
    s = qm.Standardiser.fit(x)
    assert s.constant == (0,) and s.sd[0] == 1.0
    assert np.allclose(s.transform(x)[:, 0], 0.0)


def test_folds_keep_people_together_and_are_data_independent():
    pids = [f"person-{k}" for k in range(500)]
    folds = [qm.fold_of(p) for p in pids]
    assert folds == [qm.fold_of(p) for p in pids]
    assert set(folds) == set(range(5))
    assert min(np.bincount(folds)) > 70


def test_cross_validation_standardises_and_fits_on_training_folds_only():
    rng = np.random.default_rng(5)
    x, y = _planted(2000, seed=5)
    pids = [f"p{k}" for k in rng.integers(0, 200, len(y))]
    fold = np.array([qm.fold_of(p) for p in pids])
    x[fold == 0] += 100.0  # a held-out fold that would shift the scaling if it leaked
    labels = {k: y for k in range(5)}
    cv = qm.cross_validate("m", x, ["a", "b", "c"], fold, labels, [1e-3, 1e-1, 10.0])
    for k, model in cv.fold_models.items():
        assert np.allclose(model.scaler.mean, x[fold != k].mean(axis=0))
    assert cv.selected in (1e-3, 1e-1, 10.0)
    assert np.isfinite(cv.oof_score).all()
    for p_fold in range(5):
        people_in = {p for p, f in zip(pids, fold, strict=True) if f == p_fold}
        people_out = {p for p, f in zip(pids, fold, strict=True) if f != p_fold}
        assert people_in.isdisjoint(people_out)


def test_cross_validation_needs_enough_folds_with_failures():
    x, y = _planted(500)
    fold = np.arange(500) % 5
    labels = {k: (np.zeros(500, int) if k else y) for k in range(5)}
    with pytest.raises(qm.ModelError, match="fewer than 3 folds"):
        qm.cross_validate("m", x, ["a", "b", "c"], fold, labels, [1.0])


def test_cross_validation_ties_choose_the_larger_lambda():
    x, y = _planted(500)
    fold = np.arange(500) % 5
    labels = {k: y for k in range(5)}
    cv = qm.cross_validate(
        "m", x, ["a", "b", "c"], fold, labels, [1e-3, 1.0], score_nauc=lambda q, yy: 0.5
    )
    assert cv.selected == 1.0


# --------------------------------------------------------------------- thresholds


def _toy_scores(seed=0, people=40, per=5):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0, 0.1, (people * per, people)).astype(np.float32)
    row_pid = [f"t{k // per:02d}" for k in range(people * per)]
    own = np.array([k // per for k in range(people * per)])
    matrix[np.arange(people * per), own] += 0.6
    s = qs.P1Scores(
        matrix=matrix, row_pid=row_pid, col_pid=[f"t{k:02d}" for k in range(people)], own_col=own
    )
    s.genuine = matrix[np.arange(people * per), own]
    s.pid, s.row = row_pid, np.arange(people * per)
    return s


def test_impostor_threshold_gives_the_phase7_decision_for_every_genuine_score():
    s = _toy_scores()
    imp = qs.impostors(s)
    assert len(imp) == s.matrix.size - s.matrix.shape[0]
    t = qs.list_threshold(s, 0.01)
    assert t["achieved_fmr"] <= 0.01
    group = np.arange(len(s.genuine))
    vd = VerificationData(s.genuine, group, imp, [np.zeros(len(imp), int)], len(group))
    _, t7 = vd.curve().at_fmr(0.01)
    assert np.array_equal(s.genuine >= np.float32(t["threshold"]), s.genuine >= np.float32(t7))
    # ties are never split: every copy of the cut value is rejected
    values = np.array([0.9] * 3 + [0.5] * 997, np.float32)
    tt = qs.impostor_threshold(values, 0.01)
    assert tt["achieved_fmr"] == pytest.approx(0.003) and tt["threshold"] > 0.5
    assert qs.impostor_threshold(values[:500], 0.01)["estimable"] is False


def test_fold_thresholds_ignore_held_out_people_entirely():
    s = _toy_scores(1)
    fold_of = {p: qm.fold_of(p) for p in set(s.row_pid) | set(s.col_pid)}
    before = qs.fold_thresholds(s, fold_of, 5, 0.01)
    held = {p for p, f in fold_of.items() if f == 2}
    rows = np.array([p in held for p in s.row_pid])
    cols = np.array([p in held for p in s.col_pid])
    s.matrix[rows, :] = 0.99  # held-out probes: every genuine and impostor score changes
    s.matrix[:, cols] = 0.99  # held-out templates too
    after = qs.fold_thresholds(s, fold_of, 5, 0.01)
    assert after[2] == before[2]
    assert any(after[k] != before[k] for k in (0, 1, 3, 4))


# --------------------------------------------------------------------- study


def test_planted_hidden_quality_factor_is_supported(supported_lab):
    root, _, name, m = supported_lab
    assert m["verdict"]["verdict"] == common.SUPPORTED
    assert m["verdict"]["pipeline"] == "arcface_r50@scrfd"
    assert m["secondary_verdict"]["verdict"] == common.SUPPORTED
    r = m["results"]["clean"]["arcface_r50@scrfd"]
    assert r["deltas"]["blur"]["ci95"]["high"] < 0
    assert r["deltas"]["detector_confidence"]["ci95"]["high"] < 0
    assert r["scores"]["M-primary"]["nauc"]["value"] >= r["oracle"]["nauc_grid"]
    assert r["oracle"]["nauc_grid"] == pytest.approx(r["oracle"]["nauc_closed_form"], abs=1e-4)
    assert r["counts"]["excluded_share"] == 0.0
    assert r["counts"]["failures"] >= 20
    assert r["sensitivity_training_threshold"]["estimable"] is True
    assert "transfer_exploratory" in r
    assert (root / common.RUNS_DIR / name / "report.md").is_file()


def test_reports_and_models_pass_the_export_gate_and_name_no_one(supported_lab):
    root, world, name, _ = supported_lab
    files = sorted((root / common.RUNS_DIR / name).iterdir()) + sorted(
        (root / qf.QUALITY_DIR / rq3.MODELS_DIR).glob("*.json")
    )
    result = export.gate(files, root)
    assert result.ok, result.as_dict()
    pids = set(world["splits"].column("pid").to_pylist())
    for f in files:
        text = f.read_text()
        assert "img-" not in text and not any(p in text for p in pids)
        assert str(root) not in text


def test_model_files_are_frozen_hashed_and_fitted_on_train_only(supported_lab, tmp_path):
    root, _, _, _ = supported_lab
    root = shutil.copytree(root, tmp_path / "copy")
    shutil.rmtree(root / common.RUNS_DIR)  # temporary copy: run names are per second
    plan = plan_rq3.load()
    path = rq3.model_path(root, "arcface_r50@scrfd", "clean")
    payload = json.loads(path.read_text())
    assert payload["split"] == "train" and payload["plan_sha256"] == plan["sha256"]
    assert payload["sha256"] == qm.canonical_hash(payload)
    assert set(payload["models"]) == set(rq3.MODEL_NAMES)
    assert payload["models"]["M-primary"]["features"] == list(rq3.model_features(plan)["M-primary"])
    assert payload["precision"]["projected_validation_failures"] > 0
    before = path.read_bytes()
    _run(root, lists=["clean"])  # the study never refits or rewrites a model
    assert path.read_bytes() == before


def test_tampered_or_foreign_models_are_refused(supported_lab, tmp_path):
    root, _, _, _ = supported_lab
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    path = rq3.model_path(copy, "arcface_r50@scrfd", "clean")
    payload = json.loads(path.read_text())
    payload["models"]["M-primary"]["beta"][0] += 1.0
    path.write_text(json.dumps(payload))
    with pytest.raises(common.StudyError, match="does not match its hash"):
        _run(copy, bind_from=root, lists=["clean"])
    for change in ({"split": "val"}, {"plan_sha256": "0" * 64}, {"list": "raw"}):
        p2 = {
            **json.loads(rq3.model_path(root, "arcface_r50@scrfd", "clean").read_text()),
            **change,
        }
        p2["sha256"] = qm.canonical_hash(p2)
        path.write_text(json.dumps(p2))
        with pytest.raises(common.StudyError, match="refusing the frozen model"):
            _run(copy, bind_from=root, lists=["clean"])


def test_models_are_never_fitted_on_validation_or_test(supported_lab, tmp_path):
    root, _, _, _ = supported_lab
    with pytest.raises(common.StudyError, match="training split only|'train' split only"):
        rq3.fit(root, split="val")
    with pytest.raises(protocols.ProtocolError):
        rq3.fit(tmp_path / "nothing-here", split="test")
    with pytest.raises(protocols.ProtocolError):
        rq3.run(tmp_path / "nothing-here", split="test", require_appendix=False)
    with pytest.raises(common.StudyError, match="evaluated on 'val' only"):
        rq3.run(root, split="train", require_appendix=False)


def test_the_study_waits_for_the_appendix_and_phase6(supported_lab, tmp_path, monkeypatch):
    root, _, _, _ = supported_lab
    with monkeypatch.context() as m:
        m.setattr(plan_rq3, "appendix_complete", lambda plan: False)
        with pytest.raises(common.StudyError, match="appendix is pending"):
            rq3.run(root, replicates=10)
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    meta = json.loads((copy / "noise" / "clean.json").read_text())
    (copy / "noise" / "clean.json").write_text(json.dumps({**meta, "status": "provisional"}))
    with pytest.raises(common.StudyError, match="phase 6 is not complete"):
        rq3.run(copy, require_appendix=False)
    with pytest.raises(common.StudyError, match="phase 6 is not complete"):
        rq3.fit(copy)


def test_blur_driven_failures_do_not_establish_superiority(tmp_path):
    root = tmp_path / "blur"
    _lab(root, driver="blur")
    _, m = _run(root)
    assert m["verdict"]["verdict"] != common.SUPPORTED
    for variant in ("clean", "clean-sface"):
        d = m["results"][variant]["arcface_r50@scrfd"]["deltas"]["blur"]
        assert d["ci95"]["high"] > 0  # the learned score does not beat the blur rule


def test_too_few_failures_is_not_estimable_and_inconclusive(tmp_path):
    root = tmp_path / "few"
    _lab(root, val_share=0.0, val_base=0.004)
    _, m = _run(root)
    r = m["results"]["clean"]["arcface_r50@scrfd"]
    assert r["estimable"] is False and r["verdict"] == common.INCONCLUSIVE
    assert "not estimable" in r["reason"]
    assert m["verdict"]["verdict"] == common.INCONCLUSIVE


def test_cleaner_disagreement_is_inconclusive(tmp_path):
    root = tmp_path / "disagree"
    world = make_quality_world(root, base=0.08)
    dark = {i for i, t in world["truth"].items() if t["flagged"]}
    shutil.rmtree(root)
    _lab(root, base=0.08, exclusions={"clean": set(), "clean-sface": dark})
    _, m = _run(root)
    by_list = m["verdict"]["by_list"]
    assert by_list["clean"] == common.SUPPORTED and by_list["clean-sface"] != common.SUPPORTED
    assert m["verdict"]["verdict"] == common.INCONCLUSIVE
    assert "depends on the cleaning model" in m["verdict"]["reason"]


def test_missing_features_above_one_percent_make_the_list_inconclusive(tmp_path):
    root = tmp_path / "missing"
    world = make_quality_world(root)
    build_quality_lists(root, world)
    from bharatface.vision import alignment

    val_punch = [
        r
        for r in world["catalog"].to_pylist()
        if r["role"] == "punch" and r["pid"] in _val_pids(world)
    ]
    for r in val_punch[: int(0.03 * len(val_punch))]:
        alignment.crop_path(root, r["pid"], r["image_id"], "scrfd").unlink()
    for split in ("train", "val"):
        qf.write(
            root,
            split,
            qf.compute(
                root,
                world["catalog"],
                world["research"],
                world["splits"],
                qf.read_detections(root),
                split,
            ),
        )
    rq3.fit(root, replicates=FIT_REPS)
    _, m = _run(root)
    r = m["results"]["clean"]["arcface_r50@scrfd"]
    assert r["counts"]["excluded_missing_features"] == {"no_crop": 36}
    assert r["counts"]["excluded_share"] == pytest.approx(0.03)
    assert r["excluded_share_above_limit"] is True
    assert r["verdict"] == common.INCONCLUSIVE and "lack a required feature" in r["reason"]
    # every score is still ranked on the same probes
    assert r["counts"]["included_probes"] == r["counts"]["eligible_probes"] - 36


def test_acquisition_and_enrolment_failures_are_counted_not_labelled(tmp_path):
    root = tmp_path / "fta"
    world = _lab(root, fit=False)
    from bharatface.store import embeddings as store

    st = store.open_store(store.store_dir(root, "arcface_r50", "scrfd"))
    tables, _ = protocols.load(root, "val", "clean")
    full = qs.p1_scores(tables["P1"], st)
    rows = tables["P1"].to_pylist()
    probe = next(r for r in rows if r["side"] == "probe")
    reg = next(r for r in rows if r["side"] == "reference" and r["pid"] != probe["pid"])
    keep = [
        k
        for k, r in enumerate(st.index.to_pylist())
        if r["image_id"] not in (probe["image_id"], reg["image_id"])
    ]
    store.write(
        store.store_dir(root, "arcface_r50", "scrfd"),
        st.index.take(keep),
        np.asarray(st.vectors)[keep],
        st.meta,
    )
    s = qs.p1_scores(tables["P1"], store.open_store(store.store_dir(root, "arcface_r50", "scrfd")))
    assert s.counts["failure_to_acquire"] == 1
    assert s.counts["failure_to_enrol"] == 12  # that person's acquired punches
    assert s.counts["eligible"] == full.counts["eligible"] - 13
    assert len(s.genuine) == len(s.image_id) == s.counts["eligible"]
    assert len(set(s.image_id)) == len(s.image_id)  # one label per probe
    assert world  # silence unused


def test_forget_reaches_the_feature_tables_and_the_study_then_refuses(tmp_path):
    root = tmp_path / "forget"
    world = _lab(root)
    pid = next(r["pid"] for r in world["splits"].to_pylist() if r["split"] == "train")
    result = forget.forget(root, pid, confirm=True)
    assert result.rows_removed["quality/features-*.parquet"] == 12
    remaining = pq.read_table(qf.table_path(root, "train")).column("pid").to_pylist()
    assert pid not in remaining
    with pytest.raises(qf.FeatureError, match="no longer matches"):
        qf.load(root, "train")
    with pytest.raises((qf.FeatureError, protocols.ProtocolError, common.StudyError)):
        _run(root)


def test_models_fitted_before_the_appendix_are_accepted_only_if_bound_by_hash():
    plan = plan_rq3.load()
    old_hash = "a" * 64
    payload = {"plan_sha256": old_hash, "sha256": "b" * 64}
    bound = {
        **plan,
        "rq3": {
            **plan["rq3"],
            "precision_appendix": {
                "status": "complete",
                "models_fitted_under_plan_sha256": old_hash,
                "values": {"arcface_r50@scrfd/clean": {"model_sha256": "b" * 64}},
            },
        },
    }
    assert rq3.plan_matches(payload, "arcface_r50@scrfd", "clean", bound)
    assert not rq3.plan_matches(payload, "arcface_r50@scrfd", "clean-sface", bound)
    assert not rq3.plan_matches(
        {**payload, "sha256": "c" * 64}, "arcface_r50@scrfd", "clean", bound
    )
    assert not rq3.plan_matches(
        {**payload, "plan_sha256": "d" * 64}, "arcface_r50@scrfd", "clean", bound
    )
    pending = {
        **bound,
        "rq3": {
            **bound["rq3"],
            "precision_appendix": {**bound["rq3"]["precision_appendix"], "status": "pending"},
        },
    }
    assert not rq3.plan_matches(payload, "arcface_r50@scrfd", "clean", pending)
    # Appendix pending (the A106 fitting workflow): the current plan hash is accepted.
    assert rq3.plan_matches({"plan_sha256": plan["sha256"]}, "sface@scrfd", "raw", pending)
    # MEDIUM-1: once the appendix is complete, the current plan hash is no route
    # around the model-hash binding (was: accepted with no model hash at all).
    assert not rq3.plan_matches({"plan_sha256": plan["sha256"]}, "sface@scrfd", "raw", plan)


def _completed(appendix_change):
    """The real plan with a completed appendix changed by ``appendix_change`` (test only)."""
    plan = plan_rq3.load()
    appendix = {**plan["rq3"]["precision_appendix"]}
    appendix_change(appendix)
    return {**plan, "rq3": {**plan["rq3"], "precision_appendix": appendix}}


def test_a_model_refitted_after_the_appendix_is_refused_even_with_the_current_plan_hash():
    """MEDIUM-1: a refit made now records the current plan hash; its model hash is
    not the bound one, so it is refused - for every pipeline and list of the real
    appendix."""
    plan = plan_rq3.load()
    assert plan_rq3.appendix_complete(plan)
    for key, entry in plan["rq3"]["precision_appendix"]["values"].items():
        pipeline, variant = key.split("/")
        refit = {"plan_sha256": plan["sha256"], "sha256": "e" * 64}
        assert refit["sha256"] != entry["model_sha256"]
        assert not rq3.plan_matches(refit, pipeline, variant, plan)
        # even a refit that happened to reproduce the bound model hash is refused if it
        # carries the current plan hash: the binding is the exact (model, plan) pair
        same = {"plan_sha256": plan["sha256"], "sha256": entry["model_sha256"]}
        assert not rq3.plan_matches(same, pipeline, variant, plan)


def test_the_bound_frozen_models_are_accepted_by_their_appendix_hashes():
    """The real appendix's own bindings: a model with exactly its entry's hash and the
    recorded fitting plan hash is accepted, for all six pipeline/list entries."""
    plan = plan_rq3.load()
    appendix = plan["rq3"]["precision_appendix"]
    assert len(appendix["values"]) == 6
    for key, entry in appendix["values"].items():
        pipeline, variant = key.split("/")
        model = {
            "plan_sha256": appendix["models_fitted_under_plan_sha256"],
            "sha256": entry["model_sha256"],
        }
        assert rq3.plan_matches(model, pipeline, variant, plan)
        other = next(k for k in appendix["values"] if k != key)
        assert not rq3.plan_matches(model, *other.split("/"), plan)  # bound to its own entry


@pytest.mark.parametrize(
    "change",
    [
        lambda a: a.update(values={}),  # no entry for the model
        lambda a: a.update(values={"arcface_r50@scrfd/clean": "not a mapping"}),
        lambda a: a.update(values={"arcface_r50@scrfd/clean": {}}),  # no model_sha256
        lambda a: a.update(values={"arcface_r50@scrfd/clean": {"model_sha256": "B" * 64}}),
        lambda a: a.update(values={"arcface_r50@scrfd/clean": {"model_sha256": "b" * 63}}),
        lambda a: a.update(values={"arcface_r50@scrfd/clean": {"model_sha256": None}}),
        lambda a: a.pop("models_fitted_under_plan_sha256"),
        lambda a: a.update(models_fitted_under_plan_sha256="a" * 63),
        lambda a: a.update(models_fitted_under_plan_sha256=7),
    ],
)
def test_a_missing_or_malformed_appendix_binding_refuses(change):
    def base(a):
        a.update(
            status="complete",
            models_fitted_under_plan_sha256="a" * 64,
            values={"arcface_r50@scrfd/clean": {"model_sha256": "b" * 64}},
        )
        change(a)

    plan = _completed(base)
    for model in (
        {"plan_sha256": "a" * 64, "sha256": "b" * 64},
        {"plan_sha256": "a" * 63, "sha256": "b" * 63},
        {"plan_sha256": "A" * 64, "sha256": "B" * 64},
        {"plan_sha256": None, "sha256": None},
        {"plan_sha256": plan["sha256"], "sha256": "b" * 64},
    ):
        assert not rq3.plan_matches(model, "arcface_r50@scrfd", "clean", plan)
    # control: the unchanged binding accepts the exact pair (guards the parametrisation)
    control = _completed(
        lambda a: a.update(
            status="complete",
            models_fitted_under_plan_sha256="a" * 64,
            values={"arcface_r50@scrfd/clean": {"model_sha256": "b" * 64}},
        )
    )
    assert rq3.plan_matches(
        {"plan_sha256": "a" * 64, "sha256": "b" * 64}, "arcface_r50@scrfd", "clean", control
    )


@pytest.mark.parametrize(
    "model_sha, fitted_under",
    [(None, None), ("b" * 63, "a" * 63), ("", ""), ("B" * 64, "A" * 64)],
)
def test_a_malformed_binding_never_accepts_a_model_that_merely_equals_it(model_sha, fitted_under):
    """Both binding fields malformed and equal to the model's own fields: only the
    well-formedness check refuses it (equality alone would accept it)."""

    def change(a):
        a.update(status="complete", values={"arcface_r50@scrfd/clean": {"model_sha256": model_sha}})
        if fitted_under is None:
            a.pop("models_fitted_under_plan_sha256", None)
        else:
            a["models_fitted_under_plan_sha256"] = fitted_under

    plan = _completed(change)
    model = {"plan_sha256": fitted_under, "sha256": model_sha}
    assert not rq3.plan_matches(model, "arcface_r50@scrfd", "clean", plan)


def test_a_refit_lab_model_is_refused_by_the_real_appendix(supported_lab):
    """MEDIUM-1 end to end: the synthetic lab's models were fitted under the current
    plan hash; without a test binding the real completed appendix refuses them."""
    root, _, _, _ = supported_lab
    with pytest.raises(common.StudyError, match="fitted under another RQ3 plan"):
        rq3.run(root, replicates=10, require_appendix=False, lists=["clean"])
    with pytest.raises(common.StudyError, match="fitted under another RQ3 plan"):
        rq3.run(root, replicates=10, lists=["clean"])  # the gated path, appendix complete
