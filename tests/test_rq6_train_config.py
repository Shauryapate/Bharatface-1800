"""The RQ6 training-only configuration: every value checked against its frozen source.

The configuration exists so R0 and R1 need no plan file (A110). That only holds
if its values really are the frozen ones, so this file compares each against the
frozen RQ6 and RQ3 plans, the code constants and ``vision/models.yaml``, and
checks that it carries nothing from or about another split.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml

from bharatface.fusion import model as fm
from bharatface.fusion import thinning as th
from bharatface.quality import features as qf
from bharatface.studies import fusion as rq6
from bharatface.studies import plan_rq3, plan_rq6
from bharatface.studies import quality as rq3
from bharatface.studies.plan import PlanError

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "src" / "bharatface" / "studies" / plan_rq6.TRAIN_CONFIG_FILE
# The P1/P2 content hashes printed by the owner-approved phase-8 R1
# 'protocols build --split train' runs of 2026-11-15 (provenance: A110).
R1_P2 = {
    "train": "4048c3b83a049a73c13a68bdd5ab7f8c794a8c0f7d646dce21c726a8872121f5",
    "train-clean": "c0e6220339a331dbe3e406e9f5805db7ddd5f45d77bd98c273652f7ef79c4fc1",
    "train-clean-sface": "f5f0d82b171c01fec27f6fdc3db6bc382f8389f17f508a209d00c62a9dc4a14b",
}


@pytest.fixture(scope="module")
def cfg():
    return plan_rq6.load_training()


@pytest.fixture(scope="module")
def plan():
    return plan_rq6.load()


def test_configuration_is_frozen_and_versioned(cfg):
    assert cfg["sha256"] == plan_rq6.TRAIN_CONFIG_SHA256
    assert cfg["version"] == plan_rq6.TRAIN_CONFIG_VERSION == "rq6-train/v1"
    assert cfg["train_split"] == "train"


def test_a_changed_configuration_is_refused(monkeypatch):
    plan_rq6.load_training.cache_clear()
    monkeypatch.setattr(plan_rq6, "TRAIN_CONFIG_SHA256", "0" * 64)
    with pytest.raises(PlanError, match="frozen hash"):
        plan_rq6.load_training()
    plan_rq6.load_training.cache_clear()  # the real constant is restored at teardown


def test_the_plan_pins_this_configuration(cfg, plan):
    pinned = plan["rq6"]["inputs"]["embeddings"]["training_config"]
    assert pinned["file"] == plan_rq6.TRAIN_CONFIG_FILE
    assert pinned["sha256"] == cfg["sha256"]


def test_both_plan_files_ship_with_the_package():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    package = data["tool"]["setuptools"]["package-data"]["bharatface.studies"]
    assert {plan_rq6.TRAIN_CONFIG_FILE, "plan_rq6.yaml"} <= set(package)


# --------------------------------------------------------------- frozen-plan mapping


def test_top_level_values_come_from_the_rq6_plan(cfg, plan):
    assert cfg["train_split"] == plan["train_split"]
    assert cfg["operating_point_fmr"] == plan["operating_point_fmr"]
    assert cfg["bootstrap"] == plan["bootstrap"]
    assert cfg["pipelines"] == [
        plan["rq6"]["pipelines"]["primary"],
        plan["rq6"]["pipelines"]["secondary"],
    ]
    assert list(cfg["lists"]) == plan["rq6"]["lists"]["report"]


def test_list_hashes_are_the_frozen_training_pins(cfg, plan):
    pinned = plan["rq6"]["inputs"]["train_lists"]
    for variant, entry in cfg["lists"].items():
        assert entry["p1_sha256"] == pinned[entry["directory"]], variant
        assert entry["p2_sha256"] == R1_P2[entry["directory"]], variant
        for key in ("p1_sha256", "p2_sha256"):
            assert re.fullmatch(r"[0-9a-f]{64}", entry[key])
    p2 = {e["p2_sha256"] for e in cfg["lists"].values()}
    assert len(p2) == 3 and not p2 & {e["p1_sha256"] for e in cfg["lists"].values()}


def test_features_come_from_the_frozen_plans(cfg, plan):
    assert (
        cfg["features"]["sha256"] == plan["rq6"]["inputs"]["features"]["tables"]["features-train"]
    )
    rq3_plan = plan_rq3.load()
    assert cfg["features"]["version"] == rq3_plan["rq3"]["features"]["version"]
    assert cfg["features"]["version"] == qf.FEATURE_VERSION
    names = tuple(cfg["features"]["names"])
    assert names == qf.family_features(rq3_plan["rq3"]["models"]["M-primary"])
    assert names == rq3.model_features(rq3_plan)["M-primary"]
    assert len(names) == 17


def test_weights_are_the_pins_of_the_model_registry(cfg):
    models = yaml.safe_load((ROOT / "src" / "bharatface" / "vision" / "models.yaml").read_bytes())
    registry_of = {"sface": "sface_2021dec", "arcface_r50": "arcface_r50"}
    for pipeline in cfg["pipelines"]:
        spec = cfg["stores"][pipeline]
        entry = models[registry_of[spec["model"]]]
        assert spec["weights_file"] == entry["file"]
        assert spec["weights_sha256"] == entry["sha256"]
        assert spec["directory"] == f"{spec['model']}__{cfg['stores']['crops']}__train"


def test_fitting_constants_match_the_plan_and_the_code(cfg, plan):
    fit, rq6_plan = cfg["fit"], plan["rq6"]
    assert fit["lambda_grid"] == rq6_plan["optimiser"]["lambda_grid"]
    assert fit["calibration"]["epsilon"] == rq6_plan["calibration"]["epsilon"]
    o = fit["optimiser"]
    assert (o["tolerance"], o["max_iterations"]) == (fm.TOL, fm.MAX_ITERATIONS)
    assert (o["eta_bound"], o["log_b_bound"]) == (fm.ETA_BOUND, fm.LOG_B_BOUND)
    assert (o["armijo"], o["min_step"]) == (fm.ARMIJO, fm.T_MIN)
    assert tuple(o["mu_ladder"]) == fm.MU_LADDER
    assert (fit["thinning"]["tail_share"], fit["thinning"]["keep_mod"]) == (
        th.TAIL_SHARE,
        th.KEEP_MOD,
    )
    assert fit["thinning"]["salt"] == th.IMP_SALT
    assert (fit["folds"]["n"], fit["folds"]["salt"]) == (th.N_FOLDS, th.FOLD_SALT)
    assert fit["model_selection"]["minimum_usable"] == rq6.MIN_USABLE
    assert fit["precision"] == "training_side_only"


def test_config_constants_drive_the_fitting_config(cfg):
    c = rq6.Config.from_training(cfg)
    fit = cfg["fit"]
    assert c.fmr == cfg["operating_point_fmr"]
    assert c.lambdas == tuple(fit["lambda_grid"])
    assert c.epsilon == fit["calibration"]["epsilon"]
    assert c.sensitivity == tuple(fit["calibration"]["sensitivity"])
    assert c.min_fold_impostors == fit["model_selection"]["min_fold_impostors"]
    assert (c.min_outer, c.min_inner_for_q) == (
        fit["calibration"]["min_outer_folds"],
        fit["calibration"]["min_inner_folds"],
    )
    rq6.check_constants(cfg)


def test_a_constant_that_drifts_from_the_code_is_refused(cfg):
    import copy

    bad = copy.deepcopy(cfg)
    bad["fit"]["optimiser"]["tolerance"] = 1e-6
    with pytest.raises(Exception, match=rq6.CODE_CONSTANTS):
        rq6.check_constants(bad)


def test_rq3_training_evidence_is_the_frozen_appendix(cfg):
    values = plan_rq3.load()["rq3"]["precision_appendix"]["values"]
    assert set(cfg["rq3_training_evidence"]) == set(values)
    for key, entry in cfg["rq3_training_evidence"].items():
        assert set(entry) == {
            "training_probes",
            "training_people",
            "training_failures",
            "training_failing_people",
        }
        for field, value in entry.items():
            assert value == values[key][field], f"{key}/{field}"


# --------------------------------------------------------------- isolation


def test_the_configuration_carries_nothing_about_another_split():
    text = CONFIG_PATH.read_text()
    words = set(re.findall(r"[a-z]+", text.lower()))
    assert not words & {"val", "validation", "test", "projected", "study"}
    plan = plan_rq6.load()
    forbidden = {
        plan["rq6"]["inputs"]["features"]["tables"]["features-val"],
        plan["rq6"]["reproduction_gate"]["reference_metrics_sha256"],
        plan["rq6"]["reproduction_gate"]["reference_run"],
        str(plan_rq3.load()["rq3"]["precision_appendix"]["validation_people"]),
        *plan["rq6"]["inputs"]["exclusions"].values(),
    }
    for value in forbidden:
        assert value not in text, value
    assert "features-train" in text  # the training table is named


def test_every_configuration_key_is_training_only(cfg):
    assert set(cfg) == {
        "version",
        "train_split",
        "operating_point_fmr",
        "bootstrap",
        "pipelines",
        "lists",
        "features",
        "stores",
        "fit",
        "rq3_training_evidence",
        "sha256",
    }
    flat = yaml.safe_dump({k: v for k, v in cfg.items() if k != "sha256"})
    assert "val" not in re.findall(r"[a-z]+", flat.lower())
