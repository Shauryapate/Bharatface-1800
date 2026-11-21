"""The phase-8 CLI on synthetic worlds: quality plan / features / fit and study rq3."""

from __future__ import annotations

import json

import pytest
from conftest_quality import build_quality_lists, make_quality_world
from test_quality import bound_appendix

from bharatface.cli import main
from bharatface.privacy import access_log
from bharatface.studies import plan_rq3
from bharatface.studies import quality as rq3


def _lab(tmp_path, monkeypatch, capsys, status="final"):
    private = tmp_path / "private"
    world = make_quality_world(private, train=80, val=60, punches=10)
    build_quality_lists(private, world, status=status)
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(private))

    def run(*argv):
        code = main(list(argv))
        captured = capsys.readouterr()
        try:
            return code, json.loads(captured.out), captured.out, captured.err
        except json.JSONDecodeError:
            return code, {}, captured.out, captured.err

    return private, world, run


def test_quality_plan_needs_no_private_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(tmp_path / "missing"))
    assert main(["quality", "plan"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sha256"] == plan_rq3.PLAN_SHA256
    assert out["precision_appendix"] == "complete"
    assert out["pipelines"]["primary"] == "arcface_r50@scrfd"


@pytest.mark.parametrize(
    "argv",
    [
        ["quality", "features", "--split", "test"],
        ["quality", "fit", "--split", "test"],
        ["study", "rq3", "--split", "test"],
    ],
)
def test_the_test_split_is_refused_before_the_private_folder_is_opened(
    tmp_path, monkeypatch, capsys, argv
):
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(tmp_path / "missing"))
    assert main(argv) == 1
    err = capsys.readouterr().err
    assert "ProtocolError" in err and "reserved" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["quality", "features", "--split", "train"],
        ["quality", "fit"],
        ["study", "rq3"],
    ],
)
def test_every_quality_command_waits_for_phase6(tmp_path, monkeypatch, capsys, argv):
    _, _, run = _lab(tmp_path, monkeypatch, capsys, status="provisional")
    code, _, _, err = run(*argv)
    assert code == 1 and "phase 6 is not complete" in err


def test_fit_refuses_validation(tmp_path, monkeypatch, capsys):
    _, _, run = _lab(tmp_path, monkeypatch, capsys)
    code, _, _, err = run("quality", "fit", "--split", "val")
    assert code == 1 and "'train' split only" in err


def test_quality_commands_end_to_end(tmp_path, monkeypatch, capsys):
    private, world, run = _lab(tmp_path, monkeypatch, capsys)
    pids = set(world["splits"].column("pid").to_pylist())

    for split in ("train", "val"):
        code, out, text, _ = run("quality", "features", "--split", split)
        assert code == 0 and out["with_features"] == out["probes"] > 0
        assert not any(p in text for p in pids) and "img-" not in text

    code, out, text, _ = run("quality", "fit", "--bootstrap", "30", "--quiet")
    assert code == 0 and len(out["models"]) == 6
    assert not any(p in text for p in pids) and "img-" not in text
    for pipeline in ("arcface_r50@scrfd", "sface@scrfd"):
        for variant in ("raw", "clean", "clean-sface"):
            assert rq3.model_path(private, pipeline, variant).is_file()

    with monkeypatch.context() as m:
        m.setattr(plan_rq3, "appendix_complete", lambda plan: False)
        code, _, _, err = run("study", "rq3", "--bootstrap", "50")
        assert code == 1 and "appendix is pending" in err

    # MEDIUM-1: the real completed appendix binds six exact models; these synthetic
    # ones, fitted under the current plan hash, are refused on the gated CLI path.
    code, _, _, err = run("study", "rq3", "--bootstrap", "50", "--lists", "clean")
    assert code == 1 and "fitted under another RQ3 plan" in err

    with bound_appendix(private):  # TEST ONLY: the appendix bound to these models
        code, out, text, _ = run(
            "study", "rq3", "--bootstrap", "50", "--lists", "clean,clean-sface"
        )
    assert code == 0, text
    assert out["verdict"]["pipeline"] == "arcface_r50@scrfd"
    assert set(out["verdict"]["by_list"]) == {"clean", "clean-sface"}
    assert not any(p in text for p in pids) and "img-" not in text

    actions = [e["action"] for e in access_log.read(private)]
    for expected in (
        "quality-features-start",
        "quality-features-end",
        "quality-fit-start",
        "quality-fit-end",
        "study-rq3-start",
        "study-rq3-end",
    ):
        assert expected in actions
    logged = [e for e in access_log.read(private) if e["action"].startswith(("quality", "study"))]
    assert all(e.get("split") in ("train", "val") for e in logged)
