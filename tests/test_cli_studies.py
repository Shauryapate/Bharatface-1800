"""The phase-7 CLI on synthetic worlds: plan, gate, sface-list, p4, rq1, rq2, rq4."""

from __future__ import annotations

import hashlib
import json

import pyarrow.parquet as pq
import pytest
from conftest_studies import build_lists, make_study_world, write_detections, write_study_embeddings

from bharatface.cli import main
from bharatface.noise import review
from bharatface.privacy import access_log
from bharatface.studies import plan as study_plan


def _lab(tmp_path, monkeypatch, capsys, status):
    private = tmp_path / "private"
    world = make_study_world(private)
    for k, (model, crops) in enumerate(
        (("arcface_r50", "scrfd"), ("sface", "scrfd"), ("sface", "yunet"))
    ):
        write_study_embeddings(
            private,
            world,
            model=model,
            crops=crops,
            seed=k + 1,
            bad_registration=0.4,
            hard_punch=0.03,
            drift=0.8,
        )
    write_detections(private, world)
    build_lists(private, world, {"clean": set(), "clean-sface": set()}, status)
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(private))

    def run(*argv):
        code = main(list(argv))
        captured = capsys.readouterr()
        try:
            return code, json.loads(captured.out), captured.err
        except json.JSONDecodeError:
            return code, {}, captured.err

    return private, run


def test_study_plan_needs_no_private_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(tmp_path / "missing"))
    assert main(["study", "plan"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sha256"] == study_plan.PLAN_SHA256 and set(out["hypotheses"]) == {
        "rq1",
        "rq2",
        "rq4",
    }


@pytest.mark.parametrize("command", ["rq1", "rq2", "rq4", "p4", "sface-list"])
def test_every_study_command_waits_for_phase6(tmp_path, monkeypatch, capsys, command):
    private, run = _lab(tmp_path, monkeypatch, capsys, "provisional")
    code, _, err = run("study", command)
    assert code == 1 and err.startswith("StudyError:") and "phase 6 is not complete" in err
    assert "Traceback" not in err and not (private / "runs").exists()


def test_the_test_split_is_refused(tmp_path, monkeypatch, capsys):
    _, run = _lab(tmp_path, monkeypatch, capsys, "final")
    code, _, err = run("study", "rq1", "--split", "test")
    assert code == 1 and "phase 11" in err


def _digest(directory):
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(directory.iterdir())}


def test_study_commands_end_to_end(tmp_path, monkeypatch, capsys):
    """The real order: audit, review, final freeze, clean lists, then phase 7."""
    private, run = _lab(tmp_path, monkeypatch, capsys, "final")
    assert run("noise", "audit")[0] == 0
    assert run("review", "queue", "--size", "8", "--controls", "2", "--pairs", "0")[0] == 0
    q = review.Queue(private)
    for number in sorted(q.items):
        review.record(private, q, number, "cannot_tell", [])
    code, frozen, _ = run("noise", "freeze")
    assert code == 0 and frozen["status"] == "final"
    assert run("protocols", "build", "--list", "clean")[0] == 0
    phase6 = {d: _digest(private / d) for d in ("noise", "review")}

    code, out, err = run("study", "sface-list")
    assert code == 0, err
    assert out["pipeline"] == "sface@scrfd" and out["exclusions"]["status"] == "final"
    code, out, err = run("study", "p4")
    assert code == 0, err
    assert set(out["P4"]) == {"raw", "clean", "clean-sface"}
    for rq in ("rq1", "rq2", "rq4"):
        code, out, err = run("study", rq, "--bootstrap", "20", "--quiet")
        assert code == 0, err
        assert out["verdict"]["verdict"] in ("supported", "not supported", "inconclusive")
        assert (private / "runs" / out["run"] / "report.md").is_file()
    assert {d: _digest(private / d) for d in ("noise", "review")} == phase6
    actions = [e["action"] for e in access_log.read(private)]
    for a in ("study-sface-list", "study-p4", "study-rq1-start", "study-rq1-end", "study-rq4-end"):
        assert a in actions
    printed = json.dumps(out)
    for r in pq.read_table(private / "catalog.parquet").to_pylist():
        assert r["pid"] not in printed and r["image_id"] not in printed
