"""The phase-6 CLI end to end on the synthetic sandbox; output is aggregates only."""

from __future__ import annotations

import io
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bharatface.cli import main
from bharatface.noise import audit, review
from bharatface.privacy import credentials


@pytest.fixture
def lab(tmp_path, monkeypatch, capsys):
    root = tmp_path / "sandbox"

    def run(*argv):
        code = main(list(argv))
        out = capsys.readouterr().out
        try:
            return code, json.loads(out)
        except json.JSONDecodeError:
            return code, {"_raw": out}

    code, created = run("review", "sandbox", "--out", str(root))
    assert code == 0 and created["identities"] == 40
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(root))
    return {"root": root, "run": run}


def test_sandbox_refuses_a_non_empty_folder(lab, capsys):
    assert main(["review", "sandbox", "--out", str(lab["root"])]) == 1
    assert "new or empty" in capsys.readouterr().err


def test_audit_qa_queue_status_freeze(lab):
    run, root = lab["run"], lab["root"]
    code, meta = run("noise", "audit")
    assert code == 0 and meta["summary"]["identities_judged"] == 40
    images, identities, _, _ = audit.read(root)
    flagged = [r["pid"] for r in identities.to_pylist() if r["flagged"]]
    qa_rows = [{"pid": p, "category": "wrong_person"} for p in flagged] + [
        {"pid": r["pid"], "category": "wrong_person"}
        for r in identities.to_pylist()
        if not r["flagged"]
    ][:5]
    pq.write_table(pa.Table.from_pylist(qa_rows), root / "qa_labels.parquet")
    code, result = run("noise", "qa")
    assert code == 0 and result["identity_problem_labels"]["identities"] == 12

    code, queue = run(
        "review", "queue", "--size", "20", "--controls", "4", "--pairs", "2", "--replace"
    )
    assert code == 0 and queue["items"] >= 8
    code, status = run("review", "status")
    assert code == 0 and status["progress"]["decided"] == 0 and status["complete"] is False
    code, frozen = run("noise", "freeze")
    assert code == 0 and frozen["status"] == "provisional"
    code, proto = run("protocols", "build", "--split", "val", "--list", "clean")
    assert code == 0 and proto["variant"] == "clean"
    code, listed = run("protocols", "status")
    assert "val-clean" in listed["protocols"]


def test_set_password_from_stdin(lab, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("a sufficiently long passphrase\n"))
    code, out = lab["run"]("review", "set-password", "--password-stdin")
    assert code == 0 and out["password"] == "set"
    assert credentials.verify(lab["root"], "a sufficiently long passphrase")


def test_a_weak_password_is_a_clean_error(lab, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("short\n"))
    assert main(["review", "set-password", "--password-stdin"]) == 1
    assert capsys.readouterr().err.startswith("CredentialError:")


def test_mismatched_interactive_entries_change_nothing(lab, monkeypatch):
    answers = iter(["first long passphrase", "second long passphrase"])
    monkeypatch.setattr("getpass.getpass", lambda _prompt="": next(answers))
    assert main(["review", "set-password"]) == 1
    assert not credentials.is_set(lab["root"])


def test_no_noise_command_prints_an_identifier(lab, capsys):
    root = lab["root"]
    capsys.readouterr()
    for argv in (
        ["noise", "audit"],
        ["review", "queue", "--replace"],
        ["review", "status"],
        ["noise", "freeze"],
    ):
        main(argv)
    out = capsys.readouterr()
    text = out.out + out.err
    images, identities, _, _ = audit.read(root)
    for pid in identities.column("pid").to_pylist():
        assert pid not in text
    for image_id in images.column("image_id").to_pylist():
        assert image_id not in text
    assert str(root) not in text
    assert len(review.Queue(root)) > 0
