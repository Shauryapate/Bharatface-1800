"""The data-layer CLI, end to end on a synthetic corpus.

The most important assertion in this file is :func:`test_no_command_prints_an_identifier`:
every command's output is what the AI assistant and the terminal see, and
governance rule 1a says that output must contain counts only.
"""

from __future__ import annotations

import json

import pytest
from conftest_data import make_corpus

from bharatface.cli import main
from bharatface.data import catalog, pseudonymise, qa_labels, research_set, splits
from bharatface.privacy import access_log


@pytest.fixture
def lab(tmp_path, monkeypatch, capsys):
    """A configured dataset + private folder, with the CLI pointed at them."""
    dataset = tmp_path / "dataset"
    private = tmp_path / "private"
    facts = make_corpus(dataset)
    monkeypatch.setenv("BF_DATASET_ROOT", str(dataset))
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(private))

    def run(*argv: str) -> tuple[int, dict]:
        code = main(list(argv))
        out = capsys.readouterr().out
        try:
            return code, json.loads(out)
        except json.JSONDecodeError:
            return code, {"_raw": out}

    return {"dataset": dataset, "private": private, "facts": facts, "run": run}


def test_pipeline_runs_in_order(lab):
    run, private, facts = lab["run"], lab["private"], lab["facts"]

    code, payload = run("init-private")
    assert code == 0
    assert payload["permissions"] == "0o700"
    assert payload["pseudonymisation_key"] == "created"

    code, payload = run("catalog", "build", "--quiet")
    assert code == 0
    assert payload["identities"] == len(facts["ids"])
    assert payload["punches"] == facts["punches"]
    assert payload["registrations"] == facts["registrations"]
    assert payload["privacy_guard_denylist_entries"] == len(facts["ids"])
    assert payload["images_by_layout"] == {
        "punch_root": facts["punches"],
        "registered_image": 5,
        "registration": 5,
    }

    code, payload = run("split")
    assert code == 0
    assert sum(payload["counts"].values()) == len(facts["ids"])

    code, payload = run("research-set", "--max-punches", "3")
    assert code == 0
    assert payload["punches"] == len(facts["ids"]) * 3
    assert payload["registrations"] == facts["registrations"]

    code, payload = run("qa-labels")
    assert code == 0
    assert payload["rows_written"] == 4

    code, payload = run("catalog", "status")
    assert code == 0
    assert payload["identities"] == len(facts["ids"])

    code, payload = run("access-log")
    assert code == 0
    assert payload["entries"] >= 6
    assert payload["test_split_reads"] == 0

    for name in (
        catalog.CATALOG_FILE,
        catalog.IDENTITIES_FILE,
        splits.SPLITS_FILE,
        research_set.RESEARCH_SET_FILE,
        qa_labels.QA_LABELS_FILE,
    ):
        assert (private / name).is_file()
        assert (private / name).stat().st_mode & 0o077 == 0


def test_no_command_prints_an_identifier(lab, capsys):
    """Run every read command and scan all output for ids, pids and paths."""
    run, facts, private = lab["run"], lab["facts"], lab["private"]
    run("init-private")
    run("catalog", "build", "--quiet")
    run("split")
    run("research-set")
    run("qa-labels")

    capsys.readouterr()
    for argv in (
        ["info"],
        ["catalog", "status"],
        ["inspect-folders"],
        ["access-log"],
        ["access-log", "--tail", "50"],
        ["split", "--dry-run"],
    ):
        main(argv)
    output = capsys.readouterr().out

    pseud = pseudonymise.Pseudonymiser.from_private_root(private, create=False)
    for employee_id in facts["ids"]:
        assert employee_id not in output, argv
        assert pseud.pid(employee_id) not in output
    assert str(lab["dataset"]) not in output
    assert "punch_photo_" not in output


def test_inspect_folders_reports_the_duplicate_and_the_unknown(lab):
    run = lab["run"]
    run("init-private")
    code, payload = run("inspect-folders")
    assert code == 0

    statuses = {entry["folder"]: entry["status"] for entry in payload["folders"]}
    assert statuses["employee_images_batch_1"] == "suspected_duplicate"
    assert statuses["segregation_face_images (2)"] == "under_inspection"

    comparison = payload["comparisons"][0]
    assert comparison["only_here"] == 0
    assert comparison["identical_contents"] == 35

    overlap = payload["corpus_overlap"][0]
    assert overlap["files_checked"] == 2
    assert overlap["identical_to_an_active_file"] == 1
    # Regression: the CLI once passed an empty id set, so this was always 0.
    assert overlap["its_ids_also_in_the_corpus"] == 1
    assert overlap["unmatched_files_by_extension"] == {".png": 1}


def test_inspect_report_can_be_written_to_a_file(lab, tmp_path):
    run = lab["run"]
    run("init-private")
    out = tmp_path / "reports" / "inspection.json"
    code, _ = run("inspect-folders", "--out", str(out))
    assert code == 0
    assert json.loads(out.read_text())["folders"]


def test_commands_fail_cleanly_without_a_private_folder(lab):
    code, payload = lab["run"]("catalog", "status")
    assert code == 1


def test_forget_is_a_dry_run_by_default(lab):
    run, private, facts = lab["run"], lab["private"], lab["facts"]
    run("init-private")
    run("catalog", "build", "--quiet")
    run("split")

    code, payload = run("forget", "--employee-id", facts["ids"][0])
    assert code == 0
    assert payload["dry_run"] is True
    assert payload["rows_removed"]["catalog.parquet"] == 5
    assert catalog.read_catalog(private).num_rows == 70

    code, payload = run("forget", "--employee-id", facts["ids"][0], "--confirm")
    assert code == 0
    assert payload["dry_run"] is False
    assert catalog.read_catalog(private).num_rows == 65
    assert "pid_prefix" not in payload
    assert len(payload["event_id"]) == 8
    pid = pseudonymise.Pseudonymiser.from_private_root(private, create=False).pid(facts["ids"][0])
    assert payload["event_id"] not in pid


def test_export_gate_through_the_cli(lab, tmp_path):
    run = lab["run"]
    run("init-private")
    source, destination = tmp_path / "out", tmp_path / "public"
    source.mkdir()
    (source / "metrics.json").write_text('{"n_identities": 1800, "fnmr": 0.03}')
    code, payload = run("export", str(source), str(destination))
    assert code == 0 and payload["passed"] is True
    assert (destination / "metrics.json").is_file()

    (source / "small.json").write_text('{"n_identities": 4}')
    code, payload = run("export", str(source), str(destination))
    assert code == 1
    assert any("smaller than 10" in r["rule"] for r in payload["refused"])


def test_export_without_a_catalogue_reports_the_skipped_check(lab, tmp_path):
    run = lab["run"]
    run("init-private")
    source, destination = tmp_path / "out", tmp_path / "public"
    source.mkdir()
    (source / "metrics.json").write_text('{"n_identities": 1800}')
    code, payload = run("export", str(source), str(destination))
    assert code == 0 and payload["known_id_check"] == "skipped: no catalogue"
    assert access_log.read(lab["private"])[-1]["details"]["known_id_check"] == (
        "skipped: no catalogue"
    )


@pytest.mark.parametrize("column", ["pid", "image_id"])
def test_export_refuses_a_catalogue_id_and_never_prints_it(lab, tmp_path, capsys, column):
    run, private = lab["run"], lab["private"]
    run("init-private")
    run("catalog", "build", "--quiet")
    value = catalog.read_catalog(private).column(column)[0].as_py()
    source, destination = tmp_path / "out", tmp_path / "public"
    source.mkdir()
    (source / "metrics.json").write_text('{"n_identities": 1800}')
    (source / "notes.md").write_text(f"worst case: {value[:10]}\n")
    code = main(["export", str(source), str(destination)])
    out = capsys.readouterr()
    payload = json.loads(out.out)
    assert code == 1 and payload["known_id_check"] == "applied"
    assert payload["refused"] == [
        {"file": "notes.md", "rule": "known identifier in content or name"}
    ]
    assert not destination.exists()
    assert value[:8] not in out.out + out.err
    assert value[:8] not in (private / "access.log").read_text()


def test_catalog_build_is_idempotent(lab):
    run = lab["run"]
    run("init-private")
    _, first = run("catalog", "build", "--quiet")
    _, second = run("catalog", "build", "--quiet")
    assert first["images"] == second["images"]
    assert first["identities"] == second["identities"]


def test_catalog_check_through_the_cli(lab):
    run = lab["run"]
    run("init-private")
    run("catalog", "build", "--quiet")
    code, payload = run("catalog", "check")
    assert code == 0
    assert payload["problems"] == 0
    assert payload["overall"] == "note"  # the synthetic identities without registration


def test_export_applies_the_guard_denylist_and_never_prints_the_id(lab, tmp_path, capsys):
    import hashlib
    import hmac

    run, private = lab["run"], lab["private"]
    run("init-private")
    secrets = private / "secrets"
    secrets.mkdir(exist_ok=True)
    key, real_id = b"synthetic-test-key", "48151623"
    (secrets / "id_hmac.key").write_bytes(key)
    (secrets / "id_denylist.txt").write_text(
        hmac.new(key, real_id.encode(), hashlib.sha256).hexdigest() + "\n"
    )
    source, destination = tmp_path / "out", tmp_path / "public"
    source.mkdir()
    (source / "notes.md").write_text(f"see employee {real_id}\n")
    code = main(["export", str(source), str(destination)])
    out = capsys.readouterr()
    payload = json.loads(out.out)
    assert code == 1 and payload["denylist_check"] == "applied"
    assert not destination.exists()
    assert real_id not in out.out + out.err
    assert real_id not in (private / "access.log").read_text()


def test_split_refusal_and_override_through_the_cli(lab):
    run, private = lab["run"], lab["private"]
    run("init-private")
    run("catalog", "build", "--quiet")
    assert run("split")[0] == 0
    frozen = (private / "splits.parquet").read_bytes()
    assert run("split")[0] == 1  # refused: the split exists and is frozen
    assert (private / "splits.parquet").read_bytes() == frozen
    assert run("split", "--dry-run")[0] == 0  # a dry run is never refused
    assert run("split", "--replace-frozen-split")[0] == 0
    details = access_log.read(private)[-1]["details"]
    assert details["replaced_frozen_split"] is True
