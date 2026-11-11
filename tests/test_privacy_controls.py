"""Access log, export gate and erasure."""

from __future__ import annotations

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest_data import image_name

from bharatface.privacy import access_log, export, forget


@pytest.fixture
def private(tmp_path):
    root = tmp_path / "private"
    root.mkdir()
    return root


# --------------------------------------------------------------------- access log


def test_log_line_is_json_and_appends(private):
    access_log.record(private, "catalog-build", dataset_read=True, details={"images": 52_881})
    access_log.record(private, "split", details={"identities": 1_800})
    entries = access_log.read(private)
    assert len(entries) == 2
    assert entries[0]["action"] == "catalog-build"
    assert entries[0]["dataset_read"] is True
    assert entries[0]["details"]["images"] == 52_881


def test_log_file_is_owner_only(private):
    access_log.record(private, "x")
    assert (private / access_log.LOG_FILE).stat().st_mode & 0o077 == 0


@pytest.mark.parametrize(
    "details",
    [
        {"pid": "abcdef0123456789"},
        {"employee_id": "123456"},
        {"path": "/home/someone/dataset/batch1/123456/punch.jpeg"},
        {"rel_path": "batch1/123456"},
    ],
)
def test_identifying_keys_are_dropped(private, details):
    line = access_log.record(private, "x", details=details)
    for value in details.values():
        assert value not in line


def test_identifier_like_strings_are_redacted(private):
    line = access_log.record(private, "x", details={"note": "folder 123456 looked odd"})
    assert "123456" not in line
    assert "<redacted>" in line


def test_nested_values_are_scrubbed(private):
    line = access_log.record(private, "x", details={"inner": {"pid": "deadbeef", "n": 5}})
    assert "deadbeef" not in line
    assert '"n":5' in line


def test_summary_counts_test_split_reads(private):
    access_log.record(private, "metrics", split="val")
    access_log.record(private, "metrics", split="test")
    access_log.record(private, "metrics", split="test")
    summary = access_log.summary(private)
    assert summary["entries"] == 3
    assert summary["test_split_reads"] == 2
    assert summary["by_action"] == {"metrics": 3}


def test_reading_an_absent_log_is_not_an_error(tmp_path):
    assert access_log.read(tmp_path / "nothing") == []
    assert access_log.summary(tmp_path / "nothing")["entries"] == 0


# --------------------------------------------------------------------- export gate


@pytest.mark.parametrize("suffix", [".npy", ".parquet", ".jpeg", ".png", ".onnx", ".zip", ".db"])
def test_blocked_file_types(tmp_path, suffix):
    file = tmp_path / f"results{suffix}"
    file.write_bytes(b"aggregate numbers only, honestly")
    assert export.check_file(file, file.read_bytes())


@pytest.mark.parametrize(
    ("suffix", "content"),
    [
        (".json", '{"fnmr": 0.03}'),
        (".csv", "metric,value\nfnmr,0.03\n"),
        (".md", "| metric | value |\n| fnmr | 0.03 |\n"),
        (".txt", "fnmr 0.03"),
        (".yaml", "fnmr: 0.03\n"),
    ],
)
def test_allowed_file_types(tmp_path, suffix, content):
    file = tmp_path / f"results{suffix}"
    file.write_text(content)
    assert export.check_file(file, file.read_bytes()) == []


def test_renamed_binary_is_caught(tmp_path):
    file = tmp_path / "results.csv"
    file.write_bytes(b"\x93NUMPY\x01\x00\x00\x00evil")
    assert "binary content" in export.check_file(file, file.read_bytes())


def test_small_group_in_json_is_refused(tmp_path):
    file = tmp_path / "metrics.json"
    file.write_text(json.dumps({"batch": "A", "n_identities": 7, "fnmr": 0.02}))
    rules = export.check_file(file, file.read_bytes())
    assert any("smaller than 10 identities" in r for r in rules)


def test_group_of_ten_is_allowed(tmp_path):
    file = tmp_path / "metrics.json"
    file.write_text(json.dumps({"n_identities": 10, "fnmr": 0.02}))
    assert export.check_file(file, file.read_bytes()) == []


def test_zero_identities_is_allowed(tmp_path):
    file = tmp_path / "metrics.json"
    file.write_text(json.dumps({"n_identities": 0}))
    assert export.check_file(file, file.read_bytes()) == []


def test_small_group_nested_in_a_list_is_refused(tmp_path):
    file = tmp_path / "metrics.json"
    file.write_text(json.dumps({"rows": [{"bin": "0-7d", "identities": 3}]}))
    assert any("smaller than 10" in r for r in export.check_file(file, file.read_bytes()))


def test_small_group_in_csv_column_is_refused(tmp_path):
    file = tmp_path / "table.csv"
    file.write_text("bin,n_identities,fnmr\n0-7d,42,0.02\n8-30d,4,0.05\n")
    assert any("column 'n_identities'" in r for r in export.check_file(file, file.read_bytes()))


def test_other_small_numbers_are_not_confused_with_group_sizes(tmp_path):
    file = tmp_path / "table.csv"
    file.write_text("bin,n_identities,errors\n0-7d,42,3\n")
    assert export.check_file(file, file.read_bytes()) == []


def test_dataset_filename_in_content_is_refused(tmp_path):
    file = tmp_path / "notes.md"
    file.write_text("the odd one was " + image_name("punch", 1_740_000_000_000, "123456"))
    assert any("image filename" in r for r in export.check_file(file, file.read_bytes()))


def test_identifier_in_the_file_name_is_refused(tmp_path):
    file = tmp_path / "identity_123456.json"
    file.write_text("{}")
    assert any("file name" in r for r in export.check_file(file, file.read_bytes()))


def test_export_copies_nothing_when_one_file_fails(tmp_path):
    source, destination = tmp_path / "src", tmp_path / "dst"
    source.mkdir()
    (source / "good.json").write_text('{"fnmr": 0.03}')
    (source / "bad.npy").write_bytes(b"array")
    result = export.export(source, destination)
    assert not result.ok
    assert not destination.exists()


def test_export_copies_when_everything_passes(tmp_path):
    source, destination = tmp_path / "src", tmp_path / "dst"
    (source / "sub").mkdir(parents=True)
    (source / "a.json").write_text('{"fnmr": 0.03}')
    (source / "sub" / "b.csv").write_text("metric,value\neer,0.024\n")
    result = export.export(source, destination)
    assert result.ok
    assert (destination / "a.json").is_file()
    assert (destination / "sub" / "b.csv").is_file()


# --------------------------------------------------------------------- forget


def _tables(private, pid: str) -> None:
    for name, column in forget.PID_TABLES:
        table = pa.table({column: [pid, "other1", "other2"], "n": [1, 2, 3]})
        pq.write_table(table, private / name)


def test_forget_dry_run_changes_nothing(private):
    _tables(private, "target")
    crops = private / "crops" / "target"
    crops.mkdir(parents=True)
    (crops / "0.npy").write_bytes(b"x" * 100)

    result = forget.forget(private, "target")
    assert result.dry_run is True
    assert result.total_rows == len(forget.PID_TABLES)
    assert result.files_removed == 1
    assert crops.is_dir()
    assert pq.read_table(private / "catalog.parquet").num_rows == 3


def test_forget_with_confirm_removes_rows_and_files(private):
    _tables(private, "target")
    crops = private / "crops" / "target"
    crops.mkdir(parents=True)
    (crops / "0.npy").write_bytes(b"x" * 100)

    result = forget.forget(private, "target", confirm=True)
    assert result.dry_run is False
    assert not crops.exists()
    for name, column in forget.PID_TABLES:
        values = pq.read_table(private / name).column(column).to_pylist()
        assert "target" not in values
        assert len(values) == 2


def test_forget_logs_without_the_pid(private):
    _tables(private, "abcdef0123456789")
    forget.forget(private, "abcdef0123456789", confirm=True)
    entries = access_log.read(private)
    text = json.dumps(entries)
    assert "abcdef0123456789" not in text
    assert entries[-1]["action"] == "forget"
    assert entries[-1]["details"]["pid_prefix"] == "abcd"


def test_forget_touches_only_the_private_folder(private, tmp_path):
    outside = tmp_path / "dataset" / "batch1"
    outside.mkdir(parents=True)
    (outside / "keep.jpeg").write_bytes(b"raw data")
    _tables(private, "target")
    forget.forget(private, "target", confirm=True)
    assert (outside / "keep.jpeg").is_file()


def test_forget_on_an_unknown_pid_is_a_no_op(private):
    _tables(private, "target")
    result = forget.forget(private, "nobody", confirm=True)
    assert result.total_rows == 0
    assert result.files_removed == 0


def test_forget_requires_the_private_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        forget.forget(tmp_path / "missing", "target")


@pytest.mark.parametrize(
    ("payload", "refused"),
    [
        ({"identities_without_registration": 3}, True),  # regression: was allowed
        ({"identities_in_several_folders": 3}, True),
        ({"n_people": 2}, True),
        ({"employee_count": 9}, True),
        ({"identities_at_the_cap": 532}, False),
        ({"labelled_identities": 108}, False),
        ({"rows": 3}, False),  # not a count of people
        ({"duplicate_images": 16}, False),
    ],
)
def test_any_key_that_counts_people_is_guarded(tmp_path, payload, refused):
    file = tmp_path / "summary.json"
    file.write_text(json.dumps(payload))
    rules = export.check_file(file, file.read_bytes())
    assert bool(rules) is refused, rules
