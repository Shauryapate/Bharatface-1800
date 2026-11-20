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

# Synthetic pids in the pseudonymiser's format (16 lowercase hex), which forget requires (F1).
TARGET = "0123456789abcdef"
NOBODY = "fedcba9876543210"


def _tables(private, pid: str) -> None:
    for name, column in forget.PID_TABLES:
        table = pa.table({column: [pid, "other1", "other2"], "n": [1, 2, 3]})
        pq.write_table(table, private / name)


def test_forget_dry_run_changes_nothing(private):
    _tables(private, TARGET)
    crops = private / "crops" / TARGET
    crops.mkdir(parents=True)
    (crops / "0.npy").write_bytes(b"x" * 100)

    result = forget.forget(private, TARGET)
    assert result.dry_run is True
    assert result.total_rows == len(forget.PID_TABLES)
    assert result.files_removed == 1
    assert crops.is_dir()
    assert pq.read_table(private / "catalog.parquet").num_rows == 3


def test_forget_with_confirm_removes_rows_and_files(private):
    _tables(private, TARGET)
    crops = private / "crops" / TARGET
    crops.mkdir(parents=True)
    (crops / "0.npy").write_bytes(b"x" * 100)

    result = forget.forget(private, TARGET, confirm=True)
    assert result.dry_run is False
    assert not crops.exists()
    for name, column in forget.PID_TABLES:
        values = pq.read_table(private / name).column(column).to_pylist()
        assert TARGET not in values
        assert len(values) == 2


def test_forget_logs_without_the_pid(private):
    _tables(private, "abcdef0123456789")
    forget.forget(private, "abcdef0123456789", confirm=True)
    entries = access_log.read(private)
    text = json.dumps(entries)
    assert "abcdef0123456789" not in text
    assert "abcd" not in text  # not even a prefix of the pid (A107)
    assert entries[-1]["action"] == "forget"
    assert "pid_prefix" not in entries[-1]["details"]


def test_forget_event_id_is_random_and_links_output_to_log(private):
    _tables(private, "abcdef0123456789")
    first = forget.forget(private, "abcdef0123456789")
    second = forget.forget(private, "abcdef0123456789")
    assert first.event_id != second.event_id
    for result in (first, second):
        assert len(result.event_id) == forget.EVENT_CHARS
        assert set(result.event_id) <= set(forget.EVENT_ALPHABET)
        assert not set(result.event_id) & set("0123456789abcdef")
        assert result.as_dict()["event_id"] == result.event_id
        assert "pid_prefix" not in result.as_dict()
    logged = [e["details"]["event_id"] for e in access_log.read(private)]
    assert logged == [first.event_id, second.event_id]  # never redacted by the log


def test_forget_touches_only_the_private_folder(private, tmp_path):
    outside = tmp_path / "dataset" / "batch1"
    outside.mkdir(parents=True)
    (outside / "keep.jpeg").write_bytes(b"raw data")
    _tables(private, TARGET)
    forget.forget(private, TARGET, confirm=True)
    assert (outside / "keep.jpeg").is_file()


def test_forget_on_an_unknown_pid_is_a_no_op(private):
    _tables(private, TARGET)
    result = forget.forget(private, NOBODY, confirm=True)
    assert result.total_rows == 0
    assert result.files_removed == 0


def test_forget_requires_the_private_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        forget.forget(tmp_path / "missing", TARGET)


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


# --- F1 (V1 privacy audit): people-count words anywhere in a key, float counts ---


@pytest.mark.parametrize(
    ("payload", "refused"),
    [
        ({"failing_identities": 3}, True),  # people word last: was allowed before F1
        ({"training_people": 5}, True),
        ({"projected_validation_failing_people": 5.0}, True),  # integer-valued float
        ({"projected_validation_failing_people": 4.8}, True),  # fractional: not rounded
        ({"identities": 3}, True),
        ({"failing_identities": [12, 4]}, True),  # a list under the key
        ({"failing_identities": "5"}, True),  # a count written as text
        ({"failing_identities": "5.0"}, True),
        ({"failing_identities": 10}, False),  # the minimum group size is allowed
        ({"training_people": 10.0}, False),
        ({"failing_identities": "<10"}, False),  # suppressed at source: allowed
        ({"failing_identities": 0}, False),  # zero names nobody
        ({"failing_identities": 0.0}, False),
        ({"identityless": 3}, False),  # not a whole word: not a people count
        ({"failing_identities": True}, False),  # a boolean is not a count
        ({"failing_identities": None}, False),  # missing value: unchanged policy
        ({"failing_identities": "n/a"}, False),  # non-numeric text: unchanged policy
        ({"failing_identities": -3}, False),  # not a positive count: unchanged policy
    ],
)
def test_people_words_anywhere_in_a_json_key_are_guarded(tmp_path, payload, refused):
    file = tmp_path / "summary.json"
    file.write_text(json.dumps(payload))
    rules = export.check_file(file, file.read_bytes())
    assert bool(rules) is refused, rules


@pytest.mark.parametrize(
    ("text", "refused"),
    [
        ("identities_total,fnmr\n42,0.02\n3,0.05\n", True),  # word at the start
        ("fold,failing_people\n0,12\n1,4\n", True),  # word at the end
        ("fold,failing_people\n0,12\n1,4.0\n", True),  # integer-valued float
        ("fold,projected_failing_people\n0,4.8\n", True),  # fractional float
        ("fold,failing_people\n0,<10\n1,12\n", False),  # suppressed text
        ("fold,failing_people\n0,10\n1,10.0\n", False),
        ("fold,identityless\n0,3\n", False),  # not a people-count column
        ("fold,failing_people\n0,n/a\n1,\n", False),  # non-numeric and empty cells
    ],
)
def test_people_words_anywhere_in_a_csv_column_are_guarded(tmp_path, text, refused):
    file = tmp_path / "table.csv"
    file.write_text(text)
    rules = export.check_file(file, file.read_bytes())
    assert bool(rules) is refused, rules


def test_counts_people_matches_whole_words_only():
    for key in (
        "identities",
        "n_identities",
        "failing_identities",
        "training_people",
        "projected_validation_failing_people",
        "Persons_Excluded",
        "employee_count",
    ):
        assert export.counts_people(key), key
    for key in ("identityless", "peoplehood", "rows", "fnmr", "duplicate_images"):
        assert not export.counts_people(key), key


# ------------------------------------------------------------- identifiers (F4)

PID = "abcdef0123456789"
IMAGE = "0f1e2d3c4b5a6978"
KNOWN = export.KnownIds([PID, IMAGE])


@pytest.mark.parametrize("key", sorted(export.IDENTIFIER_KEYS))
def test_identifier_key_in_json_is_refused(tmp_path, key):
    f = tmp_path / "rows.json"
    f.write_text(json.dumps({"rows": [{key: "anything", "fnmr": 0.1}]}))
    assert any("identifier key" in r for r in export.check_file(f, f.read_bytes()))


@pytest.mark.parametrize("key", ["PID", " image_id ", "Pid_A"])
def test_identifier_key_match_ignores_case_and_spaces(tmp_path, key):
    f = tmp_path / "rows.json"
    f.write_text(json.dumps({key: 1}))
    assert export.check_file(f, f.read_bytes())


@pytest.mark.parametrize("column", sorted(export.IDENTIFIER_KEYS))
def test_identifier_column_in_csv_is_refused(tmp_path, column):
    f = tmp_path / "rows.csv"
    f.write_text(f"{column},fnmr\nx,0.1\n")
    assert any("identifier column" in r for r in export.check_file(f, f.read_bytes()))


@pytest.mark.parametrize(
    "key", ["image_ids_unique", "unknown_pid", "pids_total", "image", "pid_count", "n_images"]
)
def test_similar_key_names_are_not_identifier_keys(tmp_path, key):
    f = tmp_path / "m.json"
    f.write_text(json.dumps({key: 1800}))
    assert export.check_file(f, f.read_bytes()) == []


@pytest.mark.parametrize("suffix", [".json", ".csv", ".md", ".txt", ".yaml"])
@pytest.mark.parametrize("value", [PID, IMAGE, PID[:8], PID[:12], IMAGE.upper()])
def test_known_id_or_prefix_in_content_is_refused(tmp_path, suffix, value):
    f = tmp_path / f"out{suffix}"
    body = {
        ".json": json.dumps({"note": f"see {value}"}),
        ".csv": f"label,fnmr\n{value},0.1\n",
    }.get(suffix, f"worst case was {value} today\n")
    f.write_text(body)
    rules = export.check_file(f, f.read_bytes(), KNOWN)
    assert "known identifier in content or name" in rules
    assert all(value.lower() not in r.lower() for r in rules)  # never names the value


def test_known_id_in_the_file_name_is_refused(tmp_path):
    f = tmp_path / f"case-{PID[:10]}.md"
    f.write_text("aggregate only\n")
    assert "known identifier in content or name" in export.check_file(f, f.read_bytes(), KNOWN)


@pytest.mark.parametrize(
    "text",
    [
        "manifest_hash: 9a8b7c6d5e4f3a2b\n",  # 16 hex, not an id: no blanket rule
        f"plan sha256 {'ab' * 32}\n",  # 64-hex digest
        f"plan sha256 {PID}{'0' * 48}\n",  # an id inside a longer hex run
        f"short {PID[:7]}\n",  # below the 8-character minimum
        "deadbeef cafebabe faceface\n",  # hex-looking words, unknown
        "FNMR 3.2 % at FMR 1e-3 on 1,800 identities\n",
        f"{PID[:8]}0\n",  # 9 characters that are not a prefix of any id
    ],
)
def test_text_that_is_not_a_known_id_is_allowed(tmp_path, text):
    f = tmp_path / "notes.md"
    f.write_text(text)
    assert export.check_file(f, f.read_bytes(), KNOWN) == []


def test_without_known_ids_only_the_name_rules_apply(tmp_path):
    f = tmp_path / "notes.md"
    f.write_text(f"worst case was {PID}\n")
    assert export.check_file(f, f.read_bytes()) == []


def test_known_ids_never_shows_its_values():
    assert PID not in repr(KNOWN) and IMAGE not in repr(KNOWN) and len(KNOWN) == 2
    assert len(export.KnownIds(["", None, "abc"])) == 0  # too short to match safely


def test_export_with_a_known_id_copies_nothing(tmp_path):
    source, destination = tmp_path / "out", tmp_path / "public"
    source.mkdir()
    (source / "ok.json").write_text('{"n_identities": 1800}')
    (source / "leak.md").write_text(f"one bad photo: {IMAGE}\n")
    result = export.export(source, destination, KNOWN)
    assert not result.ok and not destination.exists()
    assert [r.file for r in result.refused] == ["leak.md"]
