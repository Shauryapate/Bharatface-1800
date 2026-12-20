"""Export gate audit fixes: path names, nested counts, text formats, denylist, BOM, symlinks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bharatface.privacy import export

PID = "a1b2c3d4e5f60718"
KNOWN = export.KnownIds([PID])


class FakeDenylist:
    """Stands in for guard.IdDenylist: knows one synthetic id."""

    def contains_known_id(self, text: str) -> bool:
        return "654321" in text


def _check(tmp_path: Path, name: str, content: str | bytes, **kw) -> list[str]:
    f = tmp_path / name
    f.write_bytes(content if isinstance(content, bytes) else content.encode())
    return export.check_file(f, f.read_bytes(), **kw)


# ------------------------------------------------------------------ c03 path names


def _gate(tmp_path: Path, rel: str, known=None, denylist=None) -> export.ExportResult:
    f = tmp_path / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text('{"fnmr": 0.03}')
    return export.gate([f], tmp_path, known, denylist)


@pytest.mark.parametrize("folder", [PID, "123456"])
def test_identifier_folder_is_refused_and_not_shown(tmp_path, folder):
    result = _gate(tmp_path, f"{folder}/metrics.json", KNOWN)
    assert not result.ok and not result.allowed
    assert folder not in json.dumps(result.as_dict())
    assert "<redacted path 1>" in json.dumps(result.as_dict())


def test_export_does_not_copy_an_identifier_folder(tmp_path):
    source, destination = tmp_path / "src", tmp_path / "dst"
    (source / "123456").mkdir(parents=True)
    (source / "123456" / "m.json").write_text('{"fnmr": 0.03}')
    result = export.export(source, destination)
    assert not result.ok and not destination.exists()


def test_refused_dataset_filename_is_not_echoed(tmp_path):
    name = (
        "punch_" + "photo_1700000000_123456" + ".jpeg"
    )  # built so the guard does not flag this file
    f = tmp_path / name
    f.write_bytes(b"x")
    result = export.gate([f], tmp_path)
    dumped = json.dumps(result.as_dict())
    assert not result.ok and "123456" not in dumped and "punch_photo" not in dumped


def test_unknown_extension_is_not_echoed(tmp_path):
    rules = _check(tmp_path, "results.9876543", "x")
    assert not any("9876543" in r for r in rules)


def test_denylisted_id_in_a_folder_is_refused(tmp_path):
    result = _gate(tmp_path, "654321/m.json", denylist=FakeDenylist())
    assert not result.ok and "654321" not in json.dumps(result.as_dict())


def test_harmless_nested_path_is_allowed_and_shown(tmp_path):
    result = _gate(tmp_path, "runs/rq1/m.json", KNOWN)
    assert result.ok and result.allowed == ["runs/rq1/m.json"]


# ------------------------------------------------------------------ c07 nested and text


@pytest.mark.parametrize(
    "payload",
    [
        {"identities_by_flag": {"blur": 3}},
        {"flagged_identities": {"answered": 5, "confirmed": 4}},
        {"people": [{"n": 7}]},
        {"outer": {"failing_identities": {"a": {"b": 2}}}},
    ],
)
def test_nested_small_count_under_a_people_key_is_refused(tmp_path, payload):
    rules = _check(tmp_path, "r.json", json.dumps(payload))
    assert any("smaller than 10" in r for r in rules)


def test_nested_counts_of_ten_or_more_pass(tmp_path):
    assert _check(tmp_path, "r.json", '{"flagged_identities": {"answered": 25, "x": "<10"}}') == []


@pytest.mark.parametrize(
    ("name", "content", "needle"),
    [
        ("r.yaml", "failing_identities: 3\n", "smaller than 10"),
        ("r.yml", "by_flag:\n  n_people:\n    blur: 4\n", "smaller than 10"),
        ("r.yaml", "pid_a: whatever\n", "identifier key"),
        ("r.yaml", "a: [unclosed\n", "not valid YAML"),
        ("r.md", "| batch | n_identities |\n|---|---|\n| X | 4 |\n", "smaller than 10"),
        ("r.md", "| batch X | n_identities | 4 |\n", "smaller than 10"),
        ("r.md", "| pid | n |\n| --- | --- |\n| ab | 20 |\n", "identifier column"),
        ("r.md", "3 identities failed in batch X\n", "smaller than 10"),
        ("r.txt", "n_identities: 4\n", "smaller than 10"),
        ("r.txt", "Employees = 7\n", "smaller than 10"),
    ],
)
def test_text_formats_are_refused(tmp_path, name, content, needle):
    assert any(needle in r for r in _check(tmp_path, name, content))


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("r.yaml", "fnmr: 0.03\nn_identities: 42\nerrors: 3\n"),
        ("r.md", "| batch | n_identities |\n|---|---|\n| X | 42 |\n| Y | <10 |\n"),
        ("r.md", "# Report\n\n12 identities, 0 identities failed, FNMR 3.5 percent, <10 people\n"),
        ("r.txt", "Run 3 finished; identities: 100; version 1.2\n"),
        ("r.txt", "valid ids: 25\n"),
    ],
)
def test_harmless_text_files_pass(tmp_path, name, content):
    assert _check(tmp_path, name, content) == []


# ------------------------------------------------------------------ c08 denylist


@pytest.mark.parametrize("name", ["r.json", "r.csv", "r.md", "r.txt"])
def test_denylisted_id_in_content_is_refused(tmp_path, name):
    rules = _check(tmp_path, name, "folder,note\nother 654321 (1),x\n", denylist=FakeDenylist())
    assert "known identifier in content or name" in rules
    assert not any("654321" in r for r in rules)


def test_content_without_a_denylisted_id_passes(tmp_path):
    assert _check(tmp_path, "r.txt", "nothing here 111111", denylist=FakeDenylist()) == []


# ------------------------------------------------------------------ X2 BOM


@pytest.mark.parametrize("prefix", ["﻿", "​", "﻿​"])
def test_bom_and_invisible_characters_do_not_hide_an_identifier_column(tmp_path, prefix):
    rules = _check(tmp_path, "r.csv", f"{prefix}pid,fnmr\nx,0.1\n")
    assert any("identifier column" in r for r in rules)


def test_bom_does_not_hide_a_small_count_column(tmp_path):
    rules = _check(tmp_path, "r.csv", "﻿identities,fnmr\n4,0.1\n")
    assert any("smaller than 10" in r for r in rules)


def test_bom_json_is_still_parsed(tmp_path):
    rules = _check(tmp_path, "r.json", "﻿" + '{"n_identities": 4}')
    assert any("smaller than 10" in r for r in rules)


def test_invisible_character_in_a_json_key_does_not_hide_an_identifier(tmp_path):
    assert any("identifier key" in r for r in _check(tmp_path, "r.json", '{"p\\u200bid": "x"}'))


# ------------------------------------------------------------------ c14 symlinks


def test_symlinked_source_file_is_refused_and_not_copied(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret material")
    source, destination = tmp_path / "src", tmp_path / "dst"
    source.mkdir()
    (source / "key.txt").symlink_to(outside)
    result = export.export(source, destination)
    assert not result.ok
    assert any(r.rule == "symbolic link" for r in result.refused)
    assert not destination.exists()


def test_symlinked_folder_is_refused(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.json").write_text('{"fnmr": 0.03}')
    source, destination = tmp_path / "src", tmp_path / "dst"
    source.mkdir()
    (source / "linked").symlink_to(outside, target_is_directory=True)
    result = export.export(source, destination)
    assert not result.ok and not destination.exists()


def test_run_folder_with_a_timestamp_is_allowed_and_shown(tmp_path):
    rel = "runs/study-rq3-val-2026-12-19T10-11-12/metrics.json"
    result = _gate(tmp_path, rel, KNOWN)
    assert result.ok and result.allowed == [rel]


# ------------------------------------------------------------------ reviewer follow-ups


@pytest.mark.parametrize(
    "table",
    [
        "| flag | identities |\n|-|-|\n| blur | 4 |\n",
        "| flag | identities |\n| :-- | --: |\n| blur | 4 |\n",
    ],
)
def test_short_table_separators_are_still_tables(tmp_path, table):
    assert any("smaller than 10" in r for r in _check(tmp_path, "r.md", table))


@pytest.mark.parametrize(
    "line",
    [
        "identities_count: 4",
        "identities (4)",
        "3 of the identities",
        "identities: 04",
        "identities: 4.0",
    ],
)
def test_free_text_small_count_shapes_are_refused(tmp_path, line):
    assert any("smaller than 10" in r for r in _check(tmp_path, "r.md", line + "\n"))


def test_free_text_large_counts_still_pass(tmp_path):
    assert not _check(tmp_path, "r.md", "identities_count: 10\nidentities: 40.0\n")


def test_four_digit_folder_refused_but_timestamp_folder_allowed(tmp_path):
    assert _gate(tmp_path, "study-rq3-2026-12-19T10-11-12/m.json").allowed != []
    assert _gate(tmp_path, "1234/m.json").allowed == []


def test_yaml_alias_is_refused_not_a_crash(tmp_path):
    rules = _check(tmp_path, "r.yaml", "x: &a [*a]\n")
    assert rules


def test_refused_type_name_is_not_echoed(tmp_path):
    f = tmp_path / "Rahul Sharma.jpg"
    f.write_bytes(b"x")
    dumped = json.dumps(export.gate([f], tmp_path).as_dict())
    assert "Rahul" not in dumped and "<redacted path 1>" in dumped
