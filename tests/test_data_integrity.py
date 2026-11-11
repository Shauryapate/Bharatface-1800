"""Integrity checks: a clean catalogue passes, and each injected fault is caught."""

from __future__ import annotations

import pyarrow as pa
import pytest
from conftest_data import make_corpus

from bharatface.data import adapters, catalog, folders, integrity, pseudonymise


@pytest.fixture
def built(tmp_path):
    root = tmp_path / "dataset"
    make_corpus(root)
    found = folders.discover(root)
    pseud = pseudonymise.Pseudonymiser.from_private_root(tmp_path / "private")
    table, identities, _, _ = catalog.build(adapters.PrivateCorpusAdapter(found), found, pseud)
    identity_folders = sum(f.identity_dirs for f in found if f.is_research_data)
    return table, identities, identity_folders


def _by_name(checks):
    return {c.name: c for c in checks}


def _mutate(table: pa.Table, index: int, **changes) -> pa.Table:
    rows = table.to_pylist()
    rows[index].update(changes)
    return pa.Table.from_pylist(rows, schema=catalog.CATALOG_SCHEMA)


def test_clean_catalogue_has_no_problems(built):
    table, identities, folders_on_disk = built
    checks = integrity.check(table, identities, folders_on_disk)
    result = integrity.as_dict(checks)
    assert result["problems"] == 0
    named = _by_name(checks)
    assert named["folders_versus_identities"].count == 0
    assert named["identities_in_several_folders"].count == 0
    # The synthetic corpus has one identity per batch without a registration.
    assert named["identities_without_registration"].count == 2
    assert named["identities_without_registration"].verdict == "note"


def test_check_order_is_fixed(built):
    names = [c.name for c in integrity.check(*built)]
    assert names[0] == "image_ids_unique"
    assert names[-1] == "roles_known"
    assert len(names) == len(set(names)) == 13


def test_repeated_image_id_is_a_problem(built):
    table, identities, n = built
    first = table.column("image_id")[0].as_py()
    broken = _mutate(table, 1, image_id=first)
    named = _by_name(integrity.check(broken, identities, n))
    assert named["image_ids_unique"].verdict == "problem"
    assert named["image_ids_unique"].count == 1


def test_file_catalogued_twice_is_a_problem(built):
    table, identities, n = built
    broken = _mutate(table, 1, rel_path=table.column("rel_path")[0].as_py())
    assert _by_name(integrity.check(broken, identities, n))["paths_unique"].verdict == "problem"


def test_missing_and_implausible_timestamps_are_problems(built):
    table, identities, n = built
    broken = _mutate(_mutate(table, 0, captured_ms=None), 1, captured_ms=946_684_800_000)
    named = _by_name(integrity.check(broken, identities, n))
    assert named["timestamps_present"].count == 1
    assert named["timestamps_plausible"].count == 1
    assert integrity.verdict(integrity.check(broken, identities, n)) == "problem"


def test_quarantined_image_marked_usable_is_a_problem(built):
    table, identities, n = built
    broken = _mutate(table, 0, folder_status="suspected_duplicate", usable=True)
    named = _by_name(integrity.check(broken, identities, n))
    assert named["quarantined_folders_excluded"].verdict == "problem"


def test_unknown_role_is_a_problem(built):
    table, identities, n = built
    broken = _mutate(table, 0, role="selfie")
    assert _by_name(integrity.check(broken, identities, n))["roles_known"].count == 1


def test_identity_in_two_folders_is_a_note_not_a_problem(built):
    table, identities, n = built
    broken = _mutate(table, 0, source_folder="another_batch")
    named = _by_name(integrity.check(broken, identities, n))
    assert named["identities_in_several_folders"].count == 1
    assert named["identities_in_several_folders"].verdict == "note"


def test_more_folders_than_identities_is_reported(built):
    table, identities, n = built
    named = _by_name(integrity.check(table, identities, n + 3))
    assert named["folders_versus_identities"].count == 3
    assert named["folders_versus_identities"].verdict == "note"


def test_folder_comparison_is_skipped_without_the_dataset(built):
    table, identities, _ = built
    names = {c.name for c in integrity.check(table, identities, None)}
    assert "folders_versus_identities" not in names


def test_duplicates_are_reported_as_a_note(built):
    table, identities, n = built
    broken = _mutate(table, 0, duplicate_of="abc", usable=False)
    named = _by_name(integrity.check(broken, identities, n))
    assert named["byte_identical_duplicates"].count == 1
    assert named["byte_identical_duplicates"].verdict == "note"


def test_identity_without_punches_is_a_problem(built):
    table, identities, n = built
    rows = identities.to_pylist()
    rows[0]["n_punches"] = 0
    broken = pa.Table.from_pylist(rows, schema=catalog.IDENTITY_SCHEMA)
    named = _by_name(integrity.check(table, broken, n))
    assert named["identities_with_punches"].verdict == "problem"


def test_several_registrations_are_a_note(built):
    table, identities, n = built
    rows = identities.to_pylist()
    rows[0]["n_registrations"] = 2
    broken = pa.Table.from_pylist(rows, schema=catalog.IDENTITY_SCHEMA)
    named = _by_name(integrity.check(table, broken, n))
    assert named["identities_with_several_registrations"].verdict == "note"


def test_overall_verdict_ranks_problem_over_note():
    ok = integrity.Check("a", "ok", 0, "")
    note = integrity.Check("b", "note", 1, "")
    problem = integrity.Check("c", "problem", 1, "")
    assert integrity.verdict([ok]) == "ok"
    assert integrity.verdict([ok, note]) == "note"
    assert integrity.verdict([note, problem, ok]) == "problem"
