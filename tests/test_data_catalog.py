"""Catalogue, adapters, folder status and duplicate detection, on synthetic data."""

from __future__ import annotations

import pytest
from conftest_data import BASE_MS, image_name, make_corpus

from bharatface.data import adapters, catalog, folders, hashing, pseudonymise
from bharatface.data.records import Layout, Role, parse_filename, to_iso


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "dataset"
    facts = make_corpus(root)
    return root, facts


@pytest.fixture
def private(tmp_path):
    root = tmp_path / "private"
    root.mkdir()
    return root


def _build(corpus, private):
    root, facts = corpus
    found = folders.discover(root)
    pseud = pseudonymise.Pseudonymiser.from_private_root(private)
    adapter = adapters.PrivateCorpusAdapter(found)
    return (*catalog.build(adapter, found, pseud), facts, found)


# --------------------------------------------------------------------- filenames


@pytest.mark.parametrize(
    ("kind", "ext", "role", "employee_id"),
    [
        ("punch", "jpeg", Role.PUNCH, "12345"),
        ("punch", "JPG", Role.PUNCH, "12345"),
        ("profile", "jpeg", Role.REGISTRATION, "987"),
        ("profile", "png", Role.REGISTRATION, "987"),
    ],
)
def test_filenames_are_parsed(kind, ext, role, employee_id):
    parsed = parse_filename(image_name(kind, 1_740_000_000_000, employee_id, ext))
    assert parsed is not None
    assert parsed.role is role
    assert parsed.employee_id == employee_id
    assert parsed.captured_ms == 1_740_000_000_000


@pytest.mark.parametrize(
    "name",
    [
        "notes.txt",
        "IMG_0001.jpeg",
        image_name("punch", "x", "12345"),  # timestamp is not numeric
        "profile_1740000000000.jpeg",  # no employee id
    ],
)
def test_unparsable_filenames_return_none(name):
    assert parse_filename(name) is None


def test_implausible_timestamp_is_rejected_but_file_still_parses():
    # 1000000000 is 2001 in *seconds*, far outside the millisecond window.
    parsed = parse_filename(image_name("punch", 1_000_000_000, "12345"))
    assert parsed is not None and parsed.captured_ms is None
    assert to_iso(None) is None


# --------------------------------------------------------------------- folders


def test_folder_status_rules(corpus):
    root, _ = corpus
    found = {f.name: f for f in folders.discover(root)}
    assert found["images_batch_1"].status is folders.FolderStatus.ACTIVE
    assert found["batch2"].status is folders.FolderStatus.ACTIVE
    assert found["employee_images_batch_1"].status is folders.FolderStatus.SUSPECTED_DUPLICATE
    assert found["segregation_face_images"].status is folders.FolderStatus.REFERENCE
    assert found["segregation_face_images (2)"].status is folders.FolderStatus.UNDER_INSPECTION


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("batch4", "batch4"),
        ("images_batch_4", "batch4"),
        ("employee_images_batch_4", "batch4"),
        ("images_batch_5 (2)", "batch5"),
        ("segregation_face_images", "segregation_face_images"),
    ],
)
def test_batch_names_normalise_to_one_key(name, key):
    assert folders.normalise_batch(name) == key


def test_owner_override_wins(corpus, private, tmp_path):
    root, _ = corpus
    (private / "folder_status.yaml").write_text("employee_images_batch_1: active\n")
    overrides = folders.load_status_overrides(private)
    found = {f.name: f for f in folders.discover(root, overrides)}
    assert found["employee_images_batch_1"].status is folders.FolderStatus.ACTIVE
    assert "owner decision" in found["employee_images_batch_1"].reason


# --------------------------------------------------------------------- adapter


def test_adapter_reads_both_registration_layouts(corpus, private):
    table, identities, summary, _, facts, _ = _build(corpus, private)
    assert summary.by_layout[str(Layout.REGISTRATION)] == 5
    assert summary.by_layout[str(Layout.REGISTERED_IMAGE)] == 5
    assert summary.registrations == 10
    assert summary.punches == facts["punches"]


def test_adapter_skips_non_active_folders(corpus, private):
    table, _, summary, _, _, _ = _build(corpus, private)
    statuses = set(table.column("folder_status").to_pylist())
    assert statuses == {"active"}
    assert "suspected_duplicate" not in statuses


def test_id_mismatch_is_counted_not_guessed(corpus, private):
    root, _ = corpus
    stray = root / "images_batch_1" / "10001" / image_name("punch", BASE_MS, "99999")
    stray.write_bytes(b"wrong folder")
    found = folders.discover(root)
    adapter = adapters.PrivateCorpusAdapter(found)
    list(adapter.scan())
    assert adapter.stats.id_mismatch == 1
    assert adapter.stats.accepted == adapter.stats.files_seen - 1


# --------------------------------------------------------------------- catalogue


def test_catalog_has_no_employee_id_column(corpus, private):
    table, identities, _, employee_ids, _, _ = _build(corpus, private)
    assert "employee_id" not in table.column_names
    text = " ".join(str(v) for v in table.column("pid").to_pylist())
    for employee_id in employee_ids:
        assert employee_id not in text


def test_identities_table_counts_and_gaps(corpus, private):
    _, identities, summary, _, facts, _ = _build(corpus, private)
    assert identities.num_rows == len(facts["ids"])
    # One identity per batch was created without a registration photo.
    assert summary.identities_without_registration == 2
    assert set(identities.column("n_punches").to_pylist()) == {5}


def test_duplicate_batch_is_detected_by_content(corpus, private):
    root, _ = corpus
    found = folders.discover(root)
    original = next(f for f in found if f.name == "images_batch_1")
    copy = next(f for f in found if f.name == "employee_images_batch_1")
    items = []
    for folder in (original, copy):
        for path in sorted(folder.path.rglob("*")):
            if path.is_file():
                items.append((f"{folder.name}:{path.name}", path, path.stat().st_size))
    index = hashing.find_duplicates(items)
    # 6 identities x 5 punches + 5 registrations = 35 files, each copied once.
    assert index.report.duplicate_files == 35
    assert index.report.group_sizes == {2: 35}
    assert all(key.startswith("images_batch_1:") for key in index.duplicate_of.values())


def test_size_unique_files_are_never_read(corpus, private, monkeypatch):
    root, _ = corpus
    files = [
        (str(p), p, p.stat().st_size) for p in sorted((root / "batch2").rglob("*")) if p.is_file()
    ]
    sizes = [s for _, _, s in files]
    unique = [item for item in files if sizes.count(item[2]) == 1]
    index = hashing.find_duplicates(unique)
    assert index.report.prefix_hashed == 0
    assert index.report.size_unique == len(unique)
    assert index.content_sha == {}


def test_catalog_round_trips_through_parquet(corpus, private):
    table, identities, _, _, _, _ = _build(corpus, private)
    catalog.write(private, table, identities)
    assert catalog.read_catalog(private).num_rows == table.num_rows
    assert catalog.read_identities(private).num_rows == identities.num_rows
    assert (private / catalog.CATALOG_FILE).stat().st_mode & 0o077 == 0


def test_build_is_deterministic(corpus, private):
    first = _build(corpus, private)[0]
    second = _build(corpus, private)[0]
    assert first.column("image_id").to_pylist() == second.column("image_id").to_pylist()
    assert first.column("pid").to_pylist() == second.column("pid").to_pylist()


def test_timestamps_are_within_the_expected_window(corpus, private):
    table, _, summary, _, _, _ = _build(corpus, private)
    values = [v for v in table.column("captured_ms").to_pylist() if v is not None]
    assert min(values) >= BASE_MS
    assert summary.first_iso is not None and summary.first_iso.startswith("2025-")
