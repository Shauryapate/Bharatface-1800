"""QA review-sheet loading and the uncertain-folder inspection."""

from __future__ import annotations

import pytest
from conftest_data import make_corpus, write_xlsx

from bharatface.data import folders, inspect, qa_labels
from bharatface.data.pseudonymise import Pseudonymiser


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "dataset"
    facts = make_corpus(root)
    return root, facts


@pytest.fixture
def pseud(tmp_path):
    return Pseudonymiser.from_private_root(tmp_path / "private")


# --------------------------------------------------------------------- sheets


def test_sheet_is_read_without_an_excel_library(tmp_path):
    path = tmp_path / "sheet.xlsx"
    write_xlsx(path, [("12345", "punch image is blur"), ("67890", "registration not same")])
    assert list(qa_labels.read_sheet(path)) == [
        ("12345", "punch image is blur"),
        ("67890", "registration not same"),
    ]


def test_header_row_is_skipped(tmp_path):
    path = tmp_path / "sheet.xlsx"
    write_xlsx(path, [("12345", "blur")])
    rows = list(qa_labels.read_sheet(path))
    assert ("Id", "Comment") not in rows
    assert len(rows) == 1


@pytest.mark.parametrize(
    ("comment", "category"),
    [
        ("registration and punch image is not same", "wrong_person"),
        ("This Folder Images is same as 4321", "duplicate_folder"),
        ("more then one person in punch image", "multiple_faces"),
        ("punch image is blur", "blur"),
        ("face is covered with mask", "occlusion"),
        ("no face detected in the image", "no_face"),
        ("image is too dark", "dark"),
        ("something the rules do not know", "other"),
    ],
)
def test_comment_categories(comment, category):
    assert qa_labels.categorise(comment) == category


def test_labels_are_pseudonymised_and_text_is_dropped(corpus, pseud):
    root, facts = corpus
    known = {pseud.pid(i) for i in facts["ids"]}
    rows, summary = qa_labels.load(root / "segregation_face_images", pseud, known)
    assert summary.rows == 4
    assert summary.matched_identities == 3
    assert summary.unmatched_rows == 1  # the id that is not in the corpus
    for row in rows:
        assert row["pid"] not in facts["ids"]
        assert "comment" not in row  # free text is never stored
    assert set(rows[0]) == {
        "pid",
        "batch_key",
        "category",
        "comment_length",
        "mentions_other_id",
        "in_catalog",
    }


def test_comment_mentioning_another_id_is_flagged(corpus, pseud):
    root, facts = corpus
    rows, summary = qa_labels.load(root / "segregation_face_images", pseud, set())
    assert summary.rows_mentioning_another_id == 1
    flagged = [r for r in rows if r["mentions_other_id"]]
    assert flagged[0]["category"] == "duplicate_folder"


def test_batch_key_comes_from_the_sheet_folder(corpus, pseud):
    root, _ = corpus
    rows, summary = qa_labels.load(root / "segregation_face_images", pseud, set())
    assert summary.by_batch == {"batch1": 4}


# --------------------------------------------------------------------- inspection


def test_profile_counts_without_opening_images(corpus):
    root, _ = corpus
    folder = next(f for f in folders.discover(root) if f.name == "segregation_face_images (2)")
    report = inspect.profile(folder)
    assert report.files == 2
    assert report.extensions == {".jpeg": 1, ".png": 1}
    assert report.name_patterns == {"punch": 1, "registration": 0, "unrecognised": 1}
    assert report.other_dir_names == ["b1"]


def test_duplicate_folder_comparison_is_conclusive(corpus):
    root, _ = corpus
    found = folders.discover(root)
    copy = next(f for f in found if f.name == "employee_images_batch_1")
    original = next(f for f in found if f.name == "images_batch_1")
    finding = inspect.compare(copy, original)
    assert finding.only_here == 0
    assert finding.only_there == 0
    assert finding.identical_contents == 35
    assert "byte-identical" in finding.verdict


def test_partial_overlap_is_reported_as_partial(corpus, tmp_path):
    root, _ = corpus
    found = folders.discover(root)
    copy = next(f for f in found if f.name == "employee_images_batch_1")
    (copy.path / "extra.jpeg").write_bytes(b"content found nowhere else")
    original = next(f for f in found if f.name == "images_batch_1")
    finding = inspect.compare(copy, original)
    assert finding.only_here == 1
    assert finding.verdict == "partial overlap"


def test_unexplained_folder_overlap_with_the_active_corpus(corpus):
    root, _ = corpus
    found = folders.discover(root)
    odd = next(f for f in found if f.name == "segregation_face_images (2)")
    sizes = inspect.file_sizes(odd)
    hashes = inspect.active_file_hashes(found, sizes)
    overlap = inspect.against_corpus(odd, hashes, {"10000"})
    assert overlap.files_checked == 2
    assert overlap.identical_to_active_corpus == 1  # the copied punch photo
    assert overlap.unique_content == 1  # the random png
    assert overlap.folder_ids_also_in_corpus == 1


def test_size_filter_does_not_change_the_answer(corpus):
    root, _ = corpus
    found = folders.discover(root)
    odd = next(f for f in found if f.name == "segregation_face_images (2)")
    all_hashes = inspect.active_file_hashes(found)
    filtered = inspect.active_file_hashes(found, inspect.file_sizes(odd))
    assert filtered <= all_hashes
    full = inspect.against_corpus(odd, all_hashes, set())
    quick = inspect.against_corpus(odd, filtered, set())
    assert full.identical_to_active_corpus == quick.identical_to_active_corpus


def test_uncertain_lists_only_questioned_folders(corpus):
    root, _ = corpus
    names = {f.name for f in inspect.uncertain(folders.discover(root))}
    assert names == {"employee_images_batch_1", "segregation_face_images (2)"}


# --------------------------------------------------------------------- id normalisation


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("4321", "4321"),
        ("4321.0", "4321"),
        ("4321.00", "4321"),
        (" 4321.0 ", "4321"),
        ("04321", "04321"),  # leading zeros are kept
        ("NA", None),
        ("", None),
        ("4321.5", None),  # a fraction is not an id
        ("43a21", None),
    ],
)
def test_normalise_id(raw, expected):
    assert qa_labels.normalise_id(raw) == expected


def test_numeric_id_cells_match_the_catalogue(tmp_path, pseud):
    """Regression: the real sheets store ids as numbers and matched 0 of 126 rows."""
    sheet = tmp_path / "review" / "batch1" / "sheet.xlsx"
    write_xlsx(sheet, [("12345", "punch image is blur"), ("NA", "junk row")], numeric_ids=True)
    known = {pseud.pid("12345")}
    rows, summary = qa_labels.load(tmp_path / "review", pseud, known)
    assert summary.matched_identities == 1
    assert summary.unmatched_rows == 0
    assert summary.invalid_id_rows == 1
    assert rows[0]["in_catalog"] is True
