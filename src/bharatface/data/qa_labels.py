"""QA review sheets: the human labels in ``segregation_face_images/*/*.xlsx``.

14 Excel sheets, each with two columns, ``Id`` and ``Comment``: a reviewer's
free-text note about one employee folder. 117 identities are covered — about
6 % of the corpus — and the notes list only *problems* (finding D5), so they
give **recall** of automatic noise detection in phase 6 and never precision.

Two deliberate choices:

* **No Excel library.** An ``.xlsx`` file is a ZIP of XML, and these sheets use
  two string columns. ``zipfile`` and ``xml.etree`` from the standard library
  read them in about eighty lines, which is cheaper than adding a dependency
  that can open macros and external links in files Claude Code never inspects.
* **Pseudonymised at the boundary.** The sheet's employee id becomes a pid
  immediately; the free text is reduced to a *category* and a length. Raw
  comments are kept out of the catalogue because they occasionally contain
  another person's id ("same as <id>") — exactly the identifier the project
  is not allowed to carry around.
"""

from __future__ import annotations

import re
import zipfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import pyarrow as pa
import pyarrow.parquet as pq

from .folders import normalise_batch
from .pseudonymise import Pseudonymiser

QA_LABELS_FILE = "qa_labels.parquet"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

# An .xlsx is a ZIP of XML, and both halves can be hostile: a zip bomb (a small
# archive that expands to gigabytes) or an entity bomb (a tiny document whose
# entities expand exponentially). Python's ElementTree does not defend against
# either, so the two cheap defences are applied here rather than adding a
# dependency: a hard cap on the decompressed size, and refusing any document
# that declares a DTD at all. These sheets never need one.
MAX_XML_BYTES = 64 * 1024 * 1024
DTD_MARKERS = (b"<!DOCTYPE", b"<!ENTITY")


class SheetError(ValueError):
    """Raised when a sheet is unreadable or looks hostile."""


def _safe_read(archive: zipfile.ZipFile, name: str) -> bytes:
    info = archive.getinfo(name)
    if info.file_size > MAX_XML_BYTES:
        raise SheetError(f"{name} expands to more than {MAX_XML_BYTES} bytes")
    data = archive.read(name)
    if not data.lstrip(b"\xef\xbb\xbf").lstrip(b" \t\r\n").startswith(b"<") or b"\x00" in data[:64]:
        raise SheetError(f"{name} is not ASCII/UTF-8 XML; refusing to parse")
    upper = data.upper()  # the whole document: padding must not hide a DTD
    if any(marker in upper for marker in DTD_MARKERS):
        raise SheetError(f"{name} declares a DTD or entities; refusing to parse")
    return data


def _parse(data: bytes) -> ET.Element:
    # Safe: the payload is size-capped and DTD-free by the check above.
    return ET.fromstring(data)  # noqa: S314


QA_SCHEMA = pa.schema(
    [
        ("pid", pa.string()),
        ("batch_key", pa.string()),
        ("category", pa.string()),
        ("comment_length", pa.int64()),
        ("mentions_other_id", pa.bool_()),
        ("in_catalog", pa.bool_()),
    ]
)

# Reviewer wording is inconsistent (D5). These patterns are the categories the
# phase-6 audit is measured against; "other" keeps anything unrecognised.
CATEGORY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("wrong_person", re.compile(r"not\s*same|different\s*person|mismatch|not\s*match", re.I)),
    ("duplicate_folder", re.compile(r"same\s*as|duplicate|repeat", re.I)),
    ("multiple_faces", re.compile(r"more\s*the?n?\s*one|two\s*person|multiple", re.I)),
    ("blur", re.compile(r"blur|unclear|not\s*clear", re.I)),
    ("occlusion", re.compile(r"mask|helmet|cap\b|hand|cover", re.I)),
    ("no_face", re.compile(r"no\s*face|face\s*not|empty", re.I)),
    ("dark", re.compile(r"dark|light|bright|shadow", re.I)),
)

OTHER_ID = re.compile(r"(?<!\d)\d{4,10}(?!\d)")

# Excel stores the Id column as a *number*, so a cell reads "<id>.0" rather
# than "<id>". Found on the real sheets: without this, 0 of 126 rows matched.
NUMERIC_ID = re.compile(r"^\s*(\d+)(?:\.0*)?\s*$")


def normalise_id(raw: str) -> str | None:
    """Return the employee id in a sheet cell, or None if the cell is not one.

    Only a trailing ``.0`` is removed. Leading zeros are kept: stripping them
    could turn one valid id into another.
    """
    match = NUMERIC_ID.match(raw)
    return match.group(1) if match else None


def categorise(comment: str) -> str:
    for name, pattern in CATEGORY_RULES:
        if pattern.search(comment):
            return name
    return "other"


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    try:
        root = _parse(_safe_read(archive, "xl/sharedStrings.xml"))
    except KeyError:
        return []
    return ["".join(node.text or "" for node in si.iter(f"{NS}t")) for si in root]


def _cell_text(cell: ET.Element, shared: Sequence[str]) -> str:
    if cell.get("t") == "inlineStr":
        node = cell.find(f"{NS}is")
        return "".join(t.text or "" for t in node.iter(f"{NS}t")) if node is not None else ""
    value = cell.find(f"{NS}v")
    if value is None or value.text is None:
        return ""
    if cell.get("t") == "s" and value.text.isdigit():
        index = int(value.text)
        return shared[index] if 0 <= index < len(shared) else ""
    return value.text


def read_sheet(path: Path) -> Iterator[tuple[str, str]]:
    """Yield ``(id, comment)`` from the first worksheet, header row skipped."""
    with zipfile.ZipFile(path) as archive:
        shared = _shared_strings(archive)
        sheets = sorted(n for n in archive.namelist() if n.startswith("xl/worksheets/sheet"))
        if not sheets:
            return
        root = _parse(_safe_read(archive, sheets[0]))
        for index, row in enumerate(root.iter(f"{NS}row")):
            cells = {re.sub(r"\d", "", c.get("r") or ""): _cell_text(c, shared) for c in row}
            identifier, comment = cells.get("A", "").strip(), cells.get("B", "").strip()
            if index == 0 and identifier.lower() in {"id", "employee id", "emp id"}:
                continue
            if identifier and comment:
                yield identifier, comment


@dataclass(frozen=True)
class QaSummary:
    sheets: int
    rows: int
    labelled_identities: int
    matched_identities: int
    unmatched_rows: int
    invalid_id_rows: int
    by_category: dict[str, int]
    by_batch: dict[str, int]
    rows_mentioning_another_id: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "sheets_read": self.sheets,
            "rows": self.rows,
            "labelled_identities": self.labelled_identities,
            "matched_to_catalogue": self.matched_identities,
            "rows_not_in_catalogue": self.unmatched_rows,
            "rows_without_a_valid_id": self.invalid_id_rows,
            "by_category": self.by_category,
            "by_batch": self.by_batch,
            "rows_mentioning_another_id": self.rows_mentioning_another_id,
        }


def load(
    review_root: Path, pseudonymiser: Pseudonymiser, known_pids: set[str]
) -> tuple[list[dict[str, Any]], QaSummary]:
    """Read every sheet under ``review_root`` into pseudonymous label rows."""
    sheets = sorted(review_root.rglob("*.xlsx"))
    rows: list[dict[str, Any]] = []
    by_category: dict[str, int] = {}
    by_batch: dict[str, int] = {}
    mentions = 0
    unmatched = 0
    invalid = 0

    for sheet in sheets:
        batch_key = normalise_batch(sheet.parent.name)
        for raw_identifier, comment in read_sheet(sheet):
            identifier = normalise_id(raw_identifier)
            if identifier is None:
                invalid += 1
                continue
            pid = pseudonymiser.pid(identifier)
            category = categorise(comment)
            others = [tok for tok in OTHER_ID.findall(comment) if tok != identifier]
            in_catalog = pid in known_pids
            if not in_catalog:
                unmatched += 1
            if others:
                mentions += 1
            by_category[category] = by_category.get(category, 0) + 1
            by_batch[batch_key] = by_batch.get(batch_key, 0) + 1
            rows.append(
                {
                    "pid": pid,
                    "batch_key": batch_key,
                    "category": category,
                    "comment_length": len(comment),
                    "mentions_other_id": bool(others),
                    "in_catalog": in_catalog,
                }
            )

    summary = QaSummary(
        sheets=len(sheets),
        rows=len(rows),
        labelled_identities=len({r["pid"] for r in rows}),
        matched_identities=len({r["pid"] for r in rows if r["in_catalog"]}),
        unmatched_rows=unmatched,
        invalid_id_rows=invalid,
        by_category=dict(sorted(by_category.items())),
        by_batch=dict(sorted(by_batch.items())),
        rows_mentioning_another_id=mentions,
    )
    return rows, summary


def write(private_root: Path, rows: Sequence[dict[str, Any]]) -> int:
    table = pa.Table.from_pylist(list(rows), schema=QA_SCHEMA)
    target = private_root / QA_LABELS_FILE
    tmp = target.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(target)
    target.chmod(0o600)
    return target.stat().st_size


def read(private_root: Path) -> pa.Table:
    path = private_root / QA_LABELS_FILE
    if not path.is_file():
        raise FileNotFoundError("QA labels not found; run 'bharatface qa-labels' first")
    return pq.read_table(path)
