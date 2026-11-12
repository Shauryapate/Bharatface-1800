"""The catalogue: one row per image, one row per identity.

Written to the private folder as Parquet (architecture §layout). Two tables:

``catalog.parquet``     one row per image file found in a scanned folder
``identities.parquet``  one row per pseudonymous identity

Neither table contains an employee id. ``rel_path`` is kept because phase 3
must open each image exactly once; it lives only inside the private folder
(permission 700) and is never printed, logged or exported (decision A41).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .adapters import DatasetAdapter
from .folders import SourceFolder
from .hashing import find_duplicates, stable_id
from .pseudonymise import Pseudonymiser
from .records import Layout, Role, to_iso

CATALOG_FILE = "catalog.parquet"
IDENTITIES_FILE = "identities.parquet"

CATALOG_SCHEMA = pa.schema(
    [
        ("image_id", pa.string()),
        ("pid", pa.string()),
        ("role", pa.string()),
        ("captured_ms", pa.int64()),
        ("captured_iso", pa.string()),
        ("source_folder", pa.string()),
        ("batch_key", pa.string()),
        ("folder_status", pa.string()),
        ("layout", pa.string()),
        ("rel_path", pa.string()),
        ("size_bytes", pa.int64()),
        ("content_sha", pa.string()),
        ("duplicate_of", pa.string()),
        ("usable", pa.bool_()),
    ]
)

IDENTITY_SCHEMA = pa.schema(
    [
        ("pid", pa.string()),
        ("batch_key", pa.string()),
        ("source_folder", pa.string()),
        ("n_punches", pa.int64()),
        ("n_registrations", pa.int64()),
        ("first_ms", pa.int64()),
        ("last_ms", pa.int64()),
        ("span_days", pa.float64()),
        ("has_registration", pa.bool_()),
    ]
)


@dataclass(frozen=True)
class CatalogSummary:
    """Aggregate counts. Safe to print and to put in a report."""

    images: int
    usable_images: int
    identities: int
    punches: int
    registrations: int
    duplicates: int
    identities_without_registration: int
    folders: dict[str, str]
    by_status: dict[str, int]
    by_layout: dict[str, int]
    scan: dict[str, Any]
    duplicate_report: dict[str, Any]
    first_iso: str | None
    last_iso: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "images": self.images,
            "usable_images": self.usable_images,
            "identities": self.identities,
            "punches": self.punches,
            "registrations": self.registrations,
            "duplicate_images": self.duplicates,
            "identities_without_registration": self.identities_without_registration,
            "folders": self.folders,
            "images_by_folder_status": self.by_status,
            "images_by_layout": self.by_layout,
            "scan": self.scan,
            "duplicates": self.duplicate_report,
            "time_span": {"first": self.first_iso, "last": self.last_iso},
        }


def _batch_key(source_folder: str, folders: Sequence[SourceFolder]) -> str:
    from .folders import normalise_batch

    return normalise_batch(source_folder)


def build(
    adapter: DatasetAdapter,
    folders: Sequence[SourceFolder],
    pseudonymiser: Pseudonymiser,
    *,
    progress=None,
) -> tuple[pa.Table, pa.Table, CatalogSummary, set[str]]:
    """Scan, pseudonymise, de-duplicate and assemble both tables.

    Returns ``(catalog, identities, summary, employee_ids)``. The employee id
    set is returned **only** so the caller can write the privacy guard's HMAC
    denylist; it is never stored and the caller must not print it.
    """
    status_by_folder = {f.name: str(f.status) for f in folders}
    rows: list[dict[str, Any]] = []
    employee_ids: set[str] = set()
    hash_items: list[tuple[str, Path, int]] = []

    for raw in adapter.scan():
        image_id = stable_id(raw.rel_path)
        employee_ids.add(raw.employee_id)
        rows.append(
            {
                "image_id": image_id,
                "pid": pseudonymiser.pid(raw.employee_id),
                "role": str(raw.role),
                "captured_ms": raw.captured_ms,
                "captured_iso": to_iso(raw.captured_ms),
                "source_folder": raw.source_folder,
                "batch_key": _batch_key(raw.source_folder, folders),
                "folder_status": status_by_folder.get(raw.source_folder, "unknown"),
                "layout": str(raw.layout),
                "rel_path": raw.rel_path,
                "size_bytes": raw.size_bytes,
                "content_sha": None,
                "duplicate_of": None,
                "usable": True,
            }
        )
        hash_items.append((image_id, raw.path, raw.size_bytes))

    index = find_duplicates(hash_items, progress=progress)
    for row in rows:
        key = row["image_id"]
        row["content_sha"] = index.content_sha.get(key)
        row["duplicate_of"] = index.duplicate_of.get(key)
        row["usable"] = (
            key not in index.duplicate_of
            and row["folder_status"] == "active"
            and row["captured_ms"] is not None
        )

    catalog = pa.Table.from_pylist(rows, schema=CATALOG_SCHEMA)
    identities = _identity_table(rows)
    summary = _summarise(rows, folders, adapter, index, identities)
    return catalog, identities, summary, employee_ids


def _identity_table(rows: Sequence[dict[str, Any]]) -> pa.Table:
    by_pid: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not row["usable"]:
            continue
        entry = by_pid.setdefault(
            row["pid"],
            {
                "pid": row["pid"],
                "batch_key": row["batch_key"],
                "source_folder": row["source_folder"],
                "n_punches": 0,
                "n_registrations": 0,
                "first_ms": None,
                "last_ms": None,
                "span_days": 0.0,
                "has_registration": False,
            },
        )
        if row["role"] == str(Role.PUNCH):
            entry["n_punches"] += 1
        else:
            entry["n_registrations"] += 1
            entry["has_registration"] = True
        ms = row["captured_ms"]
        if ms is not None:
            entry["first_ms"] = ms if entry["first_ms"] is None else min(entry["first_ms"], ms)
            entry["last_ms"] = ms if entry["last_ms"] is None else max(entry["last_ms"], ms)
    for entry in by_pid.values():
        if entry["first_ms"] is not None and entry["last_ms"] is not None:
            entry["span_days"] = round((entry["last_ms"] - entry["first_ms"]) / 86_400_000, 2)
    ordered = [by_pid[pid] for pid in sorted(by_pid)]
    return pa.Table.from_pylist(ordered, schema=IDENTITY_SCHEMA)


def _summarise(
    rows: Sequence[dict[str, Any]],
    folders: Sequence[SourceFolder],
    adapter: DatasetAdapter,
    index,
    identities: pa.Table,
) -> CatalogSummary:
    by_status: dict[str, int] = {}
    by_layout: dict[str, int] = {}
    punches = registrations = 0
    first = last = None
    for row in rows:
        by_status[row["folder_status"]] = by_status.get(row["folder_status"], 0) + 1
        by_layout[row["layout"]] = by_layout.get(row["layout"], 0) + 1
        if row["usable"]:
            if row["role"] == str(Role.PUNCH):
                punches += 1
            else:
                registrations += 1
        ms = row["captured_ms"]
        if ms is not None:
            first = ms if first is None else min(first, ms)
            last = ms if last is None else max(last, ms)

    has_reg = identities.column("has_registration").to_pylist()
    return CatalogSummary(
        images=len(rows),
        usable_images=sum(1 for r in rows if r["usable"]),
        identities=identities.num_rows,
        punches=punches,
        registrations=registrations,
        duplicates=len(index.duplicate_of),
        identities_without_registration=sum(1 for value in has_reg if not value),
        folders={f.name: str(f.status) for f in folders},
        by_status=dict(sorted(by_status.items())),
        by_layout=dict(sorted(by_layout.items())),
        scan=adapter.stats.as_dict(),
        duplicate_report=index.report.as_dict(),
        first_iso=to_iso(first),
        last_iso=to_iso(last),
    )


def write(private_root: Path, catalog: pa.Table, identities: pa.Table) -> dict[str, int]:
    """Write both tables atomically. Returns the byte size of each file."""
    private_root.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for name, table in ((CATALOG_FILE, catalog), (IDENTITIES_FILE, identities)):
        target = private_root / name
        tmp = target.with_suffix(".tmp")
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(target)
        target.chmod(0o600)
        sizes[name] = target.stat().st_size
    return sizes


def read_catalog(private_root: Path) -> pa.Table:
    path = private_root / CATALOG_FILE
    if not path.is_file():
        raise FileNotFoundError("catalogue not found; run 'bharatface catalog build' first")
    return pq.read_table(path)


def read_identities(private_root: Path) -> pa.Table:
    path = private_root / IDENTITIES_FILE
    if not path.is_file():
        raise FileNotFoundError("identity table not found; run 'bharatface catalog build' first")
    return pq.read_table(path)


def layout_counts(catalog: pa.Table) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in catalog.column("layout").to_pylist():
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def iter_usable(catalog: pa.Table) -> Iterable[dict[str, Any]]:
    for row in catalog.to_pylist():
        if row["usable"]:
            yield row


__all__ = [
    "CATALOG_FILE",
    "CATALOG_SCHEMA",
    "IDENTITIES_FILE",
    "IDENTITY_SCHEMA",
    "CatalogSummary",
    "Layout",
    "build",
    "iter_usable",
    "layout_counts",
    "read_catalog",
    "read_identities",
    "write",
]
