"""Erasure of one identity's derived data.

Governance: *``forget <id>`` deletes that identity's crops, embeddings and
pair-list rows and records the action*, and *the delete command logs counts of
files removed*.

Three properties this implementation holds to:

* **The raw dataset is never touched.** Only the private folder is written to.
  A path outside it is a programming error and raises.
* **Dry run by default.** ``forget`` reports what it would remove; removal
  happens only with ``confirm=True``, because erasure cannot be undone.
* **Derived rows are rewritten, not just marked.** The identity disappears from
  the catalogue, identity table, splits, research set and QA labels, so no
  later stage can resurrect it.

The caller passes a **pid**, not an employee id, so an employee id never has to
be typed into a terminal. ``bharatface forget`` accepts an employee id too and
pseudonymises it immediately, in memory, before anything else happens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from . import access_log

# (file name, column holding the pid). Tables are rewritten without that pid.
PID_TABLES: tuple[tuple[str, str], ...] = (
    ("catalog.parquet", "pid"),
    ("identities.parquet", "pid"),
    ("splits.parquet", "pid"),
    ("research_set.parquet", "pid"),
    ("qa_labels.parquet", "pid"),
    ("detections.parquet", "pid"),  # phase 3
)

# Chunked result files (phase 3) and frozen protocol lists (phase 4). A
# protocol list rewritten here no longer matches its frozen hash, so the
# benchmark refuses it until the lists are deliberately rebuilt.
PID_TABLE_GLOBS: tuple[tuple[str, str], ...] = (
    ("alignment/*/part-*.parquet", "pid"),
    ("protocols/*/P*.parquet", "pid"),
    # phase 6: audit outputs, exclusion list and the review queue. Pair tables
    # name two people; a row goes if either is the erased person. Afterwards
    # 'noise freeze' and the clean lists must be rebuilt (their hashes change).
    ("noise/images.parquet", "pid"),
    ("noise/identities.parquet", "pid"),
    ("noise/exclusions.parquet", "pid"),
    ("noise/pairs.parquet", "pid_a"),
    ("noise/pairs.parquet", "pid_b"),
    # phase 7: the SFace sensitivity audit (same tables, own folder) and the
    # P4 longitudinal lists next to the other protocol lists
    ("noise-sface/images.parquet", "pid"),
    ("noise-sface/identities.parquet", "pid"),
    ("noise-sface/exclusions.parquet", "pid"),
    ("noise-sface/pairs.parquet", "pid_a"),
    ("noise-sface/pairs.parquet", "pid_b"),
    ("review/queue.parquet", "pid"),
    ("review/items.parquet", "pid_a"),
    ("review/items.parquet", "pid_b"),
)

# Directories whose per-identity contents are removed, when they exist.
PID_DIRECTORIES: tuple[str, ...] = ("crops", "embeddings", "gallery", "protocols", "review")


@dataclass
class ForgetResult:
    pid_prefix: str  # first 4 characters only, enough to match the log line
    rows_removed: dict[str, int] = field(default_factory=dict)
    files_removed: int = 0
    directories_removed: int = 0
    bytes_removed: int = 0
    dry_run: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "pid_prefix": self.pid_prefix,
            "rows_removed": self.rows_removed,
            "files_removed": self.files_removed,
            "directories_removed": self.directories_removed,
            "megabytes_removed": round(self.bytes_removed / 1e6, 3),
            "dry_run": self.dry_run,
        }

    @property
    def total_rows(self) -> int:
        return sum(self.rows_removed.values())


def _filter_table(path: Path, column: str, pid: str, confirm: bool) -> int:
    table = pq.read_table(path)
    if column not in table.column_names:
        return 0
    values = table.column(column).to_pylist()
    keep = [i for i, value in enumerate(values) if value != pid]
    removed = table.num_rows - len(keep)
    if removed and confirm:
        filtered = table.take(pa.array(keep, type=pa.int64()))
        tmp = path.with_suffix(".tmp")
        pq.write_table(filtered, tmp, compression="zstd")
        tmp.replace(path)
        path.chmod(0o600)
    return removed


def _remove_tree(path: Path) -> tuple[int, int]:
    files = size = 0
    for child in sorted(path.rglob("*"), reverse=True):
        if child.is_file() or child.is_symlink():
            size += child.stat().st_size if child.is_file() else 0
            child.unlink()
            files += 1
        elif child.is_dir():
            child.rmdir()
    path.rmdir()
    return files, size


def forget(private_root: Path, pid: str, *, confirm: bool = False) -> ForgetResult:
    """Remove every trace of one identity from the private folder."""
    private_root = private_root.resolve()
    if not private_root.is_dir():
        raise FileNotFoundError("private root does not exist")
    result = ForgetResult(pid_prefix=pid[:4], dry_run=not confirm)

    for name, column in PID_TABLES:
        path = private_root / name
        if path.is_file():
            removed = _filter_table(path, column, pid, confirm)
            if removed:
                result.rows_removed[name] = removed

    for pattern, column in PID_TABLE_GLOBS:
        removed_total = 0
        for path in sorted(private_root.glob(pattern)):
            removed_total += _filter_table(path, column, pid, confirm)
        if removed_total:
            result.rows_removed[pattern] = result.rows_removed.get(pattern, 0) + removed_total

    # Embedding stores (phase 4): one array per pipeline, rewritten without the
    # person's rows; an unfinished run of a pipeline is dropped entirely.
    from ..store import embeddings as embedding_store

    store_rows = store_parts = 0
    for directory in embedding_store.list_stores(private_root):
        rows, parts = embedding_store.forget_pid(directory, pid, confirm=confirm)
        store_rows += rows
        store_parts += parts
    if store_rows:
        result.rows_removed["embeddings/*/vectors.npy"] = store_rows
    result.files_removed += store_parts

    for directory in PID_DIRECTORIES:
        target = (private_root / directory / pid).resolve()
        if not target.is_relative_to(private_root):  # pragma: no cover - defensive
            raise ValueError("refusing to delete outside the private folder")
        if not target.is_dir():
            continue
        if confirm:
            files, size = _remove_tree(target)
        else:
            files = sum(1 for p in target.rglob("*") if p.is_file())
            size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
        result.files_removed += files
        result.bytes_removed += size
        result.directories_removed += 1

    access_log.record(
        private_root,
        "forget",
        details={
            "pid_prefix": result.pid_prefix,
            "rows": result.total_rows,
            "files": result.files_removed,
            "dry_run": result.dry_run,
        },
    )
    return result
