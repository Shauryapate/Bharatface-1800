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

import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ..data.pseudonymise import PID_CHARS
from ..errors import BharatFaceError
from ..store import embeddings as embedding_store
from . import access_log, r0_records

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
    # phase 8: the quality-feature tables. Afterwards the table no longer
    # matches its hash, so 'quality features' must be rerun and every model
    # fitted on it refitted before 'study rq3' runs again (it refuses until then).
    ("quality/features-*.parquet", "pid"),
    ("review/queue.parquet", "pid"),
    ("review/items.parquet", "pid_a"),
    ("review/items.parquet", "pid_b"),
)

# Letters only, none of them hex or digits: an event id can never be read as a
# pid prefix, and the access log's digit-run redaction never alters it.
EVENT_ALPHABET = "ghjkmnpqrstvwxyz"
EVENT_CHARS = 8

# F1: a pid names one folder under each directory below, so it is exactly the
# pseudonymiser's output - PID_CHARS lowercase hex digits - and nothing else. ``.``,
# ``..``, an empty value or a path separator would otherwise reach a whole directory.
PID_PATTERN = re.compile(rf"[0-9a-f]{{{PID_CHARS}}}")


def validate_pid(pid: object) -> str:
    """Return ``pid`` if it is exactly PID_CHARS lowercase hex characters, else raise."""
    if not isinstance(pid, str) or not PID_PATTERN.fullmatch(pid):
        raise ValueError(f"the pid must be exactly {PID_CHARS} lowercase hexadecimal characters")
    return pid


# Directories whose per-identity contents are removed, when they exist.
PID_DIRECTORIES: tuple[str, ...] = ("crops", "embeddings", "gallery", "protocols", "review")

# --------------------------------------------------------------------- A111
# Interim rule (A111): erasure is refused while any embedding output it could not
# erase completely exists. forget_pid filters complete stores only, list_stores
# visits only folders whose name holds "__", and nothing visits the R0 quarantine,
# so a partial, corrupt, renamed, symlinked or quarantined store would keep an
# erased person's vectors while erasure reported success. The check reads names,
# and opens complete stores only to confirm they are consistent; it never moves,
# changes or deletes anything. A dry run reports the same blockers.
R0_PENDING_DIR = "r0-pending"
R0_QUARANTINE_DIR = "quarantine"
R0_ATTEMPT = re.compile(r"R0[ab]-\d{8}T\d{6}Z")
_STORE_FILES = frozenset({"index.parquet", "vectors.npy", "meta.json"})


class ErasureBlocked(BharatFaceError):
    pass


def _embedding_problems(private_root: Path) -> list[str]:
    """Every folder under embeddings/ holding store files must be a real, complete,
    consistent store that forget_pid visits. Folder names are reported only when
    they hold "__" (a pipeline key); any other name could be a pid."""
    root = private_root / embedding_store.EMBEDDINGS_DIR
    if root.is_symlink():
        return ["embeddings/ is a symlink"]
    if not root.is_dir():
        return []
    out: list[str] = []
    for d in sorted(root.iterdir()):
        label = f"embeddings/{d.name}" if "__" in d.name else "a folder in embeddings/"
        if d.is_symlink():
            out.append(f"{label} is a symlink")
            continue
        if not d.is_dir():
            continue
        try:
            names = {p.name for p in d.iterdir()}
        except OSError:
            out.append(f"{label} cannot be listed")
            continue
        if not (names & _STORE_FILES or any(n.endswith(".tmp") for n in names)):
            continue  # empty, per-person, or a run with parts only (forget drops those whole)
        if any((d / n).is_symlink() for n in names):
            out.append(f"{label} contains a symlink")
        elif any(n.endswith(".tmp") for n in names) or not embedding_store.is_complete(d):
            out.append(f"{label} is partial")
        elif "__" not in d.name:
            out.append(f"{label} holds a store that erasure would not visit")
        else:
            try:
                embedding_store.open_store(d)  # meta parses; rows of meta, index, vectors agree
            except Exception:
                out.append(f"{label} is unreadable or inconsistent")
    return out


def _pending_problems(private_root: Path) -> list[str]:
    """R0's attempt folders and quarantine (see the R0 runbook, PHASE_09 §14.10).

    An attempt is resolved only when ``r0_records.verify_appended`` re-proves its
    block in access.log (A113); any file named APPENDED is not enough."""
    pending = private_root / R0_PENDING_DIR
    if pending.is_symlink():
        return ["r0-pending is a symlink"]
    if not pending.exists():
        return []
    if not pending.is_dir():
        return ["r0-pending is not a folder"]
    out: list[str] = []
    for entry in sorted(pending.iterdir()):
        if entry.is_symlink() or not entry.is_dir():
            out.append("r0-pending holds an unexpected entry")
        elif entry.name == R0_QUARANTINE_DIR:
            if any(entry.iterdir()):
                out.append("a quarantined training store exists")
        elif not R0_ATTEMPT.fullmatch(entry.name):
            out.append("r0-pending holds an unexpected folder")
        elif r0_records.verify_appended(entry, private_root / access_log.LOG_FILE):
            # A113: a marker is never trusted alone; the block is re-proved in the log.
            out.append(f"the R0 attempt '{entry.name}' is unresolved (log not appended)")
    return out


def r0_blockers(private_root: Path) -> list[str]:
    """Why erasure must wait (A111); empty when it may proceed."""
    return _embedding_problems(private_root) + _pending_problems(private_root)


@dataclass
class ForgetResult:
    event_id: str  # random, not derived from the pid; matches the CLI output to the log line
    rows_removed: dict[str, int] = field(default_factory=dict)
    files_removed: int = 0
    directories_removed: int = 0
    bytes_removed: int = 0
    dry_run: bool = True
    blocked_by: list[str] = field(default_factory=list)  # A111: why --confirm would refuse

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "rows_removed": self.rows_removed,
            "files_removed": self.files_removed,
            "directories_removed": self.directories_removed,
            "megabytes_removed": round(self.bytes_removed / 1e6, 3),
            "dry_run": self.dry_run,
            "blocked_by": self.blocked_by,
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
    validate_pid(pid)  # F1: before any path is built or any file is read
    private_root = private_root.resolve()
    if not private_root.is_dir():
        raise FileNotFoundError("private root does not exist")
    blockers = r0_blockers(private_root)  # A111, before anything is read or written
    if confirm and blockers:
        raise ErasureBlocked(
            "erasure is paused (A111): "
            + "; ".join(blockers)
            + ". Nothing was changed; the owner must resolve these first."
        )
    event_id = "".join(secrets.choice(EVENT_ALPHABET) for _ in range(EVENT_CHARS))
    result = ForgetResult(event_id=event_id, dry_run=not confirm, blocked_by=blockers)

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
        base = (private_root / directory).resolve()
        target = (base / pid).resolve()
        # F1: exactly one direct child of this directory, inside the private folder
        if not base.is_relative_to(private_root) or target.parent != base or target.name != pid:
            raise ValueError("refusing to delete outside the identity's own folder")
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
            "event_id": result.event_id,
            "rows": result.total_rows,
            "files": result.files_removed,
            "dry_run": result.dry_run,
        },
    )
    return result
