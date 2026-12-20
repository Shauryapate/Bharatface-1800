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

**Two phases (A118).** *Preflight* reads everything erasure would touch and
refuses - changing nothing, logging nothing - when any path is unsafe: a symlink
at any component (folders are opened one component at a time with
``O_NOFOLLOW``, relative to the folder above), a mount point inside the private
folder (read from ``/proc/self/mountinfo``, so bind mounts count), a folder on
another filesystem, a table that is not a regular file or cannot be read, an
unsafe ``access.log``, or files staged by an earlier, interrupted erasure.
*Commit* (``confirm=True`` only) writes every rewritten file next to its original
as ``<name>.forget-<event id>.tmp``, swaps each in with a rename, then deletes
the identity folders through the folder descriptors preflight opened.

* A staging failure removes this attempt's staged files, verifies they are gone
  and raises :class:`ErasureStagingFailed`. No original changed and nothing is
  logged, because nothing was erased.
* A swap or deletion failure abandons the rest, removes the unused staged files,
  appends a ``forget-incomplete`` line holding only the event id, and raises
  :class:`ErasureIncomplete`. ``KeyboardInterrupt`` and ``SystemExit`` get the
  same cleanup and log attempt, then are re-raised unchanged with a note.
* Each destination, staged file and folder is re-checked (device, inode, size,
  nanosecond times) immediately before it is swapped or deleted; one that fails
  is not touched and commit stops. A table inside a folder to be deleted is not
  rewritten (the deletion removes it), so deleted folders need no allowance for
  this erasure's own writes. Only a folder's top level is checked.
* If every change was made but the success line cannot be appended,
  :class:`ErasureNotLogged` says so; it is never logged as incomplete.

``forget`` and :func:`remove_staged` hold an exclusive ``flock`` on the private
root from before the A111 check to the end, so they never interleave with each
other. No other writer takes it.

Limits: the re-check is check-then-act, so a writer that ignores the lock can
still act between a check and its step - run erasure while nothing else writes.
No filesystem swaps several files as one unit, and no signal handler is
installed: a crash, power loss, SIGKILL, SIGTERM or SIGHUP during commit can
leave erasure part-done *without* cleanup or a ``forget-incomplete`` line.
Hard-linked copies outside the folder keep their rows; the root is opened by
path; mounts are checked once, in preflight. Re-running ``forget``
finishes an interrupted erasure; :func:`remove_staged` and A118 in
docs/04_DECISIONS.md give the recovery order, including the case that needs the
owner (an embedding store interrupted between its file swaps).
"""

from __future__ import annotations

import contextlib
import fcntl
import fnmatch
import io
import json
import os
import re
import secrets
import shutil
import stat
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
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


# --------------------------------------------------------------------- A118: two phases

MOUNTINFO = Path("/proc/self/mountinfo")
_EVENT_ID = re.compile(rf"[{EVENT_ALPHABET}]{{{EVENT_CHARS}}}")
_STAGED_NAME = re.compile(rf"(.+)\.forget-([{EVENT_ALPHABET}]{{{EVENT_CHARS}}})\.tmp")
_UNSAFE = "refusing to delete outside the identity's own folder or through an unsafe path"

# Indirections a test replaces to fail one exact step; production never changes them.
_replace = os.replace
_rmtree = shutil.rmtree
_unlink = os.unlink


class UnsafeErasureTarget(ErasureBlocked, ValueError):
    """Preflight refused: nothing was changed and nothing was logged."""


class ErasureStagingFailed(BharatFaceError):
    """Staging failed before any original was replaced; nothing was erased or logged."""

    def __init__(self, cause: str, cleanup_verified: bool) -> None:
        self.cleanup_verified = cleanup_verified
        super().__init__(
            f"erasure stopped while staging ({cause}): " + _staging_stopped_text(cleanup_verified)
        )


def _staging_stopped_text(cleanup_verified: bool) -> str:
    return "no original was changed and nothing was logged; " + (
        "this attempt's staged files were removed and verified gone"
        if cleanup_verified
        else "this attempt's staged files could NOT all be verified as removed; a dry run"
        " lists them and remove_staged removes them (A118)"
    )


def _incomplete_text(event_id: str, audit_logged: bool, cleanup_verified: bool) -> str:
    audit = (
        "a forget-incomplete line was appended to access.log"
        if audit_logged
        else "the forget-incomplete line could NOT be confirmed as appended to access.log"
    )
    cleanup = (
        "unused staged files were removed and verified gone"
        if cleanup_verified
        else "unused staged files could NOT all be verified as removed"
    )
    return (
        f"erasure {event_id} stopped part-way; some of the person's data may remain; {audit};"
        f" {cleanup}. Follow the A118 recovery steps, then run forget again"
    )


class ErasureIncomplete(BharatFaceError):
    """A swap or a deletion failed after commit began."""

    def __init__(self, event_id: str, cause: str, audit_logged: bool, cleanup_verified: bool):
        self.event_id = event_id
        self.audit_logged = audit_logged
        self.cleanup_verified = cleanup_verified
        super().__init__(f"({cause}) " + _incomplete_text(event_id, audit_logged, cleanup_verified))


class ErasureNotLogged(BharatFaceError):
    """Every planned change was made, but the success line could not be appended."""

    def __init__(self, event_id: str, cause: str) -> None:
        self.event_id = event_id
        super().__init__(
            f"erasure {event_id} COMPLETED - every planned change was made - but its"
            f" access.log line could not be appended ({cause}). This is not an incomplete"
            " erasure: nothing remains to erase. Note the event id, fix access.log, then run"
            " forget without --confirm, which logs that nothing remains (A118)"
        )


class _ChangedSincePreflight(OSError):
    pass


def _ident(st: os.stat_result) -> tuple[int, int, int, int, int]:
    """What must not change between preflight and commit: device, inode, size and
    the nanosecond modification and change times."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _label(rel: tuple[str, ...]) -> str:
    """A printable relative path. A pid-like or id-like component is never shown."""
    parts = []
    for p in rel:
        if PID_PATTERN.fullmatch(p):
            parts.append("<pid>")
        elif access_log.ID_LIKE.search(p):
            parts.append("<redacted>")
        else:
            parts.append(p)
    return "/".join(parts) or "."


class _Tree:
    """Folders under the private root, each opened relative to the one above it
    without following a link and checked to be on the root's filesystem. They stay
    open, so commit acts on the very folders preflight checked."""

    def __init__(self, root: Path) -> None:
        self.root = root
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        self.dev = os.fstat(fd).st_dev
        self._fds: dict[tuple[str, ...], int] = {(): fd}
        self._skip: set[tuple[str, ...]] = set()
        self.problems: list[str] = []
        # (parent, name) -> identity of each file read and folder opened in preflight
        self.seen: dict[tuple[tuple[str, ...], str], tuple[int, int, int, int, int]] = {}

    def lock(self) -> None:
        """Serialise erasures and recoveries. An advisory flock on the private root:
        it excludes other forget/remove_staged runs only - no other writer takes it."""
        try:
            fcntl.flock(self._fds[()], fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ErasureBlocked(
                "another erasure or recovery is running on this private folder; nothing was"
                " changed or logged"
            ) from None

    def check(self, parent: tuple[str, ...], name: str) -> bool:
        """True when the entry is unchanged since preflight, False when it is gone;
        raises when it is anything else (another file, or changed in place)."""
        st = self.lstat(parent, name)
        if st is None:
            return False
        if _ident(st) != self.seen.get((parent, name)):
            raise _ChangedSincePreflight("a target changed since preflight")
        return True

    def close(self) -> None:
        for fd in self._fds.values():
            with contextlib.suppress(OSError):
                os.close(fd)
        self._fds.clear()

    def problem(self, text: str) -> None:
        if text not in self.problems:
            self.problems.append(text)

    def fd(self, rel: tuple[str, ...]) -> int:
        return self._fds[rel]

    def lstat(self, parent: tuple[str, ...], name: str) -> os.stat_result | None:
        try:
            return os.stat(name, dir_fd=self._fds[parent], follow_symlinks=False)
        except FileNotFoundError:
            return None

    def names(self, rel: tuple[str, ...]) -> list[str]:
        fd = self.dir(rel)
        return sorted(os.listdir(fd)) if fd is not None else []

    def dir(self, rel: tuple[str, ...]) -> int | None:
        """The open folder ``rel``; None when absent, not a folder, or unsafe (recorded)."""
        if rel in self._fds:
            return self._fds[rel]
        if rel in self._skip:
            return None
        parent = self.dir(rel[:-1])
        st = None if parent is None else self.lstat(rel[:-1], rel[-1])
        if st is None or not (stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode)):
            self._skip.add(rel)  # absent, or a file where a folder would be: nothing to visit
            return None
        self._skip.add(rel)
        if stat.S_ISLNK(st.st_mode):
            self.problem(f"{_label(rel)} is a symlink")
            return None
        try:
            fd = os.open(rel[-1], os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        except OSError:
            self.problem(f"{_label(rel)} cannot be opened safely")
            return None
        opened = os.fstat(fd)
        if opened.st_dev != self.dev:
            os.close(fd)
            self.problem(f"{_label(rel)} is on another filesystem")
            return None
        self._skip.discard(rel)
        self._fds[rel] = fd
        self.seen[(rel[:-1], rel[-1])] = _ident(opened)
        return fd

    def read(self, parent: tuple[str, ...], name: str) -> bytes | None:
        """A regular file's bytes: never through a link, never blocking on a FIFO."""
        label = _label((*parent, name))
        try:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            fd = os.open(name, flags, dir_fd=self._fds[parent])
        except OSError:
            self.problem(f"{label} is a symlink or cannot be opened")
            return None
        try:
            st = os.fstat(fd)  # the opened file itself, not the name
            if not stat.S_ISREG(st.st_mode):
                self.problem(f"{label} is not a regular file")
                return None
            if st.st_dev != self.dev:
                self.problem(f"{label} is on another filesystem")
                return None
            with os.fdopen(os.dup(fd), "rb") as handle:
                data = handle.read()
            self.seen[(parent, name)] = _ident(st)  # of the very file just read
            return data
        except OSError:
            self.problem(f"{label} cannot be read")
            return None
        finally:
            os.close(fd)


def _unescape(field_: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field_)


def _mount_problems(root: Path) -> list[str]:
    """Every mount point the kernel lists, bind mounts included; any strictly inside
    the private folder refuses. Unreadable or malformed: refuse (fail closed)."""
    try:
        lines = MOUNTINFO.read_text(encoding="utf-8", errors="surrogateescape").splitlines()
    except OSError:
        return ["mount points cannot be checked (mountinfo is unreadable)"]
    if not lines:
        return ["mount points cannot be checked (mountinfo is empty)"]
    for line in lines:
        fields = line.split(" ")
        if len(fields) < 5 or not fields[4].startswith("/"):
            return ["mount points cannot be checked (mountinfo is malformed)"]
        point = Path(_unescape(fields[4]))
        if point != root and point.is_relative_to(root):
            return ["a mount point exists inside the private folder"]
    return []


def _glob_dirs(tree: _Tree, segments: list[str]) -> list[tuple[str, ...]]:
    """The folders matching ``segments``, walked without following any link."""
    dirs: list[tuple[str, ...]] = [()]
    for segment in segments:
        found = []
        for d in dirs:
            for name in tree.names(d):
                if fnmatch.fnmatchcase(name, segment) and tree.dir((*d, name)) is not None:
                    found.append((*d, name))
        dirs = found
    return dirs


def _glob(tree: _Tree, pattern: str) -> Iterator[tuple[tuple[str, ...], str]]:
    *segments, last = pattern.split("/")
    for d in _glob_dirs(tree, segments):
        for name in tree.names(d):
            if fnmatch.fnmatchcase(name, last):
                yield d, name


def _store_dirs(tree: _Tree) -> list[tuple[str, ...]]:
    base = (embedding_store.EMBEDDINGS_DIR,)
    return [(*base, n) for n in tree.names(base) if "__" in n and tree.dir((*base, n)) is not None]


def _staging_dirs(tree: _Tree) -> list[tuple[str, ...]]:
    """Every folder erasure may stage a file in."""
    dirs: list[tuple[str, ...]] = [()]
    for pattern, _ in PID_TABLE_GLOBS:
        dirs += _glob_dirs(tree, pattern.split("/")[:-1])
    dirs += _store_dirs(tree)
    return list(dict.fromkeys(dirs))


def _stageable(name: str) -> bool:
    """A file name erasure rewrites (so ``<name>.forget-<id>.tmp`` may be its staging)."""
    store = {embedding_store.INDEX_FILE, embedding_store.VECTORS_FILE, embedding_store.META_FILE}
    if name in store or name in {n for n, _ in PID_TABLES}:
        return True
    return any(fnmatch.fnmatchcase(name, p.split("/")[-1]) for p, _ in PID_TABLE_GLOBS)


def _leftovers(tree: _Tree, event_id: str | None = None) -> list[tuple[tuple[str, ...], str, str]]:
    out = []
    for d in _staging_dirs(tree):
        for name in tree.names(d):
            m = _STAGED_NAME.fullmatch(name)
            if m and (event_id is None or m.group(2) == event_id):
                out.append((d, name, m.group(2)))
    return out


def _stray_tmp(tree: _Tree) -> list[tuple[tuple[str, ...], str]]:
    """``*.tmp`` files left by interrupted writers (not erasure staging, not embedding stores)."""
    stores = set(_store_dirs(tree))
    out = []
    for d in _staging_dirs(tree):
        if d in stores:
            continue  # A111 already reports a .tmp file in an embedding store
        for name in tree.names(d):
            if name.endswith(".tmp") and not _STAGED_NAME.fullmatch(name):
                st = tree.lstat(d, name)
                if st is not None and not stat.S_ISDIR(st.st_mode):
                    out.append((d, name))
    return out


def _without(table: pa.Table, column: str, pid: str) -> tuple[int, pa.Table]:
    if column not in table.column_names:
        return 0, table
    values = table.column(column).to_pylist()
    keep = [i for i, value in enumerate(values) if value != pid]
    if len(keep) == table.num_rows:
        return 0, table
    return table.num_rows - len(keep), table.take(pa.array(keep, type=pa.int64()))


def _count(tree: _Tree, parent: tuple[str, ...], name: str) -> tuple[int, int]:
    """Entries (files, links, others) and regular-file bytes below a folder; no link followed."""
    files = size = 0
    walk = os.fwalk(name, dir_fd=tree.fd(parent), follow_symlinks=False)
    for _, dirnames, filenames, dfd in walk:
        for entry in (*dirnames, *filenames):
            st = os.stat(entry, dir_fd=dfd, follow_symlinks=False)
            if not stat.S_ISDIR(st.st_mode):
                files += 1
                size += st.st_size if stat.S_ISREG(st.st_mode) else 0
    return files, size


@dataclass
class _Plan:
    # (folder, file name, new content) in swap order; filled only when confirming
    files: list[tuple[tuple[str, ...], str, bytes]] = field(default_factory=list)
    parts: list[tuple[str, ...]] = field(default_factory=list)  # stores whose parts/ goes
    folders: list[tuple[str, ...]] = field(default_factory=list)  # (directory,) holding <pid>/


def _plan_store(
    tree: _Tree, rel: tuple[str, ...], pid: str, plan: _Plan, result: ForgetResult, confirm: bool
) -> None:
    es = embedding_store
    st = {n: tree.lstat(rel, n) for n in (es.INDEX_FILE, es.VECTORS_FILE, es.META_FILE)}
    for n, s in st.items():
        if s is not None and stat.S_ISLNK(s.st_mode):
            tree.problem(f"{_label((*rel, n))} is a symlink")
    if all(s is not None and stat.S_ISREG(s.st_mode) for s in st.values()):
        try:
            index = pq.read_table(pa.BufferReader(tree.read(rel, es.INDEX_FILE)))
            new_index, keep, removed = es.drop_pid(index, pid)
        except Exception:
            tree.problem(f"{_label((*rel, es.INDEX_FILE))} cannot be read")
            removed = 0
        if removed:
            key = "embeddings/*/vectors.npy"
            result.rows_removed[key] = result.rows_removed.get(key, 0) + removed
        if removed and confirm:
            try:
                meta = json.loads(tree.read(rel, es.META_FILE))
                vectors = np.load(io.BytesIO(tree.read(rel, es.VECTORS_FILE)), allow_pickle=False)
                if len(vectors) != len(keep):
                    raise ValueError("rows differ")
            except Exception:
                tree.problem(f"{_label(rel)} cannot be read or is inconsistent")
            else:
                plan.files += [
                    (rel, es.VECTORS_FILE, es.array_bytes(vectors[keep])),
                    (rel, es.INDEX_FILE, es.table_bytes(new_index)),
                    (rel, es.META_FILE, es.json_bytes(es.erased_meta(meta, new_index.num_rows))),
                ]  # meta last: a store with a meta.json is complete
    if tree.dir((*rel, es.PARTS_DIR)) is not None:
        files, _ = _count(tree, rel, es.PARTS_DIR)
        if files:
            plan.parts.append(rel)
            result.files_removed += files


def _preflight(
    tree: _Tree, pid: str, result: ForgetResult, *, confirm: bool, a111: list[str]
) -> _Plan:
    """Phase 1: read everything, write nothing. Raises UnsafeErasureTarget on any problem."""
    plan = _Plan()
    for text in _mount_problems(tree.root):
        tree.problem(text)
    log = tree.lstat((), access_log.LOG_FILE)
    if log is not None and not stat.S_ISREG(log.st_mode):
        tree.problem("access.log is a symlink or not a regular file")

    tables: dict[tuple[tuple[str, ...], str], pa.Table] = {}
    changed: list[tuple[tuple[str, ...], str]] = []

    def visit(d: tuple[str, ...], name: str, column: str, key: str) -> None:
        k = (d, name)
        if k not in tables:
            data = tree.read(d, name)  # refuses a link, a folder, a FIFO
            if data is None:
                return
            try:
                tables[k] = pq.read_table(pa.BufferReader(data))
            except Exception:
                tree.problem(f"{_label((*d, name))} cannot be read as a table")
                return
        removed, tables[k] = _without(tables[k], column, pid)
        if removed:
            result.rows_removed[key] = result.rows_removed.get(key, 0) + removed
            if k not in changed:
                changed.append(k)

    for name, column in PID_TABLES:
        if tree.lstat((), name) is not None:
            visit((), name, column, name)
    for pattern, column in PID_TABLE_GLOBS:
        for d, name in _glob(tree, pattern):
            visit(d, name, column, pattern)
    if confirm:
        plan.files += [(d, n, embedding_store.table_bytes(tables[(d, n)])) for d, n in changed]

    mark = len(tree.problems)
    for rel in _store_dirs(tree):
        _plan_store(tree, rel, pid, plan, result, confirm)
    if a111:
        # A111 already refuses --confirm and the dry run lists why (blocked_by).
        del tree.problems[mark:]

    for directory in PID_DIRECTORIES:
        base = (directory,)
        if tree.dir(base) is None:
            continue
        st = tree.lstat(base, pid)
        if st is None or not (stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode)):
            continue
        if stat.S_ISLNK(st.st_mode):
            tree.problem(f"{_label((*base, pid))} is a symlink")
            continue
        if tree.dir((*base, pid)) is None:
            continue
        files, size = _count(tree, base, pid)
        plan.folders.append(base)
        result.files_removed += files
        result.bytes_removed += size
        result.directories_removed += 1

    for d, name, event in _leftovers(tree):
        tree.problem(
            f"{_label((*d, name))} was staged by the interrupted erasure {event};"
            " remove it with remove_staged (A118)"
        )
    # A writer killed between write and rename leaves a full copy (catalog.tmp,
    # P1.parquet.tmp, ...) that still holds the person's rows and that erasure does not
    # rewrite. Refuse while any exists; the erasure's own staged files are reported above.
    strays = _stray_tmp(tree)
    if strays:
        tree.problem(
            f"{len(strays)} interrupted-writer .tmp file(s) may still hold rows: "
            + ", ".join(_label((*d, n)) for d, n in strays)
            + "; remove or finish that write, then run forget again"
        )
    if tree.problems:
        also = f". A111 also reports: {'; '.join(a111)}" if a111 else ""
        raise UnsafeErasureTarget(
            f"{_UNSAFE}; nothing was changed or logged: " + "; ".join(tree.problems) + also
        )
    # A file inside a folder this erasure deletes is not rewritten first: the deletion
    # removes it. So a deleted folder stays exactly as preflight saw it, and its identity
    # check never has to allow for this erasure's own writes (rows are still counted).
    doomed = [(*b, pid) for b in plan.folders]
    doomed += [(*r, embedding_store.PARTS_DIR) for r in plan.parts]
    plan.files = [f for f in plan.files if not any(f[0][: len(t)] == t for t in doomed)]
    return plan


def _create_staged(dir_fd: int, name: str) -> int:
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dir_fd)
    os.fchmod(fd, 0o600)
    return fd


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


_Ident = tuple[int, int, int, int, int]


def _discard(
    tree: _Tree, staged: list[tuple[tuple[str, ...], str, str]], written: dict[Any, _Ident]
) -> bool:
    """Remove this attempt's staged files; True only when each is verified gone.

    A fully written staged file is removed only while it is still the file this
    attempt wrote (same identity); a replaced one is left in place, unverified."""
    for d, tmp, _ in staged:
        with contextlib.suppress(OSError):
            st = tree.lstat(d, tmp)
            want = written.get((d, tmp))
            if st is not None and (want is None or _ident(st) == want):
                _unlink(tmp, dir_fd=tree.fd(d))
    try:
        return all(tree.lstat(d, tmp) is None for d, tmp, _ in staged)
    except OSError:
        return False


def _log_incomplete(root: Path, event_id: str) -> bool:
    try:
        access_log.record(root, "forget-incomplete", details={"event_id": event_id})
    except Exception:
        return False
    return True


def _shielded(step, *args) -> tuple[Any, BaseException | None]:
    """Run one cleanup step; a further interruption inside it is caught and handed
    back, so it cannot replace the exception that started the cleanup."""
    try:
        return step(*args), None
    except BaseException as late:
        return None, late


def _note_late(exc: BaseException, late: BaseException | None) -> None:
    if late is not None:
        exc.add_note(
            f"forget: a further {type(late).__name__} during cleanup was absorbed; cleanup"
            " and the audit attempt may be incomplete (A118)"
        )


def _check_staged(tree: _Tree, d: tuple[str, ...], tmp: str, want: _Ident) -> None:
    """The staged file must still be the regular file this attempt wrote."""
    st = tree.lstat(d, tmp)
    if st is None:
        raise _ChangedSincePreflight("a staged file vanished before its swap")
    if not stat.S_ISREG(st.st_mode) or _ident(st) != want:
        raise _ChangedSincePreflight("a staged file was replaced before its swap")


def _remove_folder(tree: _Tree, parent: tuple[str, ...], name: str) -> None:
    # Identity re-checked immediately before; rmtree then re-checks for a link swap
    # itself (lstat, open, samestat). Another writer can still act between the two.
    if tree.check(parent, name):
        _rmtree(name, dir_fd=tree.fd(parent))  # fd-based: never follows a link inside


def _commit(tree: _Tree, plan: _Plan, pid: str, event_id: str) -> None:
    """Phase 2: stage everything, then swap, then delete.

    ``KeyboardInterrupt`` and ``SystemExit`` get the same cleanup (and, once swapping
    began, the same forget-incomplete attempt) as an error; the interruption itself
    is then re-raised unchanged, with a note saying what was done. A further
    interruption arriving inside a cleanup step is absorbed and noted; one arriving
    between those steps can still replace the original (A118)."""
    staged: list[tuple[tuple[str, ...], str, str]] = []
    written: dict[Any, _Ident] = {}  # (folder, staged name) -> identity once written
    try:
        for d, name, data in plan.files:
            tmp = f"{name}.forget-{event_id}.tmp"
            fd = _create_staged(tree.fd(d), tmp)
            staged.append((d, tmp, name))
            try:
                _write_all(fd, data)
                os.fsync(fd)
                written[(d, tmp)] = _ident(os.fstat(fd))
            finally:
                os.close(fd)
    except BaseException as exc:
        cleaned, late = _shielded(_discard, tree, staged, written)
        cleaned = bool(cleaned)
        if not isinstance(exc, Exception):  # an interruption: never swallowed
            exc.add_note("forget: interrupted while staging; " + _staging_stopped_text(cleaned))
            _note_late(exc, late)
            raise
        failure = ErasureStagingFailed(type(exc).__name__, cleaned)
        _note_late(failure, late)
        raise failure from None

    pending = list(staged)
    try:
        for d, tmp, name in staged:
            if not tree.check(d, name):  # same file preflight read, unchanged
                raise _ChangedSincePreflight("a file vanished since preflight")
            _check_staged(tree, d, tmp, written[(d, tmp)])  # still what this attempt wrote
            _replace(tmp, name, src_dir_fd=tree.fd(d), dst_dir_fd=tree.fd(d))
            pending.pop(0)
        for d in dict.fromkeys(d for d, _, _ in staged):
            os.fsync(tree.fd(d))
        for rel in plan.parts:
            _remove_folder(tree, rel, embedding_store.PARTS_DIR)
        for base in plan.folders:
            validate_pid(pid)  # F1: the one name ever deleted inside an identity directory
            _remove_folder(tree, base, pid)
    except BaseException as exc:
        cleaned, late = _shielded(_discard, tree, pending, written)
        logged, later = _shielded(_log_incomplete, tree.root, event_id)
        cleaned, logged, late = bool(cleaned), bool(logged), late or later
        if not isinstance(exc, Exception):  # an interruption: never swallowed
            exc.add_note("forget: " + _incomplete_text(event_id, logged, cleaned))
            _note_late(exc, late)
            raise
        failure = ErasureIncomplete(event_id, type(exc).__name__, logged, cleaned)
        _note_late(failure, late)
        raise failure from None


def forget(private_root: Path, pid: str, *, confirm: bool = False) -> ForgetResult:
    """Remove every trace of one identity from the private folder (two phases, A118)."""
    validate_pid(pid)  # F1: before any path is built or any file is read
    private_root = private_root.resolve()
    if not private_root.is_dir():
        raise FileNotFoundError("private root does not exist")
    tree = _Tree(private_root)
    try:
        # The lock comes first: another erasure's staged files must read as "another
        # erasure is running", never as an A111 partial store. Held until the log line.
        tree.lock()
        blockers = r0_blockers(private_root)  # A111, before anything is read or written
        if confirm and blockers:
            raise ErasureBlocked(
                "erasure is paused (A111): "
                + "; ".join(blockers)
                + ". Nothing was changed; the owner must resolve these first."
            )
        event_id = "".join(secrets.choice(EVENT_ALPHABET) for _ in range(EVENT_CHARS))
        result = ForgetResult(event_id=event_id, dry_run=not confirm, blocked_by=blockers)
        plan = _preflight(tree, pid, result, confirm=confirm, a111=blockers)
        if confirm:
            _commit(tree, plan, pid, event_id)
        details = {
            "event_id": result.event_id,
            "rows": result.total_rows,
            "files": result.files_removed,
            "dry_run": result.dry_run,
        }
        try:
            access_log.record(private_root, "forget", details=details)
        except BaseException as exc:
            if not confirm:
                raise  # a dry run changed nothing; the plain error is accurate
            if not isinstance(exc, Exception):  # an interruption: never swallowed
                exc.add_note(
                    f"forget: erasure {event_id} COMPLETED; its access.log line may not have"
                    " been appended (A118)"
                )
                raise
            raise ErasureNotLogged(event_id, type(exc).__name__) from None
    finally:
        tree.close()
    return result


def pid_present(private_root: Path, pid: str) -> bool:
    """Read-only: would erasing this pid remove any row or folder? Nothing is written or logged."""
    validate_pid(pid)
    private_root = private_root.resolve()
    if not private_root.is_dir():
        raise FileNotFoundError("private root does not exist")
    tree = _Tree(private_root)
    try:
        tree.lock()
        result = ForgetResult(event_id="", dry_run=True)
        _preflight(tree, pid, result, confirm=False, a111=r0_blockers(private_root))
    finally:
        tree.close()
    return result.total_rows > 0 or result.files_removed > 0 or result.directories_removed > 0


def remove_staged(private_root: Path, event_id: str, *, confirm: bool = False) -> list[str]:
    """A118 recovery: the files one interrupted erasure staged, found by exact name.

    Lists (dry run) or removes (``confirm=True``) only regular files named
    ``<rewritten file>.forget-<event_id>.tmp`` in the folders erasure stages into.
    They are already-filtered copies, never the erased person's rows. Any other
    match, a link, or an unsafe folder refuses everything. Each removal is
    verified; the labels returned never show a pid.
    """
    if not isinstance(event_id, str) or not _EVENT_ID.fullmatch(event_id):
        raise ValueError(f"the event id must be {EVENT_CHARS} letters from {EVENT_ALPHABET}")
    root = private_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError("private root does not exist")
    tree = _Tree(root)
    try:
        tree.lock()
        for text in _mount_problems(root):
            tree.problem(text)
        found = _leftovers(tree, event_id)
        for d, name, _ in found:
            st = tree.lstat(d, name)
            base = _STAGED_NAME.fullmatch(name).group(1)
            if st is None or not stat.S_ISREG(st.st_mode) or not _stageable(base):
                tree.problem(f"{_label((*d, name))} is not a staged file erasure writes")
            else:
                tree.seen[(d, name)] = _ident(st)
        if tree.problems:
            raise UnsafeErasureTarget(
                f"{_UNSAFE}; nothing was removed: " + "; ".join(tree.problems)
            )
        labels = [_label((*d, name)) for d, name, _ in found]
        if confirm and found:
            changed = []
            for (d, name, _), lab in zip(found, labels, strict=True):
                try:
                    if tree.check(d, name):  # the very file listed, unchanged
                        _unlink(name, dir_fd=tree.fd(d))
                except _ChangedSincePreflight:
                    changed.append(lab)
                except OSError:
                    pass
            left = [lab for (d, n, _), lab in zip(found, labels, strict=True) if tree.lstat(d, n)]
            if changed or left:
                raise ErasureBlocked(
                    "could not verify the removal of: " + ", ".join(dict.fromkeys(changed + left))
                )
            access_log.record(
                root, "forget-recovery", details={"event_id": event_id, "files": len(found)}
            )
        return labels
    finally:
        tree.close()
