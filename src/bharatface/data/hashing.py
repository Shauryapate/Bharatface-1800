"""Content hashing and duplicate detection.

Hashing 10 GB of JPEGs takes minutes, so the work is staged: files are grouped
by **size** first, and only groups with more than one member are hashed. Two
files of different sizes cannot be byte-identical, so a size-unique file is
provably not a duplicate and is never read. Within a size group a 64 KiB prefix
is hashed first, and only prefix collisions are read in full.

A duplicate here means *byte-identical*, which is what decision A16 defines.
Near-duplicates (the same photo re-encoded) are a phase-6 question.

Duplicates are **marked, never merged**: each file keeps its own catalogue row
with a ``duplicate_of`` pointer, so nothing is silently dropped (Q-D).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

CHUNK = 1 << 20  # 1 MiB
QUICK_BYTES = 1 << 16  # 64 KiB prefix


def file_digest(path: Path, limit: int | None = None) -> str:
    """SHA-256 of a file, or of its first ``limit`` bytes."""
    digest = hashlib.sha256()
    remaining = limit
    with path.open("rb") as handle:
        while True:
            want = CHUNK if remaining is None else min(CHUNK, remaining)
            if want <= 0:
                break
            block = handle.read(want)
            if not block:
                break
            digest.update(block)
            if remaining is not None:
                remaining -= len(block)
    return digest.hexdigest()


def stable_id(text: str) -> str:
    """A short, stable identifier for a string (used for image ids)."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass
class DuplicateReport:
    """Counts only — never a path or an id."""

    files: int = 0
    size_unique: int = 0
    prefix_hashed: int = 0
    fully_hashed: int = 0
    bytes_read: int = 0
    duplicate_groups: int = 0
    duplicate_files: int = 0
    unreadable: int = 0
    group_sizes: dict[int, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "files": self.files,
            "size_unique_not_hashed": self.size_unique,
            "prefix_hashed": self.prefix_hashed,
            "fully_hashed": self.fully_hashed,
            "megabytes_read": round(self.bytes_read / 1e6, 1),
            "duplicate_groups": self.duplicate_groups,
            "duplicate_files_beyond_first": self.duplicate_files,
            "unreadable": self.unreadable,
            "group_sizes": dict(sorted(self.group_sizes.items())),
        }


@dataclass(frozen=True)
class DuplicateIndex:
    """``content_sha`` per key, and which key each duplicate copies."""

    content_sha: dict[str, str]  # only for files that were hashed in full
    duplicate_of: dict[str, str]  # key -> the first key with the same content
    report: DuplicateReport

    def is_duplicate(self, key: str) -> bool:
        return key in self.duplicate_of


def find_duplicates(
    items: Sequence[tuple[str, Path, int]],
    progress: Callable[[int, int], None] | None = None,
) -> DuplicateIndex:
    """Find byte-identical files among ``(key, path, size_bytes)`` triples.

    Keys are compared in the order given, so the *first* occurrence of a content
    is the canonical one and later copies point at it. Callers therefore control
    which folder wins by ordering active folders first.
    """
    by_size: dict[int, list[tuple[str, Path]]] = {}
    for key, path, size in items:
        by_size.setdefault(size, []).append((key, path))

    report = DuplicateReport(files=len(items))
    content_sha: dict[str, str] = {}
    duplicate_of: dict[str, str] = {}
    first_seen: dict[str, str] = {}

    candidates = [(size, group) for size, group in by_size.items() if len(group) > 1]
    report.size_unique = len(items) - sum(len(g) for _, g in candidates)
    total = sum(len(g) for _, g in candidates)
    done = 0

    for size, group in candidates:
        by_prefix: dict[str, list[tuple[str, Path]]] = {}
        for key, path in group:
            try:
                prefix = file_digest(path, QUICK_BYTES)
            except OSError:
                report.unreadable += 1
                done += 1
                continue
            report.prefix_hashed += 1
            report.bytes_read += min(size, QUICK_BYTES)
            by_prefix.setdefault(prefix, []).append((key, path))
            done += 1
            if progress and done % 2000 == 0:
                progress(done, total)
        for members in by_prefix.values():
            if len(members) == 1:
                continue
            for key, path in members:
                try:
                    full = file_digest(path)
                except OSError:
                    report.unreadable += 1
                    continue
                report.fully_hashed += 1
                report.bytes_read += size
                content_sha[key] = full
                if full in first_seen:
                    duplicate_of[key] = first_seen[full]
                else:
                    first_seen[full] = key

    group_counts: dict[str, int] = {}
    for key in duplicate_of.values():
        group_counts[key] = group_counts.get(key, 0) + 1
    report.duplicate_groups = len(group_counts)
    report.duplicate_files = len(duplicate_of)
    for n in group_counts.values():
        report.group_sizes[n + 1] = report.group_sizes.get(n + 1, 0) + 1
    if progress:
        progress(done, total)
    return DuplicateIndex(content_sha=content_sha, duplicate_of=duplicate_of, report=report)


def overlap(left: Iterable[str], right: Iterable[str]) -> tuple[int, int, int]:
    """Return (only in left, in both, only in right) for two sets of hashes."""
    a, b = set(left), set(right)
    return len(a - b), len(a & b), len(b - a)
