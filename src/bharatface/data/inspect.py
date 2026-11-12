"""Inspection of uncertain folders.

Plan §2 requires that the suspected duplicate batch and the unexplained folder
be examined with **counts, sizes, name patterns and content hashes only** — no
image is opened and no face is looked at — and that the owner, not this code,
decides their final status.

The report answers three questions for each uncertain folder:

1. How much of it is byte-identical to something already in an active folder?
2. Do its filenames follow the corpus patterns, and do its folder ids exist
   elsewhere in the corpus?
3. How large is it, in files and megabytes?
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from .folders import IDENTITY_DIR, FolderStatus, SourceFolder
from .hashing import file_digest, overlap
from .records import parse_filename


@dataclass(frozen=True)
class FolderProfile:
    name: str
    status: str
    files: int
    megabytes: float
    extensions: dict[str, int]
    identity_dirs: int
    other_dirs: int
    other_dir_names: list[str]
    name_patterns: dict[str, int]
    size_distribution: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "folder": self.name,
            "status": self.status,
            "files": self.files,
            "megabytes": self.megabytes,
            "extensions": self.extensions,
            "identity_subfolders": self.identity_dirs,
            "other_subfolders": self.other_dirs,
            "other_subfolder_names": self.other_dir_names,
            "filename_patterns": self.name_patterns,
            "file_size_bytes": self.size_distribution,
        }


def profile(folder: SourceFolder) -> FolderProfile:
    """Counts, sizes and name patterns for one folder. Opens no image."""
    extensions: dict[str, int] = {}
    patterns = {"punch": 0, "registration": 0, "unrecognised": 0}
    sizes: list[int] = []
    files = 0
    other_dir_names: set[str] = set()

    for path in sorted(folder.path.rglob("*")):
        if path.is_dir():
            if path.parent == folder.path and not IDENTITY_DIR.match(path.name):
                other_dir_names.add(path.name)
            continue
        files += 1
        extensions[path.suffix.lower()] = extensions.get(path.suffix.lower(), 0) + 1
        try:
            sizes.append(path.stat().st_size)
        except OSError:
            continue
        parsed = parse_filename(path.name)
        if parsed is None:
            patterns["unrecognised"] += 1
        else:
            patterns[str(parsed.role)] += 1

    sizes.sort()
    return FolderProfile(
        name=folder.name,
        status=str(folder.status),
        files=files,
        megabytes=round(sum(sizes) / 1e6, 1),
        extensions=dict(sorted(extensions.items())),
        identity_dirs=folder.identity_dirs,
        other_dirs=folder.other_dirs,
        other_dir_names=sorted(other_dir_names),
        name_patterns=patterns,
        size_distribution=_distribution(sizes),
    )


def _distribution(values: Sequence[int]) -> dict[str, float]:
    if not values:
        return {}
    n = len(values)
    return {
        "min": float(values[0]),
        "median": float(values[n // 2]),
        "max": float(values[-1]),
        "mean": round(sum(values) / n, 1),
    }


def _hashes(folder: SourceFolder, limit: int | None = None) -> dict[str, str]:
    """SHA-256 of every file in a folder. ``limit`` caps how many are read."""
    out: dict[str, str] = {}
    for path in sorted(folder.path.rglob("*")):
        if not path.is_file():
            continue
        try:
            out[path.relative_to(folder.path).as_posix()] = file_digest(path)
        except OSError:
            continue
        if limit is not None and len(out) >= limit:
            break
    return out


@dataclass(frozen=True)
class DuplicateFinding:
    folder: str
    compared_with: str
    files_in_folder: int
    files_in_other: int
    identical_contents: int
    only_here: int
    only_there: int
    same_relative_paths: int
    verdict: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "folder": self.folder,
            "compared_with": self.compared_with,
            "files_here": self.files_in_folder,
            "files_there": self.files_in_other,
            "identical_contents": self.identical_contents,
            "only_here": self.only_here,
            "only_there": self.only_there,
            "same_relative_paths": self.same_relative_paths,
            "verdict": self.verdict,
        }


def compare(folder: SourceFolder, other: SourceFolder) -> DuplicateFinding:
    """Hash both folders and report how much content they share."""
    here, there = _hashes(folder), _hashes(other)
    only_here, both, only_there = overlap(here.values(), there.values())
    same_paths = len(set(here) & set(there))
    if only_here == 0 and only_there == 0 and both > 0:
        verdict = "every file is byte-identical to the other folder, in both directions"
    elif only_here == 0 and both > 0:
        verdict = "every file here also exists in the other folder; the other folder has more"
    elif both == 0:
        verdict = "no shared content"
    else:
        verdict = "partial overlap"
    return DuplicateFinding(
        folder=folder.name,
        compared_with=other.name,
        files_in_folder=len(here),
        files_in_other=len(there),
        identical_contents=both,
        only_here=only_here,
        only_there=only_there,
        same_relative_paths=same_paths,
        verdict=verdict,
    )


@dataclass(frozen=True)
class CorpusOverlap:
    folder: str
    files_checked: int
    identical_to_active_corpus: int
    unique_content: int
    folder_ids_also_in_corpus: int
    folder_ids_total: int
    unique_by_extension: dict[str, int]

    def as_dict(self) -> dict[str, Any]:
        return {
            "folder": self.folder,
            "files_checked": self.files_checked,
            "identical_to_an_active_file": self.identical_to_active_corpus,
            "content_found_nowhere_else": self.unique_content,
            "its_ids_also_in_the_corpus": self.folder_ids_also_in_corpus,
            "ids_seen_in_its_filenames": self.folder_ids_total,
            "unmatched_files_by_extension": self.unique_by_extension,
        }


def against_corpus(
    folder: SourceFolder, active_hashes: set[str], known_employee_ids: set[str]
) -> CorpusOverlap:
    """Compare one uncertain folder with the hashes of the active corpus."""
    here = _hashes(folder)
    identical = sum(1 for digest in here.values() if digest in active_hashes)
    unique_ext: dict[str, int] = {}
    for rel, digest in here.items():
        if digest not in active_hashes:
            ext = PurePosixPath(rel).suffix.lower()
            unique_ext[ext] = unique_ext.get(ext, 0) + 1
    ids: set[str] = set()
    for path in folder.path.rglob("*"):
        if path.is_file():
            parsed = parse_filename(path.name)
            if parsed:
                ids.add(parsed.employee_id)
    return CorpusOverlap(
        folder=folder.name,
        files_checked=len(here),
        identical_to_active_corpus=identical,
        unique_content=len(here) - identical,
        folder_ids_also_in_corpus=len(ids & known_employee_ids),
        folder_ids_total=len(ids),
        unique_by_extension=dict(sorted(unique_ext.items())),
    )


def uncertain(folders: Sequence[SourceFolder]) -> list[SourceFolder]:
    return [
        f
        for f in folders
        if f.status in (FolderStatus.SUSPECTED_DUPLICATE, FolderStatus.UNDER_INSPECTION)
    ]


def file_sizes(folder: SourceFolder) -> set[int]:
    sizes = set()
    for path in folder.path.rglob("*"):
        if path.is_file():
            try:
                sizes.add(path.stat().st_size)
            except OSError:
                continue
    return sizes


def active_file_hashes(folders: Sequence[SourceFolder], sizes: set[int] | None = None) -> set[str]:
    """Hashes of active-corpus files.

    ``sizes`` restricts the work to files of those byte lengths. A file of a
    different size cannot be byte-identical to one of the questioned files, so
    this loses nothing and avoids reading all 10 GB to answer a question about
    a few hundred files.
    """
    digests: set[str] = set()
    for folder in folders:
        if folder.status is not FolderStatus.ACTIVE:
            continue
        for path in folder.path.rglob("*"):
            if not path.is_file():
                continue
            try:
                if sizes is not None and path.stat().st_size not in sizes:
                    continue
                digests.add(file_digest(path))
            except OSError:
                continue
    return digests
