"""Source folders and their status.

Owner decision Q-D: nothing is deleted, moved, renamed or permanently excluded.
Every top-level folder of the raw dataset instead gets a *status*, and only
``active`` folders feed research. A status may be overridden by the owner in
``folder_status.yaml`` inside the private folder; the default rules below are
what the code decides on its own.

Statuses (plan §2):

``active``              verified identity data, used in research
``suspected_duplicate`` content matches an active folder, used for nothing
``under_inspection``    contents or relevance unknown, used for nothing
``reference``           review sheets and review pools, labels only
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import yaml

# Identity folders are named by employee id: digits only.
IDENTITY_DIR = re.compile(r"^\d{3,12}$")

# Batch folders holding identity sub-folders, e.g. images_batch_10, batch46.
BATCH_DIR = re.compile(r"^(?:employee_)?(?:images_)?batch[_ ]?\d+$", re.I)

# The review pool and its Excel sheets.
REVIEW_POOL_DIR = "segregation_face_images"

STATUS_FILE = "folder_status.yaml"


class FolderStatus(StrEnum):
    ACTIVE = "active"
    SUSPECTED_DUPLICATE = "suspected_duplicate"
    UNDER_INSPECTION = "under_inspection"
    REFERENCE = "reference"


@dataclass(frozen=True)
class SourceFolder:
    name: str
    path: Path
    status: FolderStatus
    reason: str
    identity_dirs: int
    other_dirs: int

    @property
    def is_research_data(self) -> bool:
        return self.status is FolderStatus.ACTIVE


def normalise_batch(name: str) -> str:
    """Map every spelling of a batch name to one key.

    ``batch4``, ``images_batch_4`` and ``employee_images_batch_4`` are the same
    batch (finding D6); ``images_batch_5 (2)`` is batch 5's review sheet.
    """
    cleaned = name.strip().lower()
    cleaned = re.sub(r"\s*\(\d+\)\s*$", "", cleaned)  # trailing "(2)"
    match = re.search(r"(\d+)\s*$", cleaned)
    return f"batch{int(match.group(1))}" if match else cleaned


def _duplicate_candidates(names: set[str]) -> dict[str, str]:
    """Map an ``employee_images_batch_N`` name to the ``images_batch_N`` it shadows.

    Five batch folders were renamed on 2026-11-11 and one copy stayed behind
    under the old name. The pairing is by batch number only; whether the
    contents really match is proven by hashing in :mod:`inspect`.
    """
    by_key: dict[str, list[str]] = {}
    for name in names:
        if BATCH_DIR.match(name):
            by_key.setdefault(normalise_batch(name), []).append(name)
    pairs = {}
    for group in by_key.values():
        if len(group) < 2:
            continue
        # Prefer the shortest name as the canonical one (images_batch_5 over
        # employee_images_batch_5); the rest are duplicate candidates.
        canonical = min(group, key=lambda n: (len(n), n))
        for name in group:
            if name != canonical:
                pairs[name] = canonical
    return pairs


def load_status_overrides(private_root: Path) -> dict[str, FolderStatus]:
    """Owner decisions recorded in the private folder, if any."""
    file = private_root / STATUS_FILE
    if not file.is_file():
        return {}
    data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("folder_status.yaml must contain a mapping")
    return {str(k): FolderStatus(str(v)) for k, v in data.items()}


def discover(
    dataset_root: Path, overrides: dict[str, FolderStatus] | None = None
) -> list[SourceFolder]:
    """List the dataset's top-level folders with a status for each."""
    if not dataset_root.is_dir():
        raise FileNotFoundError("dataset root is not a directory")
    overrides = overrides or {}
    entries = sorted(p for p in dataset_root.iterdir() if p.is_dir())
    names = {p.name for p in entries}
    duplicates = _duplicate_candidates(names)

    folders = []
    for path in entries:
        subdirs = [d for d in path.iterdir() if d.is_dir()]
        identity_dirs = sum(1 for d in subdirs if IDENTITY_DIR.match(d.name))
        other_dirs = len(subdirs) - identity_dirs

        if path.name in duplicates:
            status = FolderStatus.SUSPECTED_DUPLICATE
            reason = (
                f"same batch number as '{duplicates[path.name]}'; content checked by inspection"
            )
        elif path.name == REVIEW_POOL_DIR:
            status = FolderStatus.REFERENCE
            reason = "QA review sheets and review image pool; labels only"
        elif BATCH_DIR.match(path.name) and identity_dirs > 0:
            status = FolderStatus.ACTIVE
            reason = "batch folder of identity sub-folders"
        else:
            status = FolderStatus.UNDER_INSPECTION
            reason = "unrecognised layout; relevance unknown"

        if path.name in overrides:
            status = overrides[path.name]
            reason = "owner decision (folder_status.yaml)"

        folders.append(
            SourceFolder(
                name=path.name,
                path=path,
                status=status,
                reason=reason,
                identity_dirs=identity_dirs,
                other_dirs=other_dirs,
            )
        )
    return folders
