"""Filename parsing and the one record type the rest of the pipeline sees.

Two filename shapes exist in this corpus, both carrying an epoch-millisecond
timestamp and the employee id::

    punch_photo_<epoch_ms>_<employee_id>.jpeg   a punch (attendance) photo
    profile_<epoch_ms>_<employee_id>.jpeg       a registration photo

The employee id lives in :class:`RawImage` only, which exists for the few
seconds between reading a directory entry and pseudonymising it. Everything
downstream uses :class:`ImageRecord`, which has a ``pid`` instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

PUNCH_NAME = re.compile(
    r"^punch_photo_(?P<ts>\d{10,16})_(?P<id>\d{3,12})\.(?P<ext>jpe?g|png)$", re.I
)
PROFILE_NAME = re.compile(r"^profile_(?P<ts>\d{10,16})_(?P<id>\d{3,12})\.(?P<ext>jpe?g|png)$", re.I)

# Registration photos live in one of two sub-folder names (finding D3: the first
# ingest knew only the first and missed 797 identities).
REGISTRATION_DIRS = ("registration", "registered_image")

# Sanity window for a capture time: anything outside is treated as unparsable
# rather than silently producing a 1970 or 2286 timestamp.
MIN_EPOCH_MS = 1_000_000_000_000  # 2001-09-09
MAX_EPOCH_MS = 4_102_444_800_000  # 2100-01-01


class Role(StrEnum):
    """What a photo is, not where it was found."""

    PUNCH = "punch"
    REGISTRATION = "registration"


class Layout(StrEnum):
    """Which on-disk arrangement a record came from."""

    PUNCH_ROOT = "punch_root"  # <batch>/<id>/punch_photo_*.jpeg
    REGISTRATION = "registration"  # <batch>/<id>/registration/profile_*.jpeg
    REGISTERED_IMAGE = "registered_image"  # <batch>/<id>/registered_image/profile_*.jpeg
    REVIEW_POOL = "review_pool"  # segregation_face_images/<batch>/*.jpeg
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ParsedName:
    role: Role
    employee_id: str
    captured_ms: int | None


def parse_filename(name: str) -> ParsedName | None:
    """Return the role, employee id and capture time encoded in a filename."""
    for pattern, role in ((PUNCH_NAME, Role.PUNCH), (PROFILE_NAME, Role.REGISTRATION)):
        match = pattern.match(name)
        if match:
            ms = int(match["ts"])
            return ParsedName(
                role=role,
                employee_id=match["id"],
                captured_ms=ms if MIN_EPOCH_MS <= ms <= MAX_EPOCH_MS else None,
            )
    return None


def to_iso(captured_ms: int | None) -> str | None:
    if captured_ms is None:
        return None
    return datetime.fromtimestamp(captured_ms / 1000, tz=UTC).isoformat()


@dataclass(frozen=True)
class RawImage:
    """One file on disk, still carrying the employee id. Never persisted."""

    path: Path
    rel_path: str
    employee_id: str
    role: Role
    captured_ms: int | None
    source_folder: str
    layout: Layout
    size_bytes: int


@dataclass(frozen=True)
class ImageRecord:
    """One catalogued image. Carries a pseudonymous id, never an employee id."""

    image_id: str  # content hash, so identical bytes share one id
    pid: str  # HMAC of the employee id
    role: Role
    captured_ms: int | None
    source_folder: str
    folder_status: str
    layout: Layout
    rel_path: str  # needed to read the image once, in phase 3
    size_bytes: int
