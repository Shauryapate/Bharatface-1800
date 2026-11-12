"""Dataset adapters.

An adapter turns an on-disk arrangement into :class:`RawImage` records. Only the
adapter knows directory layouts and employee ids; everything downstream is
dataset-agnostic, which is what lets a public dataset be added later (phase 5)
without touching the catalogue, splits or protocols.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from .folders import IDENTITY_DIR, FolderStatus, SourceFolder
from .records import REGISTRATION_DIRS, Layout, RawImage, Role, parse_filename


@dataclass
class ScanStats:
    """Counts only — never a path, a filename or an id."""

    files_seen: int = 0
    accepted: int = 0
    unparsable_name: int = 0
    id_mismatch: int = 0
    bad_timestamp: int = 0
    unexpected_location: int = 0
    by_layout: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, int | dict[str, int]]:
        return {
            "files_seen": self.files_seen,
            "accepted": self.accepted,
            "unparsable_name": self.unparsable_name,
            "id_mismatch": self.id_mismatch,
            "bad_timestamp": self.bad_timestamp,
            "unexpected_location": self.unexpected_location,
            "by_layout": dict(sorted(self.by_layout.items())),
        }


@runtime_checkable
class DatasetAdapter(Protocol):
    """Yields (identity, role, timestamp, path) as :class:`RawImage` records."""

    name: str

    def scan(self) -> Iterator[RawImage]: ...

    @property
    def stats(self) -> ScanStats: ...


class PrivateCorpusAdapter:
    """The attendance corpus, in both of its registration layouts.

    ``<batch>/<employee_id>/punch_photo_<ms>_<id>.jpeg``                punch
    ``<batch>/<employee_id>/registration/profile_<ms>_<id>.jpeg``       registration
    ``<batch>/<employee_id>/registered_image/profile_<ms>_<id>.jpeg``   registration

    The folder name gives the employee id and the filename repeats it. When the
    two disagree the file is counted as ``id_mismatch`` and skipped: an image
    filed under the wrong person is exactly the kind of label noise phase 6
    studies, and guessing which of the two ids is right would hide it.
    """

    name = "private_corpus"

    def __init__(self, folders: list[SourceFolder], include: set[FolderStatus] | None = None):
        self._folders = folders
        self._include = include or {FolderStatus.ACTIVE}
        self._stats = ScanStats()

    @property
    def stats(self) -> ScanStats:
        return self._stats

    def _emit(
        self, file: Path, root: Path, folder: SourceFolder, dir_id: str, layout: Layout
    ) -> RawImage | None:
        self._stats.files_seen += 1
        parsed = parse_filename(file.name)
        if parsed is None:
            self._stats.unparsable_name += 1
            return None
        if parsed.employee_id != dir_id:
            self._stats.id_mismatch += 1
            return None
        expected_punch = layout is Layout.PUNCH_ROOT
        if (parsed.role is Role.PUNCH) != expected_punch:
            # A profile_*.jpeg loose in the identity folder, or a punch inside
            # registration/: real, and the role in the name wins over location.
            self._stats.unexpected_location += 1
        if parsed.captured_ms is None:
            self._stats.bad_timestamp += 1
        try:
            size = file.stat().st_size
        except OSError:
            return None
        self._stats.accepted += 1
        self._stats.by_layout[str(layout)] = self._stats.by_layout.get(str(layout), 0) + 1
        return RawImage(
            path=file,
            rel_path=file.relative_to(root).as_posix(),
            employee_id=parsed.employee_id,
            role=parsed.role,
            captured_ms=parsed.captured_ms,
            source_folder=folder.name,
            layout=layout,
            size_bytes=size,
        )

    def scan(self) -> Iterator[RawImage]:
        for folder in self._folders:
            if folder.status not in self._include:
                continue
            root = folder.path.parent
            for identity_dir in sorted(p for p in folder.path.iterdir() if p.is_dir()):
                if not IDENTITY_DIR.match(identity_dir.name):
                    continue
                dir_id = identity_dir.name
                for entry in sorted(identity_dir.iterdir()):
                    if entry.is_file():
                        record = self._emit(entry, root, folder, dir_id, Layout.PUNCH_ROOT)
                        if record:
                            yield record
                    elif entry.is_dir() and entry.name in REGISTRATION_DIRS:
                        layout = (
                            Layout.REGISTRATION
                            if entry.name == "registration"
                            else Layout.REGISTERED_IMAGE
                        )
                        for sub in sorted(p for p in entry.iterdir() if p.is_file()):
                            record = self._emit(sub, root, folder, dir_id, layout)
                            if record:
                                yield record
