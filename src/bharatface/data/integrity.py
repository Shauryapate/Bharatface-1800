"""Integrity checks over the finished catalogue.

The catalogue is the foundation every later phase stands on, so it is checked
rather than assumed. Each check answers one question with a count, and each has
a *verdict*: ``ok`` (as expected), ``note`` (worth knowing, harmless) or
``problem`` (someone must decide before the data is used).

Nothing here opens an image or prints an identifier.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pyarrow as pa

from .records import Role

# The corpus was collected over roughly a year; anything outside this window is
# a filename error rather than a real capture time.
PLAUSIBLE_FIRST_MS = 1_700_000_000_000  # 2023-11-14
PLAUSIBLE_LAST_MS = 1_800_000_000_000  # 2027-01-15


@dataclass(frozen=True)
class Check:
    name: str
    verdict: str
    count: int
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "check": self.name,
            "verdict": self.verdict,
            "count": self.count,
            "detail": self.detail,
        }


def _verdict(count: int, *, zero_is_ok: bool = True, note_only: bool = False) -> str:
    if count == 0:
        return "ok" if zero_is_ok else "problem"
    return "note" if note_only else "problem"


def check(
    catalog: pa.Table, identities: pa.Table, identity_folders: int | None = None
) -> list[Check]:
    """Run every check and return the results in a fixed order."""
    rows = catalog.to_pylist()
    checks: list[Check] = []

    # 1. Every image id is unique: two rows for one file would double-count it.
    image_ids = catalog.column("image_id").to_pylist()
    duplicate_ids = len(image_ids) - len(set(image_ids))
    checks.append(
        Check(
            "image_ids_unique",
            _verdict(duplicate_ids),
            duplicate_ids,
            "catalogue rows sharing an image id",
        )
    )

    # 2. Every path appears once.
    paths = catalog.column("rel_path").to_pylist()
    repeated_paths = len(paths) - len(set(paths))
    checks.append(
        Check("paths_unique", _verdict(repeated_paths), repeated_paths, "files catalogued twice")
    )

    # 3. One pid per employee: a collision would merge two people silently.
    pid_count = len(set(catalog.column("pid").to_pylist()))
    checks.append(
        Check(
            "identities_in_catalogue",
            "ok",
            pid_count,
            "distinct pseudonymous identities among catalogued images",
        )
    )

    # 4. Identity folders on disk versus distinct identities found. A shortfall
    #    means one employee id owns folders in more than one batch.
    if identity_folders is not None:
        gap = identity_folders - pid_count
        checks.append(
            Check(
                "folders_versus_identities",
                _verdict(gap, note_only=True),
                gap,
                "identity folders on disk minus distinct identities "
                "(above zero: the same employee id appears in several folders)",
            )
        )

    # 5. The same identity appearing in more than one source folder matters for
    #    the split: that person's photos must not land in two different splits.
    by_pid_folders: dict[str, set[str]] = {}
    for row in rows:
        by_pid_folders.setdefault(row["pid"], set()).add(row["source_folder"])
    multi_folder = sum(1 for folders in by_pid_folders.values() if len(folders) > 1)
    checks.append(
        Check(
            "identities_in_several_folders",
            _verdict(multi_folder, note_only=True),
            multi_folder,
            "identities whose images come from more than one source folder",
        )
    )

    # 6. Duplicate files inside the active corpus.
    duplicates = sum(1 for row in rows if row["duplicate_of"] is not None)
    checks.append(
        Check(
            "byte_identical_duplicates",
            _verdict(duplicates, note_only=True),
            duplicates,
            "images byte-identical to another image, excluded from research",
        )
    )

    # 7. Timestamps.
    missing_ts = sum(1 for row in rows if row["captured_ms"] is None)
    checks.append(
        Check("timestamps_present", _verdict(missing_ts), missing_ts, "images with no capture time")
    )
    out_of_window = sum(
        1
        for row in rows
        if row["captured_ms"] is not None
        and not (PLAUSIBLE_FIRST_MS <= row["captured_ms"] <= PLAUSIBLE_LAST_MS)
    )
    checks.append(
        Check(
            "timestamps_plausible",
            _verdict(out_of_window),
            out_of_window,
            "capture times outside the plausible collection window",
        )
    )

    # 8. Every identity needs at least one punch photo to be a probe.
    no_punch = sum(1 for value in identities.column("n_punches").to_pylist() if value == 0)
    checks.append(
        Check("identities_with_punches", _verdict(no_punch), no_punch, "identities with no punch")
    )

    # 9. Identities without a registration photo cannot enter cross-quality
    #    protocols. Expected to be a small number, not zero.
    no_reg = sum(1 for value in identities.column("has_registration").to_pylist() if not value)
    checks.append(
        Check(
            "identities_without_registration",
            "note" if no_reg else "ok",
            no_reg,
            "identities excluded from cross-quality protocols (P1, P3 gallery)",
        )
    )

    # 10. More than one registration photo is normal but affects gallery design.
    many_reg = sum(1 for value in identities.column("n_registrations").to_pylist() if value > 1)
    checks.append(
        Check(
            "identities_with_several_registrations",
            "note" if many_reg else "ok",
            many_reg,
            "identities with more than one registration photo",
        )
    )

    # 11. Nothing from a non-active folder may be usable.
    leaked = sum(1 for row in rows if row["usable"] and row["folder_status"] != "active")
    checks.append(
        Check(
            "quarantined_folders_excluded",
            _verdict(leaked),
            leaked,
            "usable images from a folder that is not active",
        )
    )

    # 12. Roles must be one of the two known values.
    known_roles = {str(Role.PUNCH), str(Role.REGISTRATION)}
    bad_role = sum(1 for row in rows if row["role"] not in known_roles)
    checks.append(Check("roles_known", _verdict(bad_role), bad_role, "images with an unknown role"))

    return checks


def verdict(checks: Sequence[Check]) -> str:
    if any(c.verdict == "problem" for c in checks):
        return "problem"
    return "note" if any(c.verdict == "note" for c in checks) else "ok"


def as_dict(checks: Sequence[Check]) -> dict[str, Any]:
    return {
        "overall": verdict(checks),
        "problems": sum(1 for c in checks if c.verdict == "problem"),
        "notes": sum(1 for c in checks if c.verdict == "note"),
        "checks": [c.as_dict() for c in checks],
    }
