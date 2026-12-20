"""Append-only access trail.

Governance: *every command that reads private data appends to ``access.log``*.
One deliberate exception (owner decision, A118/A120): a ``forget`` that refuses -
a preflight refusal, the A111 block or another erasure holding the lock - reads
only to decide, changes nothing and writes no line.
The log is the evidence that test-split discipline held and that nobody read
what they should not have — so it must itself be harmless to keep: a line
records **what kind** of data was touched and **how much**, never which person.

Format: one JSON object per line (easy to append, easy to read back, no parser
to maintain). Lines are appended with ``O_APPEND`` so two processes writing at
once cannot interleave a partial line.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..errors import BharatFaceError

LOG_FILE = "access.log"

# Values that must never appear in a log line, whatever a caller passes.
FORBIDDEN_KEYS = {
    "pid",
    "pids",
    "pid_a",
    "pid_b",
    "employee_id",
    "employee_ids",
    "path",
    "paths",
    "rel_path",
    "id",
    "image_id",
    "image_ids",
    "image_a",
    "image_b",
}
ID_LIKE = re.compile(r"(?<!\d)\d{4,12}(?!\d)")
# A pseudonymous id (hex digest prefix). Event ids use non-hex letters, so they pass.
HEX_ID = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{8,}(?![0-9a-fA-F])")


def _risky(text: str) -> bool:
    return len(text) > 120 or "/" in text or bool(ID_LIKE.search(text) or HEX_ID.search(text))


class AccessLogError(BharatFaceError):
    pass


def _scrub(value: Any) -> Any:
    """Keep counts and short labels; drop anything that could identify a person."""
    if isinstance(value, bool | int | float) or value is None:
        return value
    if isinstance(value, str):
        # A free-form string may carry a path or an id; keep only short labels.
        if _risky(value):
            return "<redacted>"
        return value
    if isinstance(value, Mapping):
        # Keys are scrubbed like values: an identifier used as a key is dropped.
        return {
            k: _scrub(v) for k, v in value.items() if k not in FORBIDDEN_KEYS and not _risky(str(k))
        }
    if isinstance(value, list | tuple):
        return [_scrub(v) for v in value][:50]
    return "<redacted>"


def record(
    private_root: Path,
    action: str,
    *,
    dataset_read: bool = False,
    split: str | None = None,
    details: Mapping[str, Any] | None = None,
) -> str:
    """Append one line. Returns the line written, so a test can assert on it."""
    private_root.mkdir(parents=True, exist_ok=True)
    entry = {
        "at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "action": action,
        "dataset_read": dataset_read,
        "split": split,
        "pid_of_process": os.getpid(),
        "details": _scrub(dict(details or {})),
    }
    line = json.dumps(entry, sort_keys=True, separators=(",", ":"))
    path = private_root / LOG_FILE
    # O_NOFOLLOW: a symlinked access.log is refused, never written through (A118).
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    return line


def read(private_root: Path, limit: int | None = None) -> list[dict[str, Any]]:
    path = private_root / LOG_FILE
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    if limit is not None:
        lines = lines[-limit:]
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def summary(private_root: Path) -> dict[str, Any]:
    entries = read(private_root)
    by_action: dict[str, int] = {}
    test_reads = 0
    for entry in entries:
        by_action[entry.get("action", "?")] = by_action.get(entry.get("action", "?"), 0) + 1
        if entry.get("split") == "test":
            test_reads += 1
    return {
        "entries": len(entries),
        "by_action": dict(sorted(by_action.items())),
        "test_split_reads": test_reads,
        "first": entries[0]["at"] if entries else None,
        "last": entries[-1]["at"] if entries else None,
    }
