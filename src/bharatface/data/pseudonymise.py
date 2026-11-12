"""Keyed pseudonymisation of employee ids.

An employee id becomes ``pid = HMAC-SHA256(key, "employee:" + id)[:16]``. The
key is 256 random bits generated once into ``<private>/secrets/pseudonym.key``
with permission 600 and is **never logged, printed or returned**.

Keys are stored as 64 hexadecimal characters, not raw bytes. Raw random bytes
can begin or end with a whitespace byte, and every reader strips whitespace
(the privacy guard included), so a raw key would silently differ between the
writer and the reader. Hex text survives stripping unchanged.

Why HMAC and not a plain hash: employee ids are short numbers, so a plain
SHA-256 of every 5–8 digit number could be pre-computed in minutes and the
mapping reversed. With a secret key that attack needs the key, which never
leaves the private folder.

The same module writes the privacy guard's denylist (phase 1, decision A36):
digests of the real ids under a *separate* key, so a commit containing a real
employee id is blocked without the repository ever holding the ids themselves.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from pathlib import Path

from ..errors import BharatFaceError

PID_CHARS = 16  # 64 bits of a keyed digest: collision-free for ~2k identities
SECRETS_DIR = "secrets"
PSEUDONYM_KEY = "pseudonym.key"
GUARD_KEY = "id_hmac.key"  # read by bharatface.privacy.guard
GUARD_DENYLIST = "id_denylist.txt"
SPLIT_KEY = "split.key"


class KeyError_(BharatFaceError):
    """Raised when a key is missing or unusable."""


def _key_path(private_root: Path, name: str) -> Path:
    return private_root / SECRETS_DIR / name


KEY_HEX_CHARS = 64
HEX = frozenset(b"0123456789abcdef")


def _read_key(path: Path, name: str) -> bytes:
    key = path.read_bytes().strip()
    if len(key) != KEY_HEX_CHARS or not set(key) <= HEX:
        raise KeyError_(f"key '{name}' is not 64 lowercase hex characters; refusing to use it")
    return key


def ensure_key(private_root: Path, name: str, *, create: bool = True) -> bytes:
    """Return a key, generating it on first use. Never logs the value.

    The returned bytes are exactly what any later reader (including the privacy
    guard) obtains from the file, so every HMAC computed with them agrees.
    """
    path = _key_path(private_root, name)
    if path.is_file():
        return _read_key(path, name)
    if not create:
        raise KeyError_(f"key '{name}' does not exist")
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    # Create with 600 before writing, so the key is never briefly world-readable.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(secrets.token_hex(32).encode("ascii") + b"\n")
    # Return what a reader will read, never a separately held copy.
    return _read_key(path, name)


class Pseudonymiser:
    """Turns employee ids into pids. Holds the key in memory only."""

    def __init__(self, key: bytes):
        if len(key) < 32:
            raise KeyError_("pseudonymisation key is too short")
        self._key = key

    @classmethod
    def from_private_root(cls, private_root: Path, *, create: bool = True) -> Pseudonymiser:
        return cls(ensure_key(private_root, PSEUDONYM_KEY, create=create))

    def pid(self, employee_id: str) -> str:
        digest = hmac.new(self._key, f"employee:{employee_id}".encode(), hashlib.sha256)
        return digest.hexdigest()[:PID_CHARS]

    def bucket(self, pid: str, salt: str) -> int:
        """A stable 0–999999 number for a pid, used for splitting.

        Keyed as well, so the split cannot be reproduced (or gamed) by anyone
        who happens to learn a pid.
        """
        digest = hmac.new(self._key, f"{salt}:{pid}".encode(), hashlib.sha256)
        return int.from_bytes(digest.digest()[:4], "big") % 1_000_000


def write_guard_denylist(private_root: Path, employee_ids: set[str]) -> int:
    """Write HMAC digests of the real ids for the pre-commit privacy guard.

    Returns the number of digests written. The ids themselves are not stored.
    """
    key = ensure_key(private_root, GUARD_KEY)
    path = _key_path(private_root, GUARD_DENYLIST)
    digests = sorted(
        hmac.new(key, eid.encode(), hashlib.sha256).hexdigest() for eid in employee_ids
    )
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write("\n".join(digests) + "\n")
    tmp.replace(path)
    return len(digests)
