"""The review interface's password: stored only as a scrypt hash.

The private app has exactly one user, the owner. The password is chosen by the
owner in a terminal (``bharatface review set-password``, which reads it with
``getpass`` so it is never echoed, never in shell history and never seen by
Claude Code) and stored as::

    secrets/dashboard_password.json   {"algorithm": "scrypt", "n": ..., "salt": hex, "hash": hex}

**scrypt** (standard library ``hashlib.scrypt``, no new dependency) is a
deliberately slow, memory-hard key-derivation function: a stolen hash file
costs an attacker real time and memory per guess. Parameters: N = 2^15,
r = 8, p = 1 (32 MiB, about 0.1 s per check on this laptop), 16-byte random
salt, 32-byte output. Verification uses ``hmac.compare_digest`` (constant
time). The file is mode 600 inside the 700 private folder.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path

from ..errors import BharatFaceError

PASSWORD_FILE = "dashboard_password.json"  # noqa: S105 - a file name, not a password
MIN_LENGTH = 12
SCRYPT = {"n": 2**15, "r": 8, "p": 1, "dklen": 32}
MAXMEM = 64 * 1024 * 1024


class CredentialError(BharatFaceError):
    pass


def password_path(private_root: Path) -> Path:
    return private_root / "secrets" / PASSWORD_FILE


def _derive(password: str, salt: bytes, params: dict) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=params["n"],
        r=params["r"],
        p=params["p"],
        dklen=params["dklen"],
        maxmem=MAXMEM,
    )


def check_strength(password: str) -> None:
    if len(password) < MIN_LENGTH:
        raise CredentialError(f"the password needs at least {MIN_LENGTH} characters")
    if len(set(password)) < 5:
        raise CredentialError("the password is too repetitive")


def set_password(private_root: Path, password: str) -> None:
    check_strength(password)
    salt = secrets.token_bytes(16)
    record = {
        "algorithm": "scrypt",
        **SCRYPT,
        "salt": salt.hex(),
        "hash": _derive(password, salt, SCRYPT).hex(),
    }
    path = password_path(private_root)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(PASSWORD_FILE + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump(record, handle)
    tmp.replace(path)


def is_set(private_root: Path) -> bool:
    return password_path(private_root).is_file()


def verify(private_root: Path, password: str) -> bool:
    """True if ``password`` matches. False (never an exception) for a wrong one."""
    path = password_path(private_root)
    if not path.is_file():
        raise CredentialError("no password set; run 'bharatface review set-password'")
    record = json.loads(path.read_text())
    if record.get("algorithm") != "scrypt":
        raise CredentialError("unknown password hash format")
    params = {k: int(record[k]) for k in ("n", "r", "p", "dklen")}
    candidate = _derive(password, bytes.fromhex(record["salt"]), params)
    return hmac.compare_digest(candidate, bytes.fromhex(record["hash"]))
