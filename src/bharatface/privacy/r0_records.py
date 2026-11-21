"""R0 attempt records and their verification (A112-A116).

The R0 runbook appends each finished R0 attempt log to ``access.log`` with
``ops/r0/r0_append.py``. That tool writes two records in the attempt folder:
``APPENDING`` (the intent, published before the log write) and ``APPENDED`` (the
marker, published after the block is fsynced and verified). This module holds
their schemas and the one rule every consumer uses to decide that an attempt
was appended - the append tool itself, the A111 erasure blocker in
``privacy/forget.py`` and ``r0-step.sh`` (through ``r0_append.py --verify``):

    an APPENDED marker is never trusted alone. The attempt counts as appended
    only if APPENDING and APPENDED are valid regular files, the attempt log is
    unchanged and within its size bound, sizes, nonce and line count agree, the
    opened access.log is the very file the intent recorded (checked on the open
    descriptor), and the exact block - the attempt's lines plus its trailer -
    sits at the marker's offset.

Attempt identity (A114). Every attempt carries a 128-bit attempt nonce in its
first line - the mounts line, or, when mount derivation failed before it, the
single aborted line - so no two attempt logs are alike. APPENDING names its
attempt folder, and the trailer's step must match it, so records copied into
another folder, or a whole folder copied under another name, never verify.
Exactly two attempt-log shapes are accepted:

    mounts derived (M = mounts, S = start, E = end, A = aborted):
        M S E | M S E A (run) | M S A (run, interrupted, recovered)
        | M A (mounts, run, interrupted, recovered)
    mount derivation failed or was interrupted before the mounts line:
        A (mounts, interrupted, recovered)

The mounts and aborted lines carry the same attempt nonce and name the same
step (A115), which must be the attempt folder's; start and end lines (written
by the container) carry neither.

Anything uncertain or damaged fails closed: the attempt is not appended, and
nothing is repaired or deleted. Reads: the attempt's own small files and only
the block's bytes of ``access.log``, compared in memory. Messages never carry
a person's id, a path or log content.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
from pathlib import Path

ALLOWED = frozenset(
    {"fusion-embed-mounts", "fusion-embed-start", "fusion-embed-end", "fusion-embed-aborted"}
)
FINAL = frozenset({"fusion-embed-end", "fusion-embed-aborted"})
TRAILER_ACTION = "fusion-embed-appended"
INTENT, MARKER, DRAFT = "APPENDING", "APPENDED", ".tmp"
PREFIX_BYTES = 4096
MAX_PAYLOAD_BYTES = 1 << 20  # an attempt log holds a handful of aggregate lines
MAX_RECORD_BYTES = 64 << 10
NONCE_ALPHABET = "ghjkmnpqrstvwxyz"  # as forget's event ids: no digit, no hex
NONCE_CHARS = 16  # 64 bits
NONCE = re.compile(f"[{NONCE_ALPHABET}]{{{NONCE_CHARS}}}")
HEX64 = re.compile(r"[0-9a-f]{64}")
ATTEMPT = re.compile(r"(R0[ab])-\d{8}T\d{6}Z")  # the attempt folder name; group 1 is the step
ATTEMPT_NONCE_CHARS = 32  # 128 bits (A114)
ATTEMPT_NONCE = re.compile(f"[{NONCE_ALPHABET}]{{{ATTEMPT_NONCE_CHARS}}}")
STEPS = frozenset({"R0a", "R0b"})
# Aborted-line stages (A114-A116): "mounts" (mount derivation failed), "run" (the
# container failed; exit_status is Docker's), "interrupted" (the step script was
# stopped; exit_status is the script's), "recovered" (owner recovery; the real
# exit status is unknown, so exit_status must be null - never invented).
ABORT_STAGES = frozenset({"mounts", "run", "interrupted", "recovered"})
STAGES_BY_SHAPE = {
    "A": frozenset({"mounts", "interrupted", "recovered"}),
    "MA": frozenset({"mounts", "run", "interrupted", "recovered"}),
    "MSA": frozenset({"run", "interrupted", "recovered"}),
    "MSEA": frozenset({"run"}),  # the container logged its end, then Docker failed
}
ABORT_KEYS = frozenset({"step", "stage", "exit_status", "attempt_nonce"})
NONCE_ACTIONS = frozenset({"fusion-embed-mounts", "fusion-embed-aborted"})
SHAPE_CODE = {
    "fusion-embed-mounts": "M",
    "fusion-embed-start": "S",
    "fusion-embed-end": "E",
    "fusion-embed-aborted": "A",
}
SHAPES = frozenset({"MSE", "MSEA", "MSA", "MA", "A"})
TRAILER_KEYS = frozenset({"step", "lines", "bytes", "nonce"})
INTENT_KEYS = frozenset(
    {"attempt", "target", "before", "prefix_start", "prefix_sha256", "payload_sha256",
     "trailer", "block_bytes", "at"}
)  # fmt: skip
MARKER_REQUIRED = frozenset({"offset", "bytes", "payload_sha256", "at"})
MARKER_OPTIONAL = frozenset({"lines", "nonce", "resumed"})


def new_attempt_nonce() -> str:
    """A fresh 128-bit attempt nonce (A114): letters only, from the OS CSPRNG."""
    return "".join(secrets.choice(NONCE_ALPHABET) for _ in range(ATTEMPT_NONCE_CHARS))


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def has(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _int(value, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _hex(value) -> bool:
    return isinstance(value, str) and HEX64.fullmatch(value) is not None


def _text(value) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 64


# ----------------------------------------------------------------------- safe reads


def read_regular(path: Path, limit: int) -> bytes | None:
    """The bytes of a regular, single-link file of at most ``limit`` bytes, or None.

    Never follows a symlink (``O_NOFOLLOW``), never blocks on a FIFO
    (``O_NONBLOCK``), decides on the opened descriptor (``fstat``) and never
    reads more than ``limit + 1`` bytes into memory.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > limit:
            return None
        chunks, total = [], 0
        while total <= limit:
            chunk = os.read(fd, min(1 << 16, limit + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        data = b"".join(chunks)
        return data if len(data) <= limit else None
    except OSError:
        return None
    finally:
        os.close(fd)


def load_record(path: Path):
    """A JSON record from a safe, bounded read, or None."""
    data = read_regular(path, MAX_RECORD_BYTES)
    if data is None:
        return None
    try:
        return json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return None


def read_payload(source: Path) -> bytes | None:
    """The attempt log, bounded by MAX_PAYLOAD_BYTES, or None."""
    return read_regular(source, MAX_PAYLOAD_BYTES)


class _DuplicateKey(ValueError):
    pass


def _unique_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _DuplicateKey("duplicate key")
    return dict(pairs)


def payload_problems(data: bytes, step: str | None = None) -> list[str]:
    """The attempt log must be finished, hold only allowed R0 lines, and have one of
    the two A114 shapes with one consistent attempt nonce and step. ``step`` (R0a
    or R0b), when given, must be the step the mounts and aborted lines name."""
    try:
        lines = data.decode("utf-8").splitlines()
        entries = [json.loads(line, object_pairs_hook=_unique_keys) for line in lines]
    except (UnicodeDecodeError, ValueError):
        return ["the attempt log is not valid JSON lines"]
    if not lines or not data.endswith(b"\n"):
        return ["the attempt log is empty or unterminated"]
    for n, (line, e) in enumerate(zip(lines, entries, strict=True), 1):
        if (
            not isinstance(e, dict)
            or e.get("action") not in ALLOWED
            or e.get("split") != "train"
            or e.get("dataset_read") is not False
            or "/" in line
        ):
            return [f"attempt log line {n} is not an allowed R0 line"]
    if entries[-1]["action"] not in FINAL:
        return ["the attempt has not finished (its last line is not an end or aborted line)"]
    return _shape_problems(entries, step)


def _shape_problems(entries: list[dict], step: str | None) -> list[str]:
    """A114: the event order and the attempt nonce; A115: the step."""
    shape = "".join(SHAPE_CODE[e["action"]] for e in entries)
    if shape not in SHAPES:
        return ["the attempt log's events are missing, duplicated or out of order"]
    nonces, steps = set(), set()
    for n, e in enumerate(entries, 1):
        details = e.get("details")
        if not isinstance(details, dict):
            return [f"attempt log line {n} has no details"]
        if e["action"] not in NONCE_ACTIONS:
            if "attempt_nonce" in details:
                return [f"attempt log line {n} carries a misplaced attempt nonce"]
            continue
        nonce = details.get("attempt_nonce")
        if not (isinstance(nonce, str) and ATTEMPT_NONCE.fullmatch(nonce)):
            return [f"attempt log line {n} has a missing or malformed attempt nonce"]
        nonces.add(nonce)
        named = details.get("step")
        if named not in STEPS or (step is not None and named != step):
            return [f"attempt log line {n} names no step or another step than this attempt"]
        steps.add(named)
        if e["action"] == "fusion-embed-aborted" and not (
            set(details) == ABORT_KEYS
            and details["stage"] in STAGES_BY_SHAPE[shape]
            and (
                details["exit_status"] is None
                if details["stage"] == "recovered"
                else _int(details["exit_status"], 1)
            )
        ):
            return [f"attempt log line {n} is not a valid aborted line for this attempt"]
    if len(nonces) != 1:
        return ["the attempt log's attempt nonces differ"]
    if len(steps) != 1:
        return ["the attempt log's lines name different steps"]
    return []


# ----------------------------------------------------------------------- schemas


def valid_intent(record) -> bool:
    if not isinstance(record, dict) or set(record) != INTENT_KEYS:
        return False
    if not (isinstance(record["attempt"], str) and ATTEMPT.fullmatch(record["attempt"])):
        return False
    target, trailer = record["target"], record["trailer"]
    if not (isinstance(target, list) and len(target) == 2 and all(_int(v, 0) for v in target)):
        return False
    if not (_int(record["before"], 0) and _int(record["prefix_start"], 0)):
        return False
    if not (record["before"] - PREFIX_BYTES <= record["prefix_start"] <= record["before"]):
        return False
    if not (
        _hex(record["prefix_sha256"]) and _hex(record["payload_sha256"]) and _text(record["at"])
    ):
        return False
    if not (
        _int(record["block_bytes"], 1)
        and isinstance(trailer, str)
        and trailer.endswith("\n")
        and trailer.count("\n") == 1
    ):
        return False
    try:
        entry = json.loads(trailer, object_pairs_hook=_unique_keys)
    except ValueError:
        return False
    if not (isinstance(entry, dict) and entry.get("action") == TRAILER_ACTION):
        return False
    details = entry.get("details")
    return (
        isinstance(details, dict)
        and set(details) == TRAILER_KEYS
        and details["step"] in STEPS
        and _int(details["lines"], 1)
        and _int(details["bytes"], 1)
        and isinstance(details["nonce"], str)
        and NONCE.fullmatch(details["nonce"]) is not None
    )


def binding_problems(intent: dict, attempt_name: str, payload: bytes) -> list[str]:
    """A114: a valid intent belongs to this attempt folder and this attempt log."""
    m = ATTEMPT.fullmatch(attempt_name)
    if not m:
        return ["the attempt folder name is not an R0 attempt"]
    if intent["attempt"] != attempt_name:
        return ["APPENDING belongs to another attempt folder"]
    trailer = intent["trailer"].encode()
    details = json.loads(trailer)["details"]
    if details["step"] != m.group(1):
        return ["the trailer step differs from the attempt folder"]
    if (
        sha(payload) != intent["payload_sha256"]
        or len(payload) + len(trailer) != intent["block_bytes"]
        or details["lines"] != payload.count(b"\n")
        or details["bytes"] != len(payload)
    ):
        return ["the attempt log changed since it was appended"]
    return []


def valid_marker(record, payload_sha: str, block_bytes: int) -> bool:
    """APPENDED: exact key set and types, this attempt's payload, the intent's block size."""
    if not isinstance(record, dict):
        return False
    if not MARKER_REQUIRED <= set(record) <= MARKER_REQUIRED | MARKER_OPTIONAL:
        return False
    if not (_int(record["offset"], 0) and _int(record["bytes"], 1) and _text(record["at"])):
        return False
    if not _hex(record["payload_sha256"]) or record["payload_sha256"] != payload_sha:
        return False
    if record["bytes"] != block_bytes:
        return False
    if "lines" in record and not _int(record["lines"], 2):
        return False
    if "nonce" in record and not (
        isinstance(record["nonce"], str) and NONCE.fullmatch(record["nonce"])
    ):
        return False
    return "resumed" not in record or record["resumed"] is True


# ----------------------------------------------------------------------- verification


def verify_appended(attempt: Path, log: Path) -> list[str]:
    """Why this R0 attempt does NOT count as appended to ``log``; empty when it does."""
    attempt, log = Path(attempt), Path(log)
    name = ATTEMPT.fullmatch(attempt.name)
    if not name:
        return ["the attempt folder name is not an R0 attempt"]
    try:
        if not stat.S_ISDIR(os.lstat(attempt).st_mode):
            return ["the attempt folder is not a folder"]
    except OSError:
        return ["the attempt folder is missing"]
    if has(attempt / (INTENT + DRAFT)) or has(attempt / (MARKER + DRAFT)):
        return ["an unfinished record draft exists"]
    if not has(attempt / MARKER):
        return ["no APPENDED marker"]
    intent = load_record(attempt / INTENT)
    if not valid_intent(intent):
        return ["APPENDED without a valid APPENDING"]
    payload = read_payload(attempt / "access.log")
    if payload is None:
        return ["the attempt log is missing, not a regular file or too large"]
    problems = binding_problems(intent, attempt.name, payload) or payload_problems(
        payload, name.group(1)
    )
    if problems:
        return problems
    trailer = intent["trailer"].encode()
    block = payload + trailer
    marker = load_record(attempt / MARKER)
    if not valid_marker(marker, sha(payload), len(block)):
        return ["APPENDED is not a valid marker for this attempt"]
    nonce = json.loads(trailer)["details"]["nonce"]
    if marker.get("nonce", nonce) != nonce:
        return ["the marker and trailer nonces differ"]
    if "lines" in marker and marker["lines"] != payload.count(b"\n") + 1:
        return ["the marker line count differs from the attempt log"]
    try:
        fd = os.open(log, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return ["access.log is missing or a symlink"]
    try:
        st = os.fstat(fd)  # the opened file itself: no swap between a check and the read
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            return ["access.log is not a single regular file"]
        if [st.st_dev, st.st_ino] != intent["target"]:
            return ["access.log is not the file the attempt was appended to"]
        offset = marker["offset"]
        if offset < intent["before"] or st.st_size < offset + len(block):
            return ["the marker offset is outside the appended range"]
        if os.pread(fd, len(block), offset) != block:
            return ["the logged block does not match at the marker offset"]
    except OSError:
        return ["access.log could not be read"]
    finally:
        os.close(fd)
    return []
