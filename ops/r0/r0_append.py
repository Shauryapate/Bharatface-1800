"""Append one finished R0 attempt log to access.log: crash-safe, never duplicated,
and safe alongside other writers (A112, docs/phases/PHASE_09_RQ6.md §14.10).

    python -I r0_append.py ATTEMPT_DIR ACCESS_LOG            append
    python -I r0_append.py ATTEMPT_DIR ACCESS_LOG --resume   recover an interrupted append
    python -I r0_append.py ATTEMPT_DIR ACCESS_LOG --verify   read-only: exit 0 only if appended

Concurrency without exclusivity. Every access.log writer opens it with O_APPEND
and writes one line per write(). On a local filesystem Linux performs each
O_APPEND write under the file's lock, so a single write lands contiguously at
the end. This tool writes the attempt's lines plus one trailer line in ONE
write(), reads the position back from the file offset and verifies the bytes.
Non-local filesystems are refused.

Records. APPENDING (the intent) and APPENDED (the marker) are published
atomically and never overwritten: a complete, fsynced, read-back draft
"<name>.tmp" is renamed into place with renameat2(RENAME_NOREPLACE), which fails
if the name exists, and the folder is fsynced. A crash leaves at most a draft,
never a partial record. The payload is written only after APPENDING is
published and read back; the marker draft is created only after the payload is
fsynced and verified. Records are validated against a strict schema; anything
malformed is refused (fail closed), never repaired or deleted.

Recovery (--resume) never writes the payload. With the appender provably gone
(it holds a flock on the attempt folder; the kernel releases it on death), it
re-proves the block by searching the bytes appended since the recorded size,
never trusting a draft. Those bytes must be whole JSON lines (any partial or
damaged line - a torn write - is refused). Found exactly once - a fresh marker is published; never
written - the record or draft is renamed aside (never deleted) so the normal
mode may run again; anything else - refused for the owner.

Existing markers (A113). An APPENDED marker is never trusted alone: both modes
and --verify use bharatface.privacy.r0_records.verify_appended - the same rule
the A111 erasure blocker and r0-step.sh rely on - which re-proves the block in
access.log at the marker's offset against a valid APPENDING.

Attempt identity (A114). APPENDING names its attempt folder; the trailer's step
is the folder's step; the attempt log must have one of the two accepted shapes
with one 128-bit attempt nonce (r0_records). --resume re-checks the binding.

Reads of access.log: its size, the 4 KiB before the recorded size (hashed), the
block just written (compared) and, only with --resume, the bytes appended since
the recorded size (at most 64 MiB, compared in memory). Nothing is printed.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import fcntl
import json
import os
import secrets
import signal
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path

from bharatface.privacy import r0_records as rec

# The record schemas, names and the existing-marker rule are shared (A113).
ALLOWED, FINAL, TRAILER_ACTION = rec.ALLOWED, rec.FINAL, rec.TRAILER_ACTION
INTENT, MARKER, DRAFT = rec.INTENT, rec.MARKER, rec.DRAFT
PREFIX_BYTES, NONCE_ALPHABET, NONCE_CHARS = rec.PREFIX_BYTES, rec.NONCE_ALPHABET, rec.NONCE_CHARS
sha, has, valid_intent, valid_marker = rec.sha, rec.has, rec.valid_intent, rec.valid_marker
_load = rec.load_record  # no symlink, regular file only, bounded

ATTEMPT = rec.ATTEMPT
MAX_RESUME_SCAN = 64 << 20
LOCAL_FS = frozenset({"ext4", "ext3", "xfs", "btrfs", "f2fs", "tmpfs"})
AT_FDCWD, RENAME_NOREPLACE = -100, 1


class Refused(SystemExit):
    """A check failed; nothing was appended unless the message says otherwise."""


def refuse(message: str):
    raise Refused(f"STOP: {message}")


def now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_all(fd: int, data: bytes) -> None:
    """Write a record completely, looping over short writes. Never used for the log."""
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        if n <= 0:
            raise OSError("a record write made no progress")
        view = view[n:]


def _renameat2():
    fn = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if fn is not None:
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
    return fn


_RENAMEAT2 = _renameat2()


def _rename(src: Path, dst: Path) -> None:
    """Rename without ever replacing: fails if ``dst`` exists (renameat2 RENAME_NOREPLACE)."""
    if _RENAMEAT2 is None:
        refuse("this system cannot rename without replacing (renameat2 is missing)")
    if _RENAMEAT2(AT_FDCWD, os.fsencode(src), AT_FDCWD, os.fsencode(dst), RENAME_NOREPLACE) != 0:
        err = ctypes.get_errno()
        if err == errno.EEXIST:
            refuse(f"{Path(dst).name} already exists; it is never overwritten")
        raise OSError(err, os.strerror(err), str(dst))


def publish(path: Path, record: dict) -> None:
    """Create ``path`` atomically and never over an existing one: a complete, fsynced,
    read-back draft renamed into place with RENAME_NOREPLACE, then the folder fsynced.
    A crash leaves no ``path`` (perhaps a draft) or a complete one, never a partial one."""
    draft = path.with_name(path.name + DRAFT)
    data = (json.dumps(record, sort_keys=True) + "\n").encode()
    if has(path) or has(draft):
        refuse(f"{path.name} or its draft already exists; it is never overwritten")
    fd = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        _write_all(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    if draft.read_bytes() != data:
        refuse(f"{draft.name} did not read back intact; nothing was published")
    _rename(draft, path)
    fsync_dir(path.parent)


def set_aside(path: Path) -> Path:
    """Rename a record or draft aside; never deleted, never over another."""
    void = path.with_name(f"{path.name}.void-{now().replace(':', '')}")
    _rename(path, void)
    fsync_dir(path.parent)
    return void


# ----------------------------------------------------------------------- inputs


def _write_block(fd: int, block: bytes) -> None:
    """ONE write(): the kernel keeps it contiguous. A short write is never continued."""
    if os.write(fd, block) != len(block):
        refuse("the block was only partly written (disk full?); no marker; --resume will refuse")


def fs_type(path: Path) -> str:
    target, best, kind = os.path.realpath(path), "", "unknown"
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields, _, rest = line.partition(" - ")
        mount = fields.split()[4].encode().decode("unicode_escape")
        inside = target == mount or target.startswith(mount.rstrip("/") + "/")
        if inside and len(mount) >= len(best):
            best, kind = mount, rest.split()[0]
    return kind


def read_payload(source: Path, step: str) -> tuple[bytes, int]:
    """The attempt log: a bounded regular file, finished, every line an allowed R0 line,
    one of the two A114 shapes with one attempt nonce, aborted lines naming ``step``."""
    data = rec.read_payload(source)
    if data is None:
        refuse(
            "the attempt log is missing, a symlink, not a regular file or larger than "
            f"{rec.MAX_PAYLOAD_BYTES} bytes"
        )
    problems = rec.payload_problems(data, step)
    if problems:
        refuse(problems[0])
    return data, data.count(b"\n")


def target_stat(target: Path) -> os.stat_result:
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        refuse("access.log does not exist")
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        refuse("access.log is not a single regular file (a symlink, or hard-linked)")
    return st


def prefix_hash(fd: int, before: int) -> tuple[int, str]:
    start = max(0, before - PREFIX_BYTES)
    return start, sha(os.pread(fd, before - start, start))


def trailer_line(step: str, lines: int, nbytes: int, nonce: str) -> bytes:
    """Same shape as access_log.record, so access-log readers parse it."""
    entry = {
        "at": now(),
        "action": TRAILER_ACTION,
        "dataset_read": False,
        "split": "train",
        "pid_of_process": os.getpid(),
        "details": {"step": step, "lines": lines, "bytes": nbytes, "nonce": nonce},
    }
    return (json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _paths(attempt: Path) -> tuple[Path, Path, Path, Path, Path]:
    return (
        attempt / "access.log",
        attempt / INTENT,
        attempt / (INTENT + DRAFT),
        attempt / MARKER,
        attempt / (MARKER + DRAFT),
    )


def _step(attempt: Path) -> str:
    m = ATTEMPT.fullmatch(attempt.name)
    if not m:
        refuse("not an R0 attempt folder")
    return m.group(1)


def _lock(attempt: Path) -> int:
    fd = os.open(attempt, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        refuse("another append or resume of this attempt is running")
    return fd


def _local(*paths: Path) -> None:
    for p in paths:
        if fs_type(p) not in LOCAL_FS:
            refuse("access.log or the attempt is not on a local filesystem")


def _check_marker(attempt: Path, target: Path) -> None:
    """If APPENDED exists, refuse: done only when the shared rule re-proves the block
    in the log (A113); otherwise an owner decision. A marker is never trusted alone."""
    if not has(attempt / MARKER):
        return
    problems = rec.verify_appended(attempt, target)
    if not problems:
        refuse("this attempt was already appended (verified)")
    refuse(f"APPENDED exists but is not verified: {problems[0]}; owner decision")


def _whole_lines(region: bytes) -> bool:
    """True if ``region`` is only complete, parseable JSON lines (or empty)."""
    if region and not region.endswith(b"\n"):
        return False
    for line in region.splitlines():
        try:
            json.loads(line)
        except ValueError:
            return False
    return True


def _quiet_signals() -> dict:
    return {
        s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    }


# ----------------------------------------------------------------------- the two modes


def append(attempt: Path, target: Path) -> str:
    source, intent, intent_draft, marker, marker_draft = _paths(attempt)
    step = _step(attempt)
    lock = _lock(attempt)
    try:
        data, lines = read_payload(source, step)
        _check_marker(attempt, target)
        if has(intent) or has(intent_draft) or has(marker_draft):
            refuse("an earlier append of this attempt was interrupted; run with --resume")
        st = target_stat(target)
        if stat.S_IMODE(st.st_mode) != 0o600:
            refuse("access.log is not mode 0600")
        _local(target, attempt)
        identity = (st.st_dev, st.st_ino)
        nonce = "".join(secrets.choice(NONCE_ALPHABET) for _ in range(NONCE_CHARS))
        trailer = trailer_line(step, lines, len(data), nonce)
        block = data + trailer
        wfd = os.open(target, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)  # never creates, truncates
        try:
            rfd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                fst, rst = os.fstat(wfd), os.fstat(rfd)
                if {(fst.st_dev, fst.st_ino), (rst.st_dev, rst.st_ino)} != {identity}:
                    refuse("access.log was replaced while it was being opened")
                before = fst.st_size  # a lower bound: others may append before the block
                start, prefix = prefix_hash(rfd, before)
                record = {
                    "attempt": attempt.name,  # A114: bound to this folder
                    "target": list(identity),
                    "before": before,
                    "prefix_start": start,
                    "prefix_sha256": prefix,
                    "payload_sha256": sha(data),
                    "trailer": trailer.decode(),
                    "block_bytes": len(block),
                    "at": now(),
                }
                publish(intent, record)
                if _load(intent) != record:  # the payload waits for a complete intent
                    refuse("APPENDING did not read back intact; nothing was appended")
                old = _quiet_signals()
                try:
                    _write_block(wfd, block)
                    os.fsync(wfd)
                    offset = os.lseek(wfd, 0, os.SEEK_CUR) - len(block)  # this write's own position
                finally:
                    for s, handler in old.items():
                        signal.signal(s, handler)
                if offset < before or os.pread(rfd, len(block), offset) != block:
                    refuse("the block is not intact at its position; no marker; run --resume")
                publish(
                    marker,
                    {
                        "offset": offset,
                        "bytes": len(block),
                        "lines": lines + 1,
                        "payload_sha256": sha(data),
                        "nonce": nonce,
                        "at": now(),
                    },
                )
            finally:
                os.close(rfd)
        finally:
            os.close(wfd)
    finally:
        os.close(lock)
    return f"appended {lines} lines and a trailer at byte {offset}"


def resume(attempt: Path, target: Path) -> str:
    source, intent, intent_draft, marker, marker_draft = _paths(attempt)
    step = _step(attempt)
    lock = _lock(attempt)  # held by a live appender: refused
    try:
        data, _ = read_payload(source, step)
        payload_sha = sha(data)
        _check_marker(attempt, target)
        if not has(intent):
            if has(marker_draft):
                refuse("a marker draft exists without an APPENDING record; owner decision")
            if has(intent_draft):  # the payload is written only after APPENDING is published
                set_aside(intent_draft)
                return "APPENDING was never published, so nothing was appended; draft set aside"
            refuse("nothing to resume (no APPENDING record)")
        if has(intent_draft):
            refuse("both APPENDING and its draft exist; owner decision")
        intent_rec = _load(intent)
        if not valid_intent(intent_rec):
            refuse("APPENDING is malformed although it is published atomically; owner decision")
        identity, before = tuple(intent_rec["target"]), intent_rec["before"]
        prefix = (intent_rec["prefix_start"], intent_rec["prefix_sha256"])
        trailer = intent_rec["trailer"].encode()
        block = data + trailer
        problems = rec.binding_problems(intent_rec, attempt.name, data)  # A114
        if problems:
            refuse(f"{problems[0]}; owner decision")
        st = target_stat(target)
        if (st.st_dev, st.st_ino) != identity:
            refuse("access.log is not the file the interrupted append opened; owner decision")
        _local(target, attempt)
        rfd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            rst = os.fstat(rfd)  # the opened file itself: no swap after the path check
            if (rst.st_dev, rst.st_ino) != identity:
                refuse("access.log was replaced while it was being opened; owner decision")
            size = rst.st_size
            if size < before:
                refuse("access.log is shorter than before the interrupted append; owner decision")
            if prefix_hash(rfd, before) != prefix:
                refuse("the bytes before the recorded size changed; owner decision")
            if size - before > MAX_RESUME_SCAN:
                refuse("too much was appended since the interruption to search; owner decision")
            region = os.pread(rfd, size - before, before)
        finally:
            os.close(rfd)
        if not _whole_lines(region):  # every writer appends whole JSON lines
            refuse(
                "access.log has a partial or damaged line since the recorded size (a torn "
                "write?); owner decision"
            )
        first = data.split(b"\n", 1)[0] + b"\n"  # unique: it holds the attempt nonce (A114)
        counts = (region.count(block), region.count(trailer), region.count(first))
        if counts == (1, 1, 1):
            offset = before + region.find(block)
            if has(marker_draft):  # never trusted, even if complete
                set_aside(marker_draft)
            publish(
                marker,
                {
                    "offset": offset,
                    "bytes": len(block),
                    "payload_sha256": payload_sha,
                    "at": now(),
                    "resumed": True,
                },
            )
            return f"the interrupted append had completed at byte {offset}; marker published"
        if counts == (0, 0, 0):
            if has(marker_draft):  # a draft is made only after the block is verified
                refuse("a marker draft exists but the block is absent; owner decision")
            set_aside(intent)
            return "nothing had been appended; APPENDING set aside; append again"
        refuse("access.log holds a fragment or more than one copy of this block; owner decision")
    finally:
        os.close(lock)


def verify(attempt: Path, target: Path) -> str:
    """Read-only: refuse unless the attempt is verified as appended (A113)."""
    _step(attempt)
    lock = _lock(attempt)  # an append or resume in progress: refused
    try:
        problems = rec.verify_appended(attempt, target)
    finally:
        os.close(lock)
    if problems:
        refuse(f"not verified as appended: {problems[0]}")
    return "verified as appended"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="r0_append.py")
    parser.add_argument("attempt", type=Path)
    parser.add_argument("target", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    attempt = Path(os.path.abspath(args.attempt))
    target = Path(os.path.abspath(args.target))
    if attempt.is_symlink() or not attempt.is_dir():
        refuse("the attempt folder is missing or a symlink")
    action = verify if args.verify else resume if args.resume else append
    print(action(attempt, target))
    return 0


def _entry(argv: list[str]) -> int:
    """A refusal's own message, or one fixed line for anything unexpected (no
    traceback, which could name a path)."""
    try:
        return main(argv)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("STOP: r0_append.py was interrupted", file=sys.stderr)
        return 130
    except Exception:  # noqa: BLE001 - never print details
        print("STOP: r0_append.py failed (internal error)", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(_entry(sys.argv[1:]))
