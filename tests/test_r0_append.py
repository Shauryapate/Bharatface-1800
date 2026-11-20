"""A112: the R0 access-log append - synthetic files only; no Docker, no real log.

Crash safety (every crash point, in-process and by real process death), never
overwriting a record, strict record validation, recovery without a duplicate
payload write, and correctness while other processes append concurrently.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from bharatface.privacy import access_log, r0_records

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops" / "r0"
sys.path.insert(0, str(OPS))

import r0_abort  # noqa: E402
import r0_append  # noqa: E402

ATTEMPT = "R0a-20261119T101500Z"


class Crash(Exception):
    pass


def _attempt(base: Path, final: str = "fusion-embed-end") -> Path:
    a = base / "pending" / ATTEMPT
    a.mkdir(parents=True)
    (a / "access.log").write_text("")
    nonce = r0_records.new_attempt_nonce()  # A114
    details = {"people": 3, "mounted": 3, "attempt_nonce": nonce, "step": a.name[:3]}
    access_log.record(a, "fusion-embed-mounts", split="train", details=details)
    access_log.record(a, "fusion-embed-start", split="train", details={"pipelines": 1})
    if final == "fusion-embed-aborted":
        r0_abort.record(a, a.name[:3], "run", 1, nonce)
    else:
        access_log.record(a, final, split="train", details={"stores": 1})
    return a


def _nonce(a: Path) -> str:
    first = (a / "access.log").read_bytes().split(b"\n", 1)[0]
    return json.loads(first)["details"]["attempt_nonce"]


def _target(base: Path, lines: int = 3) -> Path:
    t = base / "access.log"
    t.write_bytes(
        b"".join(json.dumps({"action": "earlier", "n": i}).encode() + b"\n" for i in range(lines))
    )
    t.chmod(0o600)
    return t


def _run(a, t, *, resume=False):
    return r0_append.main([str(a), str(t)] + (["--resume"] if resume else []))


def _records(a):
    return {p.name for p in a.iterdir() if p.name.startswith("APPEND") and ".void-" not in p.name}


def _block(a):
    intent = json.loads((a / "APPENDING").read_text())
    return (a / "access.log").read_bytes() + intent["trailer"].encode()


def _fd_name(fd):
    return os.path.basename(os.readlink(f"/proc/self/fd/{fd}"))


@pytest.fixture
def pair(tmp_path):
    return _attempt(tmp_path), _target(tmp_path)


# ======================================================================= the normal append


def test_an_append_lands_once_with_a_valid_marker_and_trailer(pair):
    a, t = pair
    old, payload = t.read_bytes(), (a / "access.log").read_bytes()
    assert _run(a, t) == 0
    block = _block(a)
    assert block.startswith(payload) and t.read_bytes() == old + block
    marker = json.loads((a / "APPENDED").read_text())
    assert r0_append.valid_marker(marker, r0_append.sha(payload), len(block))
    assert marker["offset"] == len(old) and marker["bytes"] == len(block)
    assert marker["lines"] == payload.count(b"\n") + 1
    assert _records(a) == {"APPENDING", "APPENDED"}
    assert t.stat().st_mode & 0o777 == 0o600
    trailer = json.loads(block[len(payload) :])
    assert trailer["action"] == "fusion-embed-appended" and trailer["split"] == "train"
    assert access_log._scrub(trailer["details"]) == trailer["details"]  # redaction never alters it
    assert trailer["details"]["nonce"] == marker["nonce"]
    assert access_log.read(t.parent)[-1]["action"] == "fusion-embed-appended"
    for resume in (False, True):
        with pytest.raises(SystemExit, match="already appended"):
            _run(a, t, resume=resume)
    assert t.read_bytes() == old + block


@pytest.mark.parametrize(
    "line, match",
    [
        ({"action": "fusion-embed-start", "split": "train", "dataset_read": False}, "not finished"),
        ({"action": "forget", "split": "train", "dataset_read": False}, "not an allowed"),
        ({"action": "fusion-embed-end", "split": "val", "dataset_read": False}, "not an allowed"),
        ({"action": "fusion-embed-end", "split": "train", "dataset_read": True}, "not an allowed"),
        (
            {"action": "fusion-embed-end", "split": "train", "dataset_read": False, "x": "a/b"},
            "not an allowed",
        ),
    ],
)
def test_only_finished_allowed_attempt_logs_are_appended(tmp_path, line, match):
    a = tmp_path / ATTEMPT
    a.mkdir()
    (a / "access.log").write_text(json.dumps(line) + "\n")
    t = _target(tmp_path)
    old = t.read_bytes()
    with pytest.raises(SystemExit, match=match):
        _run(a, t)
    assert t.read_bytes() == old and _records(a) == set()


@pytest.mark.parametrize("content", [b"", b"{not json\n", b'{"action": "fusion-embed-end"}'])
def test_malformed_attempt_logs_are_refused(tmp_path, content):
    a = tmp_path / ATTEMPT
    a.mkdir()
    (a / "access.log").write_bytes(content)
    with pytest.raises(SystemExit, match="STOP"):
        _run(a, _target(tmp_path))
    assert _records(a) == set()


def test_unsafe_targets_folders_and_filesystems_are_refused(tmp_path, pair, monkeypatch):
    a, t = pair
    link = tmp_path / "link.log"
    link.symlink_to(t)
    with pytest.raises(SystemExit, match="single regular file"):
        _run(a, link)
    hard = tmp_path / "hard.log"
    os.link(t, hard)
    with pytest.raises(SystemExit, match="single regular file"):
        _run(a, t)
    hard.unlink()
    t.chmod(0o644)
    with pytest.raises(SystemExit, match="not mode 0600"):
        _run(a, t)
    t.chmod(0o600)
    with pytest.raises(SystemExit, match="does not exist"):
        _run(a, tmp_path / "missing.log")
    other = tmp_path / "R0c-20261119T101500Z"
    other.mkdir()
    with pytest.raises(SystemExit, match="not an R0 attempt folder"):
        _run(other, t)
    with pytest.raises(SystemExit, match="attempt folder is missing"):
        _run(tmp_path / ATTEMPT, t)
    monkeypatch.setattr(r0_append, "fs_type", lambda p: "nfs4")
    with pytest.raises(SystemExit, match="not on a local filesystem"):
        _run(a, t)
    assert _records(a) == set()


def test_the_real_filesystem_is_recognised_as_local(pair):
    a, t = pair
    assert r0_append.fs_type(t) in r0_append.LOCAL_FS
    assert r0_append.fs_type(a) in r0_append.LOCAL_FS


# ======================================================================= never overwrite


def test_renaming_never_replaces_an_existing_name(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.write_text("new")
    dst.write_text("old")
    with pytest.raises(SystemExit, match="never overwritten"):
        r0_append._rename(src, dst)
    assert dst.read_text() == "old" and src.read_text() == "new"


def test_publish_refuses_an_existing_record_or_draft(tmp_path):
    p = tmp_path / "APPENDED"
    p.write_text("keep")
    with pytest.raises(SystemExit, match="never overwritten"):
        r0_append.publish(p, {"a": 1})
    assert p.read_text() == "keep" and not (tmp_path / "APPENDED.tmp").exists()
    p.unlink()
    (tmp_path / "APPENDED.tmp").write_text("draft")
    with pytest.raises(SystemExit, match="never overwritten"):
        r0_append.publish(p, {"a": 1})
    assert (tmp_path / "APPENDED.tmp").read_text() == "draft" and not p.exists()


def test_a_record_appearing_during_publication_is_not_overwritten(tmp_path, monkeypatch):
    p = tmp_path / "APPENDING"
    real = r0_append._write_all

    def racing(fd, data):
        real(fd, data)
        p.write_text("someone else")  # appears after the existence check

    monkeypatch.setattr(r0_append, "_write_all", racing)
    with pytest.raises(SystemExit, match="never overwritten"):
        r0_append.publish(p, {"a": 1})
    assert p.read_text() == "someone else"
    assert json.loads((tmp_path / "APPENDING.tmp").read_text()) == {"a": 1}


def test_setting_aside_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(r0_append, "now", lambda: "2026-11-19T10:15:00+00:00")
    rec = tmp_path / "APPENDING"
    rec.write_text("current")
    void = tmp_path / "APPENDING.void-2026-11-19T101500+0000"
    void.write_text("earlier")
    with pytest.raises(SystemExit, match="never overwritten"):
        r0_append.set_aside(rec)
    assert rec.read_text() == "current" and void.read_text() == "earlier"


# ======================================================================= record validation


def _good_marker(payload_sha, block_bytes):
    return {
        "offset": 10,
        "bytes": block_bytes,
        "lines": 4,
        "payload_sha256": payload_sha,
        "nonce": "g" * 16,
        "at": "2026-11-19T10:15:00+00:00",
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.update(offset=True),
        lambda m: m.update(offset=-1),
        lambda m: m.update(offset="10"),
        lambda m: m.update(offset=1.0),
        lambda m: m.update(bytes=0),
        lambda m: m.update(bytes=999),  # not the intent's block size
        lambda m: m.update(payload_sha256="0" * 64),
        lambda m: m.update(payload_sha256="X" * 64),
        lambda m: m.update(at=""),
        lambda m: m.update(at=5),
        lambda m: m.update(lines=1),
        lambda m: m.update(nonce="0123456789abcdef"),
        lambda m: m.update(resumed=False),
        lambda m: m.update(extra="x"),
        lambda m: m.pop("payload_sha256"),
    ],
)
def test_a_malformed_marker_fails_closed_in_both_modes(pair, change):
    a, t = pair
    assert _run(a, t) == 0
    old = t.read_bytes()
    marker = json.loads((a / "APPENDED").read_text())
    good = _good_marker(marker["payload_sha256"], marker["bytes"])
    assert r0_append.valid_marker(good, marker["payload_sha256"], marker["bytes"])
    change(good)
    (a / "APPENDED").chmod(0o600)
    (a / "APPENDED").write_text(json.dumps(good))
    for resume in (False, True):
        with pytest.raises(SystemExit, match="not a valid marker"):
            _run(a, t, resume=resume)
    assert t.read_bytes() == old


@pytest.mark.parametrize("text", ["{garbage", "[]", "null", '"text"'])
def test_an_unparseable_marker_fails_closed(pair, text):
    a, t = pair
    (a / "APPENDED").write_text(text)
    old = t.read_bytes()
    for resume in (False, True):  # A113: no valid APPENDING, so never trusted
        with pytest.raises(SystemExit, match="not verified: APPENDED without a valid APPENDING"):
            _run(a, t, resume=resume)
    assert t.read_bytes() == old and (a / "APPENDED").read_text() == text


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(target=[1]),
        lambda r: r.update(before=-1),
        lambda r: r.update(prefix_start=r["before"] + 1),
        lambda r: r.update(prefix_sha256="zz"),
        lambda r: r.update(trailer="not json\n"),
        lambda r: r.update(trailer=r["trailer"].replace('"fusion-embed-appended"', '"other"')),
        lambda r: r.update(block_bytes=0),
        lambda r: r.update(extra=1),
    ],
)
def test_a_malformed_intent_is_refused_on_resume(pair, monkeypatch, change):
    a, t = pair
    with monkeypatch.context() as m:
        m.setattr(r0_append, "_write_block", lambda fd, b: (_ for _ in ()).throw(Crash("block")))
        with pytest.raises(Crash):
            _run(a, t)
    record = json.loads((a / "APPENDING").read_text())
    assert r0_append.valid_intent(record)
    change(record)
    (a / "APPENDING").write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="malformed although it is published atomically"):
        _run(a, t, resume=True)
    assert _records(a) == {"APPENDING"}


# ======================================================================= crash injection


def _partial(m, name):  # half a record written, then the process dies
    real = r0_append._write_all

    def hooked(fd, data):
        if _fd_name(fd) == name:
            os.write(fd, bytes(data)[: len(data) // 2])
            raise Crash(name)
        return real(fd, data)

    m.setattr(r0_append, "_write_all", hooked)


def _fsync_crash(m, name):
    real = os.fsync

    def hooked(fd):
        if _fd_name(fd) == name:
            raise Crash(name)
        return real(fd)

    m.setattr(r0_append.os, "fsync", hooked)


def _rename_crash(m, name):
    real = r0_append._rename

    def hooked(src, dst):
        if Path(dst).name == name:
            raise Crash(name)
        return real(src, dst)

    m.setattr(r0_append, "_rename", hooked)


def _publish_crash(m, name):
    real = r0_append.publish

    def hooked(path, record):
        if path.name == name:
            raise Crash(name)
        return real(path, record)

    m.setattr(r0_append, "publish", hooked)


def _write_block_crash(m):
    def hooked(fd, block):
        raise Crash("block")

    m.setattr(r0_append, "_write_block", hooked)


def _dir_fsync_crash_after_marker(m):
    real = r0_append.fsync_dir

    def hooked(path):
        if (Path(path) / "APPENDED").exists():
            raise Crash("folder fsync")
        return real(path)

    m.setattr(r0_append, "fsync_dir", hooked)


CRASHES = [
    # (case, inject, records left behind, payload landed)
    ("partial APPENDING draft", lambda m: _partial(m, "APPENDING.tmp"), {"APPENDING.tmp"}, False),
    ("APPENDING draft fsync", lambda m: _fsync_crash(m, "APPENDING.tmp"), {"APPENDING.tmp"}, False),
    ("APPENDING publication", lambda m: _rename_crash(m, "APPENDING"), {"APPENDING.tmp"}, False),
    ("after APPENDING, before the write", _write_block_crash, {"APPENDING"}, False),
    (
        "after payload fsync, before marker",
        lambda m: _publish_crash(m, "APPENDED"),
        {"APPENDING"},
        True,
    ),
    (
        "partial marker draft",
        lambda m: _partial(m, "APPENDED.tmp"),
        {"APPENDING", "APPENDED.tmp"},
        True,
    ),
    (
        "marker draft fsync",
        lambda m: _fsync_crash(m, "APPENDED.tmp"),
        {"APPENDING", "APPENDED.tmp"},
        True,
    ),
    (
        "marker publication",
        lambda m: _rename_crash(m, "APPENDED"),
        {"APPENDING", "APPENDED.tmp"},
        True,
    ),
    ("after the marker rename", _dir_fsync_crash_after_marker, {"APPENDING", "APPENDED"}, True),
]


@pytest.mark.parametrize("case, inject, left, landed", CRASHES, ids=[c[0] for c in CRASHES])
def test_every_crash_point_recovers_without_a_duplicate(
    pair, monkeypatch, case, inject, left, landed
):
    a, t = pair
    old = t.read_bytes()
    writes = []
    real_block = r0_append._write_block

    def counting(fd, block):
        writes.append(len(block))
        return real_block(fd, block)

    monkeypatch.setattr(r0_append, "_write_block", counting)
    with monkeypatch.context() as m:
        inject(m)
        with pytest.raises(Crash):
            _run(a, t)
    assert _records(a) == left
    assert (t.read_bytes() != old) is landed
    if "APPENDED" in left:  # published atomically, so complete: done
        for resume in (False, True):
            with pytest.raises(SystemExit, match="already appended"):
                _run(a, t, resume=resume)
    else:
        with pytest.raises(SystemExit, match="interrupted; run with --resume"):
            _run(a, t)
        assert _run(a, t, resume=True) == 0
        if not landed:
            assert _run(a, t) == 0  # the one remaining payload write
        for resume in (False, True):
            with pytest.raises(SystemExit, match="already appended"):
                _run(a, t, resume=resume)
    block = _block(a)
    assert t.read_bytes() == old + block and t.read_bytes().count(block) == 1
    assert len([w for w in writes if w]) == 1  # the payload was written exactly once
    marker = json.loads((a / "APPENDED").read_text())
    assert t.read_bytes()[marker["offset"] : marker["offset"] + marker["bytes"]] == block
    for void in a.glob("*.void-*"):  # set aside, never deleted
        assert void.is_file()


def test_records_are_complete_despite_short_writes(pair, monkeypatch):
    a, t = pair
    real = os.write

    def short(fd, data):
        if _fd_name(fd).startswith("APPEND"):
            return real(fd, bytes(data)[:3])
        return real(fd, data)

    monkeypatch.setattr(r0_append.os, "write", short)
    assert _run(a, t) == 0
    monkeypatch.undo()
    assert r0_append.valid_intent(json.loads((a / "APPENDING").read_text()))
    assert (a / "APPENDED").read_text().endswith("\n")
    assert t.read_bytes().count(_block(a)) == 1


def test_the_payload_waits_for_a_complete_published_intent(pair, monkeypatch):
    a, t = pair
    old, seen = t.read_bytes(), []
    real = r0_append._write_block

    def check(fd, block):
        seen.append((json.loads((a / "APPENDING").read_text()), (a / "APPENDING.tmp").exists()))
        return real(fd, block)

    monkeypatch.setattr(r0_append, "_write_block", check)
    assert _run(a, t) == 0
    ((intent, draft_left),) = seen
    assert r0_append.valid_intent(intent) and intent["before"] == len(old) and not draft_left


def test_a_short_payload_write_is_never_continued(pair, monkeypatch):
    a, t = pair
    real = os.write

    def short(fd, data):
        if _fd_name(fd) == "access.log" and len(data) > 10:
            return real(fd, bytes(data)[:10])
        return real(fd, data)

    monkeypatch.setattr(r0_append.os, "write", short)
    with pytest.raises(SystemExit, match="only partly written"):
        _run(a, t)
    monkeypatch.undo()
    state = t.read_bytes()
    with pytest.raises(SystemExit, match="partial or damaged line"):
        _run(a, t, resume=True)
    assert t.read_bytes() == state and not (a / "APPENDED").exists()


def test_a_record_that_does_not_read_back_is_never_published(pair, monkeypatch):
    a, t = pair
    old = t.read_bytes()
    real = Path.read_bytes
    monkeypatch.setattr(
        Path, "read_bytes", lambda p: b"x" if p.name == "APPENDING.tmp" else real(p)
    )
    with pytest.raises(SystemExit, match="did not read back intact"):
        _run(a, t)
    monkeypatch.undo()
    assert t.read_bytes() == old and _records(a) == {"APPENDING.tmp"}
    assert _run(a, t, resume=True) == 0  # never published: nothing appended
    assert _run(a, t) == 0
    assert t.read_bytes() == old + _block(a)


# ----------------------------------------------------------------------- real process death

DRIVER = r"""
import os, sys, time
sys.path.insert(0, sys.argv[1])
import r0_append
point = sys.argv[2]
def die(*a, **k):
    os._exit(137)
if point == "after-intent":
    r0_append._write_block = die
elif point == "after-payload":
    real = r0_append.publish
    r0_append.publish = lambda p, r: die() if p.name == "APPENDED" else real(p, r)
elif point == "marker-draft":
    real = r0_append._write_all
    def half(fd, data):
        if os.path.basename(os.readlink(f"/proc/self/fd/{fd}")) == "APPENDED.tmp":
            os.write(fd, bytes(data)[: len(data) // 2])
            os._exit(137)
        return real(fd, data)
    r0_append._write_all = half
elif point == "pause":
    def pause(fd, block):
        print("paused", flush=True)
        time.sleep(120)
    r0_append._write_block = pause
r0_append.main(sys.argv[3:])
"""


@pytest.mark.parametrize(
    "point, landed", [("after-intent", False), ("after-payload", True), ("marker-draft", True)]
)
def test_a_killed_appender_is_recovered_without_a_duplicate(pair, point, landed):
    a, t = pair
    old = t.read_bytes()
    r = subprocess.run([sys.executable, "-I", "-c", DRIVER, str(OPS), point, str(a), str(t)])
    assert r.returncode == 137
    assert (t.read_bytes() != old) is landed
    assert _run(a, t, resume=True) == 0  # the folder lock died with the process
    if not landed:
        assert _run(a, t) == 0
    assert t.read_bytes() == old + _block(a)


def test_resume_refuses_while_the_appender_lives(pair):
    a, t = pair
    old = t.read_bytes()
    child = subprocess.Popen(
        [sys.executable, "-I", "-c", DRIVER, str(OPS), "pause", str(a), str(t)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout.readline().strip() == "paused"
        for resume in (True, False):
            with pytest.raises(SystemExit, match="is running"):
                _run(a, t, resume=resume)
    finally:
        child.kill()
        child.wait()
    assert _run(a, t, resume=True) == 0  # nothing landed
    assert _run(a, t) == 0
    assert t.read_bytes() == old + _block(a)


# ----------------------------------------------------------------- impossible / damaged states


@pytest.mark.parametrize(
    "make, match",
    [
        ({"APPENDED.tmp": "{}"}, "marker draft exists without an APPENDING"),
        ({"APPENDING": "{}", "APPENDING.tmp": "{}"}, "both APPENDING and its draft"),
        ({"APPENDING": "{broken"}, "malformed although it is published atomically"),
    ],
)
def test_impossible_states_are_refused_and_left_alone(pair, make, match):
    a, t = pair
    for name, text in make.items():
        (a / name).write_text(text)
    old, before = t.read_bytes(), _records(a)
    with pytest.raises(SystemExit, match=match):
        _run(a, t, resume=True)
    with pytest.raises(SystemExit, match="STOP"):
        _run(a, t)
    assert t.read_bytes() == old and _records(a) == before


def _interrupted(a, t, monkeypatch):
    with monkeypatch.context() as m:
        _write_block_crash(m)
        with pytest.raises(Crash):
            _run(a, t)


def test_a_marker_draft_with_an_absent_block_is_refused(pair, monkeypatch):
    a, t = pair
    _interrupted(a, t, monkeypatch)
    (a / "APPENDED.tmp").write_text("{}")
    with pytest.raises(SystemExit, match="block is absent"):
        _run(a, t, resume=True)
    assert _records(a) == {"APPENDING", "APPENDED.tmp"}


def test_resume_refuses_a_replaced_shorter_or_edited_log(pair, monkeypatch, tmp_path):
    a, t = pair
    _interrupted(a, t, monkeypatch)
    keep = t.read_bytes()
    copy = tmp_path / "copy"
    copy.write_bytes(keep)
    copy.chmod(0o600)
    os.replace(t, tmp_path / "original")
    copy.rename(t)
    with pytest.raises(SystemExit, match="not the file the interrupted append opened"):
        _run(a, t, resume=True)
    os.replace(tmp_path / "original", t)
    with open(t, "r+b") as f:
        f.truncate(5)
    with pytest.raises(SystemExit, match="shorter than before"):
        _run(a, t, resume=True)
    with open(t, "r+b") as f:
        f.write(b"[" + keep[1:])
    with pytest.raises(SystemExit, match="bytes before the recorded size changed"):
        _run(a, t, resume=True)
    assert _records(a) == {"APPENDING"}


@pytest.mark.parametrize(
    "what, match",
    [
        ("twice", "more than one copy"),
        ("fragment", "partial or damaged line|fragment or more than one copy"),
        ("torn first line", "partial or damaged line"),
        ("trailer only", "fragment or more than one copy"),
        ("first line only", "fragment or more than one copy"),
    ],
)
def test_resume_refuses_anything_but_exactly_one_block_or_none(pair, monkeypatch, what, match):
    a, t = pair
    _interrupted(a, t, monkeypatch)
    block = _block(a)
    payload = (a / "access.log").read_bytes()
    extra = {
        "twice": block + block,
        "fragment": block[: len(block) // 2],
        "torn first line": payload[:10] + b'{"action":"later"}\n',
        "trailer only": block[len(payload) :],
        "first line only": payload.split(b"\n", 1)[0] + b"\n",
    }[what]
    with open(t, "ab") as f:
        f.write(extra)
    with pytest.raises(SystemExit, match=match):
        _run(a, t, resume=True)
    assert _records(a) == {"APPENDING"}


def test_resume_refuses_a_changed_attempt_log_and_too_much_to_search(pair, monkeypatch):
    a, t = pair
    _interrupted(a, t, monkeypatch)
    with open(t, "ab") as f:
        f.write(b"x" * 100)
    monkeypatch.setattr(r0_append, "MAX_RESUME_SCAN", 50)
    with pytest.raises(SystemExit, match="too much was appended"):
        _run(a, t, resume=True)
    monkeypatch.undo()
    r0_abort.record(a, "R0a", "run", 1, _nonce(a))  # a valid shape, but not what was appended
    with pytest.raises(SystemExit, match="attempt log changed"):
        _run(a, t, resume=True)


def test_nothing_to_resume(pair):
    a, t = pair
    with pytest.raises(SystemExit, match="nothing to resume"):
        _run(a, t, resume=True)


# ======================================================================= concurrent writers

WRITER = r"""
import sys
from pathlib import Path
from bharatface.privacy import access_log
root, stop, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
i = 0
while not stop.exists() or i < 50:
    access_log.record(root, "concurrent-writer", details={"writer": n, "i": i})
    i += 1
"""


def _writers(t, stop, n=4):
    return [
        subprocess.Popen([sys.executable, "-I", "-c", WRITER, str(t.parent), str(stop), str(k)])
        for k in range(n)
    ]


def _check_log(t, a):
    data = t.read_bytes()
    for line in data.splitlines():
        json.loads(line)  # every line intact: nothing interleaved inside another
    block = _block(a)
    marker = json.loads((a / "APPENDED").read_text())
    assert data.count(block) == 1
    assert data[marker["offset"] : marker["offset"] + marker["bytes"]] == block
    return data, marker


def test_an_append_alongside_concurrent_writers_stays_contiguous(pair, monkeypatch, tmp_path):
    a, t = pair
    stop = tmp_path / "stop"
    procs = _writers(t, stop)
    real = r0_append._write_block

    def slow(fd, block):  # widen the window so the writers interleave around the block
        time.sleep(0.3)
        real(fd, block)
        time.sleep(0.3)

    monkeypatch.setattr(r0_append, "_write_block", slow)
    try:
        time.sleep(0.2)
        assert _run(a, t) == 0
    finally:
        stop.write_text("x")
        for p in procs:
            assert p.wait(timeout=60) == 0
    data, marker = _check_log(t, a)
    intent = json.loads((a / "APPENDING").read_text())
    assert marker["offset"] > intent["before"]  # others wrote between the size and the block
    assert data[marker["offset"] + marker["bytes"] :].count(b"concurrent-writer") > 0
    writers = [e for e in access_log.read(t.parent) if e["action"] == "concurrent-writer"]
    assert len(writers) >= 4 * 50


def test_a_crash_amid_concurrent_writers_is_recovered_at_the_right_offset(
    pair, monkeypatch, tmp_path
):
    a, t = pair
    stop = tmp_path / "stop"
    procs = _writers(t, stop)
    try:
        time.sleep(0.2)
        with monkeypatch.context() as m:
            _publish_crash(m, "APPENDED")
            with pytest.raises(Crash):
                _run(a, t)
        time.sleep(0.2)
        assert _run(a, t, resume=True) == 0
    finally:
        stop.write_text("x")
        for p in procs:
            assert p.wait(timeout=60) == 0
    _, marker = _check_log(t, a)
    assert marker["resumed"] is True
