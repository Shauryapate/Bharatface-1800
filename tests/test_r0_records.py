"""A113: the shared R0 append verifier - synthetic files only; no real log.

An APPENDED marker is never trusted alone. Every case is checked through the
verifier itself, the append tool (both modes refuse, --verify exits non-zero)
and the A111 erasure blocker.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from bharatface.privacy import access_log, forget, r0_records

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops" / "r0"
sys.path.insert(0, str(OPS))

import r0_abort  # noqa: E402
import r0_append  # noqa: E402

ATTEMPT = "R0a-20261119T101500Z"


class Crash(Exception):
    pass


def _attempt(root: Path, people: int = 3) -> Path:
    a = root / "r0-pending" / ATTEMPT
    a.mkdir(parents=True)
    (a / "access.log").write_text("")
    nonce = r0_records.new_attempt_nonce()  # A114
    details = {"people": people, "attempt_nonce": nonce, "step": "R0a"}
    access_log.record(a, "fusion-embed-mounts", split="train", details=details)
    access_log.record(a, "fusion-embed-start", split="train", details={"pipelines": 1})
    access_log.record(a, "fusion-embed-end", split="train", details={"stores": 1})
    return a


def _nonce(a: Path) -> str:
    return json.loads((a / "access.log").read_bytes().split(b"\n", 1)[0])["details"][
        "attempt_nonce"
    ]


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "private"
    r.mkdir()
    log = r / "access.log"
    log.write_bytes(b'{"action":"earlier"}\n' * 3)
    log.chmod(0o600)
    return r


@pytest.fixture
def appended(root):
    a = _attempt(root)
    assert r0_append.main([str(a), str(root / "access.log")]) == 0
    return a


def _log(root):
    return root / "access.log"


def _not_appended(root, a, problem):
    """The verifier names ``problem``; the tool and A111 refuse; nothing changes."""
    log = _log(root)
    problems = r0_records.verify_appended(a, log)
    assert problems and problem in problems[0], problems
    before = {p.name: p.read_bytes() for p in a.iterdir() if p.is_file() and not p.is_symlink()}
    for mode in ([], ["--resume"]):
        with pytest.raises(SystemExit, match="STOP"):
            r0_append.main([str(a), str(log), *mode])
    with pytest.raises(SystemExit, match="not verified as appended"):
        r0_append.main([str(a), str(log), "--verify"])
    assert any("unresolved" in b for b in forget.r0_blockers(root))
    after = {p.name: p.read_bytes() for p in a.iterdir() if p.is_file() and not p.is_symlink()}
    assert after == before  # nothing repaired or deleted


def _write_marker(a, change):
    m = json.loads((a / "APPENDED").read_text())
    change(m)
    (a / "APPENDED").write_text(json.dumps(m))


# ======================================================================= genuine appends


def test_a_genuine_append_is_verified_everywhere(root, appended):
    assert r0_records.verify_appended(appended, _log(root)) == []
    assert r0_append.main([str(appended), str(_log(root)), "--verify"]) == 0
    assert forget.r0_blockers(root) == []
    for mode in ([], ["--resume"]):
        with pytest.raises(SystemExit, match="already appended \\(verified\\)"):
            r0_append.main([str(appended), str(_log(root)), *mode])


def test_a_resumed_append_is_verified(root, monkeypatch):
    a = _attempt(root)
    real = r0_append.publish

    def crash(path, record):
        if path.name == "APPENDED":
            raise Crash("before the marker")
        return real(path, record)

    with monkeypatch.context() as m:
        m.setattr(r0_append, "publish", crash)
        with pytest.raises(Crash):
            r0_append.main([str(a), str(_log(root))])
    assert r0_records.verify_appended(a, _log(root)) == ["no APPENDED marker"]
    assert r0_append.main([str(a), str(_log(root)), "--resume"]) == 0
    marker = json.loads((a / "APPENDED").read_text())
    assert marker["resumed"] is True and "lines" not in marker
    assert r0_records.verify_appended(a, _log(root)) == []


def test_later_writers_do_not_disturb_verification(root, appended):
    for i in range(20):
        access_log.record(root, "later", details={"i": i})
    assert r0_records.verify_appended(appended, _log(root)) == []


# ======================================================================= missing / malformed intent


def test_a_marker_without_its_intent_is_not_trusted(root, appended):
    os.replace(appended / "APPENDING", root / "moved")
    _not_appended(root, appended, "APPENDED without a valid APPENDING")


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(target=[1]),
        lambda r: r.update(before=True),
        lambda r: r.update(prefix_start=r["before"] + 1),
        lambda r: r.update(payload_sha256="0"),
        lambda r: r.update(trailer="not json\n"),
        lambda r: r.update(block_bytes=0),
        lambda r: r.update(extra=1),
        lambda r: r.pop("trailer"),
    ],
)
def test_a_marker_with_a_malformed_intent_is_not_trusted(root, appended, change):
    record = json.loads((appended / "APPENDING").read_text())
    change(record)
    (appended / "APPENDING").write_text(json.dumps(record))
    _not_appended(root, appended, "APPENDED without a valid APPENDING")


@pytest.mark.parametrize("text", ["{broken", "[]", "null"])
def test_an_unparseable_intent_is_not_trusted(root, appended, text):
    (appended / "APPENDING").write_text(text)
    _not_appended(root, appended, "APPENDED without a valid APPENDING")


# ======================================================================= offset, bytes, log


@pytest.mark.parametrize("delta", [1, -1, -22, 10**6])
def test_a_wrong_offset_is_not_trusted(root, appended, delta):
    _write_marker(appended, lambda m: m.update(offset=m["offset"] + delta))
    problems = r0_records.verify_appended(appended, _log(root))
    assert problems and (
        "offset is outside" in problems[0] or "does not match at the marker offset" in problems[0]
    )
    _not_appended(root, appended, problems[0])


def test_altered_log_bytes_in_the_block_are_not_trusted(root, appended):
    marker = json.loads((appended / "APPENDED").read_text())
    with open(_log(root), "r+b") as f:
        f.seek(marker["offset"] + marker["bytes"] // 2)
        f.write(b"#")  # same size, one byte changed
    _not_appended(root, appended, "does not match at the marker offset")


def test_a_replaced_log_is_not_trusted(root, appended):
    copy = root / "copy.log"
    copy.write_bytes(_log(root).read_bytes())
    copy.chmod(0o600)
    os.replace(copy, _log(root))  # identical bytes, another file
    _not_appended(root, appended, "not the file the attempt was appended to")


def test_a_truncated_missing_or_linked_log_is_not_trusted(root, appended, tmp_path):
    log = _log(root)
    keep = log.read_bytes()
    marker = json.loads((appended / "APPENDED").read_text())
    with open(log, "r+b") as f:
        f.truncate(marker["offset"] + 5)
    _not_appended(root, appended, "offset is outside the appended range")
    with open(log, "r+b") as f:
        f.write(keep)
    assert r0_records.verify_appended(appended, log) == []
    os.link(log, tmp_path / "hard")
    assert r0_records.verify_appended(appended, log) == ["access.log is not a single regular file"]
    (tmp_path / "hard").unlink()
    os.replace(log, tmp_path / "away")
    assert r0_records.verify_appended(appended, log) == ["access.log is missing or a symlink"]
    log.symlink_to(tmp_path / "away")
    assert r0_records.verify_appended(appended, log) == ["access.log is missing or a symlink"]


def test_the_identity_is_checked_on_the_opened_descriptor(root, appended, monkeypatch):
    """TOCTOU: a swap just before the open is caught by fstat of the opened file."""
    log = _log(root)
    copy = root / "copy.log"
    copy.write_bytes(log.read_bytes())
    copy.chmod(0o600)
    real_open = os.open

    def swap_then_open(path, flags, *args):
        if Path(path) == log and not (flags & os.O_WRONLY):
            os.replace(copy, log)
        return real_open(path, flags, *args)

    monkeypatch.setattr(r0_records.os, "open", swap_then_open)
    assert r0_records.verify_appended(appended, log) == [
        "access.log is not the file the attempt was appended to"
    ]


# ================================================================ false and inconsistent markers


def test_a_forged_marker_for_an_attempt_never_appended(root, appended, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    b = _attempt(other, people=4)  # another attempt (own log) never appended here
    for name in ("APPENDING", "APPENDED"):
        (b / name).write_bytes((appended / name).read_bytes())
    _not_appended(other, b, "")  # whatever the first problem, it is not appended
    assert r0_records.verify_appended(b, _log(root)) == [
        "the attempt log changed since it was appended"
    ]


@pytest.mark.parametrize(
    "change, problem",
    [
        (lambda m: m.update(nonce="h" * 16), "nonces differ"),
        (lambda m: m.update(lines=m["lines"] + 1), "line count differs"),
        (lambda m: m.update(bytes=m["bytes"] + 1), "not a valid marker"),
        (lambda m: m.update(payload_sha256="0" * 64), "not a valid marker"),
        (lambda m: m.update(offset=True), "not a valid marker"),
        (lambda m: m.update(resumed=False), "not a valid marker"),
        (lambda m: m.update(extra=1), "not a valid marker"),
    ],
)
def test_an_inconsistent_marker_is_not_trusted(root, appended, change, problem):
    _write_marker(appended, change)
    _not_appended(root, appended, problem)


def test_a_changed_attempt_log_is_not_trusted(root, appended):
    r0_abort.record(appended, "R0a", "run", 1, _nonce(appended))  # still a valid shape
    _not_appended(root, appended, "changed since it was appended")


@pytest.mark.parametrize("draft", ["APPENDING.tmp", "APPENDED.tmp"])
def test_a_leftover_draft_beside_a_marker_is_not_trusted(root, appended, draft):
    (appended / draft).write_text("{}")
    assert r0_records.verify_appended(appended, _log(root)) == ["an unfinished record draft exists"]
    with pytest.raises(SystemExit, match="not verified"):
        r0_append.main([str(appended), str(_log(root)), "--verify"])
    assert forget.r0_blockers(root)


# ======================================================================= safe reads


@pytest.mark.parametrize("name", ["APPENDING", "APPENDED", "access.log"])
def test_symlinked_records_are_never_followed(root, appended, tmp_path, name):
    real = tmp_path / f"real-{name}"
    os.replace(appended / name, real)
    (appended / name).symlink_to(real)  # same bytes behind a link
    assert r0_records.read_regular(appended / name, 1 << 20) is None
    assert r0_records.verify_appended(appended, _log(root))
    assert forget.r0_blockers(root)


@pytest.mark.parametrize("name", ["APPENDING", "APPENDED"])
def test_non_regular_records_are_rejected_without_blocking(root, appended, name):
    os.replace(appended / name, root / f"moved-{name}")
    os.mkfifo(appended / name)  # a reader that followed it would hang
    assert r0_records.load_record(appended / name) is None
    assert r0_records.verify_appended(appended, _log(root))
    assert forget.r0_blockers(root)


def test_hard_linked_records_are_rejected(root, appended, tmp_path):
    os.link(appended / "APPENDED", tmp_path / "linked")
    assert r0_records.load_record(appended / "APPENDED") is None
    assert r0_records.verify_appended(appended, _log(root))


def test_the_attempt_payload_is_bounded(root, tmp_path):
    a = _attempt(root)
    big = (a / "access.log").read_bytes()
    filler = b'{"action":"fusion-embed-start","dataset_read":false,"split":"train"}\n'
    big = filler * (r0_records.MAX_PAYLOAD_BYTES // len(filler) + 1) + big
    (a / "access.log").write_bytes(big)
    assert r0_records.read_payload(a / "access.log") is None
    with pytest.raises(SystemExit, match="larger than"):
        r0_append.main([str(a), str(_log(root))])
    assert not (a / "APPENDING").exists()


def test_records_are_bounded(root, appended):
    (appended / "APPENDED").write_text(" " * (r0_records.MAX_RECORD_BYTES + 1) + "{}")
    assert r0_records.load_record(appended / "APPENDED") is None
    _not_appended(root, appended, "not a valid marker")


def test_read_regular_never_reads_beyond_its_limit(tmp_path):
    f = tmp_path / "f"
    f.write_bytes(b"x" * 100)
    assert r0_records.read_regular(f, 100) == b"x" * 100
    assert r0_records.read_regular(f, 99) is None
    assert r0_records.read_regular(tmp_path, 100) is None  # a folder
    assert r0_records.read_regular(tmp_path / "missing", 100) is None


# ================================================================== modes and the attempt folder


def test_verify_refuses_while_an_append_holds_the_lock(root):
    a = _attempt(root)
    driver = (
        "import sys, time; sys.path.insert(0, sys.argv[1]); import r0_append\n"
        "def pause(fd, block):\n    print('paused', flush=True); time.sleep(120)\n"
        "r0_append._write_block = pause\nr0_append.main(sys.argv[2:])\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-I", "-c", driver, str(OPS), str(a), str(_log(root))],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout.readline().strip() == "paused"
        with pytest.raises(SystemExit, match="is running"):
            r0_append.main([str(a), str(_log(root)), "--verify"])
    finally:
        child.kill()
        child.wait()


def test_verify_needs_an_attempt_folder_and_never_writes(root, appended, tmp_path):
    before = {p.name: p.read_bytes() for p in appended.iterdir()}
    log_before = _log(root).read_bytes()
    assert r0_append.main([str(appended), str(_log(root)), "--verify"]) == 0
    assert {p.name: p.read_bytes() for p in appended.iterdir()} == before
    assert _log(root).read_bytes() == log_before
    with pytest.raises(SystemExit):
        r0_append.main([str(appended), str(_log(root)), "--verify", "--resume"])
    assert r0_records.verify_appended(tmp_path / ATTEMPT, _log(root)) == [
        "the attempt folder is missing"
    ]
    assert r0_records.verify_appended(tmp_path / "missing", _log(root)) == [
        "the attempt folder name is not an R0 attempt"
    ]


def test_verify_runs_under_isolated_mode(root, appended):
    run = [sys.executable, "-I", str(OPS / "r0_append.py"), str(appended), str(_log(root))]
    ok = subprocess.run([*run, "--verify"], capture_output=True, text=True, cwd="/")
    assert ok.returncode == 0 and "verified as appended" in ok.stdout
    _write_marker(appended, lambda m: m.update(offset=m["offset"] + 1))
    bad = subprocess.run([*run, "--verify"], capture_output=True, text=True, cwd="/")
    assert bad.returncode == 1 and "not verified as appended" in bad.stderr


# ======================================================================= every crash point


@pytest.mark.parametrize("point", ["_write_block", "publish-marker", "marker-rename"])
def test_intermediate_crash_states_are_unverified_until_recovered(root, monkeypatch, point):
    a = _attempt(root)
    log = _log(root)
    with monkeypatch.context() as m:
        if point == "_write_block":
            m.setattr(r0_append, "_write_block", lambda fd, b: (_ for _ in ()).throw(Crash()))
        elif point == "publish-marker":
            real = r0_append.publish
            m.setattr(
                r0_append,
                "publish",
                lambda p, r: (_ for _ in ()).throw(Crash()) if p.name == "APPENDED" else real(p, r),
            )
        else:
            real = r0_append._rename
            m.setattr(
                r0_append,
                "_rename",
                lambda s, d: (_ for _ in ()).throw(Crash()) if d.name == "APPENDED" else real(s, d),
            )
        with pytest.raises(Crash):
            r0_append.main([str(a), str(log)])
    assert r0_records.verify_appended(a, log)  # not appended yet
    assert forget.r0_blockers(root)
    assert r0_append.main([str(a), str(log), "--resume"]) == 0
    if point == "_write_block":
        assert r0_records.verify_appended(a, log)
        assert r0_append.main([str(a), str(log)]) == 0
    assert r0_records.verify_appended(a, log) == []
    assert forget.r0_blockers(root) == []
