"""A114: R0 attempt identity - synthetic files only; no Docker, no real log.

Every attempt log carries one 128-bit attempt nonce in its first line, so no two
attempt logs are alike; APPENDING names its attempt folder and the trailer's step
must match it, so neither copied records nor a whole copied folder verify; and
only the two accepted attempt-log shapes are appended. A mount-derivation
failure leaves a valid aborted line that can be appended and resolves A111.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from bharatface.privacy import access_log, forget
from bharatface.privacy import r0_records as rec

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops" / "r0"
sys.path.insert(0, str(OPS))

import r0_abort  # noqa: E402
import r0_append  # noqa: E402

A = "R0a-20261119T101500Z"
NEXT = "R0a-20261119T101501Z"
B = "R0b-20261119T101500Z"


class Crash(Exception):
    pass


class _Frozen(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 11, 19, 10, 15, 0, tzinfo=UTC)


def _attempt(root: Path, name: str = A, people: int = 3) -> Path:
    """A finished attempt exactly as the runbook writes it (mounts line first)."""
    a = root / "r0-pending" / name
    a.mkdir(parents=True)
    (a / "access.log").write_text("")
    details = {"people": people, "attempt_nonce": rec.new_attempt_nonce(), "step": name[:3]}
    access_log.record(a, "fusion-embed-mounts", split="train", details=details)
    access_log.record(a, "fusion-embed-start", split="train", details={"pipelines": 1})
    access_log.record(a, "fusion-embed-end", split="train", details={"stores": 1})
    return a


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "private"
    r.mkdir()
    log = r / "access.log"
    log.write_bytes(b'{"action":"earlier"}\n' * 3)
    log.chmod(0o600)
    return r


def _log(root: Path) -> Path:
    return root / "access.log"


def _append(a: Path, log: Path) -> Path:
    assert r0_append.main([str(a), str(log)]) == 0
    return a


def _refused_everywhere(root: Path, a: Path, problem: str) -> None:
    """The verifier names ``problem``; --verify fails; append refuses; A111 blocks."""
    log = _log(root)
    problems = rec.verify_appended(a, log)
    assert problems and problems[0] == problem, problems
    before = log.read_bytes()
    with pytest.raises(SystemExit, match="not verified as appended"):
        r0_append.main([str(a), str(log), "--verify"])
    with pytest.raises(SystemExit, match="STOP"):
        r0_append.main([str(a), str(log)])
    assert log.read_bytes() == before
    if a.parent == root / "r0-pending":
        assert f"the R0 attempt '{a.name}' is unresolved (log not appended)" in (
            forget.r0_blockers(root)
        )


# ======================================================================= nonces


def test_ten_thousand_attempt_nonces_are_distinct_and_well_formed():
    nonces = [rec.new_attempt_nonce() for _ in range(10_000)]
    assert len(set(nonces)) == 10_000
    assert all(len(n) == 32 and set(n) <= set(rec.NONCE_ALPHABET) for n in nonces)
    assert all(rec.ATTEMPT_NONCE.fullmatch(n) for n in nonces)
    assert rec.ATTEMPT_NONCE_CHARS * 4 == 128  # 16 letters: 4 bits each
    assert len(set(rec.NONCE_ALPHABET)) == 16
    assert not set(rec.NONCE_ALPHABET) & set("0123456789abcdef")  # no digit, no hex
    seen = set("".join(nonces))
    assert seen == set(rec.NONCE_ALPHABET)  # every letter is used


def test_the_access_log_scrubber_keeps_an_attempt_nonce_intact(tmp_path):
    nonce = rec.new_attempt_nonce()
    line = access_log.record(tmp_path, "fusion-embed-mounts", details={"attempt_nonce": nonce})
    assert json.loads(line)["details"]["attempt_nonce"] == nonce


def test_same_step_process_and_second_attempts_get_different_logs(tmp_path, monkeypatch):
    """Before A114 these two logs were byte-identical; now only the nonce differs."""
    monkeypatch.setattr(access_log, "datetime", _Frozen)
    logs = []
    for k in range(2):
        a = _attempt(tmp_path / f"private-{k}")  # same name, step, process, second, details
        logs.append((a / "access.log").read_bytes())
    assert logs[0] != logs[1]
    nonces = [json.loads(log.split(b"\n", 1)[0])["details"]["attempt_nonce"] for log in logs]
    assert nonces[0] != nonces[1]
    stripped = [log.replace(n.encode(), b"N") for log, n in zip(logs, nonces, strict=True)]
    assert stripped[0] == stripped[1]  # the nonce is what keeps them apart


def test_trailer_nonces_differ_between_appends(root):
    a = _append(_attempt(root, A), _log(root))
    b = _append(_attempt(root, B), _log(root))
    trailers = [json.loads(json.loads((x / "APPENDING").read_text())["trailer"]) for x in (a, b)]
    assert trailers[0]["details"]["nonce"] != trailers[1]["details"]["nonce"]
    assert [t["details"]["step"] for t in trailers] == ["R0a", "R0b"]
    for x in (a, b):
        assert json.loads((x / "APPENDING").read_text())["attempt"] == x.name
        assert rec.verify_appended(x, _log(root)) == []
    assert forget.r0_blockers(root) == []


# ======================================================================= copies


def test_records_copied_to_a_same_named_attempt_are_rejected(root, tmp_path, monkeypatch):
    """Same folder name (another private root), same process and second, same
    details: A's records never verify B, whose log differs by its nonce."""
    monkeypatch.setattr(access_log, "datetime", _Frozen)
    a = _append(_attempt(root), _log(root))
    other = tmp_path / "other"
    b = _attempt(other)  # never appended
    for name in ("APPENDING", "APPENDED"):
        shutil.copyfile(a / name, b / name)
    _refused_everywhere(root, b, "the attempt log changed since it was appended")
    assert rec.verify_appended(a, _log(root)) == []  # A itself is unaffected


def test_a_whole_attempt_folder_copied_under_another_name_is_rejected(root):
    a = _append(_attempt(root), _log(root))
    copy = root / "r0-pending" / NEXT
    shutil.copytree(a, copy)
    _refused_everywhere(root, copy, "APPENDING belongs to another attempt folder")
    assert rec.verify_appended(a, _log(root)) == []


def test_records_copied_into_another_steps_folder_are_rejected(root):
    a = _append(_attempt(root), _log(root))
    b = _attempt(root, B)  # its own log, never appended
    for name in ("APPENDING", "APPENDED"):
        shutil.copyfile(a / name, b / name)
    _refused_everywhere(root, b, "APPENDING belongs to another attempt folder")


def test_a_forged_attempt_name_still_meets_the_trailer_step(root):
    """An R0a folder copied as R0b with APPENDING's name edited: the trailer's step
    and the aborted lines' step still belong to R0a."""
    a = _append(_attempt(root), _log(root))
    b = root / "r0-pending" / B
    shutil.copytree(a, b)
    intent = json.loads((b / "APPENDING").read_text())
    intent["attempt"] = B
    (b / "APPENDING").write_text(json.dumps(intent))
    _refused_everywhere(root, b, "the trailer step differs from the attempt folder")


def test_an_intent_naming_another_folder_is_rejected(root):
    a = _append(_attempt(root), _log(root))
    intent = json.loads((a / "APPENDING").read_text())
    intent["attempt"] = NEXT
    (a / "APPENDING").write_text(json.dumps(intent))
    _refused_everywhere(root, a, "APPENDING belongs to another attempt folder")


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.pop("attempt"),  # a pre-A114 intent
        lambda r: r.update(attempt="R0c-20261119T101500Z"),
        lambda r: r.update(attempt="../R0a-20261119T101500Z"),
        lambda r: r.update(attempt=7),
        lambda r: r.update(trailer=r["trailer"].replace('"step":"R0a"', '"step":"R0x"')),
        lambda r: r.update(trailer=r["trailer"].replace('"lines":3', '"lines":true')),
        lambda r: r.update(trailer=r["trailer"].replace('"nonce":', '"extra":1,"nonce":')),
        lambda r: r.update(trailer=r["trailer"] + "\n"),
    ],
)
def test_intent_identity_fields_are_strict(root, change):
    a = _append(_attempt(root), _log(root))
    intent = json.loads((a / "APPENDING").read_text())
    change(intent)
    (a / "APPENDING").write_text(json.dumps(intent))
    _refused_everywhere(root, a, "APPENDED without a valid APPENDING")


def test_a_trailer_count_that_disagrees_with_the_log_is_rejected(root):
    a = _append(_attempt(root), _log(root))
    intent = json.loads((a / "APPENDING").read_text())
    intent["trailer"] = intent["trailer"].replace('"lines":3', '"lines":4')
    (a / "APPENDING").write_text(json.dumps(intent))
    _refused_everywhere(root, a, "the attempt log changed since it was appended")


def test_resume_refuses_records_from_another_folder(root, monkeypatch):
    a = _attempt(root)
    with monkeypatch.context() as m:
        m.setattr(r0_append, "_write_block", lambda fd, block: (_ for _ in ()).throw(Crash()))
        with pytest.raises(Crash):
            r0_append.main([str(a), str(_log(root))])
    copy = root / "r0-pending" / NEXT
    shutil.copytree(a, copy)
    with pytest.raises(SystemExit, match="belongs to another attempt folder; owner decision"):
        r0_append.main([str(copy), str(_log(root)), "--resume"])
    assert sorted(p.name for p in copy.iterdir()) == ["APPENDING", "access.log"]


# ======================================================================= log shapes

NONCE = "g" * 32
OTHER_NONCE = "h" * 32


def _line(action: str, **details) -> bytes:
    entry = {
        "at": "2026-11-19T10:15:00+00:00",
        "action": action,
        "dataset_read": False,
        "split": "train",
        "pid_of_process": 1,
        "details": details,
    }
    return (json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n").encode()


def M(nonce=NONCE, step="R0a", **kw):
    return _line("fusion-embed-mounts", people=3, attempt_nonce=nonce, step=step, **kw)


S = _line("fusion-embed-start", pipelines=1)
E = _line("fusion-embed-end", stores=1)


def AB(stage="run", nonce=NONCE, step="R0a", exit_status=1, **kw):
    return _line(
        "fusion-embed-aborted",
        step=step,
        stage=stage,
        exit_status=exit_status,
        attempt_nonce=nonce,
        **kw,
    )


VALID = {
    "M S E": M() + S + E,
    "M S E A": M() + S + E + AB(),
    "M S A": M() + S + AB(),
    "M A (mounts)": M() + AB("mounts"),
    "M A (run)": M() + AB("run"),
    "A (mounts)": AB("mounts"),
}

INVALID = {
    # missing events or nonce
    "no mounts line": S + E,
    "mounts without a nonce": _line("fusion-embed-mounts", people=3) + S + E,
    "aborted without a nonce": M()
    + _line("fusion-embed-aborted", step="R0a", stage="run", exit_status=1),
    # malformed nonces
    "nonce too short": M("g" * 31) + S + E,
    "nonce too long": M("g" * 33) + S + E,
    "a 64-bit trailer-sized nonce": M("g" * 16) + S + E,
    "nonce with a hex letter": M("a" + "g" * 31) + S + E,
    "nonce in upper case": M("G" * 32) + S + E,
    "nonce not a string": M(7) + S + E,
    # duplicated
    "two mounts lines": M() + M() + S + E,
    "two start lines": M() + S + S + E,
    "two end lines": M() + S + E + E,
    "two aborted lines": M() + AB() + AB(),
    "two lone aborted lines": AB("mounts") + AB("mounts"),
    "a duplicate nonce key": M().replace(
        b'"attempt_nonce"', b'"attempt_nonce":"' + b"h" * 32 + b'","attempt_nonce"'
    ),
    # mismatched
    "aborted nonce differs": M() + S + AB(nonce=OTHER_NONCE),
    "aborted step is the other step": M() + S + AB(step="R0b"),
    # misplaced
    "nonce on the start line": M()
    + _line("fusion-embed-start", pipelines=1, attempt_nonce=NONCE)
    + E,
    "nonce on the end line": M() + S + _line("fusion-embed-end", stores=1, attempt_nonce=NONCE),
    # out of order
    "start before mounts": S + M() + E,
    "end without start": M() + E,
    "aborted before end": M() + S + AB() + E,
    "mounts after aborted": AB("mounts") + M() + S + E,
    "a lone aborted line with stage run": AB("run"),
    "stage mounts after start": M() + S + AB("mounts"),
    # malformed aborted lines
    "aborted exit status zero": M() + S + AB(exit_status=0),
    "aborted exit status true": M() + S + AB(exit_status=True),
    "aborted with an extra key": M() + S + AB(extra=1),
    "aborted with an unknown stage": M() + S + AB("later"),
    "details not an object": M() + S + E.replace(b'{"stores":1}', b"[1]"),
}


@pytest.mark.parametrize("payload", VALID.values(), ids=VALID.keys())
def test_the_accepted_shapes(payload):
    assert rec.payload_problems(payload, "R0a") == []


@pytest.mark.parametrize("payload", INVALID.values(), ids=INVALID.keys())
def test_every_other_shape_is_rejected_by_the_rule_and_the_append_tool(root, payload):
    assert rec.payload_problems(payload, "R0a"), "accepted"
    a = root / "r0-pending" / A
    a.mkdir(parents=True)
    (a / "access.log").write_bytes(payload)
    before = _log(root).read_bytes()
    with pytest.raises(SystemExit, match="STOP"):
        r0_append.main([str(a), str(_log(root))])
    assert _log(root).read_bytes() == before
    assert sorted(p.name for p in a.iterdir()) == ["access.log"]
    assert forget.r0_blockers(root)  # stays unresolved


def test_a_valid_shape_in_the_wrong_steps_folder_is_rejected(root):
    a = root / "r0-pending" / B
    a.mkdir(parents=True)
    (a / "access.log").write_bytes(VALID["M S A"])  # its aborted line names R0a
    with pytest.raises(SystemExit, match="another step than this attempt"):
        r0_append.main([str(a), str(_log(root))])


# ======================================================================= concurrency


def test_two_attempts_appended_concurrently_each_verify_only_themselves(root):
    attempts = [_attempt(root, A), _attempt(root, B)]
    tool = [sys.executable, "-I", str(OPS / "r0_append.py")]
    procs = [  # two real processes, started together, appending to one log
        subprocess.Popen([*tool, str(a), str(_log(root))], cwd="/", stderr=subprocess.PIPE)
        for a in attempts
    ]
    assert [p.wait(timeout=60) for p in procs] == [0, 0], [p.stderr.read() for p in procs]
    data = _log(root).read_bytes()
    for line in data.splitlines():
        json.loads(line)
    for a in attempts:
        block = (a / "access.log").read_bytes() + json.loads((a / "APPENDING").read_text())[
            "trailer"
        ].encode()
        assert data.count(block) == 1
        assert rec.verify_appended(a, _log(root)) == []
    assert forget.r0_blockers(root) == []


def test_resume_finds_its_own_block_after_another_attempts_append(root, monkeypatch):
    a, b = _attempt(root, A), _attempt(root, B)
    real = r0_append._write_block

    def write_then_crash(fd, block):
        real(fd, block)
        raise Crash("after the write")

    with monkeypatch.context() as m:
        m.setattr(r0_append, "_write_block", write_then_crash)
        with pytest.raises(Crash):
            r0_append.main([str(a), str(_log(root))])
    _append(b, _log(root))  # B lands after A's block
    assert rec.verify_appended(a, _log(root)) == ["no APPENDED marker"]
    assert r0_append.main([str(a), str(_log(root)), "--resume"]) == 0
    marker = json.loads((a / "APPENDED").read_text())
    assert marker["resumed"] is True
    assert marker["offset"] < json.loads((b / "APPENDED").read_text())["offset"]
    for x in (a, b):
        assert rec.verify_appended(x, _log(root)) == []
    assert forget.r0_blockers(root) == []


# ======================================================================= mount failures


def _failed_mounts(root: Path, name: str = A) -> tuple[Path, str]:
    a = root / "r0-pending" / name
    a.mkdir(parents=True)
    (a / "access.log").write_text("")
    nonce = rec.new_attempt_nonce()
    r0_abort.record(a, name[:3], "mounts", 1, nonce)
    return a, nonce


def test_a_mount_failure_is_recorded_appended_and_resolves_a111(root):
    a, nonce = _failed_mounts(root)
    [entry] = access_log.read(a)
    assert entry["action"] == "fusion-embed-aborted" and entry["split"] == "train"
    assert entry["details"] == {
        "step": "R0a",
        "stage": "mounts",
        "exit_status": 1,
        "attempt_nonce": nonce,
    }
    assert forget.r0_blockers(root) == [f"the R0 attempt '{A}' is unresolved (log not appended)"]
    _append(a, _log(root))
    assert rec.verify_appended(a, _log(root)) == []
    assert r0_append.main([str(a), str(_log(root)), "--verify"]) == 0
    assert forget.r0_blockers(root) == []


def test_a_mount_failure_after_the_mounts_line_is_appendable(root):
    a = root / "r0-pending" / A
    a.mkdir(parents=True)
    (a / "access.log").write_text("")
    nonce = rec.new_attempt_nonce()
    access_log.record(
        a,
        "fusion-embed-mounts",
        split="train",
        details={"people": 3, "attempt_nonce": nonce, "step": "R0a"},
    )
    r0_abort.record(a, "R0a", "mounts", 1, nonce)  # e.g. a mount-count mismatch
    _append(a, _log(root))
    assert forget.r0_blockers(root) == []


@pytest.mark.parametrize(
    "args, match",
    [
        (("R0b", "mounts", 1, None), "step does not match"),
        (("R0a", "later", 1, None), "the stage is not one of"),
        (("R0a", "mounts", 0, None), "not a failure status"),
        (("R0a", "mounts", True, None), "not a failure status"),
        (("R0a", "mounts", 1, "g" * 31), "nonce is malformed"),
        (("R0a", "run", 1, None), "would not make an appendable"),  # lone run abort
    ],
)
def test_the_abort_writer_refuses_bad_input_and_writes_nothing(tmp_path, args, match):
    a = tmp_path / A
    a.mkdir()
    (a / "access.log").write_text("")
    step, stage, status, nonce = args
    with pytest.raises(SystemExit, match=match):
        r0_abort.record(a, step, stage, status, nonce or rec.new_attempt_nonce())
    assert (a / "access.log").read_bytes() == b""


def test_the_abort_writer_refuses_a_mismatched_nonce_and_unsafe_logs(tmp_path):
    a = tmp_path / A
    a.mkdir()
    (a / "access.log").write_text("")
    access_log.record(
        a,
        "fusion-embed-mounts",
        split="train",
        details={"attempt_nonce": rec.new_attempt_nonce(), "step": "R0a"},
    )
    before = (a / "access.log").read_bytes()
    with pytest.raises(SystemExit, match="would not make an appendable"):
        r0_abort.record(a, "R0a", "mounts", 1, rec.new_attempt_nonce())
    assert (a / "access.log").read_bytes() == before
    b = tmp_path / B
    b.mkdir()
    with pytest.raises(SystemExit, match="missing, a symlink"):
        r0_abort.record(b, "R0b", "mounts", 1, rec.new_attempt_nonce())
    assert not (b / "access.log").exists()  # never created
    (tmp_path / "elsewhere").write_text("")
    (b / "access.log").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(SystemExit, match="missing, a symlink"):
        r0_abort.record(b, "R0b", "mounts", 1, rec.new_attempt_nonce())
    assert (tmp_path / "elsewhere").read_text() == ""


def test_the_abort_writer_runs_under_isolated_mode(tmp_path):
    a = tmp_path / A
    a.mkdir()
    (a / "access.log").write_text("")
    nonce = rec.new_attempt_nonce()
    run = [sys.executable, "-I", str(OPS / "r0_abort.py"), str(a), "R0a", "mounts", "1", nonce]
    r = subprocess.run(run, capture_output=True, text=True, cwd="/")
    assert r.returncode == 0, r.stderr
    assert rec.payload_problems((a / "access.log").read_bytes(), "R0a") == []
    r = subprocess.run(run, capture_output=True, text=True, cwd="/")
    assert r.returncode == 1 and "STOP" in r.stderr  # a second abort would break the shape


# ======================================================================= the step script


@pytest.mark.skipif(
    not (ROOT / ".venv" / "bin" / "python").exists(),
    reason="the runbook scripts run on the host with the repository's .venv",
)
def test_the_step_script_records_a_mount_failure_without_docker(tmp_path):
    """r0-step.sh on a synthetic rehearsal world whose crop folders are symlinks:
    mount derivation fails, an aborted line is recorded, and Docker is never called
    (a stub that would record a call stands in front of it on PATH)."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    called = tmp_path / "docker-called"
    # A119: a rehearsal inspects its image first; any other call (run, ps) is recorded
    (stubs / "docker").write_text(
        '#!/bin/sh\nif [ "$1" = --context ]; then shift 2; fi\n'
        'if [ "$1" = image ]; then echo "$5"; exit 0; fi\n'
        f"echo called > '{called}'\nexit 99\n"
    )
    (stubs / "pgrep").write_text("#!/bin/sh\nexit 1\n")  # quiet_check: nothing else running
    for f in stubs.iterdir():
        f.chmod(0o700)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("R0_", "BF_", "LD_"))}
    env["PATH"] = f"{stubs}:{env.get('PATH', '/usr/bin:/bin')}"

    w = tmp_path / "rehearsal"
    setup = [OPS / "r0-rehearsal-setup.sh", "--train", "12", "--val", "8", "--test", "4"]
    r = subprocess.run(
        ["bash", *map(str, setup), "--punches", "4"],
        capture_output=True,
        text=True,
        env={**env, "R0_REHEARSAL_DIR": str(w)},
    )
    assert r.returncode == 0, r.stderr
    crops = w / "private" / "crops"
    moved = tmp_path / "moved"
    moved.mkdir()
    for d in sorted(crops.iterdir()):  # synthetic folders only
        os.replace(d, moved / d.name)
        d.symlink_to(moved / d.name, target_is_directory=True)

    step = {**env, "R0_IMAGE_ID": "sha256:" + "0" * 64, "R0_REHEARSAL_DIR": str(w)}
    r = subprocess.run(
        ["bash", str(OPS / "r0-step.sh"), "rehearsal", "sface"],
        capture_output=True,
        text=True,
        env=step,
    )
    assert r.returncode == 1 and "mount derivation failed before Docker" in r.stderr, r.stderr
    assert not called.exists()
    [a] = sorted((w / "pending").glob("R0a-*"))
    assert sorted(p.name for p in a.iterdir()) == ["access.log"]
    [entry] = access_log.read(a)
    assert entry["action"] == "fusion-embed-aborted"
    assert entry["details"]["stage"] == "mounts" and entry["details"]["step"] == "R0a"
    assert rec.ATTEMPT_NONCE.fullmatch(entry["details"]["attempt_nonce"])

    log = w / "private" / "access.log"
    assert rec.verify_appended(a, log) == ["no APPENDED marker"]
    _append(a, log)
    run = [sys.executable, "-I", str(OPS / "r0_append.py"), str(a), str(log), "--verify"]
    assert subprocess.run(run, capture_output=True, cwd="/").returncode == 0
