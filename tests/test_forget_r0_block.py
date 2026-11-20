"""A111: erasure is refused while embedding output it could not fully erase exists.

Synthetic folders only. Every refusal must leave the private folder unchanged,
and no blocker may name a folder that could be a person's id. An R0 attempt is
resolved only by a genuine append that the shared A113 verifier re-proves in
access.log; a file named APPENDED is never enough.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from bharatface.cli import main
from bharatface.privacy import access_log, forget, r0_records
from bharatface.store import embeddings as store
from bharatface.studies import plan_rq6

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops" / "r0"))
import r0_abort  # noqa: E402
import r0_append  # noqa: E402

PID = "a" * 16
OTHER = "b" * 16
SFACE, ARC = "sface__scrfd__train", "arcface_r50__scrfd__train"
ATTEMPT = "R0a-20261119T101500Z"


class Crash(Exception):
    pass


def _attempt(root, final="fusion-embed-end"):
    """A finished synthetic R0 attempt folder with its own attempt log."""
    a = root / "r0-pending" / ATTEMPT
    a.mkdir(parents=True)
    (a / "access.log").write_text("")
    nonce = r0_records.new_attempt_nonce()  # A114
    details = {"people": 3, "attempt_nonce": nonce, "step": "R0a"}
    access_log.record(a, "fusion-embed-mounts", split="train", details=details)
    access_log.record(a, "fusion-embed-start", split="train", details={"pipelines": 1})
    if final == "fusion-embed-aborted":
        r0_abort.record(a, "R0a", "run", 1, nonce)
    else:
        access_log.record(a, final, split="train", details={"stores": 1})
    return a


def _log(root):
    log = root / "access.log"
    if not log.exists():
        log.write_text("")
    log.chmod(0o600)
    return log


def _append(root, a):
    """A genuine append through ops/r0/r0_append.py (A112), as the runbook does it."""
    assert r0_append.main([str(a), str(_log(root))]) == 0
    return a


def _appended(root):
    return _append(root, _attempt(root))


def _valid_store(root, name, rows=((f"img-{PID}-1", PID, "punch"), ("img-x-2", OTHER, "punch"))):
    directory = root / "embeddings" / name
    directory.mkdir(parents=True)
    index = pa.Table.from_pylist(
        [{"image_id": i, "pid": p, "role": r} for i, p, r in rows], schema=store.INDEX_SCHEMA
    )
    store._atomic_save_array(directory / "vectors.npy", np.ones((len(rows), 4), np.float16))
    store._atomic_write_table(directory / "index.parquet", index)
    store._atomic_write_json(directory / "meta.json", {"rows": len(rows)})
    return directory


def _files(root, name, names):
    directory = root / "embeddings" / name
    directory.mkdir(parents=True)
    for n in names:
        (directory / n).write_bytes(b"synthetic")
    return directory


def _snapshot(root):
    out = {}
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        if p.is_symlink():
            out[rel] = ("link", os.readlink(p))
        elif p.is_file():
            try:
                out[rel] = (p.stat().st_mode, p.read_bytes())
            except PermissionError:
                out[rel] = (p.stat().st_mode, None)
        else:
            out[rel] = ("dir", p.stat().st_mode)
    return out


def _refused(root, match):
    before = _snapshot(root)
    with pytest.raises(forget.ErasureBlocked, match=match):
        forget.forget(root, PID, confirm=True)
    assert _snapshot(root) == before  # nothing changed, nothing logged


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "private"
    r.mkdir()
    return r


# ----------------------------------------------------------------------- constants


def test_the_store_names_and_attempt_names_match_r0():
    cfg = plan_rq6.load_training()
    assert {SFACE, ARC} == {cfg["stores"][p]["directory"] for p in cfg["pipelines"]}
    assert forget.R0_ATTEMPT.fullmatch(ATTEMPT)
    assert not forget.R0_ATTEMPT.fullmatch(PID)


# ----------------------------------------------------------------------- partial / corrupt


@pytest.mark.parametrize(
    "names",
    [
        ["vectors.npy"],
        ["index.parquet"],
        ["meta.json"],
        ["vectors.npy", "index.parquet"],
        ["vectors.npy.tmp"],
        ["index.parquet", "meta.json", "vectors.npy", "meta.json.tmp"],
    ],
)
def test_a_partial_store_blocks_and_is_left_alone(root, names):
    _files(root, ARC, names)
    _refused(root, f"embeddings/{ARC} is partial")


@pytest.mark.parametrize("damage", ["rows", "meta_json", "vectors", "index"])
def test_a_corrupt_complete_store_blocks(root, damage):
    d = _valid_store(root, SFACE)
    if damage == "rows":
        (d / "meta.json").write_text(json.dumps({"rows": 7}))
    elif damage == "meta_json":
        (d / "meta.json").write_text("{not json")
    elif damage == "vectors":
        (d / "vectors.npy").write_bytes(b"\x93NUMPY truncated")
    else:
        (d / "index.parquet").write_bytes(b"PAR1 truncated")
    _refused(root, "unreadable or inconsistent")


def test_an_unreadable_store_file_blocks(root):
    d = _valid_store(root, SFACE)
    (d / "index.parquet").chmod(0)
    try:
        _refused(root, "unreadable or inconsistent")
    finally:
        (d / "index.parquet").chmod(0o600)


def test_an_unlistable_store_folder_blocks(root):
    d = _valid_store(root, SFACE)
    d.chmod(0)
    try:
        assert forget.r0_blockers(root) == [f"embeddings/{SFACE} cannot be listed"]
        with pytest.raises(forget.ErasureBlocked):
            forget.forget(root, PID, confirm=True)
    finally:
        d.chmod(0o700)


# ----------------------------------------------------------------------- symlinks


def test_a_symlinked_store_folder_blocks(root, tmp_path):
    real = _valid_store(tmp_path / "elsewhere", SFACE)
    (root / "embeddings").mkdir()
    (root / "embeddings" / SFACE).symlink_to(real, target_is_directory=True)
    _refused(root, "is a symlink")


def test_a_symlinked_store_file_blocks(root, tmp_path):
    d = _valid_store(root, SFACE)
    other = tmp_path / "v.npy"
    other.write_bytes((d / "vectors.npy").read_bytes())
    (d / "vectors.npy").unlink()
    (d / "vectors.npy").symlink_to(other)
    _refused(root, "contains a symlink")


def test_symlinked_embeddings_or_pending_folders_block(root, tmp_path):
    (tmp_path / "e").mkdir()
    (root / "embeddings").symlink_to(tmp_path / "e", target_is_directory=True)
    assert forget.r0_blockers(root) == ["embeddings/ is a symlink"]
    (root / "embeddings").unlink()
    (root / "r0-pending").symlink_to(tmp_path / "e", target_is_directory=True)
    assert forget.r0_blockers(root) == ["r0-pending is a symlink"]


# ----------------------------------------------------------------------- names erasure skips


def test_a_store_copy_erasure_would_not_visit_blocks_without_naming_it(root):
    _valid_store(root, PID)  # a folder whose name could be a person's id
    blockers = forget.r0_blockers(root)
    assert blockers == ["a folder in embeddings/ holds a store that erasure would not visit"]
    assert PID not in json.dumps(blockers)
    _refused(root, "would not visit")


def test_a_partial_copy_with_a_pid_like_name_is_not_named(root):
    _files(root, OTHER, ["vectors.npy"])
    assert forget.r0_blockers(root) == ["a folder in embeddings/ is partial"]


# ----------------------------------------------------------------------- r0-pending


def test_quarantine_and_attempt_states(root):
    q = root / "r0-pending" / "quarantine"
    q.mkdir(parents=True)
    assert forget.r0_blockers(root) == []  # an empty quarantine does not block
    (q / f"{SFACE}-20261119T101500Z").mkdir()
    (q / f"{SFACE}-20261119T101500Z" / "vectors.npy").write_bytes(b"synthetic")
    _refused(root, "a quarantined training store exists")


@pytest.mark.parametrize(
    "contents",
    [
        [],  # R0 running or finished but not appended
        ["APPENDING"],  # an append was interrupted
        ["APPENDING.void-2026-11-19T101500+0000"],  # set aside, not yet re-appended
        ["APPENDED"],  # a false marker alone
        ["APPENDING", "APPENDED"],  # false records
    ],
)
def test_attempt_folders_block_until_genuinely_appended(root, contents):
    a = _attempt(root)
    for name in contents:
        (a / name).write_text("{}")
    _refused(root, f"the R0 attempt '{ATTEMPT}' is unresolved")


def test_a_genuine_verified_append_resolves_the_attempt(root):
    _appended(root)
    assert forget.r0_blockers(root) == []


def _replace_log(root, a):
    log = root / "access.log"
    copy = root / "copy.log"
    copy.write_bytes(log.read_bytes())
    copy.chmod(0o600)
    os.replace(copy, log)  # identical bytes, another file


def _alter_block(root, a):
    marker = json.loads((a / "APPENDED").read_text())
    with open(root / "access.log", "r+b") as f:
        f.seek(marker["offset"] + 2)
        f.write(b"X")


def _shift_offset(root, a):
    marker = json.loads((a / "APPENDED").read_text())
    marker["offset"] += 1
    (a / "APPENDED").write_text(json.dumps(marker))


def _drop_intent(root, a):
    os.replace(a / "APPENDING", root / "moved-intent")


def _break_intent(root, a):
    (a / "APPENDING").write_text("{broken")


@pytest.mark.parametrize(
    "tamper", [_replace_log, _alter_block, _shift_offset, _drop_intent, _break_intent]
)
def test_a_false_or_damaged_append_record_keeps_erasure_blocked(root, tamper):
    a = _appended(root)
    assert forget.r0_blockers(root) == []
    tamper(root, a)
    _refused(root, f"the R0 attempt '{ATTEMPT}' is unresolved")


def test_a_forged_marker_for_an_attempt_never_appended_keeps_erasure_blocked(root):
    a = _appended(root)
    marker = json.loads((a / "APPENDED").read_text())
    log = root / "access.log"
    log.chmod(0o600)
    log.write_bytes(b"")  # the block is gone; the records claim it is there
    os.replace(log, root / "old.log")
    _log(root)
    intent = json.loads((a / "APPENDING").read_text())
    st = os.stat(root / "access.log")
    intent["target"] = [st.st_dev, st.st_ino]  # even a consistent-looking forged intent
    (a / "APPENDING").write_text(json.dumps(intent))
    (a / "APPENDED").write_text(json.dumps(marker))
    _refused(root, f"the R0 attempt '{ATTEMPT}' is unresolved")


def test_unexpected_entries_in_r0_pending_block(root, tmp_path):
    p = root / "r0-pending"
    p.mkdir()
    (p / "stray.txt").write_text("x")
    assert forget.r0_blockers(root) == ["r0-pending holds an unexpected entry"]
    (p / "stray.txt").unlink()
    (p / PID).mkdir()  # never named
    assert forget.r0_blockers(root) == ["r0-pending holds an unexpected folder"]
    (p / PID).rmdir()
    (tmp_path / "t").mkdir()
    (p / ATTEMPT).symlink_to(tmp_path / "t", target_is_directory=True)
    assert forget.r0_blockers(root) == ["r0-pending holds an unexpected entry"]
    (p / ATTEMPT).unlink()
    (p / ATTEMPT).mkdir()
    (tmp_path / "m").write_text("{}")
    (p / ATTEMPT / "APPENDED").symlink_to(tmp_path / "m")
    assert forget.r0_blockers(root) == [
        f"the R0 attempt '{ATTEMPT}' is unresolved (log not appended)"
    ]


# ----------------------------------------------------------------------- what does not block


def test_nothing_unresolved_does_not_block(root):
    _valid_store(root, "sface__scrfd")  # a phase-4 shared store
    _valid_store(root, ARC)  # a complete training store
    (root / "embeddings" / SFACE).mkdir()  # an empty output folder
    (root / "embeddings" / "arcface_r50__scrfd" / "parts").mkdir(parents=True)  # parts only
    (root / "embeddings" / PID).mkdir()  # a per-person folder without store files
    (root / "embeddings" / PID / "note.txt").write_text("x")
    _appended(root)  # a genuine, verified append
    assert forget.r0_blockers(root) == []


# ----------------------------------------------------------------------- dry run and CLI


def test_a_dry_run_reports_blockers_and_changes_nothing(root):
    _files(root, SFACE, ["vectors.npy"])
    before = _snapshot(root)
    result = forget.forget(root, PID, confirm=False)
    assert result.dry_run and result.blocked_by == [f"embeddings/{SFACE} is partial"]
    assert result.as_dict()["blocked_by"] == result.blocked_by
    after = _snapshot(root)
    after.pop("access.log")  # the dry run's own log line
    assert after == before


def test_the_cli_reports_and_refuses(root, monkeypatch, capsys):
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(root))
    _files(root, SFACE, ["vectors.npy"])
    assert main(["forget", "--pid", PID]) == 0
    assert json.loads(capsys.readouterr().out)["blocked_by"] == [f"embeddings/{SFACE} is partial"]
    before = _snapshot(root)
    assert main(["forget", "--pid", PID, "--confirm"]) == 1
    err = capsys.readouterr().err
    assert "ErasureBlocked" in err and "A111" in err and PID not in err
    assert _snapshot(root) == before


# ----------------------------------------------------------------------- recovery paths


def test_recovery_failed_step_with_an_empty_store(root):
    (root / "embeddings" / SFACE).mkdir(parents=True)
    a = _attempt(root, final="fusion-embed-aborted")
    assert forget.r0_blockers(root)  # failed and not yet appended
    _append(root, a)  # the aborted attempt's log appended
    assert forget.r0_blockers(root) == []
    assert forget.forget(root, PID, confirm=True).dry_run is False
    assert forget.r0_blockers(root) == []  # erasure's own log line leaves the block intact


def test_recovery_partial_store_stays_blocked_until_the_owner_resolves_it(root):
    d = _files(root, ARC, ["vectors.npy"])
    assert forget.r0_blockers(root) == [f"embeddings/{ARC} is partial"]
    q = root / "r0-pending" / "quarantine"
    q.mkdir(parents=True)
    d.rename(q / f"{ARC}-20261119T101500Z")  # the owner's quarantine move
    assert forget.r0_blockers(root) == ["a quarantined training store exists"]
    (root / "embeddings" / ARC).mkdir()  # a fresh empty output folder
    assert forget.r0_blockers(root) == ["a quarantined training store exists"]
    for p in (q / f"{ARC}-20261119T101500Z").iterdir():  # an approved owner deletion
        p.unlink()
    (q / f"{ARC}-20261119T101500Z").rmdir()
    assert forget.r0_blockers(root) == []


def _interrupt(monkeypatch, name):
    real = getattr(r0_append, name)

    def crash(*args):
        if name == "publish" and args[0].name != "APPENDED":
            return real(*args)
        raise Crash(name)

    monkeypatch.setattr(r0_append, name, crash)


@pytest.mark.parametrize("point", ["_write_block", "publish"])
def test_recovery_interrupted_append_blocks_until_resumed(root, monkeypatch, point):
    a = _attempt(root)
    log = _log(root)
    with monkeypatch.context() as m:
        _interrupt(m, point)  # before the log write, or after it but before the marker
        with pytest.raises(Crash):
            r0_append.main([str(a), str(log)])
    _refused(root, "unresolved")
    assert r0_append.main([str(a), str(log), "--resume"]) == 0
    if point == "_write_block":  # nothing had landed: still unresolved until appended
        _refused(root, "unresolved")
        assert r0_append.main([str(a), str(log)]) == 0
    assert forget.r0_blockers(root) == []


def test_recovery_erasure_from_complete_stores_does_not_block_the_next(root):
    for name in (SFACE, ARC):
        _valid_store(root, name)
    result = forget.forget(root, PID, confirm=True)
    assert result.rows_removed["embeddings/*/vectors.npy"] == 2
    for name in (SFACE, ARC):
        st = store.open_store(root / "embeddings" / name)
        assert st.meta["rows"] == 1 and st.meta["erasures"] == 1
    assert forget.r0_blockers(root) == []  # erasure never blocks the next erasure
    assert forget.forget(root, OTHER, confirm=True).rows_removed["embeddings/*/vectors.npy"] == 2
