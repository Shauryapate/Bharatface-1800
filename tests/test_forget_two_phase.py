"""A118: erasure checks every target before it changes anything, then stages,
swaps and deletes. Synthetic temporary folders only.

A preflight refusal must leave the whole temporary tree - private folder, outside
sentinels, folder timestamps - byte-for-byte unchanged and write no log line. A
failure after the first swap must leave one ``forget-incomplete`` line holding only
an event id. No message may show a pid.
"""

from __future__ import annotations

import fcntl
import json
import os
import stat

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_forget_r0_block import _appended

from bharatface.privacy import access_log, forget, r0_records
from bharatface.store import embeddings as store

VICTIM = "0123456789abcdef"
OTHER = "fedcba9876543210"
STORE, PARTS_ONLY = "sface__scrfd", "arcface_r50__scrfd"
EVENT = "ghjkmnpq"


def _table(path, column="pid", values=(VICTIM, OTHER)):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({column: list(values), "n": list(range(len(values)))}), path)


def _store(directory):
    rows = [(f"img-{VICTIM}", VICTIM, "punch"), ("img-other", OTHER, "punch")]
    index = pa.Table.from_pylist(
        [{"image_id": i, "pid": p, "role": r} for i, p, r in rows], schema=store.INDEX_SCHEMA
    )
    store.write(directory, index, np.arange(8, dtype=np.float16).reshape(2, 4), {"m": 1})


def _mountinfo(path, *points):
    lines = ["22 1 8:1 / / rw - ext4 /dev/sda1 rw"]
    lines += [f"{30 + k} 22 8:1 /x {p} rw - ext4 /dev/sda1 rw" for k, p in enumerate(points)]
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A private folder holding two people in every kind of erasable place, and an
    outside folder holding the victim's data that erasure must never touch."""
    private, outside = tmp_path / "private", tmp_path / "outside"
    monkeypatch.setattr(forget, "MOUNTINFO", tmp_path / "mountinfo")
    _mountinfo(tmp_path / "mountinfo")
    for name in ("catalog.parquet", "splits.parquet", "identities.parquet"):
        _table(private / name)
    _table(private / "alignment" / "run1" / "part-0.parquet")
    _table(private / "protocols" / "clean" / "P1.parquet")
    _table(private / "noise" / "pairs.parquet", "pid_a")
    _table(private / "review" / "queue.parquet")
    _table(private / "review" / "items.parquet", "pid_b")
    _store(private / "embeddings" / STORE)
    (private / "embeddings" / STORE / "parts").mkdir()
    (private / "embeddings" / STORE / "parts" / "p0.npy").write_bytes(b"part")
    (private / "embeddings" / PARTS_ONLY / "parts").mkdir(parents=True)
    (private / "embeddings" / PARTS_ONLY / "parts" / "p0.npy").write_bytes(b"part")
    for d in forget.PID_DIRECTORIES:
        for pid in (VICTIM, OTHER):
            (private / d / pid).mkdir(parents=True, exist_ok=True)
            (private / d / pid / "f.bin").write_bytes(b"crop")
    # a folder that is both rewritten (protocols/*/P*.parquet) and deleted (<dir>/<pid>)
    _table(private / "protocols" / VICTIM / "P1.parquet")
    # outside: the victim's rows and files, shaped like the private ones
    _table(outside / "catalog.parquet")
    _table(outside / "run" / "part-0.parquet")
    _table(outside / "noise" / "pairs.parquet", "pid_a")
    _table(outside / "lists" / "P1.parquet")
    _table(outside / "review" / "queue.parquet")
    (outside / "parts").mkdir()
    (outside / "parts" / "p0.npy").write_bytes(b"outside part")
    (outside / "crops").mkdir()
    (outside / "crops" / "keep.png").write_bytes(b"outside crop")
    (outside / "log").write_text("outside log\n")
    return tmp_path, private, outside


def _snapshot(top, *, dir_times=True):
    """Type, mode, size, times and content of every entry below ``top``; links not followed."""
    out = {}
    for p in [top, *sorted(top.rglob("*"))]:
        st = os.lstat(p)
        rel = str(p.relative_to(top))
        if stat.S_ISLNK(st.st_mode):
            out[rel] = ("link", os.readlink(p))
        elif stat.S_ISDIR(st.st_mode):
            out[rel] = ("dir", st.st_mode, st.st_mtime_ns if dir_times else None)
        elif stat.S_ISREG(st.st_mode):
            out[rel] = ("file", st.st_mode, st.st_mtime_ns, p.read_bytes())
        else:
            out[rel] = ("other", st.st_mode, st.st_mtime_ns)
    return out


def _staged(top):
    return sorted(str(p) for p in top.rglob("*.forget-*.tmp"))


def _no_pid(text):
    assert VICTIM not in text and OTHER not in text
    assert VICTIM[:8] not in text and "abcd" not in text  # not even a prefix (A107)


def _victim_gone(private):
    for name in ("catalog.parquet", "splits.parquet", "identities.parquet"):
        assert pq.read_table(private / name).column("pid").to_pylist() == [OTHER]
    assert pq.read_table(private / "noise/pairs.parquet").column("pid_a").to_pylist() == [OTHER]
    assert pq.read_table(private / "review/items.parquet").column("pid_b").to_pylist() == [OTHER]
    opened = store.open_store(private / "embeddings" / STORE)
    assert opened.index.column("pid").to_pylist() == [OTHER] and opened.meta["rows"] == 1
    assert opened.meta["erasures"] == 1 and opened.vectors.shape == (1, 4)
    assert not (private / "embeddings" / PARTS_ONLY / "parts").exists()
    for d in forget.PID_DIRECTORIES:
        assert not (private / d / VICTIM).exists()
        assert (private / d / OTHER / "f.bin").read_bytes() == b"crop"


def _log(private):
    return access_log.read(private)


# ----------------------------------------------------------------------- the happy path


def test_dry_run_counts_equal_the_confirmed_erasure_and_nothing_else_moves(world):
    top, private, outside = world
    outside_before = _snapshot(outside)
    dry = forget.forget(private, VICTIM)
    assert (private / "catalog.parquet").is_file() and (private / "crops" / VICTIM).is_dir()
    done = forget.forget(private, VICTIM, confirm=True)
    for key in ("rows_removed", "files_removed", "directories_removed", "megabytes_removed"):
        assert dry.as_dict()[key] == done.as_dict()[key], key
    assert done.rows_removed["embeddings/*/vectors.npy"] == 1
    assert done.directories_removed == len(forget.PID_DIRECTORIES)
    _victim_gone(private)
    assert _snapshot(outside) == outside_before
    assert _staged(top) == []
    assert [e["action"] for e in _log(private)] == ["forget", "forget"]
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in private.rglob("*.parquet"))


def test_erasing_again_is_a_no_op(world):
    _, private, _ = world
    forget.forget(private, VICTIM, confirm=True)
    again = forget.forget(private, VICTIM, confirm=True)
    assert again.total_rows == 0 and again.files_removed == 0
    _victim_gone(private)


# ----------------------------------------------------------------------- preflight refusals


def _link(path, target):
    if path.is_dir() and not path.is_symlink():
        for child in sorted(path.rglob("*"), reverse=True):
            child.unlink() if not child.is_dir() or child.is_symlink() else child.rmdir()
        path.rmdir()
    elif path.exists() or path.is_symlink():
        path.unlink()
    os.symlink(target, path)


def _top_table_link(top, private, outside):
    _link(private / "catalog.parquet", outside / "catalog.parquet")


def _alignment_run_link(top, private, outside):
    os.symlink(outside / "run", private / "alignment" / "run2")


def _noise_folder_link(top, private, outside):
    _link(private / "noise", outside / "noise")


def _protocol_list_link(top, private, outside):
    os.symlink(outside / "lists", private / "protocols" / "other")


def _review_folder_link(top, private, outside):
    _link(private / "review", outside / "review")


def _parts_link(top, private, outside):
    _link(private / "embeddings" / PARTS_ONLY / "parts", outside / "parts")


def _identity_link(top, private, outside):
    _link(private / "crops" / VICTIM, outside / "crops")


def _last_identity_link(top, private, outside):  # every earlier step would have succeeded
    _link(private / forget.PID_DIRECTORIES[-1] / VICTIM, outside / "crops")


def _log_link(top, private, outside):
    os.symlink(outside / "log", private / "access.log")


def _corrupt_last_table(top, private, outside):
    (private / "review" / "items.parquet").write_bytes(b"PAR1 not a table")


def _corrupt_top_table(top, private, outside):
    (private / "identities.parquet").write_bytes(b"garbage")


def _fifo_table(top, private, outside):
    (private / "splits.parquet").unlink()
    os.mkfifo(private / "splits.parquet")


def _folder_named_like_a_table(top, private, outside):
    (private / "identities.parquet").unlink()
    (private / "identities.parquet").mkdir()


def _fifo_log(top, private, outside):
    os.mkfifo(private / "access.log")


def _bind_mount(top, private, outside):
    _mountinfo(top / "mountinfo", str(private / "crops"))


def _bind_mount_escaped(top, private, outside):
    (private / "gallery x").mkdir()
    _mountinfo(top / "mountinfo", str(private / "gallery x").replace(" ", "\\040"))


def _mountinfo_missing(top, private, outside):
    (top / "mountinfo").unlink()


def _mountinfo_malformed(top, private, outside):
    (top / "mountinfo").write_text("not a mount table\n")


def _leftover_staged(top, private, outside):
    (private / f"catalog.parquet.forget-{EVENT}.tmp").write_bytes(b"staged")


REFUSALS = {
    _top_table_link: "catalog.parquet is a symlink",
    _alignment_run_link: "alignment/run2 is a symlink",
    _noise_folder_link: "noise is a symlink",
    _protocol_list_link: "protocols/other is a symlink",
    _review_folder_link: "review is a symlink",
    _parts_link: f"embeddings/{PARTS_ONLY}/parts is a symlink",
    _identity_link: "crops/<pid> is a symlink",
    _last_identity_link: f"{forget.PID_DIRECTORIES[-1]}/<pid> is a symlink",
    _log_link: "access.log is a symlink",
    _corrupt_last_table: "review/items.parquet cannot be read as a table",
    _corrupt_top_table: "identities.parquet cannot be read as a table",
    _fifo_table: "splits.parquet is not a regular file",
    _folder_named_like_a_table: "identities.parquet is not a regular file",
    _fifo_log: "access.log is a symlink or not a regular file",
    _bind_mount: "a mount point exists inside the private folder",
    _bind_mount_escaped: "a mount point exists inside the private folder",
    _mountinfo_missing: "mountinfo is unreadable",
    _mountinfo_malformed: "mountinfo is malformed",
    _leftover_staged: f"staged by the interrupted erasure {EVENT}",
}


@pytest.mark.parametrize("confirm", [True, False], ids=["confirm", "dry-run"])
@pytest.mark.parametrize("setup", list(REFUSALS), ids=lambda f: f.__name__.strip("_"))
def test_preflight_refusal_changes_nothing_anywhere(world, setup, confirm):
    top, private, outside = world
    setup(top, private, outside)
    before = _snapshot(top)
    with pytest.raises(forget.UnsafeErasureTarget) as caught:
        forget.forget(private, VICTIM, confirm=confirm)
    assert REFUSALS[setup] in str(caught.value)
    assert "outside the identity's own folder" in str(caught.value)
    _no_pid(str(caught.value))
    assert _snapshot(top) == before  # byte for byte, timestamps included, no log line
    assert isinstance(caught.value, forget.ErasureBlocked)
    assert isinstance(caught.value, ValueError)


def test_the_private_root_itself_may_be_a_mount_point(world):
    top, private, _ = world
    _mountinfo(top / "mountinfo", str(private), str(top / "elsewhere"))
    forget.forget(private, VICTIM, confirm=True)
    _victim_gone(private)


def test_real_mountinfo_is_read_by_default(world, monkeypatch):
    monkeypatch.undo()
    assert str(forget.MOUNTINFO) == "/proc/self/mountinfo"
    assert forget._mount_problems(world[1].resolve()) == []


def test_access_log_never_follows_a_symlink(tmp_path):
    (tmp_path / "outside.log").write_text("keep\n")
    os.symlink(tmp_path / "outside.log", tmp_path / "access.log")
    with pytest.raises(OSError):
        access_log.record(tmp_path, "x")
    assert (tmp_path / "outside.log").read_text() == "keep\n"


# ----------------------------------------------------------------------- staging failures


def _fail_on(monkeypatch, name, n, *, after=None):
    """Make forget.<name> raise on its n-th call (counting from 1)."""
    real, calls = getattr(forget, name), []

    def fake(*args, **kwargs):
        calls.append(args)
        if len(calls) == n:
            if after:
                after(*args, **kwargs)
            raise OSError(28, "No space left on device (synthetic)")
        return real(*args, **kwargs)

    monkeypatch.setattr(forget, name, fake)
    return calls


@pytest.mark.parametrize("step", ["_create_staged", "_write_all"])
def test_a_staging_failure_changes_no_original_and_cleans_up(world, monkeypatch, step):
    top, private, _ = world
    before = _snapshot(top, dir_times=False)
    _fail_on(monkeypatch, step, 3)
    with pytest.raises(forget.ErasureStagingFailed) as caught:
        forget.forget(private, VICTIM, confirm=True)
    assert caught.value.cleanup_verified is True
    assert "verified gone" in str(caught.value) and "nothing was logged" in str(caught.value)
    _no_pid(str(caught.value))
    assert not isinstance(caught.value, forget.UnsafeErasureTarget)
    assert _staged(top) == []  # verified independently of the code's own claim
    assert _snapshot(top, dir_times=False) == before  # every original byte-identical, no log


def test_an_unverified_cleanup_is_reported_then_recovered(world, monkeypatch):
    top, private, _ = world
    _fail_on(monkeypatch, "_write_all", 4)
    monkeypatch.setattr(forget, "_unlink", lambda *a, **k: None)  # removal silently does nothing
    with pytest.raises(forget.ErasureStagingFailed) as caught:
        forget.forget(private, VICTIM, confirm=True)
    assert caught.value.cleanup_verified is False
    assert "could NOT all be verified" in str(caught.value)
    left = _staged(top)
    assert len(left) == 4 and not (private / "access.log").exists()
    monkeypatch.undo()
    monkeypatch.setattr(forget, "MOUNTINFO", top / "mountinfo")

    # recovery: the dry run names them (never a pid), remove_staged removes exactly them
    with pytest.raises(forget.UnsafeErasureTarget, match="interrupted erasure") as refused:
        forget.forget(private, VICTIM)
    _no_pid(str(refused.value))
    event = left[0].rsplit(".forget-", 1)[1][: forget.EVENT_CHARS]
    listed = forget.remove_staged(private, event)
    assert len(listed) == 4 and _staged(top) == left  # a dry run removes nothing
    assert forget.remove_staged(private, event, confirm=True) == listed
    assert _staged(top) == []
    assert [e["details"] for e in _log(private)] == [{"event_id": event, "files": 4}]
    forget.forget(private, VICTIM, confirm=True)
    _victim_gone(private)


def test_remove_staged_touches_only_exact_names_of_one_event(world):
    top, private, outside = world
    mine = private / f"catalog.parquet.forget-{EVENT}.tmp"
    other_event = private / "catalog.parquet.forget-zzzzzzzz.tmp"
    mine.write_bytes(b"s")
    other_event.write_bytes(b"s")
    assert forget.remove_staged(private, EVENT, confirm=True) == [mine.name]
    assert not mine.exists() and other_event.exists()
    with pytest.raises(ValueError):
        forget.remove_staged(private, "abc")  # not an event id
    with pytest.raises(ValueError):
        forget.remove_staged(private, "../" + EVENT)


@pytest.mark.parametrize(
    "make",
    [
        lambda p, o: os.symlink(o / "log", p / f"catalog.parquet.forget-{EVENT}.tmp"),
        lambda p, o: (p / f"notes.txt.forget-{EVENT}.tmp").write_bytes(b"x"),
        lambda p, o: (p / f"catalog.parquet.forget-{EVENT}.tmp").mkdir(),
    ],
    ids=["symlink", "not-a-staged-name", "folder"],
)
def test_remove_staged_refuses_anything_unexpected(world, make):
    top, private, outside = world
    make(private, outside)
    before = _snapshot(top)
    with pytest.raises(forget.UnsafeErasureTarget):
        forget.remove_staged(private, EVENT, confirm=True)
    assert _snapshot(top) == before


# ----------------------------------------------------------------------- failures after a swap


def _incomplete(private, monkeypatch, step, n):
    _fail_on(monkeypatch, step, n)
    with pytest.raises(forget.ErasureIncomplete) as caught:
        forget.forget(private, VICTIM, confirm=True)
    exc = caught.value
    _no_pid(str(exc))
    assert exc.audit_logged is True and exc.cleanup_verified is True
    entries = _log(private)
    assert [e["action"] for e in entries] == ["forget-incomplete"]
    assert entries[0]["details"] == {"event_id": exc.event_id}  # the event id and nothing else
    _no_pid((private / "access.log").read_text())
    return exc


@pytest.mark.parametrize(("step", "n"), [("_replace", 1), ("_replace", 3), ("_rmtree", 1)])
def test_a_failure_after_staging_logs_only_an_event_id_and_a_rerun_finishes(
    world, monkeypatch, step, n
):
    top, private, outside = world
    outside_before = _snapshot(outside)
    exc = _incomplete(private, monkeypatch, step, n)
    assert _staged(top) == []  # the unused staged files went, verified independently
    assert _snapshot(outside) == outside_before
    monkeypatch.undo()
    monkeypatch.setattr(forget, "MOUNTINFO", top / "mountinfo")
    forget.forget(private, VICTIM, confirm=True)  # idempotent: finishes the job
    _victim_gone(private)
    actions = [e["action"] for e in _log(private)]
    assert actions == ["forget-incomplete", "forget"]
    assert _log(private)[0]["details"]["event_id"] == exc.event_id


def test_a_deletion_failure_in_the_last_directory(world, monkeypatch):
    top, private, _ = world
    # two stores' parts/ go first, then the identity folders in order
    _incomplete(private, monkeypatch, "_rmtree", 2 + len(forget.PID_DIRECTORIES))
    assert (private / forget.PID_DIRECTORIES[-1] / VICTIM).exists()
    assert not (private / "crops" / VICTIM).exists()


def test_an_unloggable_failure_says_so(world, monkeypatch):
    _, private, _ = world
    _fail_on(monkeypatch, "_replace", 2)
    real = access_log.record

    def no_incomplete(root, action, **kw):
        if action == "forget-incomplete":
            raise OSError("synthetic: log unavailable")
        return real(root, action, **kw)

    monkeypatch.setattr(forget.access_log, "record", no_incomplete)
    with pytest.raises(forget.ErasureIncomplete) as caught:
        forget.forget(private, VICTIM, confirm=True)
    assert caught.value.audit_logged is False
    assert "could NOT be confirmed as appended" in str(caught.value)


def test_an_interrupted_store_swap_needs_the_owner(world, monkeypatch):
    """A118: vectors swapped, index not -> the store is inconsistent, A111 refuses,
    and erasure never repairs or deletes the store itself."""
    top, private, _ = world
    real = forget._replace

    def fail_on_index(src, dst, **kw):
        if dst == store.INDEX_FILE:
            raise OSError("synthetic rename failure")
        return real(src, dst, **kw)

    monkeypatch.setattr(forget, "_replace", fail_on_index)
    with pytest.raises(forget.ErasureIncomplete):
        forget.forget(private, VICTIM, confirm=True)
    monkeypatch.undo()
    monkeypatch.setattr(forget, "MOUNTINFO", top / "mountinfo")
    blockers = forget.r0_blockers(private)
    assert blockers == [f"embeddings/{STORE} is unreadable or inconsistent"]
    before = _snapshot(top)
    with pytest.raises(forget.ErasureBlocked, match="A111"):
        forget.forget(private, VICTIM, confirm=True)
    assert _snapshot(top) == before


# ----------------------------------------------------------------------- audit compatibility


def test_an_incomplete_line_leaves_a_verified_r0_append_verified(world, monkeypatch):
    """A112-A117: a forget-incomplete line appended after a genuine R0 append does not
    disturb its re-verification, and the log summary reads it like any other line."""
    top, private, _ = world
    attempt = _appended(private)
    assert forget.r0_blockers(private) == []
    _fail_on(monkeypatch, "_replace", 2)
    with pytest.raises(forget.ErasureIncomplete):
        forget.forget(private, VICTIM, confirm=True)
    assert r0_records.verify_appended(attempt, private / "access.log") == []
    assert forget.r0_blockers(private) == []
    summary = access_log.summary(private)
    assert summary["by_action"]["forget-incomplete"] == 1
    last = json.loads((private / "access.log").read_text().splitlines()[-1])
    assert set(last) == {"at", "action", "dataset_read", "split", "pid_of_process", "details"}
    assert last["dataset_read"] is False and last["split"] is None


# ----------------------------------------------------------------------- changed since preflight

NEWCOMER = "aaaaaaaaaaaaaaaa"


def _before_call(monkeypatch, name, n, action):
    """Run ``action`` just before the n-th call of forget.<name>, then call it."""
    real, calls = getattr(forget, name), []

    def fake(*args, **kwargs):
        calls.append(args)
        if len(calls) == n:
            action()
        return real(*args, **kwargs)

    monkeypatch.setattr(forget, name, fake)


def _writer_replaces(path):  # another process writes a new version (new inode)
    tmp = path.with_name("writer.tmp")
    pq.write_table(pa.table({"pid": [VICTIM, OTHER, NEWCOMER], "n": [1, 2, 3]}), tmp)
    os.replace(tmp, path)


def _in_place(path):  # same inode, same size, new content and times
    with open(path, "r+b") as handle:
        first = handle.read(1)
        handle.seek(0)
        handle.write(first)


def _touch(path):  # only the modification time moves
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))


def _swap_folder(path):  # the folder is replaced by another folder of the same name
    path.rename(path.with_name("moved-aside"))
    path.mkdir()
    (path / "new.bin").write_bytes(b"new")


# (what changes, when: the n-th call of a step; what must survive untouched)
CHANGES = {
    "table-replaced": (lambda p: _writer_replaces(p / "splits.parquet"), "_create_staged", 1),
    "table-in-place": (lambda p: _in_place(p / "noise" / "pairs.parquet"), "_create_staged", 1),
    "table-touched": (lambda p: _touch(p / "review" / "items.parquet"), "_replace", 3),
    "store-file": (lambda p: _in_place(p / "embeddings" / STORE / "index.parquet"), "_replace", 2),
    "parts": (
        lambda p: (p / "embeddings" / PARTS_ONLY / "parts" / "p1.npy").write_bytes(b"x"),
        "_create_staged",
        1,
    ),
    "identity-gains-a-file": (
        lambda p: (p / "crops" / VICTIM / "late.png").write_bytes(b"late"),
        "_create_staged",
        1,
    ),
    "identity-folder-replaced": (lambda p: _swap_folder(p / "gallery" / VICTIM), "_rmtree", 1),
}


@pytest.mark.parametrize("change", list(CHANGES))
def test_a_target_changed_since_preflight_is_never_overwritten(world, monkeypatch, change):
    top, private, outside = world
    action, step, n = CHANGES[change]
    _before_call(monkeypatch, step, n, lambda: action(private))
    outside_before = _snapshot(outside)
    with pytest.raises(forget.ErasureIncomplete, match="_ChangedSincePreflight") as caught:
        forget.forget(private, VICTIM, confirm=True)
    _no_pid(str(caught.value))
    assert caught.value.audit_logged and caught.value.cleanup_verified
    assert [e["action"] for e in _log(private)] == ["forget-incomplete"]
    assert _staged(top) == [] and _snapshot(outside) == outside_before
    if change == "table-replaced":  # the other writer's new row was not lost
        assert NEWCOMER in pq.read_table(private / "splits.parquet").column("pid").to_pylist()
    if change == "identity-gains-a-file":
        assert (private / "crops" / VICTIM / "late.png").exists()  # never deleted unseen
    if change == "identity-folder-replaced":
        assert (private / "gallery" / VICTIM / "new.bin").exists()


def test_a_target_already_gone_at_deletion_is_not_an_error(world, monkeypatch):
    _, private, _ = world
    victim_crops = private / "crops" / VICTIM

    def gone():
        (victim_crops / "f.bin").unlink()
        victim_crops.rmdir()

    _before_call(monkeypatch, "_rmtree", 1, gone)
    forget.forget(private, VICTIM, confirm=True)
    _victim_gone(private)
    assert [e["action"] for e in _log(private)] == ["forget"]


def test_a_table_inside_a_deleted_folder_is_counted_but_not_rewritten(world, monkeypatch):
    _, private, _ = world  # protocols/<pid>/P1.parquet goes with its folder
    swapped = []
    real = forget._replace
    monkeypatch.setattr(forget, "_replace", lambda s, d, **k: swapped.append(d) or real(s, d, **k))
    done = forget.forget(private, VICTIM, confirm=True)
    assert done.rows_removed["protocols/*/P*.parquet"] == 2  # clean/P1 and <pid>/P1, one row each
    assert swapped.count("P1.parquet") == 1  # only protocols/clean/P1.parquet was rewritten
    assert not (private / "protocols" / VICTIM).exists()


def test_an_unexpected_file_in_a_doomed_folder_during_commit_stops_its_deletion(world, monkeypatch):
    """No identity refresh: a file another writer adds to an identity folder during
    commit - even one this erasure stages near - is never deleted unseen."""
    _, private, _ = world
    late = private / "protocols" / VICTIM / "late-writer.bin"
    _before_call(monkeypatch, "_replace", 3, lambda: late.write_bytes(b"late"))
    with pytest.raises(forget.ErasureIncomplete, match="_ChangedSincePreflight"):
        forget.forget(private, VICTIM, confirm=True)
    assert late.read_bytes() == b"late"


# ----------------------------------------------------------------------- interruptions


def _raise_on(monkeypatch, name, n, exc):
    real, calls = getattr(forget, name), []

    def fake(*args, **kwargs):
        calls.append(args)
        if len(calls) == n:
            raise exc
        return real(*args, **kwargs)

    monkeypatch.setattr(forget, name, fake)


def _notes(exc):
    return " ".join(getattr(exc, "__notes__", []))


def test_an_interruption_while_staging_is_re_raised_after_cleanup(world, monkeypatch):
    top, private, _ = world
    before = _snapshot(top, dir_times=False)
    _raise_on(monkeypatch, "_write_all", 2, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt) as caught:
        forget.forget(private, VICTIM, confirm=True)
    notes = _notes(caught.value)
    assert "interrupted while staging" in notes and "verified gone" in notes
    _no_pid(notes)
    assert _staged(top) == [] and _snapshot(top, dir_times=False) == before  # no log either


@pytest.mark.parametrize(
    ("step", "n", "exc"),
    [
        ("_replace", 1, KeyboardInterrupt()),  # before any swap
        ("_replace", 3, KeyboardInterrupt()),  # after two swaps
        ("_rmtree", 3, SystemExit(3)),  # after every swap and two deletions
    ],
    ids=["before-first-swap", "after-two-swaps", "system-exit-mid-deletion"],
)
def test_an_interruption_during_commit_is_logged_cleaned_and_re_raised(
    world, monkeypatch, step, n, exc
):
    top, private, _ = world
    _raise_on(monkeypatch, step, n, exc)
    with pytest.raises(type(exc)) as caught:
        forget.forget(private, VICTIM, confirm=True)
    assert caught.value is exc  # the original interruption, not a replacement
    notes = _notes(caught.value)
    assert "forget-incomplete line was appended" in notes and "verified gone" in notes
    _no_pid(notes)
    entries = _log(private)
    assert [e["action"] for e in entries] == ["forget-incomplete"]
    assert set(entries[0]["details"]) == {"event_id"}
    assert _staged(top) == []
    monkeypatch.undo()
    monkeypatch.setattr(forget, "MOUNTINFO", top / "mountinfo")
    forget.forget(private, VICTIM, confirm=True)
    _victim_gone(private)


def test_an_interruption_whose_cleanup_fails_says_so(world, monkeypatch):
    top, private, _ = world
    _raise_on(monkeypatch, "_replace", 2, KeyboardInterrupt())
    monkeypatch.setattr(forget, "_unlink", lambda *a, **k: None)
    with pytest.raises(KeyboardInterrupt) as caught:
        forget.forget(private, VICTIM, confirm=True)
    assert "could NOT all be verified" in _notes(caught.value)
    assert len(_staged(top)) > 0  # really left behind: the note is not optimistic


# ----------------------------------------------------------------------- A111 and leftovers


def test_a_leftover_inside_a_store_is_reported_by_both_and_recovered(world):
    top, private, _ = world
    leftover = private / "embeddings" / STORE / f"index.parquet.forget-{EVENT}.tmp"
    leftover.write_bytes(b"staged")
    assert forget.r0_blockers(private) == [f"embeddings/{STORE} is partial"]
    before = _snapshot(top)
    with pytest.raises(forget.ErasureBlocked, match=r"A111.*is partial"):  # --confirm: A111 first
        forget.forget(private, VICTIM, confirm=True)
    with pytest.raises(forget.UnsafeErasureTarget) as caught:  # dry run: both, in one message
        forget.forget(private, VICTIM)
    text = str(caught.value)
    assert f"staged by the interrupted erasure {EVENT}" in text
    assert f"A111 also reports: embeddings/{STORE} is partial" in text
    assert _snapshot(top) == before
    assert forget.remove_staged(private, EVENT, confirm=True) == [
        f"embeddings/{STORE}/index.parquet.forget-{EVENT}.tmp"
    ]
    assert forget.r0_blockers(private) == []
    forget.forget(private, VICTIM, confirm=True)
    _victim_gone(private)


# ----------------------------------------------------------------------- the success line


def _fail_success_line(monkeypatch, exc):
    real = access_log.record

    def record(root, action, **kw):
        if action == "forget":
            raise exc
        return real(root, action, **kw)

    monkeypatch.setattr(forget.access_log, "record", record)


def test_a_completed_but_unlogged_erasure_is_unmistakable(world, monkeypatch):
    top, private, _ = world
    _fail_success_line(monkeypatch, OSError("synthetic: log unavailable"))
    with pytest.raises(forget.ErasureNotLogged) as caught:
        forget.forget(private, VICTIM, confirm=True)
    assert "COMPLETED" in str(caught.value) and caught.value.event_id in str(caught.value)
    assert not isinstance(caught.value, forget.ErasureIncomplete)
    _no_pid(str(caught.value))
    _victim_gone(private)
    assert _log(private) == []  # and never misrecorded as forget-incomplete
    monkeypatch.undo()
    monkeypatch.setattr(forget, "MOUNTINFO", top / "mountinfo")
    after = forget.forget(private, VICTIM)  # the documented follow-up: logs that nothing remains
    assert after.total_rows == 0 and after.files_removed == 0
    assert [e["details"]["rows"] for e in _log(private)] == [0]


def test_an_interrupted_success_line_keeps_the_interruption(world, monkeypatch):
    _, private, _ = world
    _fail_success_line(monkeypatch, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt) as caught:
        forget.forget(private, VICTIM, confirm=True)
    assert "COMPLETED" in _notes(caught.value)
    _victim_gone(private)
    assert _log(private) == []


def test_a_dry_run_log_failure_is_not_called_an_erasure(world, monkeypatch):
    _, private, _ = world
    _fail_success_line(monkeypatch, OSError("synthetic"))
    with pytest.raises(OSError) as caught:
        forget.forget(private, VICTIM)
    assert not isinstance(caught.value, forget.ErasureNotLogged)


# ----------------------------------------------------------------------- the erasure lock


def test_a_second_erasure_waits_for_none_and_changes_nothing(world):
    top, private, _ = world
    holder = os.open(private, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(holder, fcntl.LOCK_EX)  # another forget is running
        before = _snapshot(top)
        for call in (
            lambda: forget.forget(private, VICTIM, confirm=True),
            lambda: forget.forget(private, VICTIM),
            lambda: forget.remove_staged(private, EVENT, confirm=True),
        ):
            with pytest.raises(forget.ErasureBlocked, match="another erasure"):
                call()
        assert _snapshot(top) == before
    finally:
        os.close(holder)
    forget.forget(private, VICTIM, confirm=True)  # the lock went with its holder
    _victim_gone(private)


def test_remove_staged_never_removes_a_file_swapped_after_listing(world, monkeypatch):
    top, private, _ = world
    staged = private / f"catalog.parquet.forget-{EVENT}.tmp"
    staged.write_bytes(b"staged")
    real = forget._Tree.check

    def swap_then_check(self, parent, name):
        if name == staged.name:  # replaced by another regular file after it was listed
            tmp = private / "x.tmp"
            tmp.write_bytes(b"someone else's")
            os.replace(tmp, staged)
        return real(self, parent, name)

    monkeypatch.setattr(forget._Tree, "check", swap_then_check)
    with pytest.raises(forget.ErasureBlocked, match="could not verify the removal"):
        forget.remove_staged(private, EVENT, confirm=True)
    assert staged.read_bytes() == b"someone else's"


# ----------------------------------------------------------------------- final follow-up


def test_a_destination_that_vanished_after_preflight_is_not_recreated(world, monkeypatch):
    _, private, _ = world
    target = private / "splits.parquet"
    _before_call(monkeypatch, "_create_staged", 1, target.unlink)
    with pytest.raises(forget.ErasureIncomplete, match="_ChangedSincePreflight"):
        forget.forget(private, VICTIM, confirm=True)
    assert not target.exists()  # a rename would have created it: never done
    assert (private / "catalog.parquet").is_file()


def _staged_one(private, name):
    found = list(private.glob(f"{name}.forget-*.tmp"))
    assert len(found) == 1
    return found[0]


def _replace_staged_with_file(private):
    staged = _staged_one(private, "splits.parquet")
    (private / "foreign").write_bytes(b"FOREIGN")
    os.replace(private / "foreign", staged)


def _replace_staged_with_link(private):
    staged = _staged_one(private, "splits.parquet")
    staged.unlink()
    os.symlink(private.parent / "outside" / "log", staged)


@pytest.mark.parametrize("swap", [_replace_staged_with_file, _replace_staged_with_link])
def test_a_replaced_staged_file_is_never_swapped_in_nor_removed_as_ours(world, monkeypatch, swap):
    top, private, outside = world
    original = (private / "splits.parquet").read_bytes()
    outside_before = _snapshot(outside)
    _before_call(monkeypatch, "_replace", 2, lambda: swap(private))  # catalog already swapped
    with pytest.raises(forget.ErasureIncomplete, match="_ChangedSincePreflight") as caught:
        forget.forget(private, VICTIM, confirm=True)
    assert (private / "splits.parquet").read_bytes() == original  # never the foreign file
    assert caught.value.cleanup_verified is False  # what is not ours is left, and said so
    assert "could NOT all be verified" in str(caught.value)
    left = _staged(top)
    assert len(left) == 1 and "splits.parquet.forget-" in left[0]
    assert _snapshot(outside) == outside_before
    monkeypatch.undo()
    monkeypatch.setattr(forget, "MOUNTINFO", top / "mountinfo")
    with pytest.raises(forget.UnsafeErasureTarget, match="interrupted erasure"):
        forget.forget(private, VICTIM)  # the leftover blocks until recovered
    if swap is _replace_staged_with_link:  # remove_staged never touches a link: owner's call
        with pytest.raises(forget.UnsafeErasureTarget):
            forget.remove_staged(private, caught.value.event_id, confirm=True)
        return
    forget.remove_staged(private, caught.value.event_id, confirm=True)
    forget.forget(private, VICTIM, confirm=True)
    _victim_gone(private)


def test_a_staged_file_that_disappeared_stops_the_swap(world, monkeypatch):
    top, private, _ = world
    _before_call(
        monkeypatch, "_replace", 2, lambda: _staged_one(private, "splits.parquet").unlink()
    )
    with pytest.raises(forget.ErasureIncomplete, match="_ChangedSincePreflight") as caught:
        forget.forget(private, VICTIM, confirm=True)
    assert caught.value.cleanup_verified is True and _staged(top) == []
    assert pq.read_table(private / "splits.parquet").num_rows == 2  # untouched
    monkeypatch.undo()
    monkeypatch.setattr(forget, "MOUNTINFO", top / "mountinfo")
    forget.forget(private, VICTIM, confirm=True)
    _victim_gone(private)


def test_a_running_erasure_is_reported_as_such_not_as_an_a111_store(world):
    """The lock is taken before A111: another erasure's staged file inside a store
    must not be reported to the owner as a partial store to resolve."""
    top, private, _ = world
    (private / "embeddings" / STORE / f"vectors.npy.forget-{EVENT}.tmp").write_bytes(b"x")
    holder = os.open(private, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(holder, fcntl.LOCK_EX)
        before = _snapshot(top)
        for confirm in (True, False):
            with pytest.raises(forget.ErasureBlocked) as caught:
                forget.forget(private, VICTIM, confirm=confirm)
            assert "another erasure" in str(caught.value) and "A111" not in str(caught.value)
        assert _snapshot(top) == before
    finally:
        os.close(holder)


def test_a_recovery_line_leaves_a_verified_r0_append_verified(world):
    _, private, _ = world
    attempt = _appended(private)
    (private / f"catalog.parquet.forget-{EVENT}.tmp").write_bytes(b"staged")
    assert forget.remove_staged(private, EVENT, confirm=True)
    assert [e["action"] for e in _log(private)][-1] == "forget-recovery"
    assert r0_records.verify_appended(attempt, private / "access.log") == []
    assert forget.r0_blockers(private) == []


def _raising(exc):
    def step(*args, **kwargs):
        raise exc

    return step


def test_a_second_interrupt_in_cleanup_keeps_the_first(world, monkeypatch):
    _, private, _ = world
    first = KeyboardInterrupt()
    _raise_on(monkeypatch, "_replace", 2, first)
    monkeypatch.setattr(forget, "_discard", _raising(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt) as caught:
        forget.forget(private, VICTIM, confirm=True)
    assert caught.value is first
    notes = _notes(caught.value)
    assert "further KeyboardInterrupt during cleanup was absorbed" in notes
    assert "could NOT all be verified" in notes  # an interrupted cleanup is never claimed
    assert [e["action"] for e in _log(private)] == ["forget-incomplete"]  # still attempted


def test_an_interrupt_in_the_audit_attempt_keeps_the_original_error(world, monkeypatch):
    _, private, _ = world
    _raise_on(monkeypatch, "_replace", 2, OSError("synthetic"))
    monkeypatch.setattr(forget, "_log_incomplete", _raising(SystemExit(2)))
    with pytest.raises(forget.ErasureIncomplete) as caught:
        forget.forget(private, VICTIM, confirm=True)
    assert caught.value.audit_logged is False
    assert "further SystemExit during cleanup was absorbed" in _notes(caught.value)


def test_a_second_interrupt_while_staging_keeps_the_first(world, monkeypatch):
    top, private, _ = world
    first = KeyboardInterrupt()
    _raise_on(monkeypatch, "_write_all", 2, first)
    monkeypatch.setattr(forget, "_discard", _raising(SystemExit(1)))
    with pytest.raises(KeyboardInterrupt) as caught:
        forget.forget(private, VICTIM, confirm=True)
    assert caught.value is first
    assert "interrupted while staging" in _notes(caught.value)
    assert "further SystemExit" in _notes(caught.value)
    assert not (private / "access.log").exists()  # staging never logs
