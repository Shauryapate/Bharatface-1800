"""F1 regression: forget refuses any pid that is not 16 lowercase hex characters,
and never deletes outside the identity's own folder. Synthetic temporary folders only."""

from __future__ import annotations

import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bharatface.privacy import access_log, forget

VICTIM = "0123456789abcdef"
BYSTANDER = "fedcba9876543210"

BAD_PIDS = [
    "",
    ".",
    "..",
    "../..",
    "../" + VICTIM,
    VICTIM + "/..",
    "crops/" + VICTIM,
    "/etc/passwd",
    VICTIM[:-1],  # 15 characters
    VICTIM + "0",  # 17 characters
    VICTIM.upper(),
    "0123456789abcdeg",  # not hex
    VICTIM + "\n",
    "\n" + VICTIM,
    " " + VICTIM[1:],
    VICTIM[:-1] + "\x00",
    "..\\..\\" + VICTIM[:10],
]
NOT_STRINGS = [None, 123, b"0123456789abcdef", [VICTIM], 0x0123456789ABCDEF]


@pytest.fixture
def world(tmp_path):
    """A private folder holding two people, plus sentinels inside and outside it."""
    private = tmp_path / "private"
    private.mkdir()
    pq.write_table(pa.table({"pid": [VICTIM, BYSTANDER], "n": [1, 2]}), private / "catalog.parquet")
    for pid in (VICTIM, BYSTANDER):
        for d in forget.PID_DIRECTORIES:
            (private / d / pid).mkdir(parents=True)
            (private / d / pid / "f.bin").write_bytes(b"x")
    (private / "root-sentinel.txt").write_text("keep")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    return private, outside


def _snapshot(*roots):
    return {
        p: (p.read_bytes() if p.is_file() and not p.is_symlink() else None)
        for root in roots
        for p in sorted(root.rglob("*"))
    }


def test_a_valid_pid_is_accepted():
    assert forget.validate_pid(VICTIM) == VICTIM


@pytest.mark.parametrize("pid", BAD_PIDS + NOT_STRINGS, ids=repr)
def test_validate_pid_refuses(pid):
    with pytest.raises(ValueError):
        forget.validate_pid(pid)


@pytest.mark.parametrize("confirm", [False, True])
@pytest.mark.parametrize("pid", BAD_PIDS + NOT_STRINGS, ids=repr)
def test_a_bad_pid_changes_and_logs_nothing(world, pid, confirm):
    private, outside = world
    before = _snapshot(private, outside)
    with pytest.raises(ValueError):
        forget.forget(private, pid, confirm=confirm)
    assert _snapshot(private, outside) == before
    assert not (private / access_log.LOG_FILE).exists()  # refused before anything ran


def test_a_valid_pid_removes_only_its_own_folders(world):
    private, outside = world
    forget.forget(private, VICTIM, confirm=True)
    for d in forget.PID_DIRECTORIES:
        assert not (private / d / VICTIM).exists()
        assert (private / d / BYSTANDER / "f.bin").read_bytes() == b"x"
        assert (private / d).is_dir()
    assert (private / "root-sentinel.txt").read_text() == "keep"
    assert (outside / "keep.txt").read_text() == "keep"
    assert pq.read_table(private / "catalog.parquet").column("pid").to_pylist() == [BYSTANDER]


@pytest.mark.parametrize("confirm", [False, True])
def test_a_symlinked_identity_folder_is_refused(world, confirm):
    private, outside = world
    link = private / "crops" / VICTIM
    (link / "f.bin").unlink()
    link.rmdir()
    os.symlink(outside, link)
    with pytest.raises(ValueError, match="outside the identity's own folder"):
        forget.forget(private, VICTIM, confirm=confirm)
    assert (outside / "keep.txt").read_text() == "keep"
    assert link.is_symlink()


@pytest.mark.parametrize("confirm", [False, True])
def test_a_symlinked_directory_outside_the_private_folder_is_refused(world, tmp_path, confirm):
    private, outside = world
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / VICTIM).mkdir(parents=True)
    (elsewhere / VICTIM / "keep.txt").write_text("keep")
    for child in sorted((private / "review").rglob("*"), reverse=True):
        child.unlink() if child.is_file() else child.rmdir()
    (private / "review").rmdir()
    os.symlink(elsewhere, private / "review")
    with pytest.raises(ValueError, match="outside the identity's own folder"):
        forget.forget(private, VICTIM, confirm=confirm)
    assert (elsewhere / VICTIM / "keep.txt").read_text() == "keep"
    assert (outside / "keep.txt").read_text() == "keep"
