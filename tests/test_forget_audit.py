"""Audit fixes c05 (forget --employee-id), c06 (stray .tmp files) and the frozen split guard.
Synthetic temporary folders only."""

from __future__ import annotations

from argparse import Namespace
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bharatface import cli_data
from bharatface.data import pseudonymise
from bharatface.privacy import forget

VICTIM_ID = "424242"


def _settings(private):
    return SimpleNamespace(paths=SimpleNamespace(private_root=private))


@pytest.fixture
def private(tmp_path):
    root = tmp_path / "private"
    root.mkdir()
    pseud = pseudonymise.Pseudonymiser.from_private_root(root)
    pid = pseud.pid(VICTIM_ID)
    pq.write_table(
        pa.table({"pid": [pid, "x" * 16], "batch_key": ["b", "b"]}), root / "identities.parquet"
    )
    pq.write_table(pa.table({"pid": [pid, "x" * 16], "n": [1, 2]}), root / "catalog.parquet")
    return root, pid


def _forget(root, employee_id, confirm=True):
    args = Namespace(employee_id=employee_id, pid=None, confirm=confirm)
    return cli_data.cmd_forget(_settings(root), args)


@pytest.mark.parametrize("raw", [VICTIM_ID, VICTIM_ID + ".0", " " + VICTIM_ID + " "])
def test_employee_id_is_normalised(private, raw):
    root, pid = private
    assert _forget(root, raw) == 0
    assert pid not in pq.read_table(root / "catalog.parquet").column("pid").to_pylist()


@pytest.mark.parametrize("raw", ["424243", "not-an-id", "   ", ".0"])
def test_unknown_or_malformed_employee_id_is_refused(private, capsys, raw):
    root, _ = private
    before = (root / "catalog.parquet").read_bytes()
    assert _forget(root, raw) == 1
    assert (root / "catalog.parquet").read_bytes() == before
    assert not (root / "access.log").exists()
    out = capsys.readouterr()
    assert raw.strip() == "" or raw not in out.out + out.err


@pytest.mark.parametrize("name", ["catalog.tmp", "splits.tmp"])
def test_stray_tmp_blocks_erasure(private, name):
    root, pid = private
    (root / name).write_bytes((root / "catalog.parquet").read_bytes())
    before = (root / "catalog.parquet").read_bytes()
    with pytest.raises(forget.UnsafeErasureTarget, match="interrupted-writer"):
        forget.forget(root, pid, confirm=True)
    assert (root / "catalog.parquet").read_bytes() == before
    assert not (root / "access.log").exists()


def test_split_refuses_to_overwrite_a_frozen_split(private, capsys):
    root, _ = private
    (root / "splits.parquet").write_bytes(b"frozen")
    args = Namespace(dry_run=False, replace_frozen_split=False)
    assert cli_data.cmd_split(_settings(root), args) == 1
    assert (root / "splits.parquet").read_bytes() == b"frozen"
    assert "--replace-frozen-split" in capsys.readouterr().err
    args.replace_frozen_split = True
    assert cli_data.cmd_split(_settings(root), args) == 0
    assert "replacing the frozen split" in capsys.readouterr().err
    assert (root / "splits.parquet").read_bytes() != b"frozen"


def test_employee_id_found_only_outside_identities(private):
    root, pid = private
    pq.write_table(pa.table({"pid": ["x" * 16], "batch_key": ["b"]}), root / "identities.parquet")
    assert _forget(root, VICTIM_ID) == 0
    assert pid not in pq.read_table(root / "catalog.parquet").column("pid").to_pylist()


def test_employee_id_rerun_after_identities_rewritten(private):
    root, pid = private
    pq.write_table(pa.table({"pid": ["x" * 16], "batch_key": ["b"]}), root / "identities.parquet")
    (root / "crops" / pid).mkdir(parents=True)
    (root / "crops" / pid / "a.jpg").write_bytes(b"1")
    pq.write_table(pa.table({"pid": ["x" * 16], "n": [2]}), root / "catalog.parquet")
    assert _forget(root, VICTIM_ID) == 0
    assert not (root / "crops" / pid).exists()
