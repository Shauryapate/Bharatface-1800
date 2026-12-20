"""Audit fixes in the core group: clean-list meta refresh, YuNet resume guard."""

from __future__ import annotations

import json

import pytest

from bharatface import benchmark
from bharatface.data import catalog, research_set, splits
from bharatface.noise import clean
from bharatface.protocols import build as protocols
from bharatface.vision import alignment
from tests.test_noise import box  # noqa: F401  (fixture)


def _tables(root):
    return [catalog.read_catalog(root), research_set.read(root), splits.read(root)]


def test_rebuilding_unchanged_clean_lists_refreshes_the_exclusion_meta(box):  # noqa: F811
    root, _, _ = box
    clean.freeze(root)
    excluded, meta = clean.read_exclusions(root)
    tables = _tables(root)
    first = protocols.build(
        root, *tables, "val", variant="clean", exclusions=excluded, exclusions_meta=meta
    )
    assert first["exclusions"]["status"] == "provisional"
    final = {**meta, "status": "final"}
    again = protocols.build(
        root, *tables, "val", variant="clean", exclusions=excluded, exclusions_meta=final
    )
    assert again["unchanged"] is True and again["exclusions"]["status"] == "final"
    _, stored = protocols.load(root, "val", "clean")
    assert stored["exclusions"]["status"] == "final"


def test_benchmark_refuses_clean_lists_from_an_older_exclusion_list(box):  # noqa: F811
    root, _, _ = box
    clean.freeze(root)
    excluded, meta = clean.read_exclusions(root)
    protocols.build(
        root,
        *_tables(root),
        "val",
        variant="clean",
        exclusions=excluded,
        exclusions_meta={**meta, "exclusions_sha256": "0" * 8},
    )
    with pytest.raises(benchmark.BenchmarkError, match="older exclusion list"):
        benchmark.run(root, "val", ["arcface_r50@scrfd"], replicates=5, variant="clean")


def test_alignment_resume_refuses_a_different_yunet_mode(tmp_path):
    meta = {
        "chunk_size": 10,
        "items": 5,
        "manifest_hash": "m",
        "scrfd_sha256": "s",
        "yunet": "crops",
    }
    alignment.check_meta(tmp_path, meta)
    alignment.check_meta(tmp_path, dict(meta))
    assert json.loads((tmp_path / "meta.json").read_text())["yunet"] == "crops"
    with pytest.raises(alignment.AlignmentError, match="yunet"):
        alignment.check_meta(tmp_path, {**meta, "yunet": "off"})


def test_same_person_tie_excludes_the_smaller_pid():
    import pyarrow as pa

    images = pa.Table.from_pylist(
        [{"image_id": f"{p}{i}", "pid": p, "in_main": True} for p in ("p1", "p2") for i in (1, 2)]
    )
    identities = pa.Table.from_pylist(
        [
            {"pid": p, "judged": True, "registration_mismatch": False, "two_photos_disagree": False}
            for p in ("p1", "p2")
        ]
    )
    pairs = pa.Table.from_pylist(
        [{"kind": "same_person", "pid_a": "p2", "pid_b": "p1", "image_a": "", "image_b": ""}]
    )
    out = clean.automatic(images, identities, pairs)
    assert {v["pid"] for v in out.values()} == {"p1"}
