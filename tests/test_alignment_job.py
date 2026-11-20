"""The alignment job end to end, with fake detectors on synthetic images.

Real worker processes, real files, real resume logic; only the detector is
replaced, so the tests are fast and need no model and no face.
"""

from __future__ import annotations

import json
from collections import Counter

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bharatface.privacy import forget
from bharatface.vision import alignment, report
from bharatface.vision.align import ARCFACE_TEMPLATE
from bharatface.vision.detect import Face


# Synthetic pids in the pseudonymiser's format (16 lowercase hex), which forget requires (F1).
def _pid(p: int) -> str:
    return f"{p:016x}"


PID0 = _pid(0)

# --------------------------------------------------------------------- fakes


class FakeDetector:
    """A face wherever the image is not black; an exception for 77-px-wide images."""

    name = "fake"

    def detect(self, image):
        height, width = image.shape[:2]
        if width == 77:
            raise RuntimeError("simulated detector failure")
        if image.mean() < 10:
            return []
        scale = min(height, width) / 112.0
        landmarks = (ARCFACE_TEMPLATE * scale).astype(np.float32)
        return [
            Face(box=(0.0, 0.0, float(width), float(height)), landmarks=landmarks, score=0.9),
            Face(box=(0.0, 0.0, 10.0, 10.0), landmarks=landmarks, score=0.6),  # background face
        ]


def fake_factory(config):
    return FakeDetector(), (FakeDetector() if config.yunet_path else None)


# --------------------------------------------------------------------- fixtures


def _write_image(path, kind: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "garbage":
        path.write_bytes(b"not an image at all")
        return
    width = 77 if kind == "boom" else 120
    value = 0 if kind == "black" else 180
    cv2.imwrite(str(path), np.full((160, width, 3), value, dtype=np.uint8))


@pytest.fixture
def lab(tmp_path):
    """5 identities x 5 images; a few deliberately awkward ones."""
    dataset = tmp_path / "dataset"
    private = tmp_path / "private"
    private.mkdir()
    rows, research = [], []
    special = {"img-p1-2": "black", "img-p2-3": "garbage", "img-p3-1": "boom"}
    for p in range(5):
        for i in range(5):
            image_id = f"img-p{p}-{i}"
            rel = f"batch1/id{p}/{image_id}.png"
            _write_image(dataset / rel, special.get(image_id, "face"))
            role = "registration" if i == 0 else "punch"
            rows.append(
                {
                    "image_id": image_id,
                    "pid": _pid(p),
                    "role": role,
                    "rel_path": rel,
                    "usable": True,
                }
            )
            if i < 3:
                research.append({"image_id": image_id})
    rows.append(
        {"image_id": "img-dup", "pid": PID0, "role": "punch", "rel_path": "x", "usable": False}
    )
    return {
        "dataset": dataset,
        "private": private,
        "catalog": pa.Table.from_pylist(rows),
        "research": pa.Table.from_pylist(research),
    }


def _config(lab, stage="3a", yunet=False):
    return alignment.JobConfig(
        stage=stage,
        dataset_root=lab["dataset"],
        private_root=lab["private"],
        scrfd_path=lab["private"] / "unused.onnx",
        yunet_path=(lab["private"] / "unused-yunet.onnx") if yunet else None,
        write_yunet_crops=yunet,
    )


def _run(lab, stage="3a", yunet=False, **kwargs):
    items = alignment.stage_items(lab["catalog"], lab["research"], stage)
    kwargs.setdefault("chunk_size", 4)
    kwargs.setdefault("workers", 2)
    return items, alignment.run(
        items,
        _config(lab, stage, yunet),
        meta_extra={"scrfd_sha256": "test"},
        detector_factory=fake_factory,
        **kwargs,
    )


# --------------------------------------------------------------------- stages and chunks


def test_stages_split_the_usable_images(lab):
    a = alignment.stage_items(lab["catalog"], lab["research"], "3a")
    b = alignment.stage_items(lab["catalog"], lab["research"], "3b")
    assert len(a) == 15 and len(b) == 10
    assert not {i.image_id for i in a} & {i.image_id for i in b}
    assert "img-dup" not in {i.image_id for i in a + b}  # unusable rows skipped
    assert [i.image_id for i in a] == sorted(i.image_id for i in a)


def test_chunking_is_fixed_and_complete(lab):
    items = alignment.stage_items(lab["catalog"], lab["research"], "3a")
    chunks = alignment.chunk(items, 4)
    assert [cid for cid, _ in chunks] == [0, 1, 2, 3]
    assert [len(c) for _, c in chunks] == [4, 4, 4, 3]
    with pytest.raises(ValueError):
        alignment.chunk(items, 0)


def test_unknown_stage_is_refused(tmp_path):
    with pytest.raises(alignment.AlignmentError):
        alignment.stage_dir(tmp_path, "3c")


# --------------------------------------------------------------------- one full run


def test_full_run_writes_parts_rows_and_crops(lab):
    items, result = _run(lab)
    assert result.complete and result.chunks_done_now == 4
    assert result.images_done_now == 15
    assert result.peak_worker_mb > 0

    table = alignment.read_parts(lab["private"], ["3a"])
    assert table.num_rows == 15
    status = dict(Counter(table.column("status").to_pylist()))
    # 3a holds images 0-2 of each identity: one black, one failing; the
    # unreadable file is image 3, so it belongs to stage 3b.
    assert status == {"error": 1, "no_face": 1, "ok": 13}

    rows = {r["image_id"]: r for r in table.to_pylist()}
    assert rows["img-p3-1"]["error_type"] == "RuntimeError"
    assert rows["img-p1-2"]["crop_scrfd"] is False
    ok = rows["img-p0-1"]
    assert ok["scrfd_n_faces"] == 2  # the background face is counted ...
    assert ok["second_area_ratio"] < 0.05  # ... and the largest one was chosen
    assert len(ok["scrfd_landmarks"]) == 10
    assert ok["align_residual"] == pytest.approx(0.0, abs=1e-3)

    crop = alignment.crop_path(lab["private"], PID0, "img-p0-1", "scrfd")
    assert report.png_header(crop) == (112, 112, 2)
    assert crop.stat().st_mode & 0o077 == 0  # owner-only
    assert crop.parent.stat().st_mode & 0o077 == 0


def test_secondary_detector_writes_its_own_crops(lab):
    _, result = _run(lab, yunet=True)
    rows = {r["image_id"]: r for r in alignment.read_parts(lab["private"], ["3a"]).to_pylist()}
    row = rows["img-p0-1"]
    assert row["yunet_run"] and row["yunet_found"] and row["crop_yunet"]
    assert row["detectors_iou"] == pytest.approx(1.0)
    assert row["detectors_nme"] == pytest.approx(0.0)
    assert alignment.crop_path(lab["private"], PID0, "img-p0-1", "yunet").is_file()


# --------------------------------------------------------------------- resume


def test_resume_finishes_only_the_missing_chunks(lab):
    _, first = _run(lab, max_chunks=2)
    assert first.chunks_done_now == 2 and not first.complete
    _, second = _run(lab)
    assert second.chunks_done_before == 2 and second.chunks_done_now == 2
    assert second.complete
    ids = alignment.read_parts(lab["private"], ["3a"]).column("image_id").to_pylist()
    assert len(ids) == len(set(ids)) == 15


def test_an_interrupted_chunk_is_redone(lab):
    _run(lab)
    directory = alignment.stage_dir(lab["private"], "3a")
    alignment.part_path(directory, 1).unlink()  # as if the run died before writing it
    _, again = _run(lab)
    assert again.chunks_done_now == 1
    assert alignment.read_parts(lab["private"], ["3a"]).num_rows == 15


def test_nothing_to_do_on_a_finished_stage(lab):
    _run(lab)
    _, again = _run(lab)
    assert again.chunks_done_now == 0 and again.complete


def test_a_different_layout_is_refused(lab):
    _run(lab, max_chunks=1)
    with pytest.raises(alignment.AlignmentError, match="chunk_size"):
        _run(lab, chunk_size=5)


def test_meta_is_frozen_on_first_run(lab):
    _run(lab, max_chunks=1)
    meta = json.loads((alignment.stage_dir(lab["private"], "3a") / "meta.json").read_text())
    assert meta["chunk_size"] == 4 and meta["items"] == 15


# --------------------------------------------------------------------- merge, report, check


def test_merge_writes_one_owner_only_table(lab):
    _run(lab)
    _run(lab, stage="3b")
    assert alignment.merge(lab["private"]) == 25
    target = lab["private"] / alignment.DETECTIONS_FILE
    assert target.stat().st_mode & 0o077 == 0
    assert pq.read_table(target).num_rows == 25


def test_summary_rates(lab):
    _run(lab, yunet=True)
    summary = report.summarise(alignment.read_parts(lab["private"], ["3a"]))
    punch = summary["by_role"]["punch"]
    # 3a punches: 10, of which 1 error → 9 readable; 1 black → 8 found.
    assert punch["face_found_rate"] == pytest.approx(8 / 9, abs=1e-4)  # reported to 4 dp
    assert punch["more_than_one_face_rate"] == 1.0
    assert summary["status"]["ok"] == 13
    assert summary["error_types"] == {"RuntimeError": 1}
    assert punch["yunet"]["same_face_rate"] == 1.0


def _check(lab):
    expected = {
        s: alignment.stage_items(lab["catalog"], lab["research"], s) for s in alignment.STAGES
    }
    return report.check(
        lab["private"],
        alignment.read_parts(lab["private"]),
        expected,
        {_pid(p) for p in range(5)},
    )


def _by_name(result):
    return {c["check"]: c for c in result["checks"]}


def test_check_passes_on_a_clean_run(lab):
    _run(lab)
    _run(lab, stage="3b")
    result = _check(lab)
    assert result["problems"] == 0
    assert _by_name(result)["stage_3a_missing"]["count"] == 0
    assert _by_name(result)["processing_errors"]["count"] == 1  # a note, not a problem
    assert _by_name(result)["processing_errors"]["verdict"] == "note"


def test_check_reports_an_unfinished_stage_as_a_note(lab):
    _run(lab)
    result = _check(lab)
    assert result["problems"] == 0
    assert _by_name(result)["stage_3b_missing"]["count"] == 10
    assert _by_name(result)["stage_3b_missing"]["verdict"] == "note"


def test_check_catches_missing_and_corrupt_crops(lab):
    _run(lab)
    alignment.crop_path(lab["private"], PID0, "img-p0-1", "scrfd").unlink()
    alignment.crop_path(lab["private"], PID0, "img-p0-2", "scrfd").write_bytes(b"truncated")
    result = _check(lab)
    assert _by_name(result)["crops_present"]["count"] == 2
    assert result["overall"] == "problem"


def test_check_catches_wrong_crop_size(lab):
    _run(lab)
    bad = np.zeros((100, 112, 3), np.uint8)
    cv2.imwrite(str(alignment.crop_path(lab["private"], PID0, "img-p0-1", "scrfd")), bad)
    assert _by_name(_check(lab))["crops_112x112_rgb"]["count"] == 1


def test_check_notes_orphan_crops_and_flags_unknown_identities(lab):
    _run(lab)
    (lab["private"] / "crops" / PID0 / "stray_scrfd.png").write_bytes(b"x")
    (lab["private"] / "crops" / "stranger").mkdir()
    named = _by_name(_check(lab))
    assert named["orphan_crops"]["verdict"] == "note"
    assert named["crop_folders_for_unknown_identities"]["verdict"] == "problem"


def test_png_header_rejects_non_png(tmp_path):
    path = tmp_path / "x.png"
    path.write_bytes(b"GIF89a" + b"\x00" * 30)
    assert report.png_header(path) is None
    assert report.png_header(tmp_path / "absent.png") is None


# --------------------------------------------------------------------- erasure


def test_forget_removes_alignment_rows_and_crops(lab):
    _run(lab)
    _run(lab, stage="3b")
    alignment.merge(lab["private"])
    result = forget.forget(lab["private"], PID0, confirm=True)
    assert result.rows_removed["detections.parquet"] == 5
    assert result.rows_removed["alignment/*/part-*.parquet"] == 5
    assert not (lab["private"] / "crops" / PID0).exists()
    remaining = alignment.read_parts(lab["private"]).column("pid").to_pylist()
    assert PID0 not in remaining and len(remaining) == 20
