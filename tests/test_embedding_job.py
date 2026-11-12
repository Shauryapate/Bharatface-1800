"""Recognition-model wrappers, the embedding store and the embedding job.

The job runs with real spawned workers on real PNG crops; only the model is a
fake (its vector is a function of the crop's pixels), so the tests need no
weights and the expected vectors are known exactly.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pyarrow as pa
import pytest

from bharatface.store import embeddings as store
from bharatface.vision import alignment, embedding
from bharatface.vision.embed import RECOGNIZERS, arcface_blob, l2_normalise

DIM = RECOGNIZERS["sface"].dim


class FakeModel:
    """Vector = the crop's mean colour, spread over 128 dimensions."""

    name = "sface"
    dim = DIM

    def embed(self, crops):
        means = crops.reshape(len(crops), -1, 3).mean(axis=1)
        return l2_normalise(np.tile(means + 1.0, (1, DIM // 3 + 1))[:, :DIM])


def fake_factory(_config):
    return FakeModel()


def expected_vector(value: int) -> np.ndarray:
    crop = np.full((1, 112, 112, 3), value, np.uint8)
    return FakeModel().embed(crop)[0]


# --------------------------------------------------------------------- wrappers


def test_arcface_blob_scales_and_swaps_channels():
    crop = np.zeros((1, 112, 112, 3), np.uint8)
    crop[..., 0] = 255  # blue in BGR
    blob = arcface_blob(crop)
    assert blob.shape == (1, 3, 112, 112) and blob.dtype == np.float32
    assert blob[0, 2].max() == pytest.approx(1.0)  # blue is the third RGB channel
    assert blob[0, 0].min() == pytest.approx(-127.5 / 127.5)
    with pytest.raises(ValueError):
        arcface_blob(np.zeros((1, 100, 112, 3), np.uint8))


def test_l2_normalise_keeps_zero_rows_zero():
    out = l2_normalise(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert out[0] == pytest.approx([0.6, 0.8]) and (out[1] == 0).all()


def test_float16_storage_changes_cosine_by_less_than_1e_3():
    rng = np.random.default_rng(0)
    v = l2_normalise(rng.normal(size=(500, 512)))
    exact = v @ v.T
    rounded = v.astype(np.float16).astype(np.float32)
    assert np.abs(rounded @ rounded.T - exact).max() < 1e-3


# --------------------------------------------------------------------- a small private folder


@pytest.fixture
def lab(tmp_path):
    private = tmp_path / "private"
    rows, research = [], []
    value = 10
    for p in range(4):
        for i in range(5):
            image_id = f"im-p{p}-{i}"
            pid = f"pid{p}"
            ok = not (p == 3 and i == 3)  # one research image where SCRFD found no face
            rows.append(
                {
                    "image_id": image_id,
                    "pid": pid,
                    "role": "registration" if i == 0 else "punch",
                    "status": "ok" if ok else "no_face",
                    "crop_scrfd": ok,
                    # YuNet also finds the face SCRFD missed (as on real data)
                    "crop_yunet": (ok and i < 3) or not ok,
                }
            )
            if i < 4:
                research.append({"image_id": image_id})
            for detector in ("scrfd", "yunet") if ok else ("yunet",):
                path = alignment.crop_path(private, pid, image_id, detector)
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), np.full((112, 112, 3), value, np.uint8))
            value += 10  # one distinct pixel value per image
    return {
        "private": private,
        "detections": pa.Table.from_pylist(rows),
        "research": pa.Table.from_pylist(research),
    }


def _run(lab, crops="scrfd", scope="research", **kwargs):
    items = embedding.select_items(lab["detections"], lab["research"], crops, scope)
    config = embedding.JobConfig("sface", crops, lab["private"], lab["private"] / "unused.onnx")
    kwargs.setdefault("chunk_size", 3)
    kwargs.setdefault("workers", 2)
    report = embedding.run(
        items, config, scope=scope, model_sha256="test", model_factory=fake_factory, **kwargs
    )
    return items, report


def test_items_follow_status_crop_and_scope(lab):
    research = embedding.select_items(lab["detections"], lab["research"], "scrfd", "research")
    everything = embedding.select_items(lab["detections"], None, "scrfd", "all")
    yunet = embedding.select_items(lab["detections"], lab["research"], "yunet", "research")
    assert len(research) == 15 and len(everything) == 19
    # 12 shared + the image only YuNet found; its status is "no_face" (SCRFD's verdict)
    assert len(yunet) == 13
    assert "im-p3-3" in {i.image_id for i in yunet} - {i.image_id for i in research}
    assert [i.image_id for i in research] == sorted(i.image_id for i in research)
    with pytest.raises(embedding.EmbeddingError):
        embedding.select_items(lab["detections"], None, "scrfd", "research")
    with pytest.raises(embedding.EmbeddingError):
        embedding.select_items(lab["detections"], None, "mtcnn", "all")


def test_full_run_builds_a_complete_owner_only_store(lab):
    items, report = _run(lab)
    assert report.finalized and report.rows_in_store == 15 and report.chunks_done_now == 5
    st = store.open_store(store.store_dir(lab["private"], "sface", "scrfd"))
    assert st.vectors.dtype == np.float16 and st.vectors.shape == (15, DIM)
    assert st.index.column("image_id").to_pylist() == [i.image_id for i in items]
    assert st.meta["licence_class"] == "permissive" and st.meta["rows"] == 15
    assert "ms_embed" in st.meta["timing_ms_per_image"]
    assert not (st.directory / store.PARTS_DIR).exists()  # parts removed after finalising
    for path in st.directory.iterdir():
        assert path.stat().st_mode & 0o077 == 0
    # the vector really is the model's output for that crop
    first, found = st.lookup(["im-p0-0", "absent"])
    assert found.tolist() == [True, False]
    assert np.abs(first[0] - expected_vector(10)).max() < 2e-3


def test_resume_and_nothing_to_do(lab):
    _, first = _run(lab, max_chunks=2)
    assert first.chunks_done_now == 2 and not first.finalized
    status = embedding.status(lab["private"])
    assert status[0]["complete"] is False and status[0]["chunks_done"] == 2
    _, second = _run(lab)
    assert second.chunks_done_before == 2 and second.finalized
    _, third = _run(lab)
    assert third.already_complete and third.chunks_done_now == 0
    assert embedding.status(lab["private"])[0]["rows"] == 15


def test_a_changed_layout_is_refused(lab):
    _run(lab, max_chunks=1)
    with pytest.raises(embedding.EmbeddingError, match="chunk_size"):
        _run(lab, chunk_size=4)


def test_a_finished_store_with_other_inputs_is_refused(lab):
    _run(lab)
    with pytest.raises(embedding.EmbeddingError, match="different inputs"):
        _run(lab, scope="all")


def test_unreadable_crop_is_counted_not_fatal(lab):
    bad = alignment.crop_path(lab["private"], "pid1", "im-p1-2", "scrfd")
    bad.write_bytes(b"not a png")
    _, report = _run(lab)
    assert report.unreadable_now == 1 and report.rows_in_store == 14


def test_yunet_pipeline_is_separate(lab):
    _run(lab)
    _, report = _run(lab, crops="yunet")
    assert report.rows_in_store == 13
    assert {p.name for p in store.list_stores(lab["private"])} == {"sface__scrfd", "sface__yunet"}


# --------------------------------------------------------------------- store integrity and erasure


def test_store_refuses_inconsistent_files(lab):
    _run(lab)
    directory = store.store_dir(lab["private"], "sface", "scrfd")
    meta = json.loads((directory / store.META_FILE).read_text())
    meta["rows"] = 99
    (directory / store.META_FILE).write_text(json.dumps(meta))
    with pytest.raises(store.StoreError, match="inconsistent"):
        store.open_store(directory)
    with pytest.raises(store.StoreError):
        store.open_store(lab["private"] / "embeddings" / "absent__scrfd")
    with pytest.raises(store.StoreError):
        store.write(directory, store.INDEX_SCHEMA.empty_table(), np.zeros((1, 4)), {})


def test_forget_rewrites_the_store_and_drops_unfinished_runs(lab):
    _run(lab)
    _run(lab, crops="yunet", max_chunks=1)  # unfinished
    finished = store.store_dir(lab["private"], "sface", "scrfd")
    unfinished = store.store_dir(lab["private"], "sface", "yunet")

    rows, parts = store.forget_pid(finished, "pid2", confirm=False)
    assert rows == 4 and parts == 0  # dry run: nothing changed
    assert store.open_store(finished).rows == 15

    rows, parts = store.forget_pid(finished, "pid2", confirm=True)
    st = store.open_store(finished)
    assert rows == 4 and st.rows == 11 and st.vectors.shape[0] == 11
    assert "pid2" not in st.index.column("pid").to_pylist() and st.meta["erasures"] == 1
    # surviving rows keep their own vectors
    vector, _ = st.lookup(["im-p0-0"])
    assert np.abs(vector[0] - expected_vector(10)).max() < 2e-3

    _, parts = store.forget_pid(unfinished, "pid2", confirm=True)
    assert parts > 0 and not (unfinished / store.PARTS_DIR).exists()
