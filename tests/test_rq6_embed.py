"""R0 (``fusion embed``): the training-only embedding stores - synthetic data only.

Every test runs on a generated world. The weights check and the model loader are
patched (no ONNX weights are installed and none may be downloaded); the rest of
R0 runs, including the pinned reads, the crop reader, the hashes and the counts.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
from conftest_quality import build_quality_lists, make_quality_world, texture
from conftest_rq6 import build_train_stores, write_registration_crops

from bharatface.fusion import embed as fe
from bharatface.privacy import export, forget
from bharatface.store import embeddings as store
from bharatface.studies import plan_rq6
from bharatface.vision import alignment
from bharatface.vision import embedding as vembedding

TCFG = plan_rq6.load_training()
PIPE = "sface@scrfd"


@pytest.fixture
def world(tmp_path):
    root = tmp_path / "private"
    w = make_quality_world(root, train=12, val=8, test=4, punches=4, seed=11)
    build_quality_lists(root, w)
    return root, w


def _p1(root, directory="train"):
    return pq.read_table(fe.list_path(root, directory, "P1"))


# --------------------------------------------------------------------- the image union


def test_union_is_the_training_lists_p1_rows_in_image_id_order(world):
    root, _ = world
    items, facts = fe.training_union(root, TCFG, require_pins=False)
    ids = [i.image_id for i in items]
    assert ids == sorted(set(ids))
    raw = _p1(root).to_pylist()
    assert set(ids) == {r["image_id"] for r in raw}  # the clean lists are subsets
    roles = {i.image_id: i.role for i in items}
    for r in raw:
        assert roles[r["image_id"]] == ("punch" if r["side"] == "probe" else "registration")
    assert facts["requested"] == {
        "punch": sum(1 for r in raw if r["side"] == "probe"),
        "registration": sum(1 for r in raw if r["side"] == "reference"),
    }
    assert facts["duplicates_merged"] > 0 and facts["conflicts"] == 0
    assert facts["lists"] == sorted(TCFG["lists"])


def test_a_list_that_disagrees_about_a_person_is_refused(world):
    root, _ = world
    path = fe.list_path(root, "train-clean", "P1")
    table = _p1(root, "train-clean")
    rows = table.to_pylist()
    rows[0] = {**rows[0], "pid": "someone-else"}
    pq.write_table(table.schema.empty_table().from_pylist(rows, schema=table.schema), path)
    with pytest.raises(fe.EmbedError, match="disagree about an image"):
        fe.training_union(root, TCFG, require_pins=False)


def test_a_table_that_differs_from_its_pin_is_refused(world):
    root, _ = world
    with pytest.raises(fe.EmbedError, match="pinned content hash"):
        fe.training_union(root, TCFG)  # the synthetic lists are not the frozen ones
    with pytest.raises(fe.EmbedError, match="no P1 table"):
        fe.read_pinned(root, "train-missing", "P1", "x", require_pins=False)


# --------------------------------------------------------------------- manifests and hashes


def test_manifest_encoding_is_exactly_as_specified():
    items = [fe.Item("b2", "p1", "punch"), fe.Item("a1", "p2", "registration")]
    expect = hashlib.sha256(b"b2\x1fpunch\na1\x1fregistration\n").hexdigest()
    assert fe.manifest_sha256(items) == expect
    assert fe.manifest_sha256(items) != fe.manifest_sha256(list(reversed(items)))
    pairs = [("a1", "f" * 64)]
    assert fe.crops_sha256(pairs) == hashlib.sha256(b"a1\x1f" + b"f" * 64 + b"\n").hexdigest()


def test_the_crop_is_hashed_from_the_exact_bytes_that_are_decoded(world):
    root, w = world
    row = next(r for r in w["catalog"].to_pylist() if r["role"] == "punch")
    path = alignment.crop_path(root, row["pid"], row["image_id"], "scrfd")
    data, image = fe.read_crop(path)
    assert hashlib.sha256(data).hexdigest() == hashlib.sha256(path.read_bytes()).hexdigest()
    assert np.array_equal(image, cv2.imread(str(path), cv2.IMREAD_COLOR))
    assert fe.read_crop(path.with_name("absent.png")) is None


def test_a_changed_crop_changes_the_recorded_crop_hash(world, monkeypatch):
    root, w = world
    first = build_train_stores(root, w, TCFG, monkeypatch, pipelines=[PIPE])
    before = json.loads(
        (
            root / store.EMBEDDINGS_DIR / TCFG["stores"][PIPE]["directory"] / store.META_FILE
        ).read_text()
    )
    shutil.rmtree(root / store.EMBEDDINGS_DIR / TCFG["stores"][PIPE]["directory"])
    row = next(r for r in w["catalog"].to_pylist() if r["role"] == "punch")
    path = alignment.crop_path(root, row["pid"], row["image_id"], "scrfd")
    cv2.imwrite(str(path), texture(np.random.default_rng(7), dark=True))
    build_train_stores(root, w, TCFG, monkeypatch, pipelines=[PIPE])
    after = json.loads(
        (
            root / store.EMBEDDINGS_DIR / TCFG["stores"][PIPE]["directory"] / store.META_FILE
        ).read_text()
    )
    assert after["crops_sha256"] != before["crops_sha256"]
    assert after["manifest_sha256"] == before["manifest_sha256"]  # the image set is unchanged
    assert first["stores"][PIPE]["rows"] == after["rows"]


# --------------------------------------------------------------------- the store


def test_the_store_holds_the_union_and_records_its_provenance(world, monkeypatch):
    root, w = world
    result = build_train_stores(root, w, TCFG, monkeypatch)
    items, _ = fe.training_union(root, TCFG, require_pins=False)
    for pipeline in TCFG["pipelines"]:
        spec = TCFG["stores"][pipeline]
        st = store.open_store(root / store.EMBEDDINGS_DIR / spec["directory"])
        rows = st.index.to_pylist()
        ids = [r["image_id"] for r in rows]
        assert ids == sorted(ids) == [i.image_id for i in items]
        assert {r["pid"] for r in rows} <= {i.pid for i in items}
        assert st.vectors.dtype == np.float16
        assert st.vectors.shape == (len(items), st.meta["dim"])
        meta = st.meta
        assert meta["version"] == fe.STORE_VERSION
        assert meta["training_config_sha256"] == TCFG["sha256"]
        assert meta["split"] == "train" and meta["pipeline"] == pipeline
        assert meta["model_sha256"] == spec["weights_sha256"]
        assert meta["source_lists"] == {n: e["p1_sha256"] for n, e in sorted(TCFG["lists"].items())}
        assert set(meta["implementation"]["files"]) == set(fe.CODE_MODULES)
        assert meta["runtime"]["chunk_size"] == 64
        assert isinstance(meta["runtime"]["threads"]["opencv_threads"], int)  # stub: no ORT
        assert meta["crops_hashed"] == len(items)
        assert meta["counts"]["embedded"]["punch"] > 0
        assert meta["counts"]["embedded"]["registration"] > 0
        assert meta["counts"]["skipped"] == {}
        assert meta["embedded_manifest_sha256"] == meta["manifest_sha256"]
        assert meta["index_sha256"] and meta["vectors_sha256"]
        assert result["stores"][pipeline]["vectors_sha256"] == meta["vectors_sha256"]
        # W-1: the result records the index hash too, of the completed file itself
        done = root / store.EMBEDDINGS_DIR / TCFG["stores"][pipeline]["directory"]
        assert result["stores"][pipeline]["index_sha256"] == meta["index_sha256"]
        assert meta["index_sha256"] == fe.file_sha256(done / store.INDEX_FILE)
        assert meta["vectors_sha256"] == fe.file_sha256(done / store.VECTORS_FILE)
    assert result["training_config_sha256"] == TCFG["sha256"]


def test_the_run_is_deterministic(world, monkeypatch, tmp_path):
    root, w = world
    first = build_train_stores(root, w, TCFG, monkeypatch, pipelines=[PIPE])
    copy = tmp_path / "again"
    shutil.copytree(root, copy)
    shutil.rmtree(copy / store.EMBEDDINGS_DIR / TCFG["stores"][PIPE]["directory"])
    second = build_train_stores(copy, w, TCFG, monkeypatch, pipelines=[PIPE])
    assert second["stores"][PIPE]["vectors_sha256"] == first["stores"][PIPE]["vectors_sha256"]
    assert second["stores"][PIPE]["index_sha256"] == first["stores"][PIPE]["index_sha256"]
    assert second["manifest_sha256"] == first["manifest_sha256"]


def test_an_existing_store_is_never_overwritten(world, monkeypatch):
    root, w = world
    build_train_stores(root, w, TCFG, monkeypatch, pipelines=[PIPE])
    with pytest.raises(fe.EmbedError, match="already exists"):
        build_train_stores(root, w, TCFG, monkeypatch, pipelines=[PIPE])


def test_missing_and_unreadable_crops_are_counted_not_embedded(world, monkeypatch):
    root, w = world
    write_registration_crops(root, w)
    items, _ = fe.training_union(root, TCFG, require_pins=False)
    gone = next(i for i in items if i.role == "registration")
    alignment.crop_path(root, gone.pid, gone.image_id, "scrfd").unlink()
    broken = next(i for i in items if i.role == "punch")
    alignment.crop_path(root, broken.pid, broken.image_id, "scrfd").write_bytes(b"not a png")
    result = build_train_stores(
        root, w, TCFG, monkeypatch, pipelines=[PIPE], write_registrations=False
    )
    meta = json.loads(
        (
            root / store.EMBEDDINGS_DIR / TCFG["stores"][PIPE]["directory"] / store.META_FILE
        ).read_text()
    )
    assert meta["counts"]["skipped"] == {
        "no_crop": {"registration": 1},
        "unreadable": {"punch": 1},
    }
    assert result["stores"][PIPE]["rows"] == len(items) - 2
    assert meta["embedded_manifest_sha256"] != meta["manifest_sha256"]
    assert meta["crops_hashed"] == len(items) - 2


def test_a_crop_of_the_wrong_shape_is_counted(world, monkeypatch):
    root, w = world
    write_registration_crops(root, w)
    items, _ = fe.training_union(root, TCFG, require_pins=False)
    odd = next(i for i in items if i.role == "punch")
    path = alignment.crop_path(root, odd.pid, odd.image_id, "scrfd")
    cv2.imwrite(str(path), np.zeros((64, 64, 3), np.uint8))
    build_train_stores(root, w, TCFG, monkeypatch, pipelines=[PIPE])
    meta = json.loads(
        (
            root / store.EMBEDDINGS_DIR / TCFG["stores"][PIPE]["directory"] / store.META_FILE
        ).read_text()
    )
    assert meta["counts"]["skipped"] == {"invalid_shape": {"punch": 1}}


def test_weights_that_do_not_match_their_pin_are_refused(tmp_path):
    spec = TCFG["stores"][PIPE]
    with pytest.raises(fe.EmbedError, match="not installed"):
        fe.weights_path(tmp_path, spec)
    (tmp_path / spec["weights_file"]).write_bytes(b"not the model")
    with pytest.raises(fe.EmbedError, match="pinned SHA-256"):
        fe.weights_path(tmp_path, spec)


def test_a_model_of_the_wrong_dimension_is_refused(world, monkeypatch):
    root, w = world
    write_registration_crops(root, w)
    monkeypatch.setattr(fe, "weights_path", lambda root, spec: Path(__file__))

    class Narrow:
        def embed(self, crops):
            return np.ones((len(crops), 7), np.float32)

    monkeypatch.setattr(fe.vembed, "load", lambda name, path: Narrow())
    with pytest.raises(fe.EmbedError, match="dimensions, expected"):
        fe.run(root, TCFG, models_root=root, pipelines=[PIPE], require_pins=False)


# --------------------------------------------------------------------- privacy and erasure


def test_the_store_metadata_passes_the_export_gate(world, monkeypatch):
    root, w = world
    build_train_stores(root, w, TCFG, monkeypatch)
    cat = w["catalog"]
    known = export.KnownIds(cat.column("pid").to_pylist() + cat.column("image_id").to_pylist())
    for pipeline in TCFG["pipelines"]:
        path = root / store.EMBEDDINGS_DIR / TCFG["stores"][pipeline]["directory"] / store.META_FILE
        assert export.check_file(path, path.read_bytes(), known) == [], pipeline


def test_forget_erases_a_person_from_both_training_stores(world, monkeypatch):
    root, w = world
    build_train_stores(root, w, TCFG, monkeypatch)
    pid = pq.read_table(root / "splits.parquet").to_pylist()[0]["pid"]
    before = {}
    for pipeline in TCFG["pipelines"]:
        st = store.open_store(root / store.EMBEDDINGS_DIR / TCFG["stores"][pipeline]["directory"])
        before[pipeline] = (st.index.num_rows, np.asarray(st.vectors).copy(), st.index.to_pylist())
    result = forget.forget(root, pid, confirm=True)
    assert any("vectors.npy" in k for k in result.rows_removed)
    for pipeline in TCFG["pipelines"]:
        directory = root / store.EMBEDDINGS_DIR / TCFG["stores"][pipeline]["directory"]
        st = store.open_store(directory)
        rows = st.index.to_pylist()
        assert pid not in {r["pid"] for r in rows}
        removed = before[pipeline][0] - len(rows)
        assert removed == sum(1 for r in before[pipeline][2] if r["pid"] == pid) > 0
        assert st.meta["rows"] == len(rows) == st.vectors.shape[0]
        kept = [k for k, r in enumerate(before[pipeline][2]) if r["pid"] != pid]
        assert np.array_equal(np.asarray(st.vectors), before[pipeline][1][kept])


def test_the_default_chunk_is_the_phase_four_one():
    assert fe.DEFAULT_CHUNK == vembedding.DEFAULT_CHUNK_SIZE


# --------------------------------------------------------------------- audit fixes (R0)


def _meta(root, pipeline=PIPE):
    path = root / store.EMBEDDINGS_DIR / TCFG["stores"][pipeline]["directory"] / store.META_FILE
    return json.loads(path.read_text())


def test_m3_the_record_hashes_every_module_on_the_embedding_path(world, monkeypatch):
    import sys

    root, w = world
    build_train_stores(root, w, TCFG, monkeypatch, pipelines=[PIPE])
    impl = _meta(root)["implementation"]
    assert set(impl["files"]) == {
        "bharatface.fusion.embed",
        "bharatface.vision.embed",
        "bharatface.vision.embedding",
        "bharatface.vision.alignment",
        "bharatface.store.embeddings",
        "bharatface.protocols.build",
    }
    for name, digest in impl["files"].items():
        source = Path(sys.modules[name].__file__).read_bytes()
        assert digest == hashlib.sha256(source).hexdigest(), name
    assert (
        impl["opencv_build_sha256"]
        == hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest()
    )
    for key in ("python", "numpy", "pyarrow", "onnxruntime", "opencv", "providers", "machine"):
        assert impl[key], key
    assert set(impl["cpu"]) == {"logical_cpus", "processor", "model", "flags_sha256"}


def test_m3_cpu_details_are_parsed_and_flag_order_does_not_matter(tmp_path):
    a = tmp_path / "a"
    a.write_text("processor\t: 0\nmodel name\t: Test CPU 9000\nflags\t\t: sse avx fpu\n")
    b = tmp_path / "b"
    b.write_text("model name\t: Test CPU 9000\nflags\t\t: fpu sse avx\nflags\t\t: other\n")
    ra, rb = fe.cpu_record(a), fe.cpu_record(b)
    assert ra["model"] == "Test CPU 9000"
    assert ra["flags_sha256"] == rb["flags_sha256"] == hashlib.sha256(b"avx fpu sse").hexdigest()
    missing = fe.cpu_record(tmp_path / "absent")
    assert missing["model"] is None and missing["flags_sha256"] is None


def test_m4_metadata_is_written_once_last_and_carries_the_file_hashes(world, monkeypatch):
    root, w = world
    calls = []
    original = store._atomic_write_json

    def counting(path, data):
        calls.append((Path(path).name, sorted(data)))
        directory = Path(path).parent
        assert (directory / store.INDEX_FILE).is_file()  # index and vectors already written
        assert (directory / store.VECTORS_FILE).is_file()
        return original(path, data)

    monkeypatch.setattr(store, "_atomic_write_json", counting)
    build_train_stores(root, w, TCFG, monkeypatch, pipelines=[PIPE])
    assert [c[0] for c in calls] == [store.META_FILE]  # exactly one metadata write
    assert {"index_sha256", "vectors_sha256", "rows"} <= set(calls[0][1])
    meta = _meta(root)
    directory = root / store.EMBEDDINGS_DIR / TCFG["stores"][PIPE]["directory"]
    assert meta["index_sha256"] == fe.file_sha256(directory / store.INDEX_FILE)
    assert meta["vectors_sha256"] == fe.file_sha256(directory / store.VECTORS_FILE)


def test_m4_an_interrupted_build_leaves_no_complete_store_and_is_not_overwritten(
    world, monkeypatch
):
    root, w = world

    def interrupted(path, data):
        raise OSError("power cut")

    monkeypatch.setattr(store, "_atomic_write_json", interrupted)
    with pytest.raises(OSError, match="power cut"):
        build_train_stores(root, w, TCFG, monkeypatch, pipelines=[PIPE])
    directory = root / store.EMBEDDINGS_DIR / TCFG["stores"][PIPE]["directory"]
    assert not store.is_complete(directory)  # no meta.json: never mistaken for a store
    monkeypatch.undo()
    with pytest.raises(fe.EmbedError, match="complete or partial"):
        build_train_stores(root, w, TCFG, monkeypatch, pipelines=[PIPE])
    assert (directory / store.VECTORS_FILE).is_file()  # the partial output is left alone


def test_l1_thread_settings_are_read_from_the_loaded_model():
    class Options:
        intra_op_num_threads = 1
        inter_op_num_threads = 1

    class Session:
        def get_session_options(self):
            return Options()

    class Onnx:
        session = Session()

    assert fe.thread_settings(Onnx()) == {"onnxruntime_intra_op": 1, "onnxruntime_inter_op": 1}
    assert fe.thread_settings(object()) == {"opencv_threads": cv2.getNumThreads()}


def test_l7_the_union_reuses_tables_already_read(world):
    root, _ = world
    tables = {n: _p1(root, e["directory"]) for n, e in TCFG["lists"].items()}
    a, fa = fe.training_union(root, TCFG, require_pins=False)
    b, fb = fe.training_union(root, TCFG, require_pins=False, tables=tables)
    assert a == b and fa == fb


# --------------------------------------------------------------------- isolation (R0)

FORBIDDEN_PACKAGE_FILES = ("plan_rq6.yaml", "plan_rq3.yaml", "plan.yaml", "plan_rq6_appendix.yaml")


def _r0_allowed(root):
    items, _ = fe.training_union(root, TCFG, require_pins=False)
    files = {fe.list_path(root, e["directory"], "P1").resolve() for e in TCFG["lists"].values()}
    files |= {alignment.crop_path(root, i.pid, i.image_id, "scrfd").resolve() for i in items}
    dirs = {
        (root / store.EMBEDDINGS_DIR / TCFG["stores"][p]["directory"]).resolve()
        for p in TCFG["pipelines"]
    }
    return items, files, dirs


def test_watcher_sees_every_read_channel(tmp_path, monkeypatch):
    """Self-test: each channel the harness claims to watch is really observed."""
    import pyarrow as pa
    import yaml
    from conftest_rq6 import FileWatch

    pq.write_table(pa.table({"a": [1]}), tmp_path / "t.parquet")
    np.save(tmp_path / "v.npy", np.zeros(3))
    (tmp_path / "m.json").write_text("{}")
    (tmp_path / "c.yaml").write_text("a: 1\n")
    cv2.imwrite(str(tmp_path / "i.png"), np.zeros((4, 4, 3), np.uint8))
    with FileWatch(monkeypatch) as watch:
        pq.read_table(tmp_path / "t.parquet")
        pq.read_metadata(tmp_path / "t.parquet")
        np.load(tmp_path / "v.npy")
        np.load(tmp_path / "v.npy", mmap_mode="r")
        json.loads((tmp_path / "m.json").read_text())
        with open(tmp_path / "c.yaml") as handle:
            yaml.safe_load(handle)
        (tmp_path / "i.png").read_bytes()
        cv2.imread(str(tmp_path / "i.png"))
        sorted((tmp_path).iterdir())
    seen = watch.paths()
    for name in ("t.parquet", "v.npy", "m.json", "c.yaml", "i.png"):
        assert str((tmp_path / name).resolve()) in seen, name
    assert {"pyarrow.parquet.read_table", "pyarrow.parquet.read_metadata", "cv2.imread"} <= (
        watch.channels()
    )
    assert "open" in watch.channels()
    assert str(tmp_path.resolve()) in seen  # directory listing


def test_lockdown_makes_a_forbidden_read_fail_loudly(tmp_path):
    import pyarrow as pa
    from conftest_rq6 import lock_down

    pq.write_table(pa.table({"a": [1]}), tmp_path / "secret.parquet")
    (tmp_path / "ok.json").write_text("{}")
    with lock_down(tmp_path, {(tmp_path / "ok.json").resolve()}, set()) as locked:
        assert [p.name for p in locked] == ["secret.parquet"]
        with pytest.raises(OSError):
            pq.read_table(tmp_path / "secret.parquet")
        assert (tmp_path / "ok.json").read_text() == "{}"
    assert pq.read_table(tmp_path / "secret.parquet").num_rows == 1  # modes restored


def test_r0_reads_only_its_training_inputs(tmp_path, monkeypatch):
    """R0 under a mode-000 lockdown of everything else, with every read channel watched."""
    from conftest_rq6 import FileWatch, allowed, lock_down, prepare_r0

    from bharatface.studies import plan as phase7_plan
    from bharatface.studies import plan_rq3

    root = (tmp_path / "private").resolve()
    w = make_quality_world(root, train=12, val=8, test=4, punches=4, seed=31)
    build_quality_lists(root, w)
    prepare_r0(root, w, TCFG, monkeypatch)  # stub data read now, before watching
    items, files, dirs = _r0_allowed(root)
    for module in (plan_rq6, plan_rq3, phase7_plan):
        monkeypatch.setattr(module, "load", lambda *a, **k: pytest.fail("R0 read a full plan"))
    plan_rq6.load_training.cache_clear()
    try:
        with lock_down(root, files, dirs) as locked, FileWatch(monkeypatch) as watch:
            result = fe.run(
                root, plan_rq6.load_training(), models_root=root, chunk=64, require_pins=False
            )
    finally:
        plan_rq6.load_training.cache_clear()
    assert set(result["stores"]) == set(TCFG["pipelines"])
    for p in TCFG["pipelines"]:
        assert result["stores"][p]["rows"] == len(items)
    # nothing outside the allowed inputs and outputs, through any channel
    seen = watch.under(root)
    assert seen and not [p for p in seen if not allowed(p, files, dirs)]
    # the lockdown covered the forbidden material, including other splits' crops
    names = {str(p.relative_to(root)) for p in locked}
    for must in (
        "splits.parquet",
        "catalog.parquet",
        "research_set.parquet",
        "detections.parquet",
        "protocols/val",
        "protocols/test" if (root / "protocols/test").exists() else "protocols/val-clean",
        "protocols/train/P2.parquet",
        "protocols/train/P3.parquet",
        "protocols/train/meta.json",
        "embeddings/sface__scrfd",
        "embeddings/arcface_r50__scrfd",
    ):
        assert must in names, must
    train_pids = {i.pid for i in items}
    other_crops = {r["pid"] for r in w["catalog"].to_pylist() if r["pid"] not in train_pids}
    assert other_crops and all(f"crops/{pid}" in names for pid in other_crops)
    # positive controls: the P1 tables through pyarrow, every crop through Python I/O
    parquet = {p for k, p in watch.events if k == "pyarrow.parquet.read_table"}
    for e in TCFG["lists"].values():
        assert str(fe.list_path(root, e["directory"], "P1").resolve()) in parquet
    opened = {p for k, p in watch.events if k == "open"}
    crops = {str(alignment.crop_path(root, i.pid, i.image_id, "scrfd").resolve()) for i in items}
    assert crops <= opened
    assert any(x.endswith(plan_rq6.TRAIN_CONFIG_FILE) for x in opened)
    real = str(Path("~/bharatface-private").expanduser().resolve())
    for path in watch.paths():
        assert not path.endswith(FORBIDDEN_PACKAGE_FILES), path
        assert not path.startswith(real), path


def test_r0_isolation_test_detects_a_forbidden_crop_read(tmp_path, monkeypatch):
    """Negative control: R0 reading another split's crop is recorded, even though
    the crop reader swallows the error and would count it as a missing crop."""
    from conftest_rq6 import FileWatch, lock_down, prepare_r0

    root = (tmp_path / "private").resolve()
    w = make_quality_world(root, train=10, val=6, test=4, punches=4, seed=41)
    build_quality_lists(root, w)
    prepare_r0(root, w, TCFG, monkeypatch)
    items, files, dirs = _r0_allowed(root)
    train_pids = {i.pid for i in items}
    outsider = next(r for r in w["catalog"].to_pylist() if r["pid"] not in train_pids)
    forbidden = alignment.crop_path(root, outsider["pid"], outsider["image_id"], "scrfd")
    with lock_down(root, files, dirs), FileWatch(monkeypatch) as watch:
        assert fe.read_crop(forbidden) is None  # swallowed by the reader...
    assert str(forbidden.resolve()) in watch.paths()  # ...but the attempt is recorded
