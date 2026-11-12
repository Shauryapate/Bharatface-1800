"""The phase-4 CLI: protocols, embeddings and the benchmark, end to end."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest_eval import make_world, write_embeddings
from test_embedding_job import fake_factory

from bharatface.cli import main
from bharatface.privacy import access_log
from bharatface.vision import alignment, embedding, registry


@pytest.fixture
def lab(tmp_path, monkeypatch, capsys):
    private = tmp_path / "private"
    facts = make_world(private)
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(private))
    monkeypatch.setenv("BF_MODELS_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("BF_MAX_WORKERS", "2")

    def run(*argv):
        code = main(list(argv))
        out = capsys.readouterr().out
        try:
            return code, json.loads(out)
        except json.JSONDecodeError:
            return code, {"_raw": out}

    return {"private": private, "facts": facts, "run": run, "tmp": tmp_path}


def test_protocols_build_and_status(lab):
    code, meta = lab["run"]("protocols", "build", "--split", "val")
    assert code == 0 and set(meta["hashes"]) == {"P1", "P2", "P3"}
    code, again = lab["run"]("protocols", "build")
    assert code == 0 and again["unchanged"]
    code, status = lab["run"]("protocols", "status")
    assert code == 0 and list(status["protocols"]) == ["val"]
    entries = access_log.read(lab["private"])
    assert any(e["action"] == "protocols-build" and e["split"] == "val" for e in entries)


def test_the_test_split_is_a_clean_error(lab, capsys):
    for argv in (
        ["protocols", "build", "--split", "test"],
        ["benchmark", "run", "--split", "test"],
    ):
        assert main(argv) == 1
        err = capsys.readouterr().err
        assert err.startswith("ProtocolError:") and "phase 11" in err and "Traceback" not in err


def test_benchmark_run_prints_headline_numbers_only(lab):
    write_embeddings(lab["private"], lab["facts"])
    lab["run"]("protocols", "build")
    code, out = lab["run"](
        "benchmark", "run", "--pipelines", "arcface_r50@scrfd", "--bootstrap", "20", "--quiet"
    )
    assert code == 0 and out["split"] == "val"
    head = out["headline"]["arcface_r50@scrfd"]
    assert head["P3_rank1"] == 1.0 and head["P1_e2e_eer"] == pytest.approx(0)
    assert (lab["private"] / "runs" / out["run"] / "metrics.json").is_file()


def test_benchmark_without_embeddings_is_a_clean_error(lab, capsys):
    lab["run"]("protocols", "build")
    assert main(["benchmark", "run", "--quiet"]) == 1
    assert capsys.readouterr().err.startswith("StoreError:")


def test_unknown_pipeline_is_a_clean_error(lab, capsys):
    assert main(["benchmark", "run", "--pipelines", "vgg@scrfd"]) == 1
    assert capsys.readouterr().err.startswith("BenchmarkError:")


def _detections_and_crops(private, facts):
    rows = []
    for k, r in enumerate(facts["research"].to_pylist()):
        rows.append({**r, "status": "ok", "crop_scrfd": True, "crop_yunet": False})
        path = alignment.crop_path(private, r["pid"], r["image_id"], "scrfd")
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.full((112, 112, 3), k % 250, np.uint8))
    pq.write_table(pa.Table.from_pylist(rows), private / alignment.DETECTIONS_FILE)
    return len(rows)


def test_embed_run_and_status(lab, monkeypatch):
    n = _detections_and_crops(lab["private"], lab["facts"])
    weights = lab["tmp"] / "w.onnx"
    weights.write_bytes(b"x")
    monkeypatch.setattr(registry, "require", lambda _root, _name: weights)
    real_run = embedding.run
    monkeypatch.setattr(
        embedding, "run", lambda *a, **k: real_run(*a, model_factory=fake_factory, **k)
    )
    code, out = lab["run"]("embed", "run", "--model", "sface", "--chunk-size", "64", "--quiet")
    assert code == 0 and out["store_complete"] and out["rows_in_store"] == n
    code, status = lab["run"]("embed", "status")
    assert code == 0 and status["pipelines"][0]["rows"] == n


def test_embed_run_needs_alignment_results(lab, capsys):
    assert main(["embed", "run", "--model", "sface", "--quiet"]) == 1
    assert "align run" in capsys.readouterr().err


def test_embed_run_needs_verified_weights(lab, capsys):
    _detections_and_crops(lab["private"], lab["facts"])
    assert main(["embed", "run", "--model", "arcface_r50", "--quiet"]) == 1
    assert capsys.readouterr().err.startswith("ModelError:")


def test_no_eval_command_prints_an_identifier(lab, capsys):
    write_embeddings(lab["private"], lab["facts"])
    capsys.readouterr()
    for argv in (
        ["protocols", "build"],
        ["protocols", "status"],
        ["embed", "status"],
        ["benchmark", "run", "--pipelines", "arcface_r50@scrfd", "--bootstrap", "10"],
    ):
        main(argv)
    captured = capsys.readouterr()
    output = captured.out + captured.err
    for split_pids in lab["facts"]["pids"].values():
        for pid in split_pids:
            assert pid not in output
    assert "img-" not in output and str(lab["private"]) not in output
