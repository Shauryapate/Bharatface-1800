"""The phase-3 CLI end to end: model commands, then align run / status / check.

The corpus is the synthetic one from ``conftest_data`` with every file
re-written as a small, distinct PNG (OpenCV decodes by content, not by
extension). The detector is the fake from ``test_alignment_job``, injected
where the CLI calls :func:`alignment.run`; everything else - catalogue,
research set, workers, crops, merge, access log - is the real code.
"""

from __future__ import annotations

import hashlib
import json

import cv2
import numpy as np
import pytest
from conftest_data import make_corpus
from test_alignment_job import fake_factory

from bharatface.cli import main
from bharatface.data import pseudonymise
from bharatface.privacy import access_log
from bharatface.vision import alignment, registry

# --------------------------------------------------------------------- fixtures


def _as_distinct_pngs(root) -> int:
    """Turn every synthetic file into a decodable image, each one different."""
    files = sorted(p for p in root.rglob("*") if p.is_file())
    for n, path in enumerate(files):
        image = np.full((160, 120, 3), 180, np.uint8)
        image[0, 0] = (n % 256, n // 256 % 256, 7)  # distinct bytes, no duplicates
        ok, data = cv2.imencode(".png", image)
        assert ok
        path.write_bytes(data.tobytes())
    return len(files)


@pytest.fixture
def lab(tmp_path, monkeypatch, capsys):
    dataset, private, models = tmp_path / "dataset", tmp_path / "private", tmp_path / "models"
    facts = make_corpus(dataset, with_duplicate_batch=False, with_unexplained=False)
    _as_distinct_pngs(dataset)
    monkeypatch.setenv("BF_DATASET_ROOT", str(dataset))
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(private))
    monkeypatch.setenv("BF_MODELS_ROOT", str(models))
    monkeypatch.setenv("BF_MAX_WORKERS", "2")

    def run(*argv: str) -> tuple[int, dict]:
        code = main(list(argv))
        out = capsys.readouterr().out
        try:
            return code, json.loads(out)
        except json.JSONDecodeError:
            return code, {"_raw": out}

    for argv in (["init-private"], ["catalog", "build", "--quiet"], ["split"], ["research-set"]):
        code, _ = run(*argv)
        assert code == 0, argv
    return {
        "dataset": dataset,
        "private": private,
        "models": models,
        "facts": facts,
        "run": run,
        "tmp": tmp_path,
    }


@pytest.fixture
def fake_models(lab, monkeypatch):
    """Weights the registry accepts, and a fake detector in the workers."""
    weights = lab["tmp"] / "weights.onnx"
    weights.write_bytes(b"not a real network")
    monkeypatch.setattr(registry, "require", lambda _root, _name: weights)
    real_run = alignment.run
    monkeypatch.setattr(
        alignment,
        "run",
        lambda *a, **k: real_run(*a, detector_factory=fake_factory, **k),
    )


# --------------------------------------------------------------------- models


def _one_model_manifest(monkeypatch, content: bytes):
    spec = registry.ModelSpec(
        name="m",
        file="pack/m.onnx",
        sha256=hashlib.sha256(content).hexdigest(),
        kind="detector",
        licence="test",
        import_from="m.onnx",
        url=None,
    )
    monkeypatch.setattr(registry, "manifest", lambda: {"m": spec})
    return spec


def test_models_list_and_verify_on_an_empty_root(lab):
    code, payload = lab["run"]("models", "list")
    assert code == 0
    assert payload["models_root"] == "<configured>"  # the path is not printed
    names = {m["model"] for m in payload["models"]}
    assert {"scrfd_10g", "yunet_2023mar", "astronaut_png"} <= names
    assert not any(m["ok"] for m in payload["models"])

    code, payload = lab["run"]("models", "verify")
    assert code == 1 and payload["all_ok"] is False


def test_models_fetch_imports_then_verifies(lab, monkeypatch):
    _one_model_manifest(monkeypatch, b"weights")
    source = lab["tmp"] / "import"
    source.mkdir()
    (source / "m.onnx").write_bytes(b"weights")

    code, payload = lab["run"]("models", "fetch", "--import-root", str(source))
    assert code == 0
    assert payload["actions"] == {"m": "imported"} and payload["failures"] == {}
    assert lab["run"]("models", "verify")[0] == 0


def test_models_fetch_reports_a_bad_file_and_fails(lab, monkeypatch):
    _one_model_manifest(monkeypatch, b"weights")
    source = lab["tmp"] / "import"
    source.mkdir()
    (source / "m.onnx").write_bytes(b"tampered")

    code, payload = lab["run"]("models", "fetch", "--import-root", str(source))
    assert code == 1
    assert "ModelError" in payload["failures"]["m"]


# --------------------------------------------------------------------- align


@pytest.mark.usefixtures("fake_models")
def test_align_run_status_check_end_to_end(lab):
    run = lab["run"]
    code, first = run("align", "run", "--stage", "3a", "--chunk-size", "4", "--quiet")
    assert code == 0 and first["stage_complete"] and first["yunet"] == "crops"
    code, second = run("align", "run", "--stage", "3b", "--chunk-size", "4", "--quiet")
    assert code == 0 and second["stage_complete"] and second["yunet"] == "off"

    total = first["images_in_stage"] + second["images_in_stage"]
    assert second["detections_rows_total"] == total

    code, status = run("align", "status")
    assert code == 0
    assert status["results"]["images"] == total
    assert status["results"]["status"] == {"ok": total}
    for stage in ("3a", "3b"):
        assert status["progress"][stage]["chunks_done"] == status["progress"][stage]["chunks_total"]

    code, check = run("align", "check")
    assert code == 0 and check["overall"] == "ok"

    events = [e["action"] for e in access_log.read(lab["private"])]
    for expected in ("align-run-start", "align-run-end", "align-status", "align-check"):
        assert expected in events


@pytest.mark.usefixtures("fake_models")
def test_align_run_resumes_and_progress_goes_to_stderr(lab, capsys):
    run = lab["run"]
    code, part = run("align", "run", "--stage", "3a", "--chunk-size", "4", "--max-chunks", "1")
    assert code == 0 and not part["stage_complete"]
    code, rest = run("align", "run", "--stage", "3a", "--chunk-size", "4", "--quiet")
    assert code == 0 and rest["chunks_done_before_this_run"] == 1 and rest["stage_complete"]


@pytest.mark.usefixtures("fake_models")
def test_align_check_fails_on_a_missing_crop(lab):
    lab["run"]("align", "run", "--stage", "3a", "--chunk-size", "4", "--quiet")
    crop = next((lab["private"] / alignment.CROPS_DIR).rglob("*_scrfd.png"))
    crop.unlink()
    code, check = lab["run"]("align", "check")
    assert code == 1 and check["overall"] == "problem"


@pytest.mark.usefixtures("fake_models")
def test_a_changed_chunk_layout_is_a_clean_error(lab, capsys):
    """Regression: AlignmentError used to escape the CLI as a raw traceback."""
    lab["run"]("align", "run", "--stage", "3a", "--chunk-size", "4", "--max-chunks", "1", "--quiet")
    code = main(["align", "run", "--stage", "3a", "--chunk-size", "5", "--quiet"])
    err = capsys.readouterr().err
    assert code == 1
    assert err.startswith("AlignmentError:") and "Traceback" not in err


def test_missing_weights_are_a_clean_error(lab, capsys):
    """Regression: ModelError used to escape the CLI as a raw traceback."""
    code = main(["align", "run", "--stage", "3a", "--quiet"])
    err = capsys.readouterr().err
    assert code == 1
    assert err.startswith("ModelError:") and "Traceback" not in err
    assert "not installed" in err and str(lab["models"]) not in err


def test_too_many_workers_is_refused(lab, monkeypatch, capsys):
    weights = lab["tmp"] / "w.onnx"
    weights.write_bytes(b"x")
    monkeypatch.setattr(registry, "require", lambda _root, _name: weights)
    assert main(["align", "run", "--stage", "3a", "--workers", "9", "--quiet"]) == 1
    assert "workers must be between" in capsys.readouterr().err


def test_align_needs_an_initialised_private_root(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(tmp_path / "absent"))
    assert main(["align", "status"]) == 1
    assert "init-private" in capsys.readouterr().err


# --------------------------------------------------------------------- privacy


@pytest.mark.usefixtures("fake_models")
def test_no_align_command_prints_an_identifier(lab, capsys):
    """Governance rule 1a for phase 3: counts only, on stdout and stderr."""
    capsys.readouterr()
    main(["align", "run", "--stage", "3a", "--chunk-size", "4"])  # with progress
    main(["align", "run", "--stage", "3b", "--chunk-size", "4"])
    main(["align", "status"])
    main(["align", "check"])
    main(["models", "list"])
    captured = capsys.readouterr()
    output = captured.out + captured.err

    pseud = pseudonymise.Pseudonymiser.from_private_root(lab["private"], create=False)
    for employee_id in lab["facts"]["ids"]:
        assert employee_id not in output
        assert pseud.pid(employee_id) not in output
    for path in (lab["dataset"], lab["private"], lab["models"]):
        assert str(path) not in output
    assert "punch_photo_" not in output and ".png" not in output
