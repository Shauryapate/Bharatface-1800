"""Face recognition models: aligned 112x112 crops in, unit-length vectors out.

Every model sits behind the same small interface (architecture: ``FaceModel``):
``embed(crops) -> float32 [N, dim]``, rows L2-normalised, so the similarity of
two faces is simply the dot product of their vectors (cosine similarity).

Two models in phase 4:

* **ArcFace R50** (``w600k_r50.onnx`` from InsightFace's ``buffalo_l``): the
  baseline (A3). Research-only licence. Input ``(RGB - 127.5) / 127.5``. The
  graph starts with a convolution, with no subtraction/multiplication nodes,
  which is exactly the case where InsightFace's own loader applies that
  normalisation.
* **SFace** (OpenCV Zoo, Apache 2.0): the permissive comparison (A4). Run
  through OpenCV's own ``FaceRecognizerSF``, so its preprocessing is the
  reference implementation, not a re-implementation.

Both expect crops aligned to the same five-point ArcFace template, which is
what phase 3 produced. ONNX Runtime and OpenCV run single-threaded:
parallelism comes from worker processes (phase-1 threading finding).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

CROP = 112


class FaceModel(Protocol):
    name: str
    dim: int

    def embed(self, crops: np.ndarray) -> np.ndarray:  # pragma: no cover - protocol
        """``crops``: uint8 [N, 112, 112, 3] BGR. Returns float32 [N, dim], unit rows."""
        ...


@dataclass(frozen=True)
class RecognizerSpec:
    """How a recognition model is identified, licensed and constructed."""

    name: str  # the key used on the command line and in folder names
    manifest: str  # entry in models.yaml
    dim: int
    licence_class: str  # "research-only" | "permissive"


RECOGNIZERS: dict[str, RecognizerSpec] = {
    "arcface_r50": RecognizerSpec("arcface_r50", "arcface_r50", 512, "research-only"),
    "sface": RecognizerSpec("sface", "sface_2021dec", 128, "permissive"),
}


def l2_normalise(vectors: np.ndarray) -> np.ndarray:
    """Unit-length rows. A zero row (never produced by a real model) stays zero."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


def _check_crops(crops: np.ndarray) -> np.ndarray:
    crops = np.asarray(crops)
    if crops.ndim != 4 or crops.shape[1:] != (CROP, CROP, 3) or crops.dtype != np.uint8:
        raise ValueError("crops must be uint8 [N, 112, 112, 3]")
    return crops


def arcface_blob(crops: np.ndarray) -> np.ndarray:
    """BGR uint8 NHWC -> RGB float32 NCHW scaled to [-1, 1]."""
    rgb = _check_crops(crops)[..., ::-1].astype(np.float32)
    return np.ascontiguousarray(((rgb - 127.5) / 127.5).transpose(0, 3, 1, 2))


class ArcFaceOnnx:
    """ArcFace R50 with ONNX Runtime, one thread, batched."""

    def __init__(self, model_path: Path, batch_size: int = 16):
        os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # before import; see detect.py
        import onnxruntime as ort

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            os.fspath(model_path), options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.batch_size = batch_size
        self.name = "arcface_r50"
        self.dim = 512

    def embed(self, crops: np.ndarray) -> np.ndarray:
        crops = _check_crops(crops)
        out = np.empty((len(crops), self.dim), np.float32)
        for start in range(0, len(crops), self.batch_size):
            batch = arcface_blob(crops[start : start + self.batch_size])
            out[start : start + len(batch)] = self.session.run(None, {self.input_name: batch})[0]
        return l2_normalise(out)


class SFace:
    """SFace through OpenCV's reference ``FaceRecognizerSF`` (one image per call)."""

    def __init__(self, model_path: Path):
        cv2.setNumThreads(1)
        # OpenCV 5 prints a backend notice when the network loads; errors still show.
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        self.recognizer = cv2.FaceRecognizerSF.create(os.fspath(model_path), "")
        self.name = "sface"
        self.dim = 128

    def embed(self, crops: np.ndarray) -> np.ndarray:
        crops = _check_crops(crops)
        out = np.empty((len(crops), self.dim), np.float32)
        for i, crop in enumerate(crops):
            # The crop is already aligned, so ``feature`` is called directly
            # (``alignCrop`` would align a second time).
            out[i] = self.recognizer.feature(np.ascontiguousarray(crop)).reshape(-1)
        return l2_normalise(out)


def load(name: str, model_path: Path) -> FaceModel:
    if name == "arcface_r50":
        return ArcFaceOnnx(model_path)
    if name == "sface":
        return SFace(model_path)
    raise ValueError(f"unknown recognition model '{name}'")
