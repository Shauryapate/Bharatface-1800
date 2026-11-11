"""CPU micro-benchmark for comparing Docker with a native run.

The workload mirrors the per-image arithmetic of later phases without needing
any model or any real image: decode-sized synthetic frames are resized,
converted to grey, filtered (Laplacian, the blur measure) and a 512-d
embedding-sized matrix product is run. Everything is single-threaded so the
result reflects one worker's speed.

The number is only meaningful *relative* to another run on the same machine.
"""

from __future__ import annotations

import os
import platform
import statistics
import time
from dataclasses import asdict, dataclass

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402


@dataclass(frozen=True)
class BenchResult:
    frames_per_second_median: float
    frames_per_second_min: float
    frames_per_second_max: float
    repeats: int
    frames_per_repeat: int
    python: str
    numpy: str
    opencv: str
    in_container: bool

    def as_dict(self) -> dict:
        return asdict(self)


def _in_container() -> bool:
    return os.path.exists("/.dockerenv") or os.environ.get("BF_IN_CONTAINER") == "1"


def _one_frame(frame: np.ndarray, weights: np.ndarray, vec: np.ndarray) -> float:
    small = cv2.resize(frame, (448, 336), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.Laplacian(grey, cv2.CV_64F).var()
    crop = cv2.resize(small[40:296, 96:352], (112, 112), interpolation=cv2.INTER_LINEAR)
    feats = crop.astype(np.float32).reshape(-1)[:512] / 255.0
    emb = weights @ feats + vec
    return float(blur) + float(emb[0])


def run_benchmark(repeats: int = 5, frames: int = 200, seed: int = 1800) -> BenchResult:
    if repeats < 1 or frames < 1:
        raise ValueError("repeats and frames must be positive")
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    frame_bank = rng.integers(0, 256, size=(8, 640, 480, 3), dtype=np.uint8)
    weights = rng.standard_normal((512, 512), dtype=np.float32)
    vec = rng.standard_normal(512, dtype=np.float32)

    _one_frame(frame_bank[0], weights, vec)  # warm-up
    rates = []
    for _ in range(repeats):
        start = time.perf_counter()
        for i in range(frames):
            _one_frame(frame_bank[i % len(frame_bank)], weights, vec)
        rates.append(frames / (time.perf_counter() - start))

    return BenchResult(
        frames_per_second_median=round(statistics.median(rates), 2),
        frames_per_second_min=round(min(rates), 2),
        frames_per_second_max=round(max(rates), 2),
        repeats=repeats,
        frames_per_repeat=frames,
        python=platform.python_version(),
        numpy=np.__version__,
        opencv=cv2.__version__,
        in_container=_in_container(),
    )
