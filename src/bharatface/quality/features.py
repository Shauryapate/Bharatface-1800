"""Quality features of one probe photo (RQ3), and the job that tabulates them.

Pixel features are computed from the **SCRFD-aligned 112x112 crop** that phase
3 wrote losslessly (A58), so every feature sees exactly the pixels the
recognisers saw. Geometry features come from the phase-3 detection records.
Definitions are frozen in ``studies/plan_rq3.yaml`` (``rq3.features``); this
module implements them and nothing else.

Four families:

* **pixel** (in M-primary): brightness percentiles, dark/bright clipping,
  RMS contrast, left-right lighting asymmetry, a noise estimate;
* **geometry** (in M-primary): eye distance, face size, |yaw|, |roll|,
  alignment residual, second-face area ratio, detector disagreement, hour;
* **blur** (comparator, never in M-primary): Laplacian variance, gradient
  energy, high-frequency share;
* **confidence** (comparator, never in M-primary): SCRFD, YuNet and
  second-face detector scores.

**Missing is missing.** A probe whose crop or record is absent, unreadable or
invalid gets a status naming the first reason and no feature values; nothing is
filled in with zero or an average. Two values are *defined* as zero rather than
imputed: the second-face area ratio and second-face score when SCRFD found
exactly one face (there is no second face), and the YuNet score when YuNet ran
and found no face. The detector disagreement has no definition without a YuNet
face, so such a probe is excluded and counted.

**Privacy.** The job reads crops of the requested split only - the split is
checked before any file is opened, and ``test`` is refused - prints nothing per
image and writes one table into the private folder.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..errors import BharatFaceError
from ..protocols import build as protocols
from ..vision import alignment

FEATURE_VERSION = "quality-features/v1"
QUALITY_DIR = "quality"
IST_OFFSET_MS = protocols.IST_OFFSET_MS
MIN_SIDE = 16
DARK_LEVEL = 10
BRIGHT_LEVEL = 245
HF_RADIUS = 0.25  # cycles per pixel; Nyquist is 0.5
NME_CAP = 1.0

PIXEL = (
    "lum_p05",
    "lum_p50",
    "lum_p95",
    "clip_dark",
    "clip_bright",
    "contrast",
    "lr_asymmetry",
    "noise_sigma",
)
GEOMETRY = (
    "log_iod",
    "log_face_frac",
    "abs_yaw",
    "abs_roll",
    "align_residual",
    "second_area_ratio",
    "det_disagree_nme",
    "hour_sin",
    "hour_cos",
)
BLUR = ("blur_log_lap_var", "blur_log_grad_energy", "blur_hf_share")
CONFIDENCE = ("det_scrfd_score", "det_yunet_score", "det_second_score")
FAMILIES = {"pixel": PIXEL, "geometry": GEOMETRY, "blur": BLUR, "confidence": CONFIDENCE}
ALL_FEATURES = PIXEL + GEOMETRY + BLUR + CONFIDENCE

OK = "ok"
# Reasons a probe has no features, in the order they are checked.
REASONS = (
    "no_detection_record",
    "no_crop",
    "unreadable_crop",
    "invalid_crop",
    "geometry_missing",
    "no_yunet_face",
    "no_capture_time",
)

DETECTION_COLUMNS = (
    "image_id",
    "crop_scrfd",
    "scrfd_score",
    "scrfd_n_faces",
    "iod_px",
    "roll_deg",
    "yaw_proxy",
    "face_frac",
    "align_residual",
    "second_area_ratio",
    "second_score",
    "yunet_run",
    "yunet_found",
    "yunet_score",
    "detectors_nme",
)

TABLE_SCHEMA = pa.schema(
    [("image_id", pa.string()), ("pid", pa.string()), ("status", pa.string())]
    + [(name, pa.float64()) for name in ALL_FEATURES]
)


class FeatureError(BharatFaceError):
    pass


def family_features(families: Sequence[str]) -> tuple[str, ...]:
    return tuple(name for family in families for name in FAMILIES[family])


# --------------------------------------------------------------------- pixels


def as_luminance(image: Any) -> np.ndarray:
    """8-bit gray or BGR image -> float64 luminance in [0, 255]. Anything else raises."""
    if not isinstance(image, np.ndarray):
        raise FeatureError("an image must be a NumPy array")
    if image.dtype != np.uint8:
        raise FeatureError("an image must be 8-bit")
    if image.ndim == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    if image.ndim != 2:
        raise FeatureError("an image must be gray (H x W) or BGR (H x W x 3)")
    if min(image.shape) < MIN_SIDE:
        raise FeatureError(f"an image must be at least {MIN_SIDE} pixels on each side")
    return image.astype(np.float64)


def brightness(lum: np.ndarray) -> dict[str, float]:
    p05, p50, p95 = np.percentile(lum, [5, 50, 95])
    return {"lum_p05": p05 / 255, "lum_p50": p50 / 255, "lum_p95": p95 / 255}


def clipping(lum: np.ndarray) -> dict[str, float]:
    return {
        "clip_dark": float(np.mean(lum <= DARK_LEVEL)),
        "clip_bright": float(np.mean(lum >= BRIGHT_LEVEL)),
    }


def contrast(lum: np.ndarray) -> float:
    return float(lum.std() / 255)


def lr_asymmetry(lum: np.ndarray) -> float:
    """|mean(left half) - mean(right half)| / 255; an odd centre column is dropped."""
    half = lum.shape[1] // 2
    left, right = lum[:, :half], lum[:, lum.shape[1] - half :]
    return float(abs(left.mean() - right.mean()) / 255)


def _sobel(lum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sobel derivatives over the interior (H-2 x W-2)."""
    gx = (lum[:-2, 2:] + 2 * lum[1:-1, 2:] + lum[2:, 2:]) - (
        lum[:-2, :-2] + 2 * lum[1:-1, :-2] + lum[2:, :-2]
    )
    gy = (lum[2:, :-2] + 2 * lum[2:, 1:-1] + lum[2:, 2:]) - (
        lum[:-2, :-2] + 2 * lum[:-2, 1:-1] + lum[:-2, 2:]
    )
    return gx, gy


def noise_sigma(lum: np.ndarray) -> float:
    """Immerkaer's estimate of the noise standard deviation, on homogeneous pixels.

    The operator ``[[1,-2,1],[-2,4,-2],[1,-2,1]]`` cancels smooth image structure
    and keeps pixel noise. Edges would leak into it, so only the homogeneous
    half of the interior (Sobel magnitude at or below its median) is used
    (edge exclusion after Tai and Yang). Divided by 255.
    """
    c = lum[1:-1, 1:-1]
    n = lum[:-2, :-2] + lum[:-2, 2:] + lum[2:, :-2] + lum[2:, 2:]
    e = lum[:-2, 1:-1] + lum[2:, 1:-1] + lum[1:-1, :-2] + lum[1:-1, 2:]
    response = np.abs(n - 2 * e + 4 * c)
    gx, gy = _sobel(lum)
    magnitude = np.hypot(gx, gy)
    flat = magnitude <= np.median(magnitude)
    return float(math.sqrt(math.pi / 2) / 6 * response[flat].mean() / 255)


def blur_measures(lum: np.ndarray) -> dict[str, float]:
    """The blur comparator family. Higher = sharper for all three."""
    lap = lum[:-2, 1:-1] + lum[2:, 1:-1] + lum[1:-1, :-2] + lum[1:-1, 2:] - 4 * lum[1:-1, 1:-1]
    gx, gy = _sobel(lum)
    spectrum = np.abs(np.fft.fft2(lum - lum.mean())) ** 2
    fy = np.fft.fftfreq(lum.shape[0])[:, None]
    fx = np.fft.fftfreq(lum.shape[1])[None, :]
    total = float(spectrum.sum())
    high = float(spectrum[np.hypot(fx, fy) > HF_RADIUS].sum())
    return {
        "blur_log_lap_var": math.log1p(float(lap.var())),
        "blur_log_grad_energy": math.log1p(float(np.mean(gx**2 + gy**2))),
        "blur_hf_share": high / total if total > 0 else 0.0,
    }


def pixel_features(image: Any) -> dict[str, float]:
    """Every pixel-based feature (pixel and blur families) of one crop."""
    lum = as_luminance(image)
    out: dict[str, float] = {}
    out.update(brightness(lum))
    out.update(clipping(lum))
    out["contrast"] = contrast(lum)
    out["lr_asymmetry"] = lr_asymmetry(lum)
    out["noise_sigma"] = noise_sigma(lum)
    out.update(blur_measures(lum))
    return {k: float(v) for k, v in out.items()}


# --------------------------------------------------------------------- geometry


def _finite(value: Any) -> bool:
    return value is not None and isinstance(value, int | float) and math.isfinite(value)


def ist_hour(captured_ms: int) -> float:
    """Fractional hour of day in India Standard Time."""
    return ((int(captured_ms) + IST_OFFSET_MS) % protocols.DAY_MS) / 3_600_000


def record_features(
    record: Mapping[str, Any], captured_ms: int | None
) -> tuple[str, dict[str, float]]:
    """(status, geometry + confidence features) from one detection record."""
    needed = ("iod_px", "face_frac", "roll_deg", "yaw_proxy", "align_residual", "scrfd_score")
    if not all(_finite(record.get(k)) for k in needed):
        return "geometry_missing", {}
    if record["iod_px"] <= 0 or record["face_frac"] <= 0:
        return "geometry_missing", {}
    n_faces = record.get("scrfd_n_faces")
    if n_faces == 1:
        second_area, second_score = 0.0, 0.0
    elif _finite(record.get("second_area_ratio")) and _finite(record.get("second_score")):
        second_area, second_score = record["second_area_ratio"], record["second_score"]
    else:
        return "geometry_missing", {}
    if not (record.get("yunet_found") and _finite(record.get("detectors_nme"))):
        return "no_yunet_face", {}
    if not _finite(record.get("yunet_score")):
        return "geometry_missing", {}
    if captured_ms is None:
        return "no_capture_time", {}
    angle = 2 * math.pi * ist_hour(captured_ms) / 24
    out = {
        "log_iod": math.log(record["iod_px"]),
        "log_face_frac": math.log(record["face_frac"]),
        "abs_yaw": abs(record["yaw_proxy"]),
        "abs_roll": abs(record["roll_deg"]),
        "align_residual": record["align_residual"],
        "second_area_ratio": second_area,
        "det_disagree_nme": min(NME_CAP, record["detectors_nme"]),
        "hour_sin": math.sin(angle),
        "hour_cos": math.cos(angle),
        "det_scrfd_score": record["scrfd_score"],
        "det_yunet_score": record["yunet_score"],
        "det_second_score": second_score,
    }
    return OK, {k: float(v) for k, v in out.items()}


# --------------------------------------------------------------------- the job


def table_path(private_root: Path, split: str) -> Path:
    protocols.check_split(split)
    return private_root / QUALITY_DIR / f"features-{split}.parquet"


def meta_path(private_root: Path, split: str) -> Path:
    return table_path(private_root, split).with_suffix(".json")


def _read_crop(path: Path) -> np.ndarray | None:
    return cv2.imread(os.fspath(path), cv2.IMREAD_COLOR)


def compute(
    private_root: Path,
    catalog: pa.Table,
    research: pa.Table,
    splits: pa.Table,
    detections: pa.Table,
    split: str,
    *,
    read: Callable[[Path], np.ndarray | None] = _read_crop,
) -> pa.Table:
    """One row per research-set punch of ``split``; nothing outside the split is opened."""
    protocols.check_split(split)  # before anything else: test is refused here
    split_of = dict(
        zip(splits.column("pid").to_pylist(), splits.column("split").to_pylist(), strict=True)
    )
    images = [
        i for i in protocols.split_images(catalog, research, splits, split) if i.role == "punch"
    ]
    if any(split_of.get(i.pid) != split for i in images):  # pragma: no cover - defensive
        raise FeatureError("an image outside the requested split was selected")
    missing_cols = [c for c in DETECTION_COLUMNS if c not in detections.column_names]
    if missing_cols:
        raise FeatureError(f"detection records lack columns: {', '.join(missing_cols)}")
    wanted = {i.image_id for i in images}
    records = {
        r["image_id"]: r
        for r in detections.select(list(DETECTION_COLUMNS)).to_pylist()
        if r["image_id"] in wanted
    }
    rows = []
    for image in images:
        row: dict[str, Any] = {"image_id": image.image_id, "pid": image.pid}
        status, values = _features_for(private_root, image, records.get(image.image_id), read)
        row["status"] = status
        row.update({name: values.get(name) if status == OK else None for name in ALL_FEATURES})
        rows.append(row)
    return pa.Table.from_pylist(rows, schema=TABLE_SCHEMA)


def _features_for(private_root, image, record, read) -> tuple[str, dict[str, float]]:
    if record is None:
        return "no_detection_record", {}
    if not record.get("crop_scrfd"):
        return "no_crop", {}
    path = alignment.crop_path(private_root, image.pid, image.image_id, "scrfd")
    if not path.is_file():
        return "no_crop", {}
    crop = read(path)
    if crop is None or getattr(crop, "size", 0) == 0:
        return "unreadable_crop", {}
    try:
        pixels = pixel_features(crop)
    except FeatureError:
        return "invalid_crop", {}
    status, geometry = record_features(record, image.captured_ms)
    if status != OK:
        return status, {}
    return OK, {**pixels, **geometry}


def summary(table: pa.Table) -> dict[str, Any]:
    statuses = Counter(table.column("status").to_pylist())
    return {
        "probes": table.num_rows,
        "with_features": statuses.get(OK, 0),
        "missing_by_reason": {r: statuses[r] for r in REASONS if statuses.get(r)},
    }


def write(private_root: Path, split: str, table: pa.Table) -> dict[str, Any]:
    """Freeze the table; refuse to replace a different one (remove it deliberately)."""
    target = table_path(private_root, split)
    meta_file = meta_path(private_root, split)
    digest = protocols.content_hash(table)
    if meta_file.is_file():
        previous = json.loads(meta_file.read_text())
        if previous.get("sha256") == digest:
            return {**previous, "unchanged": True}
        raise FeatureError(
            "a different quality-feature table exists for this split; remove it "
            "deliberately to rebuild it (models fitted on it must then be refitted)"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.parent.chmod(0o700)
    tmp = target.with_name(target.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(target)
    target.chmod(0o600)
    meta = {"version": FEATURE_VERSION, "split": split, "sha256": digest, **summary(table)}
    tmp = meta_file.with_name(meta_file.name + ".tmp")
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True))
    tmp.replace(meta_file)
    meta_file.chmod(0o600)
    return {**meta, "unchanged": False}


def load(private_root: Path, split: str) -> tuple[pa.Table, dict[str, Any]]:
    """The frozen table of one split, re-hashed (a table changed by 'forget' is refused)."""
    meta_file = meta_path(private_root, split)
    if not meta_file.is_file():
        raise FeatureError(f"no quality features for split '{split}'; run 'quality features'")
    meta = json.loads(meta_file.read_text())
    table = pq.read_table(table_path(private_root, split))
    if protocols.content_hash(table) != meta.get("sha256"):
        raise FeatureError(
            "the quality-feature table no longer matches its hash (e.g. after an "
            "erasure); rebuild it and refit the models"
        )
    if meta.get("version") != FEATURE_VERSION:
        raise FeatureError("the quality-feature table was built by another feature version")
    return table, meta


def read_detections(private_root: Path) -> pa.Table:
    path = private_root / alignment.DETECTIONS_FILE
    if not path.is_file():
        raise FeatureError("no detection records; run 'align run' first")
    available = pq.read_schema(path).names
    return pq.read_table(path, columns=[c for c in DETECTION_COLUMNS if c in available])
