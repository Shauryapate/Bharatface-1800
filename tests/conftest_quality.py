"""A synthetic world for RQ3 (phase 8): generated crops with a planted failure driver.

No photograph, no model, no real person. Every punch "crop" is a generated
112x112 texture. A punch is *hard* (its embedding is very noisy, so its genuine
comparison almost surely fails) with a probability set by a planted driver:

* ``dark``: under-exposed crops (mean luminance 70 levels lower, texture
  unchanged) are hard with probability ``p_hard`` -> brightness features of
  M-primary see the cause; blur measures and detector scores do not;
* ``blur``: blurred crops (Gaussian, sigma 3) are hard -> the blur baseline
  sees the cause directly;
* every punch is also hard with probability ``base`` (unpredictable failures).

The detector records (scores, landmarks geometry) are random and independent
of hardness, so detector confidence carries no signal unless planted.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from conftest_data import synthetic_pid

from bharatface.noise import clean
from bharatface.protocols import build as protocols
from bharatface.store import embeddings as store
from bharatface.vision import alignment

BASE_MS = 1_760_000_000_000
DAY_MS = 86_400_000
HOUR_MS = 3_600_000
GOOD, BAD = 0.3, 5.0
PIPELINES = (("arcface_r50", "scrfd"), ("sface", "scrfd"))


def texture(rng: np.random.Generator, *, dark: bool = False, blur: bool = False) -> np.ndarray:
    base = rng.normal(0, 1, (112, 112, 3)).astype(np.float32)
    base = cv2.GaussianBlur(base, (0, 0), 1.0)
    base = 128 + 20 * base / (base.std() + 1e-9)
    if blur:
        base = cv2.GaussianBlur(base, (0, 0), 3.0)
    if dark:
        base = base - 70  # under-exposed: the mean falls, the texture (and blur) is unchanged
    return np.clip(base, 0, 255).astype(np.uint8)


def make_quality_world(
    private: Path,
    *,
    train: int = 120,
    val: int = 100,
    test: int = 6,
    punches: int = 12,
    driver: str = "dark",
    share: float = 0.3,
    p_hard: float = 0.75,
    base: float = 0.01,
    val_share: float | None = None,
    val_base: float | None = None,
    seed: int = 0,
) -> dict:
    """Catalogue, research set, splits, crops, detections and two embedding stores."""
    rng = np.random.default_rng(seed)
    private.mkdir(parents=True, exist_ok=True)
    cat, research, split_rows, det_rows, truth = [], [], [], [], {}
    for split, n in (("train", train), ("val", val), ("test", test)):
        for k in range(n):
            pid = synthetic_pid("f", split, k)
            split_rows.append({"pid": pid, "split": split, "bucket": k})
            images = [("registration", 0, BASE_MS)]
            for p in range(punches):
                hour = float(rng.uniform(7, 21))
                images.append(("punch", p, BASE_MS + (p * 9 + 1) * DAY_MS + int(hour * HOUR_MS)))
            for role, p, ms in images:
                image_id = f"img-{pid}-{role[0]}{p}"
                cat.append(
                    {
                        "image_id": image_id,
                        "pid": pid,
                        "role": role,
                        "captured_ms": ms,
                        "usable": True,
                    }
                )
                research.append({"image_id": image_id, "pid": pid, "role": role, "rank": p})
                s = share if (split != "val" or val_share is None) else val_share
                b = base if (split != "val" or val_base is None) else val_base
                flagged = role == "punch" and rng.random() < s
                hard = role == "punch" and ((flagged and rng.random() < p_hard) or rng.random() < b)
                truth[image_id] = {"flagged": flagged, "hard": hard, "split": split}
                if role == "punch":
                    crop = texture(
                        rng, dark=flagged and driver == "dark", blur=flagged and driver == "blur"
                    )
                    path = alignment.crop_path(private, pid, image_id, "scrfd")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(path), crop)
                n_faces = 1 if rng.random() < 0.9 else 2
                det_rows.append(
                    {
                        "image_id": image_id,
                        "pid": pid,
                        "role": role,
                        "crop_scrfd": True,
                        "scrfd_score": float(rng.uniform(0.6, 0.95)),
                        "scrfd_n_faces": n_faces,
                        "iod_px": float(rng.uniform(30, 80)),
                        "roll_deg": float(rng.normal(0, 4)),
                        "yaw_proxy": float(rng.normal(0, 0.1)),
                        "face_frac": float(rng.uniform(0.1, 0.5)),
                        "align_residual": float(rng.uniform(1, 4)),
                        "second_area_ratio": None if n_faces == 1 else float(rng.uniform(0, 0.3)),
                        "second_score": None if n_faces == 1 else float(rng.uniform(0.5, 0.8)),
                        "yunet_run": True,
                        "yunet_found": True,
                        "yunet_score": float(rng.uniform(0.7, 0.99)),
                        "detectors_nme": float(rng.uniform(0.01, 0.1)),
                    }
                )
    tables = {
        "catalog": pa.Table.from_pylist(cat),
        "research": pa.Table.from_pylist(research),
        "splits": pa.Table.from_pylist(split_rows),
    }
    pq.write_table(tables["catalog"], private / "catalog.parquet")
    pq.write_table(tables["research"], private / "research_set.parquet")
    pq.write_table(tables["splits"], private / "splits.parquet")
    pq.write_table(pa.Table.from_pylist(det_rows), private / alignment.DETECTIONS_FILE)
    for k, (model, crops) in enumerate(PIPELINES):
        _embeddings(private, tables, truth, model, crops, seed=seed + 11 * (k + 1))
    return {**tables, "truth": truth}


def _embeddings(private, tables, truth, model, crops, *, seed, dim=128):
    ident = np.random.default_rng(7)
    rng = np.random.default_rng(seed)
    pids = sorted(set(tables["catalog"].column("pid").to_pylist()))
    u = {}
    for pid in pids:
        a = ident.normal(size=dim)
        u[pid] = a / np.linalg.norm(a)
    rows, vectors = [], []
    for r in sorted(tables["research"].to_pylist(), key=lambda r: r["image_id"]):
        scale = BAD if truth[r["image_id"]]["hard"] else GOOD
        x = u[r["pid"]] + rng.normal(size=dim) / np.sqrt(dim) * scale
        vectors.append(x / np.linalg.norm(x))
        rows.append({"image_id": r["image_id"], "pid": r["pid"], "role": r["role"]})
    store.write(
        store.store_dir(private, model, crops),
        pa.Table.from_pylist(rows, schema=store.INDEX_SCHEMA),
        np.array(vectors, np.float32),
        {"model": model, "model_sha256": "test", "crops": crops, "scope": "research"},
    )


def write_exclusions(private: Path, variant: str, image_ids: set[str], status: str) -> dict:
    directory = private / clean.EXCLUSION_DIRS[variant]
    directory.mkdir(parents=True, exist_ok=True)
    rows = pq.read_table(private / "catalog.parquet", columns=["image_id", "pid"]).to_pylist()
    pid_of = {r["image_id"]: r["pid"] for r in rows}
    table = pa.Table.from_pylist(
        [
            {"image_id": i, "pid": pid_of[i], "reason": "outside_main_cluster", "source": "audit"}
            for i in sorted(image_ids)
        ],
        schema=clean.EXCLUSION_SCHEMA,
    )
    pq.write_table(table, directory / clean.EXCLUSIONS_FILE)
    meta = {
        "status": status,
        "exclusions_sha256": clean.exclusions_hash(table),
        "photos_excluded": len(image_ids),
    }
    (directory / clean.CLEAN_META).write_text(json.dumps(meta))
    return meta


def build_quality_lists(
    private: Path, world: dict, exclusions: dict[str, set[str]] | None = None, status="final"
):
    """raw, clean and clean-sface lists for train and val (test is never built)."""
    exclusions = exclusions or {"clean": set(), "clean-sface": set()}
    metas = {v: write_exclusions(private, v, ids, status) for v, ids in exclusions.items()}
    for split in ("train", "val"):
        protocols.build(private, world["catalog"], world["research"], world["splits"], split)
        for variant, ids in exclusions.items():
            protocols.build(
                private,
                world["catalog"],
                world["research"],
                world["splits"],
                split,
                variant=variant,
                exclusions=ids,
                exclusions_meta=metas[variant],
            )
