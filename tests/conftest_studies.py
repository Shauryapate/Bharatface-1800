"""A synthetic world for the phase-7 studies, with effects planted at known sizes.

No image, no model, no real person. Each identity has a random unit direction
``u`` and a drift direction ``v`` orthogonal to it. A photo's embedding is

    u + drift * (elapsed_days / 100) * v + noise

normalised, where the noise has total length ``scale`` (so the cosine between
two clean photos of one person is about 1 / (1 + scale^2)). The knobs plant
exactly the effects the studies must find:

* ``bad_registration``: share of identities whose registration photo is very
  noisy -> cross-quality (P1) misses that same-quality (P2) does not have;
* ``hard_punch``: share of punches that are very noisy -> misses on both;
* ``drift``: genuine similarity to the registration falls with time, while
  punches close in time stay alike -> ageing that a rolling template recovers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from conftest_data import synthetic_pid

from bharatface.noise import clean
from bharatface.protocols import build as protocols
from bharatface.store import embeddings as store

BASE_MS = 1_760_000_000_000
DAY_MS = 86_400_000
GOOD = 0.3
BAD = 5.0


def make_study_world(
    private: Path,
    *,
    val: int = 40,
    train: int = 4,
    test: int = 4,
    punches: int = 12,
    span_days: int = 240,
    before_registration: int = 1,
    no_registration: int = 1,
) -> dict:
    """Catalogue, research set and splits. Punches on distinct days over ``span_days``."""
    private.mkdir(parents=True, exist_ok=True)
    cat, research, split_rows = [], [], []
    for split, n in (("val", val), ("train", train), ("test", test)):
        for k in range(n):
            pid = synthetic_pid("d", split, k)
            split_rows.append({"pid": pid, "split": split, "bucket": k})
            images = []
            if not (split == "val" and k >= n - no_registration):
                images.append(("registration", 0, BASE_MS))
            for p in range(punches):
                day = round(p * span_days / (punches - 1))
                images.append(("punch", p, BASE_MS + day * DAY_MS + 8 * 3_600_000))
            if split == "val" and k < before_registration:
                images.append(("punch", punches, BASE_MS - 3 * DAY_MS))
            for role, p, ms in images:
                image_id = f"im-{pid}-{role[0]}{p}"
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
    tables = {
        "catalog": pa.Table.from_pylist(cat),
        "research": pa.Table.from_pylist(research),
        "splits": pa.Table.from_pylist(split_rows),
    }
    pq.write_table(tables["catalog"], private / "catalog.parquet")
    pq.write_table(tables["research"], private / "research_set.parquet")
    pq.write_table(tables["splits"], private / "splits.parquet")
    return tables


def write_study_embeddings(
    private: Path,
    world: dict,
    *,
    model: str,
    crops: str = "scrfd",
    dim: int = 128,
    bad_registration: float = 0.0,
    hard_punch: float = 0.0,
    drift: float = 0.0,
    wrong: dict[str, str] | None = None,
    ms: float = 1.0,
    seed: int = 0,
    identity_seed: int = 7,
) -> None:
    """One store. ``wrong``: image_id -> pid whose face that photo really shows."""
    ident_rng = np.random.default_rng(identity_seed)  # same people for every model
    rng = np.random.default_rng(seed)
    cat = {r["image_id"]: r for r in world["catalog"].to_pylist()}
    pids = sorted({r["pid"] for r in cat.values()})
    u, v = {}, {}
    for pid in pids:
        a = ident_rng.normal(size=dim)
        a /= np.linalg.norm(a)
        b = ident_rng.normal(size=dim)
        b -= (b @ a) * a
        u[pid], v[pid] = a, b / np.linalg.norm(b)
    bad_reg = {pid for pid in pids if rng.random() < bad_registration}
    reg_ms = {r["pid"]: r["captured_ms"] for r in cat.values() if r["role"] == "registration"}
    rows, vectors = [], []
    for r in sorted(world["research"].to_pylist(), key=lambda r: r["image_id"]):
        c = cat[r["image_id"]]
        face = (wrong or {}).get(r["image_id"], r["pid"])
        if r["role"] == "registration":
            scale, elapsed = (BAD if r["pid"] in bad_reg else GOOD), 0.0
        else:
            scale = BAD if rng.random() < hard_punch else GOOD
            elapsed = max(0.0, (c["captured_ms"] - reg_ms.get(r["pid"], BASE_MS)) / DAY_MS)
        x = u[face] + drift * (elapsed / 100.0) * v[face]
        x = x + rng.normal(size=dim) / np.sqrt(dim) * scale
        vectors.append(x / np.linalg.norm(x))
        rows.append({"image_id": r["image_id"], "pid": r["pid"], "role": r["role"]})
    store.write(
        store.store_dir(private, model, crops),
        pa.Table.from_pylist(rows, schema=store.INDEX_SCHEMA),
        np.array(vectors, np.float32),
        {
            "model": model,
            "model_sha256": "test",
            "crops": crops,
            "scope": "research",
            "timing_ms_per_image": {"ms_embed": {"median": ms}},
        },
    )


def write_detections(private: Path, world: dict, *, seed: int = 3) -> None:
    """Phase-3-shaped records: timings, crop flags, quality fields (random)."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in world["catalog"].to_pylist():
        rows.append(
            {
                "image_id": r["image_id"],
                "pid": r["pid"],
                "role": r["role"],
                "crop_scrfd": True,
                "crop_yunet": not (r["role"] == "registration" and rng.random() < 0.1),
                "ms_scrfd": float(rng.normal(60, 3)),
                "ms_yunet": float(rng.normal(8, 1)),
                "yaw_proxy": float(rng.normal(0, 0.1)),
                "roll_deg": float(rng.normal(0, 4)),
                "iod_px": float(rng.uniform(30, 80)),
                "scrfd_score": float(rng.uniform(0.6, 0.95)),
                "face_frac": float(rng.uniform(0.1, 0.5)),
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), private / "detections.parquet")


def write_exclusions(private: Path, variant: str, image_ids: set[str], status: str) -> dict:
    """An exclusion list + clean.json as ``noise freeze`` writes them."""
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


def build_lists(private: Path, world: dict, exclusions: dict[str, set[str]], status="final"):
    """raw lists, then one clean variant per entry of ``exclusions``."""
    protocols.build(private, world["catalog"], world["research"], world["splits"], "val")
    for variant, ids in exclusions.items():
        meta = write_exclusions(private, variant, ids, status)
        protocols.build(
            private,
            world["catalog"],
            world["research"],
            world["splits"],
            "val",
            variant=variant,
            exclusions=ids,
            exclusions_meta=meta,
        )
