"""A synthetic evaluation world: identities, photos, splits and embeddings.

No image and no model: every identity gets a random direction in embedding
space, and each of its photos is that direction plus noise. With small noise,
genuine and impostor scores separate perfectly, so the right answers are known.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from conftest_data import synthetic_pid

from bharatface.store import embeddings as store

BASE_MS = 1_760_000_000_000  # 2025-10-09
DAY_MS = 86_400_000


def make_world(
    private: Path,
    *,
    val: int = 30,
    train: int = 6,
    test: int = 6,
    punches: int = 8,
    two_registrations: int = 2,
) -> dict:
    """Write catalog, research set and splits; return facts for assertions."""
    private.mkdir(parents=True, exist_ok=True)
    catalog, research, splits = [], [], []
    pids = {"val": [], "train": [], "test": []}
    for split, n in (("val", val), ("train", train), ("test", test)):
        for k in range(n):
            pid = synthetic_pid("e", split, k)
            pids[split].append(pid)
            splits.append({"pid": pid, "split": split, "bucket": k})
            images = [("registration", 0)]
            if split == "val" and k < two_registrations:
                images.append(("registration", 1))
            images += [("punch", p) for p in range(punches)]
            for role, p in images:
                image_id = f"img-{pid}-{role[0]}{p}"
                # punches: two per day, 6 hours apart
                ms = (
                    BASE_MS + (p // 2) * DAY_MS + (p % 2) * 6 * 3_600_000
                    if role == "punch"
                    else BASE_MS
                )
                catalog.append(
                    {
                        "image_id": image_id,
                        "pid": pid,
                        "role": role,
                        "captured_ms": ms,
                        "usable": True,
                    }
                )
                research.append({"image_id": image_id, "pid": pid, "role": role, "rank": p})
    # an unusable duplicate and a non-research photo: both must be ignored
    catalog.append(
        {
            "image_id": "img-dup",
            "pid": pids["val"][0],
            "role": "punch",
            "captured_ms": BASE_MS,
            "usable": False,
        }
    )
    catalog.append(
        {
            "image_id": "img-extra",
            "pid": pids["val"][0],
            "role": "punch",
            "captured_ms": BASE_MS,
            "usable": True,
        }
    )
    tables = {
        "catalog": pa.Table.from_pylist(catalog),
        "research": pa.Table.from_pylist(research),
        "splits": pa.Table.from_pylist(splits),
    }
    pq.write_table(tables["catalog"], private / "catalog.parquet")
    pq.write_table(tables["research"], private / "research_set.parquet")
    pq.write_table(tables["splits"], private / "splits.parquet")
    return {"pids": pids, "punches": punches, **tables}


def write_embeddings(
    private: Path,
    world: dict,
    *,
    model: str = "arcface_r50",
    crops: str = "scrfd",
    dim: int = 512,
    noise: float = 0.05,
    seed: int = 0,
    drop: set[str] | frozenset[str] = frozenset(),
) -> int:
    """One store for every research image except ``drop``. Returns rows written."""
    rng = np.random.default_rng(seed)
    research = world["research"].to_pylist()
    directions = {}
    rows, vectors = [], []
    for r in sorted(research, key=lambda r: r["image_id"]):
        if r["image_id"] in drop:
            continue
        if r["pid"] not in directions:
            d = rng.normal(size=dim)
            directions[r["pid"]] = d / np.linalg.norm(d)
        v = directions[r["pid"]] + rng.normal(scale=noise, size=dim)
        vectors.append(v / np.linalg.norm(v))
        rows.append({"image_id": r["image_id"], "pid": r["pid"], "role": r["role"]})
    store.write(
        store.store_dir(private, model, crops),
        pa.Table.from_pylist(rows, schema=store.INDEX_SCHEMA),
        np.array(vectors),
        {"model": model, "model_sha256": "test", "crops": crops, "scope": "research",
         "timing_ms_per_image": {"ms_embed": {"median": 1.0}}},
    )  # fmt: skip
    return len(rows)
