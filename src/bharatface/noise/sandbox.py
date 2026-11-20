"""A synthetic private folder for trying the review interface without real people.

Writes everything the noise audit and the review app read — catalogue,
research set, splits, aligned "crops", an ArcFace-shaped embedding store —
for invented identities drawn as simple cartoon faces (an ellipse, eyes, a
mouth, a hair band, each identity with its own colours and proportions). No
photograph and no real person is involved.

Known problems are planted, so the audit has something to find and the
interface shows every kind of item:

* some folders get one photo of another identity (outlier photos);
* one identity's registration is another identity's face (registration mismatch);
* one folder holds two consistent people (mixed folder);
* one person appears under two pseudonyms (same-person pair).

Used by the tests and by ``bharatface review sandbox --out DIR``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..store import embeddings as store
from ..vision import alignment

BASE_MS = 1_760_000_000_000
DAY_MS = 86_400_000
DIM = 512


def _face(seed: int, variant: int) -> np.ndarray:
    """A 112x112 cartoon face. Same seed = same "person"; variant = small changes."""
    rng = np.random.default_rng(seed)
    jitter = np.random.default_rng(seed * 1000 + variant)
    bg = tuple(int(v) for v in rng.integers(150, 230, 3))
    skin = tuple(int(v) for v in rng.integers(90, 210, 3))
    hair = tuple(int(v) for v in rng.integers(0, 120, 3))
    img = np.full((112, 112, 3), bg, np.uint8)
    ax, ay = int(rng.integers(30, 40)), int(rng.integers(40, 50))
    cx, cy = 56 + int(jitter.integers(-2, 3)), 60 + int(jitter.integers(-2, 3))
    cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, skin, -1)
    cv2.ellipse(img, (cx, cy - ay + 8), (ax, 14), 0, 180, 360, hair, -1)
    eye = int(rng.integers(10, 16))
    for dx in (-eye, eye):
        cv2.circle(img, (cx + dx, cy - 8), 4, (40, 40, 40), -1)
    mouth = int(rng.integers(8, 16))
    cv2.ellipse(img, (cx, cy + 20), (mouth, 5), 0, 0, 180, (60, 40, 120), 2)
    shade = jitter.normal(1.0, 0.06)
    return np.clip(img.astype(np.float32) * shade, 0, 255).astype(np.uint8)


def create(root: Path, *, identities: int = 40, punches: int = 8, seed: int = 7) -> dict[str, Any]:
    """Write a sandbox private folder. Returns the planted problems (pids)."""
    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=True)
    root.chmod(0o700)
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(identities + 2, DIM))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    # F1: a pid is the pseudonymiser's format (16 lowercase hex) or forget refuses it.
    # "5bfa4e" ("sandbox fake") marks every sandbox pid; the index keeps them unique.
    if not 0 < identities <= 0x1000:
        raise ValueError("the sandbox holds 1 to 4096 identities")
    pids = [f"5bfa4e{'a' * 7}{k:03x}" for k in range(identities)]

    # planted problems: who really appears in each photo
    planted = {
        "outlier_photos": pids[1:4],
        "registration_mismatch": [pids[5]],
        "mixed_folder": [pids[7]],
        "same_person": [(pids[9], pids[10])],
    }
    person_of = {pid: k for k, pid in enumerate(pids)}
    person_of[pids[10]] = person_of[pids[9]]  # one person, two pseudonyms

    catalog, research, splits, index, vectors = [], [], [], [], []
    for k, pid in enumerate(pids):
        splits.append({"pid": pid, "split": "train" if k % 3 else "val", "bucket": k})
        photos = [("registration", 0)] + [("punch", p) for p in range(punches)]
        for role, p in photos:
            image_id = f"{pid}-{role[0]}{p}"
            who = person_of[pid]
            if pid in planted["outlier_photos"] and role == "punch" and p == punches - 1:
                who = (who + 17) % identities
            if pid in planted["registration_mismatch"] and role == "registration":
                who = (who + 11) % identities
            if pid in planted["mixed_folder"] and role == "punch" and p >= punches // 2:
                who = identities  # a second, consistent person
            ms = BASE_MS + p * DAY_MS if role == "punch" else BASE_MS - DAY_MS
            catalog.append(
                {"image_id": image_id, "pid": pid, "role": role, "captured_ms": ms, "usable": True}
            )
            research.append({"image_id": image_id, "pid": pid, "role": role, "rank": p})
            crop = _face(1000 + who, p + (0 if role == "punch" else 99))
            path = alignment.crop_path(root, pid, image_id, "scrfd")
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(os.fspath(path), crop)
            v = directions[who] + rng.normal(scale=0.035, size=DIM)
            vectors.append(v / np.linalg.norm(v))
            index.append({"image_id": image_id, "pid": pid, "role": role})

    pq.write_table(pa.Table.from_pylist(catalog), root / "catalog.parquet")
    pq.write_table(pa.Table.from_pylist(research), root / "research_set.parquet")
    pq.write_table(pa.Table.from_pylist(splits), root / "splits.parquet")
    order = sorted(range(len(index)), key=lambda i: index[i]["image_id"])
    store.write(
        store.store_dir(root, "arcface_r50", "scrfd"),
        pa.Table.from_pylist([index[i] for i in order], schema=store.INDEX_SCHEMA),
        np.array([vectors[i] for i in order]),
        {"model": "arcface_r50", "model_sha256": "sandbox", "crops": "scrfd", "scope": "research"},
    )
    return {"pids": pids, "planted": planted}
