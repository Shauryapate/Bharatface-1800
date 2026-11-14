"""The automatic noise audit: one fixed model, fixed thresholds, frozen output.

What can be wrong in a folder of attendance photos, and how each is detected
with ArcFace embeddings (the phase-4 baseline, A3):

==========================  ================================================
Problem                     Signal
==========================  ================================================
someone else's punch photo  the photo sits outside the identity's main cluster
wrong registration photo    the registration sits outside a main cluster of
                            at least two punches
two people share a folder   a *second* cluster of two or more photos
only two photos, and they   the two photos' cosine is below ``SAME_PERSON``
disagree                    (which one is wrong cannot be told)
the same photo filed under  two images of different identities with cosine
two people                  >= ``NEAR_DUPLICATE``
one person under two ids    two identities' main-cluster centroids with cosine
                            >= ``SAME_PERSON_PAIR``
==========================  ================================================

**Clusters.** Within one identity, average-linkage agglomerative clustering
cut at ``SAME_PERSON`` = 0.30: two groups are merged while the *average*
similarity between their photos is at least 0.30. That is the phase-4
validation threshold at which ArcFace accepts only 1 in 1,000 impostor
comparisons (0.302 on P1, 0.320 on P2), so two photos linked above it are very
unlikely to be two different people. Average linkage is used because single
linkage would let one blurry photo bridge two people, and complete linkage
would split one person over a bad photo. The main cluster is the largest; a tie
goes to the one holding the registration photo.

**Thresholds are fixed here, before the QA labels or the owner's review are
looked at** (decision A73). Tuning them on the labels would make the measured
recall and precision meaningless.

**Scope.** Train and validation identities only: the test split stays closed
until phase 11 (A69), where this same frozen procedure is applied to it.
Clusters need at least ``MIN_IMAGES`` (3) photos. An identity with exactly two
photos is judged by the two-photo rule only (added after the first real run
showed that a quarter of the identities, and most QA-labelled ones, have only
two photos; decided from photo counts alone, before any recall was known,
A80). An identity with one photo cannot be judged.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..errors import BharatFaceError
from ..store import embeddings as store

NOISE_DIR = "noise"
IMAGES_FILE = "images.parquet"
IDENTITIES_FILE = "identities.parquet"
PAIRS_FILE = "pairs.parquet"

PIPELINE = ("arcface_r50", "scrfd")
AUDIT_SPLITS = ("train", "val")
SAME_PERSON = 0.30
NEAR_DUPLICATE = 0.90
SAME_PERSON_PAIR = 0.50
MIN_IMAGES = 3  # for clusters
MIN_PAIR = 2  # the two-photo rule
RULES_VERSION = "noise-audit/v1"

# Order of the identity-level flags: the first that applies is the primary one.
PRIMARY_ORDER = (
    "registration_mismatch",
    "mixed_folder",
    "outlier_photos",
    "two_photos_disagree",
    "cross_identity",
)

IMAGE_SCHEMA = pa.schema(
    [
        ("image_id", pa.string()),
        ("pid", pa.string()),
        ("role", pa.string()),
        ("position", pa.int32()),  # registration first, then punches by time
        ("cluster", pa.int32()),  # 0 = main cluster
        ("in_main", pa.bool_()),
        ("sim_to_main", pa.float32()),
    ]
)
IDENTITY_SCHEMA = pa.schema(
    [
        ("pid", pa.string()),
        ("split", pa.string()),
        ("n_images", pa.int32()),
        ("judged", pa.bool_()),
        ("n_clusters", pa.int32()),
        ("main_size", pa.int32()),
        ("outside_main", pa.int32()),
        ("second_cluster_size", pa.int32()),
        ("registration_mismatch", pa.bool_()),
        ("mixed_folder", pa.bool_()),
        ("outlier_photos", pa.bool_()),
        ("two_photos_disagree", pa.bool_()),
        ("cross_identity", pa.bool_()),
        ("flagged", pa.bool_()),
        ("primary_flag", pa.string()),
    ]
)
PAIR_SCHEMA = pa.schema(
    [
        ("kind", pa.string()),  # same_person | near_duplicate
        ("pid_a", pa.string()),
        ("pid_b", pa.string()),
        ("image_a", pa.string()),  # near_duplicate only
        ("image_b", pa.string()),
        ("similarity", pa.float32()),
    ]
)


class AuditError(BharatFaceError):
    pass


# --------------------------------------------------------------------- clustering


def average_linkage(sim: np.ndarray, threshold: float) -> np.ndarray:
    """Cluster labels for a small similarity matrix (average linkage, cut at threshold).

    Labels are renumbered so 0 is the largest cluster, ties broken by the
    smallest member index (deterministic). O(n^3), fine for a few dozen photos.
    """
    n = len(sim)
    if n == 0:
        return np.zeros(0, np.int32)
    clusters: list[list[int]] = [[i] for i in range(n)]
    while len(clusters) > 1:
        best, pair = -np.inf, None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                value = float(sim[np.ix_(clusters[a], clusters[b])].mean())
                if value > best:
                    best, pair = value, (a, b)
        if pair is None or best < threshold:
            break
        a, b = pair
        clusters[a] = sorted(clusters[a] + clusters[b])
        del clusters[b]
    clusters.sort(key=lambda c: (-len(c), c[0]))
    labels = np.empty(n, np.int32)
    for k, members in enumerate(clusters):
        labels[members] = k
    return labels


@dataclass
class IdentityResult:
    labels: np.ndarray  # 0 = main cluster
    sim_to_main: np.ndarray
    flags: dict[str, Any]


def audit_identity(
    vectors: np.ndarray, roles: Sequence[str], same_person: float = SAME_PERSON
) -> IdentityResult:
    """Cluster one identity's photos (registration first) and derive its flags."""
    n = len(vectors)
    sim = vectors @ vectors.T
    labels = average_linkage(sim, same_person) if n else np.zeros(0, np.int32)
    is_reg = np.array([r == "registration" for r in roles], dtype=bool)

    sizes = np.bincount(labels) if n else np.zeros(0, int)
    # Tie for the largest cluster: the one holding a registration photo is main.
    if len(sizes) > 1 and sizes[0] == sizes[1] and is_reg.any():
        holder = int(labels[np.flatnonzero(is_reg)[0]])
        if sizes[holder] == sizes[0] and holder != 0:
            labels = np.where(labels == holder, 0, np.where(labels == 0, holder, labels))
            sizes = np.bincount(labels)

    main = labels == 0
    sim_to_main = np.zeros(n, np.float32)
    for i in range(n):
        others = main.copy()
        others[i] = False
        sim_to_main[i] = sim[i, others].mean() if others.any() else 1.0

    clustered = n >= MIN_IMAGES
    judged = n >= MIN_PAIR
    main_punches = int((main & ~is_reg).sum())
    second = int(sizes[1]) if len(sizes) > 1 else 0
    outside = int((~main).sum())
    reg_mismatch = bool(
        clustered and is_reg.any() and not (main & is_reg).any() and main_punches >= 2
    )
    flags = {
        "n_images": n,
        "judged": judged,
        "n_clusters": int(len(sizes)),
        "main_size": int(sizes[0]) if n else 0,
        "outside_main": outside if clustered else 0,
        "second_cluster_size": second,
        "registration_mismatch": reg_mismatch,
        "mixed_folder": bool(clustered and second >= 2),
        "outlier_photos": bool(clustered and outside > 0),
        "two_photos_disagree": bool(n == MIN_PAIR and float(sim[0, 1]) < same_person),
    }
    return IdentityResult(labels, sim_to_main, flags)


# --------------------------------------------------------------------- the audit


@dataclass(frozen=True)
class Photo:
    image_id: str
    pid: str
    role: str
    captured_ms: int | None


def audit_photos(
    catalog: pa.Table, research: pa.Table, splits: pa.Table, st: store.Store
) -> tuple[dict[str, str], dict[str, list[Photo]]]:
    """The audited identities (pid -> split) and their embedded photos, ordered."""
    split_of = {
        r["pid"]: r["split"]
        for r in splits.select(["pid", "split"]).to_pylist()
        if r["split"] in AUDIT_SPLITS
    }
    wanted = set(research.column("image_id").to_pylist())
    embedded = set(st.index.column("image_id").to_pylist())
    photos: dict[str, list[Photo]] = {pid: [] for pid in split_of}
    for r in catalog.select(["image_id", "pid", "role", "captured_ms", "usable"]).to_pylist():
        if (
            r["usable"]
            and r["pid"] in split_of
            and r["image_id"] in wanted
            and r["image_id"] in embedded
        ):
            photos[r["pid"]].append(Photo(r["image_id"], r["pid"], r["role"], r["captured_ms"]))
    for items in photos.values():
        items.sort(key=lambda p: (p.role != "registration", p.captured_ms or 0, p.image_id))
    return split_of, photos


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, norm, out=np.zeros_like(v), where=norm > 0)


def _near_duplicates(
    ids: list[str],
    pids: list[str],
    vectors: np.ndarray,
    block: int = 2048,
    threshold: float = NEAR_DUPLICATE,
) -> list[dict[str, Any]]:
    """Image pairs of *different* identities with cosine >= threshold, in blocks."""
    out = []
    group = np.array(pids)
    for start in range(0, len(ids), block):
        sim = vectors[start : start + block] @ vectors.T
        rows, cols = np.nonzero(sim >= threshold)
        for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
            i = start + r
            if c <= i or group[i] == group[c]:
                continue
            a, b = sorted([(pids[i], ids[i]), (pids[c], ids[c])])
            out.append(
                {"kind": "near_duplicate", "pid_a": a[0], "pid_b": b[0], "image_a": a[1],
                 "image_b": b[1], "similarity": float(sim[r, c])}
            )  # fmt: skip
    return out


@dataclass(frozen=True)
class Thresholds:
    same_person: float = SAME_PERSON
    near_duplicate: float = NEAR_DUPLICATE
    same_person_pair: float = SAME_PERSON_PAIR


def run(
    private_root: Path,
    catalog: pa.Table,
    research: pa.Table,
    splits: pa.Table,
    *,
    pipeline: tuple[str, str] = PIPELINE,
    thresholds: Thresholds | None = None,
    directory_name: str = NOISE_DIR,
) -> dict[str, Any]:
    """Audit, write ``<directory_name>/{images,identities,pairs}.parquet`` + ``meta.json``.

    The defaults are the phase-6 audit (ArcFace, ``noise/``). The phase-7
    sensitivity analysis runs the same procedure with another model into its
    own folder, so the phase-6 outputs are never touched.
    """
    t = thresholds or Thresholds()
    st = store.open_store(store.store_dir(private_root, *pipeline))
    split_of, photos = audit_photos(catalog, research, splits, st)
    if not split_of:
        raise AuditError("no train or validation identities to audit")
    positions = st.positions()

    image_rows, identity_rows, centroids, centroid_pids = [], [], [], []
    all_ids, all_pids, all_vecs = [], [], []
    for pid in sorted(split_of):
        items = photos[pid]
        vecs = (
            np.asarray(st.vectors[[positions[p.image_id] for p in items]], dtype=np.float32)
            if items
            else np.zeros((0, st.vectors.shape[1]), np.float32)
        )
        result = audit_identity(vecs, [p.role for p in items], t.same_person)
        for k, (p, label) in enumerate(zip(items, result.labels, strict=True)):
            image_rows.append(
                {"image_id": p.image_id, "pid": pid, "role": p.role, "position": k,
                 "cluster": int(label), "in_main": bool(label == 0),
                 "sim_to_main": float(result.sim_to_main[k])}
            )  # fmt: skip
        identity_rows.append({"pid": pid, "split": split_of[pid], **result.flags})
        if items:
            main = vecs[result.labels == 0]
            centroids.append(_unit(main.mean(axis=0)))
            centroid_pids.append(pid)
            all_ids += [p.image_id for p in items]
            all_pids += [pid] * len(items)
            all_vecs.append(vecs)

    # one person under two pseudonyms: main-cluster centroids that agree strongly
    pairs = []
    if centroids:
        cmat = np.stack(centroids)
        sim = cmat @ cmat.T
        a_idx, b_idx = np.nonzero(np.triu(sim, k=1) >= t.same_person_pair)
        for a, b in zip(a_idx.tolist(), b_idx.tolist(), strict=True):
            pairs.append(
                {"kind": "same_person", "pid_a": centroid_pids[a], "pid_b": centroid_pids[b],
                 "image_a": None, "image_b": None, "similarity": float(sim[a, b])}
            )  # fmt: skip
    if all_vecs:
        pairs += _near_duplicates(
            all_ids, all_pids, np.concatenate(all_vecs), threshold=t.near_duplicate
        )

    in_pair = {p["pid_a"] for p in pairs} | {p["pid_b"] for p in pairs}
    for row in identity_rows:
        row["cross_identity"] = row["pid"] in in_pair
        row["flagged"] = any(row[f] for f in PRIMARY_ORDER)
        row["primary_flag"] = next((f for f in PRIMARY_ORDER if row[f]), None)

    tables = {
        IMAGES_FILE: pa.Table.from_pylist(image_rows, schema=IMAGE_SCHEMA),
        IDENTITIES_FILE: pa.Table.from_pylist(identity_rows, schema=IDENTITY_SCHEMA),
        PAIRS_FILE: pa.Table.from_pylist(pairs, schema=PAIR_SCHEMA),
    }
    directory = private_root / directory_name
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    digest = hashlib.sha256()
    for name, table in tables.items():
        target = directory / name
        tmp = target.with_name(name + ".tmp")
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(target)
        target.chmod(0o600)
        digest.update(target.read_bytes())
    summary = summarise(tables[IDENTITIES_FILE], tables[IMAGES_FILE], tables[PAIRS_FILE])
    meta = {
        "rules": RULES_VERSION,
        "pipeline": "@".join(pipeline),
        "model_sha256": st.meta.get("model_sha256"),
        "splits": list(AUDIT_SPLITS),
        "thresholds": {
            "same_person": t.same_person,
            "near_duplicate": t.near_duplicate,
            "same_person_pair": t.same_person_pair,
            "min_images": MIN_IMAGES,
            "min_images_two_photo_rule": MIN_PAIR,
        },
        "outputs_sha256": digest.hexdigest(),
        "summary": summary,
    }
    meta_file = directory / "meta.json"
    meta_file.write_text(json.dumps(meta, indent=2, sort_keys=True))
    meta_file.chmod(0o600)
    return meta


def people(n: int) -> int | str:
    """Counts of people below 10 are written as '<10' (governance rule 4)."""
    return n if n == 0 or n >= 10 else "<10"


def summarise(identities: pa.Table, images: pa.Table, pairs: pa.Table) -> dict[str, Any]:
    rows = identities.to_pylist()
    judged = [r for r in rows if r["judged"]]
    img = images.to_pylist()
    in_judged = {r["pid"] for r in judged}
    punches = [r for r in img if r["role"] == "punch" and r["pid"] in in_judged]
    pair_rows = pairs.to_pylist()
    by_split = {}
    for split in AUDIT_SPLITS:
        part = [r for r in judged if r["split"] == split]
        by_split[split] = {
            "identities_judged": people(len(part)),
            "identities_flagged": people(sum(r["flagged"] for r in part)),
        }
    return {
        "identities_audited": people(len(rows)),
        "identities_judged": people(len(judged)),
        "identities_not_judged_too_few_photos": people(len(rows) - len(judged)),
        "identities_flagged": people(sum(r["flagged"] for r in judged)),
        "identities_by_flag": {f: people(sum(r[f] for r in judged)) for f in PRIMARY_ORDER},
        "identities_by_primary_flag": {
            f: people(sum(r["primary_flag"] == f for r in judged)) for f in PRIMARY_ORDER
        },
        "photos_judged": sum(r["pid"] in in_judged for r in img),
        "photos_outside_main_cluster": sum(
            (not r["in_main"]) for r in img if r["pid"] in in_judged
        ),
        "punch_photos_outside_main_cluster_rate": round(
            sum(not r["in_main"] for r in punches) / len(punches), 5
        )
        if punches
        else None,
        "same_person_identity_pairs": sum(p["kind"] == "same_person" for p in pair_rows),
        "near_duplicate_image_pairs": sum(p["kind"] == "near_duplicate" for p in pair_rows),
        "by_split": by_split,
    }


def read(
    private_root: Path, directory_name: str = NOISE_DIR
) -> tuple[pa.Table, pa.Table, pa.Table, dict[str, Any]]:
    directory = private_root / directory_name
    meta_file = directory / "meta.json"
    if not meta_file.is_file():
        raise AuditError("no audit results; run 'noise audit' first")
    return (
        pq.read_table(directory / IMAGES_FILE),
        pq.read_table(directory / IDENTITIES_FILE),
        pq.read_table(directory / PAIRS_FILE),
        json.loads(meta_file.read_text()),
    )
