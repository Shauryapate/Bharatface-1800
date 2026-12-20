"""From flags and decisions to an exclusion list, and from that to clean lists.

**Automatic exclusions** (the audit alone):

==================================  =========================================
Flag                                Excluded
==================================  =========================================
photo outside the main cluster      that photo
registration mismatch               the whole identity: which photos are the
                                    real person is unknown
two photos that disagree            both photos, for the same reason
same person under two pseudonyms    the identity with fewer photos (ties: the
                                    smaller pid), so the pair cannot appear as
                                    an "impostor" comparison
near-identical photo in two folders both copies: which folder is right is
                                    unknown
==================================  =========================================

**The owner's decisions override** for every reviewed item:

* ``all_same_person`` — nothing of that identity is excluded;
* ``contains_other_person`` — exactly the photos the owner marked (if none
  were marked, the automatic exclusions stand);
* ``registration_differs`` — the whole identity;
* ``different_people`` (pair) — the pair's own exclusions are withdrawn
  (outlier photos of either identity stay excluded);
* ``same_person`` (pair) or ``cannot_tell`` — the automatic exclusions stand.

The list is written to ``noise/exclusions.parquet`` with its SHA-256 in
``noise/clean.json``, marked **provisional** while review items are open and
**final** once every item is decided. Clean protocol lists are the raw lists
minus these photos (``protocols/build.py``, variant ``clean``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from . import audit, review

EXCLUSIONS_FILE = "exclusions.parquet"
PAIR_REASONS = ("same_person_as_other_identity", "near_duplicate")
CLEAN_META = "clean.json"
SFACE_NOISE_DIR = "noise-sface"
# protocol list variant -> the folder holding the exclusion list it is built from
EXCLUSION_DIRS = {"clean": audit.NOISE_DIR, "clean-sface": SFACE_NOISE_DIR}
EXCLUSION_SCHEMA = pa.schema(
    [
        ("image_id", pa.string()),
        ("pid", pa.string()),
        ("reason", pa.string()),
        ("source", pa.string()),  # audit | owner
    ]
)


def automatic(images: pa.Table, identities: pa.Table, pairs: pa.Table) -> dict[str, dict]:
    """image_id -> {pid, reason, source} from the audit alone."""
    ident = {r["pid"]: r for r in identities.to_pylist()}
    photos: dict[str, list[dict[str, Any]]] = {}
    for r in images.to_pylist():
        photos.setdefault(r["pid"], []).append(r)
    out: dict[str, dict] = {}

    def drop(pid: str, reason: str) -> None:
        for p in photos.get(pid, []):
            out[p["image_id"]] = {"pid": pid, "reason": reason, "source": "audit"}

    for pid, rows in photos.items():
        if not ident[pid]["judged"]:
            continue
        if ident[pid]["registration_mismatch"]:
            drop(pid, "registration_mismatch")
            continue
        if ident[pid]["two_photos_disagree"]:
            drop(pid, "two_photos_disagree")  # which of the two is wrong is unknown
            continue
        for p in rows:
            if not p["in_main"]:
                out[p["image_id"]] = {
                    "pid": pid,
                    "reason": "outside_main_cluster",
                    "source": "audit",
                }
    for p in pairs.to_pylist():
        if p["kind"] == "same_person":
            na, nb = len(photos.get(p["pid_a"], [])), len(photos.get(p["pid_b"], []))
            smaller = p["pid_b"] if (nb, p["pid_b"]) < (na, p["pid_a"]) else p["pid_a"]
            drop(smaller, "same_person_as_other_identity")
        else:
            out[p["image_a"]] = {"pid": p["pid_a"], "reason": "near_duplicate", "source": "audit"}
            out[p["image_b"]] = {"pid": p["pid_b"], "reason": "near_duplicate", "source": "audit"}
    return out


def apply_decisions(
    excluded: dict[str, dict], private_root: Path, images: pa.Table
) -> tuple[dict[str, dict], dict[str, int]]:
    """Owner verdicts override the automatic list. Returns (list, counts of overrides)."""
    if not (review.review_dir(private_root) / review.ITEMS_FILE).is_file():
        return excluded, {"items_applied": 0}
    queue = review.Queue(private_root)
    decided = review.latest(private_root)
    all_photos: dict[str, list[str]] = {}
    for r in images.to_pylist():
        all_photos.setdefault(r["pid"], []).append(r["image_id"])
    out = dict(excluded)
    applied = 0
    for number, d in decided.items():
        if number not in queue.items:
            continue
        item = queue.items[number]
        verdict = d["verdict"]
        pids = [p for p in (item["pid_a"], item["pid_b"]) if p]
        if verdict == "cannot_tell" or verdict == "same_person":
            continue
        applied += 1
        if verdict == "all_same_person":
            for image_id in [i for i, e in out.items() if e["pid"] in pids]:
                del out[image_id]
        elif verdict == "different_people":
            # only the pair's own exclusions are withdrawn; outlier photos stay out
            for image_id in [
                i for i, e in out.items() if e["pid"] in pids and e["reason"] in PAIR_REASONS
            ]:
                del out[image_id]
        elif verdict == "registration_differs":
            for image_id in all_photos.get(pids[0], []):
                out[image_id] = {
                    "pid": pids[0],
                    "reason": "registration_mismatch",
                    "source": "owner",
                }
        elif verdict == "contains_other_person" and d["marked"]:
            for image_id in [i for i, e in out.items() if e["pid"] == pids[0]]:
                del out[image_id]
            photos = queue.photos[number]
            for m in d["marked"]:
                out[photos[m]["image_id"]] = {
                    "pid": pids[0],
                    "reason": "marked_other_person",
                    "source": "owner",
                }
    return out, {"items_applied": applied}


def freeze(private_root: Path, directory_name: str = audit.NOISE_DIR) -> dict[str, Any]:
    """Write the exclusion list and ``clean.json``; return aggregate counts.

    ``directory_name`` selects whose audit is frozen: ``noise`` (ArcFace, phase 6)
    or a sensitivity audit's folder. The owner's decisions are read, never
    changed, and apply to either list: a verdict is about people, not models.
    """
    images, identities, pairs, meta = audit.read(private_root, directory_name)
    excluded, overrides = apply_decisions(
        automatic(images, identities, pairs), private_root, images
    )
    rows = [{"image_id": i, **e} for i, e in sorted(excluded.items())]
    table = pa.Table.from_pylist(rows, schema=EXCLUSION_SCHEMA)
    directory = private_root / directory_name
    target = directory / EXCLUSIONS_FILE
    tmp = target.with_name(EXCLUSIONS_FILE + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(target)
    target.chmod(0o600)

    complete = False
    if (review.review_dir(private_root) / review.ITEMS_FILE).is_file():
        p = review.progress(private_root, review.Queue(private_root))
        complete = p["decided"] == p["items"]
    reasons: dict[str, int] = {}
    for e in excluded.values():
        reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
    clean_meta = {
        "status": "final" if complete else "provisional",
        "exclusions_sha256": exclusions_hash(table),
        "audit_outputs_sha256": meta.get("outputs_sha256"),
        "audit_pipeline": meta.get("pipeline"),
        "photos_excluded": len(rows),
        "identities_touched": audit.people(len({e["pid"] for e in excluded.values()})),
        "photos_by_reason": dict(sorted(reasons.items())),
        "owner_overrides": overrides,
    }
    meta_file = directory / CLEAN_META
    meta_file.write_text(json.dumps(clean_meta, indent=2, sort_keys=True))
    meta_file.chmod(0o600)
    return clean_meta


def exclusions_hash(table: pa.Table) -> str:
    digest = hashlib.sha256()
    for image_id in sorted(table.column("image_id").to_pylist()):
        digest.update(image_id.encode() + b"\n")
    return digest.hexdigest()


def read_exclusions(
    private_root: Path, directory_name: str = audit.NOISE_DIR
) -> tuple[set[str], dict[str, Any]]:
    directory = private_root / directory_name
    meta_file = directory / CLEAN_META
    if not meta_file.is_file():
        raise audit.AuditError("no exclusion list; run 'noise freeze' first")
    table = pq.read_table(directory / EXCLUSIONS_FILE)
    meta = json.loads(meta_file.read_text())
    if exclusions_hash(table) != meta["exclusions_sha256"]:
        raise audit.AuditError("the exclusion list does not match its recorded hash")
    return set(table.column("image_id").to_pylist()), meta
