"""The owner's review: a fixed, blinded queue and an append-only decision log.

Why a review at all: the audit's flags are a model's opinion. Only a person
looking at the photos can say whether a flagged folder really holds someone
else. The owner reviews about 50 items (owner decision Q5) in the local app;
Claude Code never sees the photos (governance rule 1a).

**The queue** (``review/queue.parquet`` + ``review/items.parquet``) is built
once, deterministically, from the audit:

* *identity items* — one person's photos, sampled evenly from the four
  identity flags (registration mismatch, mixed folder, outlier photos, two
  photos that disagree);
* *control items* — judged identities the audit did **not** flag, so the review
  also estimates how much noise the audit misses;
* *pair items* — two pseudonyms the audit thinks are one person, or that share
  a near-identical photo.

Within each group the order is a hash of the pid (``review-sample/v1``), not a
random draw, so the same audit always gives the same queue. Items are then
shuffled by hash, so controls are mixed in.

**Blinded.** The review API never sends why an item is in the queue, which
photos the audit doubted, or whether it is a control. The reviewer sees
photos, registration first, and answers a plain question. Otherwise the
measured precision would partly measure suggestion.

**Decisions** are appended to ``review/decisions.jsonl`` (one JSON object per
line, never rewritten); the latest line for an item wins, so a decision can be
corrected and the history is kept. Each line holds the item number, a verdict
from a fixed list and the positions of photos marked as another person. No
free text: nothing a reviewer types can carry a name or an id.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ..errors import BharatFaceError
from . import audit

REVIEW_DIR = "review"
QUEUE_FILE = "queue.parquet"
ITEMS_FILE = "items.parquet"
DECISIONS_FILE = "decisions.jsonl"
SAMPLE_SALT = "review-sample/v1"
ORDER_SALT = "review-order/v1"

DEFAULT_SIZE = 50
DEFAULT_CONTROLS = 10
DEFAULT_PAIRS = 5
PAIR_PHOTOS_PER_SIDE = 6
IDENTITY_STRATA = ("registration_mismatch", "mixed_folder", "outlier_photos", "two_photos_disagree")

VERDICTS = {
    "identity": ("all_same_person", "contains_other_person", "registration_differs", "cannot_tell"),
    "pair": ("same_person", "different_people", "cannot_tell"),
}

QUEUE_SCHEMA = pa.schema(
    [
        ("item", pa.int32()),
        ("side", pa.string()),  # "a" for identity items; "a" / "b" for pairs
        ("position", pa.int32()),  # display order within the side
        ("pid", pa.string()),
        ("image_id", pa.string()),
        ("role", pa.string()),
    ]
)
ITEMS_SCHEMA = pa.schema(
    [
        ("item", pa.int32()),
        ("kind", pa.string()),  # identity | pair      (sent to the reviewer)
        ("stratum", pa.string()),  # why it is here   (never sent)
        ("pid_a", pa.string()),
        ("pid_b", pa.string()),
    ]
)


class ReviewError(BharatFaceError):
    pass


def _key(salt: str, value: str) -> str:
    return hashlib.sha256(f"{salt}:{value}".encode()).hexdigest()


def review_dir(private_root: Path) -> Path:
    return private_root / REVIEW_DIR


# --------------------------------------------------------------------- building the queue


def _round_robin(groups: list[list[str]], n: int) -> list[tuple[int, str]]:
    """Take up to n entries, one from each group in turn: (group index, value)."""
    out, cursors = [], [0] * len(groups)
    while len(out) < n and any(c < len(g) for c, g in zip(cursors, groups, strict=True)):
        for k, group in enumerate(groups):
            if len(out) < n and cursors[k] < len(group):
                out.append((k, group[cursors[k]]))
                cursors[k] += 1
    return out


def plan_items(
    identities: pa.Table,
    pairs: pa.Table,
    *,
    size: int = DEFAULT_SIZE,
    controls: int = DEFAULT_CONTROLS,
    pair_items: int = DEFAULT_PAIRS,
) -> list[dict[str, Any]]:
    """Which items, in which order. Deterministic for a given audit."""
    rows = [r for r in identities.to_pylist() if r["judged"]]
    by_hash = sorted(rows, key=lambda r: _key(SAMPLE_SALT, r["pid"]))
    strata = [[r["pid"] for r in by_hash if r["primary_flag"] == s] for s in IDENTITY_STRATA]
    unflagged = [r["pid"] for r in by_hash if not r["flagged"]]

    pair_rows = sorted(
        pairs.to_pylist(),
        key=lambda p: (p["kind"] != "same_person", _key(SAMPLE_SALT, p["pid_a"] + p["pid_b"])),
    )
    seen, chosen_pairs = set(), []
    for p in pair_rows:
        k = (p["pid_a"], p["pid_b"])
        if k not in seen and len(chosen_pairs) < pair_items:
            seen.add(k)
            chosen_pairs.append(p)

    n_controls = min(controls, len(unflagged))
    n_flagged = max(size - n_controls - len(chosen_pairs), 0)
    picked = _round_robin(strata, n_flagged)

    items = [
        {"kind": "identity", "stratum": IDENTITY_STRATA[k], "pid_a": pid, "pid_b": None}
        for k, pid in picked
    ]
    items += [
        {"kind": "identity", "stratum": "control", "pid_a": pid, "pid_b": None}
        for pid in unflagged[:n_controls]
    ]
    items += [
        {"kind": "pair", "stratum": p["kind"], "pid_a": p["pid_a"], "pid_b": p["pid_b"]}
        for p in chosen_pairs
    ]
    items.sort(key=lambda it: _key(ORDER_SALT, f"{it['pid_a']}|{it['pid_b']}"))
    for number, it in enumerate(items, start=1):
        it["item"] = number
    return items


def _photos(images: pa.Table) -> dict[str, list[dict[str, Any]]]:
    by_pid: dict[str, list[dict[str, Any]]] = {}
    for r in images.to_pylist():
        by_pid.setdefault(r["pid"], []).append(r)
    for rows in by_pid.values():
        rows.sort(key=lambda r: r["position"])
    return by_pid


def _pair_side(photos: list[dict[str, Any]], must: str | None) -> list[dict[str, Any]]:
    regs = [p for p in photos if p["role"] == "registration"]
    rest = [p for p in photos if p["role"] != "registration" and p["in_main"]]
    chosen = (regs + rest)[:PAIR_PHOTOS_PER_SIDE]
    if must and must not in {p["image_id"] for p in chosen}:
        extra = [p for p in photos if p["image_id"] == must]
        chosen = chosen[: PAIR_PHOTOS_PER_SIDE - 1] + extra
    return chosen


def build(
    private_root: Path,
    *,
    size: int = DEFAULT_SIZE,
    controls: int = DEFAULT_CONTROLS,
    pair_items: int = DEFAULT_PAIRS,
    replace: bool = False,
) -> dict[str, Any]:
    images, identities, pairs, meta = audit.read(private_root)
    directory = review_dir(private_root)
    if (directory / ITEMS_FILE).is_file():
        if decisions_file(private_root).is_file() and decisions_file(private_root).stat().st_size:
            raise ReviewError("the queue already has decisions; it cannot be rebuilt")
        if not replace:
            raise ReviewError("a review queue exists; pass replace to rebuild it")

    items = plan_items(identities, pairs, size=size, controls=controls, pair_items=pair_items)
    photos = _photos(images)
    near = {
        (p["pid_a"], p["pid_b"]): (p["image_a"], p["image_b"])
        for p in pairs.to_pylist()
        if p["kind"] == "near_duplicate"
    }
    queue = []
    for it in items:
        if it["kind"] == "identity":
            sides = [("a", photos.get(it["pid_a"], []))]
        else:
            must_a, must_b = near.get((it["pid_a"], it["pid_b"]), (None, None))
            if it["stratum"] != "near_duplicate":
                must_a = must_b = None
            sides = [
                ("a", _pair_side(photos.get(it["pid_a"], []), must_a)),
                ("b", _pair_side(photos.get(it["pid_b"], []), must_b)),
            ]
        for side, rows in sides:
            for position, r in enumerate(rows):
                queue.append(
                    {"item": it["item"], "side": side, "position": position, "pid": r["pid"],
                     "image_id": r["image_id"], "role": r["role"]}
                )  # fmt: skip

    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    for name, table in (
        (ITEMS_FILE, pa.Table.from_pylist(items, schema=ITEMS_SCHEMA)),
        (QUEUE_FILE, pa.Table.from_pylist(queue, schema=QUEUE_SCHEMA)),
    ):
        target = directory / name
        tmp = target.with_name(name + ".tmp")
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(target)
        target.chmod(0o600)
    strata: dict[str, int] = {}
    for it in items:
        strata[it["stratum"]] = strata.get(it["stratum"], 0) + 1
    return {
        "items": len(items),
        "photos": len(queue),
        "items_by_group": strata,  # item counts, not shown to the reviewer
        "audit_outputs_sha256": meta.get("outputs_sha256"),
    }


# --------------------------------------------------------------------- reading the queue


class Queue:
    """The frozen queue, loaded once by the API."""

    def __init__(self, private_root: Path):
        directory = review_dir(private_root)
        if not (directory / ITEMS_FILE).is_file():
            raise ReviewError("no review queue; run 'review queue' first")
        self.private_root = private_root
        self.items = {r["item"]: r for r in pq.read_table(directory / ITEMS_FILE).to_pylist()}
        self.photos: dict[int, list[dict[str, Any]]] = {}
        for r in pq.read_table(directory / QUEUE_FILE).to_pylist():
            self.photos.setdefault(r["item"], []).append(r)
        for rows in self.photos.values():
            rows.sort(key=lambda r: (r["side"], r["position"]))

    def __len__(self) -> int:
        return len(self.items)

    def item(self, number: int) -> dict[str, Any]:
        if number not in self.items:
            raise ReviewError("no such item")
        return self.items[number]

    def photo(self, number: int, index: int) -> dict[str, Any]:
        rows = self.photos.get(number, [])
        if not 0 <= index < len(rows):
            raise ReviewError("no such photo")
        return rows[index]


# --------------------------------------------------------------------- decisions


def decisions_file(private_root: Path) -> Path:
    return review_dir(private_root) / DECISIONS_FILE


def record(
    private_root: Path, queue: Queue, number: int, verdict: str, marked: Sequence[int] = ()
) -> dict[str, Any]:
    item = queue.item(number)
    if verdict not in VERDICTS[item["kind"]]:
        raise ReviewError("verdict not allowed for this item")
    count = len(queue.photos.get(number, []))
    marked = sorted({int(m) for m in marked})
    if any(not 0 <= m < count for m in marked):
        raise ReviewError("marked photo out of range")
    if item["kind"] == "pair" and marked:
        raise ReviewError("pair items take no photo marks")
    entry = {
        "item": number,
        "verdict": verdict,
        "marked": marked,
        "at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
    }
    path = decisions_file(private_root)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def latest(private_root: Path) -> dict[int, dict[str, Any]]:
    """The latest decision per item."""
    path = decisions_file(private_root)
    out: dict[int, dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[int(entry["item"])] = entry
    return out


def progress(private_root: Path, queue: Queue) -> dict[str, int]:
    decided = latest(private_root)
    return {"items": len(queue), "decided": sum(1 for n in queue.items if n in decided)}


# --------------------------------------------------------------------- measuring the audit


def _rate(hit: int, total: int) -> float | None:
    return round(hit / total, 4) if total >= 10 else None


def precision(private_root: Path) -> dict[str, Any]:
    """How often the audit was right, by the owner's verdicts. Aggregates only."""
    queue = Queue(private_root)
    decided = latest(private_root)
    images, *_ = audit.read(private_root)
    outside = {r["image_id"] for r in images.to_pylist() if not r["in_main"]}

    groups: dict[str, dict[str, int]] = {}
    flagged_photos = flagged_marked = marked_total = marked_flagged = 0
    for number, item in queue.items.items():
        d = decided.get(number)
        g = groups.setdefault(
            item["stratum"], {"items": 0, "decided": 0, "confirmed": 0, "unsure": 0}
        )
        g["items"] += 1
        if d is None:
            continue
        g["decided"] += 1
        if d["verdict"] == "cannot_tell":
            g["unsure"] += 1
            continue
        problem = d["verdict"] in ("contains_other_person", "registration_differs", "same_person")
        g["confirmed"] += int(problem)
        if item["kind"] == "identity":
            photos = queue.photos[number]
            marked = {photos[m]["image_id"] for m in d["marked"]}
            doubted = {p["image_id"] for p in photos} & outside
            flagged_photos += len(doubted)
            flagged_marked += len(doubted & marked)
            marked_total += len(marked)
            marked_flagged += len(marked & doubted)

    flagged_identity = [groups[s] for s in IDENTITY_STRATA if s in groups]
    conf = sum(g["confirmed"] for g in flagged_identity)
    answered = sum(g["decided"] - g["unsure"] for g in flagged_identity)
    control = groups.get("control", {"decided": 0, "unsure": 0, "confirmed": 0})
    control_answered = control["decided"] - control["unsure"]
    pair_groups = [groups[s] for s in ("same_person", "near_duplicate") if s in groups]
    pair_conf = sum(g["confirmed"] for g in pair_groups)
    pair_answered = sum(g["decided"] - g["unsure"] for g in pair_groups)
    return {
        "progress": progress(private_root, queue),
        "complete": all(n in decided for n in queue.items),
        "flagged_identities": {
            "answered": answered,
            "confirmed": conf,
            "precision": _rate(conf, answered),
        },
        "by_flag": {
            s: {
                "answered": groups[s]["decided"] - groups[s]["unsure"],
                "confirmed": groups[s]["confirmed"],
                "precision": _rate(
                    groups[s]["confirmed"], groups[s]["decided"] - groups[s]["unsure"]
                ),
            }
            for s in IDENTITY_STRATA
            if s in groups
        },
        "controls": {
            "answered": control_answered,
            "with_a_problem": control["confirmed"],
            "problem_rate": _rate(control["confirmed"], control_answered),
        },
        "pairs": {"answered": pair_answered, "confirmed_same_person": pair_conf},
        "photos": {
            "doubted_by_audit_in_answered_items": flagged_photos,
            "of_which_marked_by_owner": flagged_marked,
            "marked_by_owner": marked_total,
            "of_which_doubted_by_audit": marked_flagged,
        },
        "unsure_answers": sum(g["unsure"] for g in groups.values()),
    }
