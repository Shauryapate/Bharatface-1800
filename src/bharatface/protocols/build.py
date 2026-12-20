"""Build and freeze the P1-P3 image lists for one split.

=========  ===========================================================================
P1         **Cross-quality verification.** Probes: the split's research-set punch
           photos. References: the split's registration photos. A probe is compared
           with every identity's *template*; the template score is the maximum over
           that identity's registration photos (most people have exactly one).
           Genuine: probe vs its own identity. Impostor: probe vs every other one.
P2         **Same-quality verification.** The same punch photos compared with each
           other. Genuine: two photos of one identity taken on *different* days
           (same-day pairs are excluded: near-duplicates would flatter the result).
           Impostor: two photos of different identities. Days are calendar days in
           India Standard Time (UTC+05:30), where the photos were taken.
P3         **Open-set identification.** The identities that have a registration are
           split in half by a fixed hash of their pid. The *mated* half's
           registrations form the gallery; the other half's punches are non-mated
           probes ("someone not enrolled"). Every punch of either half is a probe.
=========  ===========================================================================

At most 24 probes per identity, spread across the timeline, is inherited from
the research set (phase 2), so heavy users do not dominate.

**Frozen.** Each table is written once with the SHA-256 of its canonical
content in ``meta.json``. Building again from the same inputs gives the same
hash; a different hash means the inputs changed (for example after ``forget``),
and the build is refused until the old lists are deliberately removed. A
benchmark re-hashes the lists it reads and refuses lists that no longer match.

**The test split is refused.** Owner rule: test is opened once, in phase 11, and
that access is logged. Nothing here can build or read a test protocol.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ..errors import BharatFaceError

PROTOCOLS_DIR = "protocols"
ALLOWED_SPLITS = ("train", "val")
RULES_VERSION = "protocols/v1"
IST_OFFSET_MS = 19_800_000  # UTC+05:30
DAY_MS = 86_400_000
OPEN_SET_SALT = "p3-open-set/v1"

P1_SCHEMA = pa.schema([("image_id", pa.string()), ("pid", pa.string()), ("side", pa.string())])
P2_SCHEMA = pa.schema([("image_id", pa.string()), ("pid", pa.string()), ("day", pa.int32())])
P3_SCHEMA = pa.schema(
    [
        ("image_id", pa.string()),
        ("pid", pa.string()),
        ("side", pa.string()),
        ("mated", pa.bool_()),
    ]
)
SCHEMAS = {"P1": P1_SCHEMA, "P2": P2_SCHEMA, "P3": P3_SCHEMA}


class ProtocolError(BharatFaceError):
    pass


def check_split(split: str) -> None:
    if split == "test":
        raise ProtocolError(
            "the test split is reserved for the single, logged final evaluation (phase 11)"
        )
    if split not in ALLOWED_SPLITS:
        raise ProtocolError(f"unknown split '{split}'")


# raw: folders as delivered. clean: minus the phase-6 (ArcFace) exclusions.
# clean-sface: minus the exclusions of the same audit run with SFace (phase 7
# sensitivity analysis: is a result an artefact of which model cleaned the list?).
VARIANTS = ("raw", "clean", "clean-sface")


def split_dir(private_root: Path, split: str, variant: str = "raw") -> Path:
    """``protocols/<split>`` for the raw lists, ``protocols/<split>-<variant>`` otherwise."""
    check_split(split)
    if variant not in VARIANTS:
        raise ProtocolError(f"unknown list variant '{variant}'")
    return private_root / PROTOCOLS_DIR / (split if variant == "raw" else f"{split}-{variant}")


def ist_day(captured_ms: int | None) -> int | None:
    """Calendar day number in India Standard Time."""
    if captured_ms is None:
        return None
    return (int(captured_ms) + IST_OFFSET_MS) // DAY_MS


def is_mated(pid: str) -> bool:
    """Fixed, keyless half-split of identities for P3 (pids are already pseudonymous)."""
    return hashlib.sha256(f"{OPEN_SET_SALT}:{pid}".encode()).digest()[-1] % 2 == 0


def content_hash(table: pa.Table) -> str:
    """SHA-256 of the rows in a canonical order and text form."""
    rows = sorted(
        "\t".join("" if v is None else str(v) for v in row.values()) for row in table.to_pylist()
    )
    digest = hashlib.sha256()
    digest.update(("\t".join(table.column_names) + "\n").encode())
    for line in rows:
        digest.update(line.encode())
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass(frozen=True)
class Image:
    image_id: str
    pid: str
    role: str
    captured_ms: int | None


def split_images(
    catalog: pa.Table, research: pa.Table, splits: pa.Table, split: str
) -> list[Image]:
    """The split's research-set images, sorted by image id."""
    check_split(split)
    in_split = {
        row["pid"] for row in splits.select(["pid", "split"]).to_pylist() if row["split"] == split
    }
    wanted = set(research.column("image_id").to_pylist())
    images = [
        Image(r["image_id"], r["pid"], r["role"], r["captured_ms"])
        for r in catalog.select(["image_id", "pid", "role", "captured_ms", "usable"]).to_pylist()
        if r["usable"] and r["image_id"] in wanted and r["pid"] in in_split
    ]
    images.sort(key=lambda image: image.image_id)
    return images


def build_tables(images: list[Image]) -> dict[str, pa.Table]:
    punches = [i for i in images if i.role == "punch"]
    registrations = [i for i in images if i.role == "registration"]
    p1 = [{"image_id": i.image_id, "pid": i.pid, "side": "probe"} for i in punches] + [
        {"image_id": i.image_id, "pid": i.pid, "side": "reference"} for i in registrations
    ]
    p2 = [{"image_id": i.image_id, "pid": i.pid, "day": ist_day(i.captured_ms)} for i in punches]
    with_reference = {i.pid for i in registrations}
    p3 = [
        {"image_id": i.image_id, "pid": i.pid, "side": "probe", "mated": is_mated(i.pid)}
        for i in punches
        if i.pid in with_reference
    ] + [
        {"image_id": i.image_id, "pid": i.pid, "side": "gallery", "mated": True}
        for i in registrations
        if is_mated(i.pid)
    ]
    return {
        "P1": pa.Table.from_pylist(p1, schema=P1_SCHEMA),
        "P2": pa.Table.from_pylist(p2, schema=P2_SCHEMA),
        "P3": pa.Table.from_pylist(p3, schema=P3_SCHEMA),
    }


def _counts(name: str, table: pa.Table) -> dict[str, Any]:
    rows = table.to_pylist()
    pids = {r["pid"] for r in rows}
    out: dict[str, Any] = {"rows": len(rows), "identities": len(pids)}
    if name == "P1":
        out["probes"] = sum(r["side"] == "probe" for r in rows)
        out["references"] = sum(r["side"] == "reference" for r in rows)
        out["identities_with_reference"] = len({r["pid"] for r in rows if r["side"] == "reference"})
    elif name == "P2":
        out["probes_without_day"] = sum(r["day"] is None for r in rows)
    else:
        out["gallery_images"] = sum(r["side"] == "gallery" for r in rows)
        out["mated_identities"] = len({r["pid"] for r in rows if r["mated"]})
        out["non_mated_identities"] = len({r["pid"] for r in rows if not r["mated"]})
    return out


def build(
    private_root: Path,
    catalog: pa.Table,
    research: pa.Table,
    splits: pa.Table,
    split: str,
    *,
    variant: str = "raw",
    exclusions: set[str] | None = None,
    exclusions_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the three tables and ``meta.json``; refuse to overwrite different raw lists.

    ``variant="clean"`` drops every image in ``exclusions`` (phase 6, noise
    audit). Clean lists follow the exclusion list, which changes while the
    owner's review is open, so a clean variant may be rebuilt; its meta records
    the exclusion hash and whether that list was provisional or final.
    """
    directory = split_dir(private_root, split, variant)
    if variant != "raw" and exclusions is None:
        raise ProtocolError("clean lists need the exclusion list")
    images = split_images(catalog, research, splits, split)
    if variant != "raw":
        images = [i for i in images if i.image_id not in exclusions]
    tables = build_tables(images)
    hashes = {name: content_hash(table) for name, table in tables.items()}

    meta_file = directory / "meta.json"
    if meta_file.is_file():
        previous = json.loads(meta_file.read_text())
        if previous.get("hashes") == hashes:
            if variant != "raw":
                # tables are the same, but the exclusion list may have moved on
                # (provisional -> final, or a change that touches only other splits)
                previous["exclusions"] = _exclusions_block(
                    catalog, research, splits, split, exclusions, exclusions_meta
                )
                _write_meta(meta_file, previous)
            return {**previous, "unchanged": True}
        if variant == "raw":
            raise ProtocolError(
                "frozen protocol lists exist for this split and the inputs have changed; "
                "remove the split's protocols folder deliberately to rebuild them"
            )

    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    for name, table in tables.items():
        target = directory / f"{name}.parquet"
        tmp = target.with_name(target.name + ".tmp")
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(target)
        target.chmod(0o600)
    meta = {
        "split": split,
        "variant": variant,
        "rules": RULES_VERSION,
        "hashes": hashes,
        "counts": {name: _counts(name, table) for name, table in tables.items()},
    }
    if variant != "raw":
        meta["exclusions"] = _exclusions_block(
            catalog, research, splits, split, exclusions, exclusions_meta
        )
    _write_meta(meta_file, meta)
    return {**meta, "unchanged": False}


def _exclusions_block(
    catalog: pa.Table,
    research: pa.Table,
    splits: pa.Table,
    split: str,
    exclusions: set[str],
    exclusions_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "sha256": (exclusions_meta or {}).get("exclusions_sha256"),
        "status": (exclusions_meta or {}).get("status"),
        "photos_removed_from_split": sum(
            1 for i in split_images(catalog, research, splits, split) if i.image_id in exclusions
        ),
    }


def _write_meta(meta_file: Path, meta: dict[str, Any]) -> None:
    tmp = meta_file.with_name("meta.json.tmp")
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True))
    tmp.replace(meta_file)
    meta_file.chmod(0o600)


def load(
    private_root: Path, split: str, variant: str = "raw"
) -> tuple[dict[str, pa.Table], dict[str, Any]]:
    """Read the frozen tables, verifying each against its recorded hash."""
    directory = split_dir(private_root, split, variant)
    meta_file = directory / "meta.json"
    if not meta_file.is_file():
        raise ProtocolError(
            f"no {variant} protocols for split '{split}'; run 'protocols build' first"
        )
    meta = json.loads(meta_file.read_text())
    tables = {}
    for name in SCHEMAS:
        table = pq.read_table(directory / f"{name}.parquet")
        if content_hash(table) != meta["hashes"][name]:
            raise ProtocolError(
                f"{name} no longer matches its frozen hash (changed after it was built, "
                "e.g. by an erasure); rebuild the protocols"
            )
        tables[name] = table
    return tables, meta
