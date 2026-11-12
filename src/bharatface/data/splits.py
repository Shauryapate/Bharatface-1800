"""Identity-disjoint train / val / test split.

Plan §6: **train 50 / val 20 / test 30, by identity, stratified by batch.**

Why by identity: a person's photos are highly correlated. Splitting by image
would put the same face in training and test and inflate every number.

Why stratified by batch: batches differ in size, capture period and punch
counts. Allocating within each batch keeps those proportions in all three
splits, so a val result is a fair preview of a test result.

Why a keyed hash rather than a shuffle: the split must be **reproducible from
the configuration alone**, identical on every machine and every rerun, and it
must stay stable when identities are added later — an identity's assignment
depends only on its own pid.

Test is opened once, in phase 11, and that access is logged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .pseudonymise import Pseudonymiser

SPLITS_FILE = "splits.parquet"
SPLIT_SALT = "split/v1"
DEFAULT_RATIOS = (("train", 0.50), ("val", 0.20), ("test", 0.30))

SPLIT_SCHEMA = pa.schema([("pid", pa.string()), ("split", pa.string()), ("bucket", pa.int64())])


@dataclass(frozen=True)
class SplitSummary:
    counts: dict[str, int]
    by_batch: dict[str, dict[str, int]]
    ratios: dict[str, float]
    identities: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "identities": self.identities,
            "counts": self.counts,
            "share": {k: round(v, 4) for k, v in self.ratios.items()},
            "by_batch": self.by_batch,
        }


def assign(
    identities: Sequence[tuple[str, str]],
    pseudonymiser: Pseudonymiser,
    ratios: Sequence[tuple[str, float]] = DEFAULT_RATIOS,
) -> dict[str, str]:
    """Assign each ``(pid, batch_key)`` to a split.

    Within a batch, identities are ordered by a keyed hash of the pid and cut at
    the cumulative ratio boundaries. This gives each batch the target proportions
    exactly (up to rounding) instead of only in expectation, which matters for
    the smaller batches.
    """
    total = sum(share for _, share in ratios)
    if abs(total - 1.0) > 1e-9:
        raise ValueError("split ratios must sum to 1.0")

    by_batch: dict[str, list[tuple[int, str]]] = {}
    for pid, batch_key in identities:
        by_batch.setdefault(batch_key, []).append((pseudonymiser.bucket(pid, SPLIT_SALT), pid))

    assignment: dict[str, str] = {}
    for batch_key in sorted(by_batch):
        # Sort by (keyed hash, pid): the pid breaks ties deterministically.
        ordered = sorted(by_batch[batch_key], key=lambda item: (item[0], item[1]))
        n = len(ordered)
        start = 0
        cumulative = 0.0
        for i, (name, share) in enumerate(ratios):
            cumulative += share
            end = n if i == len(ratios) - 1 else round(n * cumulative)
            for _, pid in ordered[start:end]:
                assignment[pid] = name
            start = end
    return assignment


def table(assignment: dict[str, str], pseudonymiser: Pseudonymiser) -> pa.Table:
    rows = [
        {"pid": pid, "split": split, "bucket": pseudonymiser.bucket(pid, SPLIT_SALT)}
        for pid, split in sorted(assignment.items())
    ]
    return pa.Table.from_pylist(rows, schema=SPLIT_SCHEMA)


def summarise(assignment: dict[str, str], identities: Sequence[tuple[str, str]]) -> SplitSummary:
    counts: dict[str, int] = {}
    by_batch: dict[str, dict[str, int]] = {}
    for pid, batch_key in identities:
        split = assignment[pid]
        counts[split] = counts.get(split, 0) + 1
        by_batch.setdefault(batch_key, {})
        by_batch[batch_key][split] = by_batch[batch_key].get(split, 0) + 1
    n = max(1, len(identities))
    return SplitSummary(
        counts=dict(sorted(counts.items())),
        by_batch={k: dict(sorted(v.items())) for k, v in sorted(by_batch.items())},
        ratios={k: v / n for k, v in sorted(counts.items())},
        identities=len(identities),
    )


def write(private_root: Path, splits: pa.Table) -> int:
    target = private_root / SPLITS_FILE
    tmp = target.with_suffix(".tmp")
    pq.write_table(splits, tmp, compression="zstd")
    tmp.replace(target)
    target.chmod(0o600)
    return target.stat().st_size


def read(private_root: Path) -> pa.Table:
    path = private_root / SPLITS_FILE
    if not path.is_file():
        raise FileNotFoundError("splits not found; run 'bharatface split' first")
    return pq.read_table(path)


def as_mapping(splits: pa.Table) -> dict[str, str]:
    return dict(
        zip(splits.column("pid").to_pylist(), splits.column("split").to_pylist(), strict=True)
    )
