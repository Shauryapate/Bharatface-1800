"""Research-set selection.

Owner decision Q-A: **all** eligible images are aligned (phase 3), but
experiments and training run on a research subset — per identity, *all*
registration photos plus at most *k* punches (default 24) **spread evenly over
that identity's timeline**.

Why cap at all: punch counts are extremely skewed (finding D2 — a quarter of
identities have 2 photos or fewer, one has 502). Without a cap, a handful of
heavy users would supply most comparisons and every metric would describe them
rather than the workforce.

Why spread over time rather than take the first *k*: template ageing is RQ4.
Taking the earliest 24 punches would compress most identities into their first
weeks and make the ageing question unanswerable.

The rule is deterministic: the same catalogue always yields the same set.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

RESEARCH_SET_FILE = "research_set.parquet"
DEFAULT_MAX_PUNCHES = 24

RESEARCH_SCHEMA = pa.schema(
    [("image_id", pa.string()), ("pid", pa.string()), ("role", pa.string()), ("rank", pa.int64())]
)


def evenly_spaced(n: int, k: int) -> list[int]:
    """Indices of ``k`` items spread over ``n``, always including first and last.

    ``evenly_spaced(5, 3) == [0, 2, 4]``. For ``k >= n`` every index is returned.
    """
    if k <= 0 or n <= 0:
        return []
    if k >= n:
        return list(range(n))
    if k == 1:
        return [0]
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


@dataclass(frozen=True)
class ResearchSetSummary:
    identities: int
    images: int
    punches: int
    registrations: int
    capped_identities: int
    punches_per_identity: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "identities": self.identities,
            "images": self.images,
            "punches": self.punches,
            "registrations": self.registrations,
            "identities_at_the_cap": self.capped_identities,
            "punches_per_identity": self.punches_per_identity,
        }


def select(
    rows: Sequence[dict[str, Any]], max_punches: int = DEFAULT_MAX_PUNCHES
) -> tuple[list[dict[str, Any]], ResearchSetSummary]:
    """Choose the research set from usable catalogue rows."""
    by_pid: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        entry = by_pid.setdefault(row["pid"], {"punch": [], "registration": []})
        entry[row["role"]].append(row)

    selected: list[dict[str, Any]] = []
    capped = 0
    per_identity: list[int] = []

    for pid in sorted(by_pid):
        entry = by_pid[pid]
        for rank, row in enumerate(
            sorted(entry["registration"], key=lambda r: (r["captured_ms"] or 0, r["image_id"]))
        ):
            selected.append(
                {"image_id": row["image_id"], "pid": pid, "role": "registration", "rank": rank}
            )
        punches = sorted(entry["punch"], key=lambda r: (r["captured_ms"] or 0, r["image_id"]))
        picks = evenly_spaced(len(punches), max_punches)
        if len(punches) > max_punches:
            capped += 1
        per_identity.append(len(picks))
        for rank, idx in enumerate(picks):
            selected.append(
                {
                    "image_id": punches[idx]["image_id"],
                    "pid": pid,
                    "role": "punch",
                    "rank": rank,
                }
            )

    punches_total = sum(1 for r in selected if r["role"] == "punch")
    regs_total = len(selected) - punches_total
    per_identity.sort()
    summary = ResearchSetSummary(
        identities=len(by_pid),
        images=len(selected),
        punches=punches_total,
        registrations=regs_total,
        capped_identities=capped,
        punches_per_identity=distribution(per_identity),
    )
    return selected, summary


def distribution(values: Sequence[float]) -> dict[str, float]:
    """Min, quartiles, max and mean. Sorts its own input: callers need not."""
    values = sorted(values)
    if not values:
        return {}
    n = len(values)

    def q(p: float) -> float:
        return float(values[min(n - 1, int(p * n))])

    return {
        "min": float(values[0]),
        "p25": q(0.25),
        "median": q(0.50),
        "p75": q(0.75),
        "max": float(values[-1]),
        "mean": round(sum(values) / n, 2),
    }


def write(private_root: Path, selected: Sequence[dict[str, Any]]) -> int:
    table = pa.Table.from_pylist(list(selected), schema=RESEARCH_SCHEMA)
    target = private_root / RESEARCH_SET_FILE
    tmp = target.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(target)
    target.chmod(0o600)
    return target.stat().st_size


def read(private_root: Path) -> pa.Table:
    path = private_root / RESEARCH_SET_FILE
    if not path.is_file():
        raise FileNotFoundError("research set not found; run 'bharatface research-set' first")
    return pq.read_table(path)
