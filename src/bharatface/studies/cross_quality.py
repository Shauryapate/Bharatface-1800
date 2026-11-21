"""RQ1: how much harder is registration-vs-punch than punch-vs-punch matching?

Hypothesis (frozen): the cross-quality miss rate (P1) is at least 2x the
same-quality miss rate (P2) at FMR = 0.001.

**Same people on both sides.** P1 needs a registration photo, P2 needs punches
on two different days. Comparing P1 over one set of people with P2 over
another would mix "harder comparison" with "different people", so both are
restricted to the identities that qualify for both (``common_identities``).

**Each protocol at its own threshold.** FNMR is read at the threshold where
that protocol's own impostor comparisons give FMR = 0.001: the question is how
hard each task is at the same security level, not at one shared score.

**Paired.** P1 and P2 are evaluated on the *same* identity-bootstrap
replicates, so the interval of the ratio FNMR(P1) / FNMR(P2) and of the
difference reflect the same resampled people. A replicate where the
same-quality miss rate is 0 has no ratio and is dropped (and counted).

Verdict (plan): supported if the ratio's interval lies at or above 2; not
supported if it lies below 2; inconclusive otherwise or if the same-quality
miss rate is 0. Primary: ArcFace end to end; a verdict stands only if both
clean lists give it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from .. import benchmark
from ..metrics import bootstrap
from ..store import embeddings as store
from . import common
from . import plan as study_plan

LEVELS = ("end_to_end", "comparison")


def common_identities(tables: dict[str, pa.Table]) -> list[str]:
    with_reference = {
        r["pid"]
        for r in tables["P1"].select(["pid", "side"]).to_pylist()
        if r["side"] == "reference"
    }
    days: dict[str, set[int]] = {}
    for r in tables["P2"].select(["pid", "day"]).to_pylist():
        if r["day"] is not None:
            days.setdefault(r["pid"], set()).add(r["day"])
    with_pairs = {pid for pid, d in days.items() if len(d) >= 2}
    return sorted(with_reference & with_pairs)


def verdict(ratio_entry: dict[str, Any], threshold: float) -> str:
    return common.interval_verdict(ratio_entry, supported_low=threshold, not_high=threshold)


def evaluate(
    tables: dict[str, pa.Table],
    stores: dict[str, store.Store],
    plan: dict[str, Any],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    """RQ1 on one list variant (no file I/O)."""
    cfg = plan["rq1"]
    fmr = plan["operating_point_fmr"]
    pids = common_identities(tables)
    if len(pids) < 2:
        raise common.StudyError("RQ1 needs at least two identities with both P1 and P2 pairs")
    index = {pid: k for k, pid in enumerate(pids)}
    weights = bootstrap.draws(len(pids), replicates, seed)
    p1_table = common.restrict(tables["P1"], pids)
    p2_table = common.restrict(tables["P2"], pids)

    out: dict[str, Any] = {}
    for name, st in stores.items():
        p1, p1_facts = benchmark.prepare_p1(p1_table, st, index)
        p2, p2_facts = benchmark.prepare_p2(p2_table, st, index)
        entry: dict[str, Any] = {
            "facts": {
                "P1_genuine_attempts": p1_facts["end_to_end_genuine_attempts"],
                "P1_impostor_comparisons": p1_facts["impostor_comparisons"],
                "P2_genuine_attempts": p2_facts["end_to_end_genuine_attempts"],
                "P2_impostor_comparisons": p2_facts["impostor_comparisons"],
                "P2_same_day_pairs_excluded": p2_facts["same_day_pairs_excluded"],
            }
        }
        for level in LEVELS:
            a, a_reps = common.rate(p1[level], fmr, weights)
            b, b_reps = common.rate(p2[level], fmr, weights)
            r_reps = common.ratio(a_reps, b_reps)
            r = a / b if a is not None and b is not None and b > 0 else None
            diff = bootstrap.paired_difference(a_reps, b_reps)
            ratio_entry = common.estimate(r, r_reps, 4)
            entry[level] = {
                "cross_quality_fnmr": common.estimate(a, a_reps),
                "same_quality_fnmr": common.estimate(b, b_reps),
                "ratio": {**ratio_entry, "replicates_without_ratio": int(np.isnan(r_reps).sum())},
                "difference": {
                    "value": None if a is None or b is None else round(a - b, 6),
                    "ci95": diff["ci95"],
                    "excludes_zero": diff["excludes_zero"],
                },
                "verdict": verdict(ratio_entry, cfg["ratio_threshold"]),
            }
        out[name] = entry
    return {"identities": common.people(len(pids)), "pipelines": out}


def run(
    private_root: Path,
    split: str | None = None,
    lists: Sequence[str] | None = None,
    *,
    replicates: int | None = None,
    seed: int | None = None,
    require_final: bool = True,
    progress: Callable[[str], None] | None = None,
) -> tuple[str, dict[str, Any]]:
    plan = study_plan.load()
    cfg = plan["rq1"]
    split = split or plan["split"]
    lists = list(lists or plan["lists"]["report"])
    replicates = replicates if replicates is not None else plan["bootstrap"]["replicates"]
    seed = seed if seed is not None else plan["bootstrap"]["seed"]
    if require_final:
        common.require_phase6_final(private_root)
    stores = common.open_stores(private_root, cfg["pipelines"])

    results, hashes = {}, {}
    for variant in lists:
        tables, meta = common.load_list(private_root, split, variant, require_final=require_final)
        hashes[variant] = {"protocols": meta.get("hashes"), "exclusions": meta.get("exclusions")}
        results[variant] = evaluate(tables, stores, plan, replicates=replicates, seed=seed)
        if progress:
            progress(f"rq1 {variant}: done")

    primary, level = cfg["primary_pipeline"], cfg["primary_level"]
    by_list = {v: results[v]["pipelines"][primary][level]["verdict"] for v in results}
    metrics = {
        **common.run_header(plan, "rq1", split, lists, replicates=replicates, seed=seed),
        "question": cfg["question"],
        "hypothesis": cfg["hypothesis"],
        "inputs": hashes,
        "results": results,
        "verdict": {
            "pipeline": primary,
            "level": level,
            "by_list": by_list,
            **common.combine(by_list, plan["lists"]["decide"]),
        },
    }
    name = common.write_run(private_root, "rq1", split, metrics, render(metrics))
    return name, metrics


def render(m: dict[str, Any]) -> str:
    lines = [
        f"# RQ1 — cross- vs same-quality ({m['split']})",
        "",
        f"**Question.** {m['question']}",
        "",
        f"**Hypothesis (frozen).** {m['hypothesis']}",
        "",
        f"**Verdict: {m['verdict']['verdict']}** — {m['verdict']['reason']} "
        f"(pipeline {m['verdict']['pipeline']}, {m['verdict']['level'].replace('_', ' ')}).",
        "",
        f"Plan {m['plan']['version']} `{m['plan']['sha256'][:12]}`; identity bootstrap, "
        f"{m['bootstrap']['replicates']} replicates; FMR = {m['operating_point_fmr']:g}.",
        "",
    ]
    for variant, res in m["results"].items():
        lines += [f"## List: {variant} ({res['identities']} identities on both sides)", ""]
        rows = []
        for name, p in res["pipelines"].items():
            for level in LEVELS:
                e = p[level]
                rows.append(
                    [
                        name,
                        level.replace("_", " "),
                        common.pct(e["cross_quality_fnmr"]),
                        common.pct(e["same_quality_fnmr"]),
                        common.num(e["ratio"], 2),
                        e["verdict"],
                    ]
                )
        lines += [
            common.table(
                ["pipeline", "level", "P1 FNMR", "P2 FNMR", "ratio P1/P2", "verdict"], rows
            ),
            "",
        ]
    lines += [
        "Each protocol is read at its own threshold for FMR = 0.001. Intervals: 95 %, "
        "identity bootstrap; P1 and P2 on the same replicates.",
        "",
    ]
    return "\n".join(lines)
