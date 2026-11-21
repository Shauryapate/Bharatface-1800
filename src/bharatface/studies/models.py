"""RQ2: accuracy per CPU millisecond, the cost of a permissive licence, detector choice.

Hypothesis (frozen): a permissively licensed pair (YuNet + SFace) is measurably
worse than research-only buffalo_l (ArcFace R50 on SCRFD crops), and the gap is
larger on the cross-quality track. Two parts, both on the same identity
replicates for every pipeline:

* **H2a**: FNMR_P1(permissive) - FNMR_P1(research-only) > 0;
* **H2b**: that gap minus the same gap on P2 > 0 (a "gap of gaps").

Supported if both intervals lie above 0, not supported if either lies below 0,
inconclusive otherwise; and, as for every phase-7 verdict, only if both clean
lists agree.

**Circularity.** The ``clean`` lists were built by ArcFace, which can flatter
ArcFace: photos ArcFace finds hard are the ones it removed. The
``clean-sface`` lists were built by SFace, which can flatter SFace. A gap that
holds on both is not an artefact of the cleaning model.

**Cost** (descriptive): median detector milliseconds per image from the phase-3
alignment records plus median recogniser milliseconds from the phase-4
embedding run, both one thread on this laptop. **Face-found rate**: share of
the list's photos for which the detector produced a crop, by photo role.
**Pareto**: a pipeline is on the front if no other pipeline is at least as fast
and at least as accurate on P1, and strictly better in one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .. import benchmark
from ..metrics import bootstrap
from ..store import embeddings as store
from ..vision import alignment
from . import common
from . import plan as study_plan


def cost(
    detections: pa.Table | None, image_ids: set[str], st: store.Store, crops: str
) -> dict[str, Any]:
    """ms per image and face-found rates for one pipeline on one list's photos."""
    timing = (st.meta.get("timing_ms_per_image") or {}).get("ms_embed") or {}
    rec_ms = timing.get("median")
    out: dict[str, Any] = {"recogniser_ms": rec_ms, "detector_ms": None, "face_found": None}
    if detections is None:
        out["total_ms"] = None
        return out
    cols = ["image_id", "role", f"crop_{crops}", f"ms_{crops}"]
    rows = [r for r in detections.select(cols).to_pylist() if r["image_id"] in image_ids]
    ms = [r[f"ms_{crops}"] for r in rows if r[f"ms_{crops}"] is not None]
    out["detector_ms"] = round(float(np.median(ms)), 2) if ms else None
    found = {}
    for role in ("registration", "punch"):
        part = [bool(r[f"crop_{crops}"]) for r in rows if r["role"] == role]
        found[role] = round(sum(part) / len(part), 5) if part else None
    out["face_found"] = found
    out["total_ms"] = (
        round(out["detector_ms"] + rec_ms, 2)
        if out["detector_ms"] is not None and rec_ms is not None
        else None
    )
    return out


def pareto(points: dict[str, tuple[float | None, float | None]]) -> dict[str, bool | None]:
    """name -> on the (ms, FNMR) front? None when either value is missing."""
    out: dict[str, bool | None] = {}
    known = {k: v for k, v in points.items() if v[0] is not None and v[1] is not None}
    for name, (ms, err) in points.items():
        if name not in known:
            out[name] = None
            continue
        out[name] = not any(
            o_ms <= ms and o_err <= err and (o_ms < ms or o_err < err)
            for other, (o_ms, o_err) in known.items()
            if other != name
        )
    return out


def evaluate(
    tables: dict[str, pa.Table],
    stores: dict[str, store.Store],
    plan: dict[str, Any],
    *,
    replicates: int,
    seed: int,
    detections: pa.Table | None = None,
) -> dict[str, Any]:
    cfg = plan["rq2"]
    fmr = plan["operating_point_fmr"]
    level = cfg["level"]
    pids = sorted(
        set(tables["P1"].column("pid").to_pylist()) | set(tables["P2"].column("pid").to_pylist())
    )
    index = {pid: k for k, pid in enumerate(pids)}
    weights = bootstrap.draws(len(pids), replicates, seed)
    image_ids = set(tables["P1"].column("image_id").to_pylist())

    pipelines: dict[str, Any] = {}
    reps: dict[str, dict[str, np.ndarray]] = {}
    for name, st in stores.items():
        p1, _ = benchmark.prepare_p1(tables["P1"], st, index)
        p2, _ = benchmark.prepare_p2(tables["P2"], st, index)
        a, a_reps = common.rate(p1[level], fmr, weights)
        b, b_reps = common.rate(p2[level], fmr, weights)
        _, crops = benchmark.parse_pipeline(name)
        pipelines[name] = {
            "P1_fnmr": common.estimate(a, a_reps),
            "P2_fnmr": common.estimate(b, b_reps),
            "P1_eer": round(p1[level].summary(())["eer"], 6),
            "cost": cost(detections, image_ids, st, crops),
        }
        reps[name] = {"P1": a_reps, "P2": b_reps, "P1_point": a, "P2_point": b}

    front = pareto(
        {n: (p["cost"]["total_ms"], p["P1_fnmr"]["value"]) for n, p in pipelines.items()}
    )
    for name, on_front in front.items():
        pipelines[name]["pareto_optimal"] = on_front

    def gap(a: str, b: str) -> dict[str, Any]:
        out: dict[str, Any] = {"a": a, "b": b}
        for proto in ("P1", "P2"):
            pa_, pb_ = reps[a][f"{proto}_point"], reps[b][f"{proto}_point"]
            d = bootstrap.paired_difference(reps[a][proto], reps[b][proto])
            out[f"{proto}_difference"] = {
                "value": None if pa_ is None or pb_ is None else round(pa_ - pb_, 6),
                "ci95": d["ci95"],
                "excludes_zero": d["excludes_zero"],
            }
        g_reps = (reps[a]["P1"] - reps[b]["P1"]) - (reps[a]["P2"] - reps[b]["P2"])
        p1d, p2d = out["P1_difference"]["value"], out["P2_difference"]["value"]
        out["gap_of_gaps"] = common.estimate(
            None if p1d is None or p2d is None else p1d - p2d, g_reps
        )
        return out

    comparisons = [
        {**gap(a, b), "question": q}
        for a, b, q in benchmark.DEFAULT_COMPARISONS
        if a in reps and b in reps
    ]
    permissive, research = cfg["permissive"], cfg["research_only"]
    hypothesis: dict[str, Any] = {"permissive": permissive, "research_only": research}
    if permissive in reps and research in reps:
        g = gap(permissive, research)
        h2a = common.estimate(
            g["P1_difference"]["value"], reps[permissive]["P1"] - reps[research]["P1"]
        )
        h2b = g["gap_of_gaps"]
        va = common.interval_verdict(h2a, supported_low=1e-12, not_high=0.0)
        vb = common.interval_verdict(h2b, supported_low=1e-12, not_high=0.0)
        hypothesis.update(
            {
                "H2a_P1_gap": {**h2a, "verdict": va},
                "H2b_gap_of_gaps": {**h2b, "verdict": vb},
                "verdict": common.SUPPORTED
                if va == vb == common.SUPPORTED
                else common.NOT_SUPPORTED
                if common.NOT_SUPPORTED in (va, vb)
                else common.INCONCLUSIVE,
            }
        )
    else:
        hypothesis["verdict"] = common.INCONCLUSIVE
    return {
        "identities": common.people(len(pids)),
        "level": level,
        "pipelines": pipelines,
        "comparisons": comparisons,
        "hypothesis": hypothesis,
    }


def read_detections(private_root: Path) -> pa.Table | None:
    path = private_root / alignment.DETECTIONS_FILE
    if not path.is_file():
        return None
    return pq.read_table(
        path,
        columns=["image_id", "role", "crop_scrfd", "crop_yunet", "ms_scrfd", "ms_yunet"],
    )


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
    cfg = plan["rq2"]
    split = split or plan["split"]
    lists = list(lists or plan["lists"]["report"])
    replicates = replicates if replicates is not None else plan["bootstrap"]["replicates"]
    seed = seed if seed is not None else plan["bootstrap"]["seed"]
    if require_final:
        common.require_phase6_final(private_root)
    stores = common.open_stores(private_root, cfg["pipelines"])
    detections = read_detections(private_root)

    results, hashes = {}, {}
    for variant in lists:
        tables, meta = common.load_list(private_root, split, variant, require_final=require_final)
        hashes[variant] = {"protocols": meta.get("hashes"), "exclusions": meta.get("exclusions")}
        results[variant] = evaluate(
            tables, stores, plan, replicates=replicates, seed=seed, detections=detections
        )
        if progress:
            progress(f"rq2 {variant}: done")
    by_list = {v: r["hypothesis"]["verdict"] for v, r in results.items()}
    metrics = {
        **common.run_header(plan, "rq2", split, lists, replicates=replicates, seed=seed),
        "question": cfg["question"],
        "hypothesis": cfg["hypothesis"],
        "inputs": hashes,
        "results": results,
        "verdict": {"by_list": by_list, **common.combine(by_list, plan["lists"]["decide"])},
        "caveat": "clean lists built by ArcFace can flatter ArcFace; clean-sface lists can "
        "flatter SFace; a verdict needs both",
    }
    name = common.write_run(private_root, "rq2", split, metrics, render(metrics))
    return name, metrics


def _ms(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1f}"


def render(m: dict[str, Any]) -> str:
    lines = [
        f"# RQ2 — models, licence and detector ({m['split']})",
        "",
        f"**Question.** {m['question']}",
        "",
        f"**Hypothesis (frozen).** {m['hypothesis']}",
        "",
        f"**Verdict: {m['verdict']['verdict']}** — {m['verdict']['reason']}.",
        "",
        f"Caveat: {m['caveat']}.",
        "",
    ]
    for variant, res in m["results"].items():
        lines += [f"## List: {variant} ({res['identities']} identities, {res['level']})", ""]
        rows = []
        for name, p in res["pipelines"].items():
            c = p["cost"]
            found = c["face_found"] or {}
            rows.append(
                [
                    name,
                    common.pct(p["P1_fnmr"]),
                    common.pct(p["P2_fnmr"]),
                    _ms(c["detector_ms"]),
                    _ms(c["recogniser_ms"]),
                    _ms(c["total_ms"]),
                    common.pct({"value": found.get("registration")}, 1),
                    {True: "yes", False: "no", None: "n/a"}[p["pareto_optimal"]],
                ]
            )
        lines += [
            common.table(
                [
                    "pipeline",
                    "P1 FNMR",
                    "P2 FNMR",
                    "detector ms",
                    "recogniser ms",
                    "total ms",
                    "registration face found",
                    "Pareto",
                ],
                rows,
            ),
            "",
        ]
        h = res["hypothesis"]
        if "H2a_P1_gap" in h:
            lines += [
                f"H2a (P1 gap, {h['permissive']} − {h['research_only']}): "
                f"{common.pct(h['H2a_P1_gap'])} → {h['H2a_P1_gap']['verdict']}. "
                f"H2b (gap of gaps, P1 − P2): {common.pct(h['H2b_gap_of_gaps'])} → "
                f"{h['H2b_gap_of_gaps']['verdict']}. **{h['verdict']}**.",
                "",
            ]
        rows = [
            [
                c["question"],
                common.pct(c["P1_difference"]),
                common.pct(c["P2_difference"]),
                common.pct(c["gap_of_gaps"]),
            ]
            for c in res["comparisons"]
        ]
        lines += [
            common.table(["comparison (a − b)", "P1", "P2", "gap of gaps"], rows),
            "",
        ]
    return "\n".join(lines)
