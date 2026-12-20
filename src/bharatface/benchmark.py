"""The pretrained benchmark: every pipeline, protocols P1-P3, with intervals.

For one split (``val`` in phase 4; ``test`` is refused) and each pipeline
(model + crop source), this module:

1. reads the frozen protocol lists and re-checks their hashes;
2. looks up each listed image's embedding; an image without one is a
   **failure to acquire** (FTA) for this pipeline, and an identity none of
   whose registration photos has one is a **failure to enrol** (FTE);
3. scores the comparisons as dot products of unit vectors (cosine similarity);
4. reports every rate twice where it matters:

   * **comparison level**: only comparisons that could be made (the usual
     FNMR of a recogniser);
   * **end to end**: every attempt the protocol defines, with FTA and FTE
     counted as misses (what an attendance system actually experiences, and
     the fair way to compare detectors, since a detector that finds more faces
     also has to match more hard ones);

5. puts a 95 % identity-bootstrap interval on each rate, using the **same**
   replicates for every pipeline, so pipelines can be compared pairwise.

Output: ``runs/<run>/metrics.json`` and a readable ``report.md`` in the private
folder, both **aggregates only** and both passing the export gate: counts of
people below 10 are written as ``"<10"``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from .errors import BharatFaceError
from .metrics import bootstrap
from .metrics import identification as ident
from .metrics.verification import DEFAULT_TARGETS, VerificationData
from .noise import clean
from .protocols import build as protocols
from .store import embeddings as store
from .vision.embed import RECOGNIZERS

RUNS_DIR = "runs"
DEFAULT_PIPELINES = ("arcface_r50@scrfd", "sface@scrfd", "sface@yunet")
# (pipeline A, pipeline B, question) - each compared on the same replicates
DEFAULT_COMPARISONS = (
    ("arcface_r50@scrfd", "sface@scrfd", "licence cost: research-only vs permissive model"),
    ("sface@yunet", "sface@scrfd", "detector choice: YuNet vs SCRFD crops, same model"),
    ("arcface_r50@scrfd", "sface@yunet", "full pipelines: buffalo_l vs permissive YuNet + SFace"),
)
COMPARED_METRICS = (
    ("P1", "end_to_end", "fnmr@fmr=0.001"),
    ("P1", "end_to_end", "eer"),
    ("P2", "end_to_end", "fnmr@fmr=0.001"),
    ("P3", "closed_set", "rank1"),
    ("P3", "open_set", "fnir@fpir=0.01"),
)
SMALL_GROUP = 10


class BenchmarkError(BharatFaceError):
    pass


def people(n: int) -> int | str:
    """Identity counts below 10 are suppressed (export-gate rule)."""
    return n if n == 0 or n >= SMALL_GROUP else f"<{SMALL_GROUP}"


def parse_pipeline(name: str) -> tuple[str, str]:
    model, _, crops = name.partition("@")
    if model not in RECOGNIZERS or crops not in ("scrfd", "yunet"):
        raise BenchmarkError(f"unknown pipeline '{name}' (expected <model>@<scrfd|yunet>)")
    return model, crops


# --------------------------------------------------------------------- inputs


def _vectors(st: store.Store, image_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Vectors for ``image_ids`` in that order (zero rows where missing) and a found-mask."""
    pos = st.positions()
    found = np.array([i in pos for i in image_ids], dtype=bool)
    out = np.zeros((len(image_ids), st.vectors.shape[1]), np.float32)
    if found.any():
        rows = np.array([pos[i] for i, f in zip(image_ids, found, strict=True) if f])
        out[found] = np.asarray(st.vectors[rows], dtype=np.float32)
    return out, found


def _templates(scores: np.ndarray, ref_group: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-identity maximum over reference columns. Returns (scores, identity per column)."""
    order = np.argsort(ref_group, kind="stable")
    groups = ref_group[order]
    starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
    return np.maximum.reduceat(scores[:, order], starts, axis=1), groups[starts]


@dataclass
class Prepared:
    """Everything one pipeline contributes to the bootstrap."""

    data: dict[str, VerificationData]  # e.g. "P1/comparison", "P1/end_to_end", "P3/open_set"
    identification: ident.IdentificationData | None
    facts: dict[str, Any]


# --------------------------------------------------------------------- protocols


def prepare_p1(table: pa.Table, st: store.Store, index: dict[str, int]) -> tuple[dict, dict]:
    rows = table.to_pylist()
    probes = [r for r in rows if r["side"] == "probe"]
    refs = [r for r in rows if r["side"] == "reference"]
    p_vec, p_found = _vectors(st, [r["image_id"] for r in probes])
    r_vec, r_found = _vectors(st, [r["image_id"] for r in refs])
    p_group = np.array([index[r["pid"]] for r in probes], np.int64)
    r_group = np.array([index[r["pid"]] for r in refs], np.int64)
    with_reference = set(r_group.tolist())
    if not r_found.any() or not p_found.any():
        raise BenchmarkError("P1 has no acquired probes or references for this pipeline")

    scores, columns = _templates(p_vec[p_found] @ r_vec[r_found].T, r_group[r_found])
    enrolled = {int(g): c for c, g in enumerate(columns)}
    acq_group = p_group[p_found]

    own = np.array([enrolled.get(int(g), -1) for g in acq_group])
    has_own = own >= 0
    genuine = scores[np.flatnonzero(has_own), own[has_own]]
    not_own = np.ones_like(scores, dtype=bool)
    not_own[np.flatnonzero(has_own), own[has_own]] = False
    impostor = scores[not_own]
    imp_a = np.broadcast_to(acq_group[:, None], scores.shape)[not_own]
    imp_b = np.broadcast_to(columns[None, :], scores.shape)[not_own]

    # end to end: every probe of an identity that has a registration photo at all
    attempt = np.array([g in with_reference for g in p_group.tolist()])
    e2e = np.full(len(probes), ident.MISS_SCORE, np.float32)
    acquired_idx = np.flatnonzero(p_found)
    e2e[acquired_idx[has_own]] = genuine
    n = len(index)
    data = {
        "comparison": VerificationData(genuine, acq_group[has_own], impostor, [imp_a, imp_b], n),
        "end_to_end": VerificationData(e2e[attempt], p_group[attempt], impostor, [imp_a, imp_b], n),
    }
    facts = {
        "probes": len(probes),
        "probes_acquired": int(p_found.sum()),
        "references": len(refs),
        "references_acquired": int(r_found.sum()),
        "identities_with_reference": people(len(with_reference)),
        "identities_enrolled": people(len(enrolled)),
        "identities_not_enrolled": people(len(with_reference) - len(enrolled)),
        "failure_to_acquire_rate_punch": round(1 - float(p_found.mean()), 5),
        "failure_to_enrol_rate": round(1 - len(enrolled) / len(with_reference), 5)
        if with_reference
        else None,
        "genuine_comparisons": int(len(genuine)),
        "impostor_comparisons": int(len(impostor)),
        "end_to_end_genuine_attempts": int(attempt.sum()),
    }
    return data, facts


def prepare_p2(table: pa.Table, st: store.Store, index: dict[str, int]) -> tuple[dict, dict]:
    rows = [r for r in table.to_pylist() if r["day"] is not None]
    vec, found = _vectors(st, [r["image_id"] for r in rows])
    group = np.array([index[r["pid"]] for r in rows], np.int64)
    day = np.array([r["day"] for r in rows], np.int64)
    # One similarity matrix (n x n float32: about 64 MB for 4,000 photos), read
    # through index pairs. Gathering vector pairs instead would need n^2/2 x dim
    # floats (gigabytes); a matrix product is also far faster.
    sim = vec @ vec.T
    i, j = np.triu_indices(len(rows), k=1)
    same = group[i] == group[j]
    same_day_excluded = int((same & (day[i] == day[j])).sum())
    genuine_pair = same & (day[i] != day[j])
    impostor_pair = ~same & found[i] & found[j]

    gi, gj = i[genuine_pair], j[genuine_pair]
    gen_scores = sim[gi, gj]
    gen_ok = found[gi] & found[gj]
    ii, ij = i[impostor_pair], j[impostor_pair]
    imp_scores = sim[ii, ij]
    del i, j, same, genuine_pair, impostor_pair, sim
    n = len(index)
    e2e = np.where(gen_ok, gen_scores, ident.MISS_SCORE).astype(np.float32)
    data = {
        "comparison": VerificationData(
            gen_scores[gen_ok], group[gi][gen_ok], imp_scores, [group[ii], group[ij]], n
        ),
        "end_to_end": VerificationData(e2e, group[gi], imp_scores, [group[ii], group[ij]], n),
    }
    facts = {
        "probes": len(rows),
        "probes_acquired": int(found.sum()),
        "identities_with_genuine_pairs": people(len(set(group[gi].tolist()))),
        "genuine_comparisons": int(gen_ok.sum()),
        "impostor_comparisons": int(len(imp_scores)),
        "end_to_end_genuine_attempts": int(len(e2e)),
        "same_day_pairs_excluded": same_day_excluded,
    }
    return data, facts


def prepare_p3(
    table: pa.Table, st: store.Store, index: dict[str, int]
) -> tuple[ident.IdentificationData, dict]:
    rows = table.to_pylist()
    gallery = [r for r in rows if r["side"] == "gallery"]
    probes = [r for r in rows if r["side"] == "probe"]
    g_vec, g_found = _vectors(st, [r["image_id"] for r in gallery])
    p_vec, p_found = _vectors(st, [r["image_id"] for r in probes])
    g_group = np.array([index[r["pid"]] for r in gallery], np.int64)
    if not g_found.any():
        raise BenchmarkError("P3 gallery is empty for this pipeline")

    mated = np.array([r["mated"] for r in probes], dtype=bool)
    keep = p_found | mated  # an unacquired non-mated search cannot raise a false alarm
    p_group = np.array([index[r["pid"]] for r in probes], np.int64)
    scores, columns = _templates(p_vec[keep] @ g_vec[g_found].T, g_group[g_found])
    column_of = {int(g): c for c, g in enumerate(columns)}
    mate = np.full(int(keep.sum()), ident.NON_MATED, np.int64)
    for k, (is_mated, acquired, g) in enumerate(
        zip(mated[keep], p_found[keep], p_group[keep], strict=True)
    ):
        if is_mated:
            mate[k] = column_of.get(int(g), ident.NOT_ENROLLED) if acquired else ident.NOT_ENROLLED
    data = ident.from_scores(scores, mate, p_group[keep], len(index))
    facts = {
        "gallery_identities": people(len(columns)),
        "gallery_images_acquired": int(g_found.sum()),
        "mated_searches": int(mated.sum()),
        "non_mated_searches": int((~mated & p_found).sum()),
        "mated_searches_without_enrolled_mate": int((mate == ident.NOT_ENROLLED).sum()),
    }
    return data, facts


# --------------------------------------------------------------------- the run


def _p3_point(data: ident.IdentificationData, w: np.ndarray | None) -> dict[str, float | None]:
    out: dict[str, float | None] = dict(data.rank_rates((1, 5), w))
    return out


def _open_point(vd: VerificationData, w: np.ndarray | None) -> dict[str, float | None]:
    curve = vd.curve(w)
    out: dict[str, float | None] = {}
    for target in ident.FPIR_TARGETS:
        out[f"fnir@fpir={target:g}"] = curve.at_fmr(target)[0] if vd.estimable(target) else None
    return out


def evaluate(
    tables: dict[str, pa.Table],
    stores: dict[str, store.Store],
    *,
    replicates: int,
    seed: int,
    targets: Sequence[float] = DEFAULT_TARGETS,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Score every pipeline; return the metrics dictionary (no file I/O)."""
    pids = sorted(
        set(tables["P1"].column("pid").to_pylist()) | set(tables["P2"].column("pid").to_pylist())
    )
    index = {pid: k for k, pid in enumerate(pids)}
    weights = (
        bootstrap.draws(len(pids), replicates, seed) if replicates else np.zeros((0, len(pids)))
    )

    results: dict[str, Any] = {}
    replicated: dict[str, dict[str, np.ndarray]] = {}
    for name, st in stores.items():
        t0 = time.perf_counter()
        p1, p1_facts = prepare_p1(tables["P1"], st, index)
        p2, p2_facts = prepare_p2(tables["P2"], st, index)
        p3, p3_facts = prepare_p3(tables["P3"], st, index)
        open_vd = p3.open_set()
        sections: dict[str, Any] = {
            "P1": {"facts": p1_facts},
            "P2": {"facts": p2_facts},
            "P3": {"facts": p3_facts},
        }
        reps: dict[str, np.ndarray] = {}

        for proto, block in (("P1", p1), ("P2", p2)):
            for level, vd in block.items():
                point = vd.summary(targets)
                rep = bootstrap.replicate(lambda w, vd=vd: vd.summary(targets, w), weights)
                for metric, values in rep.items():
                    reps[f"{proto}/{level}/{metric}"] = values
                sections[proto][level] = {
                    "metrics": bootstrap.with_intervals(point, rep),
                    "genuine_mean_similarity": round(vd.genuine_mean, 4),
                    "impostor_mean_similarity": round(vd.impostor_mean, 4),
                    "threshold_at_fmr=0.001": round(vd.curve().at_fmr(1e-3)[1], 5)
                    if vd.estimable(1e-3)
                    else None,
                }
            sections[proto]["det_curve_end_to_end"] = block["end_to_end"].det_points()

        closed_point = _p3_point(p3, None)
        closed_rep = bootstrap.replicate(lambda w, d=p3: _p3_point(d, w), weights)
        open_point = _open_point(open_vd, None)
        open_rep = bootstrap.replicate(lambda w, d=open_vd: _open_point(d, w), weights)
        sections["P3"]["closed_set"] = {
            "metrics": bootstrap.with_intervals(closed_point, closed_rep)
        }
        sections["P3"]["open_set"] = {"metrics": bootstrap.with_intervals(open_point, open_rep)}
        for metric, values in closed_rep.items():
            reps[f"P3/closed_set/{metric}"] = values
        for metric, values in open_rep.items():
            reps[f"P3/open_set/{metric}"] = values

        model, crops = parse_pipeline(name)
        results[name] = {
            "model": model,
            "crops": crops,
            "licence_class": RECOGNIZERS[model].licence_class,
            "embedding_dim": RECOGNIZERS[model].dim,
            "model_sha256": st.meta.get("model_sha256"),
            "embed_ms_per_image": (st.meta.get("timing_ms_per_image") or {}).get("ms_embed"),
            **sections,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        replicated[name] = reps
        if progress:
            progress(f"{name}: done in {results[name]['seconds']} s")

    comparisons = []
    for a, b, question in DEFAULT_COMPARISONS:
        if a not in replicated or b not in replicated:
            continue
        entry: dict[str, Any] = {"a": a, "b": b, "question": question, "differences": {}}
        for proto, level, metric in COMPARED_METRICS:
            k = f"{proto}/{level}/{metric}"
            if k in replicated[a] and k in replicated[b] and replicates:
                va = results[a][proto][level]["metrics"][metric]["value"]
                vb = results[b][proto][level]["metrics"][metric]["value"]
                diff = bootstrap.paired_difference(replicated[a][k], replicated[b][k])
                entry["differences"][k] = {
                    "a_minus_b": None if va is None or vb is None else va - vb,
                    **diff,
                }
        comparisons.append(entry)

    return {
        "identities_evaluated": people(len(pids)),
        "pipelines": results,
        "comparisons": comparisons,
    }


def run(
    private_root: Path,
    split: str,
    pipelines: Sequence[str] = DEFAULT_PIPELINES,
    *,
    replicates: int = bootstrap.DEFAULT_REPLICATES,
    seed: int = bootstrap.DEFAULT_SEED,
    variant: str = "raw",
    progress: Callable[[str], None] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Evaluate and write ``runs/<run>/metrics.json`` + ``report.md``. Returns (run, metrics)."""
    protocols.check_split(split)
    tables, proto_meta = protocols.load(private_root, split, variant)
    if variant != "raw":
        _, current = clean.read_exclusions(private_root, clean.EXCLUSION_DIRS[variant])
        used = proto_meta.get("exclusions") or {}
        if used.get("sha256") != current.get("exclusions_sha256"):
            raise BenchmarkError(
                f"the {variant} lists were built from an older exclusion list; rebuild them"
            )
    stores = {}
    for name in pipelines:
        model, crops = parse_pipeline(name)
        stores[name] = store.open_store(store.store_dir(private_root, model, crops))

    started = datetime.now(tz=UTC)
    body = evaluate(tables, stores, replicates=replicates, seed=seed, progress=progress)
    label = split if variant == "raw" else f"{split}-{variant}"
    run_name = f"benchmark-{label}-{started.strftime('%Y-%m-%dT%H-%M-%S')}"
    metrics = {
        "run": run_name,
        "split": split,
        "lists": variant,
        "exclusions": proto_meta.get("exclusions"),
        "created": started.isoformat(timespec="seconds"),
        "protocol_rules": proto_meta.get("rules"),
        "protocol_hashes": proto_meta.get("hashes"),
        "bootstrap": {"unit": "identity", "replicates": replicates, "seed": seed, "level": 0.95},
        "conventions": {
            "score": "cosine similarity of unit embeddings; match when score >= threshold",
            "fnmr_at_fmr": "most permissive threshold with FMR <= target; ties never split",
            "estimable": "rate reported only if target x impostor comparisons >= 10",
            "end_to_end": "failures to acquire and to enrol counted as misses",
            "p1_template": "maximum score over the identity's registration photos",
            "rank": "pessimistic: ties ranked ahead of the mate",
        },
        **body,
    }
    directory = private_root / RUNS_DIR / run_name
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=False))
    (directory / "report.md").write_text(render_report(metrics))
    for f in directory.iterdir():
        f.chmod(0o600)
    return run_name, metrics


# --------------------------------------------------------------------- report


def _pct(entry: dict[str, Any] | None) -> str:
    if not entry or entry.get("value") is None:
        return "not estimable"
    ci = entry.get("ci95") or {}
    v = 100 * entry["value"]
    if ci.get("low") is None:
        return f"{v:.2f} %"
    return f"{v:.2f} % ({100 * ci['low']:.2f}–{100 * ci['high']:.2f})"


def headline(metrics: dict[str, Any]) -> dict[str, Any]:
    """The few numbers the CLI prints."""
    out = {}
    for name, p in metrics["pipelines"].items():
        m1 = p["P1"]["end_to_end"]["metrics"]
        out[name] = {
            "P1_e2e_fnmr@fmr=0.001": m1["fnmr@fmr=0.001"]["value"],
            "P1_e2e_eer": m1["eer"]["value"],
            "P2_e2e_fnmr@fmr=0.001": p["P2"]["end_to_end"]["metrics"]["fnmr@fmr=0.001"]["value"],
            "P3_rank1": p["P3"]["closed_set"]["metrics"]["rank1"]["value"],
            "P3_fnir@fpir=0.01": p["P3"]["open_set"]["metrics"]["fnir@fpir=0.01"]["value"],
        }
    return out


ACQ_HEADER = [
    "Pipeline",
    "P1 punch FTA",
    "FTE",
    "Enrolled identities",
    "P1 genuine / impostor",
    "P2 genuine / impostor",
    "Embed ms/image",
]


def _row(cells: Sequence[Any]) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _rule(n: int) -> str:
    return "|" + "---|" * n


def render_report(metrics: dict[str, Any]) -> str:
    lines = [
        f"# Pretrained benchmark — split `{metrics['split']}`, {metrics.get('lists', 'raw')} lists",
        "",
        f"Run `{metrics['run']}` · identities evaluated: {metrics['identities_evaluated']} · "
        f"bootstrap: {metrics['bootstrap']['replicates']} identity replicates, seed "
        f"{metrics['bootstrap']['seed']}. Rates are percentages with 95 % intervals. "
        "Aggregates only.",
        "",
        "## Verification (end to end: failures to acquire or enrol count as misses)",
        "",
        _row(
            ["Pipeline", "Licence", "P1 FNMR @ FMR 1e-2", "P1 @ 1e-3", "P1 @ 1e-4"]
            + ["P1 EER", "P2 @ 1e-3", "P2 EER"]
        ),
        _rule(8),
    ]
    for name, p in metrics["pipelines"].items():
        m1, m2 = p["P1"]["end_to_end"]["metrics"], p["P2"]["end_to_end"]["metrics"]
        lines.append(
            _row(
                [name, p["licence_class"]]
                + [
                    _pct(m1[k])
                    for k in ("fnmr@fmr=0.01", "fnmr@fmr=0.001", "fnmr@fmr=0.0001", "eer")
                ]
                + [_pct(m2["fnmr@fmr=0.001"]), _pct(m2["eer"])]
            )
        )
    lines += [
        "",
        "## Verification (comparison level: only comparisons that could be made)",
        "",
        _row(
            ["Pipeline", "P1 @ 1e-3", "P1 EER", "P2 @ 1e-3", "P2 EER"]
            + ["P1 genuine / impostor mean similarity"]
        ),
        _rule(6),
    ]
    for name, p in metrics["pipelines"].items():
        c1, c2 = p["P1"]["comparison"], p["P2"]["comparison"]
        lines.append(
            f"| {name} | {_pct(c1['metrics']['fnmr@fmr=0.001'])} | {_pct(c1['metrics']['eer'])} | "
            f"{_pct(c2['metrics']['fnmr@fmr=0.001'])} | {_pct(c2['metrics']['eer'])} | "
            f"{c1['genuine_mean_similarity']:.3f} / {c1['impostor_mean_similarity']:.3f} |"
        )
    lines += [
        "",
        "## Identification (P3)",
        "",
        "| Pipeline | Rank-1 | Rank-5 | FNIR @ FPIR 0.1 | FNIR @ FPIR 0.01 |",
        "|---|---|---|---|---|",
    ]
    for name, p in metrics["pipelines"].items():
        cs, os_ = p["P3"]["closed_set"]["metrics"], p["P3"]["open_set"]["metrics"]
        lines.append(
            f"| {name} | {_pct(cs['rank1'])} | {_pct(cs['rank5'])} | "
            f"{_pct(os_['fnir@fpir=0.1'])} | {_pct(os_['fnir@fpir=0.01'])} |"
        )
    lines += ["", "## Acquisition and size", "", _row(ACQ_HEADER), _rule(len(ACQ_HEADER))]
    for name, p in metrics["pipelines"].items():
        f1, f2 = p["P1"]["facts"], p["P2"]["facts"]
        ms = (p.get("embed_ms_per_image") or {}).get("median")
        fte = f1["failure_to_enrol_rate"]
        lines.append(
            f"| {name} | {100 * f1['failure_to_acquire_rate_punch']:.2f} % | "
            f"{'—' if fte is None else f'{100 * fte:.2f} %'} | {f1['identities_enrolled']} | "
            f"{f1['genuine_comparisons']:,} / {f1['impostor_comparisons']:,} | "
            f"{f2['genuine_comparisons']:,} / {f2['impostor_comparisons']:,} | {ms} |"
        )
    lines += ["", "## Paired comparisons (same bootstrap replicates)", ""]
    for c in metrics["comparisons"]:
        header = ["Metric", "A − B", "95 % interval", "Excludes 0"]
        lines += [f"**{c['a']} − {c['b']}** — {c['question']}", "", _row(header), _rule(4)]
        for k, d in c["differences"].items():
            ci = d["ci95"]
            v = d["a_minus_b"]
            low = "—" if ci["low"] is None else f"{100 * ci['low']:+.2f}"
            high = "—" if ci["high"] is None else f"{100 * ci['high']:+.2f}"
            lines.append(
                f"| {k} | {'—' if v is None else f'{100 * v:+.2f} pp'} | {low} … {high} pp | "
                f"{'yes' if d['excludes_zero'] else 'no'} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"
