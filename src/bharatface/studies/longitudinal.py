"""RQ4: does a registration photo "age"? The P4 list and the ageing analysis.

Hypothesis (frozen): genuine similarity falls with elapsed time after
controlling for quality; a rolling template recovers most of the loss.

**P4** (``protocols/<split>[-<list>]/P4.parquet``): every P1 probe of an
identity with a registration photo, with ``elapsed_days`` = probe time minus
the identity's *earliest* registration photo time, its India-time calendar day
and its time bin. Probes taken before the registration are left out and
counted. Frozen with a content hash and the hash of the P1 list it came from;
a P4 list whose P1 list has changed is refused.

**H4a, the slope.** Genuine similarity (registration template score) regressed
on elapsed time in units of 100 days with **identity fixed effects**, i.e.
within each person: people who have worked longer are not compared with
newer people, only each person with themselves over time. The adjusted model
adds the probe's quality (head turn, roll, eye distance, detector score, face
size; phase-3 records). The bootstrap resamples identities: every quantity is
a sum of per-identity blocks, so a replicate is one weighted sum and one small
solve.

**Miss rate by time bin.** At the registration-only threshold for FMR = 0.001
over all P4 probes, fixed at its point value (an operator sets a threshold
once). A bin is reported only with at least 10 identities. **Loss** = miss rate
in the last reported bin minus the first.

**H4b, the rolling template.** Score = max(registration score, similarity to
each of the identity's K most recent punches from strictly *earlier* calendar
days). Impostor scores use the other person's template *as it stood on the
probe's day*, and the rolling threshold is set on those, so the comparison
with registration-only is at the same FMR. **Recovery** = (registration-only
miss rate in the last bin - rolling miss rate in the last bin) / loss; tested
only when the loss is real (interval above 0).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..metrics import bootstrap
from ..metrics.verification import VerificationData
from ..protocols import build as protocols
from ..store import embeddings as store
from ..vision import alignment
from . import common
from . import plan as study_plan

P4_FILE = "P4.parquet"
P4_META = "P4.meta.json"
P4_RULES = "p4/v1"
P4_SCHEMA = pa.schema(
    [
        ("image_id", pa.string()),
        ("pid", pa.string()),
        ("captured_ms", pa.int64()),
        ("day", pa.int32()),
        ("elapsed_days", pa.float64()),
        ("bin", pa.int32()),
    ]
)
QUALITY_COLUMNS = ["yaw_proxy", "roll_deg", "iod_px", "scrfd_score", "face_frac"]


def bin_labels(edges: Sequence[float]) -> list[str]:
    return [
        f"{int(lo)}-{int(hi)} d" if hi is not None else f"{int(lo)}+ d"
        for lo, hi in zip(edges, [*edges[1:], None], strict=True)
    ]


def bin_of(elapsed: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    return (np.searchsorted(np.asarray(edges, np.float64), elapsed, side="right") - 1).astype(
        np.int32
    )


# --------------------------------------------------------------------- the P4 list


def build_tables(p1: pa.Table, captured: dict[str, int | None], edges: Sequence[float]):
    rows = p1.select(["image_id", "pid", "side"]).to_pylist()
    registered: dict[str, int] = {}
    for r in rows:
        t = captured.get(r["image_id"])
        if r["side"] == "reference" and t is not None:
            registered[r["pid"]] = min(t, registered.get(r["pid"], t))
    out, before, no_time, no_reg = [], 0, 0, 0
    for r in rows:
        if r["side"] != "probe":
            continue
        t = captured.get(r["image_id"])
        if r["pid"] not in registered:
            no_reg += 1
            continue
        if t is None:
            no_time += 1
            continue
        elapsed = (t - registered[r["pid"]]) / protocols.DAY_MS
        if elapsed < 0:
            before += 1
            continue
        out.append(
            {
                "image_id": r["image_id"],
                "pid": r["pid"],
                "captured_ms": t,
                "day": protocols.ist_day(t),
                "elapsed_days": elapsed,
            }
        )
    elapsed = np.array([r["elapsed_days"] for r in out], np.float64)
    bins = bin_of(elapsed, edges) if len(out) else np.zeros(0, np.int32)
    for r, b in zip(out, bins.tolist(), strict=True):
        r["bin"] = b
    out.sort(key=lambda r: r["image_id"])
    facts = {
        "probes": len(out),
        "probes_before_registration": before,
        "probes_without_time": no_time,
        "probes_of_identities_without_registration": no_reg,
    }
    return pa.Table.from_pylist(out, schema=P4_SCHEMA), facts


def build_p4(
    private_root: Path,
    catalog: pa.Table,
    split: str,
    variant: str,
    *,
    require_final: bool = True,
) -> dict[str, Any]:
    """Write P4 next to the list's P1; refuse to replace a different raw P4."""
    plan = study_plan.load()
    if require_final:
        common.require_phase6_final(private_root)
    tables, meta = common.load_list(private_root, split, variant, require_final=require_final)
    captured = dict(
        zip(
            catalog.column("image_id").to_pylist(),
            catalog.column("captured_ms").to_pylist(),
            strict=True,
        )
    )
    edges = plan["rq4"]["bins_days"]
    table, facts = build_tables(tables["P1"], captured, edges)
    directory = protocols.split_dir(private_root, split, variant)
    p4_meta = {
        "rules": P4_RULES,
        "split": split,
        "variant": variant,
        "bins_days": edges,
        "sha256": protocols.content_hash(table),
        "source_P1_sha256": meta["hashes"]["P1"],
        "counts": {
            **facts,
            "identities": common.people(len(set(table.column("pid").to_pylist()))),
            "probes_by_bin": {
                label: int((table.column("bin").to_numpy() == k).sum())
                for k, label in enumerate(bin_labels(edges))
            },
        },
    }
    meta_file = directory / P4_META
    if meta_file.is_file():
        previous = json.loads(meta_file.read_text())
        if previous.get("sha256") == p4_meta["sha256"]:
            return {**previous, "unchanged": True}
        if variant == "raw":
            raise common.StudyError(
                "a different frozen P4 list exists for the raw lists; remove it deliberately"
            )
    target = directory / P4_FILE
    tmp = target.with_name(P4_FILE + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(target)
    target.chmod(0o600)
    tmp = meta_file.with_name(P4_META + ".tmp")
    tmp.write_text(json.dumps(p4_meta, indent=2, sort_keys=True))
    tmp.replace(meta_file)
    meta_file.chmod(0o600)
    return {**p4_meta, "unchanged": False}


def load_p4(
    private_root: Path, split: str, variant: str, p1_sha256: str
) -> tuple[pa.Table, dict[str, Any]]:
    directory = protocols.split_dir(private_root, split, variant)
    meta_file = directory / P4_META
    if not meta_file.is_file():
        raise common.StudyError(f"no P4 list for {split}/{variant}; run 'study p4' first")
    meta = json.loads(meta_file.read_text())
    table = pq.read_table(directory / P4_FILE)
    if protocols.content_hash(table) != meta["sha256"]:
        raise common.StudyError("P4 no longer matches its frozen hash; rebuild it")
    if meta["source_P1_sha256"] != p1_sha256:
        raise common.StudyError("P4 was built from a different P1 list; rebuild it")
    return table, meta


# --------------------------------------------------------------------- fixed-effects slopes


class FixedEffects:
    """Weighted within-identity least squares, fast under identity reweighting.

    Rows are demeaned within each identity (the identity's own weight is the
    same for all its rows, so weighting does not change the means). The normal
    equations are then sums of per-identity blocks: XtX_g and Xty_g. A
    replicate's estimate is solve(sum_g w_g XtX_g, sum_g w_g Xty_g).
    """

    def __init__(self, y: np.ndarray, x: np.ndarray, group: np.ndarray, n_groups: int):
        y = np.asarray(y, np.float64)
        x = np.asarray(x, np.float64).reshape(len(y), -1)
        k = x.shape[1]
        counts = np.bincount(group, minlength=n_groups).astype(np.float64)
        safe = np.maximum(counts, 1)
        y_mean = np.bincount(group, y, minlength=n_groups) / safe
        x_mean = np.stack(
            [np.bincount(group, x[:, j], minlength=n_groups) / safe for j in range(k)], axis=1
        )
        yd = y - y_mean[group]
        xd = x - x_mean[group]
        self.xtx = np.zeros((n_groups, k, k))
        self.xty = np.zeros((n_groups, k))
        np.add.at(self.xtx, group, xd[:, :, None] * xd[:, None, :])
        np.add.at(self.xty, group, xd * yd[:, None])
        self.rows = len(y)
        self.identities_with_variation = int((counts >= 2).sum())

    def coef(self, weights: np.ndarray | None = None) -> np.ndarray:
        w = np.ones(len(self.xtx)) if weights is None else np.asarray(weights, np.float64)
        a = np.einsum("g,gij->ij", w, self.xtx)
        b = w @ self.xty
        if np.linalg.cond(a) > 1e12:
            raise ValueError("singular design in this replicate")
        return np.linalg.solve(a, b)


def quality_matrix(detections: pa.Table | None, image_ids: Sequence[str]) -> np.ndarray:
    """Covariates per image, NaN where unknown: |yaw|, |roll|, log eye distance, score, size."""
    out = np.full((len(image_ids), len(QUALITY_COLUMNS)), np.nan)
    if detections is None:
        return out
    pos = {i: k for k, i in enumerate(image_ids)}
    cols = detections.select(["image_id", *QUALITY_COLUMNS]).to_pylist()
    for r in cols:
        k = pos.get(r["image_id"])
        if k is None:
            continue
        vals = [r[c] for c in QUALITY_COLUMNS]
        if any(v is None for v in vals):
            continue
        yaw, roll, iod, score, frac = (float(v) for v in vals)
        out[k] = [abs(yaw), abs(roll), np.log(iod) if iod > 0 else np.nan, score, frac]
    return out


# --------------------------------------------------------------------- scores


def _rolling_scores(
    probes: np.ndarray,
    probe_day: np.ndarray,
    pool: dict[int, tuple[np.ndarray, np.ndarray]],
    columns: np.ndarray,
    k: int,
) -> np.ndarray:
    """probes x identities: max similarity to each identity's K latest earlier-day punches."""
    out = np.full((len(probes), len(columns)), -np.inf, np.float32)
    for c, g in enumerate(columns.tolist()):
        if g not in pool:
            continue
        vecs, days = pool[g]
        sim = probes @ vecs.T  # punches sorted by time
        upto = np.searchsorted(days, probe_day, side="left")  # punches strictly earlier
        window = np.full((len(probes), len(days) + 1), -np.inf, np.float32)
        for end in range(1, len(days) + 1):
            window[:, end] = sim[:, max(0, end - k) : end].max(axis=1)
        out[:, c] = window[np.arange(len(probes)), upto]
    return out


def _split_scores(matrix: np.ndarray, own: np.ndarray, probe_group: np.ndarray, columns):
    genuine = matrix[np.arange(len(own)), own]
    mask = np.ones_like(matrix, dtype=bool)
    mask[np.arange(len(own)), own] = False
    impostor = matrix[mask]
    imp_a = np.broadcast_to(probe_group[:, None], matrix.shape)[mask]
    imp_b = np.broadcast_to(columns[None, :], matrix.shape)[mask]
    return genuine, impostor, [imp_a, imp_b]


# --------------------------------------------------------------------- the analysis


def evaluate(
    tables: dict[str, pa.Table],
    p4: pa.Table,
    st: store.Store,
    plan: dict[str, Any],
    *,
    replicates: int,
    seed: int,
    detections: pa.Table | None,
    captured: dict[str, int | None],
) -> dict[str, Any]:
    cfg = plan["rq4"]
    fmr = plan["operating_point_fmr"]
    edges = cfg["bins_days"]
    labels = bin_labels(edges)
    min_ids = cfg["min_identities_per_bin"]

    p1 = tables["P1"].select(["image_id", "pid", "side"]).to_pylist()
    pids = sorted({r["pid"] for r in p1})
    index = {pid: k for k, pid in enumerate(pids)}
    weights = bootstrap.draws(len(pids), replicates, seed)

    refs = [r for r in p1 if r["side"] == "reference"]
    r_vec, r_found = st.lookup([r["image_id"] for r in refs])
    r_group = np.array([index[r["pid"]] for r, f in zip(refs, r_found, strict=True) if f], np.int64)
    columns = np.unique(r_group)
    col_of = {int(g): c for c, g in enumerate(columns)}

    rows = [r for r in p4.to_pylist() if index[r["pid"]] in col_of]
    p_vec, p_found = st.lookup([r["image_id"] for r in rows])
    rows = [r for r, f in zip(rows, p_found, strict=True) if f]
    if not rows:
        raise common.StudyError("RQ4: no acquired P4 probes of enrolled identities")
    group = np.array([index[r["pid"]] for r in rows], np.int64)
    day = np.array([r["day"] for r in rows], np.int64)
    elapsed = np.array([r["elapsed_days"] for r in rows], np.float64)
    bins = np.array([r["bin"] for r in rows], np.int64)
    own = np.array([col_of[int(g)] for g in group], np.int64)

    # registration-only template: max over the identity's registration photos
    order = np.argsort(r_group, kind="stable")
    starts = np.flatnonzero(np.r_[True, r_group[order][1:] != r_group[order][:-1]])
    reg_scores = np.maximum.reduceat(p_vec @ r_vec[order].T, starts, axis=1)

    # each identity's pool of punches (every acquired P1 probe of it), by time
    probes_all = [r for r in p1 if r["side"] == "probe" and index[r["pid"]] in col_of]
    a_vec, a_found = st.lookup([r["image_id"] for r in probes_all])
    probes_all = [r for r, f in zip(probes_all, a_found, strict=True) if f]
    pool: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    by_group: dict[int, list[int]] = {}
    for k, r in enumerate(probes_all):
        if captured.get(r["image_id"]) is not None:
            by_group.setdefault(index[r["pid"]], []).append(k)
    for g, ks in by_group.items():
        ks.sort(key=lambda k: (captured[probes_all[k]["image_id"]], probes_all[k]["image_id"]))
        days = np.array([protocols.ist_day(captured[probes_all[k]["image_id"]]) for k in ks])
        pool[g] = (a_vec[ks], days)
    roll_scores = np.maximum(
        reg_scores, _rolling_scores(p_vec, day, pool, columns, cfg["rolling_k"])
    )

    n = len(pids)
    gen_reg, imp_reg, imp_groups = _split_scores(reg_scores, own, group, columns)
    gen_roll, imp_roll, _ = _split_scores(roll_scores, own, group, columns)
    vd_reg = VerificationData(gen_reg, group, imp_reg, imp_groups, n)
    vd_roll = VerificationData(gen_roll, group, imp_roll, imp_groups, n)
    if not vd_reg.estimable(fmr):
        raise common.StudyError("RQ4: too few impostor comparisons for FMR 0.001")
    t_reg = vd_reg.curve().at_fmr(fmr)[1]
    t_roll = vd_roll.curve().at_fmr(fmr)[1]
    miss_reg = (gen_reg < t_reg).astype(np.float64)
    miss_roll = (gen_roll < t_roll).astype(np.float64)

    # bins with enough people; loss uses the first and the last of them
    ids_per_bin = [len(set(group[bins == b].tolist())) for b in range(len(labels))]
    reported = [b for b in range(len(labels)) if ids_per_bin[b] >= min_ids]
    first, last = (
        (reported[0], reported[-1]) if len(reported) >= 2 and reported[0] == 0 else (None, None)
    )

    quality = quality_matrix(detections, [r["image_id"] for r in rows])
    complete = np.isfinite(quality).all(axis=1)
    x_time = elapsed / 100.0
    fe_unadj = FixedEffects(gen_reg, x_time, group, n)
    fe_adj = (
        FixedEffects(
            gen_reg[complete],
            np.column_stack([x_time[complete], quality[complete]]),
            group[complete],
            n,
        )
        if complete.sum() > quality.shape[1] + 1
        else None
    )

    def bin_rate(miss: np.ndarray, b: int, w: np.ndarray | None) -> float | None:
        sel = bins == b
        wg = np.ones(len(miss)) if w is None else w[group]
        den = float(wg[sel].sum())
        return float((wg[sel] * miss[sel]).sum() / den) if den > 0 else None

    def stats(w: np.ndarray | None) -> dict[str, float | None]:
        out: dict[str, float | None] = {
            "slope_unadjusted": float(fe_unadj.coef(w)[0]),
            "slope_adjusted": float(fe_adj.coef(w)[0]) if fe_adj else None,
            "fnmr_registration": vd_reg.summary((fmr,), w)[common.fnmr_key(fmr)],
            "fnmr_rolling": vd_roll.summary((fmr,), w)[common.fnmr_key(fmr)],
        }
        for b in reported:
            out[f"bin{b}_registration"] = bin_rate(miss_reg, b, w)
            out[f"bin{b}_rolling"] = bin_rate(miss_roll, b, w)
        needed = (f"bin{last}_registration", f"bin{first}_registration", f"bin{last}_rolling")
        if first is not None and all(out[k] is not None for k in needed):
            loss = out[f"bin{last}_registration"] - out[f"bin{first}_registration"]
            gain = out[f"bin{last}_registration"] - out[f"bin{last}_rolling"]
            out["loss"] = loss
            out["recovery"] = gain / loss if loss > 0 else None
        return out

    point = stats(None)
    reps = bootstrap.replicate(stats, weights)

    def est(name: str, digits: int = 6) -> dict[str, Any]:
        return common.estimate(point.get(name), reps.get(name, np.full(replicates, np.nan)), digits)

    diff = bootstrap.paired_difference(reps["fnmr_registration"], reps["fnmr_rolling"])
    by_bin = []
    for b, label in enumerate(labels):
        entry: dict[str, Any] = {
            "bin": label,
            "probes": int((bins == b).sum()),
            "identities": common.people(ids_per_bin[b]),
        }
        if b in reported:
            entry["fnmr_registration"] = est(f"bin{b}_registration")
            entry["fnmr_rolling"] = est(f"bin{b}_rolling")
            entry["mean_genuine_similarity"] = round(float(gen_reg[bins == b].mean()), 4)
        else:
            entry["fnmr_registration"] = entry["fnmr_rolling"] = None
        by_bin.append(entry)

    slope_adj = est("slope_adjusted")
    h4a = common.interval_verdict(slope_adj, supported_high=0.0, not_low=-cfg["negligible_slope"])
    loss = est("loss") if first is not None else {"value": None, "ci95": None}
    loss_real = (loss.get("ci95") or {}).get("low") is not None and loss["ci95"]["low"] > 0
    recovery = est("recovery", 4) if first is not None else {"value": None, "ci95": None}
    if loss_real:
        h4b = common.interval_verdict(
            recovery,
            supported_low=cfg["recovery_threshold"],
            not_high=cfg["recovery_threshold"],
        )
    else:
        h4b = "not testable (no measurable loss)"
    overall = (
        common.SUPPORTED
        if h4a == common.SUPPORTED and h4b == common.SUPPORTED
        else common.NOT_SUPPORTED
        if h4a == common.NOT_SUPPORTED
        else common.INCONCLUSIVE
    )
    return {
        "identities": common.people(len(set(group.tolist()))),
        "probes": len(rows),
        "thresholds": {"registration": round(float(t_reg), 5), "rolling": round(float(t_roll), 5)},
        "slope_per_100_days": {
            "unadjusted": {**est("slope_unadjusted"), "rows": fe_unadj.rows},
            "adjusted_for_quality": {
                **slope_adj,
                "rows": fe_adj.rows if fe_adj else 0,
                "covariates": [
                    "abs_yaw_proxy",
                    "abs_roll_deg",
                    "log_iod_px",
                    "scrfd_score",
                    "face_frac",
                ],
            },
        },
        "by_bin": by_bin,
        "loss": loss,
        "fnmr_overall": {
            "registration": est("fnmr_registration"),
            "rolling": est("fnmr_rolling"),
            "registration_minus_rolling": {
                "ci95": diff["ci95"],
                "excludes_zero": diff["excludes_zero"],
            },
        },
        "recovery": recovery,
        "verdicts": {"H4a_slope": h4a, "H4b_rolling": h4b, "overall": overall},
    }


def read_quality(private_root: Path) -> pa.Table | None:
    path = private_root / alignment.DETECTIONS_FILE
    if not path.is_file():
        return None
    return pq.read_table(path, columns=["image_id", *QUALITY_COLUMNS])


def run(
    private_root: Path,
    catalog: pa.Table,
    split: str | None = None,
    lists: Sequence[str] | None = None,
    *,
    replicates: int | None = None,
    seed: int | None = None,
    require_final: bool = True,
    progress: Callable[[str], None] | None = None,
) -> tuple[str, dict[str, Any]]:
    plan = study_plan.load()
    cfg = plan["rq4"]
    split = split or plan["split"]
    lists = list(lists or plan["lists"]["report"])
    replicates = replicates if replicates is not None else plan["bootstrap"]["replicates"]
    seed = seed if seed is not None else plan["bootstrap"]["seed"]
    if require_final:
        common.require_phase6_final(private_root)
    stores = common.open_stores(private_root, cfg["pipelines"])
    detections = read_quality(private_root)
    captured = dict(
        zip(
            catalog.column("image_id").to_pylist(),
            catalog.column("captured_ms").to_pylist(),
            strict=True,
        )
    )
    results, inputs = {}, {}
    for variant in lists:
        tables, meta = common.load_list(private_root, split, variant, require_final=require_final)
        p4, p4_meta = load_p4(private_root, split, variant, meta["hashes"]["P1"])
        inputs[variant] = {
            "P1": meta["hashes"]["P1"],
            "P4": p4_meta["sha256"],
            "P4_counts": p4_meta["counts"],
        }
        results[variant] = {}
        for name, st in stores.items():
            try:
                results[variant][name] = evaluate(
                    tables,
                    p4,
                    st,
                    plan,
                    replicates=replicates,
                    seed=seed,
                    detections=detections,
                    captured=captured,
                )
            except common.StudyError as exc:  # recorded, not fatal: other lists still count
                results[variant][name] = {
                    "not_estimable": str(exc),
                    "verdicts": {
                        "H4a_slope": common.INCONCLUSIVE,
                        "H4b_rolling": common.INCONCLUSIVE,
                        "overall": common.INCONCLUSIVE,
                    },
                }
        if progress:
            progress(f"rq4 {variant}: done")
    primary = cfg["primary_pipeline"]
    by_list = {v: r[primary]["verdicts"]["overall"] for v, r in results.items()}
    metrics = {
        **common.run_header(plan, "rq4", split, lists, replicates=replicates, seed=seed),
        "question": cfg["question"],
        "hypothesis": cfg["hypothesis"],
        "inputs": inputs,
        "results": results,
        "verdict": {
            "pipeline": primary,
            "by_list": by_list,
            **common.combine(by_list, plan["lists"]["decide"]),
        },
    }
    name = common.write_run(private_root, "rq4", split, metrics, render(metrics))
    return name, metrics


def render(m: dict[str, Any]) -> str:
    lines = [
        f"# RQ4 — template ageing ({m['split']})",
        "",
        f"**Question.** {m['question']}",
        "",
        f"**Hypothesis (frozen).** {m['hypothesis']}",
        "",
        f"**Verdict: {m['verdict']['verdict']}** — {m['verdict']['reason']} "
        f"(pipeline {m['verdict']['pipeline']}).",
        "",
    ]
    for variant, res in m["results"].items():
        lines += [f"## List: {variant}", ""]
        for name, r in res.items():
            if "not_estimable" in r:
                lines += [f"### {name}", "", f"Not estimable: {r['not_estimable']}.", ""]
                continue
            s = r["slope_per_100_days"]
            v = r["verdicts"]
            lines += [
                f"### {name} ({r['identities']} identities, {r['probes']} probes)",
                "",
                f"Slope of genuine similarity per 100 days, within person: unadjusted "
                f"{common.num(s['unadjusted'], 4)}; adjusted for quality "
                f"{common.num(s['adjusted_for_quality'], 4)} → H4a **{v['H4a_slope']}**.",
                "",
            ]
            rows = [
                [
                    b["bin"],
                    b["probes"],
                    b["identities"],
                    common.pct(b["fnmr_registration"]),
                    common.pct(b["fnmr_rolling"]),
                ]
                for b in r["by_bin"]
            ]
            lines += [
                common.table(
                    ["elapsed", "probes", "identities", "FNMR registration", "FNMR rolling"], rows
                ),
                "",
                f"Loss (last − first bin): {common.pct(r['loss'])}; recovery by the rolling "
                f"template: {common.num(r['recovery'], 2)} → H4b **{v['H4b_rolling']}**. "
                f"Overall FNMR registration {common.pct(r['fnmr_overall']['registration'])}, "
                f"rolling {common.pct(r['fnmr_overall']['rolling'])}. Overall: **{v['overall']}**.",
                "",
            ]
    return "\n".join(lines)
