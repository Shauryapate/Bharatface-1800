#!/usr/bin/env python3
"""Phase-0 discovery: what do pretrained embeddings say about this corpus?

Read-only analysis over a feature cache produced by PunchGuard-AI
(features.parquet + embeddings.npy). Produces PRELIMINARY numbers that size
the research questions in docs/02_RESEARCH_PLAN.md. They are not benchmark
results: one pretrained model, a capped sample per identity, uncleaned labels,
no dev/test split.

    python discovery/embedding_discovery.py <cache_dir> <out_json>

Note of 2026-12-19: this script predates the access-log and export-gate rules
of phase 2, prints its full report to stdout, and has no repository test. Do
not re-run it without the owner's approval.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(1800)
FMR_TARGETS = (1e-2, 1e-3, 1e-4)


def unit(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


def error_rates(genuine: np.ndarray, impostor: np.ndarray) -> dict:
    """EER and FNMR at fixed FMR, thresholds taken from the impostor tail."""
    out = {"n_genuine": int(genuine.size), "n_impostor": int(impostor.size)}
    if genuine.size < 10 or impostor.size < 100:
        return out
    imp = np.sort(impostor)
    for target in FMR_TARGETS:
        if impostor.size * target < 10:        # fewer than 10 false matches: not estimable
            out[f"fnmr_at_fmr_{target:g}"] = None
            continue
        thr = float(imp[int(np.ceil(imp.size * (1 - target))) - 1])
        out[f"thr_at_fmr_{target:g}"] = round(thr, 4)
        out[f"fnmr_at_fmr_{target:g}"] = round(float((genuine <= thr).mean()), 5)
    grid = np.linspace(-0.3, 1.0, 1301)
    gen = np.sort(genuine)
    fmr = 1.0 - np.searchsorted(imp, grid, side="right") / imp.size
    fnmr = np.searchsorted(gen, grid, side="right") / gen.size
    i = int(np.argmin(np.abs(fmr - fnmr)))
    out["eer"] = round(float((fmr[i] + fnmr[i]) / 2), 5)
    out["eer_threshold"] = round(float(grid[i]), 4)
    out["genuine_mean"] = round(float(genuine.mean()), 4)
    out["genuine_p05"] = round(float(np.percentile(genuine, 5)), 4)
    out["impostor_mean"] = round(float(impostor.mean()), 4)
    out["impostor_p99"] = round(float(np.percentile(impostor, 99)), 4)
    return out


def bootstrap_fnmr(per_identity: list[np.ndarray], thr: float, n: int = 300) -> list[float]:
    """Identity-level bootstrap: comparisons from one person are not independent."""
    if len(per_identity) < 20:
        return []
    fails = np.array([(g <= thr).sum() for g in per_identity], dtype=float)
    totals = np.array([g.size for g in per_identity], dtype=float)
    stats = []
    for _ in range(n):
        pick = RNG.integers(0, len(per_identity), len(per_identity))
        stats.append(fails[pick].sum() / max(1.0, totals[pick].sum()))
    return [round(float(np.percentile(stats, 2.5)), 5), round(float(np.percentile(stats, 97.5)), 5)]


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 30:
        return None
    ra = pd.Series(a[ok]).rank().to_numpy()
    rb = pd.Series(b[ok]).rank().to_numpy()
    return round(float(np.corrcoef(ra, rb)[0, 1]), 4)


def main() -> int:
    cache, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    feats = pd.read_parquet(cache / "features.parquet")
    emb = np.load(cache / "embeddings.npy").astype(np.float32)
    order = pd.read_parquet(cache / "embeddings.index.parquet").image_id.tolist()
    row_of = {image_id: i for i, image_id in enumerate(order)}
    emb = unit(emb)

    feats = feats.copy()
    feats["key"] = feats.batch + "/" + feats.employee_id.astype(str)
    feats["has_embedding"] = feats.has_embedding.fillna(False).astype(bool)
    feats["row"] = feats.image_id.map(row_of)
    feats["t"] = pd.to_datetime(feats.captured_at, errors="coerce", format="ISO8601")

    report: dict = {"caveat": "PRELIMINARY: one pretrained model (buffalo_l), capped sample "
                              "per identity, uncleaned labels, no dev/test split."}

    # ---- A. coverage --------------------------------------------------
    cov = {}
    for role, g in feats.groupby("role"):
        cov[role] = {
            "images": int(len(g)),
            "face_found": round(float((g.n_faces.fillna(0) > 0).mean()), 4),
            "found_only_after_padding": round(float(g.rescued.fillna(False).astype(bool).mean()), 4),
            "multi_face": round(float((g.n_faces.fillna(0) > 1).mean()), 4),
            "usable_after_quality_rules": round(float(g.usable.fillna(False).astype(bool).mean()), 4),
        }
    report["coverage"] = cov
    report["identities"] = {
        "total": int(feats.key.nunique()),
        "with_registration": int(feats[feats.role == "registration"].key.nunique()),
    }

    ok = feats[feats.has_embedding & feats.row.notna()].copy()
    ok["row"] = ok.row.astype(int)
    reg = ok[ok.role == "registration"].drop_duplicates("key").set_index("key")
    punch = ok[ok.role == "punch"]

    # ---- B. P1 cross-quality: punch vs registration --------------------
    mated = punch[punch.key.isin(reg.index)]
    if len(reg) >= 20 and len(mated) >= 100:
        reg_keys = reg.index.to_numpy()
        reg_mat = emb[reg.row.to_numpy()]
        col_of = {k: i for i, k in enumerate(reg_keys)}
        sims = emb[mated.row.to_numpy()] @ reg_mat.T            # probes x gallery
        own = mated.key.map(col_of).to_numpy()
        idx = np.arange(len(mated))
        genuine = sims[idx, own].copy()
        mask = np.ones_like(sims, dtype=bool)
        mask[idx, own] = False
        impostor = sims[mask]
        p1 = error_rates(genuine, impostor)
        per_id = [genuine[(mated.key == k).to_numpy()] for k in mated.key.unique()]
        if p1.get("thr_at_fmr_0.001") is not None:
            p1["fnmr_at_fmr_0.001_ci95_identity_bootstrap"] = bootstrap_fnmr(per_id, p1["thr_at_fmr_0.001"])
        p1["n_identities"] = len(per_id)
        report["P1_cross_quality_registration_vs_punch"] = p1

        # identity-level view of the genuine scores: label noise shows up here
        med = pd.Series(genuine).groupby(mated.key.to_numpy()).median()
        report["identity_level_genuine_median"] = {
            "n": int(len(med)),
            "below_0.20": int((med < 0.20).sum()),
            "0.20_to_0.35": int(((med >= 0.20) & (med < 0.35)).sum()),
            "above_0.35": int((med >= 0.35).sum()),
        }

        # ---- G. identification against the registration gallery --------
        best = sims.argmax(axis=1)
        ident = {"gallery_size": int(len(reg_keys)), "mated_probes": int(len(mated)),
                 "rank1": round(float((best == own).mean()), 4)}
        order_idx = np.argsort(-sims, axis=1)[:, :5]
        ident["rank5"] = round(float((order_idx == own[:, None]).any(axis=1).mean()), 4)
        non_mated = punch[~punch.key.isin(reg.index)]
        if len(non_mated) >= 100:
            top_nm = (emb[non_mated.row.to_numpy()] @ reg_mat.T).max(axis=1)
            top_m = sims.max(axis=1)
            ident["non_mated_probes"] = int(len(non_mated))
            for fpir in (0.01, 0.001):
                if len(top_nm) * fpir < 10:
                    continue
                thr = float(np.sort(top_nm)[int(np.ceil(len(top_nm) * (1 - fpir))) - 1])
                miss = float(((best != own) | (top_m <= thr)).mean())
                ident[f"fnir_at_fpir_{fpir:g}"] = round(miss, 4)
                ident[f"thr_at_fpir_{fpir:g}"] = round(thr, 4)
        report["P3_identification"] = ident

        # ---- D. template ageing ----------------------------------------
        reg_t = reg.t.reindex(mated.key.to_numpy()).to_numpy()
        days = (mated.t.to_numpy() - reg_t) / np.timedelta64(1, "D")
        age = {"spearman_similarity_vs_days_since_registration": spearman(days.astype(float), genuine)}
        bins = [(-1e9, 0, "before_registration_timestamp"), (0, 7, "0-7d"), (7, 30, "8-30d"),
                (30, 90, "31-90d"), (90, 180, "91-180d"), (180, 1e9, "180d+")]
        table = []
        for lo, hi, name in bins:
            sel = (days > lo) & (days <= hi)
            if sel.sum() >= 30:
                table.append({"bin": name, "n": int(sel.sum()),
                              "genuine_mean": round(float(genuine[sel].mean()), 4),
                              "genuine_p05": round(float(np.percentile(genuine[sel], 5)), 4)})
        age["by_elapsed_time"] = table
        report["P4_template_ageing"] = age

        # ---- E. quality -> utility -------------------------------------
        qual = {}
        columns = {"face_blur_var": 1, "det_score": 1, "face_area_ratio": 1, "face_brightness": 1,
                   "contrast": 1, "abs_yaw": -1, "abs_pitch": -1}
        m2 = mated.assign(abs_yaw=mated.yaw.abs(), abs_pitch=mated.pitch.abs())
        thr = p1.get("thr_at_fmr_0.001")
        for column, sign in columns.items():
            values = m2[column].to_numpy(dtype=float)
            entry = {"spearman_with_genuine_similarity": spearman(values, genuine)}
            if thr is not None:
                score = values * sign                      # higher = presumed better
                for frac in (0.1, 0.2):
                    cut = np.nanquantile(score, frac)
                    keep = score > cut
                    entry[f"fnmr_after_discarding_worst_{int(frac*100)}pct"] = round(
                        float((genuine[keep] <= thr).mean()), 5)
            qual[column] = entry
        if thr is not None:
            qual["fnmr_no_discard"] = round(float((genuine <= thr).mean()), 5)
        report["P5_quality_vs_utility"] = qual

        # ---- F. possible duplicate identities --------------------------
        rr = reg_mat @ reg_mat.T
        np.fill_diagonal(rr, -1)
        report["registration_vs_registration"] = {
            "pairs_above_0.55": int((np.triu(rr, 1) >= 0.55).sum()),
            "pairs_above_0.70": int((np.triu(rr, 1) >= 0.70).sum()),
        }

    # ---- C. P2 same-quality: punch vs punch ----------------------------
    def punch_pairs(frame: pd.DataFrame, max_impostor: int = 2_000_000) -> dict:
        keys = frame.key.to_numpy()
        rows = frame.row.to_numpy()
        dates = frame.t.dt.date.to_numpy()
        gen_all, gen_diff_day, per_id = [], [], []
        for k, g in frame.groupby("key", sort=False):
            if len(g) < 2:
                continue
            v = emb[g.row.to_numpy()]
            s = v @ v.T
            iu = np.triu_indices(len(g), 1)
            d = g.t.dt.date.to_numpy()
            gen_all.append(s[iu])
            diff = d[iu[0]] != d[iu[1]]
            gen_diff_day.append(s[iu][diff])
            per_id.append(s[iu][diff])
        if not gen_all:
            return {}
        a = RNG.integers(0, len(rows), max_impostor)
        b = RNG.integers(0, len(rows), max_impostor)
        keep = keys[a] != keys[b]
        impostor = np.einsum("ij,ij->i", emb[rows[a[keep]]], emb[rows[b[keep]]])
        res = {"all_pairs": error_rates(np.concatenate(gen_all), impostor)}
        gd = np.concatenate(gen_diff_day)
        res["different_day_pairs"] = error_rates(gd, impostor)
        thr = res["different_day_pairs"].get("thr_at_fmr_0.001")
        if thr is not None:
            res["different_day_pairs"]["fnmr_at_fmr_0.001_ci95_identity_bootstrap"] = bootstrap_fnmr(
                [p for p in per_id if p.size], thr)
        return res

    if len(punch) >= 200:
        report["P2_same_quality_punch_vs_punch_all_identities"] = punch_pairs(punch)
        if len(reg):
            report["P2_same_quality_punch_vs_punch_registered_identities_only"] = punch_pairs(
                punch[punch.key.isin(reg.index)])

    # ---- H. what the corpus can support --------------------------------
    counts = punch.groupby("key").size()
    report["sample_sizes"] = {
        "identities_with_ge_2_embedded_punches": int((counts >= 2).sum()),
        "identities_with_ge_5_embedded_punches": int((counts >= 5).sum()),
        "identities_with_ge_10_embedded_punches": int((counts >= 10).sum()),
        "embedded_punches": int(len(punch)),
        "embedded_registrations": int(len(reg)),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
