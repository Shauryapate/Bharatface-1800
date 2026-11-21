"""RQ3: can an image-quality score predict which genuine comparisons will fail?

Hypothesis (frozen, ``plan_rq3.yaml``): a learned quality score beats blur and
detector confidence at removing genuine comparison failures.

Two steps, both refusing the test split and waiting for phase 6:

1. **fit** (training split only). Per pipeline (ArcFace R50 + SCRFD primary,
   SFace + SCRFD secondary) and per list (raw, clean, clean-sface), labels
   come from the training list's own impostor threshold. Lambda is chosen by
   person-grouped 5-fold cross-validation in which each fold's threshold and
   standardisation use the other four folds only. The final M-primary, M-full
   and M-pair models are fitted on every training person and frozen, with a
   hash, in ``quality/models/``. The same step computes the train-only
   precision projection for the plan's appendix.
2. **run** (validation only, after the appendix is complete). Labels at each
   validation list's own impostor threshold; the frozen models and the two
   fixed baselines are ranked on **the same probes**; nAUC over 0-20 %
   discarded with 1,000 paired identity-bootstrap replicates; the deltas
   ``nAUC(M-primary) - nAUC(blur)`` and ``... - nAUC(detector confidence)``
   decide. Supported if both intervals lie below 0, not supported if either
   lies above 0, inconclusive otherwise; the primary verdict needs clean and
   clean-sface to agree. The secondary (SFace) verdict is reported apart.

Everything written is aggregate: no pid, image id or path; people counts
under 10 are written as "<10".
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from .. import benchmark
from ..metrics import bootstrap
from ..protocols import build as protocols
from ..quality import edc
from ..quality import features as qf
from ..quality import model as qm
from ..quality import scores as qs
from ..store import embeddings as store
from . import common, plan_rq3

MODELS_DIR = "models"
MODEL_NAMES = ("M-primary", "M-full", "M-pair")
BASELINES = ("blur", "detector_confidence")
MAX_ZERO_FAILURE_SHARE = 0.025


# --------------------------------------------------------------------- population


@dataclass
class Population:
    """The comparison-quality population of one pipeline on one list."""

    pid: list[str]
    genuine: np.ndarray
    matrix: np.ndarray  # included probes x every feature (features.ALL_FEATURES)
    eligible: int
    excluded: dict[str, int]

    @property
    def excluded_share(self) -> float:
        return sum(self.excluded.values()) / self.eligible if self.eligible else 0.0

    def x(self, names: Sequence[str]) -> np.ndarray:
        return self.matrix[:, [qf.ALL_FEATURES.index(n) for n in names]]

    def __len__(self) -> int:
        return len(self.pid)


def population(s: qs.P1Scores, feats: pa.Table) -> Population:
    """Eligible probes (acquired, enrolled) with every feature; the rest counted by reason."""
    columns = ["image_id", "status", *qf.ALL_FEATURES]
    rows = {r["image_id"]: r for r in feats.select(columns).to_pylist()}
    keep, values, excluded = [], [], Counter()
    for i, image_id in enumerate(s.image_id):
        row = rows.get(image_id)
        if row is None:
            excluded["no_feature_row"] += 1
            continue
        if row["status"] != qf.OK:
            excluded[row["status"]] += 1
            continue
        vector = [row[name] for name in qf.ALL_FEATURES]
        if any(v is None or not np.isfinite(v) for v in vector):
            excluded["non_finite_feature"] += 1
            continue
        keep.append(i)
        values.append(vector)
    keep_idx = np.array(keep, np.int64)
    return Population(
        pid=[s.pid[i] for i in keep],
        genuine=s.genuine[keep_idx] if keep else np.zeros(0, np.float32),
        matrix=np.array(values, np.float64).reshape(len(keep), len(qf.ALL_FEATURES)),
        eligible=len(s.image_id),
        excluded=dict(sorted(excluded.items())),
    )


def model_features(plan: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    families = plan["rq3"]["models"]
    return {name: qf.family_features(families[name]) for name in MODEL_NAMES}


def baseline_feature(plan: dict[str, Any], baseline: str) -> str:
    return plan["rq3"]["baselines"][baseline].split(",")[0].strip()


def _failing_people(pids: Sequence[str], y: np.ndarray) -> int:
    return len({p for p, f in zip(pids, y, strict=True) if f})


# --------------------------------------------------------------------- models on disk


def model_path(private_root: Path, pipeline: str, variant: str) -> Path:
    model, crops = benchmark.parse_pipeline(pipeline)
    if variant not in protocols.VARIANTS:
        raise common.StudyError(f"unknown list variant '{variant}'")
    return private_root / qf.QUALITY_DIR / MODELS_DIR / f"{store.key(model, crops)}__{variant}.json"


def write_model(path: Path, payload: dict[str, Any]) -> bool:
    """Freeze one model file; True if written, False if an identical one exists."""
    if path.is_file():
        previous = json.loads(path.read_text())
        if previous.get("sha256") == payload["sha256"]:
            return False
        raise common.StudyError(
            "a different frozen model exists for this pipeline and list; remove it "
            "deliberately to refit"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    tmp.replace(path)
    path.chmod(0o600)
    return True


def plan_matches(
    payload: dict[str, Any], pipeline: str, variant: str, plan: dict[str, Any]
) -> bool:
    """Bound to this plan by the precision appendix once it is complete (A106).

    The models are fitted while the appendix is pending; filling it changes the
    plan hash but no analysis choice. The completed appendix names the hash the
    models were fitted under and each model's own hash, so only those exact
    models are accepted: the model's ``sha256`` must equal its entry's
    ``model_sha256`` and its ``plan_sha256`` must equal
    ``models_fitted_under_plan_sha256``. The current plan hash is no second
    route, so a model refitted after the appendix is refused (MEDIUM-1). A
    missing or malformed binding refuses.

    While the appendix is pending (its status is not ``complete``), a model
    fitted under the current plan is accepted (the A106 fitting workflow);
    ``run`` itself refuses a pending appendix unless a synthetic caller passes
    ``require_appendix=False``.
    """
    appendix = plan["rq3"].get("precision_appendix") or {}
    # Strict whenever the appendix says it is complete, even with no values (then
    # nothing can be bound, so everything is refused); only a pending one accepts
    # the current plan hash.
    if appendix.get("status") != "complete":
        return payload.get("plan_sha256") == plan["sha256"]
    values = appendix.get("values")
    bound = values.get(f"{pipeline}/{variant}") if isinstance(values, dict) else None
    want = bound.get("model_sha256") if isinstance(bound, dict) else None
    fitted_under = appendix.get("models_fitted_under_plan_sha256")
    if not (_is_sha256(want) and _is_sha256(fitted_under)):
        return False
    return payload.get("sha256") == want and payload.get("plan_sha256") == fitted_under


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def load_model(
    private_root: Path,
    pipeline: str,
    variant: str,
    plan: dict[str, Any],
    train_features_sha: str,
) -> dict[str, Any]:
    """A frozen model, checked: own hash, plan hash, training split, list, inputs."""
    path = model_path(private_root, pipeline, variant)
    if not path.is_file():
        raise common.StudyError(f"no frozen quality model for {pipeline} on {variant}; fit first")
    payload = json.loads(path.read_text())
    problems = []
    if payload.get("sha256") != qm.canonical_hash(payload):
        problems.append("its content does not match its hash")
    if not plan_matches(payload, pipeline, variant, plan):
        problems.append("it was fitted under another RQ3 plan")
    if payload.get("split") != plan["train_split"]:
        problems.append("it was not fitted on the training split")
    if payload.get("list") != variant or payload.get("pipeline") != pipeline:
        problems.append("it belongs to another pipeline or list")
    if payload.get("version") != qm.MODEL_VERSION:
        problems.append("it has another model version")
    inputs = payload.get("inputs") or {}
    if inputs.get("features_sha256") != train_features_sha:
        problems.append("the training feature table changed since (refit)")
    if problems:
        raise common.StudyError("refusing the frozen model: " + "; ".join(problems))
    return payload


def frozen_models(payload: dict[str, Any]) -> dict[str, qm.QualityModel]:
    return {name: qm.QualityModel.from_dict(name, payload["models"][name]) for name in MODEL_NAMES}


# --------------------------------------------------------------------- statistics


def _estimate(point: float | None, reps: np.ndarray) -> dict[str, Any]:
    return common.estimate(point, reps)


def _naucs(q: np.ndarray, y: np.ndarray, probe_w: np.ndarray | None):
    ranking = edc.Ranking.of(q)
    point_curve = edc.curve(ranking, y)
    point = edc.nauc(point_curve)
    reps = (
        edc.replicate_naucs(ranking, y, probe_w)
        if probe_w is not None and point is not None
        else np.full(0 if probe_w is None else len(probe_w), np.nan)
    )
    return point, reps, point_curve


def _curve_points(fnmr: np.ndarray | None, step: float) -> list[dict[str, float]] | None:
    if fnmr is None:
        return None
    every = int(round(step / edc.GRID_STEP))
    return [
        {"discard": round(float(edc.GRID[i]), 3), "fnmr": round(float(fnmr[i]), 6)}
        for i in range(0, len(edc.GRID), every)
    ]


def _delta_verdict(entry: dict[str, Any]) -> str:
    return common.interval_verdict(entry, supported_high=0.0, not_low=0.0)


def _overall(verdicts: Sequence[str]) -> str:
    if all(v == common.SUPPORTED for v in verdicts):
        return common.SUPPORTED
    if common.NOT_SUPPORTED in verdicts:
        return common.NOT_SUPPORTED
    return common.INCONCLUSIVE


def compare(
    q: dict[str, np.ndarray],
    y: np.ndarray,
    pids: Sequence[str],
    *,
    replicates: int,
    seed: int,
    report_step: float = 0.01,
    bootstrap_on: bool = True,
) -> dict[str, Any]:
    """nAUC of every score on the same probes and labels, and the paired deltas."""
    people = sorted(set(pids))
    index = {p: k for k, p in enumerate(people)}
    group = np.array([index[p] for p in pids], np.int64)
    probe_w = None
    zero = 0
    if bootstrap_on and replicates > 0:
        probe_w = bootstrap.draws(len(people), replicates, seed)[:, group].astype(np.float64)
        zero = int(np.count_nonzero(probe_w @ y.astype(np.float64) <= 0))
    f = float(y.mean()) if len(y) else 0.0
    oracle = edc.oracle_nauc(f)
    out: dict[str, Any] = {"scores": {}, "replicates_without_failures": zero}
    reps: dict[str, np.ndarray] = {}
    points: dict[str, float | None] = {}
    for name, values in q.items():
        point, r, fnmr = _naucs(values, y, probe_w)
        reps[name], points[name] = r, point
        out["scores"][name] = {
            "nauc": _estimate(point, r),
            "gain_vs_oracle": None if point is None else _round(edc.gain(point, oracle)),
            "curve": _curve_points(fnmr, report_step),
        }
    out["oracle"] = {
        "nauc_grid": _round(oracle),
        "nauc_closed_form": _round(edc.oracle_nauc_exact(f)) if 0 < f < 1 else None,
    }
    out["random_reference_nauc"] = 1.0
    out["deltas"] = {}
    if "M-primary" in q:
        for b in BASELINES:
            if b not in q:
                continue
            pa_, pb_ = points["M-primary"], points[b]
            value = None if pa_ is None or pb_ is None else pa_ - pb_
            out["deltas"][b] = _estimate(value, reps["M-primary"] - reps[b])
    return out


def _round(v: float | None, digits: int = 6) -> float | None:
    return None if v is None else round(float(v), digits)


# --------------------------------------------------------------------- fit (train)


def _counts(s: qs.P1Scores, pop: Population, y: np.ndarray | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "probes": s.counts["probes"],
        "eligible_probes": pop.eligible,
        "failure_to_acquire": s.counts["failure_to_acquire"],
        "failure_to_enrol": s.counts["failure_to_enrol"],
        "no_registration": s.counts["no_registration"],
        "excluded_missing_features": pop.excluded,
        "excluded_share": round(pop.excluded_share, 5),
        "included_probes": len(pop),
        "identities": common.people(len(set(pop.pid))),
    }
    if y is not None:
        out["failures"] = int(y.sum())
        out["failing_identities"] = common.people(_failing_people(pop.pid, y))
        out["failure_rate"] = round(float(y.mean()), 6) if len(y) else None
    return out


def fit_pipeline(
    tables: dict[str, pa.Table],
    st: store.Store,
    feats: pa.Table,
    plan: dict[str, Any],
    *,
    replicates: int,
    seed: int,
    validation_people: int | None = None,
) -> dict[str, Any]:
    """Labels, cross-validation and the three final models of one pipeline on one list."""
    cfg = plan["rq3"]
    fmr = plan["operating_point_fmr"]
    mcfg = cfg["models"]
    cv_cfg = mcfg["cross_validation"]
    n_folds = int(cv_cfg["folds"])
    optimiser = {
        "max_iterations": int(mcfg["optimiser"]["max_iterations"]),
        "tolerance": float(mcfg["optimiser"]["gradient_tolerance"]),
    }
    s = qs.p1_scores(tables["P1"], st)
    threshold = qs.list_threshold(s, fmr)
    if not threshold["estimable"]:
        raise common.StudyError("too few training impostor comparisons for the threshold")
    pop = population(s, feats)
    if len(pop) == 0:
        raise common.StudyError("no training probe has every feature")
    y = qs.failures(pop.genuine, threshold["threshold"])
    fold_of = {p: qm.fold_of(p, n_folds) for p in set(s.row_pid) | set(s.col_pid)}
    probe_fold = np.array([fold_of[p] for p in pop.pid])
    fold_thr = qs.fold_thresholds(s, fold_of, n_folds, fmr)
    labels_by_fold = {
        k: qs.failures(pop.genuine, t["threshold"]) if t["estimable"] else None
        for k, t in fold_thr.items()
    }
    out_models: dict[str, Any] = {}
    oof: dict[str, np.ndarray] = {}
    for name, names in model_features(plan).items():
        x = pop.x(names)
        cv = qm.cross_validate(
            name,
            x,
            names,
            probe_fold,
            labels_by_fold,
            [float(v) for v in mcfg["lambda_grid"]],
            n_folds=n_folds,
            min_folds=int(cv_cfg["minimum_folds"]),
            **optimiser,
        )
        final = qm.fit_model(name, x, y, names, cv.selected, **optimiser)
        out_models[name] = {
            **final.to_dict(),
            "cross_validation": {
                "lambda_grid": cv.grid,
                "mean_heldout_nauc": {f"{k:g}": _round(v) for k, v in cv.mean.items()},
                "heldout_nauc_by_fold": {
                    f"{k:g}": [_round(v) for v in vals] for k, vals in cv.nauc.items()
                },
                "selected_lambda": cv.selected,
            },
        }
        oof[name] = cv.oof_score
    precision = _precision(
        pop,
        oof["M-primary"],
        probe_fold,
        labels_by_fold,
        plan,
        replicates,
        seed,
        validation_people,
    )
    return {
        "threshold": {
            k: threshold[k] for k in ("threshold", "impostor_comparisons", "achieved_fmr")
        },
        "fold_thresholds": {
            str(k): {"threshold": t["threshold"], "impostor_comparisons": t["impostor_comparisons"]}
            for k, t in fold_thr.items()
        },
        "counts": _counts(s, pop, y),
        "models": out_models,
        "precision": precision,
    }


def _precision(pop, oof_primary, probe_fold, labels_by_fold, plan, replicates, seed, val_people):
    """Train-only precision projection for the plan's appendix (no validation outcome)."""
    n = len(pop)
    y_oof = np.full(n, -1, np.int64)
    for k, labels in labels_by_fold.items():
        if labels is not None:
            y_oof[probe_fold == k] = labels[probe_fold == k]
    ok = (y_oof >= 0) & np.isfinite(oof_primary)
    train_people = len(set(pop.pid))
    pids = [p for p, keep in zip(pop.pid, ok, strict=True) if keep]
    y = y_oof[ok]
    out: dict[str, Any] = {
        "out_of_fold_probes": int(ok.sum()),
        "out_of_fold_failures": int(y.sum()),
        "training_identities": common.people(train_people),
    }
    if not pids or y.sum() == 0:
        out["deltas"] = None
        return out
    q = {
        "M-primary": oof_primary[ok],
        "blur": pop.x([baseline_feature(plan, "blur")])[ok, 0],
        "detector_confidence": pop.x([baseline_feature(plan, "detector_confidence")])[ok, 0],
    }
    result = compare(q, y, pids, replicates=replicates, seed=seed, report_step=0.05)
    out["deltas"] = result["deltas"]
    out["replicates_without_failures"] = result["replicates_without_failures"]
    if val_people:
        scale = float(np.sqrt(train_people / val_people))
        out["projected_validation_failures"] = round(float(y.sum()) * val_people / train_people, 1)
        out["projected_validation_half_width"] = {}
        for b, d in result["deltas"].items():
            ci = d.get("ci95") or {}
            if ci.get("low") is None:
                out["projected_validation_half_width"][b] = None
            else:
                out["projected_validation_half_width"][b] = round(
                    (ci["high"] - ci["low"]) / 2 * scale, 6
                )
    return out


def fit(
    private_root: Path,
    lists: Sequence[str] | None = None,
    *,
    split: str = "train",
    replicates: int | None = None,
    seed: int | None = None,
    require_final: bool = True,
    validation_people: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Fit and freeze the models of every plan pipeline on the training lists."""
    protocols.check_split(split)  # test refused before anything is read
    plan = plan_rq3.load()
    if split != plan["train_split"]:
        raise common.StudyError(
            f"quality models are fitted on the '{plan['train_split']}' split only; "
            f"'{split}' is refused"
        )
    if require_final:
        common.require_phase6_final(private_root)
    lists = list(lists or plan["rq3"]["lists"]["report"])
    replicates = replicates if replicates is not None else plan["bootstrap"]["replicates"]
    seed = seed if seed is not None else plan["bootstrap"]["seed"]
    feats, feats_meta = qf.load(private_root, split)
    pipelines = [plan["rq3"]["pipelines"]["primary"], plan["rq3"]["pipelines"]["secondary"]]
    stores = common.open_stores(private_root, pipelines)
    out: dict[str, Any] = {}
    for variant in lists:
        tables, meta = common.load_list(private_root, split, variant, require_final=require_final)
        for pipeline in pipelines:
            body = fit_pipeline(
                tables,
                stores[pipeline],
                feats,
                plan,
                replicates=replicates,
                seed=seed,
                validation_people=validation_people,
            )
            payload = {
                "version": qm.MODEL_VERSION,
                "plan_sha256": plan["sha256"],
                "pipeline": pipeline,
                "list": variant,
                "split": split,
                "inputs": {
                    "features_version": feats_meta["version"],
                    "features_sha256": feats_meta["sha256"],
                    "protocols": meta.get("hashes"),
                    "exclusions": meta.get("exclusions"),
                },
                **body,
            }
            payload["sha256"] = qm.canonical_hash(payload)
            written = write_model(model_path(private_root, pipeline, variant), payload)
            out[f"{pipeline}/{variant}"] = {
                "sha256": payload["sha256"],
                "written": written,
                "counts": body["counts"],
                "selected_lambda": {
                    n: body["models"][n]["cross_validation"]["selected_lambda"] for n in MODEL_NAMES
                },
                "precision": body["precision"],
            }
            if progress:
                progress(f"rq3 fit {pipeline} {variant}: done")
    return {"plan_sha256": plan["sha256"], "split": split, "models": out}


# --------------------------------------------------------------------- run (validation)


def evaluate_pipeline(
    s: qs.P1Scores,
    pop: Population,
    payload: dict[str, Any],
    plan: dict[str, Any],
    *,
    replicates: int,
    seed: int,
    transfer: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = plan["rq3"]
    fmr = plan["operating_point_fmr"]
    est_cfg = cfg["estimability"]
    threshold = qs.list_threshold(s, fmr)
    result: dict[str, Any] = {
        "threshold": {
            k: threshold.get(k) for k in ("threshold", "impostor_comparisons", "achieved_fmr")
        }
    }
    if not threshold["estimable"] or len(pop) == 0:
        result.update(
            {
                "counts": _counts(s, pop, None),
                "estimable": False,
                "verdict": common.INCONCLUSIVE,
                "reason": "the threshold is not estimable or no probe has every feature",
            }
        )
        return result
    y = qs.failures(pop.genuine, threshold["threshold"])
    models = frozen_models(payload)
    q = {name: m.score(pop.x(m.features)) for name, m in models.items()}
    for b in BASELINES:
        q[b] = pop.x([baseline_feature(plan, b)])[:, 0]
    group_ok = edc.estimable(
        y, np.array(pop.pid), int(est_cfg["min_failures"]), int(est_cfg["min_failing_identities"])
    )
    too_many_missing = pop.excluded_share > float(est_cfg["max_excluded_share"])
    comparison = compare(
        q,
        y,
        pop.pid,
        replicates=replicates,
        seed=seed,
        report_step=float(cfg["metric"]["report_step"]),
        bootstrap_on=group_ok,
    )
    zero_share = comparison["replicates_without_failures"] / replicates if replicates else 0.0
    estimable = group_ok and zero_share <= MAX_ZERO_FAILURE_SHARE
    result.update(
        {
            "counts": _counts(s, pop, y),
            "estimable": estimable,
            "excluded_share_above_limit": too_many_missing,
            **comparison,
        }
    )
    if not estimable:
        result["verdict"] = common.INCONCLUSIVE
        result["reason"] = (
            f"not estimable: fewer than {est_cfg['min_failures']} failures or "
            f"{est_cfg['min_failing_identities']} failing people, or too many replicates "
            "without a failure"
        )
    elif too_many_missing:
        result["verdict"] = common.INCONCLUSIVE
        result["reason"] = (
            f"more than {100 * float(est_cfg['max_excluded_share']):g} % of eligible probes "
            "lack a required feature"
        )
    else:
        verdicts = {b: _delta_verdict(comparison["deltas"][b]) for b in BASELINES}
        for b, v in verdicts.items():
            comparison["deltas"][b]["verdict"] = v
        result["verdict"] = _overall(list(verdicts.values()))
        result["reason"] = ", ".join(f"{b}: {v}" for b, v in verdicts.items())

    # Sensitivity (descriptive): labels at the training threshold.
    t_train = payload["threshold"]["threshold"]
    y_train = qs.failures(pop.genuine, t_train)
    sens_ok = edc.estimable(
        y_train,
        np.array(pop.pid),
        int(est_cfg["min_failures"]),
        int(est_cfg["min_failing_identities"]),
    )
    sens: dict[str, Any] = {
        "threshold": t_train,
        "failures": int(y_train.sum()),
        "estimable": sens_ok,
    }
    if sens_ok:
        sc = compare(
            {k: q[k] for k in ("M-primary", *BASELINES)},
            y_train,
            pop.pid,
            replicates=replicates,
            seed=seed,
        )
        sens["nauc"] = {k: v["nauc"] for k, v in sc["scores"].items()}
        sens["deltas"] = sc["deltas"]
    result["sensitivity_training_threshold"] = sens

    # Transfer (exploratory): the other pipeline's M-primary on these labels.
    if transfer is not None and estimable:
        other = qm.QualityModel.from_dict("M-primary", transfer["models"]["M-primary"])
        tc = compare(
            {"M-primary": other.score(pop.x(other.features))},
            y,
            pop.pid,
            replicates=replicates,
            seed=seed,
        )
        result["transfer_exploratory"] = {
            "model_from": transfer["pipeline"],
            "nauc": tc["scores"]["M-primary"]["nauc"],
        }
    return result


def run(
    private_root: Path,
    split: str | None = None,
    lists: Sequence[str] | None = None,
    *,
    replicates: int | None = None,
    seed: int | None = None,
    require_final: bool = True,
    require_appendix: bool = True,
    progress: Callable[[str], None] | None = None,
) -> tuple[str, dict[str, Any]]:
    plan = plan_rq3.load()
    cfg = plan["rq3"]
    split = split or plan["split"]
    protocols.check_split(split)  # test refused before anything is read
    if split != plan["split"]:
        raise common.StudyError(f"RQ3 is evaluated on '{plan['split']}' only")
    if require_final:
        common.require_phase6_final(private_root)
    if require_appendix and not plan_rq3.appendix_complete(plan):
        raise common.StudyError(
            "the RQ3 plan's train-only precision appendix is pending; complete and "
            "re-freeze it before validation is touched"
        )
    lists = list(lists or cfg["lists"]["report"])
    replicates = replicates if replicates is not None else plan["bootstrap"]["replicates"]
    seed = seed if seed is not None else plan["bootstrap"]["seed"]
    _, train_meta = qf.load(private_root, plan["train_split"])  # re-hashed
    feats, feats_meta = qf.load(private_root, split)
    pipelines = {"primary": cfg["pipelines"]["primary"], "secondary": cfg["pipelines"]["secondary"]}
    stores = common.open_stores(private_root, list(pipelines.values()))

    results: dict[str, Any] = {}
    hashes: dict[str, Any] = {}
    for variant in lists:
        tables, meta = common.load_list(private_root, split, variant, require_final=require_final)
        hashes[variant] = {"protocols": meta.get("hashes"), "exclusions": meta.get("exclusions")}
        payloads = {
            p: load_model(private_root, p, variant, plan, train_meta["sha256"])
            for p in pipelines.values()
        }
        results[variant] = {}
        for role, pipeline in pipelines.items():
            other = [p for p in pipelines.values() if p != pipeline][0]
            s = qs.p1_scores(tables["P1"], stores[pipeline])
            pop = population(s, feats)
            results[variant][pipeline] = {
                "role": role,
                "model_sha256": payloads[pipeline]["sha256"],
                **evaluate_pipeline(
                    s,
                    pop,
                    payloads[pipeline],
                    plan,
                    replicates=replicates,
                    seed=seed,
                    transfer=payloads[other],
                ),
            }
        if progress:
            progress(f"rq3 {variant}: done")

    decide = cfg["lists"]["decide"]
    verdicts = {}
    for role, pipeline in pipelines.items():
        by_list = {v: results[v][pipeline]["verdict"] for v in results}
        combined = common.combine(by_list, decide)
        verdicts[role] = {"pipeline": pipeline, "by_list": by_list, **combined}
    metrics = {
        **common.run_header(plan, "rq3", split, lists, replicates=replicates, seed=seed),
        "question": cfg["question"],
        "hypothesis": cfg["hypothesis"],
        "inputs": {
            "lists": hashes,
            "features": {"version": feats_meta["version"], "sha256": feats_meta["sha256"]},
            "training_features_sha256": train_meta["sha256"],
        },
        "results": results,
        "verdict": verdicts["primary"],
        "secondary_verdict": verdicts["secondary"],
        "notes": [
            "threshold uncertainty is not in the intervals (labels fixed at the point threshold)",
            "raw lists are descriptive: wrong-person photos cause failures quality cannot explain",
            "the secondary (SFace) verdict never changes the primary (ArcFace) verdict",
            "M-full, M-pair, the training-threshold sensitivity and transfer are descriptive",
        ],
    }
    name = common.write_run(private_root, "rq3", split, metrics, render(metrics))
    return name, metrics


# --------------------------------------------------------------------- report


def render(m: dict[str, Any]) -> str:
    lines = [
        f"# RQ3 — image quality and genuine comparison failures ({m['split']})",
        "",
        f"**Question.** {m['question']}",
        "",
        f"**Hypothesis (frozen).** {m['hypothesis']}",
        "",
        f"**Primary verdict ({m['verdict']['pipeline']}): {m['verdict']['verdict']}** — "
        f"{m['verdict']['reason']}.",
        "",
        f"Secondary verdict ({m['secondary_verdict']['pipeline']}): "
        f"{m['secondary_verdict']['verdict']} — {m['secondary_verdict']['reason']}.",
        "",
        "nAUC = mean miss rate over 0–20 % discarded, divided by the miss rate with nothing "
        "discarded; 1 = random, lower = better. Δ = nAUC(M-primary) − nAUC(baseline); "
        "below 0 favours the learned score.",
        "",
    ]
    for variant, by_pipe in m["results"].items():
        for pipeline, r in by_pipe.items():
            c = r["counts"]
            missing = sum(c["excluded_missing_features"].values())
            lines += [
                f"## {variant} · {pipeline} ({r['role']})",
                "",
                f"Probes {c['probes']}, eligible {c['eligible_probes']}, included "
                f"{c['included_probes']} ({c['identities']} identities); failures "
                f"{c.get('failures', 'n/a')} from {c.get('failing_identities', 'n/a')} "
                f"identities. Not in the curve: failure to acquire {c['failure_to_acquire']}, "
                f"failure to enrol {c['failure_to_enrol']}, no registration "
                f"{c['no_registration']}; missing features {missing} "
                f"({100 * c['excluded_share']:.2f} %).",
                "",
            ]
            if "scores" in r:
                rows = [
                    [
                        name,
                        common.num(s["nauc"]),
                        "n/a" if s["gain_vs_oracle"] is None else f"{s['gain_vs_oracle']:.3f}",
                    ]
                    for name, s in r["scores"].items()
                ]
                rows.append(["oracle", f"{r['oracle']['nauc_grid']}", "1.000"])
                lines += [common.table(["score", "nAUC (95 % CI)", "gain vs oracle"], rows), ""]
                for b, d in r["deltas"].items():
                    lines.append(f"Δ vs {b}: {common.num(d)} → {d.get('verdict', 'n/a')}")
                lines.append("")
            lines += [f"**{r['verdict']}** — {r['reason']}.", ""]
    lines += ["## Notes", ""] + [f"* {n}" for n in m["notes"]]
    return "\n".join(lines)
