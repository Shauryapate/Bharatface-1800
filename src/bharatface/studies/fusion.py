"""RQ6: calibration and quality-aware score fusion (plan_rq6.yaml, frozen; A108).

Two stages, each a separate owner-approved step on real data:

* :func:`fit` (training split only, R1): reads the training-only configuration
  (``plan_rq6_train.yaml``) and nothing else from the plans - no plan file, no
  list ``meta.json``, no validation or test data, metadata or derived value. Per
  pipeline and list, person-grouped cross-validation chooses lambda; F1_final and
  C1 are frozen; out-of-fold scores give the PAV map Q; nested cross-validation
  gives delta; the **training side** of the precision projection is computed (its
  validation-size step is deferred, A110). Models are written to the private
  folder with their hash, and the proposed appendix values to
  ``fusion/appendix-proposal.json``. The appendix file itself is never written.
* :func:`run` (validation split, once): refuses until the owner-approved
  appendix is pinned; checks every input hash; re-runs the phase-7 RQ1 code on
  population A and requires the pinned reference numbers exactly; then H6a, the
  gap quantities, H6b and the phase-10 inputs.

Implementation choices where the plan is silent (reported to the owner):
feature standardisation weights each probe by its number of fitting-set rows
(all genuine and internal impostor comparisons, before thinning); a lambda
refused on any usable held-out fold drops out of the selection, and if none is
left the dependent fit is refused; a held-out fold is usable with at least one
end-to-end genuine attempt; the precision projection uses population M of the
training list and pools the out-of-fold scores of the five fold models; the
training-store checks and the RQ3 count reproduction are those of A110.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .. import benchmark
from ..data.hashing import file_digest
from ..fusion import data as fd
from ..fusion import embed as fe
from ..fusion import model as fm
from ..fusion import thinning
from ..metrics import bootstrap
from ..metrics import calibration as cal
from ..protocols import build as protocols
from ..quality import features as qf
from ..quality import model as qm
from ..quality import scores as qs
from ..store import embeddings as store
from . import common, cross_quality, plan_rq3, plan_rq6
from . import plan as phase7_plan
from . import quality as rq3

MODEL_VERSION = "rq6-fusion/v1"
FUSION_DIR = "fusion"
MODELS_DIR = "models"
PROPOSAL_FILE = "appendix-proposal.json"
FOLDS = tuple(range(thinning.N_FOLDS))
MIN_USABLE = {5: 3, 4: 3, 3: 2}  # model_selection.minimum_usable
NOT_APPLICABLE = "not applicable"
# A139 role labels for new descriptive outputs; none of them decides anything
C1_P2_ROLE = "descriptive (C1 on P2, point); decides nothing (A139)"
PARTIAL_GAP_ROLE = (
    "descriptive: dP1 or dP2 alone, as its own rates are estimable; no gap quantity, "
    "estimability or applicability, decides nothing (A139)"
)


@dataclass(frozen=True)
class Config:
    """Numbers fixed by the plan. Tests may shrink sizes; the CLI never does."""

    fmr: float
    lambdas: tuple[float, ...]
    epsilon: float
    sensitivity: tuple[float, ...] = (1e-5, 1e-3)
    min_fold_impostors: int = 10_000  # model_selection.usable_fold
    min_failures: int = 20  # genuine_failure_minimum
    min_failing_people: int = 10
    missing_share: float = 0.01  # populations.missing_features
    min_inner_for_q: int = 3  # calibration.delta: >= 3 of 4 inner folds
    min_outer: int = 3  # >= 3 of 5 folds for Q and delta

    @classmethod
    def from_plan(cls, plan: dict[str, Any], **overrides) -> Config:
        cfg = plan["rq6"]
        base = cls(
            fmr=float(plan["operating_point_fmr"]),
            lambdas=tuple(float(v) for v in cfg["optimiser"]["lambda_grid"]),
            epsilon=float(cfg["calibration"]["epsilon"]),
        )
        return replace(base, **overrides)

    @classmethod
    def from_training(cls, tcfg: dict[str, Any], **overrides) -> Config:
        """The fitting constants, from the training-only configuration (R0/R1)."""
        f = tcfg["fit"]
        base = cls(
            fmr=float(tcfg["operating_point_fmr"]),
            lambdas=tuple(float(v) for v in f["lambda_grid"]),
            epsilon=float(f["calibration"]["epsilon"]),
            sensitivity=tuple(float(v) for v in f["calibration"]["sensitivity"]),
            min_fold_impostors=int(f["model_selection"]["min_fold_impostors"]),
            min_inner_for_q=int(f["calibration"]["min_inner_folds"]),
            min_outer=int(f["calibration"]["min_outer_folds"]),
        )
        return replace(base, **overrides)

    @property
    def epsilons(self) -> tuple[float, ...]:
        return (self.epsilon, *self.sensitivity)


def _num(v: Any, digits: int = 6) -> float | None:
    if v is None:
        return None
    v = float(v)
    return round(v, digits) if np.isfinite(v) else None


def _diff(a: float | None, b: float | None) -> float | None:
    """a - b, rounded as :func:`_num`; None when either is missing."""
    return None if a is None or b is None else _num(a - b)


def _lost(scores: np.ndarray) -> int:
    """Distinct float64 scores merged by the verification path's float32 cast."""
    s = np.asarray(scores, np.float64)
    return int(len(np.unique(s)) - len(np.unique(s.astype(np.float32))))


def _key(eps: float) -> str:
    return f"{eps:g}"


def feature_names() -> tuple[str, ...]:
    """The 17 M-primary features of quality-features/v1, as frozen in plan_rq3.yaml."""
    return rq3.model_features(plan_rq3.load())["M-primary"]


# --------------------------------------------------------------------- training


def _two_classes(y: np.ndarray) -> bool:
    """True when the labels hold genuine and impostor rows: a PAV map needs both."""
    y = np.asarray(y, bool)
    return bool(y.any() and (~y).any())


class Trainer:
    """Fits on internal comparisons of fold unions of one training P1 list."""

    def __init__(self, p1: fd.P1, keep: np.ndarray, cfg: Config):
        self.p1, self.keep, self.cfg = p1, keep, cfg
        self.fold = np.array([thinning.fold_of(p) for p in p1.pids])
        self._rows: dict[tuple, dict] = {}
        self._c1: dict[tuple, Any] = {}
        self._held: dict[int, fd.Internal] = {}
        self.refusals: list[dict[str, Any]] = []

    def _refused(self, where: str, e: fm.Refused) -> None:
        self.refusals.append({"where": where, "reason": e.reason, "kind": e.kind})

    def rows(self, folds: tuple) -> dict[str, Any]:
        if folds not in self._rows:
            p1 = self.p1
            it = p1.internal(np.isin(self.fold, folds))
            probe_g, s_g = p1.genuine_acquired(it)
            idx, wts, report = thinning.select(it.imp_s, self.keep[it.imp_r, it.imp_c])
            n = len(p1.acq)
            counts = np.bincount(probe_g, minlength=n) + np.bincount(it.imp_r, minlength=n)
            used = counts > 0
            try:
                mean, sd = fm.standardiser(p1.x[used], counts[used])
                error = None
            except fm.Refused as e:
                mean = sd = None
                error = e
            y = np.r_[np.ones(len(s_g), bool), np.zeros(len(idx), bool)]
            self._rows[folds] = {
                "s": np.r_[s_g, it.imp_s[idx].astype(np.float64)],
                "probe": np.r_[probe_g, it.imp_r[idx]],
                "y": y,
                "w": fm.balanced_weights(y, wts),
                "mean": mean,
                "sd": sd,
                "error": error,
                "thinning": report,
            }
        return self._rows[folds]

    def c1(self, folds: tuple) -> fm.C1:
        if folds not in self._c1:
            r = self.rows(folds)
            try:
                self._c1[folds] = fm.fit_c1(r["s"], r["y"], r["w"])
            except fm.Refused as e:
                self._c1[folds] = e
        value = self._c1[folds]
        if isinstance(value, fm.Refused):
            raise value
        return value

    def fit(self, folds: tuple, lam: float) -> fm.F1:
        c1 = self.c1(folds)
        r = self.rows(folds)
        if r["error"] is not None:
            raise r["error"]
        x = (self.p1.x[r["probe"]] - r["mean"]) / r["sd"]
        return fm.fit_f1(r["s"], x, r["y"], r["w"], lam, c1, r["mean"], r["sd"])

    def held(self, fold: int) -> fd.Internal:
        if fold not in self._held:
            self._held[fold] = self.p1.internal(self.fold == fold)
        return self._held[fold]

    def usable(self, fold: int) -> bool:
        it = self.held(fold)
        return len(it.gen_rows) >= 1 and it.n_impostor >= self.cfg.min_fold_impostors

    def score(self, f1: fm.F1, it: fd.Internal) -> tuple[np.ndarray, np.ndarray]:
        """End-to-end genuine and impostor F1 scores of internal comparisons."""
        off, eta = f1.parts(self.p1.x)
        mult = np.exp(eta)
        gen = np.full(len(it.gen_rows), fd.MISS)
        finite = np.isfinite(it.gen_s)
        pos = self.p1.acq_pos[it.gen_rows[finite]]
        gen[finite] = off[pos] + mult[pos] * it.gen_s[finite]
        imp = off[it.imp_r] + mult[it.imp_r] * it.imp_s.astype(np.float64)
        return gen, imp

    def heldout_fnmr(self, f1: fm.F1, fold: int) -> float | None:
        it = self.held(fold)
        gen, imp = self.score(f1, it)
        vd = self.p1.verification(it, gen, imp)
        return vd.summary((self.cfg.fmr,))[common.fnmr_key(self.cfg.fmr)]

    def select(self, folds: tuple) -> tuple[float, dict[str, Any]]:
        usable = [f for f in folds if self.usable(f)]
        if len(usable) < MIN_USABLE[len(folds)]:
            raise fm.Refused(f"{len(usable)} usable folds of {len(folds)}", fm.DEGENERACY)
        # What does not depend on lambda - C1 and the standardiser of each fitting
        # set - is checked first: its refusal refuses the selection with its own
        # reason and kind ("a refused C1 refuses F1 on the same S with the same
        # reason", plan_rq6.yaml), never as the generic numerical failure below.
        for f in usable:
            train = tuple(x for x in folds if x != f)
            self.c1(train)
            if self.rows(train)["error"] is not None:
                raise self.rows(train)["error"]
        table: dict[str, Any] = {}
        means: dict[float, float] = {}
        for lam in self.cfg.lambdas:
            values, refused = [], None
            for f in usable:
                try:
                    v = self.heldout_fnmr(self.fit(tuple(x for x in folds if x != f), lam), f)
                except fm.Refused as e:
                    refused = e.reason
                    break
                if v is None:
                    refused = "held-out FNMR not estimable"
                    break
                values.append(v)
            if refused is None:
                means[lam] = float(np.mean(values))
                table[_key(lam)] = {"mean_fnmr": _num(means[lam])}
            else:
                table[_key(lam)] = {"refused": refused}
        if not means:
            raise fm.Refused("no lambda could be fitted on every usable fold", fm.NUMERICAL)
        best = min(means.values())
        lam = max(v for v, m in means.items() if m == best)  # ties: the larger lambda
        return lam, {"folds": list(folds), "usable": usable, "lambdas": table, "selected": lam}

    def comparison_scores(self, f1, it) -> tuple[np.ndarray, np.ndarray]:
        """Finite (comparison-level) F1 scores and labels of internal comparisons."""
        gen, imp = self.score(f1, it)
        g = gen[np.isfinite(gen)]
        return np.r_[g, imp], np.r_[np.ones(len(g), bool), np.zeros(len(imp), bool)]

    def comparison_cosines(self, it) -> tuple[np.ndarray, np.ndarray]:
        g = it.gen_s[np.isfinite(it.gen_s)]
        return np.r_[g, it.imp_s.astype(np.float64)], np.r_[
            np.ones(len(g), bool), np.zeros(it.n_impostor, bool)
        ]

    def train(self, progress: Callable[[str], None] | None = None) -> dict[str, Any]:
        cfg = self.cfg
        out: dict[str, Any] = {
            "folds": {
                "people": [int((self.fold == f).sum()) for f in FOLDS],
                "usable": [bool(self.usable(f)) for f in FOLDS],
            }
        }
        try:
            lam, sel = self.select(FOLDS)
            f1 = self.fit(FOLDS, lam)
            out["final"] = {
                "status": "fitted",
                "lambda": lam,
                "selection": sel,
                "f1": f1.as_dict(),
                "c1": self.c1(FOLDS).as_dict(),
                "thinning": self.rows(FOLDS)["thinning"],
            }
        except fm.Refused as e:
            self._refused("final", e)
            out["final"] = {"status": "refused", "reason": e.reason, "kind": e.kind}
        oof, outer, losses, c1_losses = {}, {}, {}, {}
        for k in FOLDS:
            t_k = tuple(f for f in FOLDS if f != k)
            if not self.usable(k):
                outer[str(k)] = {"status": "fold not usable"}
                continue
            try:
                lam_k, _ = self.select(t_k)
                f1_k = self.fit(t_k, lam_k)
            except fm.Refused as e:
                self._refused(f"outer {k}", e)
                outer[str(k)] = {"status": "refused", "reason": e.reason, "kind": e.kind}
                continue
            z_k, y_k = self.comparison_scores(f1_k, self.held(k))
            oof[k] = (z_k, y_k)
            inner, inner_info = [], {}
            for j in t_k:
                u = tuple(f for f in t_k if f != j)
                if not self.usable(j):
                    continue
                try:
                    lam_kj, _ = self.select(u)
                    f1_kj = self.fit(u, lam_kj)
                except fm.Refused as e:
                    self._refused(f"inner {k}/{j}", e)
                    continue
                inner.append(self.comparison_scores(f1_kj, self.held(j)))
                inner_info[str(j)] = {"lambda": lam_kj, "f1": f1_kj.as_dict()}
            entry = {"status": "fitted", "lambda": lam_k, "f1": f1_k.as_dict(), "inner": inner_info}
            inner_y = np.concatenate([y for _, y in inner]) if inner else np.zeros(0, bool)
            # Q_k needs both classes: usable folds whose genuine attempts are all
            # misses can pool none, and then Q_k is not estimable (no loss_k).
            if len(inner) >= cfg.min_inner_for_q and _two_classes(inner_y):
                q_k = cal.PavMap.fit(np.concatenate([z for z, _ in inner]), inner_y)
                floor = cal.CllrMin(z_k, y_k).value()
                for eps in cfg.epsilons:
                    loss = cal.cllr(q_k.llr(z_k, eps), y_k) - floor
                    losses.setdefault(_key(eps), {})[str(k)] = _num(loss)
                entry["q_k_blocks"] = len(q_k.starts)
            try:
                s_k, ys_k = self.comparison_cosines(self.held(k))
                c1_k = self.c1(t_k)
                c1_losses[str(k)] = _num(
                    cal.cllr(c1_k.llr(s_k), ys_k) - cal.CllrMin(s_k, ys_k).value()
                )
            except fm.Refused:
                pass
            entry["oof_quantiles"] = [_num(v) for v in np.percentile(z_k, [5, 25, 50, 75, 95])]
            outer[str(k)] = entry
            if progress:
                progress(f"fold {k}: done")
        calib: dict[str, Any] = {"folds_used": sorted(oof)}
        z = np.concatenate([oof[k][0] for k in sorted(oof)]) if oof else np.zeros(0)
        y = np.concatenate([oof[k][1] for k in sorted(oof)]) if oof else np.zeros(0, bool)
        # Q likewise: without both classes in the pooled oof scores, Q is not estimable.
        if len(oof) >= cfg.min_outer and _two_classes(y):
            q = cal.PavMap.fit(z, y)
            calib.update(
                {"status": "fitted", "q": q.as_dict(), "q_range": [float(z.min()), float(z.max())]}
            )
        else:
            calib["status"] = "Q not estimable"
        delta = {}
        for eps in cfg.epsilons:
            vals = [v for v in (losses.get(_key(eps)) or {}).values() if v is not None]
            delta[_key(eps)] = _num(np.mean(vals)) if len(vals) >= cfg.min_outer else None
        calib.update({"delta": delta, "loss_k": losses, "c1_loss_k": c1_losses})
        out.update({"outer": outer, "calibration": calib, "refusals": self.refusals})
        out["_oof_models"] = {
            k: fm.F1.from_dict(outer[str(k)]["f1"]) for k in oof
        }  # in memory only, for the precision projection
        return out


def precision(
    tables: dict[str, pa.Table],
    st: store.Store,
    xmap: dict[str, np.ndarray],
    fold_models: dict[int, fm.F1],
    cfg: Config,
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    """The training side of the precision projection, on population M (A110).

    The projection's validation-size step is deliberately not done here: it would
    need the validation split's number of people, which this step must not read.
    A separately approved step completes it before the appendix is frozen.
    """
    _, _, m, tm = fd.population_m(tables, xmap)
    if len(m) < 2:
        return {"status": "not estimable", "reason": "fewer than two people in M"}
    p1 = fd.P1(tm["P1"], st, m, xmap)
    it = p1.internal(np.ones(p1.n, bool))
    groups = p1.group[it.gen_rows]
    e2e = fd.failures(it.gen_s, groups, it.imp_s, cfg.fmr)
    finite = np.isfinite(it.gen_s)
    comp = fd.failures(it.gen_s[finite], groups[finite], it.imp_s, cfg.fmr)
    p2 = fd.p2_failures_blocked(tm["P2"], st, m, cfg.fmr)
    counts = {
        "P1_end_to_end": {"failures": e2e[0], "failing_people": common.people(e2e[1])},
        "P1_comparison": {"failures": comp[0], "failing_people": common.people(comp[1])},
        "P2_end_to_end": {
            "failures": p2["failures"],
            "failing_people": common.people(p2["failing_people"]),
        },
        "P2_comparison": {
            "failures": p2["failures_comparison"],
            "failing_people": common.people(p2["failing_people_comparison"]),
        },
    }
    out: dict[str, Any] = {
        "status": "training_side_only",
        "validation_size_step": "deferred (A110)",
        "training_people": common.people(len(m)),
        "counts": counts,
    }
    # out-of-fold paired D: each fold's internal comparisons scored by its fold model
    fold = np.array([thinning.fold_of(p) for p in p1.pids])
    parts_f, parts_b = [], []
    trainer = Trainer(p1, np.zeros((len(p1.acq), len(p1.col_group)), bool), cfg)
    for k, f1_k in sorted(fold_models.items()):
        it_k = p1.internal(fold == k)
        parts_f.append((it_k, *trainer.score(f1_k, it_k)))
        parts_b.append((it_k, it_k.gen_s, it_k.imp_s.astype(np.float64)))
    if not parts_f:
        out["oof_D"] = None
        return out

    def vd(parts):
        return fd.VerificationData(
            np.concatenate([g for _, g, _ in parts]),
            np.concatenate([p1.group[i.gen_rows] for i, _, _ in parts]),
            np.concatenate([m_ for _, _, m_ in parts]),
            [
                np.concatenate([p1.acq_group[i.imp_r] for i, _, _ in parts]),
                np.concatenate([p1.col_group[i.imp_c] for i, _, _ in parts]),
            ],
            p1.n,
        )

    weights = bootstrap.draws(p1.n, replicates, seed)
    a, a_reps = common.rate(vd(parts_f), cfg.fmr, weights)
    b, b_reps = common.rate(vd(parts_b), cfg.fmr, weights)
    d = common.estimate(None if a is None or b is None else a - b, a_reps - b_reps)
    out["oof_D"] = {"folds": sorted(fold_models), **d}
    ci = d.get("ci95") or {}
    if ci.get("low") is not None:
        out["training_half_width"] = _num((ci["high"] - ci["low"]) / 2)
    return out


# --------------------------------------------------------------------- training inputs (R1)

CODE_CONSTANTS = "the training configuration disagrees with the code constants"


def check_constants(tcfg: dict[str, Any]) -> None:
    """Refuse a configuration whose fitting constants differ from the code's."""
    f = tcfg["fit"]
    o, t, folds = f["optimiser"], f["thinning"], f["folds"]
    pairs = (
        (o["tolerance"], fm.TOL),
        (o["max_iterations"], fm.MAX_ITERATIONS),
        (o["eta_bound"], fm.ETA_BOUND),
        (o["log_b_bound"], fm.LOG_B_BOUND),
        (o["armijo"], fm.ARMIJO),
        (o["min_step"], fm.T_MIN),
        (tuple(o["mu_ladder"]), fm.MU_LADDER),
        (t["tail_share"], thinning.TAIL_SHARE),
        (t["keep_mod"], thinning.KEEP_MOD),
        (t["salt"], thinning.IMP_SALT),
        (folds["n"], thinning.N_FOLDS),
        (folds["salt"], thinning.FOLD_SALT),
        (f["model_selection"]["minimum_usable"], MIN_USABLE),
    )
    bad = [k for k, (a, b) in enumerate(pairs) if a != b]
    if bad:
        raise common.StudyError(f"{CODE_CONSTANTS} (item {bad[0]})")


def training_lists(
    private_root: Path, tcfg: dict[str, Any], lists: Sequence[str], *, require_pins: bool
) -> dict[str, dict[str, Any]]:
    """The training lists' P1 and P2 tables, read directly and checked (A110).

    No ``meta.json`` is read: a table is accepted only if its own content hash is
    the pinned one, and every P2 photo must be a P1 probe of the same person.
    """
    out: dict[str, dict[str, Any]] = {}
    for variant in lists:
        entry = tcfg["lists"].get(variant)
        if entry is None:
            raise common.StudyError(f"the training configuration has no list '{variant}'")
        tables, hashes = {}, {}
        for name in ("P1", "P2"):
            pinned = entry[f"{name.lower()}_sha256"]
            path = fe.list_path(private_root, entry["directory"], name)
            if not path.is_file():
                raise common.StudyError(f"no {name} table for the training list '{variant}'")
            table = pq.read_table(path)
            digest = protocols.content_hash(table)
            if require_pins and digest != pinned:
                raise common.StudyError(
                    f"the {name} table of the training list '{variant}' does not match its "
                    "pinned content hash (rebuilt, erased or edited since it was frozen)"
                )
            tables[name], hashes[name] = table, digest
        p1 = tables["P1"]
        probe_of = {
            r["image_id"]: r["pid"]
            for r in p1.select(["image_id", "pid", "side"]).to_pylist()
            if r["side"] == "probe"
        }
        for r in tables["P2"].select(["image_id", "pid"]).to_pylist():
            if probe_of.get(r["image_id"]) != r["pid"]:
                raise common.StudyError(
                    f"the P2 table of '{variant}' holds a photo that is not a P1 probe of the "
                    "same person; rebuild the training lists"
                )
        out[variant] = {**tables, "hashes": hashes, "directory": entry["directory"]}
    return out


def rq3_training_counts(
    p1_table: pa.Table, st: store.Store, feats: pa.Table, fmr: float
) -> dict[str, int] | None:
    """RQ3's four training counts, computed with RQ3's own unchanged code."""
    s = qs.p1_scores(p1_table, st)
    pop = rq3.population(s, feats)
    threshold = qs.list_threshold(s, fmr)
    if not threshold["estimable"] or not len(pop):
        return None
    y = qs.failures(pop.genuine, threshold["threshold"])
    return {
        "training_probes": len(pop),
        "training_people": len(set(pop.pid)),
        "training_failures": int(y.sum()),
        "training_failing_people": len({p for p, f in zip(pop.pid, y, strict=True) if f}),
        "eligible_probes": int(s.counts["eligible"]),
    }


EVIDENCE_FIELDS = (
    "training_probes",
    "training_people",
    "training_failures",
    "training_failing_people",
)


def _evidence_entry(entry: Any, key: str) -> dict[str, int]:
    """LOW-5: one rq3_training_evidence entry, refused unless it is a mapping of
    exactly the four count fields, each a plain integer (a bool is not one), so
    no field can be skipped by the exact comparison."""
    if not isinstance(entry, dict):
        raise common.StudyError(f"the RQ3 training evidence for {key} is not a mapping")
    if set(entry) != set(EVIDENCE_FIELDS):
        missing = sorted(set(EVIDENCE_FIELDS) - set(entry))
        extra = sorted(str(k) for k in set(entry) - set(EVIDENCE_FIELDS))
        raise common.StudyError(
            f"the RQ3 training evidence for {key} must hold exactly "
            f"{', '.join(EVIDENCE_FIELDS)} (missing: {', '.join(missing) or 'none'}; "
            f"extra: {', '.join(extra) or 'none'})"
        )
    wrong = [f for f in EVIDENCE_FIELDS if type(entry[f]) is not int]
    if wrong:
        raise common.StudyError(
            f"the RQ3 training evidence for {key} has non-integer counts: {', '.join(wrong)}"
        )
    return entry


def _nonzero(counts: dict[str, Any] | None) -> dict[str, int]:
    return {k: int(v) for k, v in (counts or {}).items() if v}


def training_store(
    private_root: Path,
    tcfg: dict[str, Any],
    pipeline: str,
    union: Sequence[fe.Item],
    feature_punches: set[str],
    *,
    require_pins: bool,
) -> tuple[store.Store, dict[str, Any]]:
    """One training-only store, verified by the fit itself (A110 fit_checks).

    Nothing R0 reported is trusted: file hashes, rows, manifests and counts are
    recomputed here from the store's own files and the training lists.
    """
    items = {i.image_id: (i.pid, i.role) for i in union}
    spec = tcfg["stores"][pipeline]
    directory = private_root / store.EMBEDDINGS_DIR / spec["directory"]
    if not store.is_complete(directory):
        raise common.StudyError(
            f"no training-only embedding store at '{spec['directory']}'; run 'fusion embed' first"
        )
    st = store.open_store(directory)
    meta = st.meta
    problems = []
    if meta.get("version") != fe.STORE_VERSION:
        problems.append("it has another store version")
    if meta.get("split") != tcfg["train_split"]:
        problems.append("it was not built on the training split")
    if meta.get("pipeline") != pipeline or meta.get("crops") != tcfg["stores"]["crops"]:
        problems.append("it belongs to another pipeline or crop source")
    if meta.get("model_sha256") != spec["weights_sha256"]:
        problems.append("its model_sha256 is not the pinned one")
    if meta.get("model") != spec["model"]:
        problems.append("it was built with another recogniser")
    expected_dim = fe.vembed.RECOGNIZERS[spec["model"]].dim
    if meta.get("dim") != st.vectors.shape[1] or st.vectors.shape[1] != expected_dim:
        problems.append(
            f"its dimension differs from the recogniser's ({expected_dim}) or from its record"
        )
    if require_pins:
        if meta.get("training_config_sha256") != tcfg["sha256"]:
            problems.append("it was built under another training configuration")
        pinned = {name: e["p1_sha256"] for name, e in sorted(tcfg["lists"].items())}
        if meta.get("source_lists") != pinned:
            problems.append("its source lists are not the pinned training lists")
    for name, file in (("index", store.INDEX_FILE), ("vectors", store.VECTORS_FILE)):
        if meta.get(f"{name}_sha256") != file_digest(directory / file):
            problems.append(f"its {name} file does not match its recorded hash")
    rows = st.index.to_pylist()
    if meta.get("rows") != len(rows) or len(rows) != st.vectors.shape[0]:
        problems.append("its row counts disagree")
    ids = [r["image_id"] for r in rows]
    if len(set(ids)) != len(ids) or ids != sorted(ids):
        problems.append("its image ids are not unique and ascending")
    wrong = sum(1 for r in rows if items.get(r["image_id"]) != (r["pid"], r["role"]))
    if wrong:
        problems.append(f"{wrong} row(s) do not match the training lists")
    present = set(ids)
    extra = present - set(items)
    if extra:
        problems.append(f"{len(extra)} row(s) are outside the training lists")
    missing_punch = sorted(
        i for i, (_, role) in items.items() if role == "punch" and i not in present
    )
    uncovered = [i for i in missing_punch if i in feature_punches]
    if uncovered:
        problems.append(f"{len(uncovered)} feature-complete training punch(es) have no vector")
    # Only a missing crop may explain a missing image: an unreadable or wrongly
    # shaped crop is unexpected (phase 3 verified every crop) and refuses.
    counts = meta.get("counts") or {}
    skipped = counts.get("skipped") or {}
    other = sorted(r for r, by_role in skipped.items() if r != "no_crop" and _nonzero(by_role))
    if other:
        problems.append(
            "R0 skipped training images for a reason other than a missing crop: " + ", ".join(other)
        )
    missing: dict[str, int] = {}
    for i, (_, role) in items.items():
        if i not in present:
            missing[role] = missing.get(role, 0) + 1
    if missing != _nonzero(skipped.get("no_crop")):
        problems.append("its missing images are not exactly the images R0 reported without a crop")
    embedded: dict[str, int] = {}
    for r in rows:
        embedded[r["role"]] = embedded.get(r["role"], 0) + 1
    if embedded != _nonzero(counts.get("embedded")):
        problems.append("its embedded counts disagree with its rows")
    requested: dict[str, int] = {}
    for _, role in items.values():
        requested[role] = requested.get(role, 0) + 1
    if requested != _nonzero(counts.get("requested")):
        problems.append("its requested counts disagree with the training lists")
    # Manifests recomputed here, not taken from the record.
    if meta.get("manifest_sha256") != fe.manifest_sha256(union):
        problems.append("its requested manifest differs from the training lists")
    embedded_items = [fe.Item(r["image_id"], r["pid"], r["role"]) for r in rows]
    if meta.get("embedded_manifest_sha256") != fe.manifest_sha256(embedded_items):
        problems.append("its embedded manifest differs from its rows")
    if meta.get("crops_hashed") != len(rows):
        problems.append("its crop-hash count differs from its rows")
    if not np.all(np.isfinite(np.asarray(st.vectors, np.float32))):
        problems.append("it holds a non-finite vector")
    if problems:
        raise common.StudyError(
            f"refusing the training store '{spec['directory']}': " + "; ".join(problems)
        )
    facts = {
        "directory": spec["directory"],
        "rows": len(rows),
        "vectors_sha256": meta.get("vectors_sha256"),
        "index_sha256": meta.get("index_sha256"),
        "model_sha256": meta.get("model_sha256"),
        "crops_sha256": meta.get("crops_sha256"),
        "manifest_sha256": meta.get("manifest_sha256"),
        "embedded_manifest_sha256": meta.get("embedded_manifest_sha256"),
        "implementation": meta.get("implementation"),
        "runtime": meta.get("runtime"),
        "skipped": (meta.get("counts") or {}).get("skipped"),
        "images_without_vector": len(items) - len(rows),
    }
    return st, facts


# Fields that must be identical in both training stores: same configuration,
# same images, same crop bytes, same code and libraries. Only the model, its
# vectors and its thread settings may differ.
SHARED_STORE_FIELDS = (
    "version",
    "training_config_sha256",
    "split",
    "crops",
    "source_lists",
    "manifest_sha256",
    "embedded_manifest_sha256",
    "crops_sha256",
    "crops_hashed",
    "counts",
    "implementation",
    "rows",
)


def compare_stores(stores: dict[str, store.Store]) -> None:
    """Refuse two training stores that were not built from the same inputs."""
    names = sorted(stores)
    first = stores[names[0]]
    first_rows = first.index.to_pylist()
    for name in names[1:]:
        other = stores[name]
        differs = [f for f in SHARED_STORE_FIELDS if other.meta.get(f) != first.meta.get(f)]
        if other.index.to_pylist() != first_rows:
            differs.append("index rows")
        if differs:
            raise common.StudyError(
                "the training stores were not built from the same inputs; they differ in: "
                + ", ".join(differs)
            )


def model_path(private_root: Path, pipeline: str, variant: str) -> Path:
    model, crops = benchmark.parse_pipeline(pipeline)
    if variant not in protocols.VARIANTS:
        raise common.StudyError(f"unknown list variant '{variant}'")
    return private_root / FUSION_DIR / MODELS_DIR / f"{store.key(model, crops)}__{variant}.json"


def _input_checks(plan, variant, meta, feats_meta, split) -> list[str]:
    cfg = plan["rq6"]["inputs"]
    problems = []
    want = cfg["features"]["tables"][f"features-{split}"]
    if feats_meta.get("sha256") != want:
        problems.append(f"features-{split} hash differs from the plan")
    if split == plan["train_split"]:
        name = "train" if variant == "raw" else f"train-{variant}"
        if (meta.get("hashes") or {}).get("P1") != cfg["train_lists"][name]:
            problems.append(f"training list {name} P1 hash differs from the plan")
    if variant != "raw":
        used = (meta.get("exclusions") or {}).get("sha256")
        if used != cfg["exclusions"][variant]:
            problems.append(f"{variant} exclusion list hash differs from the plan")
    return problems


def fit(
    private_root: Path,
    lists: Sequence[str] | None = None,
    *,
    split: str = "train",
    replicates: int | None = None,
    seed: int | None = None,
    require_input_hashes: bool = True,
    expected_counts: dict[str, dict[str, int]] | None = None,
    progress: Callable[[str], None] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """R1: fit and freeze every pipeline x list on the training split.

    Reads the training-only configuration, the training lists' P1 and P2 tables,
    the training feature table and the training-only stores - nothing else.
    """
    protocols.check_split(split)  # test refused before anything is read
    tcfg = plan_rq6.load_training()
    if split != tcfg["train_split"]:
        raise common.StudyError(f"RQ6 models are fitted on '{tcfg['train_split']}' only")
    check_constants(tcfg)
    cfg = Config.from_training(tcfg, **(config or {}))
    lists = list(lists or tcfg["lists"])
    replicates = replicates if replicates is not None else tcfg["bootstrap"]["replicates"]
    seed = seed if seed is not None else tcfg["bootstrap"]["seed"]
    pipes = list(tcfg["pipelines"])

    feats, feats_meta = qf.load(private_root, split)
    if feats_meta.get("version") != tcfg["features"]["version"]:
        raise common.StudyError("the training feature table has another feature version")
    if require_input_hashes and feats_meta.get("sha256") != tcfg["features"]["sha256"]:
        raise common.StudyError("the training feature table does not match its pinned hash")
    names = tuple(tcfg["features"]["names"])
    xmap = fd.complete_features(feats, names)

    unknown = [v for v in lists if v not in tcfg["lists"]]
    if unknown:
        raise common.StudyError(f"the training configuration has no list '{unknown[0]}'")
    # Every training list is read once (the stores cover all three), checked
    # against its pins, and reused for the image union.
    by_list = training_lists(
        private_root, tcfg, list(tcfg["lists"]), require_pins=require_input_hashes
    )
    union, union_facts = fe.training_union(
        private_root,
        tcfg,
        require_pins=require_input_hashes,
        tables={v: by_list[v]["P1"] for v in by_list},
    )
    feature_punches = {i.image_id for i in union if i.role == "punch" and i.image_id in xmap}
    stores, store_facts = {}, {}
    for pipeline in pipes:
        stores[pipeline], store_facts[pipeline] = training_store(
            private_root,
            tcfg,
            pipeline,
            union,
            feature_punches,
            require_pins=require_input_hashes,
        )
    compare_stores(stores)
    # RQ3's counts are reproduced at the frozen rate, never at a fitting override.
    rq3_fmr = float(tcfg["operating_point_fmr"])

    models: dict[str, Any] = {}
    for variant in lists:
        entry = by_list[variant]
        f_pids, f_table = fd.population_f(entry["P1"], xmap)
        for pipeline in pipes:
            st = stores[pipeline]
            key = f"{pipeline}/{variant}"
            counts = rq3_training_counts(entry["P1"], st, feats, rq3_fmr)
            if expected_counts is not None:  # an explicit mapping replaces the frozen one
                want = expected_counts.get(key)
            else:
                evidence = tcfg["rq3_training_evidence"]
                if require_input_hashes and key not in evidence:
                    # fail closed: a missing entry must never skip the count check
                    raise common.StudyError(
                        f"the training configuration has no RQ3 training evidence for {key}"
                    )
                want = _evidence_entry(evidence[key], key) if require_input_hashes else None
            if want is not None:
                if counts is None:
                    raise common.StudyError(f"cannot reproduce RQ3's training counts for {key}")
                differs = {k: (counts.get(k), v) for k, v in want.items() if counts.get(k) != v}
                if differs:
                    raise common.StudyError(
                        f"the training store does not reproduce RQ3's frozen counts for {key}: "
                        + ", ".join(f"{k} {a} != {b}" for k, (a, b) in sorted(differs.items()))
                    )
            p1 = fd.P1(f_table, st, f_pids, xmap)
            keep = thinning.keep_matrix(p1.acq_image, p1.col_pid)
            body = Trainer(p1, keep, cfg).train(progress)
            fold_models = body.pop("_oof_models")
            body["precision"] = precision(
                entry, st, xmap, fold_models, cfg, replicates=replicates, seed=seed
            )
            body["rq3_training_counts"] = {
                k: (common.people(v) if "people" in k else v) for k, v in (counts or {}).items()
            }
            payload = {
                "version": MODEL_VERSION,
                "training_config_sha256": tcfg["sha256"],
                "pipeline": pipeline,
                "list": variant,
                "split": split,
                "features": list(names),
                # F9: the values actually used, inside the model's own hash; a study
                # with an approved appendix refuses any other than the plan's.
                "bootstrap": {"unit": "identity", "replicates": int(replicates), "seed": int(seed)},
                "inputs": {
                    "features_version": feats_meta.get("version"),
                    "features_sha256": feats_meta.get("sha256"),
                    "protocols": entry["hashes"],
                    "store": store_facts[pipeline],
                },
                "population": {
                    "people": common.people(len(f_pids)),
                    "punches_without_features": int(
                        sum(1 for i in fd.probe_images(entry["P1"]) if i not in xmap)
                    ),
                },
                **_clean(body),
            }
            payload["sha256"] = qm.canonical_hash(payload)
            rq3.write_model(model_path(private_root, pipeline, variant), payload)
            models[key] = payload
            if progress:
                progress(f"rq6 fit {key}: done")
    proposal = appendix_proposal(tcfg, models, union_facts)
    write_proposal(private_root / FUSION_DIR / PROPOSAL_FILE, proposal)
    return {
        "training_config_sha256": tcfg["sha256"],
        "split": split,
        "stores": {p: store_facts[p]["vectors_sha256"] for p in pipes},
        "models": {
            k: {
                "sha256": p["sha256"],
                "final": p["final"]["status"],
                "lambda": p["final"].get("lambda"),
                "delta": p["calibration"]["delta"],
                "refusals": len(p["refusals"]),
            }
            for k, p in models.items()
        },
        "appendix_proposal": f"{FUSION_DIR}/{PROPOSAL_FILE}",
        "precision_projection": "training side only; the validation-size step is deferred (A110)",
    }


def _clean(v: Any) -> Any:
    """JSON-safe copy: numpy to Python, non-finite floats to None."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    if isinstance(v, np.bool_ | bool):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, float | np.floating):
        return float(v) if np.isfinite(v) else None
    return v


def write_proposal(path: Path, proposal: dict[str, Any]) -> bool:
    """F12: write the appendix proposal once (0600). True if written, False if an
    identical one exists. A different one is never replaced or merged: refused for
    the owner. The file appears atomically and only if no file has that name (a
    hard link from a fresh draft), so a concurrent writer cannot be overwritten."""
    data = json.dumps(proposal, indent=2, sort_keys=True).encode()
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise common.StudyError("the appendix proposal path is not a regular file")
    if path.exists():
        if path.read_bytes() == data:
            return False
        raise common.StudyError(
            "a different appendix proposal exists; it is never replaced. Owner decision:"
            " move it aside (fusion-rejected/<UTC>/), never delete it (PHASE_09 §14.11)"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(path.name + ".tmp")
    try:
        fd = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        raise common.StudyError(
            "a proposal draft from an interrupted fit exists; owner decision: move it aside"
            " (PHASE_09 §14.11)"
        ) from None
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(draft, path)  # fails if the name exists: never an overwrite
    except FileExistsError:
        raise common.StudyError("an appendix proposal appeared meanwhile; owner decision") from None
    finally:
        draft.unlink(missing_ok=True)
    return True


def appendix_proposal(
    tcfg: dict[str, Any], models: dict[str, Any], union_facts: dict[str, Any]
) -> dict[str, Any]:
    """Proposed appendix sections for owner review; the appendix itself is not touched.

    ``plan`` is the plan hash **pinned in code** (``plan_rq6.PLAN_SHA256``), not a
    value read from the plan file, so the proposal can be copied into the
    appendix without this step opening a plan.
    """

    def section(fn, status="complete"):
        return {"status": status, "values": {k: _clean(fn(p)) for k, p in models.items()}}

    return {
        "note": "proposal from 'fusion fit'; the owner reviews it before anything is copied",
        "status": "proposed",
        "plan": plan_rq6.PLAN_SHA256,
        "training_config": tcfg["sha256"],
        "training_union": _clean(union_facts),
        "models_proposed": sorted(models),
        "precision_projection": {
            **section(lambda p: p["precision"], status="training_side_only"),
            "validation_size_step": "deferred: needs a separately approved step (A110)",
        },
        "delta": section(
            lambda p: {"delta": p["calibration"]["delta"], "loss_k": p["calibration"]["loss_k"]}
        ),
        "q_maps": section(
            lambda p: {
                "status": p["calibration"]["status"],
                "blocks": len((p["calibration"].get("q") or {}).get("starts", [])),
                "range": p["calibration"].get("q_range"),
                "folds_used": p["calibration"]["folds_used"],
            }
        ),
        "thinning": section(lambda p: p["final"].get("thinning")),
        "folds": section(lambda p: p["folds"]),
        "fits": section(
            lambda p: {
                "final": p["final"]["status"],
                "lambda": p["final"].get("lambda"),
                "fit": (p["final"].get("f1") or {}).get("fit"),
                "refusals": p["refusals"],
                "rq3_training_counts": p["rq3_training_counts"],
                "store": p["inputs"]["store"],
                "bootstrap": p.get("bootstrap"),
            }
        ),
        "models": section(lambda p: p["sha256"]),
    }


# --------------------------------------------------------------------- validation


def load_model(private_root, pipeline, variant, plan, appendix) -> dict[str, Any]:
    path = model_path(private_root, pipeline, variant)
    if not path.is_file():
        raise common.StudyError(f"no frozen RQ6 model for {pipeline} on {variant}; fit first")
    payload = json.loads(path.read_text())
    problems = []
    if payload.get("sha256") != qm.canonical_hash(payload):
        problems.append("its content does not match its hash")
    # LOW-1: the F1 coefficients follow the fit's feature order; R3 builds features
    # in feature_names() order, so the whole stored sequence must equal it.
    stored = payload.get("features")
    if not (isinstance(stored, list) and all(isinstance(n, str) for n in stored)):
        problems.append("its feature order is missing or malformed")
    elif tuple(stored) != feature_names():
        problems.append("its feature order differs from the RQ3 M-primary features")
    pinned = plan["rq6"]["inputs"]["embeddings"]["training_config"]["sha256"]
    if payload.get("training_config_sha256") != pinned:
        problems.append("it was fitted under another RQ6 training configuration")
    if payload.get("split") != plan["train_split"]:
        problems.append("it was not fitted on the training split")
    if payload.get("version") != MODEL_VERSION:
        problems.append("it has another model version")
    if payload.get("list") != variant or payload.get("pipeline") != pipeline:
        problems.append("it belongs to another pipeline or list")
    if appendix is not None:
        # F9: an approved study uses only models fitted with the plan's bootstrap
        pinned_boot = {
            "unit": "identity",
            "replicates": plan["bootstrap"]["replicates"],
            "seed": plan["bootstrap"]["seed"],
        }
        if payload.get("bootstrap") != pinned_boot:
            problems.append("it was not fitted with the plan's bootstrap replicates and seed")
        key = f"{pipeline}/{variant}"
        if ((appendix.get("models") or {}).get("values") or {}).get(key) != payload.get("sha256"):
            problems.append("its hash is not the one the approved appendix lists")
        delta = (((appendix.get("delta") or {}).get("values") or {}).get(key) or {}).get("delta")
        if delta != payload["calibration"]["delta"]:
            problems.append("its delta differs from the approved appendix")
    if problems:
        raise common.StudyError("refusing the frozen RQ6 model: " + "; ".join(problems))
    return payload


GATE_LEVELS = ("end_to_end", "comparison")
GATE_QUANTITIES = ("cross_quality_fnmr", "same_quality_fnmr", "ratio", "difference")
GATE_DECIMALS = 6


def gate_numbers(entry: dict[str, Any]) -> dict[str, float | None]:
    """The values the frozen gate compares: value and 95 % bounds, rounded to 6 decimals."""
    out: dict[str, float | None] = {}
    for level in GATE_LEVELS:
        for quantity in GATE_QUANTITIES:
            e = (entry.get(level) or {}).get(quantity) or {}
            ci = e.get("ci95") or {}
            for part, v in (
                ("value", e.get("value")),
                ("low", ci.get("low")),
                ("high", ci.get("high")),
            ):
                out[f"{level}/{quantity}/{part}"] = (
                    None if v is None else round(float(v), GATE_DECIMALS)
                )
    return out


def gate_mismatches(mine: dict[str, Any], theirs: dict[str, Any]) -> list[str]:
    a, b = gate_numbers(mine), gate_numbers(theirs)
    return [k for k in a if a[k] != b[k]]


def reproduction_gate(private_root, tables_by_list, stores, plan, reference) -> dict[str, Any]:
    """Phase-7 RQ1 code on population A must reproduce the pinned reference.

    Frozen rule (plan_rq6.yaml, A109): for every pipeline and list, both levels,
    the value and 95 % low and high bounds of cross-quality FNMR, same-quality
    FNMR, ratio and difference must be equal at 6 decimals, recomputed with the
    reference run's own replicates and seed. Any difference stops the study.
    """
    name, digest = reference
    path = private_root / common.RUNS_DIR / name / "metrics.json"
    if not path.is_file():
        raise common.StudyError("the phase-7 RQ1 reference run is missing")
    import hashlib

    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise common.StudyError("the phase-7 RQ1 reference file differs from its pinned hash")
    ref = json.loads(data)
    p7 = phase7_plan.load()
    reps, seed = ref["bootstrap"]["replicates"], ref["bootstrap"]["seed"]
    checked = []
    for variant, tables in tables_by_list.items():
        result = cross_quality.evaluate(tables, stores, p7, replicates=reps, seed=seed)
        for pipeline in stores:
            theirs = ((ref.get("results") or {}).get(variant) or {}).get("pipelines", {})
            if pipeline not in theirs:
                raise common.StudyError(
                    f"reproduction gate failed: the reference has no {pipeline} on {variant}"
                )
            bad = gate_mismatches(result["pipelines"][pipeline], theirs[pipeline])
            if bad:
                raise common.StudyError(
                    f"reproduction gate failed: phase-7 RQ1 differs for {pipeline} on "
                    f"{variant} ({', '.join(bad[:4])})"
                )
            checked.append(f"{pipeline}/{variant}")
    return {
        "reference_run": name,
        "reference_sha256": digest,
        "rule": "value and 95 % bounds, 6 decimals",
        "matched": checked,
    }


def _below_zero(entry) -> str:
    return common.interval_verdict(entry, supported_high=0.0, not_low=0.0)


def _within(entry, delta) -> str:
    ci = entry.get("ci95") or {}
    if delta is None or entry.get("value") is None or ci.get("low") is None:
        return common.INCONCLUSIVE
    if ci["high"] <= delta:
        return common.SUPPORTED
    if ci["low"] > delta:
        return common.NOT_SUPPORTED
    return common.INCONCLUSIVE


def _cllr_reps(llrs, y, gw, iw, weights, floor_obj) -> tuple[dict, np.ndarray]:
    """Per replicate: Cllr of every LLR array and one Cllr_min (shared identity draws)."""
    out_c = {k: np.full(len(weights), np.nan) for k in llrs}
    out_m = np.full(len(weights), np.nan)
    for r, w in enumerate(weights):
        cw = np.r_[w[gw], w[iw[0]] * w[iw[1]]].astype(np.float64)
        for k, llr in llrs.items():
            out_c[k][r] = cal.cllr(llr, y, cw)
        out_m[r] = floor_obj.value(cw)
    return out_c, out_m


def evaluate_list(tables, st, payload, xmap, cfg: Config, *, replicates: int, seed: int):
    """One pipeline on one validation list (no file I/O)."""
    _, a_probes, m, tm = fd.population_m(tables, xmap)
    pos = st.positions()
    acquired = [i for i in a_probes if i in pos]
    missing = sum(1 for i in acquired if i not in xmap)
    out: dict[str, Any] = {
        "people_M": common.people(len(m)),
        "punches_without_features": missing,
        "missing_share": _num(missing / len(acquired)) if acquired else None,
    }
    flags = []
    if acquired and missing / len(acquired) > cfg.missing_share:
        flags.append("more than 1 % of acquired punches lack features")
    if payload["final"]["status"] != "fitted":
        flags.append("F1_final refused")
    if len(m) < 2:
        out.update(
            {"H6a": {"verdict": common.INCONCLUSIVE}, "H6b": {"verdict": common.INCONCLUSIVE}}
        )
        out["flags"] = flags + ["fewer than two people in M"]
        return out
    p1 = fd.P1(tm["P1"], st, m, xmap)
    p2 = fd.P2(tm["P2"], st, m, xmap)
    it = p1.internal(np.ones(p1.n, bool))
    g_groups = p1.group[it.gen_rows]
    weights = bootstrap.draws(p1.n, replicates, seed)
    fmr = cfg.fmr

    def gate(gen, groups, imp):
        n_fail, n_people = fd.failures(gen, groups, imp, fmr)
        ok = n_fail >= cfg.min_failures and n_people >= cfg.min_failing_people
        return {"failures": n_fail, "failing_people": common.people(n_people), "met": ok}

    u7 = {"P1": gate(it.gen_s, g_groups, it.imp_s), "P2": gate(p2.gen_s, p2.gen_group, p2.imp_s)}
    out["genuine_failure_minimum"] = u7
    # A139 (3), descriptive: comparison-level B0 counts (genuine_failure_minimum.
    # reported) and the genuine attempts H6b leaves out as acquisition or enrolment
    # failures (h6b_calibration.score). They gate nothing; the gate above is end to end.
    p1_fin, p2_fin = np.isfinite(it.gen_s), np.isfinite(p2.gen_s)

    def counts(gen, groups, imp):
        # fd.failures' rule, inlined so that fd.failures stays the gate's alone
        t = fd.point_threshold(imp, fmr)
        fail = np.zeros(len(gen), bool) if t is None else gen.astype(np.float32) <= np.float32(t)
        n_people = len(set(np.asarray(groups)[fail].tolist()))
        return {"failures": int(fail.sum()), "failing_people": common.people(n_people)}

    desc: dict[str, Any] = {
        "role": "descriptive; decides no verdict, estimability or phase-10 quantity (A139)",
        "failure_counts_comparison_level": {
            "P1": counts(it.gen_s[p1_fin], g_groups[p1_fin], it.imp_s),
            "P2": counts(p2.gen_s[p2_fin], p2.gen_group[p2_fin], p2.imp_s),
        },
        "h6b_excluded_genuine": {
            "P1": int((~p1_fin).sum()),
            "P2": int((~p2_fin).sum()),
        },
    }
    rates: dict[str, Any] = {}

    def rate(name, vd):
        rates[name] = common.rate(vd, fmr, weights)
        return rates[name]

    b0_p1 = rate("B0_P1", p1.verification(it, it.gen_s, it.imp_s))
    b0_p2 = rate("B0_P2", p2.verification(p2.gen_s, p2.imp_s))
    fitted = payload["final"]["status"] == "fitted"
    if fitted:
        f1 = fm.F1.from_dict(payload["final"]["f1"])
        off, eta = f1.parts(p1.x)
        out["validation_eta_over_bound"] = int((np.abs(eta) > fm.ETA_BOUND).sum())
        mult = np.exp(eta)
        gen_z = np.full(len(it.gen_rows), fd.MISS)
        fin = np.isfinite(it.gen_s)
        gp = p1.acq_pos[it.gen_rows[fin]]
        gen_z[fin] = off[gp] + mult[gp] * it.gen_s[fin]
        imp_z = off[it.imp_r] + mult[it.imp_r] * it.imp_s.astype(np.float64)
        p2_gen = np.full(len(p2.gen_s), fd.MISS)
        p2_gen[p2_fin] = f1.z_pair(p2.gen_s[p2_fin], p2.x[p2.gi[p2_fin]], p2.x[p2.gj[p2_fin]])
        p2_imp = f1.z_pair(p2.imp_s, p2.x[p2.ii], p2.x[p2.ij])
        if not (np.all(np.isfinite(imp_z)) and np.all(np.isfinite(gen_z[fin]))):
            flags.append("non-finite F1 score")
        f1_p1 = rate("F1_P1", p1.verification(it, gen_z, imp_z))
        f1_p2 = rate("F1_P2", p2.verification(p2_gen, p2_imp))
        z_all = np.r_[gen_z[fin], imp_z]
        out["float32_merges"] = int(
            len(np.unique(z_all)) - len(np.unique(z_all.astype(np.float32)))
        )
        out["validation_quantiles"] = [_num(v) for v in np.percentile(z_all, [5, 25, 50, 75, 95])]
    # ---- H6a
    h6a: dict[str, Any] = {"population": "M, P1, end to end"}
    if fitted and b0_p1[0] is not None and f1_p1[0] is not None:
        d_reps = f1_p1[1] - b0_p1[1]
        h6a["D"] = common.estimate(f1_p1[0] - b0_p1[0], d_reps)
        h6a["fnmr_B0"] = common.estimate(*b0_p1)
        h6a["fnmr_F1"] = common.estimate(*f1_p1)
    if flags or not u7["P1"]["met"] or "D" not in h6a:
        h6a["verdict"] = common.INCONCLUSIVE
        h6a["reason"] = "; ".join(flags) or (
            "genuine-failure minimum not met" if not u7["P1"]["met"] else "not estimable"
        )
    else:
        h6a["verdict"] = _below_zero(h6a["D"])
    out["H6a"] = h6a
    # ---- gap quantities (phase-10 inputs; no verdict)
    gap: dict[str, Any] = {}
    if fitted and None not in (b0_p1[0], b0_p2[0], f1_p1[0], f1_p2[0]):
        g_b0 = b0_p1[1] - b0_p2[1]
        g_f1 = f1_p1[1] - f1_p2[1]
        gap["G_B0"] = common.estimate(b0_p1[0] - b0_p2[0], g_b0)
        gap["G_F1"] = common.estimate(f1_p1[0] - f1_p2[0], g_f1)
        gap["dP1"] = common.estimate(f1_p1[0] - b0_p1[0], f1_p1[1] - b0_p1[1])
        gap["dP2"] = common.estimate(f1_p2[0] - b0_p2[0], f1_p2[1] - b0_p2[1])
        # genuine_failure_minimum.applies_to: G_B0 and G_F1 need the P1 and the P2
        # count; an inconclusive list (flags) estimates neither. dP1, dP2 descriptive.
        why = [f"genuine-failure minimum not met ({k})" for k in ("P1", "P2") if not u7[k]["met"]]
        why += flags
        gap["estimable"] = not why
        if why:
            gap["not_estimable"] = "G_B0 and G_F1 not estimable: " + "; ".join(why)
        ci = gap["G_B0"]["ci95"] or {}
        if not (u7["P1"]["met"] and u7["P2"]["met"]):
            gap["applicable"] = False
            gap["status"] = NOT_APPLICABLE + ": genuine-failure minimum not met"
        elif ci.get("low") is not None and ci["low"] > 0:
            gap["applicable"] = True
            gb, gf = gap["G_B0"]["value"], gap["G_F1"]["value"]
            gap["L"] = common.estimate(gf - 0.5 * gb, g_f1 - 0.5 * g_b0)
            ok = np.isfinite(g_b0) & np.isfinite(g_f1) & (g_b0 > 0)
            r_reps = np.where(ok, (g_b0 - g_f1) / np.where(ok, g_b0, 1.0), np.nan)
            gap["R_descriptive"] = {
                **common.estimate((gb - gf) / gb if gb else None, r_reps),
                "replicates_without_R": int((~ok).sum()),
            }
        else:
            gap["applicable"] = False
            below = ci.get("high") is not None and ci["high"] < 0
            gap["status"] = NOT_APPLICABLE + (
                ": cross-quality matching is not harder" if below else ""
            )
        dp2 = (gap["dP2"].get("ci95") or {}).get("low")
        gap["transfer_flag"] = bool(dp2 is not None and dp2 > 0)
    elif fitted:
        # A139 (7), gap.components "always reported": dP1 and dP2 each whenever its
        # own two rates are estimable, even when another rate is not (descriptive).
        if b0_p1[0] is not None and f1_p1[0] is not None:
            gap["dP1"] = common.estimate(f1_p1[0] - b0_p1[0], f1_p1[1] - b0_p1[1])
        if b0_p2[0] is not None and f1_p2[0] is not None:
            gap["dP2"] = common.estimate(f1_p2[0] - b0_p2[0], f1_p2[1] - b0_p2[1])
        if gap:
            gap["role"] = PARTIAL_GAP_ROLE
    out["gap"] = gap
    # ---- H6b (comparison level, calibration path)
    h6b: dict[str, Any] = {"population": "M, P1, comparison level"}
    calib = payload["calibration"]
    delta = calib["delta"].get(_key(cfg.epsilon))
    if fitted and calib.get("status") == "fitted":
        q = cal.PavMap.from_dict(calib["q"])
        y = np.r_[np.ones(int(fin.sum()), bool), np.zeros(len(imp_z), bool)]
        gw = g_groups[fin]
        iw = (p1.acq_group[it.imp_r], p1.col_group[it.imp_c])
        floor = cal.CllrMin(z_all, y)
        h6b["outside_q_range"] = q.outside_range(z_all, calib["q_range"][1])
        llrs = {eps: q.llr(z_all, eps) for eps in cfg.epsilons}
        c_reps, m_reps = _cllr_reps(llrs, y, gw, iw, weights, floor)
        for eps in cfg.epsilons:
            point = cal.cllr(llrs[eps], y) - floor.value()
            entry = common.estimate(point, c_reps[eps] - m_reps)
            entry["delta"] = calib["delta"].get(_key(eps))
            h6b[f"cllr_cal@{_key(eps)}"] = entry
        main = h6b[f"cllr_cal@{_key(cfg.epsilon)}"]
        h6b["cllr"] = _num(cal.cllr(q.llr(z_all, cfg.epsilon), y))
        h6b["cllr_min"] = _num(floor.value())
        h6b["raw_logistic_cllr"] = _num(cal.cllr(z_all, y))
        h6b["reliability"] = _clean(cal.reliability(q.llr(z_all, cfg.epsilon), y))
        p2y = np.r_[np.ones(int(p2_fin.sum()), bool), np.zeros(len(p2_imp), bool)]
        p2z = np.r_[p2_gen[p2_fin], p2_imp]
        p2_floor = cal.CllrMin(p2z, p2y)
        p2_llr = q.llr(p2z, cfg.epsilon)
        h6b["P2_cllr_cal_transfer"] = _num(cal.cllr(p2_llr, p2y) - p2_floor.value())
        # A139 (4), descriptive: the same point with its 95 % interval from the
        # shared draws (h6b_calibration.cllr_cal); P2 decides nothing.
        p2_c, p2_m = _cllr_reps(
            {"q": p2_llr},
            p2y,
            p2.gen_group[p2_fin],
            (p2.imp_groups[0], p2.imp_groups[1]),
            weights,
            p2_floor,
        )
        h6b["P2_cllr_cal_transfer_estimate"] = {
            **common.estimate(cal.cllr(p2_llr, p2y) - p2_floor.value(), p2_c["q"] - p2_m),
            "role": "descriptive (transfer)",
        }
        c1 = fm.C1.from_dict(payload["final"]["c1"])
        s_all = np.r_[it.gen_s[fin], it.imp_s.astype(np.float64)]
        h6b["C1_cllr_cal"] = _num(cal.cllr(c1.llr(s_all), y) - cal.CllrMin(s_all, y).value())
        # A139 (5), descriptive: C1 on P2, as C1 on P1 above (point).
        p2_s = np.r_[p2.gen_s[p2_fin], p2.imp_s.astype(np.float64)]
        h6b["C1_P2_cllr_cal"] = _num(cal.cllr(c1.llr(p2_s), p2y) - cal.CllrMin(p2_s, p2y).value())
        h6b["C1_P2_cllr_cal_role"] = C1_P2_ROLE
        h6b["verdict"] = _within(main, delta) if not flags else common.INCONCLUSIVE
    else:
        h6b["verdict"] = common.INCONCLUSIVE
        h6b["reason"] = "Q not estimable or F1_final refused"
    if delta is None:
        h6b["verdict"] = common.INCONCLUSIVE
        h6b["reason"] = "delta not estimable"
    h6b["delta"] = delta
    out["H6b"] = h6b
    # ---- descriptive: comparison level, C1 invariance, population F
    if fitted:
        iw = (p1.acq_group[it.imp_r], p1.col_group[it.imp_c])
        b0c = fd.VerificationData(it.gen_s[fin], g_groups[fin], it.imp_s, list(iw), p1.n)
        f1c = fd.VerificationData(gen_z[fin], g_groups[fin], imp_z, list(iw), p1.n)
        key = common.fnmr_key(fmr)
        desc["comparison_level_P1"] = {
            "B0": _num(b0c.summary((fmr,))[key]),
            "F1": _num(f1c.summary((fmr,))[key]),
        }
        # A139 (2): H6a's D at comparison level on M, paired over the shared draws.
        b0c_rate, f1c_rate = common.rate(b0c, fmr, weights), common.rate(f1c, fmr, weights)
        d_point = None if b0c_rate[0] is None or f1c_rate[0] is None else f1c_rate[0] - b0c_rate[0]
        desc["H6a_D_comparison_level"] = {
            "population": "M, P1, comparison level",
            **common.estimate(d_point, f1c_rate[1] - b0c_rate[1]),
        }
        c1 = fm.C1.from_dict(payload["final"]["c1"])
        c1_gen, c1_imp = c1.llr(it.gen_s), c1.llr(it.imp_s)
        c1_vd = p1.verification(it, c1_gen, c1_imp)
        lost = _lost(np.r_[c1_gen[fin], c1_imp])
        desc["c1_invariance"] = {
            "P1_end_to_end": {
                "C1": _num(c1_vd.summary((fmr,))[key]),
                "B0": _num(b0_p1[0]),
                "difference": _diff(c1_vd.summary((fmr,))[key], b0_p1[0]),
                "distinct_scores_lost_to_ties": lost,
            },
            "distinct_scores_lost_to_float32": int(lost),
        }
        # A139 (1): the other three cells of c1_invariance_check (point only, M),
        # C1 and B0 through the same VerificationData construction.
        c1_p2g, c1_p2i = c1.llr(p2.gen_s), c1.llr(p2.imp_s)
        p2_lost = _lost(np.r_[c1_p2g[p2_fin], c1_p2i])
        p2g = p2.gen_group[p2_fin]
        cells = {
            "P1_comparison": (
                fd.VerificationData(c1_gen[fin], g_groups[fin], c1_imp, list(iw), p1.n),
                b0c,
                lost,
            ),
            "P2_end_to_end": (
                p2.verification(c1_p2g, c1_p2i),
                p2.verification(p2.gen_s, p2.imp_s),
                p2_lost,
            ),
            "P2_comparison": (
                fd.VerificationData(c1_p2g[p2_fin], p2g, c1_p2i, list(p2.imp_groups), p2.n),
                fd.VerificationData(p2.gen_s[p2_fin], p2g, p2.imp_s, list(p2.imp_groups), p2.n),
                p2_lost,
            ),
        }
        for name, (c1v, b0v, n_lost) in cells.items():
            c1f, b0f = c1v.summary((fmr,))[key], b0v.summary((fmr,))[key]
            desc["c1_invariance"][name] = {
                "C1": _num(c1f),
                "B0": _num(b0f),
                "difference": _diff(c1f, b0f),
                "distinct_scores_lost_to_ties": n_lost,
            }
    out["descriptive"] = desc
    out["flags"] = flags
    return out


def run(
    private_root: Path,
    split: str | None = None,
    lists: Sequence[str] | None = None,
    *,
    replicates: int | None = None,
    seed: int | None = None,
    require_final: bool = True,
    require_appendix: bool = True,
    require_input_hashes: bool = True,
    reference: tuple[str, str] | None = None,
    progress: Callable[[str], None] | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    plan = plan_rq6.load()
    split = split or plan["split"]
    protocols.check_split(split)
    if split != plan["split"]:
        raise common.StudyError(f"study rq6 runs on '{plan['split']}' only")
    appendix = plan_rq6.require_appendix() if require_appendix else None
    if require_final:
        common.require_phase6_final(private_root)
    cfg = Config.from_plan(plan, **(config or {}))
    lists = list(lists or plan["rq6"]["lists"]["report"])
    replicates = replicates if replicates is not None else plan["bootstrap"]["replicates"]
    seed = seed if seed is not None else plan["bootstrap"]["seed"]
    gate_cfg = plan["rq6"]["reproduction_gate"]
    reference = reference or (gate_cfg["reference_run"], gate_cfg["reference_metrics_sha256"])
    feats, feats_meta = qf.load(private_root, split)
    names = feature_names()
    xmap = fd.complete_features(feats, names)
    pipes = [plan["rq6"]["pipelines"]["primary"], plan["rq6"]["pipelines"]["secondary"]]
    stores = common.open_stores(private_root, pipes)
    tables_by_list, inputs = {}, {}
    for variant in lists:
        tables, meta = common.load_list(private_root, split, variant, require_final=require_final)
        problems = _input_checks(plan, variant, meta, feats_meta, split)
        if require_input_hashes and problems:
            raise common.StudyError("refusing to run: " + "; ".join(problems))
        tables_by_list[variant] = tables
        inputs[variant] = {"protocols": meta.get("hashes"), "exclusions": meta.get("exclusions")}
    payloads = {
        (p, v): load_model(private_root, p, v, plan, appendix) for p in pipes for v in lists
    }
    # The models must still match the training inputs they were fitted on: an
    # erasure ('forget') changes the training lists and features, so refit first.
    tcfg = plan_rq6.load_training()
    _, train_feats = qf.load(private_root, tcfg["train_split"])
    current = training_lists(private_root, tcfg, lists, require_pins=False)
    for v in lists:
        for p in pipes:
            used = payloads[(p, v)]["inputs"]
            if (
                used.get("features_sha256") != train_feats.get("sha256")
                or used.get("protocols") != current[v]["hashes"]
            ):
                raise common.StudyError(
                    f"the training inputs of the {p} model on {v} changed since the fit "
                    "(e.g. an erasure); rebuild the features and lists, then refit"
                )
    gate = reproduction_gate(private_root, tables_by_list, stores, plan, reference)
    if progress:
        progress("reproduction gate: matched")
    results: dict[str, Any] = {}
    for variant in lists:
        results[variant] = {}
        for p in pipes:
            results[variant][p] = evaluate_list(
                tables_by_list[variant],
                stores[p],
                payloads[(p, variant)],
                xmap,
                cfg,
                replicates=replicates,
                seed=seed,
            )
            if progress:
                progress(f"rq6 {p} {variant}: done")
    decide = plan["rq6"]["lists"]["decide"]
    verdicts = {}
    for p in pipes:
        by_list = {}
        for v in lists:
            r = results[v][p]
            a, b = r["H6a"]["verdict"], r["H6b"]["verdict"]
            by_list[v] = (
                common.SUPPORTED
                if a == b == common.SUPPORTED
                else common.NOT_SUPPORTED
                if common.NOT_SUPPORTED in (a, b)
                else common.INCONCLUSIVE
            )
        verdicts[p] = {"by_list": by_list, **common.combine(by_list, decide)}
    metrics = {
        **common.run_header(plan, "rq6", split, lists, replicates=replicates, seed=seed),
        "question": plan["rq6"]["question"],
        "hypothesis": plan["rq6"]["hypothesis"],
        "inputs": {"features_sha256": feats_meta.get("sha256"), "lists": inputs},
        "appendix_sha256": None if appendix is None else appendix["sha256"],
        "models": {f"{p}/{v}": pl["sha256"] for (p, v), pl in payloads.items()},
        "reproduction_gate": gate,
        "results": results,
        "verdict": {"pipeline": pipes[0], **verdicts[pipes[0]]},
        "secondary_verdict": {"pipeline": pipes[1], **verdicts[pipes[1]]},
        "phase10_inputs": phase10_inputs(plan, results),
    }
    metrics = _clean(metrics)
    name = common.write_run(private_root, "rq6", split, metrics, render(metrics))
    return name, metrics


def phase10_inputs(plan: dict[str, Any], results: dict[str, Any]) -> dict[str, Any]:
    """Conditions 1 and 2 of the development plan section 7, ArcFace, both clean lists."""
    cfg = plan["rq6"]["phase10_inputs"]
    model = cfg["model"].split()[0]
    decide = plan["rq6"]["lists"]["decide"]
    rows = {v: (results.get(v) or {}).get(model) or {} for v in decide}
    gaps = {v: r.get("gap") or {} for v, r in rows.items()}
    # a quantity not estimable (genuine-failure minimum) or a list inconclusive
    # (flags) leaves a condition "not established" (phase10_inputs.not_established)
    estimable = all(
        g.get("estimable") is True and not rows[v].get("flags") for v, g in gaps.items()
    )

    def low(entry):
        return ((entry or {}).get("ci95") or {}).get("low")

    c1 = [low(g.get("G_F1")) for g in gaps.values()]
    cond1 = "met" if estimable and all(v is not None and v > 0 for v in c1) else "not established"
    if all(g.get("applicable") for g in gaps.values()):
        c2v = [low(g.get("L")) for g in gaps.values()]
        ok = estimable and all(v is not None and v > 0 for v in c2v)
        cond2 = "met" if ok else "not established"
    else:
        cond2 = NOT_APPLICABLE
    return {"model": model, "target": "none set", "condition_1": cond1, "condition_2": cond2}


# --------------------------------------------------------------------- report


def render(m: dict[str, Any]) -> str:
    lines = [
        f"# RQ6 — calibration and quality-aware fusion ({m['split']})",
        "",
        f"**Question.** {m['question']}",
        "",
        f"**Hypothesis (frozen).** {m['hypothesis']}",
        "",
        f"**Verdict ({m['verdict']['pipeline']}): {m['verdict']['verdict']}** — "
        f"{m['verdict']['reason']}.",
        f"Secondary ({m['secondary_verdict']['pipeline']}): "
        f"{m['secondary_verdict']['verdict']} — {m['secondary_verdict']['reason']}.",
        "",
        f"Reproduction gate: matched {len(m['reproduction_gate']['matched'])} entries of "
        f"`{m['reproduction_gate']['reference_run']}`.",
        "",
    ]
    rows = []
    for v, by_p in m["results"].items():
        for p, r in by_p.items():
            u7 = r.get("genuine_failure_minimum") or {}
            gap = r.get("gap") or {}
            rows.append(
                [
                    v,
                    p,
                    r["people_M"],
                    common.pct(r["H6a"].get("D") or {"value": None}),
                    r["H6a"]["verdict"],
                    common.num(r["H6b"].get(f"cllr_cal@{_key(1e-4)}")),
                    r["H6b"].get("delta"),
                    r["H6b"]["verdict"],
                    "yes" if (u7.get("P1") or {}).get("met") else "no",
                    "not estimable"
                    if gap.get("estimable") is False
                    else ("yes" if gap.get("applicable") else NOT_APPLICABLE),
                ]
            )
    lines += [
        common.table(
            [
                "list",
                "pipeline",
                "people (M)",
                "D (F1 − B0)",
                "H6a",
                "Cllr_cal",
                "δ",
                "H6b",
                "≥ 20 / 10",
                "gap",
            ],
            rows,
        ),
        "",
        "Phase-10 inputs (ArcFace): " + json.dumps(m["phase10_inputs"]),
        "",
        "## Descriptive outputs (A139)",
        "",
        "These outputs are descriptive and decide nothing: no verdict, no estimability "
        "flag, no gap applicability and no phase-10 input. In `metrics.json`, under "
        "`results.<list>.<pipeline>`:",
        "",
        "- `descriptive` (label `descriptive.role`): `failure_counts_comparison_level`, "
        "`h6b_excluded_genuine`, `H6a_D_comparison_level` and `c1_invariance` "
        "(`P1_end_to_end`, `P1_comparison`, `P2_end_to_end`, `P2_comparison`);",
        "- `H6b.P2_cllr_cal_transfer_estimate` (label in its `role`) and "
        "`H6b.C1_P2_cllr_cal` (label `H6b.C1_P2_cllr_cal_role`);",
        "- `gap.dP1` or `gap.dP2` reported alone when only its own rates are estimable "
        "(label `gap.role`).",
        "",
        "Open and provisional readings: `docs/phases/A139_OPEN_READINGS.md`.",
        "",
    ]
    return "\n".join(lines)
