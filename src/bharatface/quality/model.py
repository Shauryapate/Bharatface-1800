"""The learned quality score (RQ3): L2-regularised logistic regression in NumPy.

No new dependency: the model is small (about 20 features, tens of thousands of
probes) and Newton's method solves it exactly in a handful of iterations.

* **Target.** ``y = 1`` when the probe's genuine comparison fails. The quality
  score is ``q = -(b + x . beta)``: higher = better quality, lower = more
  likely to fail.
* **Standardisation** uses the fitting rows only (in cross-validation: the
  four training folds); a constant feature gets standard deviation 1.
* **Class imbalance.** Balanced class weights: each class carries half the loss
  weight. Only the ranking of ``q`` matters to the curve; the weights stop the
  rare failures from being ignored by the fit. Recorded in every model.
* **Objective.** Weighted mean log-loss + ``lambda / 2 * ||beta||^2``; the
  intercept is not penalised. Newton steps from zero, halved until the
  objective falls; converged when the largest gradient entry is below the
  tolerance. A fit that does not converge raises and nothing is frozen.
* **Folds.** A person's fold is ``sha256("rq3-folds/v1:" + pid) mod 5``: every
  probe of a person is in one fold, and the assignment never depends on data.
* **Selection.** For each lambda in the frozen grid, mean held-out nAUC over the
  folds (lower is better); ties go to the larger lambda. The caller supplies
  each fold's labels, made with that fold's own threshold (``scores.py``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..errors import BharatFaceError
from . import edc

FOLD_SALT = "rq3-folds/v1"
MODEL_VERSION = "rq3-model/v1"


class ModelError(BharatFaceError):
    pass


def fold_of(pid: str, n_folds: int = 5) -> int:
    digest = hashlib.sha256(f"{FOLD_SALT}:{pid}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % n_folds


# --------------------------------------------------------------------- standardise


@dataclass(frozen=True)
class Standardiser:
    mean: np.ndarray
    sd: np.ndarray
    constant: tuple[int, ...]

    @classmethod
    def fit(cls, x: np.ndarray) -> Standardiser:
        x = _matrix(x)
        mean = x.mean(axis=0)
        sd = x.std(axis=0)
        constant = tuple(int(i) for i in np.flatnonzero(~(sd > 0)))
        sd = np.where(sd > 0, sd, 1.0)
        return cls(mean=mean, sd=sd, constant=constant)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (_matrix(x) - self.mean) / self.sd


def _matrix(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ModelError("features must be a non-empty rows x features matrix")
    if not np.all(np.isfinite(x)):
        raise ModelError("features must be finite (missing rows are excluded beforehand)")
    return x


# --------------------------------------------------------------------- logistic


@dataclass(frozen=True)
class Logistic:
    intercept: float
    beta: np.ndarray
    iterations: int
    gradient_norm: float


def balanced_weights(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        raise ModelError("the fitting rows need both failures and successes")
    return np.where(y, 0.5 / n1, 0.5 / n0)


def fit_logistic(
    x: np.ndarray,
    y: np.ndarray,
    lam: float,
    *,
    max_iterations: int = 100,
    tolerance: float = 1e-8,
) -> Logistic:
    """Minimise sum_i w_i logloss_i + lam/2 ||beta||^2 (sum_i w_i = 1) by Newton's method."""
    x = _matrix(x)
    y = np.asarray(y, dtype=np.float64)
    if len(y) != x.shape[0]:
        raise ModelError("one label per row")
    if lam <= 0:
        raise ModelError("lambda must be positive")
    w = balanced_weights(y)
    a = np.hstack([np.ones((x.shape[0], 1)), x])
    penalty = np.full(a.shape[1], lam)
    penalty[0] = 0.0
    theta = np.zeros(a.shape[1])

    def objective(t: np.ndarray) -> float:
        z = a @ t
        return float(w @ (np.logaddexp(0.0, z) - y * z) + 0.5 * np.sum(penalty * t * t))

    current = objective(theta)
    for iteration in range(1, max_iterations + 1):
        z = a @ theta
        p = 0.5 * (1.0 + np.tanh(0.5 * z))  # sigmoid, stable
        grad = a.T @ (w * (p - y)) + penalty * theta
        norm = float(np.max(np.abs(grad)))
        if norm < tolerance:
            return Logistic(float(theta[0]), theta[1:].copy(), iteration - 1, norm)
        hess = (a * (w * p * (1 - p))[:, None]).T @ a + np.diag(penalty)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError as exc:
            raise ModelError("the Newton system is singular") from exc
        size = 1.0
        while size > 1e-10:
            candidate = theta - size * step
            value = objective(candidate)
            if value <= current:
                break
            size /= 2
        else:
            raise ModelError("the line search could not reduce the objective")
        theta, current = candidate, value
    z = a @ theta
    p = 0.5 * (1.0 + np.tanh(0.5 * z))
    norm = float(np.max(np.abs(a.T @ (w * (p - y)) + penalty * theta)))
    if norm < tolerance:
        return Logistic(float(theta[0]), theta[1:].copy(), max_iterations, norm)
    raise ModelError(
        f"logistic regression did not converge in {max_iterations} iterations "
        f"(gradient {norm:.2e}); nothing is frozen"
    )


# --------------------------------------------------------------------- the model


@dataclass(frozen=True)
class QualityModel:
    name: str
    features: tuple[str, ...]
    lam: float
    scaler: Standardiser
    fit: Logistic

    def score(self, x: np.ndarray) -> np.ndarray:
        """Quality: higher = better (the negative failure log-odds)."""
        z = self.scaler.transform(x) @ self.fit.beta + self.fit.intercept
        return -z

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": list(self.features),
            "lambda": self.lam,
            "intercept": self.fit.intercept,
            "beta": [float(v) for v in self.fit.beta],
            "mean": [float(v) for v in self.scaler.mean],
            "sd": [float(v) for v in self.scaler.sd],
            "constant_features": [self.features[i] for i in self.scaler.constant],
            "iterations": self.fit.iterations,
            "gradient_norm": self.fit.gradient_norm,
            "class_weights": "balanced",
        }

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> QualityModel:
        features = tuple(d["features"])
        constant = tuple(features.index(f) for f in d.get("constant_features", []))
        return cls(
            name=name,
            features=features,
            lam=float(d["lambda"]),
            scaler=Standardiser(np.array(d["mean"]), np.array(d["sd"]), constant),
            fit=Logistic(
                float(d["intercept"]),
                np.array(d["beta"]),
                int(d["iterations"]),
                float(d["gradient_norm"]),
            ),
        )


def fit_model(
    name: str, x: np.ndarray, y: np.ndarray, features: Sequence[str], lam: float, **optimiser
) -> QualityModel:
    scaler = Standardiser.fit(x)
    return QualityModel(
        name, tuple(features), lam, scaler, fit_logistic(scaler.transform(x), y, lam, **optimiser)
    )


# --------------------------------------------------------------------- cross-validation


@dataclass
class CrossValidation:
    grid: list[float]
    nauc: dict[float, list[float | None]]  # lambda -> held-out nAUC per fold
    mean: dict[float, float | None]
    selected: float
    oof_score: np.ndarray  # out-of-fold quality at the selected lambda
    fold_models: dict[int, QualityModel] = field(default_factory=dict)


def cross_validate(
    name: str,
    x: np.ndarray,
    features: Sequence[str],
    probe_fold: np.ndarray,
    labels_by_fold: Mapping[int, np.ndarray | None],
    grid: Sequence[float],
    *,
    n_folds: int = 5,
    min_folds: int = 3,
    score_nauc: Callable[[np.ndarray, np.ndarray], float | None] | None = None,
    **optimiser,
) -> CrossValidation:
    """Grouped k-fold selection of lambda; fold k is fitted and labelled without fold k.

    ``labels_by_fold[k]``: labels of *every* probe at fold k's threshold (made
    from the other folds' impostors), or None when that threshold is not
    estimable. Fold k is fitted on the other folds' rows with those labels,
    standardised on those rows only, and scored on fold k.
    """
    x = _matrix(x)
    probe_fold = np.asarray(probe_fold)
    score_nauc = score_nauc or (lambda q, y: edc.nauc(edc.curve(edc.Ranking.of(q), y)))
    table: dict[float, list[float | None]] = {}
    models: dict[float, dict[int, QualityModel]] = {}
    for lam in grid:
        table[lam], models[lam] = [], {}
        for k in range(n_folds):
            test = probe_fold == k
            train = ~test
            y = labels_by_fold.get(k)
            if y is None or not test.any() or not train.any():
                table[lam].append(None)
                continue
            y = np.asarray(y)
            if y[train].min() == y[train].max():
                table[lam].append(None)
                continue
            model = fit_model(name, x[train], y[train], features, lam, **optimiser)
            models[lam][k] = model
            table[lam].append(score_nauc(model.score(x[test]), y[test]))
    means: dict[float, float | None] = {}
    for lam, values in table.items():
        defined = [v for v in values if v is not None]
        means[lam] = float(np.mean(defined)) if len(defined) >= min_folds else None
    eligible = [lam for lam in grid if means[lam] is not None]
    if not eligible:
        raise ModelError(
            f"fewer than {min_folds} folds give a held-out nAUC for every lambda; "
            "too few failures to select the model"
        )
    best = min(means[lam] for lam in eligible)
    selected = max(lam for lam in eligible if means[lam] - best <= 1e-12)
    oof = np.full(x.shape[0], np.nan)
    for k, model in models[selected].items():
        oof[probe_fold == k] = model.score(x[probe_fold == k])
    return CrossValidation(
        grid=list(grid),
        nauc=table,
        mean=means,
        selected=selected,
        oof_score=oof,
        fold_models=models[selected],
    )


# --------------------------------------------------------------------- freezing


def canonical_hash(payload: Mapping[str, Any]) -> str:
    """SHA-256 of the payload's canonical JSON, without its own ``sha256`` field."""
    body = {k: v for k, v in payload.items() if k != "sha256"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()
