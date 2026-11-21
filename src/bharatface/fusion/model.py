"""C1 (logistic calibration) and F1 (quality-aware fusion), fitted by damped exact Newton.

C1: L = a + b s. F1: z = b0 + c.x + exp(eta) s, eta = g0 + g.x, x standardised.
Objective sum_r w_r [log(1 + e^z_r) - y_r z_r] + lambda/2 (|c|^2 + |g|^2); b0, g0
unpenalised. A step solves (H + mu I) d = -gradient by Cholesky with the first mu
in MU_LADDER that works; Armijo backtracking from t = 1 down to 2^-30. Converged
when max |gradient| < 1e-8 within 100 iterations. A fit that cannot satisfy the
plan is refused (never retried), classed as data degeneracy or numerical failure.

A line-search trial point whose objective is not finite or whose |eta| exceeds
the bound is treated as "no sufficient decrease" (the step is halved); the bound
itself is checked on every accepted iterate.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..errors import BharatFaceError

TOL = 1e-8
MAX_ITERATIONS = 100
ETA_BOUND = 50.0
LOG_B_BOUND = 50.0
ARMIJO = 1e-4
T_MIN = 2.0**-30
MU_LADDER = (0.0,) + tuple(10.0**k for k in range(-8, 3))
DEGENERACY = "data degeneracy"
NUMERICAL = "numerical failure"


class Refused(BharatFaceError):
    def __init__(self, reason: str, kind: str):
        super().__init__(f"{kind}: {reason}")
        self.reason, self.kind = reason, kind


def balanced_weights(is_gen: np.ndarray, impostor_weight: np.ndarray) -> np.ndarray:
    """Genuine rows 0.5 / n_gen; impostor rows 0.5 x weight / N_hat (N_hat = sum of weights)."""
    y = np.asarray(is_gen, bool)
    w = np.zeros(len(y))
    n_gen, n_hat = int(y.sum()), float(np.sum(impostor_weight))
    if n_gen:
        w[y] = 0.5 / n_gen
    if n_hat > 0:
        w[~y] = 0.5 * np.asarray(impostor_weight, np.float64) / n_hat
    return w


def prechecks(s: np.ndarray, y: np.ndarray, w: np.ndarray) -> None:
    """Refuse data with no finite maximum-likelihood C1 (positive-weight rows only)."""
    m = np.asarray(w) > 0
    sg, si = np.asarray(s)[m & y], np.asarray(s)[m & ~y]
    if len(sg) == 0 or len(si) == 0:
        raise Refused("only one class", DEGENERACY)
    if np.all(np.r_[sg, si] == sg[0]):
        raise Refused("constant score", DEGENERACY)
    # overlap is required in both directions; ties at the boundary are separation
    if not (sg.min() < si.max() and sg.max() > si.min()):
        raise Refused("separation", DEGENERACY)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def newton(
    value: Callable[[np.ndarray], tuple[float, float]],
    grad_hess: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    theta: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Damped exact Newton; ``value`` returns (objective, max |eta|)."""
    theta = np.asarray(theta, np.float64).copy()
    f, eta_max = value(theta)
    for it in range(MAX_ITERATIONS + 1):
        if not (np.isfinite(f) and np.isfinite(eta_max)):
            raise Refused("non-finite value", NUMERICAL)
        if eta_max > ETA_BOUND:
            raise Refused("|eta| bound", NUMERICAL)
        g, h = grad_hess(theta)
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(h))):
            raise Refused("non-finite value", NUMERICAL)
        gmax = float(np.max(np.abs(g)))
        if gmax < TOL:
            return theta, {"iterations": it, "max_gradient": gmax, "objective": f}
        if it == MAX_ITERATIONS:
            raise Refused("iteration cap", NUMERICAL)
        step = None
        eye = np.eye(len(theta))
        for mu in MU_LADDER:
            try:
                low = np.linalg.cholesky(h + mu * eye)
            except np.linalg.LinAlgError:
                continue
            step = -np.linalg.solve(low.T, np.linalg.solve(low, g))
            break
        if step is None:
            raise Refused("damping exhausted", NUMERICAL)
        slope = float(g @ step)
        t = 1.0
        while t >= T_MIN:
            cand = theta + t * step
            fc, ec = value(cand)
            if np.isfinite(fc) and ec <= ETA_BOUND and fc <= f + ARMIJO * t * slope:
                break
            t /= 2.0
        else:
            raise Refused("line search failed", NUMERICAL)
        theta, f, eta_max = cand, fc, ec
    raise Refused("iteration cap", NUMERICAL)  # pragma: no cover - loop always returns


# --------------------------------------------------------------------- C1


@dataclass(frozen=True)
class C1:
    a: float
    b: float
    fit: dict[str, Any] = field(default_factory=dict)

    def llr(self, s) -> np.ndarray:
        return self.a + self.b * np.asarray(s, np.float64)

    def as_dict(self) -> dict[str, Any]:
        return {"a": self.a, "b": self.b, "fit": self.fit}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> C1:
        return cls(float(d["a"]), float(d["b"]), d.get("fit") or {})


def fit_c1(s: np.ndarray, y: np.ndarray, w: np.ndarray) -> C1:
    s, y, w = np.asarray(s, np.float64), np.asarray(y, bool), np.asarray(w, np.float64)
    prechecks(s, y, w)
    a_mat = np.column_stack([np.ones_like(s), s])
    yf = y.astype(np.float64)

    def value(th):
        z = a_mat @ th
        return float(w @ (np.logaddexp(0.0, z) - yf * z)), 0.0

    def grad_hess(th):
        p = _sigmoid(a_mat @ th)
        return a_mat.T @ (w * (p - yf)), (a_mat * (w * p * (1 - p))[:, None]).T @ a_mat

    th, info = newton(value, grad_hess, np.zeros(2))
    a, b = float(th[0]), float(th[1])
    if not b > 0:
        raise Refused("non-positive C1 slope", NUMERICAL)
    if abs(np.log(b)) > LOG_B_BOUND:
        raise Refused("C1 slope out of bounds", NUMERICAL)
    return C1(a, b, info)


# --------------------------------------------------------------------- F1


@dataclass(frozen=True)
class F1:
    b0: float
    c: np.ndarray
    g0: float
    g: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    lam: float
    fit: dict[str, Any] = field(default_factory=dict)

    def standardise(self, x) -> np.ndarray:
        return (np.asarray(x, np.float64) - self.mean) / self.sd

    def parts(self, x) -> tuple[np.ndarray, np.ndarray]:
        """Per probe: offset b0 + c.x and eta = g0 + g.x."""
        xs = self.standardise(x)
        return self.b0 + xs @ self.c, self.g0 + xs @ self.g

    def z(self, s, x) -> np.ndarray:
        off, eta = self.parts(x)
        return off + np.exp(eta) * np.asarray(s, np.float64)

    def z_pair(self, s, x_i, x_j) -> np.ndarray:
        """P2 transfer: b0 + c.(x_i + x_j)/2 + 0.5 [exp(eta_i) + exp(eta_j)] s."""
        off_i, eta_i = self.parts(x_i)
        off_j, eta_j = self.parts(x_j)
        return 0.5 * (off_i + off_j) + 0.5 * (np.exp(eta_i) + np.exp(eta_j)) * np.asarray(
            s, np.float64
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "b0": self.b0,
            "c": [float(v) for v in self.c],
            "g0": self.g0,
            "g": [float(v) for v in self.g],
            "mean": [float(v) for v in self.mean],
            "sd": [float(v) for v in self.sd],
            "lambda": self.lam,
            "fit": self.fit,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> F1:
        arr = lambda k: np.asarray(d[k], np.float64)  # noqa: E731
        return cls(
            float(d["b0"]),
            arr("c"),
            float(d["g0"]),
            arr("g"),
            arr("mean"),
            arr("sd"),
            float(d["lambda"]),
            d.get("fit") or {},
        )


def standardiser(x: np.ndarray, row_counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and SD over the fitting set's rows: probe features weighted by row count.

    A constant feature gets SD 1 (as RQ3); if every feature is constant the fit
    is refused (no usable feature).
    """
    x = np.asarray(x, np.float64)
    n = np.asarray(row_counts, np.float64)
    total = n.sum()
    if x.ndim != 2 or total <= 0:
        raise Refused("no usable feature", DEGENERACY)
    mean = n @ x / total
    sd = np.sqrt(n @ (x - mean) ** 2 / total)
    usable = sd > 0
    if not usable.any():
        raise Refused("no usable feature", DEGENERACY)
    return mean, np.where(usable, sd, 1.0)


def f1_functions(s, x_std, y, w, lam):
    """(value, grad_hess) of the F1 objective over theta = (b0, c, g0, g)."""
    s, w = np.asarray(s, np.float64), np.asarray(w, np.float64)
    yf = np.asarray(y, bool).astype(np.float64)
    x = np.asarray(x_std, np.float64)
    n, d = x.shape
    u = np.hstack([np.ones((n, 1)), x])
    pen = np.r_[0.0, np.full(d, lam), 0.0, np.full(d, lam)]

    def value(th):
        eta = u @ th[d + 1 :]
        z = u @ th[: d + 1] + np.exp(eta) * s
        f = float(w @ (np.logaddexp(0.0, z) - yf * z) + 0.5 * th @ (pen * th))
        return f, float(np.max(np.abs(eta))) if n else 0.0

    def grad_hess(th):
        e = np.exp(u @ th[d + 1 :])
        es = e * s
        p = _sigmoid(u @ th[: d + 1] + es)
        r = w * (p - yf)
        jac = np.hstack([u, u * es[:, None]])
        grad = jac.T @ r + pen * th
        h = (jac * (w * p * (1 - p))[:, None]).T @ jac
        h[d + 1 :, d + 1 :] += (u * (r * es)[:, None]).T @ u
        h += np.diag(pen)
        return grad, h

    return value, grad_hess


def fit_f1(s, x_std, y, w, lam: float, c1: C1, mean: np.ndarray, sd: np.ndarray) -> F1:
    """F1 on standardised features, started from C1 (c = g = 0, b0 = a, g0 = ln b)."""
    d = np.asarray(x_std).shape[1]
    value, grad_hess = f1_functions(s, x_std, y, w, lam)
    start = np.r_[c1.a, np.zeros(d), np.log(c1.b), np.zeros(d)]
    th, info = newton(value, grad_hess, start)
    b0, c, g0, g = float(th[0]), th[1 : d + 1], float(th[d + 1]), th[d + 2 :]
    return F1(b0, c, g0, g, mean, sd, float(lam), info)
