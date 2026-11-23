"""Comparisons with probe features, populations and person-internal sets (RQ6).

P1 and P2 are built exactly as ``benchmark.prepare_p1`` / ``prepare_p2`` build
them (template = maximum over registration photos; end to end, an unacquired or
unenrolled genuine attempt scores ``-inf``), but keep the probe and template of
every comparison so a fusion model can score it.

Populations (plan_rq6.yaml): **A** = phase-7 RQ1 (``common_identities``); **M** =
A minus punches without complete M-primary features, ``common_identities``
re-applied; **F** = every P1 person minus feature-incomplete punches.

A person set S is used through its *internal* comparisons only: genuine
comparisons of S's probes and impostor comparisons whose probe and template
people are both in S. Comparisons across two sets are never formed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .. import benchmark
from ..metrics.verification import VerificationData
from ..store import embeddings as store
from ..studies import common
from ..studies.cross_quality import common_identities

# A genuine attempt with no comparison (probe not acquired, or person not
# enrolled): -inf, as plan_rq6.yaml requires ("acquisition / enrolment failures
# enter as genuine -inf"). It stays an end-to-end failure at every threshold, and
# every comparison-level consumer (fitting, Q, Cllr, the comparison counts) drops
# it through np.isfinite. Not identification.MISS_SCORE (-2.0, finite): phase 7
# keeps that value; here a finite sentinel would pass np.isfinite and be scored.
MISS = float("-inf")


def complete_features(feats: pa.Table, names: Sequence[str]) -> dict[str, np.ndarray]:
    """image_id -> feature vector, for punches whose features are all present."""
    cols = feats.select(["image_id", "status", *names]).to_pydict()
    out = {}
    for k, image_id in enumerate(cols["image_id"]):
        values = [cols[n][k] for n in names]
        if cols["status"][k] == "ok" and all(v is not None and np.isfinite(v) for v in values):
            out[image_id] = np.asarray(values, np.float64)
    return out


def drop_punches(tables: dict[str, pa.Table], keep: set[str]) -> dict[str, pa.Table]:
    """Remove punch rows (P1 probes, P2 photos) whose image is not in ``keep``."""
    p1 = tables["P1"]
    ok = pc.or_(
        pc.not_equal(p1.column("side"), "probe"),
        pc.is_in(p1.column("image_id"), value_set=pa.array(sorted(keep), pa.string())),
    )
    p2 = tables["P2"]
    ok2 = pc.is_in(p2.column("image_id"), value_set=pa.array(sorted(keep), pa.string()))
    return {**tables, "P1": p1.filter(ok), "P2": p2.filter(ok2)}


def probe_images(p1: pa.Table) -> list[str]:
    return p1.filter(pc.equal(p1.column("side"), "probe")).column("image_id").to_pylist()


def population_m(tables: dict[str, pa.Table], xmap: dict[str, np.ndarray]):
    """(A people, A probe image ids, M people, M tables)."""
    a = common_identities(tables)
    ta = {k: common.restrict(tables[k], a) for k in ("P1", "P2")}
    tm = drop_punches(ta, set(xmap))
    m = common_identities(tm)
    return a, probe_images(ta["P1"]), m, {k: common.restrict(tm[k], m) for k in ("P1", "P2")}


def population_f(p1: pa.Table, xmap: dict[str, np.ndarray]) -> tuple[list[str], pa.Table]:
    """Every P1 person, minus feature-incomplete punches (descriptive population F)."""
    keep = pa.array(sorted(xmap), pa.string())
    ok = pc.or_(pc.not_equal(p1.column("side"), "probe"), pc.is_in(p1.column("image_id"), keep))
    t = p1.filter(ok)
    return sorted(set(t.column("pid").to_pylist())), t


@dataclass
class Internal:
    """One person set's internal P1 comparisons (indices into a :class:`P1`)."""

    gen_rows: np.ndarray  # probe rows with an end-to-end genuine attempt
    gen_s: np.ndarray  # their cosine, -inf when not acquired or not enrolled
    imp_r: np.ndarray  # acquired-probe index of each impostor comparison
    imp_c: np.ndarray  # template column of each impostor comparison
    imp_s: np.ndarray  # their cosine (float32)

    @property
    def n_impostor(self) -> int:
        return len(self.imp_s)


class P1:
    """Cross-quality comparisons of one population, with probe features."""

    def __init__(self, table: pa.Table, st: store.Store, pids: Sequence[str], xmap):
        self.pids = list(pids)
        index = {p: k for k, p in enumerate(self.pids)}
        self.n = len(self.pids)
        rows = table.to_pylist()
        probes = [r for r in rows if r["side"] == "probe"]
        refs = [r for r in rows if r["side"] == "reference"]
        p_vec, p_found = benchmark._vectors(st, [r["image_id"] for r in probes])
        r_vec, r_found = benchmark._vectors(st, [r["image_id"] for r in refs])
        self.group = np.array([index[r["pid"]] for r in probes], np.int64)
        r_group = np.array([index[r["pid"]] for r in refs], np.int64)
        if not r_found.any() or not p_found.any():
            raise common.StudyError("P1 has no acquired probes or references for this pipeline")
        self.attempt = np.isin(self.group, np.unique(r_group))
        self.acq = np.flatnonzero(p_found)  # probe row of each acquired probe
        self.acq_group = self.group[self.acq]
        self.acq_image = [probes[k]["image_id"] for k in self.acq]
        self.scores, self.col_group = benchmark._templates(
            p_vec[p_found] @ r_vec[r_found].T, r_group[r_found]
        )
        self.col_pid = [self.pids[g] for g in self.col_group]
        col_of = {int(g): c for c, g in enumerate(self.col_group)}
        self.own = np.array([col_of.get(int(g), -1) for g in self.acq_group], np.int64)
        self.acq_pos = np.full(len(probes), -1, np.int64)
        self.acq_pos[self.acq] = np.arange(len(self.acq))
        d = len(next(iter(xmap.values()))) if xmap else 0
        self.x = np.array(
            [xmap.get(i, np.full(d, np.nan)) for i in self.acq_image], np.float64
        ).reshape(len(self.acq), d)
        self.n_probes = len(probes)

    def internal(self, people: np.ndarray) -> Internal:
        """Internal comparisons of the person set ``people`` (bool per person)."""
        people = np.asarray(people, bool)
        gen_rows = np.flatnonzero(people[self.group] & self.attempt)
        pos = self.acq_pos[gen_rows]
        own = np.where(pos >= 0, self.own[np.maximum(pos, 0)], -1)
        ok = (pos >= 0) & (own >= 0)
        gen_s = np.full(len(gen_rows), MISS, np.float64)
        gen_s[ok] = self.scores[pos[ok], own[ok]]
        rr = np.flatnonzero(people[self.acq_group])
        cc = np.flatnonzero(people[self.col_group])
        sub = self.scores[np.ix_(rr, cc)]
        mask = self.col_group[cc][None, :] != self.acq_group[rr][:, None]
        r_loc, c_loc = np.nonzero(mask)
        return Internal(gen_rows, gen_s, rr[r_loc], cc[c_loc], sub[r_loc, c_loc])

    def verification(self, it: Internal, gen: np.ndarray, imp: np.ndarray) -> VerificationData:
        """End-to-end VerificationData of internal comparisons with the given scores."""
        return VerificationData(
            gen,
            self.group[it.gen_rows],
            imp,
            [self.acq_group[it.imp_r], self.col_group[it.imp_c]],
            self.n,
        )

    def genuine_acquired(self, it: Internal) -> tuple[np.ndarray, np.ndarray]:
        """(acquired-probe index, cosine) of the finite genuine comparisons of a set."""
        finite = np.isfinite(it.gen_s)
        return self.acq_pos[it.gen_rows[finite]], it.gen_s[finite]


class P2:
    """Same-quality pairs of one population (validation size), with photo features."""

    def __init__(self, table: pa.Table, st: store.Store, pids: Sequence[str], xmap):
        index = {p: k for k, p in enumerate(pids)}
        self.n = len(pids)
        rows = [r for r in table.to_pylist() if r["day"] is not None]
        vec, found = benchmark._vectors(st, [r["image_id"] for r in rows])
        group = np.array([index[r["pid"]] for r in rows], np.int64)
        day = np.array([r["day"] for r in rows], np.int64)
        d = len(next(iter(xmap.values()))) if xmap else 0
        self.x = np.array([xmap.get(r["image_id"], np.full(d, np.nan)) for r in rows]).reshape(
            len(rows), d
        )
        sim = vec @ vec.T
        i, j = np.triu_indices(len(rows), k=1)
        same = group[i] == group[j]
        gen = same & (day[i] != day[j])
        imp = ~same & found[i] & found[j]
        self.gi, self.gj = i[gen], j[gen]
        ok = found[self.gi] & found[self.gj]
        self.gen_s = np.where(ok, sim[self.gi, self.gj], MISS).astype(np.float64)
        self.gen_group = group[self.gi]
        self.ii, self.ij = i[imp], j[imp]
        self.imp_s = sim[self.ii, self.ij]
        self.imp_groups = [group[self.ii], group[self.ij]]

    def verification(self, gen: np.ndarray, imp: np.ndarray) -> VerificationData:
        return VerificationData(gen, self.gen_group, imp, self.imp_groups, self.n)


def point_threshold(impostor: np.ndarray, fmr: float) -> float | None:
    """The phase-4 point rule: genuine scores at or below the value fail (None: no failure)."""
    imp = np.sort(np.asarray(impostor, np.float32))[::-1]
    allowed = fmr * len(imp) * (1 + 1e-12)
    k = min(len(imp), int(np.floor(allowed)))
    return None if k >= len(imp) else float(imp[k])


def failures(genuine, groups, impostor, fmr: float) -> tuple[int, int]:
    """(genuine failures, distinct failing people) at the unweighted point threshold."""
    t = point_threshold(impostor, fmr)
    if t is None:
        return 0, 0
    fail = np.asarray(genuine, np.float32) <= np.float32(t)
    return int(fail.sum()), len(set(np.asarray(groups)[fail].tolist()))


def p2_failures_blocked(
    table: pa.Table, st: store.Store, pids: Sequence[str], fmr: float, block: int = 512
) -> dict[str, int]:
    """Baseline P2 failures for a large (training) population, in row blocks.

    Same rule as :func:`failures` without materialising every pair: the number of
    impostor pairs is counted exactly, then the (k+1) largest impostor scores are
    kept while streaming over row blocks.
    """
    index = {p: k for k, p in enumerate(pids)}
    rows = [r for r in table.to_pylist() if r["day"] is not None and r["pid"] in index]
    vec, found = benchmark._vectors(st, [r["image_id"] for r in rows])
    group = np.array([index[r["pid"]] for r in rows], np.int64)
    day = np.array([r["day"] for r in rows], np.int64)
    n_found = int(found.sum())
    per_group = np.bincount(group[found], minlength=len(pids))
    n_imp = n_found * (n_found - 1) // 2 - int((per_group * (per_group - 1) // 2).sum())
    if n_imp == 0:
        zero = ("failures", "failing_people", "failures_comparison", "failing_people_comparison")
        return {**dict.fromkeys(zero, 0), "genuine": 0, "impostors": 0}
    k = min(n_imp, int(np.floor(fmr * n_imp * (1 + 1e-12))))
    top = np.zeros(0, np.float32)
    gen_vals, gen_grp = [], []
    vf = vec.astype(np.float32)
    for a in range(0, len(rows), block):
        b = min(len(rows), a + block)
        sim = vf[a:b] @ vf.T
        ii = np.arange(a, b)[:, None]
        jj = np.arange(len(rows))[None, :]
        upper = jj > ii
        same = group[a:b, None] == group[None, :]
        imp = upper & ~same & found[a:b, None] & found[None, :]
        if k < n_imp:
            top = np.concatenate([top, sim[imp]])
            if len(top) > k + 1:
                top = np.partition(top, len(top) - (k + 1))[len(top) - (k + 1) :]
        gen = upper & same & (day[a:b, None] != day[None, :])
        both = found[a:b, None] & found[None, :]
        gen_vals.append(np.where(both, sim, np.float32(MISS))[gen])
        gen_grp.append(np.broadcast_to(group[a:b, None], sim.shape)[gen])
    genuine = np.concatenate(gen_vals) if gen_vals else np.zeros(0, np.float32)
    groups = np.concatenate(gen_grp) if gen_grp else np.zeros(0, np.int64)
    no_fail = np.zeros(len(genuine), bool)
    fail = no_fail if k >= n_imp else genuine <= np.sort(top)[::-1][k]
    comp = fail & np.isfinite(genuine)
    return {
        "failures": int(fail.sum()),
        "failing_people": len(set(groups[fail].tolist())),
        "failures_comparison": int(comp.sum()),
        "failing_people_comparison": len(set(groups[comp].tolist())),
        "genuine": int(len(genuine)),
        "impostors": int(n_imp),
    }
