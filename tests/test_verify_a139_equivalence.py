"""Independent check of A139: old (HEAD) fusion.py against the working tree, synthetic lab only.

The HEAD version of ``studies/fusion.py`` is loaded from a file written under the
scratch directory (``git show HEAD:...``) as ``bharatface.studies.fusion_head`` so
its relative imports resolve. Both versions then run on the same synthetic world.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_rq6_study import PIPES, REPS, SMALL, lab  # noqa: F401  (module fixture)

from bharatface.studies import common
from bharatface.studies import fusion as new

DECIDE = ("clean", "clean-sface")
SCRATCH = Path(os.environ.get("VERIFY_SCRATCH", "/tmp/claude-1000/verifier"))


def _load_head():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    src = subprocess.run(
        ["git", "show", "HEAD:src/bharatface/studies/fusion.py"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    p = SCRATCH / "fusion_head.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location("bharatface.studies.fusion_head", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


OLD = _load_head()


def _run(mod, lab, **cfg):  # noqa: F811
    _, m = mod.run(
        lab["root"],
        replicates=REPS,
        require_appendix=False,
        require_input_hashes=False,
        reference=lab["reference"],
        config={**SMALL, **cfg},
    )
    return json.loads(json.dumps(m))


def _subset(old, new_, path=""):
    """Every key of ``old`` has an identical value in ``new_`` (new keys allowed)."""
    bad = []
    if isinstance(old, dict):
        if not isinstance(new_, dict):
            return [f"{path}: dict became {type(new_).__name__}"]
        for k, v in old.items():
            if k == "created" and not path:
                continue  # wall-clock stamp of the run
            if k not in new_:
                bad.append(f"{path}/{k}: missing in new")
            else:
                bad += _subset(v, new_[k], f"{path}/{k}")
    elif isinstance(old, list):
        if not isinstance(new_, list) or len(old) != len(new_):
            return [f"{path}: list differs"]
        for i, (a, b) in enumerate(zip(old, new_, strict=True)):
            bad += _subset(a, b, f"{path}[{i}]")
    elif old != new_:
        bad.append(f"{path}: {old!r} != {new_!r}")
    return bad


def _added(old, new_, path=""):
    out = []
    if isinstance(old, dict) and isinstance(new_, dict):
        for k in new_:
            if k not in old:
                out.append(f"{path}/{k}")
            else:
                out += _added(old[k], new_[k], f"{path}/{k}")
    return out


def _check(old, new_):
    assert _subset(old, new_) == []
    for p in _added(old, new_):
        # new keys: only under descriptive, H6b descriptive extras, or an empty gap
        ok = (
            "/descriptive" in p
            or p.endswith(
                ("P2_cllr_cal_transfer_estimate", "C1_P2_cllr_cal", "C1_P2_cllr_cal_role")
            )
            or "/gap/" in p
        )
        assert ok, p
    # gap may gain only dP1/dP2/role where it was empty
    for v, byp in old["results"].items():
        for pipe, r in byp.items():
            og, ng = r.get("gap"), new_["results"][v][pipe].get("gap")
            if og == {} and ng:
                assert set(ng) <= {"dP1", "dP2", "role"}, (v, pipe, set(ng))
            elif og:
                assert set(ng) == set(og)
    for k in ("verdict", "secondary_verdict", "phase10_inputs"):
        assert old[k] == new_[k]


def test_e8_lab_old_equals_new(lab):  # noqa: F811
    old = _run(OLD, lab)
    new_ = _run(new, lab)
    _check(old, new_)
    r = new_["results"]["clean"]["sface@scrfd"]
    print("NEW KEYS descriptive:", sorted(r["descriptive"]))
    print("gap keys:", sorted(r["gap"]), "H6b added:", [k for k in r["H6b"] if "P2" in k])


@pytest.mark.parametrize(
    "cfg", [{"min_failures": 10**6}, {"min_failures": 0, "min_failing_people": 0}]
)
def test_e6_minimum_unmet_or_zero(lab, cfg):  # noqa: F811
    old = _run(OLD, lab, **cfg)
    new_ = _run(new, lab, **cfg)
    _check(old, new_)
    for v in DECIDE:
        for pipe in PIPES:
            assert old["results"][v][pipe]["H6a"] == new_["results"][v][pipe]["H6a"]
            assert (
                old["results"][v][pipe]["H6b"]["verdict"]
                == new_["results"][v][pipe]["H6b"]["verdict"]
            )


@pytest.mark.parametrize("fmr", [0.5, 0.2, 0.1, 0.02, 0.01, 0.005, 0.002, 0.001, 1e-4])
def test_e5_e7_fmr_sweep(lab, fmr):  # noqa: F811
    """Sweeps estimability: partial gaps, tiny rates; old values must survive."""
    old = _run(OLD, lab, fmr=fmr)
    new_ = _run(new, lab, fmr=fmr)
    _check(old, new_)
    shapes = set()
    for v, byp in new_["results"].items():
        for pipe, r in byp.items():
            g = r.get("gap") or {}
            shapes.add(tuple(sorted(k for k in g if k in ("dP1", "dP2", "G_B0"))))
            og = old["results"][v][pipe].get("gap") or {}
            # a partial gap must be treated as an empty one by every consumer
            if "estimable" not in g and "applicable" not in g:
                assert "estimable" not in og and "applicable" not in og
    print(f"fmr={fmr} gap shapes: {sorted(shapes)}")
    assert common  # keep import used
