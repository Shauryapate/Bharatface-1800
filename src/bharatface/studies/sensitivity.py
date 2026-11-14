"""A second clean list, built by SFace: is a phase-7 result an artefact of the cleaner?

The phase-6 clean list was built by ArcFace, so ArcFace's hard photos are the
ones removed - which can flatter ArcFace in RQ2 and shape RQ1 and RQ4. Here the
**same audit procedure** (``noise-audit/v1``) runs with SFace, with the
thresholds translated by one pre-stated rule (``plan.yaml``, ``sface_audit``):

* ``same_person``: SFace's own P1 comparison-level threshold at FMR = 0.001 on
  the raw validation lists, rounded to 2 decimals (how ArcFace's 0.30 was
  chosen from its 0.302);
* ``same_person_pair``: that plus ArcFace's margin (0.50 - 0.30 = 0.20);
* ``near_duplicate``: 0.90 for both (re-encoded copies score close to 1).

The owner's review decisions are **read, never changed**, and applied with the
same override rules: a verdict is about people, not about a model.

Everything goes to its own places - ``noise-sface/`` and
``protocols/<split>-clean-sface/`` - so no phase-6 file is touched. The output
also says how far the two cleaners agree (photo counts only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa

from .. import benchmark
from ..noise import audit, clean
from ..protocols import build as protocols
from ..store import embeddings as store
from . import common
from . import plan as study_plan

VARIANT = "clean-sface"


def sface_thresholds(private_root: Path, split: str, plan: dict[str, Any]) -> audit.Thresholds:
    cfg = plan["sface_audit"]
    fmr = plan["operating_point_fmr"]
    tables, _ = protocols.load(private_root, split, "raw")
    model, crops = benchmark.parse_pipeline(cfg["pipeline"])
    st = store.open_store(store.store_dir(private_root, model, crops))
    pids = sorted(set(tables["P1"].column("pid").to_pylist()))
    data, _ = benchmark.prepare_p1(tables["P1"], st, {p: k for k, p in enumerate(pids)})
    vd = data["comparison"]
    if not vd.estimable(fmr):
        raise common.StudyError("too few impostor comparisons to set SFace's threshold")
    same = round(vd.curve().at_fmr(fmr)[1], 2)
    return audit.Thresholds(
        same_person=same,
        near_duplicate=float(cfg["near_duplicate"]),
        same_person_pair=round(same + float(cfg["same_person_pair_margin"]), 2),
    )


def agreement(private_root: Path) -> dict[str, Any] | None:
    """How many excluded photos the two cleaners share (counts only)."""
    try:
        a, _ = clean.read_exclusions(private_root, clean.EXCLUSION_DIRS["clean"])
        b, _ = clean.read_exclusions(private_root, clean.EXCLUSION_DIRS[VARIANT])
    except audit.AuditError:
        return None
    union = a | b
    return {
        "photos_excluded_by_both": len(a & b),
        "photos_excluded_by_arcface_only": len(a - b),
        "photos_excluded_by_sface_only": len(b - a),
        "jaccard": round(len(a & b) / len(union), 4) if union else None,
    }


def build(
    private_root: Path,
    catalog: pa.Table,
    research: pa.Table,
    splits: pa.Table,
    split: str | None = None,
    *,
    require_final: bool = True,
) -> dict[str, Any]:
    plan = study_plan.load()
    split = split or plan["split"]
    if require_final:
        common.require_phase6_final(private_root)
    thresholds = sface_thresholds(private_root, split, plan)
    model, crops = benchmark.parse_pipeline(plan["sface_audit"]["pipeline"])
    audit_meta = audit.run(
        private_root,
        catalog,
        research,
        splits,
        pipeline=(model, crops),
        thresholds=thresholds,
        directory_name=clean.EXCLUSION_DIRS[VARIANT],
    )
    clean_meta = clean.freeze(private_root, clean.EXCLUSION_DIRS[VARIANT])
    exclusions, exclusions_meta = clean.read_exclusions(private_root, clean.EXCLUSION_DIRS[VARIANT])
    proto_meta = protocols.build(
        private_root,
        catalog,
        research,
        splits,
        split,
        variant=VARIANT,
        exclusions=exclusions,
        exclusions_meta=exclusions_meta,
    )
    return {
        "plan_sha256": plan["sha256"],
        "pipeline": audit_meta["pipeline"],
        "thresholds": audit_meta["thresholds"],
        "audit_summary": audit_meta["summary"],
        "exclusions": {
            k: clean_meta[k]
            for k in (
                "status",
                "photos_excluded",
                "identities_touched",
                "photos_by_reason",
                "owner_overrides",
            )
        },
        "protocols": {
            "variant": VARIANT,
            "hashes": proto_meta["hashes"],
            "unchanged": proto_meta["unchanged"],
        },
        "agreement_with_arcface": agreement(private_root),
    }
