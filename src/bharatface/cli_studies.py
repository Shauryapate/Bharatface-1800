"""Phase-7 CLI commands: the frozen plan, the SFace clean list, P4, RQ1, RQ2, RQ4.

Every command that reads private data first checks that phase 6 is complete
(final exclusion list), appends to ``access.log`` with the split, and prints
aggregates only. ``study plan`` reads no private data.
"""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

from .config import Settings
from .data import catalog, research_set, splits
from .privacy import access_log
from .protocols import build as protocols
from .studies import common, cross_quality, longitudinal, models, sensitivity
from .studies import plan as study_plan


def _emit(payload: dict[str, Any]) -> int:
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _private_root(settings: Settings) -> Path:
    root = settings.paths.private_root
    if not root.is_dir():
        raise FileNotFoundError("private root does not exist; run 'bharatface init-private' first")
    return root


def _lists(args: Namespace) -> list[str]:
    plan = study_plan.load()
    lists = [v.strip() for v in (args.lists or ",".join(plan["lists"]["report"])).split(",")]
    for v in lists:
        if v not in protocols.VARIANTS:
            raise ValueError(f"unknown list '{v}'")
    return lists


def _progress(args: Namespace):
    def progress(message: str) -> None:
        if not args.quiet:
            print(f"  {message}", file=sys.stderr, flush=True)

    return progress


def cmd_study_plan(_settings: Settings, _args: Namespace) -> int:
    plan = study_plan.load()
    return _emit(
        {
            "version": plan["version"],
            "sha256": plan["sha256"],
            "split": plan["split"],
            "lists": plan["lists"],
            "hypotheses": {rq: plan[rq]["hypothesis"] for rq in ("rq1", "rq2", "rq4")},
        }
    )


def cmd_study_sface_list(settings: Settings, args: Namespace) -> int:
    root = _private_root(settings)
    protocols.check_split(args.split)
    common.require_phase6_final(root)
    result = sensitivity.build(
        root, catalog.read_catalog(root), research_set.read(root), splits.read(root), args.split
    )
    access_log.record(
        root,
        "study-sface-list",
        split=args.split,
        details={"status": result["exclusions"]["status"]},
    )
    return _emit(result)


def cmd_study_p4(settings: Settings, args: Namespace) -> int:
    root = _private_root(settings)
    protocols.check_split(args.split)
    common.require_phase6_final(root)
    cat = catalog.read_catalog(root)
    out = {}
    for variant in _lists(args):
        meta = longitudinal.build_p4(root, cat, args.split, variant)
        out[variant] = {k: meta[k] for k in ("sha256", "counts", "unchanged")}
    access_log.record(root, "study-p4", split=args.split, details={"lists": len(out)})
    return _emit({"split": args.split, "P4": out})


def _study(settings: Settings, args: Namespace, study: str) -> int:
    root = _private_root(settings)
    protocols.check_split(args.split)
    common.require_phase6_final(root)
    lists = _lists(args)
    access_log.record(
        root,
        f"study-{study}-start",
        split=args.split,
        details={"lists": len(lists), "replicates": args.bootstrap},
    )
    kwargs = {"replicates": args.bootstrap, "seed": args.seed, "progress": _progress(args)}
    if study == "rq1":
        name, metrics = cross_quality.run(root, args.split, lists, **kwargs)
    elif study == "rq2":
        name, metrics = models.run(root, args.split, lists, **kwargs)
    else:
        name, metrics = longitudinal.run(
            root, catalog.read_catalog(root), args.split, lists, **kwargs
        )
    access_log.record(root, f"study-{study}-end", split=args.split, details={"run": name})
    return _emit(
        {
            "run": name,
            "split": args.split,
            "lists": lists,
            "verdict": metrics["verdict"],
            "written": ["metrics.json", "report.md"],
        }
    )


def cmd_study_rq1(settings: Settings, args: Namespace) -> int:
    return _study(settings, args, "rq1")


def cmd_study_rq2(settings: Settings, args: Namespace) -> int:
    return _study(settings, args, "rq2")


def cmd_study_rq4(settings: Settings, args: Namespace) -> int:
    return _study(settings, args, "rq4")
