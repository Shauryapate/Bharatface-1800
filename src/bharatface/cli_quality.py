"""Phase-8 CLI commands (RQ3): the plan, quality features, model fitting, the study.

Every command that reads private data checks the split first (``test`` is
refused before anything is opened), then that phase 6 is complete, appends to
``access.log`` and prints aggregates only. ``quality plan`` reads no private
data. ``study rq3`` also refuses while the plan's train-only precision
appendix is pending.
"""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from typing import Any

from .config import Settings
from .data import catalog, research_set, splits
from .privacy import access_log
from .protocols import build as protocols
from .quality import features as qf
from .studies import common, plan_rq3
from .studies import quality as rq3


def _emit(payload: dict[str, Any]) -> int:
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _private_root(settings: Settings):
    root = settings.paths.private_root
    if not root.is_dir():
        raise FileNotFoundError("private root does not exist; run 'bharatface init-private' first")
    return root


def _lists(args: Namespace) -> list[str]:
    plan = plan_rq3.load()
    lists = [v.strip() for v in (args.lists or ",".join(plan["rq3"]["lists"]["report"])).split(",")]
    for v in lists:
        if v not in protocols.VARIANTS:
            raise ValueError(f"unknown list '{v}'")
    return lists


def _progress(args: Namespace):
    def progress(message: str) -> None:
        if not args.quiet:
            print(f"  {message}", file=sys.stderr, flush=True)

    return progress


def cmd_quality_plan(_settings: Settings, _args: Namespace) -> int:
    plan = plan_rq3.load()
    cfg = plan["rq3"]
    return _emit(
        {
            "version": plan["version"],
            "sha256": plan["sha256"],
            "split": plan["split"],
            "train_split": plan["train_split"],
            "hypothesis": cfg["hypothesis"],
            "pipelines": cfg["pipelines"],
            "lists": cfg["lists"],
            "models": {name: cfg["models"][name] for name in rq3.MODEL_NAMES},
            "precision_appendix": cfg["precision_appendix"]["status"],
        }
    )


def cmd_quality_features(settings: Settings, args: Namespace) -> int:
    protocols.check_split(args.split)  # before the private folder is opened
    root = _private_root(settings)
    common.require_phase6_final(root)
    access_log.record(root, "quality-features-start", split=args.split)
    table = qf.compute(
        root,
        catalog.read_catalog(root),
        research_set.read(root),
        splits.read(root),
        qf.read_detections(root),
        args.split,
    )
    meta = qf.write(root, args.split, table)
    access_log.record(
        root,
        "quality-features-end",
        split=args.split,
        details={"probes": meta["probes"], "with_features": meta["with_features"]},
    )
    return _emit(
        {
            k: meta[k]
            for k in (
                "split",
                "version",
                "sha256",
                "probes",
                "with_features",
                "missing_by_reason",
                "unchanged",
            )
        }
    )


def cmd_quality_fit(settings: Settings, args: Namespace) -> int:
    protocols.check_split(args.split)
    root = _private_root(settings)
    common.require_phase6_final(root)
    plan = plan_rq3.load()
    if args.split != plan["train_split"]:
        raise ValueError(f"quality models are fitted on the '{plan['train_split']}' split only")
    lists = _lists(args)
    split_table = splits.read(root)
    split_of = split_table.column("split").to_pylist()
    validation_people = sum(1 for s in split_of if s == plan["split"])
    access_log.record(root, "quality-fit-start", split=args.split, details={"lists": len(lists)})
    result = rq3.fit(
        root,
        lists,
        split=args.split,
        replicates=args.bootstrap,
        seed=args.seed,
        validation_people=validation_people,
        progress=_progress(args),
    )
    access_log.record(
        root, "quality-fit-end", split=args.split, details={"models": len(result["models"])}
    )
    return _emit(result)


def cmd_study_rq3(settings: Settings, args: Namespace) -> int:
    protocols.check_split(args.split)
    root = _private_root(settings)
    common.require_phase6_final(root)
    if not plan_rq3.appendix_complete(plan_rq3.load()):
        raise ValueError(
            "the RQ3 plan's train-only precision appendix is pending; it must be completed "
            "and re-frozen (owner approval) before validation is touched"
        )
    lists = _lists(args)
    access_log.record(
        root,
        "study-rq3-start",
        split=args.split,
        details={"lists": len(lists), "replicates": args.bootstrap},
    )
    name, metrics = rq3.run(
        root,
        args.split,
        lists,
        replicates=args.bootstrap,
        seed=args.seed,
        progress=_progress(args),
    )
    access_log.record(root, "study-rq3-end", split=args.split, details={"run": name})
    return _emit(
        {
            "run": name,
            "split": args.split,
            "lists": lists,
            "verdict": metrics["verdict"],
            "secondary_verdict": metrics["secondary_verdict"],
            "written": ["metrics.json", "report.md"],
        }
    )
