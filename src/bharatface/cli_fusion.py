"""Phase-9 CLI commands (RQ6): the plan, the training steps, the validation study.

Every command that reads private data checks the split first (``test`` is
refused before anything is opened), appends to ``access.log`` and prints
aggregates only. ``fusion plan`` reads no private data.

``fusion embed`` (R0) and ``fusion fit`` (R1) read the training-only
configuration, the training lists, the training crops and weights (R0) or the
training feature table and training stores (R1) - no plan file, no list
``meta.json``, no phase-6 file, no split table, and no validation or test data,
metadata or derived value (A110). ``fusion fit`` writes frozen models and an
appendix *proposal*; it never edits the appendix. ``study rq6`` reads the full
plan and refuses until the owner has approved the completed appendix.
"""

from __future__ import annotations

import contextlib
from argparse import Namespace

from .cli_quality import _emit, _private_root, _progress
from .config import Settings
from .fusion import embed as fusion_embed
from .privacy import access_log
from .protocols import build as protocols
from .studies import common, plan_rq6
from .studies import fusion as rq6


def _lists(args: Namespace, names: list[str]) -> list[str]:
    lists = [v.strip() for v in (args.lists or ",".join(names)).split(",")]
    for v in lists:
        if v not in protocols.VARIANTS:
            raise ValueError(f"unknown list '{v}'")
    return lists


def _pipelines(args: Namespace, names: list[str]) -> list[str]:
    """The pipelines to build: all configured ones, or a validated selection.

    R0 is run one pipeline at a time, so a failure in the second leaves the
    first store complete and never mounted again. Checked before the private
    folder is opened.
    """
    if not getattr(args, "pipelines", None):
        return list(names)
    chosen = [v.strip() for v in args.pipelines.split(",")]
    for v in chosen:
        if v not in names:
            raise ValueError(f"unknown pipeline '{v}'")
    if len(set(chosen)) != len(chosen):
        raise ValueError("a pipeline is named twice")
    return chosen


def cmd_fusion_plan(_settings: Settings, _args: Namespace) -> int:
    plan = plan_rq6.load()
    appendix, digest = plan_rq6.read_appendix()
    cfg = plan["rq6"]
    return _emit(
        {
            "version": plan["version"],
            "sha256": plan["sha256"],
            "split": plan["split"],
            "train_split": plan["train_split"],
            "pipelines": cfg["pipelines"],
            "lists": cfg["lists"],
            "appendix": {
                "status": appendix.get("status"),
                "sha256": digest,
                "approved_sha256": plan_rq6.APPENDIX_SHA256,
            },
        }
    )


def cmd_fusion_embed(settings: Settings, args: Namespace) -> int:
    """R0: build the training-only embedding stores."""
    protocols.check_split(args.split)
    tcfg = plan_rq6.load_training()
    if args.split != tcfg["train_split"]:
        raise ValueError(f"the training stores are built on '{tcfg['train_split']}' only")
    pipelines = _pipelines(args, list(tcfg["pipelines"]))
    root = _private_root(settings)
    access_log.record(
        root, "fusion-embed-start", split=args.split, details={"pipelines": len(pipelines)}
    )
    result = fusion_embed.run(
        root,
        tcfg,
        models_root=settings.paths.models_root,
        pipelines=pipelines,
        progress=_progress(args),
    )
    access_log.record(
        root, "fusion-embed-end", split=args.split, details={"stores": len(result["stores"])}
    )
    return _emit(result)


def cmd_fusion_fit(settings: Settings, args: Namespace) -> int:
    """R1: fit and freeze the RQ6 models from training-only inputs."""
    protocols.check_split(args.split)
    tcfg = plan_rq6.load_training()
    if args.split != tcfg["train_split"]:
        raise ValueError(f"RQ6 models are fitted on the '{tcfg['train_split']}' split only")
    root = _private_root(settings)
    lists = _lists(args, list(tcfg["lists"]))
    access_log.record(root, "fusion-fit-start", split=args.split, details={"lists": len(lists)})
    try:
        result = rq6.fit(
            root,
            lists,
            split=args.split,
            replicates=args.bootstrap,
            seed=args.seed,
            progress=_progress(args),
        )
    except BaseException as exc:
        # F11: a failed or interrupted fit leaves a count-only line, then the original
        # exception. Nothing is deleted; a rerun keeps identical frozen models and
        # refuses different ones (PHASE_09 §14.11).
        with contextlib.suppress(Exception):
            access_log.record(
                root,
                "fusion-fit-failed",
                split=args.split,
                details={"lists": len(lists), "error": type(exc).__name__},
            )
        raise
    access_log.record(
        root, "fusion-fit-end", split=args.split, details={"models": len(result["models"])}
    )
    return _emit(result)


def cmd_study_rq6(settings: Settings, args: Namespace) -> int:
    protocols.check_split(args.split)
    plan_rq6.require_appendix()  # before the private folder is opened
    plan = plan_rq6.load()
    root = _private_root(settings)
    common.require_phase6_final(root)
    lists = _lists(args, list(plan["rq6"]["lists"]["report"]))
    access_log.record(root, "study-rq6-start", split=args.split, details={"lists": len(lists)})
    name, metrics = rq6.run(
        root, args.split, lists, replicates=args.bootstrap, seed=args.seed, progress=_progress(args)
    )
    access_log.record(root, "study-rq6-end", split=args.split, details={"run": name})
    return _emit(
        {
            "run": name,
            "split": args.split,
            "lists": lists,
            "verdict": metrics["verdict"],
            "secondary_verdict": metrics["secondary_verdict"],
            "phase10_inputs": metrics["phase10_inputs"],
            "written": ["metrics.json", "report.md"],
        }
    )
