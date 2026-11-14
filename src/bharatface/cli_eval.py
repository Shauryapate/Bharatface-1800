"""Phase-4 CLI commands: embeddings, protocols and the pretrained benchmark.

Same rules as every other command: each one that reads private data appends to
``access.log`` (with the split, where there is one), and output is aggregate
counts and rates only. The test split is refused by the protocol layer.
"""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from . import benchmark
from .config import Settings
from .data import catalog, research_set, splits
from .privacy import access_log
from .protocols import build as protocols
from .vision import alignment, embedding, registry
from .vision.embed import RECOGNIZERS


def _emit(payload: dict[str, Any]) -> int:
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _private_root(settings: Settings) -> Path:
    root = settings.paths.private_root
    if not root.is_dir():
        raise FileNotFoundError("private root does not exist; run 'bharatface init-private' first")
    return root


# --------------------------------------------------------------------- embed


def cmd_embed_run(settings: Settings, args: Namespace) -> int:
    private_root = _private_root(settings)
    detections_file = private_root / alignment.DETECTIONS_FILE
    if not detections_file.is_file():
        raise FileNotFoundError("no alignment results; run 'align run' first")
    spec = RECOGNIZERS[args.model]
    model_path = registry.require(settings.paths.models_root, spec.manifest)
    workers = args.workers or settings.resources.max_workers
    if not 1 <= workers <= settings.resources.max_workers:
        raise ValueError(f"workers must be between 1 and {settings.resources.max_workers}")

    research = research_set.read(private_root) if args.scope == "research" else None
    items = embedding.select_items(pq.read_table(detections_file), research, args.crops, args.scope)
    config = embedding.JobConfig(args.model, args.crops, private_root, model_path)

    def progress(r: embedding.RunReport) -> None:
        if args.quiet:
            return
        done = r.chunks_done_before + r.chunks_done_now
        rate = r.images_done_now / r.seconds if r.seconds else 0.0
        remaining = max(r.items - done * args.chunk_size, 0)
        eta = remaining / rate / 60 if rate else 0.0
        print(
            f"  {r.pipeline}: {done}/{r.chunks_total} chunks · {rate:.1f} img/s · "
            f"peak worker {r.peak_worker_mb:.0f} MB · ETA {eta:.0f} min",
            file=sys.stderr,
            flush=True,
        )

    pipeline = f"{args.model}@{args.crops}"
    access_log.record(
        private_root,
        "embed-run-start",
        details={"pipeline": pipeline, "images": len(items), "scope": args.scope},
    )
    report = embedding.run(
        items,
        config,
        workers=workers,
        scope=args.scope,
        model_sha256=registry.sha256_of(model_path),
        chunk_size=args.chunk_size,
        max_chunks=args.max_chunks,
        progress=progress,
    )
    access_log.record(
        private_root,
        "embed-run-end",
        details={"pipeline": pipeline, "rows": report.rows_in_store, "complete": report.finalized},
    )
    return _emit(report.as_dict())


def cmd_embed_status(settings: Settings, _args: Namespace) -> int:
    private_root = _private_root(settings)
    pipelines = embedding.status(private_root)
    access_log.record(private_root, "embed-status", details={"pipelines": len(pipelines)})
    return _emit({"pipelines": pipelines})


# --------------------------------------------------------------------- protocols


def cmd_protocols_build(settings: Settings, args: Namespace) -> int:
    private_root = _private_root(settings)
    protocols.check_split(args.split)
    exclusions = exclusions_meta = None
    if args.list != "raw":
        from .noise import clean

        exclusions, exclusions_meta = clean.read_exclusions(
            private_root, clean.EXCLUSION_DIRS[args.list]
        )
    meta = protocols.build(
        private_root,
        catalog.read_catalog(private_root),
        research_set.read(private_root),
        splits.read(private_root),
        args.split,
        variant=args.list,
        exclusions=exclusions,
        exclusions_meta=exclusions_meta,
    )
    access_log.record(
        private_root,
        "protocols-build",
        split=args.split,
        details={"list": args.list, "unchanged": meta["unchanged"]},
    )
    return _emit(_suppressed(meta))


def cmd_protocols_status(settings: Settings, _args: Namespace) -> int:
    private_root = _private_root(settings)
    out = {}
    for split in protocols.ALLOWED_SPLITS:
        for variant in protocols.VARIANTS:
            meta_file = protocols.split_dir(private_root, split, variant) / "meta.json"
            if meta_file.is_file():
                name = split if variant == "raw" else f"{split}-{variant}"
                out[name] = _suppressed(json.loads(meta_file.read_text()))
    access_log.record(private_root, "protocols-status", details={"splits": len(out)})
    return _emit({"protocols": out})


def _suppressed(meta: dict[str, Any]) -> dict[str, Any]:
    """Identity counts below 10 shown as '<10' (same rule as the benchmark)."""
    counts = {
        name: {k: (benchmark.people(v) if "identit" in k else v) for k, v in c.items()}
        for name, c in meta.get("counts", {}).items()
    }
    return {**meta, "counts": counts}


# --------------------------------------------------------------------- benchmark


def cmd_benchmark_run(settings: Settings, args: Namespace) -> int:
    private_root = _private_root(settings)
    protocols.check_split(args.split)
    pipelines = [p.strip() for p in args.pipelines.split(",") if p.strip()]
    for name in pipelines:
        benchmark.parse_pipeline(name)
    access_log.record(
        private_root,
        "benchmark-run-start",
        split=args.split,
        details={"pipelines": len(pipelines), "replicates": args.bootstrap},
    )

    def progress(message: str) -> None:
        if not args.quiet:
            print(f"  {message}", file=sys.stderr, flush=True)

    run_name, metrics = benchmark.run(
        private_root,
        args.split,
        pipelines,
        replicates=args.bootstrap,
        seed=args.seed,
        variant=args.list,
        progress=progress,
    )
    access_log.record(
        private_root, "benchmark-run-end", split=args.split, details={"run": run_name}
    )
    return _emit(
        {
            "run": run_name,
            "split": args.split,
            "lists": args.list,
            "identities_evaluated": metrics["identities_evaluated"],
            "headline": benchmark.headline(metrics),
            "written": ["metrics.json", "report.md"],
        }
    )
