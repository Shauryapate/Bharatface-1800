"""Phase-3 CLI commands: model weights and face alignment.

Same rules as the data-layer commands: every command that touches private data
appends to ``access.log``, and every command prints aggregate counts only.
Progress goes to stderr as counts and rates, never per image.
"""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

from .config import Settings
from .data import catalog, research_set
from .privacy import access_log
from .vision import alignment, registry, report

YUNET_DEFAULT = {"3a": "crops", "3b": "off"}


def _emit(payload: dict[str, Any]) -> int:
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _private_root(settings: Settings) -> Path:
    root = settings.paths.private_root
    if not root.is_dir():
        raise FileNotFoundError("private root does not exist; run 'bharatface init-private' first")
    return root


# --------------------------------------------------------------------- models


def cmd_models_list(settings: Settings, _args: Namespace) -> int:
    rows = []
    for spec in registry.manifest().values():
        check = registry.verify(settings.paths.models_root, spec)
        rows.append({"kind": spec.kind, "licence": spec.licence, **check.as_dict()})
    return _emit({"models_root": "<configured>", "models": rows})


def cmd_models_fetch(settings: Settings, args: Namespace) -> int:
    """Install every manifest entry: import local copies, download the rest."""
    root = settings.paths.models_root
    root.mkdir(parents=True, exist_ok=True)
    import_root = Path(args.import_root) if args.import_root else None
    actions, failures = {}, {}
    for spec in registry.manifest().values():
        try:
            actions[spec.name] = registry.install(root, spec, import_root)
        except (registry.ModelError, OSError) as exc:
            failures[spec.name] = f"{type(exc).__name__}: {exc}"
    checks = [registry.verify(root, s).as_dict() for s in registry.manifest().values()]
    _emit({"actions": actions, "failures": failures, "verification": checks})
    return 0 if not failures and all(c["ok"] for c in checks) else 1


def cmd_models_verify(settings: Settings, _args: Namespace) -> int:
    checks = [
        registry.verify(settings.paths.models_root, s).as_dict()
        for s in registry.manifest().values()
    ]
    _emit({"verification": checks, "all_ok": all(c["ok"] for c in checks)})
    return 0 if all(c["ok"] for c in checks) else 1


# --------------------------------------------------------------------- alignment


def _items(private_root: Path, stage: str) -> list[alignment.Item]:
    return alignment.stage_items(
        catalog.read_catalog(private_root), research_set.read(private_root), stage
    )


def cmd_align_run(settings: Settings, args: Namespace) -> int:
    private_root = _private_root(settings)
    dataset_root = settings.paths.dataset_root
    if dataset_root is None or not dataset_root.is_dir():
        raise FileNotFoundError("dataset root is not configured or not a directory")
    models_root = settings.paths.models_root
    scrfd = registry.require(models_root, "scrfd_10g")
    yunet_mode = args.yunet or YUNET_DEFAULT[args.stage]
    yunet = registry.require(models_root, "yunet_2023mar") if yunet_mode != "off" else None

    items = _items(private_root, args.stage)
    workers = args.workers or settings.resources.max_workers
    if not 1 <= workers <= settings.resources.max_workers:
        raise ValueError(f"workers must be between 1 and {settings.resources.max_workers}")

    config = alignment.JobConfig(
        stage=args.stage,
        dataset_root=dataset_root,
        private_root=private_root,
        scrfd_path=scrfd,
        yunet_path=yunet,
        write_yunet_crops=yunet_mode == "crops",
    )

    def progress(r: alignment.RunReport) -> None:
        if args.quiet:
            return
        done = r.chunks_done_before + r.chunks_done_now
        rate = r.images_done_now / r.seconds if r.seconds else 0.0
        remaining = (r.chunks_total - done) * args.chunk_size
        eta_min = remaining / rate / 60 if rate else 0.0
        print(
            f"  {r.stage}: {done}/{r.chunks_total} chunks · {rate:.1f} img/s · "
            f"peak worker {r.peak_worker_mb:.0f} MB · ETA {eta_min:.0f} min",
            file=sys.stderr,
            flush=True,
        )

    access_log.record(
        private_root,
        "align-run-start",
        dataset_read=True,
        details={"stage": args.stage, "images": len(items), "workers": workers},
    )
    result = alignment.run(
        items,
        config,
        workers=workers,
        chunk_size=args.chunk_size,
        max_chunks=args.max_chunks,
        meta_extra={
            "scrfd_sha256": registry.sha256_of(scrfd),
            "yunet": yunet_mode,
        },
        progress=progress,
    )
    merged = alignment.merge(private_root)
    access_log.record(
        private_root,
        "align-run-end",
        dataset_read=True,
        details={
            "stage": args.stage,
            "images_done": result.images_done_now,
            "complete": result.complete,
        },
    )
    payload = result.as_dict()
    payload["detections_rows_total"] = merged
    payload["yunet"] = yunet_mode
    return _emit(payload)


def _chunk_size(private_root: Path, stage: str) -> int:
    """The chunk size a stage was started with (frozen in meta.json)."""
    meta = alignment.stage_dir(private_root, stage) / "meta.json"
    if meta.is_file():
        return int(json.loads(meta.read_text())["chunk_size"])
    return alignment.DEFAULT_CHUNK_SIZE


def cmd_align_status(settings: Settings, args: Namespace) -> int:
    private_root = _private_root(settings)
    stages = [args.stage] if args.stage else list(alignment.STAGES)
    progress = {}
    for stage in stages:
        items = _items(private_root, stage)
        chunks = alignment.chunk(items, _chunk_size(private_root, stage))
        done = alignment.completed_chunks(alignment.stage_dir(private_root, stage))
        progress[stage] = {
            "images": len(items),
            "chunks_total": len(chunks),
            "chunks_done": len(done & {cid for cid, _ in chunks}),
        }
    table = alignment.read_parts(private_root, stages)
    access_log.record(private_root, "align-status", details={"rows": table.num_rows})
    return _emit({"progress": progress, "results": report.summarise(table)})


def cmd_align_check(settings: Settings, _args: Namespace) -> int:
    private_root = _private_root(settings)
    table = alignment.read_parts(private_root)
    expected = {stage: _items(private_root, stage) for stage in alignment.STAGES}
    known = set(catalog.read_identities(private_root).column("pid").to_pylist())
    result = report.check(private_root, table, expected, known)
    access_log.record(private_root, "align-check", details={"overall": result["overall"]})
    _emit(result)
    return 0 if result["problems"] == 0 else 1
