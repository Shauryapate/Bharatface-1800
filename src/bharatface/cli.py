"""``bharatface`` command-line interface.

Phase 1 commands:

* ``info``         show settings, with paths replaced by placeholders
* ``doctor``       check the environment: Python, paths, permissions
* ``bench-cpu``    single-thread CPU benchmark (Docker vs native comparison)
* ``privacy-scan`` run the privacy guard over the project folder

Output never contains dataset paths, filenames or IDs.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import stat
import sys
from pathlib import Path

from . import __version__
from .config import ConfigError, Settings, load_settings
from .errors import BharatFaceError
from .logs import RedactingFilter, configure_logging, redaction_pairs


def _cmd_info(settings: Settings, _args: argparse.Namespace) -> int:
    payload = {
        "version": __version__,
        "config_source": settings.source,
        "dataset_root": "<configured>" if settings.paths.dataset_root else "<not set>",
        "private_root": "<configured>",
        "max_workers": settings.resources.max_workers,
        "memory_limit_gb": settings.resources.memory_limit_gb,
        "api": f"{settings.api.host}:{settings.api.port}",
        "demo": f"{settings.demo.host}:{settings.demo.port}",
    }
    print(json.dumps(payload, indent=2))
    return 0


def _check(label: str, ok: bool, detail: str = "") -> bool:
    mark = "ok  " if ok else "FAIL"
    print(f"[{mark}] {label}{(' - ' + detail) if detail else ''}")
    return ok


def _cmd_doctor(settings: Settings, args: argparse.Namespace) -> int:
    results = [
        _check("python >= 3.11", sys.version_info >= (3, 11), platform.python_version()),
        _check(
            "worker budget",
            settings.resources.max_workers <= (os.cpu_count() or 1),
            f"{settings.resources.max_workers} of {os.cpu_count()} logical CPUs",
        ),
    ]

    dataset = settings.paths.dataset_root
    if dataset is None:
        results.append(
            _check("dataset root configured", not args.require_dataset, "not set (BF_DATASET_ROOT)")
        )
    else:
        exists = dataset.is_dir()
        results.append(_check("dataset root exists", exists))
        if exists:
            results.append(_check("dataset root readable", os.access(dataset, os.R_OK | os.X_OK)))
            writable = os.access(dataset, os.W_OK)
            # Inside the lab container the dataset is mounted read-only; natively it is
            # the owner's folder, so writability is reported, not failed.
            _check(
                "dataset mounted read-only",
                not writable,
                "read-only" if not writable else "writable (expected outside Docker)",
            )

    private = settings.paths.private_root
    if private.is_dir():
        mode = stat.S_IMODE(private.stat().st_mode)
        results.append(_check("private root exists", True))
        results.append(
            _check(
                "private root not readable by others", mode & 0o077 == 0, f"permissions {oct(mode)}"
            )
        )
        results.append(_check("private root writable", os.access(private, os.W_OK)))
    else:
        results.append(
            _check("private root exists", not args.require_private, "missing (created in phase 2)")
        )

    failed = results.count(False)
    print(f"doctor: {len(results) - failed} passed, {failed} failed")
    return 1 if failed else 0


def _cmd_bench(_settings: Settings, args: argparse.Namespace) -> int:
    from .bench import run_benchmark

    result = run_benchmark(repeats=args.repeats, frames=args.frames)
    print(json.dumps(result.as_dict(), indent=2))
    return 0


def _cmd_privacy_scan(settings: Settings, args: argparse.Namespace) -> int:
    from .privacy import guard

    repo = Path(args.repo).resolve()
    return guard.run(guard.iter_tree(repo), repo, settings.paths.private_root)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bharatface", description="BharatFace-1800 lab CLI")
    parser.add_argument("--config", help="YAML config file (overrides BF_CONFIG)")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="show settings (paths redacted)").set_defaults(func=_cmd_info)

    doctor = sub.add_parser("doctor", help="check the environment")
    doctor.add_argument("--require-dataset", action="store_true")
    doctor.add_argument("--require-private", action="store_true")
    doctor.set_defaults(func=_cmd_doctor)

    bench = sub.add_parser("bench-cpu", help="single-thread CPU benchmark")
    bench.add_argument("--repeats", type=int, default=5)
    bench.add_argument("--frames", type=int, default=200)
    bench.set_defaults(func=_cmd_bench)

    scan = sub.add_parser("privacy-scan", help="run the privacy guard over a folder")
    scan.add_argument("--repo", default=".")
    scan.set_defaults(func=_cmd_privacy_scan)

    _add_data_commands(sub)
    return parser


def _add_data_commands(sub) -> None:
    """Phase-2 commands. Imported lazily so ``info`` stays fast and dependency-light."""
    from . import cli_data

    sub.add_parser(
        "init-private", help="create the private folder, its sub-folders and keys"
    ).set_defaults(func=cli_data.cmd_init_private)

    catalog = sub.add_parser("catalog", help="build or inspect the image catalogue")
    catalog_sub = catalog.add_subparsers(dest="catalog_command", required=True)
    build = catalog_sub.add_parser("build", help="scan the dataset and write the catalogue")
    build.add_argument("--quiet", action="store_true", help="no progress on stderr")
    build.set_defaults(func=cli_data.cmd_catalog_build)
    catalog_sub.add_parser("status", help="summarise the catalogue on disk").set_defaults(
        func=cli_data.cmd_catalog_status
    )
    catalog_sub.add_parser("check", help="integrity checks over the catalogue").set_defaults(
        func=cli_data.cmd_catalog_check
    )

    inspect_cmd = sub.add_parser(
        "inspect-folders", help="report on suspected-duplicate and unexplained folders"
    )
    inspect_cmd.add_argument("--out", help="also write the report as JSON to this path")
    inspect_cmd.set_defaults(func=cli_data.cmd_inspect_folders)

    split = sub.add_parser("split", help="assign identities to train/val/test")
    split.add_argument("--dry-run", action="store_true", help="report without writing")
    split.add_argument(
        "--replace-frozen-split",
        action="store_true",
        help="replace an existing (frozen) split file; needs a decision row first",
    )
    split.set_defaults(func=cli_data.cmd_split)

    research = sub.add_parser("research-set", help="select the experiment subset")
    research.add_argument("--max-punches", type=int, default=24)
    research.set_defaults(func=cli_data.cmd_research_set)

    sub.add_parser("qa-labels", help="load the reviewer sheets").set_defaults(
        func=cli_data.cmd_qa_labels
    )

    export = sub.add_parser("export", help="copy aggregate files through the export gate")
    export.add_argument("source")
    export.add_argument("destination")
    export.set_defaults(func=cli_data.cmd_export)

    forget = sub.add_parser("forget", help="erase one identity's derived data")
    forget.add_argument("--pid", help="pseudonymous id")
    forget.add_argument("--employee-id", help="employee id (hashed immediately, never stored)")
    forget.add_argument("--confirm", action="store_true", help="actually delete")
    forget.set_defaults(func=cli_data.cmd_forget)

    log = sub.add_parser("access-log", help="summarise or tail the private access log")
    log.add_argument("--tail", type=int, help="print the last N entries instead")
    log.set_defaults(func=cli_data.cmd_access_log)

    _add_vision_commands(sub)
    _add_eval_commands(sub)
    _add_noise_commands(sub)
    _add_study_commands(sub)


def _add_study_commands(sub) -> None:
    """Phase-7 commands: frozen plan, SFace clean list, P4, RQ1, RQ2, RQ4."""
    from . import cli_studies
    from .protocols.build import ALLOWED_SPLITS

    study = sub.add_parser("study", help="studies RQ1, RQ2, RQ4 (phase 7), RQ3, RQ6")
    study_sub = study.add_subparsers(dest="study_command", required=True)
    study_sub.add_parser("plan", help="the frozen analysis plan and its hash").set_defaults(
        func=cli_studies.cmd_study_plan
    )
    split_help = f"one of {', '.join(ALLOWED_SPLITS)}"
    sface = study_sub.add_parser("sface-list", help="audit with SFace, build clean-sface lists")
    sface.add_argument("--split", default="val", help=split_help)
    sface.set_defaults(func=cli_studies.cmd_study_sface_list)
    p4 = study_sub.add_parser("p4", help="freeze the P4 longitudinal lists")
    p4.add_argument("--split", default="val", help=split_help)
    p4.add_argument("--lists", help="comma-separated; default: the plan's lists")
    p4.set_defaults(func=cli_studies.cmd_study_p4)
    for name, help_text, func in (
        ("rq1", "cross- vs same-quality miss rates", cli_studies.cmd_study_rq1),
        ("rq2", "models, licence cost, detector, ms per image", cli_studies.cmd_study_rq2),
        ("rq4", "template ageing and the rolling template", cli_studies.cmd_study_rq4),
    ):
        p = study_sub.add_parser(name, help=help_text)
        p.add_argument("--split", default="val", help=split_help)
        p.add_argument("--lists", help="comma-separated; default: the plan's lists")
        p.add_argument("--bootstrap", type=int, help="replicates; default: the plan's")
        p.add_argument("--seed", type=int, help="default: the plan's")
        p.add_argument("--quiet", action="store_true", help="no progress on stderr")
        p.set_defaults(func=func)
    _add_rq3_commands(sub, study_sub, split_help)
    _add_rq6_commands(sub, study_sub, split_help)


def _add_rq3_commands(sub, study_sub, split_help: str) -> None:
    """Phase-8 commands (RQ3): quality plan / features / fit, and 'study rq3'."""
    from . import cli_quality

    quality = sub.add_parser("quality", help="image-quality features and models (phase 8)")
    quality_sub = quality.add_subparsers(dest="quality_command", required=True)
    quality_sub.add_parser("plan", help="the frozen RQ3 plan and its hash").set_defaults(
        func=cli_quality.cmd_quality_plan
    )
    feats = quality_sub.add_parser("features", help="tabulate probe quality features")
    feats.add_argument("--split", required=True, help=split_help)
    feats.set_defaults(func=cli_quality.cmd_quality_features)
    fit = quality_sub.add_parser("fit", help="fit and freeze the quality models (train only)")
    fit.add_argument("--split", default="train", help="train (val and test are refused)")
    fit.add_argument("--lists", help="comma-separated; default: the plan's lists")
    fit.add_argument("--bootstrap", type=int, help="replicates; default: the plan's")
    fit.add_argument("--seed", type=int, help="default: the plan's")
    fit.add_argument("--quiet", action="store_true", help="no progress on stderr")
    fit.set_defaults(func=cli_quality.cmd_quality_fit)

    rq3 = study_sub.add_parser("rq3", help="learned quality vs blur and detector confidence")
    rq3.add_argument("--split", default="val", help=split_help)
    rq3.add_argument("--lists", help="comma-separated; default: the plan's lists")
    rq3.add_argument("--bootstrap", type=int, help="replicates; default: the plan's")
    rq3.add_argument("--seed", type=int, help="default: the plan's")
    rq3.add_argument("--quiet", action="store_true", help="no progress on stderr")
    rq3.set_defaults(func=cli_quality.cmd_study_rq3)


def _add_rq6_commands(sub, study_sub, split_help: str) -> None:
    """Phase-9 commands (RQ6): fusion plan / fit, and 'study rq6'."""
    from . import cli_fusion

    fusion = sub.add_parser("fusion", help="calibration and quality-aware fusion (phase 9)")
    fusion_sub = fusion.add_subparsers(dest="fusion_command", required=True)
    fusion_sub.add_parser("plan", help="the frozen RQ6 plan and the appendix state").set_defaults(
        func=cli_fusion.cmd_fusion_plan
    )
    emb = fusion_sub.add_parser("embed", help="build the training-only stores (train only)")
    emb.add_argument("--split", default="train", help="train (val and test are refused)")
    emb.add_argument(
        "--pipelines", help="comma-separated, e.g. sface@scrfd; default: every configured pipeline"
    )
    emb.add_argument("--quiet", action="store_true", help="no progress on stderr")
    emb.set_defaults(func=cli_fusion.cmd_fusion_embed)
    fit = fusion_sub.add_parser("fit", help="fit and freeze the RQ6 models (train only)")
    fit.add_argument("--split", default="train", help="train (val and test are refused)")
    fit.add_argument("--lists", help="comma-separated; default: the plan's lists")
    fit.add_argument("--bootstrap", type=int, help="replicates; default: the plan's")
    fit.add_argument("--seed", type=int, help="default: the plan's")
    fit.add_argument("--quiet", action="store_true", help="no progress on stderr")
    fit.set_defaults(func=cli_fusion.cmd_fusion_fit)

    rq6 = study_sub.add_parser("rq6", help="calibration and fusion vs the cosine baseline")
    rq6.add_argument("--split", default="val", help=split_help)
    rq6.add_argument("--lists", help="comma-separated; default: the plan's lists")
    rq6.add_argument("--bootstrap", type=int, help="replicates; default: the plan's")
    rq6.add_argument("--seed", type=int, help="default: the plan's")
    rq6.add_argument("--quiet", action="store_true", help="no progress on stderr")
    rq6.set_defaults(func=cli_fusion.cmd_study_rq6)


def _add_noise_commands(sub) -> None:
    """Phase-6 commands: noise audit, review queue and password, clean lists."""
    from . import cli_noise
    from .noise import review

    noise = sub.add_parser("noise", help="label-noise audit (phase 6)")
    noise_sub = noise.add_subparsers(dest="noise_command", required=True)
    noise_sub.add_parser("audit", help="cluster each identity, flag noise").set_defaults(
        func=cli_noise.cmd_noise_audit
    )
    noise_sub.add_parser("qa", help="audit recall on the QA reviewers' labels").set_defaults(
        func=cli_noise.cmd_noise_qa
    )
    noise_sub.add_parser(
        "freeze", help="write the exclusion list from flags and review decisions"
    ).set_defaults(func=cli_noise.cmd_noise_freeze)

    rev = sub.add_parser("review", help="the owner's review queue (phase 6)")
    rev_sub = rev.add_subparsers(dest="review_command", required=True)
    queue = rev_sub.add_parser("queue", help="build the blinded review queue")
    queue.add_argument("--size", type=int, default=review.DEFAULT_SIZE)
    queue.add_argument("--controls", type=int, default=review.DEFAULT_CONTROLS)
    queue.add_argument("--pairs", type=int, default=review.DEFAULT_PAIRS)
    queue.add_argument("--replace", action="store_true", help="rebuild (only before decisions)")
    queue.set_defaults(func=cli_noise.cmd_review_queue)
    rev_sub.add_parser("status", help="progress and measured precision").set_defaults(
        func=cli_noise.cmd_review_status
    )
    pw = rev_sub.add_parser("set-password", help="set the review interface password")
    pw.add_argument("--password-stdin", action="store_true", help="read it from stdin")
    pw.set_defaults(func=cli_noise.cmd_review_set_password)
    sb = rev_sub.add_parser("sandbox", help="create a synthetic private folder to try the UI")
    sb.add_argument("--out", required=True, help="a new or empty folder")
    sb.set_defaults(func=cli_noise.cmd_review_sandbox)


def _add_eval_commands(sub) -> None:
    """Phase-4 commands: embeddings, protocols and the pretrained benchmark."""
    from . import benchmark, cli_eval
    from .metrics import bootstrap
    from .protocols.build import ALLOWED_SPLITS, VARIANTS
    from .vision.embed import RECOGNIZERS
    from .vision.embedding import CROP_SOURCES, DEFAULT_CHUNK_SIZE, SCOPES

    embed = sub.add_parser("embed", help="compute face embeddings from aligned crops (phase 4)")
    embed_sub = embed.add_subparsers(dest="embed_command", required=True)
    run = embed_sub.add_parser("run", help="embed every unfinished chunk of one pipeline")
    run.add_argument("--model", choices=sorted(RECOGNIZERS), required=True)
    run.add_argument("--crops", choices=CROP_SOURCES, default="scrfd")
    run.add_argument("--scope", choices=SCOPES, default="research")
    run.add_argument("--workers", type=int, help="default: resources.max_workers")
    run.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    run.add_argument("--max-chunks", type=int, help="stop after this many chunks (resumable)")
    run.add_argument("--quiet", action="store_true", help="no progress on stderr")
    run.set_defaults(func=cli_eval.cmd_embed_run)
    embed_sub.add_parser("status", help="stores and unfinished runs").set_defaults(
        func=cli_eval.cmd_embed_status
    )

    proto = sub.add_parser("protocols", help="build or show the frozen P1-P3 lists")
    proto_sub = proto.add_subparsers(dest="protocols_command", required=True)
    build = proto_sub.add_parser("build", help="freeze P1-P3 for a split (test is refused)")
    build.add_argument("--split", default="val", help=f"one of {', '.join(ALLOWED_SPLITS)}")
    build.add_argument("--list", choices=VARIANTS, default="raw")
    build.set_defaults(func=cli_eval.cmd_protocols_build)
    proto_sub.add_parser("status", help="frozen lists, counts and hashes").set_defaults(
        func=cli_eval.cmd_protocols_status
    )

    bench = sub.add_parser("benchmark", help="pretrained benchmark with identity bootstrap")
    bench_sub = bench.add_subparsers(dest="benchmark_command", required=True)
    brun = bench_sub.add_parser("run", help="score pipelines on a split's protocols")
    brun.add_argument("--split", default="val", help=f"one of {', '.join(ALLOWED_SPLITS)}")
    brun.add_argument("--pipelines", default=",".join(benchmark.DEFAULT_PIPELINES))
    brun.add_argument("--bootstrap", type=int, default=bootstrap.DEFAULT_REPLICATES)
    brun.add_argument("--seed", type=int, default=bootstrap.DEFAULT_SEED)
    brun.add_argument("--list", choices=VARIANTS, default="raw")
    brun.add_argument("--quiet", action="store_true", help="no progress on stderr")
    brun.set_defaults(func=cli_eval.cmd_benchmark_run)


def _add_vision_commands(sub) -> None:
    """Phase-3 commands: model weights and face alignment."""
    from . import cli_vision
    from .vision.alignment import DEFAULT_CHUNK_SIZE, STAGES

    models = sub.add_parser("models", help="list, fetch or verify model weights")
    models_sub = models.add_subparsers(dest="models_command", required=True)
    models_sub.add_parser("list", help="manifest with verification status").set_defaults(
        func=cli_vision.cmd_models_list
    )
    fetch = models_sub.add_parser("fetch", help="import local copies, download the rest")
    fetch.add_argument("--import-root", help="folder holding locally available weights")
    fetch.set_defaults(func=cli_vision.cmd_models_fetch)
    models_sub.add_parser(
        "verify", help="check every file against its pinned SHA-256"
    ).set_defaults(func=cli_vision.cmd_models_verify)

    align = sub.add_parser("align", help="detect and align faces (phase 3)")
    align_sub = align.add_subparsers(dest="align_command", required=True)
    run = align_sub.add_parser("run", help="process every unfinished chunk of a stage")
    run.add_argument("--stage", choices=STAGES, required=True)
    run.add_argument("--workers", type=int, help="default: resources.max_workers")
    run.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    run.add_argument("--max-chunks", type=int, help="stop after this many chunks (resumable)")
    run.add_argument(
        "--yunet",
        choices=("crops", "detect", "off"),
        help="comparison detector: default 'crops' for 3a, 'off' for 3b",
    )
    run.add_argument("--quiet", action="store_true", help="no progress on stderr")
    run.set_defaults(func=cli_vision.cmd_align_run)

    status = align_sub.add_parser("status", help="progress and aggregate results")
    status.add_argument("--stage", choices=STAGES)
    status.set_defaults(func=cli_vision.cmd_align_status)
    align_sub.add_parser("check", help="integrity of results and crops").set_defaults(
        func=cli_vision.cmd_align_check
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    configure_logging(args.log_level, settings.paths.dataset_root, settings.paths.private_root)
    try:
        return int(args.func(settings, args))
    except (OSError, ValueError, BharatFaceError) as exc:
        # An OS error names the file it failed on, so the message is redacted
        # with the same rules the logger uses before it reaches the terminal.
        redactor = RedactingFilter(
            redaction_pairs(settings.paths.dataset_root, settings.paths.private_root)
        )
        print(f"{type(exc).__name__}: {redactor.redact(str(exc))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
