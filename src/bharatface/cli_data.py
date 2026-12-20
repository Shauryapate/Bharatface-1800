"""Phase-2 CLI commands: the data layer.

Every command here reads private data, so every command:

1. requires a configured dataset root and private folder,
2. appends one line to ``access.log``,
3. prints **aggregate counts only** — never a path, a filename, an employee id
   or a pid (governance rule 1a: this output is what the AI assistant sees).

Commands are deliberately small wrappers: the logic lives in
:mod:`bharatface.data`, which is what the tests exercise.
"""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .config import Settings
from .data import (
    adapters,
    catalog,
    folders,
    inspect,
    integrity,
    pseudonymise,
    qa_labels,
    research_set,
    splits,
)
from .privacy import access_log, export, forget, guard

PRIVATE_SUBDIRS = (
    "secrets",
    "crops",
    "embeddings",
    "protocols",
    "runs",
    "gallery",
    "review",
    "exports",
)


def _emit(payload: dict[str, Any]) -> int:
    print(json.dumps(payload, indent=2, sort_keys=False, default=str))
    return 0


def _fail(message: str) -> int:
    print(json.dumps({"error": message}, indent=2), file=sys.stderr)
    return 1


def _private_root(settings: Settings) -> Path:
    root = settings.paths.private_root
    if not root.is_dir():
        raise FileNotFoundError("private root does not exist; run 'bharatface init-private' first")
    return root


def _dataset_root(settings: Settings) -> Path:
    root = settings.paths.dataset_root
    if root is None:
        raise FileNotFoundError("dataset root is not configured (BF_DATASET_ROOT)")
    if not root.is_dir():
        raise FileNotFoundError("dataset root is not a directory")
    return root


def _folders(settings: Settings, private_root: Path) -> list[folders.SourceFolder]:
    overrides = folders.load_status_overrides(private_root)
    return folders.discover(_dataset_root(settings), overrides)


# --------------------------------------------------------------------------- setup


def cmd_init_private(settings: Settings, _args: Namespace) -> int:
    """Create the private folder, its sub-folders and the keys. Idempotent."""
    root = settings.paths.private_root
    root.mkdir(parents=True, exist_ok=True)
    root.chmod(0o700)
    created = []
    for name in PRIVATE_SUBDIRS:
        path = root / name
        if not path.is_dir():
            path.mkdir(parents=True)
            created.append(name)
        path.chmod(0o700)
    # Generating a key is the only side effect that cannot be undone safely:
    # a new pseudonymisation key would change every pid in the catalogue.
    had_key = (root / pseudonymise.SECRETS_DIR / pseudonymise.PSEUDONYM_KEY).is_file()
    pseudonymise.ensure_key(root, pseudonymise.PSEUDONYM_KEY)
    access_log.record(root, "init-private", details={"created_subdirs": len(created)})
    return _emit(
        {
            "private_root": "<configured>",
            "permissions": oct(root.stat().st_mode & 0o777),
            "subdirs_created": created,
            "pseudonymisation_key": "reused" if had_key else "created",
        }
    )


# --------------------------------------------------------------------------- catalogue


def cmd_catalog_build(settings: Settings, args: Namespace) -> int:
    private_root = _private_root(settings)
    source_folders = _folders(settings, private_root)
    pseud = pseudonymise.Pseudonymiser.from_private_root(private_root)
    adapter = adapters.PrivateCorpusAdapter(source_folders)

    def progress(done: int, total: int) -> None:
        if not args.quiet:
            print(f"  hashing {done}/{total}", file=sys.stderr)

    table, identities, summary, employee_ids = catalog.build(
        adapter, source_folders, pseud, progress=progress
    )

    pids = set(table.column("pid").to_pylist())
    if len(pids) != len({e for e in employee_ids}):
        return _fail("pid collision detected: two employee ids share a pseudonym")

    sizes = catalog.write(private_root, table, identities)
    denylisted = pseudonymise.write_guard_denylist(private_root, employee_ids)
    access_log.record(
        private_root,
        "catalog-build",
        dataset_read=True,
        details={"images": summary.images, "identities": summary.identities},
    )
    payload = summary.as_dict()
    payload["written"] = sizes
    payload["privacy_guard_denylist_entries"] = denylisted
    return _emit(payload)


def cmd_catalog_status(settings: Settings, _args: Namespace) -> int:
    private_root = _private_root(settings)
    table = catalog.read_catalog(private_root)
    identities = catalog.read_identities(private_root)
    access_log.record(private_root, "catalog-status", details={"rows": table.num_rows})

    usable = [row for row in table.to_pylist() if row["usable"]]
    punches = sorted(identities.column("n_punches").to_pylist())
    payload = {
        "images": table.num_rows,
        "usable_images": len(usable),
        "identities": identities.num_rows,
        "identities_without_registration": sum(
            1 for v in identities.column("has_registration").to_pylist() if not v
        ),
        "images_by_layout": catalog.layout_counts(table),
        "punches_per_identity": research_set.distribution(punches),
        "span_days": research_set.distribution(identities.column("span_days").to_pylist()),
    }
    return _emit(payload)


def cmd_catalog_check(settings: Settings, _args: Namespace) -> int:
    """Integrity checks over the built catalogue."""
    private_root = _private_root(settings)
    table = catalog.read_catalog(private_root)
    identities = catalog.read_identities(private_root)
    try:
        source_folders = _folders(settings, private_root)
        identity_folders = sum(f.identity_dirs for f in source_folders if f.is_research_data)
    except FileNotFoundError:
        identity_folders = None
    checks = integrity.check(table, identities, identity_folders)
    access_log.record(
        private_root,
        "catalog-check",
        dataset_read=identity_folders is not None,
        details={"overall": integrity.verdict(checks)},
    )
    payload = integrity.as_dict(checks)
    _emit(payload)
    return 0 if payload["problems"] == 0 else 1


# --------------------------------------------------------------------------- inspection


def cmd_inspect_folders(settings: Settings, args: Namespace) -> int:
    private_root = _private_root(settings)
    source_folders = _folders(settings, private_root)
    report: dict[str, Any] = {
        "folders": [
            {
                "folder": f.name,
                "status": str(f.status),
                "reason": f.reason,
                "identity_subfolders": f.identity_dirs,
                "other_subfolders": f.other_dirs,
            }
            for f in source_folders
        ],
        "profiles": [],
        "comparisons": [],
        "corpus_overlap": [],
    }

    questioned = inspect.uncertain(source_folders)
    for folder in questioned:
        report["profiles"].append(inspect.profile(folder).as_dict())

    # A suspected duplicate is compared with the active folder of the same batch.
    for folder in questioned:
        if folder.status is not folders.FolderStatus.SUSPECTED_DUPLICATE:
            continue
        key = folders.normalise_batch(folder.name)
        twin = next(
            (
                f
                for f in source_folders
                if f is not folder
                and f.status is folders.FolderStatus.ACTIVE
                and folders.normalise_batch(f.name) == key
            ),
            None,
        )
        if twin is not None:
            report["comparisons"].append(inspect.compare(folder, twin).as_dict())

    # An unexplained folder is compared with the whole active corpus, limited to
    # the file sizes it actually contains.
    # Employee ids of the active corpus, from its identity folder names. Held in
    # memory only, to count overlap; never printed, logged or written.
    known_ids = {
        d.name
        for f in source_folders
        if f.is_research_data
        for d in f.path.iterdir()
        if d.is_dir() and folders.IDENTITY_DIR.match(d.name)
    }
    for folder in questioned:
        if folder.status is not folders.FolderStatus.UNDER_INSPECTION:
            continue
        sizes = inspect.file_sizes(folder)
        active_hashes = inspect.active_file_hashes(source_folders, sizes)
        report["corpus_overlap"].append(
            inspect.against_corpus(folder, active_hashes, known_ids).as_dict()
        )

    access_log.record(
        private_root,
        "inspect-folders",
        dataset_read=True,
        details={"folders_examined": len(questioned)},
    )
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return _emit(report)


# --------------------------------------------------------------------------- split


def cmd_split(settings: Settings, args: Namespace) -> int:
    private_root = _private_root(settings)
    if (
        not args.dry_run
        and (private_root / splits.SPLITS_FILE).exists()
        and not getattr(args, "replace_frozen_split", False)
    ):
        return _fail(
            "a split file already exists and is frozen; replacing it changes every later "
            "result. Repeat with --replace-frozen-split only if that is intended"
        )
    replacing = bool(
        not args.dry_run
        and (private_root / splits.SPLITS_FILE).exists()
        and getattr(args, "replace_frozen_split", False)
    )
    if replacing:
        print(
            "warning: replacing the frozen split file; every later result changes", file=sys.stderr
        )
    identities = catalog.read_identities(private_root)
    pseud = pseudonymise.Pseudonymiser.from_private_root(private_root)
    pairs = list(
        zip(
            identities.column("pid").to_pylist(),
            identities.column("batch_key").to_pylist(),
            strict=True,
        )
    )
    assignment = splits.assign(pairs, pseud)
    summary = splits.summarise(assignment, pairs)
    if not args.dry_run:
        size = splits.write(private_root, splits.table(assignment, pseud))
    access_log.record(
        private_root,
        "split",
        details={
            "identities": summary.identities,
            "dry_run": args.dry_run,
            "replaced_frozen_split": replacing,
        },
    )
    payload = summary.as_dict()
    payload["written_bytes"] = None if args.dry_run else size
    return _emit(payload)


# --------------------------------------------------------------------------- research set


def cmd_research_set(settings: Settings, args: Namespace) -> int:
    private_root = _private_root(settings)
    table = catalog.read_catalog(private_root)
    rows = [row for row in table.to_pylist() if row["usable"]]
    selected, summary = research_set.select(rows, max_punches=args.max_punches)
    size = research_set.write(private_root, selected)
    access_log.record(
        private_root,
        "research-set",
        details={"images": summary.images, "max_punches": args.max_punches},
    )
    payload = summary.as_dict()
    payload["written_bytes"] = size
    payload["max_punches"] = args.max_punches
    return _emit(payload)


# --------------------------------------------------------------------------- QA labels


def cmd_qa_labels(settings: Settings, _args: Namespace) -> int:
    private_root = _private_root(settings)
    dataset_root = _dataset_root(settings)
    source_folders = _folders(settings, private_root)
    reference = [f for f in source_folders if f.status is folders.FolderStatus.REFERENCE]
    if not reference:
        return _fail("no reference folder found to read QA sheets from")
    pseud = pseudonymise.Pseudonymiser.from_private_root(private_root)
    known = set(catalog.read_identities(private_root).column("pid").to_pylist())

    rows: list[dict[str, Any]] = []
    summaries = []
    for folder in reference:
        found, summary = qa_labels.load(folder.path, pseud, known)
        rows.extend(found)
        summaries.append(summary.as_dict())
    size = qa_labels.write(private_root, rows)
    access_log.record(private_root, "qa-labels", dataset_read=True, details={"rows": len(rows)})
    _ = dataset_root
    return _emit({"sources": summaries, "rows_written": len(rows), "written_bytes": size})


# --------------------------------------------------------------------------- privacy


def _known_ids(private_root: Path) -> export.KnownIds | None:
    """The catalogue's pid and image id columns, read only, for the export gate."""
    path = private_root / catalog.CATALOG_FILE
    if not path.is_file():
        return None
    table = pq.read_table(path, columns=["pid", "image_id"])
    return export.KnownIds(
        [*table.column("pid").to_pylist(), *table.column("image_id").to_pylist()]
    )


def cmd_export(settings: Settings, args: Namespace) -> int:
    private_root = _private_root(settings)
    source = Path(args.source).expanduser().resolve()
    destination = Path(args.destination).expanduser().resolve()
    if not source.is_dir():
        return _fail("export source is not a directory")
    known = _known_ids(private_root)
    check = "applied" if known is not None else "skipped: no catalogue"
    # The guard's keyed denylist also checks content and paths for real ids (audit c08).
    denylist = guard.IdDenylist.load(private_root)
    denylist_check = "applied" if denylist is not None else "skipped: no denylist"
    result = export.export(source, destination, known, denylist)
    access_log.record(
        private_root,
        "export",
        details={
            "allowed": len(result.allowed),
            "refused": len(result.refused),
            "known_id_check": check,
            "denylist_check": denylist_check,
        },
    )
    # File names are printed because they are the caller's own export folder,
    # and the gate has already refused any name containing an identifier.
    _emit({**result.as_dict(), "known_id_check": check, "denylist_check": denylist_check})
    return 0 if result.ok else 1


def cmd_forget(settings: Settings, args: Namespace) -> int:
    private_root = _private_root(settings)
    if args.employee_id:
        pseud = pseudonymise.Pseudonymiser.from_private_root(private_root, create=False)
        employee_id = qa_labels.normalise_id(str(args.employee_id))
        if employee_id is None:
            return _fail("--employee-id must be a numeric employee id")
        pid = pseud.pid(employee_id)
        if not forget.pid_present(private_root, pid):
            # The id is not echoed back. --pid stays a no-op for an unknown pid so
            # that re-running an interrupted erasure (A118) still works.
            return _fail(
                "no rows or folders match that employee id; nothing was erased or logged. "
                "If this follows an interrupted or unlogged erasure (A118), ask the owner "
                "to run it with --pid"
            )
    else:
        pid = args.pid
    if not pid:
        return _fail("give --pid or --employee-id")
    result = forget.forget(private_root, pid, confirm=args.confirm)
    payload = result.as_dict()
    if not args.confirm:
        payload["note"] = "dry run: nothing was deleted. Repeat with --confirm."
    return _emit(payload)


def cmd_access_log(settings: Settings, args: Namespace) -> int:
    private_root = _private_root(settings)
    if args.tail:
        for entry in access_log.read(private_root, limit=args.tail):
            print(json.dumps(entry, sort_keys=True))
        return 0
    return _emit(access_log.summary(private_root))
