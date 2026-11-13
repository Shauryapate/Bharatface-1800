"""Phase-6 CLI commands: noise audit, QA recall, review queue, password, freeze.

Output is aggregate counts and rates only; groups smaller than 10 people are
shown as "<10". Every command that reads private data appends to ``access.log``.
"""

from __future__ import annotations

import getpass
import json
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

from .config import Settings
from .data import catalog, qa_labels, research_set, splits
from .noise import audit, clean, qa, review, sandbox
from .privacy import access_log, credentials


def _emit(payload: dict[str, Any]) -> int:
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _private_root(settings: Settings) -> Path:
    root = settings.paths.private_root
    if not root.is_dir():
        raise FileNotFoundError("private root does not exist; run 'bharatface init-private' first")
    return root


def cmd_noise_audit(settings: Settings, _args: Namespace) -> int:
    root = _private_root(settings)
    meta = audit.run(root, catalog.read_catalog(root), research_set.read(root), splits.read(root))
    access_log.record(root, "noise-audit", details={"rules": meta["rules"]})
    return _emit({k: meta[k] for k in ("rules", "pipeline", "splits", "thresholds", "summary")})


def cmd_noise_qa(settings: Settings, _args: Namespace) -> int:
    root = _private_root(settings)
    _, identities, _, _ = audit.read(root)
    result = qa.recall(identities, qa_labels.read(root))
    access_log.record(root, "noise-qa")
    return _emit(result)


def cmd_noise_freeze(settings: Settings, _args: Namespace) -> int:
    root = _private_root(settings)
    meta = clean.freeze(root)
    access_log.record(root, "noise-freeze", details={"status": meta["status"]})
    return _emit(meta)


def cmd_review_queue(settings: Settings, args: Namespace) -> int:
    root = _private_root(settings)
    result = review.build(
        root, size=args.size, controls=args.controls, pair_items=args.pairs, replace=args.replace
    )
    access_log.record(root, "review-queue", details={"items": result["items"]})
    return _emit(result)


def cmd_review_status(settings: Settings, _args: Namespace) -> int:
    root = _private_root(settings)
    result = review.precision(root)
    access_log.record(root, "review-status", details=result["progress"])
    return _emit(result)


def cmd_review_set_password(settings: Settings, args: Namespace) -> int:
    root = _private_root(settings)
    if args.password_stdin:
        password = sys.stdin.readline().rstrip("\n")
    else:
        password = getpass.getpass("New review password (12+ characters): ")
        if password != getpass.getpass("Repeat it: "):
            print("the two entries differ; nothing changed", file=sys.stderr)
            return 1
    credentials.set_password(root, password)
    access_log.record(root, "review-set-password")
    return _emit({"password": "set", "stored_as": "scrypt hash"})


def cmd_review_sandbox(_settings: Settings, args: Namespace) -> int:
    out = Path(args.out).expanduser()
    if out.exists() and any(out.iterdir()):
        raise ValueError("the sandbox folder must be new or empty")
    facts = sandbox.create(out)
    meta = audit.run(
        out,
        catalog.read_catalog(out),
        research_set.read(out),
        splits.read(out),
    )
    queue = review.build(out, size=20, controls=4, pair_items=2)
    clean.freeze(out)
    return _emit(
        {
            "sandbox": "created (synthetic cartoon faces, no real people)",
            "identities": len(facts["pids"]),
            "audit": meta["summary"],
            "queue_items": queue["items"],
            "next": "set a password, then start the app with BF_PRIVATE_HOST pointing here",
        }
    )
