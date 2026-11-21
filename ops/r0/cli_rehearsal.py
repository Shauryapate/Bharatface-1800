"""Rehearsal only: the real CLI with the packaged training configuration swapped.

    python -P /rehearsal/cli_rehearsal.py fusion embed --split train --pipelines sface@scrfd

Mounted only by ``r0-step.sh rehearsal``; a real R0 run never sees it and runs
``python -P -m bharatface.cli`` instead. The swap replaces exactly two globals of
``bharatface.studies.plan_rq6`` - the bytes of the packaged training
configuration and its pinned hash - so everything else runs unchanged: the real
loader (``load_training`` with its hash and version checks), the CLI and its
split check, ``--pipelines``, ``fusion.embed.run`` with the P1 pins on, the real
weights check and model, the store writer and the access log.
"""

from __future__ import annotations

import hashlib
import os
import sys
from collections.abc import Callable
from pathlib import Path

DEFAULT_CONFIG = "/rehearsal/config.yaml"


def swap_config(data: bytes, *, patch: Callable = setattr) -> str:
    from bharatface.studies import plan_rq6

    packaged = plan_rq6._bytes
    digest = hashlib.sha256(data).hexdigest()
    patch(
        plan_rq6,
        "_bytes",
        lambda name: data if name == plan_rq6.TRAIN_CONFIG_FILE else packaged(name),
    )
    patch(plan_rq6, "TRAIN_CONFIG_SHA256", digest)
    plan_rq6.load_training.cache_clear()
    return digest


def main(argv: list[str], *, config: Path | None = None, patch: Callable = setattr) -> int:
    path = Path(config or os.environ.get("BF_REHEARSAL_CONFIG", DEFAULT_CONFIG))
    if not path.is_file():
        raise SystemExit("STOP: not a rehearsal (no synthetic training configuration)")
    swap_config(path.read_bytes(), patch=patch)
    from bharatface.cli import main as cli_main

    return cli_main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
