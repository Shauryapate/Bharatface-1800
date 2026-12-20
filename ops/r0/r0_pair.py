"""After R0b: the two training stores must agree on every shared field (as R1 requires).

python -I r0_pair.py PRIVATE_ROOT
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

try:  # an import-time failure prints one fixed line, never a traceback (a path)
    from bharatface.studies.fusion import SHARED_STORE_FIELDS
except Exception:  # noqa: BLE001 - never print details
    print("STOP: the pair check could not load the modules it needs", file=sys.stderr)
    raise SystemExit(1) from None

STORES = ("sface__scrfd__train", "arcface_r50__scrfd__train")


def compare(root: Path) -> list[str]:
    a, b = (json.loads((Path(root) / "embeddings" / n / "meta.json").read_text()) for n in STORES)
    return [f for f in SHARED_STORE_FIELDS if a.get(f) != b.get(f)]


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        raise SystemExit("STOP: usage: r0_pair.py PRIVATE_ROOT")
    differ = compare(Path(argv[0]))
    if differ:
        raise SystemExit(f"STOP: the stores differ in {differ}")
    print(f"stores agree on {len(SHARED_STORE_FIELDS)} fields")
    return 0


def _entry(argv: list[str]) -> int:
    """A refusal's own message, or one fixed line for anything unexpected (no
    traceback, which could name a path)."""
    try:
        return main(argv)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("STOP: the pair check was interrupted", file=sys.stderr)
        return 130
    except Exception:  # noqa: BLE001 - never print details
        print("STOP: the pair check failed (internal error)", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(_entry(sys.argv[1:]))
