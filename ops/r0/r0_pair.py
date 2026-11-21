"""After R0b: the two training stores must agree on every shared field (as R1 requires).

python -I r0_pair.py PRIVATE_ROOT
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from bharatface.studies.fusion import SHARED_STORE_FIELDS

STORES = ("sface__scrfd__train", "arcface_r50__scrfd__train")


def compare(root: Path) -> list[str]:
    a, b = (json.loads((Path(root) / "embeddings" / n / "meta.json").read_text()) for n in STORES)
    return [f for f in SHARED_STORE_FIELDS if a.get(f) != b.get(f)]


def main(argv: list[str]) -> int:
    differ = compare(Path(argv[0]))
    if differ:
        raise SystemExit(f"STOP: the stores differ in {differ}")
    print(f"stores agree on {len(SHARED_STORE_FIELDS)} fields")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
