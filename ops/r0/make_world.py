"""Build the synthetic rehearsal world and its synthetic training configuration.

    python -I make_world.py OUT_DIR [--train 900 --val 8 --test 4 --punches 2 --seed 7]

Generated data only (the test-suite world builders). Writes OUT_DIR/private (the
world), OUT_DIR/config.yaml (the real training configuration with the world's
own P1/P2/feature pins and the real weights pins) and OUT_DIR/config.sha256.
Refuses an OUT_DIR inside the repository or inside the real private folder.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REAL_PRIVATE = Path.home() / "bharatface-private"


def build(out: Path, *, train: int, val: int, test: int, punches: int, seed: int) -> Path:
    out = out.resolve()
    for forbidden in (REPO, REAL_PRIVATE.resolve()):
        if out == forbidden or forbidden in out.parents:
            raise SystemExit(
                "STOP: the rehearsal folder must be outside the repository and the private folder"
            )
    sys.path.insert(0, str(REPO / "tests"))
    import yaml
    from conftest_quality import build_quality_lists, make_quality_world
    from conftest_rq6 import training_config_for, write_registration_crops

    from bharatface.quality import features as qf

    root = out / "private"
    world = make_quality_world(root, train=train, val=val, test=test, punches=punches, seed=seed)
    build_quality_lists(root, world)
    qf.write(
        root,
        "train",
        qf.compute(
            root,
            world["catalog"],
            world["research"],
            world["splits"],
            qf.read_detections(root),
            "train",
        ),
    )
    write_registration_crops(root, world)
    cfg = training_config_for(root)  # real weights pins; the world's own list and feature pins
    cfg.pop("sha256")
    data = yaml.safe_dump(cfg, sort_keys=False).encode()
    (out / "config.yaml").write_bytes(data)
    (out / "config.sha256").write_text(hashlib.sha256(data).hexdigest())
    return root


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="make_world.py")
    p.add_argument("out", type=Path)
    for name, default in (("train", 900), ("val", 8), ("test", 4), ("punches", 2), ("seed", 7)):
        p.add_argument(f"--{name}", type=int, default=default)
    a = p.parse_args(argv)
    root = build(a.out, train=a.train, val=a.val, test=a.test, punches=a.punches, seed=a.seed)
    print(
        f"synthetic world written: {sum(1 for _ in (root / 'crops').iterdir())} people with crops"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
