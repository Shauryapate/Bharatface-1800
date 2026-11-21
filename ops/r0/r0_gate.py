"""Post-run check of one R0 store against expectations derived on the host.

    python -I r0_gate.py PRIVATE_ROOT ATTEMPT_DIR PIPELINE CONFIG CONFIG_SHA256 MODELS_DIR SRC_DIR \
        CODE_MANIFEST MANIFEST_SHA256

Re-derives, without R0's code (``r0_expect``), the union, both manifests, the
crop-byte hash and every count, then compares them and the weights, the
configuration, the store files and the recorded code hashes with what R0 wrote.
The recorded code hashes must equal the approved code manifest (A119; its own
hash is the owner's anchor) and, as a second check, the live source files.
Prints aggregates only. Exits non-zero, naming the differing fields, on any
difference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r0_expect as x  # noqa: E402


def check(root, attempt, pipeline, config, config_sha, models, src, manifest, anchor) -> dict:
    root, attempt, config, models, src = map(Path, (root, attempt, config, models, src))
    failed: list[str] = []

    def expect(ok: bool, what: str) -> None:
        if not ok:
            failed.append(what)

    cfg = x.load_config(config, config_sha)
    approved = x.approved_code(manifest, anchor)  # A119: refused before the store is read
    if pipeline not in cfg["pipelines"]:
        x.refuse("the pipeline is not in the training configuration")
    spec, crops = cfg["stores"][pipeline], cfg["stores"]["crops"]
    model = spec["model"]
    store = root / "embeddings" / spec["directory"]

    # weights: configuration pin == model registry pin == the file on disk
    registry = yaml.safe_load((src / "bharatface" / "vision" / "models.yaml").read_bytes())
    entry = registry[x.REGISTRY[model]]
    weights = models / spec["weights_file"]
    if weights.is_symlink() or not weights.is_file():
        x.refuse("the weights file is missing or a symlink")
    weights_sha = x.sha256_file(weights)
    expect(entry["file"] == spec["weights_file"], "weights file name")
    expect(spec["weights_sha256"] == entry["sha256"] == weights_sha, "weights hash")

    items, merged = x.union(root, cfg)
    present, missing = x.split_by_crop(root, items, crops)

    if store.is_symlink() or not store.is_dir():
        x.refuse("the store folder is missing or a symlink")
    names = sorted(p.name for p in store.iterdir())
    if names != sorted(x.STORE_FILES):
        x.refuse(f"the store holds {names}")
    if any((store / n).is_symlink() for n in names):
        x.refuse("a store file is a symlink")
    meta = json.loads((store / "meta.json").read_text())
    expect(x.sha256_file(store / "index.parquet") == meta.get("index_sha256"), "index_sha256")
    expect(x.sha256_file(store / "vectors.npy") == meta.get("vectors_sha256"), "vectors_sha256")

    wanted = {
        "version": x.STORE_VERSION,
        "training_config_sha256": config_sha,
        "split": "train",
        "pipeline": pipeline,
        "model": model,
        "model_file": spec["weights_file"],
        "model_sha256": weights_sha,
        "crops": crops,
        "dim": x.DIMS[model],
        "source_lists": {n: e["p1_sha256"] for n, e in sorted(cfg["lists"].items())},
        "ordering": x.ORDERING,
        "manifest_sha256": x.manifest(items),
        "embedded_manifest_sha256": x.manifest(present),
        "crops_sha256": x.crops_digest(root, present, crops),
        "crops_hashed": len(present),
        "rows": len(present),
    }
    for key, value in wanted.items():
        expect(meta.get(key) == value, key)

    counts = meta.get("counts") or {}
    want_counts = {
        "lists": sorted(cfg["lists"]),
        "requested": x.by_role(items),
        "duplicates_merged": merged,
        "conflicts": 0,
        "embedded": x.by_role(present),
        "skipped": {"no_crop": x.by_role(missing)} if missing else {},
    }
    for key in sorted(set(want_counts) | set(counts)):
        expect(counts.get(key) == want_counts.get(key), f"counts.{key}")

    index = pq.read_table(store / "index.parquet")
    expect(
        index.schema.names == ["image_id", "pid", "role"]
        and index.to_pylist() == [{"image_id": i, "pid": p, "role": r} for i, p, r in present],
        "index rows",
    )
    vectors = np.load(store / "vectors.npy", mmap_mode="r", allow_pickle=False)
    expect(
        vectors.dtype == np.float16
        and vectors.shape == (len(present), x.DIMS[model])
        and bool(np.isfinite(vectors).all()),
        "vectors type, shape or finiteness",
    )

    files = (meta.get("implementation") or {}).get("files") or {}
    expect(set(files) == x.MODULES, "code module list")
    for module, digest in sorted(files.items()):
        # A119: what R0 ran must be the approved code, not just the code on disk now
        expect(approved.get(x.module_path(module)) == digest, f"approved code hash {module}")
        path = (src / Path(*module.split("."))).with_suffix(".py")  # second check: live source
        expect(path.is_file() and x.sha256_file(path) == digest, f"code hash {module}")

    logged = [
        json.loads(line)
        for line in (attempt / "access.log").read_text().splitlines()
        if '"fusion-embed-mounts"' in line
    ]
    expect(
        len(logged) == 1
        and logged[0]["details"]["requested"] == x.by_role(items)
        and logged[0]["details"]["expected_no_crop"] == x.by_role(missing),
        "crops or lists changed between mount time and check time",
    )
    if failed:
        x.refuse("check failed: " + ", ".join(sorted(failed)))
    return {
        "pipeline": pipeline,
        "rows": len(present),
        "requested": x.by_role(items),
        "skipped_no_crop": x.by_role(missing),
        "check": "passed",
    }


def main(argv: list[str]) -> int:
    if len(argv) != 9:
        x.refuse(
            "usage: r0_gate.py ROOT ATTEMPT PIPELINE CONFIG CONFIG_SHA MODELS SRC MANIFEST ANCHOR"
        )
    print(json.dumps(check(*argv), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
