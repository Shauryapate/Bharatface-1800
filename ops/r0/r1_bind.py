"""Bind R1 to the approved R0 attempts, then list R1's read-only mounts (F3, F2; A120).

    python -I r1_bind.py PRIVATE_ROOT PENDING CONFIG CONFIG_SHA256 R0A_ATTEMPT R0B_ATTEMPT \
        SFACE_VECTORS_SHA256:SFACE_INDEX_SHA256 ARCFACE_VECTORS_SHA256:ARCFACE_INDEX_SHA256

Refuses unless, for each training store, all of these hold:

- its R0 attempt folder is a real folder in PENDING named for its step;
- the attempt verifies as appended to access.log (A113: ``verify_appended``) and its
  log is a success (mounts, start, end; no aborted line);
- its ``gate.json`` says the gate passed for that pipeline;
- the store's ``vectors.npy`` and ``index.parquet`` each hash to the owner's
  anchor (the two hashes the owner recorded in A120 and private notes right after
  the gate passed), and the store's own ``meta.json`` and the attempt's
  ``result.json`` record the same two hashes (W-1; a record without a well-formed
  ``index_sha256`` - one from before W-1 - refuses).

So a store rebuilt outside R0 (or changed by an erasure) refuses. Then prints one
read-only ``--mount`` pair per R1 input - the three training lists' P1 and P2, the
training feature table and its metadata, and the two stores - and ``END n``.
Messages never name a person, an image or a path inside the private folder.

    python -I r1_bind.py --state ACCESS_LOG OFFSET

W-2: prints what the R1 fit logged after OFFSET (the log's size just before the
run): ``none``, ``started``, ``ended``, ``failed`` or ``unknown`` (``fit_state``).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r0_expect as x  # noqa: E402

from bharatface.privacy import r0_records  # noqa: E402

# Step -> pipeline, as r0-step.sh runs them (R0a SFace, R0b ArcFace).
STEPS = (("R0a", "sface@scrfd"), ("R0b", "arcface_r50@scrfd"))
SUCCESS = ["fusion-embed-mounts", "fusion-embed-start", "fusion-embed-end"]
MAX_SMALL = 1 << 20  # attempt log, gate.json, result.json, meta.json
# W-1: the store files the owner anchors, in anchor order: (what, file, record key).
HASHED = (
    ("vectors", "vectors.npy", "vectors_sha256"),
    ("index", "index.parquet", "index_sha256"),
)


def _small_json(path: Path, what: str) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_SMALL:
        x.refuse(f"{what} is missing, a symlink or too large")
    try:
        data = json.loads(path.read_bytes())
    except ValueError:
        x.refuse(f"{what} is not valid JSON")
    if not isinstance(data, dict):
        x.refuse(f"{what} is not a JSON object")
    return data


def _actions(log: Path) -> list[str]:
    if log.is_symlink() or not log.is_file() or log.stat().st_size > MAX_SMALL:
        x.refuse("an attempt log is missing, a symlink or too large")
    out = []
    for line in log.read_bytes().splitlines():
        try:
            out.append(json.loads(line)["action"])
        except (ValueError, KeyError, TypeError):
            x.refuse("an attempt log holds an unreadable line")
    return out


def bind(root, pending, config, config_sha, attempts, anchors) -> list[str]:
    root, pending, config = map(Path, (root, pending, config))
    cfg = x.load_config(config, config_sha)
    if len(attempts) != 2 or len(anchors) != 2:
        x.refuse("two attempts and two store hashes are required (R0a, R0b)")
    if pending.is_symlink() or not pending.is_dir():
        x.refuse("the attempt folder is missing or a symlink")
    log = root / "access.log"
    mounts: list[str] = []
    for (step, pipeline), name, anchor in zip(STEPS, attempts, anchors, strict=True):
        if pipeline not in cfg["pipelines"]:
            x.refuse(f"{pipeline} is not in the training configuration")
        if not re.fullmatch(rf"{step}-\d{{8}}T\d{{6}}Z", name or ""):
            x.refuse(f"the {step} attempt is not named like an {step} attempt")
        if not (
            isinstance(anchor, tuple | list)
            and len(anchor) == len(HASHED)
            and all(isinstance(a, str) and x.SHA256_HEX.fullmatch(a) for a in anchor)
        ):
            x.refuse(
                f"the approved {step} store hashes are not two SHA-256 values (vectors, index)"
            )
        attempt = pending / name
        if attempt.is_symlink() or not attempt.is_dir():
            x.refuse(f"the {step} attempt folder is missing or a symlink")
        if r0_records.verify_appended(attempt, log):
            x.refuse(f"the {step} attempt is not verified as appended to access.log (A113)")
        if _actions(attempt / "access.log") != SUCCESS:
            x.refuse(
                f"the {step} attempt did not end successfully (it has no end or an aborted line)"
            )
        gate = _small_json(attempt / "gate.json", f"the {step} gate result")
        if gate.get("check") != "passed" or gate.get("pipeline") != pipeline:
            x.refuse(f"the {step} gate did not pass for {pipeline}")
        result = _small_json(attempt / "result.json", f"the {step} result")
        stores = result.get("stores")
        entry = stores.get(pipeline) if isinstance(stores, dict) else None
        if not isinstance(entry, dict):
            x.refuse(f"the {step} result records no store for {pipeline}")
        directory = cfg["stores"][pipeline]["directory"]
        store = root / "embeddings" / directory
        if store.is_symlink() or not store.is_dir():
            x.refuse(f"the {step} store folder is missing or a symlink")
        names = sorted(p.name for p in store.iterdir())
        if names != sorted(x.STORE_FILES) or any((store / n).is_symlink() for n in names):
            x.refuse(f"the {step} store does not hold exactly its three regular files")
        meta = _small_json(store / "meta.json", f"the {step} store metadata")
        # W-1: vectors.npy and index.parquet each: the file itself == the owner's
        # anchor == the store's meta.json == R0's result.json. A missing or malformed
        # hash refuses - including a result written before R0 recorded index_sha256.
        for (what, file, key), want in zip(HASHED, anchor, strict=True):
            for record, label in ((entry, "R0 result"), (meta, "store metadata")):
                value = record.get(key)
                if not isinstance(value, str) or not x.SHA256_HEX.fullmatch(value):
                    x.refuse(
                        f"the {step} {label} has no well-formed {key} (a result or store"
                        " from before W-1 is refused, never accepted on the vectors alone)"
                    )
            actual = x.sha256_file(store / file)
            if not (actual == want == meta[key] == entry[key]):
                x.refuse(
                    f"the {step} store is not the one the approved attempt built and the owner"
                    f" anchored ({what} hash differs; rebuilt or erased since?)"
                )
        mounts += _spec(store, f"/data/private/embeddings/{directory}")
    for name, entry in sorted(cfg["lists"].items()):
        for table in ("P1", "P2"):
            rel = f"protocols/{entry['directory']}/{table}.parquet"
            mounts += _file_mount(root, rel, f"the {name} {table} table")
    split = cfg["train_split"]
    for suffix in ("parquet", "json"):
        rel = f"quality/features-{split}.{suffix}"
        mounts += _file_mount(root, rel, f"the training feature {suffix} file")
    return mounts


def _spec(path: Path, dst: str) -> list[str]:
    """One read-only mount. A comma or a newline in a path would change the mount
    specification itself, so such a path refuses instead of being quoted."""
    if any(c in str(path) or c in dst for c in ",\n\r"):
        x.refuse("a path holds a comma or a line break; it cannot be mounted safely")
    return ["--mount", f"type=bind,src={path},dst={dst},readonly"]


def _file_mount(root: Path, rel: str, what: str) -> list[str]:
    path = root / rel
    if path.is_symlink() or not path.is_file():
        x.refuse(f"{what} is missing or a symlink")
    return _spec(path, f"/data/private/{rel}")


FIT_STATES = {
    (): "none",  # the fit never started: a Docker or start-up error
    ("fusion-fit-start",): "started",  # no end or failed line: killed, or still running
    ("fusion-fit-start", "fusion-fit-end"): "ended",
    ("fusion-fit-start", "fusion-fit-failed"): "failed",
}


def fit_state(log: Path, offset: int) -> str:
    """W-2: what the fit logged after ``offset`` (access.log's size just before the
    run): none, started, ended or failed; ``unknown`` for anything else (the log
    shrank or is not a regular file, a partial or unreadable line, another action).
    Reads only the bytes appended since ``offset`` and returns one word."""
    log = Path(log)
    if offset < 0 or log.is_symlink() or not log.is_file():
        return "unknown"
    with open(log, "rb") as handle:
        size = handle.seek(0, 2)
        if size < offset or size - offset > MAX_SMALL:
            return "unknown"
        if offset:
            handle.seek(offset - 1)
            if handle.read(1) != b"\n":  # the run's lines must start on a new line
                return "unknown"
        handle.seek(offset)
        data = handle.read()
    if data and not data.endswith(b"\n"):
        return "unknown"
    actions = []
    for line in data.splitlines():
        try:
            actions.append(json.loads(line)["action"])
        except (ValueError, KeyError, TypeError):
            return "unknown"
    return FIT_STATES.get(tuple(actions), "unknown")


def main(argv: list[str]) -> int:
    if argv[:1] == ["--state"]:
        if len(argv) != 3 or not argv[2].isdigit():
            x.refuse("usage: r1_bind.py --state ACCESS_LOG OFFSET")
        print(fit_state(Path(argv[1]), int(argv[2])))
        return 0
    if len(argv) != 8:
        x.refuse(
            "usage: r1_bind.py ROOT PENDING CONFIG CONFIG_SHA R0A R0B"
            " SFACE_VECTORS:SFACE_INDEX ARCFACE_VECTORS:ARCFACE_INDEX"
        )
    root, pending, config, config_sha, a, b, sa, sb = argv
    mounts = bind(
        root, pending, config, config_sha, [a, b], [tuple(sa.split(":")), tuple(sb.split(":"))]
    )
    print("\n".join(mounts))
    print(f"END {len(mounts) // 2}")
    print(json.dumps({"bound": [s for s, _ in STEPS], "check": "passed"}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
