"""Bind R1 (and P2) to the approved R0 attempts; list R1's read-only mounts (F3, F2; A120, A135).

Run only by ``r1-step.sh``, under the root-owned system interpreter with the
standard library alone (A135; see ``r0_runtime``):

    /usr/bin/python3.12 -I -S -B -X pycache_prefix=/proc/bf-no-pycache \
        --check-hash-based-pycs always r1_bind.py MODE PRIVATE_ROOT PENDING \
        CONFIG CONFIG_SHA256 R0A_ATTEMPT R0B_ATTEMPT MANIFEST

MODE is ``r1`` or ``p2``. Standard input carries exactly two lines, written by
the step from its hidden prompts: the A119 code-manifest anchor, then
``SFACE_VECTORS:SFACE_INDEX,ARCFACE_VECTORS:ARCFACE_INDEX``. The four store hashes
are never an argument or an environment variable, and no hash is ever printed.
The step starts this check with an empty environment (``env -i``). The A119
manifest anchor still reaches the step itself as ``R0_APPROVED_MANIFEST`` (A119's
own interface, unchanged here), so the step's other children inherit it.

Refuses unless, for each training store, all of these hold:

- its R0 attempt folder is a real folder in PENDING named for its step;
- the attempt verifies as appended to access.log (A113: ``verify_appended``) and its
  log is a success (mounts, start, end; no aborted line);
- its ``gate.json`` says the gate passed for that pipeline;
- the store holds exactly its three regular files, and ``vectors.npy`` and
  ``index.parquet`` each hash to the owner's anchor, the store's ``meta.json`` and
  the attempt's ``result.json`` (W-1; a record without a well-formed
  ``index_sha256`` - one from before W-1 - refuses);
- and, run after it by ``main`` (``pair_condition``, A135), the two stores agree:
  every field R1's fit compares, and the same index hash.

Output (A135): in mode ``r1`` the read-only ``--mount`` pairs and ``END n`` on
standard output, for the step only; in mode ``p2`` nothing on standard output.
Either way, exactly one line on standard error: ``{"bound": ["R0a", "R0b"],
"check": "passed"}``, or one fixed ``STOP:`` line that names no value and no path
in the private folder. An unexpected error prints a fixed line, never a traceback.

    r1_bind.py --state ACCESS_LOG OFFSET

W-2: prints what the R1 fit logged after OFFSET (the log's size just before the
run): ``none``, ``started``, ``ended``, ``failed`` or ``unknown`` (``fit_state``).

The configuration is not parsed (no YAML library, A135): its SHA-256 must be the
approved one, and the few values binding needs are pinned below; a repository test
checks them against the approved configuration.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Step -> pipeline, as r0-step.sh runs them (R0a SFace, R0b ArcFace).
STEPS = (("R0a", "sface@scrfd"), ("R0b", "arcface_r50@scrfd"))
SUCCESS = ["fusion-embed-mounts", "fusion-embed-start", "fusion-embed-end"]
MAX_SMALL = 1 << 20  # attempt log, gate.json, result.json, meta.json
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
STORE_FILES = ("index.parquet", "meta.json", "vectors.npy")
# W-1: the store files the owner anchors, in anchor order: (what, file, record key).
HASHED = (
    ("vectors", "vectors.npy", "vectors_sha256"),
    ("index", "index.parquet", "index_sha256"),
)
# Pinned from the approved training configuration (tests compare them with it).
CONFIG_VERSION = "rq6-train/v1"
TRAIN_SPLIT = "train"
STORE_DIRS = {
    "sface@scrfd": "sface__scrfd__train",
    "arcface_r50@scrfd": "arcface_r50__scrfd__train",
}
LIST_DIRS = {"clean": "train-clean", "clean-sface": "train-clean-sface", "raw": "train"}
# The fields R1's fit requires to be equal in both stores
# (studies/fusion.py SHARED_STORE_FIELDS; a test keeps them equal).
SHARED_STORE_FIELDS = (
    "version",
    "training_config_sha256",
    "split",
    "crops",
    "source_lists",
    "manifest_sha256",
    "embedded_manifest_sha256",
    "crops_sha256",
    "crops_hashed",
    "counts",
    "implementation",
    "rows",
)
SUCCESS_LINE = json.dumps({"bound": [s for s, _ in STEPS], "check": "passed"})
INPUT = re.compile(rb"[0-9a-f]{64}\n[0-9a-f]{64}:[0-9a-f]{64},[0-9a-f]{64}:[0-9a-f]{64}\n")
INPUT_SIZE = 65 + 260


class Refused(SystemExit):
    """A check failed; the message is safe to print."""


def refuse(message: str):
    raise Refused(f"STOP: {message}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_config(path: Path, expected_sha: str) -> None:
    """The configuration's bytes hash to the approved value, and it states the pinned
    version, split and folders (a consistency check, not a parse)."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        refuse("the training configuration differs from the expected hash")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        refuse("the training configuration is not text")
    lines = set(text.splitlines())
    dirs = set(re.findall(r"(?m)^ +directory: (\S+)$", text))
    if (
        f"version: {CONFIG_VERSION}" not in lines
        or f"train_split: {TRAIN_SPLIT}" not in lines
        or dirs != set(STORE_DIRS.values()) | set(LIST_DIRS.values())
        or not all(p in text for p in STORE_DIRS)
    ):
        refuse("the training configuration has another version, split or folders")


def _verify_appended(attempt: Path, log: Path):
    from bharatface.privacy import r0_records  # imported only when needed (A135)

    return r0_records.verify_appended(attempt, log)


def _small_json(path: Path, what: str) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_SMALL:
        refuse(f"{what} is missing, a symlink or too large")
    try:
        data = json.loads(path.read_bytes())
    except ValueError:
        refuse(f"{what} is not valid JSON")
    if not isinstance(data, dict):
        refuse(f"{what} is not a JSON object")
    return data


def _actions(log: Path) -> list[str]:
    if log.is_symlink() or not log.is_file() or log.stat().st_size > MAX_SMALL:
        refuse("an attempt log is missing, a symlink or too large")
    out = []
    for line in log.read_bytes().splitlines():
        try:
            out.append(json.loads(line)["action"])
        except (ValueError, KeyError, TypeError):
            refuse("an attempt log holds an unreadable line")
    return out


def bind(root, pending, config, config_sha, attempts, anchors) -> list[str]:
    root, pending, config = map(Path, (root, pending, config))
    check_config(config, config_sha)
    if len(attempts) != 2 or len(anchors) != 2:
        refuse("two attempts and two store hashes are required (R0a, R0b)")
    if pending.is_symlink() or not pending.is_dir():
        refuse("the attempt folder is missing or a symlink")
    log = root / "access.log"
    mounts: list[str] = []
    for (step, pipeline), name, anchor in zip(STEPS, attempts, anchors, strict=True):
        if not re.fullmatch(rf"{step}-\d{{8}}T\d{{6}}Z", name or ""):
            refuse(f"the {step} attempt is not named like an {step} attempt")
        if not (
            isinstance(anchor, tuple | list)
            and len(anchor) == len(HASHED)
            and all(isinstance(a, str) and SHA256_HEX.fullmatch(a) for a in anchor)
        ):
            refuse(f"the approved {step} store hashes are not two SHA-256 values (vectors, index)")
        attempt = pending / name
        if attempt.is_symlink() or not attempt.is_dir():
            refuse(f"the {step} attempt folder is missing or a symlink")
        if _verify_appended(attempt, log):
            refuse(f"the {step} attempt is not verified as appended to access.log (A113)")
        if _actions(attempt / "access.log") != SUCCESS:
            refuse(
                f"the {step} attempt did not end successfully (it has no end or an aborted line)"
            )
        gate = _small_json(attempt / "gate.json", f"the {step} gate result")
        if gate.get("check") != "passed" or gate.get("pipeline") != pipeline:
            refuse(f"the {step} gate did not pass for {pipeline}")
        result = _small_json(attempt / "result.json", f"the {step} result")
        stores = result.get("stores")
        entry = stores.get(pipeline) if isinstance(stores, dict) else None
        if not isinstance(entry, dict):
            refuse(f"the {step} result records no store for {pipeline}")
        directory = STORE_DIRS[pipeline]
        store = root / "embeddings" / directory
        if store.is_symlink() or not store.is_dir():
            refuse(f"the {step} store folder is missing or a symlink")
        names = sorted(p.name for p in store.iterdir())
        if names != sorted(STORE_FILES) or any((store / n).is_symlink() for n in names):
            refuse(f"the {step} store does not hold exactly its three regular files")
        meta = _small_json(store / "meta.json", f"the {step} store metadata")
        # W-1: vectors.npy and index.parquet each: the file itself == the owner's
        # anchor == the store's meta.json == R0's result.json. A missing or malformed
        # hash refuses - including a result written before R0 recorded index_sha256.
        for (what, file, key), want in zip(HASHED, anchor, strict=True):
            for record, label in ((entry, "R0 result"), (meta, "store metadata")):
                value = record.get(key)
                if not isinstance(value, str) or not SHA256_HEX.fullmatch(value):
                    refuse(
                        f"the {step} {label} has no well-formed {key} (a result or store"
                        " from before W-1 is refused, never accepted on the vectors alone)"
                    )
            actual = sha256_file(store / file)
            if not (actual == want == meta[key] == entry[key]):
                refuse(
                    f"the {step} store is not the one the approved attempt built and the owner"
                    f" anchored ({what} hash differs; rebuilt or erased since?)"
                )
        mounts += _spec(store, f"/data/private/embeddings/{directory}")
    for _name, directory in sorted(LIST_DIRS.items()):
        for table in ("P1", "P2"):
            rel = f"protocols/{directory}/{table}.parquet"
            mounts += _file_mount(root, rel, f"the {directory} {table} table")
    for suffix in ("parquet", "json"):
        rel = f"quality/features-{TRAIN_SPLIT}.{suffix}"
        mounts += _file_mount(root, rel, f"the training feature {suffix} file")
    return mounts


def pair_condition(root) -> None:
    """A135: the two training stores agree on every field R1's fit compares and
    carry the same index hash (the pair check's condition, recomputed; it reads only
    the two meta.json). Run after ``bind``, which has checked both stores."""
    metas = [
        _small_json(
            Path(root) / "embeddings" / STORE_DIRS[p] / "meta.json", f"the {s} store metadata"
        )
        for s, p in STEPS
    ]
    differ = [f for f in SHARED_STORE_FIELDS if metas[0].get(f) != metas[1].get(f)]
    if differ or metas[0].get("index_sha256") != metas[1].get("index_sha256"):
        refuse("the two training stores do not agree on the fields R1 compares (pair condition)")


def _spec(path: Path, dst: str) -> list[str]:
    """One read-only mount. A comma or a newline in a path would change the mount
    specification itself, so such a path refuses instead of being quoted."""
    if any(c in str(path) or c in dst for c in ",\n\r"):
        refuse("a path holds a comma or a line break; it cannot be mounted safely")
    return ["--mount", f"type=bind,src={path},dst={dst},readonly"]


def _file_mount(root: Path, rel: str, what: str) -> list[str]:
    path = root / rel
    if path.is_symlink() or not path.is_file():
        refuse(f"{what} is missing or a symlink")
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


def read_input(fd: int = 0) -> tuple[str, list[tuple[str, str]]]:
    """The manifest anchor and the four store hashes from the step's pipe: exactly
    two lines, nothing more. Never from a terminal, an argument or the environment."""
    if os.isatty(fd):
        refuse("the hashes are read only from the step's pipe, never from a terminal")
    data = b""
    while len(data) <= INPUT_SIZE:
        chunk = os.read(fd, INPUT_SIZE + 1 - len(data))
        if not chunk:
            break
        data += chunk
    if len(data) != INPUT_SIZE or not INPUT.fullmatch(data):
        refuse("the hashes given at the prompts are not in the expected form")
    anchor, stores = data.decode("ascii").split("\n")[:2]
    pairs = [tuple(pair.split(":")) for pair in stores.split(",")]
    return anchor, pairs


def _runtime():
    """Loads r0_runtime from this folder by its path (never by search)."""
    import importlib.util

    path = Path(__file__).with_name("r0_runtime.py")
    spec = importlib.util.spec_from_file_location("r0_runtime", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["r0_runtime"] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str]) -> int:
    if argv[:1] == ["--state"]:
        if len(argv) != 3 or not argv[2].isdigit():
            refuse("usage: r1_bind.py --state ACCESS_LOG OFFSET")
        print(fit_state(Path(argv[1]), int(argv[2])))
        return 0
    if len(argv) != 8 or argv[0] not in ("r1", "p2"):
        refuse(
            "usage: r1_bind.py r1|p2 ROOT PENDING CONFIG CONFIG_SHA R0A R0B MANIFEST"
            " (the hashes come only on standard input, A135)"
        )
    mode, root, pending, config, config_sha, a, b, manifest = argv
    import warnings

    warnings.simplefilter("ignore")
    rt = _runtime()
    rt.check_startup()
    anchor, stores = read_input()
    rt.install(REPO, manifest, anchor, [REPO / "src"])
    mounts = bind(root, pending, config, config_sha, [a, b], stores)
    del anchor, stores
    pair_condition(root)
    if mode == "r1":
        print("\n".join(mounts))
        print(f"END {len(mounts) // 2}")
    print(SUCCESS_LINE, file=sys.stderr)
    return 0


def _entry(argv: list[str]) -> int:
    """Every outcome is one fixed line: a refusal's own message, or a fixed text for
    anything unexpected (no traceback, which could name a path)."""
    try:
        return main(argv)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("STOP: the binding check was interrupted", file=sys.stderr)
        return 130
    except ImportError:
        print(
            "STOP: a module the binding check needs is not the approved code (A119)",
            file=sys.stderr,
        )
        return 1
    except Exception:  # noqa: BLE001 - never print details
        print("STOP: the binding check failed (internal error)", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(_entry(sys.argv[1:]))
