"""Build the synthetic rehearsal world and its synthetic training configuration.

    python -I make_world.py OUT_DIR [--train 900 --val 8 --test 4 --punches 2 --seed 7]
        [--evidence-from REF_DIR]

Generated data only (the test-suite world builders). Writes OUT_DIR/private (the
world), OUT_DIR/config.yaml (the real training configuration with the world's
own P1/P2/feature pins and the real weights pins) and OUT_DIR/config.sha256.
Refuses an OUT_DIR inside the repository or inside the real private folder.

RQ3 training evidence (LOW-2). Without --evidence-from the evidence stays empty,
so R1 on this world refuses ("no RQ3 training evidence"). With it, REF_DIR is an
earlier rehearsal folder built with the same arguments whose R0a and R0b were
gated and appended. Its two stores stand in for the shared stores RQ3 used: RQ3's
four training counts are computed from them with RQ3's own code
(``rq3_training_counts``) and written as ``rq3_training_evidence``, so R1 on this
world checks that its own, independently built R0 stores reproduce them.

What the reference checks establish, and what they do not. Every folder used is
a real folder inside the reference (no symlink anywhere on the path) before any
file is read; every pending entry is a real attempt folder directly inside
pending, and access.log a regular file, before either is opened; files are read
without following symlinks. Every file read must also have exactly one link
(st_nlink == 1): a hard link would give a file inside the reference the bytes of
a file elsewhere, which no path check can see. The inputs are checked on the
opened descriptor before any byte is read; the gate and result records, which
r1_bind reads with a plain read, by lstat before r1_bind runs; the attempt logs
and records and access.log by verify_appended's own single-link reads.

The reference's configuration equals this world's and carries no evidence of
its own. Its attempt history is append-verified
(``verify_appended``), exactly one regular gate record per step says the gate
passed, and ``r1_bind.bind`` finds the store files, meta.json and R0's
result.json in agreement. Its P1/P2 tables and feature table match the
configuration's pins, and each store passes the fit's own store checks
(``training_store``, ``compare_stores``: split, model_sha256, dim, rows,
source_lists, manifests and counts against the configuration and the pinned
training lists). Every count is estimable, and every input is unchanged after
the counts are computed.

This is internal consistency plus an append-verified attempt history only: the
store hashes come from the reference's own files, not from an independent owner
anchor as in A120. A store rebuilt from the same inputs, with metadata and a
result.json edited to match, would still not be detected; the vectors
themselves cannot be checked without such an anchor. Every path is checked
by name and later opened by name again, and most later readers (pyarrow, numpy,
r1_bind) follow a symlink in the last path component: the checks assume that
no other process (running as the owner) replaces a folder, an attempt,
access.log or any file - with a symlink, a hard link or other content - while
this runs. The second fingerprint refuses a lasting change, but only after the
replaced path was read; a change undone before it is not detected. A rehearsal
approves nothing. Any failure stops before config.yaml is written (the world
itself may then remain, without a configuration; use a new folder).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REAL_PRIVATE = Path.home() / "bharatface-private"
STEPS = (("R0a", "sface@scrfd"), ("R0b", "arcface_r50@scrfd"))  # as r0-step.sh runs them


def _stop(message: str):
    raise SystemExit(f"STOP: {message}")


def _outside(path: Path, what: str) -> Path:
    """``path`` resolved; refused inside the repository or the real private folder."""
    path = path.resolve()
    for forbidden in (REPO, REAL_PRIVATE.resolve()):
        if path == forbidden or forbidden in path.parents:
            _stop(f"the {what} must be outside the repository and the private folder")
    return path


def _single(st: os.stat_result, what: str) -> None:
    """MEDIUM-A: a regular file with exactly one link. A hard link would let a
    file inside the reference hold the bytes of a file elsewhere (the same inode),
    which no path check can see."""
    if not stat.S_ISREG(st.st_mode):
        _stop(f"the reference {what} is a symlink or not a regular file")
    if st.st_nlink != 1:
        _stop(f"the reference {what} has more than one link (a hard link is refused)")


def _single_link(path: Path, what: str) -> None:
    """lstat only (nothing is opened): ``path`` exists, is not a symlink, is a
    regular file and has exactly one link."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        _stop(f"the reference {what} is missing")
    except OSError as e:
        _stop(f"the reference {what} cannot be checked ({e.strerror})")
    _single(st, what)


def _read(path: Path, what: str) -> bytes:
    """A regular, single-link file's bytes, never through a symlink (O_NOFOLLOW).
    Type and link count are decided on the opened descriptor, before any byte is
    read."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        _stop(f"the reference {what} is missing")
    except OSError as e:  # ELOOP: a symlink (O_NOFOLLOW); EACCES and others named as such
        _stop(f"the reference {what} cannot be opened safely ({e.strerror})")
    try:
        _single(os.fstat(fd), what)
        chunks = []
        while chunk := os.read(fd, 1 << 20):
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _real_folders(ref: Path, folders: list[str]) -> None:
    """HIGH-1: each folder (parents listed before children) is a real folder that
    resolves to itself inside the reference, so no symlink anywhere on a path can
    lead a later read outside it. Checked before any reference file is read."""
    for rel in folders:
        path = ref / rel
        try:
            mode = os.lstat(path).st_mode
        except OSError:
            _stop(f"the reference folder {rel} is missing")
        if not stat.S_ISDIR(mode):  # lstat: a symlink is never a folder here
            _stop(f"the reference folder {rel} is a symlink or not a folder")
        real = path.resolve(strict=True)
        if real != path or ref not in real.parents:
            _stop(f"the reference folder {rel} does not stay inside the reference")
        _outside(real, f"reference folder {rel}")


def _regular_log(log: Path) -> None:
    """The reference's access.log must be a regular, single-link file, not a
    symlink (lstat), before anything opens it. verify_appended then opens it with
    O_NOFOLLOW and checks the same on the opened descriptor."""
    _single_link(log, "access.log")


def _attempt_folders(ref: Path) -> dict[str, list[Path]]:
    """Every entry of the reference's (already validated) pending folder, by step.

    Each must be named as an R0 attempt and be a real folder (lstat: never a
    symlink) that resolves to itself directly inside pending; anything else is
    refused, never followed. Only lstat and resolve are used: nothing is opened.
    """
    from bharatface.privacy import r0_records

    pending = ref / "pending"
    out: dict[str, list[Path]] = {step: [] for step, _ in STEPS}
    for name in sorted(os.listdir(pending)):
        match = r0_records.ATTEMPT.fullmatch(name)
        if not match or match.group(1) not in out:
            _stop(f"the reference pending folder holds an unexpected entry {name!r}")
        path = pending / name
        if not stat.S_ISDIR(os.lstat(path).st_mode):
            _stop(f"the reference attempt {name} is a symlink or not a folder")
        real = path.resolve(strict=True)
        if real != path or real.parent != pending:
            _stop(f"the reference attempt {name} does not stay inside the reference")
        out[match.group(1)].append(path)
    return out


def _reference_attempt(attempts: list[Path], log: Path, step: str) -> str:
    """The one gated attempt of ``step``; every attempt of the step must be
    appended, so an unappended or ambiguous history is refused. ``attempts`` are
    validated folders (``_attempt_folders``) and ``log`` a regular file. A gate
    record must be a regular file (LOW-3): a symlink, dangling or not, is refused."""
    from bharatface.privacy import r0_records

    for a in attempts:
        if r0_records.verify_appended(a, log):
            _stop(f"the reference attempt {a.name} is not verified as appended")
    gated = []
    for a in attempts:
        if not os.path.lexists(a / "gate.json"):
            continue
        _single_link(a / "gate.json", f"gate record of {a.name}")
        gated.append(a)
    if len(gated) != 1:
        _stop(f"the reference has {len(gated)} gated {step} attempts; exactly one is required")
    # r1_bind reads the chosen attempt's records with a plain read: checked here
    # first (MEDIUM-A), lstat only.
    _single_link(gated[0] / "result.json", f"result record of {gated[0].name}")
    return gated[0].name


def evidence_from(ref: Path, cfg: dict) -> dict:
    """RQ3's four training counts per pipeline and list, from the reference's R0 stores.

    ``cfg`` is this world's configuration before evidence is added; the reference
    must have exactly the same one (same arguments, so the same P1, P2 and feature
    pins) and no evidence of its own. Fails closed on any difference, path or
    provenance problem, pin mismatch, non-estimable count or change during the
    computation. What this does and does not establish: see the module docstring.
    """
    import yaml

    sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script folder out
    import r1_bind

    from bharatface.fusion import data as fd
    from bharatface.fusion import embed as fe
    from bharatface.protocols import build as protocols
    from bharatface.quality import features as qf
    from bharatface.store import embeddings as store
    from bharatface.studies import common
    from bharatface.studies import fusion as rq6

    ref = _outside(ref, "reference rehearsal folder")
    # LOW-1: the configuration's bytes are read once; hashed and parsed from those.
    data = _read(ref / "config.yaml", "configuration")
    ref_sha = hashlib.sha256(data).hexdigest()
    if _read(ref / "config.sha256", "configuration hash").decode().strip() != ref_sha:
        _stop("the reference configuration does not match its recorded hash")
    try:
        ref_cfg = yaml.safe_load(data)
    except yaml.YAMLError:
        _stop("the reference configuration is not valid YAML")
    if not isinstance(ref_cfg, dict):
        _stop("the reference configuration is not a mapping")
    if ref_cfg.get("rq3_training_evidence", {}) != {}:  # a missing key fails the equality below
        _stop("the reference configuration already carries RQ3 training evidence")
    if ref_cfg != cfg:
        _stop("the reference world was not built with the same arguments (another configuration)")
    if [p for _, p in STEPS] != list(cfg["pipelines"]):
        _stop("the training configuration's pipelines are not R0a's and R0b's")

    root = ref / "private"
    # Folders relative to the private root, exactly as the readers build them.
    here = Path(".")
    stores = {p: here / store.EMBEDDINGS_DIR / cfg["stores"][p]["directory"] for _, p in STEPS}
    lists = {v: fe.list_path(here, e["directory"], "P1").parent for v, e in cfg["lists"].items()}
    quality = qf.table_path(here, cfg["train_split"])
    _real_folders(
        ref,
        [
            "private",
            "pending",
            f"private/{store.EMBEDDINGS_DIR}",
            f"private/{protocols.PROTOCOLS_DIR}",
            f"private/{quality.parent}",
            *(f"private/{d}" for d in stores.values()),
            *(f"private/{d}" for d in lists.values()),
        ],
    )

    # Every input the evidence depends on, read without following symlinks; the
    # same fingerprint is taken again after the counts (LOW-1).
    inputs = [Path("config.yaml")]
    for d in stores.values():
        inputs += [Path("private", d, f) for f in (store.VECTORS_FILE, store.INDEX_FILE)]
        inputs.append(Path("private", d, "meta.json"))
    for d in lists.values():
        inputs += [Path("private", d, f"{t}.parquet") for t in ("P1", "P2")]
    inputs += [Path("private", quality), Path("private", quality.with_suffix(".json"))]

    def fingerprint() -> dict[Path, str]:
        return {p: hashlib.sha256(_read(ref / p, str(p))).hexdigest() for p in inputs}

    log = root / "access.log"
    _regular_log(log)
    found = _attempt_folders(ref)  # lstat and resolve only, before any attempt is read
    before = fingerprint()
    attempts = [_reference_attempt(found[step], log, step) for step, _ in STEPS]
    # A rehearsal has no owner anchor: the files' own hashes, which bind then
    # requires meta.json and R0's result.json to record (internal consistency).
    anchors = [
        tuple(before[Path("private", stores[p], f)] for f in (store.VECTORS_FILE, store.INDEX_FILE))
        for _, p in STEPS
    ]
    # The R1 binding itself: appended, a success log, the gate passed for the
    # pipeline, and the store files == meta.json == result.json (W-1).
    r1_bind.bind(root, ref / "pending", ref / "config.yaml", ref_sha, attempts, anchors)

    # MEDIUM-1: the inputs as the fit reads them, with the fit's own pin checks.
    try:
        tables = rq6.training_lists(root, cfg, list(cfg["lists"]), require_pins=True)
        feats, feats_meta = qf.load(root, cfg["train_split"])
    except (common.StudyError, qf.FeatureError) as e:
        _stop(str(e))
    if feats_meta.get("version") != cfg["features"]["version"]:
        _stop("the reference feature table has another feature version")
    if feats_meta.get("sha256") != cfg["features"]["sha256"]:
        _stop("the reference feature table does not match its pinned hash")

    # LOW-2: each store as the fit itself accepts it (A110 fit checks, unchanged):
    # version, split, pipeline and crops, model and model_sha256 against the weights
    # pin, dim against the recogniser, training_config_sha256, source_lists against
    # the P1 pins, both file hashes, rows against the index, the vectors and the
    # training-list union, manifests, counts and finiteness; then both stores
    # against each other. Expected values come only from the configuration, the
    # pinned lists and the code - none is invented here.
    tcfg = {**cfg, "sha256": ref_sha}
    try:
        union, _ = fe.training_union(
            root, tcfg, require_pins=True, tables={v: tables[v]["P1"] for v in tables}
        )
        xmap = fd.complete_features(feats, tuple(cfg["features"]["names"]))
        punches = {i.image_id for i in union if i.role == "punch" and i.image_id in xmap}
        checked = {
            p: rq6.training_store(root, tcfg, p, union, punches, require_pins=True)[0]
            for _, p in STEPS
        }
        rq6.compare_stores(checked)
    except (common.StudyError, store.StoreError, fe.EmbedError) as e:
        _stop(str(e))

    fmr = float(cfg["operating_point_fmr"])
    evidence: dict = {}
    for _, pipeline in STEPS:
        st = checked[pipeline]
        for variant in cfg["lists"]:
            key = f"{pipeline}/{variant}"
            counts = rq6.rq3_training_counts(tables[variant]["P1"], st, feats, fmr)
            if counts is None:
                _stop(f"RQ3's training counts are not estimable for {key}")
            value = {k: counts[k] for k in rq6.EVIDENCE_FIELDS}  # never coerced
            try:
                rq6._evidence_entry(value, key)  # LOW-5: the fit's own validation
            except common.StudyError as e:
                _stop(str(e))
            evidence[key] = value
    if fingerprint() != before:
        _stop("a reference input changed while the evidence was computed")
    return evidence


def build(
    out: Path,
    *,
    train: int,
    val: int,
    test: int,
    punches: int,
    seed: int,
    evidence_ref: Path | None = None,
) -> Path:
    out = _outside(out, "rehearsal folder")
    if evidence_ref is not None:
        _outside(evidence_ref, "reference rehearsal folder")  # before anything is written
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
    if evidence_ref is not None:  # computed before config.yaml exists: a STOP leaves none
        cfg["rq3_training_evidence"] = evidence_from(evidence_ref, cfg)
    data = yaml.safe_dump(cfg, sort_keys=False).encode()
    (out / "config.yaml").write_bytes(data)
    (out / "config.sha256").write_text(hashlib.sha256(data).hexdigest())
    return root


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="make_world.py")
    p.add_argument("out", type=Path)
    for name, default in (("train", 900), ("val", 8), ("test", 4), ("punches", 2), ("seed", 7)):
        p.add_argument(f"--{name}", type=int, default=default)
    p.add_argument("--evidence-from", type=Path, default=None, dest="evidence_from")
    a = p.parse_args(argv)
    root = build(
        a.out,
        train=a.train,
        val=a.val,
        test=a.test,
        punches=a.punches,
        seed=a.seed,
        evidence_ref=a.evidence_from,
    )
    print(
        f"synthetic world written: {sum(1 for _ in (root / 'crops').iterdir())} people with crops"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
