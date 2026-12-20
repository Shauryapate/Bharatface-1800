"""The R0 runbook tools in ops/r0 - synthetic data only; no Docker is run.

Covers the host-side expectations and their container-permission model, the
post-run check, and the rehearsal path: the real CLI with the training
configuration swapped, one pipeline at a time, also under ``python -I``. The
access-log append (A112) is tested in test_r0_append.py.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from bharatface.fusion import embed as fe
from bharatface.privacy import access_log, r0_records
from bharatface.studies import plan_rq6

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops" / "r0"
sys.path.insert(0, str(OPS))

import cli_rehearsal  # noqa: E402
import make_world  # noqa: E402
import r0_append  # noqa: E402
import r0_expect as x  # noqa: E402
import r0_gate  # noqa: E402
import r0_mounts  # noqa: E402
import r0_pair  # noqa: E402

ATTEMPT = "R0a-20261119T101500Z"


# ======================================================================= expectations


def _stat(mode, uid, gid):
    return os.stat_result((mode, 0, 0, 1, uid, gid, 1, 0, 0, 0))


@pytest.mark.parametrize(
    "mode, uid, gid, need, ok",
    [
        (0o600, 1000, 1000, x.READ, True),  # owner read
        (0o200, 1000, 1000, x.READ, False),
        (0o640, 2000, 1000, x.READ, True),  # group read, container gid 0 == host gid
        (0o640, 2000, 3000, x.READ, False),  # a group the container lacks
        (0o604, 2000, 3000, x.READ, True),  # other read
        (0o700, 1000, 1000, x.SEARCH, True),
        (0o600, 1000, 1000, x.SEARCH, False),  # owner cannot search the folder
        (0o750, 2000, 3000, x.SEARCH, False),
    ],
)
def test_the_container_permission_model(mode, uid, gid, need, ok):
    assert x.container_can(_stat(mode, uid, gid), need, 1000, 1000) is ok


@pytest.fixture
def crops(tmp_path):
    root = tmp_path / "private"
    (root / "crops" / "p1").mkdir(parents=True)
    (root / "crops" / "p1" / "img1_scrfd.png").write_bytes(b"png")
    return root


def _present(root, pid="p1", image="img1", **kw):
    ids = {"host_uid": kw.get("uid", os.getuid()), "host_gid": kw.get("gid", os.getgid())}
    return x.crop_present(root, pid, image, "scrfd", ids["host_uid"], ids["host_gid"])


def test_present_and_absent_crops(crops):
    assert _present(crops) is True
    assert _present(crops, image="img2") is False
    assert _present(crops, pid="p2") is False


def test_crop_problems_are_refused_not_counted_as_missing(crops, tmp_path):
    f = crops / "crops" / "p1" / "img1_scrfd.png"
    f.write_bytes(b"")
    with pytest.raises(SystemExit, match="empty"):
        _present(crops)
    f.write_bytes(b"png")
    f.chmod(0o200)
    with pytest.raises(SystemExit, match="not be readable inside the container"):
        _present(crops)
    f.chmod(0o600)
    (crops / "crops" / "p1" / "img3_scrfd.png").mkdir()
    with pytest.raises(SystemExit, match="not a regular file"):
        _present(crops, image="img3")
    real = tmp_path / "real.png"
    real.write_bytes(b"png")
    (crops / "crops" / "p1" / "img4_scrfd.png").symlink_to(real)
    with pytest.raises(SystemExit, match="crop file is a symlink"):
        _present(crops, image="img4")
    (tmp_path / "elsewhere").mkdir()
    (crops / "crops" / "p2").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(SystemExit, match="folder is a symlink"):
        _present(crops, pid="p2")
    (crops / "crops" / "p3").write_text("not a folder")
    with pytest.raises(SystemExit, match="not a folder"):
        _present(crops, pid="p3")


def test_crop_access_follows_the_container_identity_not_the_host_groups(crops):
    f = crops / "crops" / "p1" / "img1_scrfd.png"
    f.chmod(0o640)
    (crops / "crops" / "p1").chmod(0o711)  # explicit (never the umask); searchable by all
    other_uid = os.getuid() + 1  # as if the file belonged to someone else
    assert _present(crops, uid=other_uid, gid=os.getgid()) is True  # via the group bits
    with pytest.raises(SystemExit, match="not be readable inside the container"):
        _present(crops, uid=other_uid, gid=os.getgid() + 1)  # host groups do not count


def test_an_unsearchable_folder_is_refused(crops):
    folder = crops / "crops" / "p1"
    folder.chmod(0o600)
    try:
        with pytest.raises(SystemExit, match="cannot be examined on the host"):
            _present(crops)
    finally:
        folder.chmod(0o700)
    folder.chmod(0o640)
    try:
        with pytest.raises(SystemExit, match="STOP"):
            _present(crops, uid=os.getuid() + 1, gid=os.getgid() + 1)
    finally:
        folder.chmod(0o700)


def test_an_acl_is_refused(crops, monkeypatch):
    monkeypatch.setattr(x.os, "listxattr", lambda *a, **k: ["system.posix_acl_access"])
    with pytest.raises(SystemExit, match="ACL"):
        _present(crops)


# ======================================================================= the rehearsal path


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A synthetic rehearsal world with fake weights whose hashes are its pins."""
    out = tmp_path_factory.mktemp("rehearsal")
    root = make_world.build(out / "w", train=12, val=8, test=4, punches=4, seed=31)
    cfg = yaml.safe_load((out / "w" / "config.yaml").read_bytes())
    models = out / "models"
    models.mkdir()
    registry = {}
    for pipeline in cfg["pipelines"]:
        spec = cfg["stores"][pipeline]
        weights = models / spec["weights_file"]
        weights.write_bytes(hashlib.sha256(pipeline.encode()).digest() * 8)
        spec["weights_sha256"] = x.sha256_file(weights)
        registry[x.REGISTRY[spec["model"]]] = {
            "file": spec["weights_file"],
            "sha256": spec["weights_sha256"],
        }
    data = yaml.safe_dump(cfg, sort_keys=False).encode()
    config = out / "config.yaml"
    config.write_bytes(data)
    src = out / "src"
    for module in x.MODULES:
        rel = Path(*module.split(".")).with_suffix(".py")
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "src" / rel, src / rel)
    (src / "bharatface" / "vision" / "models.yaml").write_text(yaml.safe_dump(registry))
    pending = out / "pending"
    pending.mkdir()
    manifest = out / "approved-code.sha256"  # A119: a synthetic approval of the six copies
    manifest.write_text(
        "".join(
            f"{x.sha256_file(src / x.module_path(m).removeprefix('src/'))}  {x.module_path(m)}\n"
            for m in sorted(x.MODULES)
        )
    )
    return {
        "root": root,
        "config": config,
        "sha": hashlib.sha256(data).hexdigest(),
        "cfg": cfg,
        "models": models,
        "src": src,
        "pending": pending,
        "manifest": manifest,
        "anchor": x.sha256_file(manifest),
    }


@pytest.fixture(scope="module")
def built(world):
    """Both rehearsal steps, run once, natively: the mount derivation, then the real
    CLI through the wrapper with one pipeline, exactly as r0-step.sh runs them."""
    from conftest_rq6 import prepare_r0

    tcfg = yaml.safe_load(world["config"].read_bytes())
    steps = {}
    for pipeline, step in zip(world["cfg"]["pipelines"], ("R0a", "R0b"), strict=True):
        att = world["pending"] / f"{step}-20261119T101500Z"
        att.mkdir()
        (att / "access.log").write_text("")
        args, details = r0_mounts.mounts(
            world["root"], att, world["config"], world["sha"], r0_records.new_attempt_nonce()
        )
        plan_rq6.load_training.cache_clear()
        buffer = io.StringIO()
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("BF_PRIVATE_ROOT", str(world["root"]))
            mp.setenv("BF_MODELS_ROOT", str(world["models"]))
            prepare_r0(world["root"], None, tcfg, mp, require_pins=True, write_registrations=False)
            with contextlib.redirect_stdout(buffer):
                rc = cli_rehearsal.main(
                    ["fusion", "embed", "--quiet", "--split", "train", "--pipelines", pipeline],
                    config=world["config"],
                    patch=mp.setattr,
                )
        plan_rq6.load_training.cache_clear()
        steps[pipeline] = {
            "attempt": att,
            "args": args,
            "details": details,
            "rc": rc,
            "out": json.loads(buffer.getvalue()),
            "dirs_after": sorted(d.name for d in (world["root"] / "embeddings").iterdir()),
        }
    return steps


def test_the_rehearsal_runs_the_real_cli_one_pipeline_at_a_time(world, built):
    sface, arc = world["cfg"]["pipelines"]
    for pipeline, step in built.items():
        assert step["rc"] == 0
        assert list(step["out"]["stores"]) == [pipeline]
        assert step["out"]["training_config_sha256"] == world["sha"]  # swapped bytes, real loader
        d = step["details"]
        assert d["mounted"] == d["people"] > 0 and len(step["args"]) == 2 * d["mounted"]
        assert all(a == "--mount" or a.endswith(",readonly") for a in step["args"])
        result = r0_gate.check(
            world["root"],
            step["attempt"],
            pipeline,
            world["config"],
            world["sha"],
            world["models"],
            world["src"],
            world["manifest"],
            world["anchor"],
        )
        assert result["check"] == "passed" and result["rows"] > 0
    arc_dir = world["cfg"]["stores"][arc]["directory"]
    assert arc_dir not in built[sface]["dirs_after"]  # R0a never touched the ArcFace store
    assert arc_dir in built[arc]["dirs_after"]
    logged = [e for e in access_log.read(world["root"]) if e["action"].startswith("fusion-embed")]
    assert [e["action"] for e in logged] == ["fusion-embed-start", "fusion-embed-end"] * 2
    assert all(e["details"]["pipelines"] == 1 for e in logged[::2])
    assert r0_pair.compare(world["root"]) == []

    # under python -I, as the runbook runs them
    a = built[sface]["attempt"]
    gate = subprocess.run(
        [
            sys.executable,
            "-I",
            str(OPS / "r0_gate.py"),
            str(world["root"]),
            str(a),
            sface,
            str(world["config"]),
            world["sha"],
            str(world["models"]),
            str(world["src"]),
            str(world["manifest"]),
        ],
        input=world["anchor"] + "\n",  # A135: the anchor only on standard input
        capture_output=True,
        text=True,
        cwd="/",
    )
    assert gate.returncode == 0, gate.stderr
    assert json.loads(gate.stdout)["check"] == "passed"
    pair = subprocess.run(
        [sys.executable, "-I", str(OPS / "r0_pair.py"), str(world["root"])],
        capture_output=True,
        text=True,
        cwd="/",
    )
    assert pair.returncode == 0 and "agree" in pair.stdout


def _store(world, pipeline):
    return world["root"] / "embeddings" / world["cfg"]["stores"][pipeline]["directory"]


def _gate(world, built, pipeline, manifest=None, anchor=None):
    att = built[pipeline]["attempt"]
    return r0_gate.check(
        world["root"],
        att,
        pipeline,
        world["config"],
        world["sha"],
        world["models"],
        world["src"],
        world["manifest"] if manifest is None else manifest,
        world["anchor"] if anchor is None else anchor,
    )


def test_the_check_refuses_code_that_is_live_but_not_approved(world, built, tmp_path):
    """A119 (F4): the store's recorded code hashes equal the live source - the old,
    self-referential check passes - but the approved manifest names other code."""
    pipeline = world["cfg"]["pipelines"][0]
    lines = world["manifest"].read_text().splitlines()
    lines[0] = "0" * 64 + lines[0][64:]  # one module approved with another digest
    other = tmp_path / "approved-code.sha256"
    other.write_text("\n".join(lines) + "\n")
    with pytest.raises(SystemExit, match="approved code hash"):
        _gate(world, built, pipeline, other, x.sha256_file(other))


@pytest.mark.parametrize(
    "content, anchor, match",
    [
        (None, "0" * 64, "does not match its approved hash"),  # the anchor names another file
        (None, "", "does not match its approved hash"),  # no anchor
        ("0" * 64 + " src/x.py\n", None, "malformed"),  # one space: not sha256sum format
        ("0" * 64 + "  src/x.py\n" + "1" * 64 + "  src/x.py\n", None, "malformed"),  # twice
    ],
)
def test_the_check_refuses_a_manifest_that_is_not_the_approved_one(
    world, built, tmp_path, content, anchor, match
):
    pipeline = world["cfg"]["pipelines"][0]
    manifest = world["manifest"]
    if content is not None:
        manifest = tmp_path / "approved-code.sha256"
        manifest.write_text(content)
    with pytest.raises(SystemExit, match=match):
        _gate(
            world, built, pipeline, manifest, x.sha256_file(manifest) if anchor is None else anchor
        )
    link = tmp_path / "link.sha256"
    link.symlink_to(world["manifest"])
    with pytest.raises(SystemExit, match="missing or a symlink"):
        _gate(world, built, pipeline, link, world["anchor"])


@pytest.mark.parametrize(
    "tamper, match",
    [
        (
            lambda m: m["counts"]["skipped"].update({"unreadable": {"registration": 1}}),
            "counts.skipped",
        ),
        (lambda m: m.update(manifest_sha256="0" * 64), "manifest_sha256"),
        (lambda m: m.update(crops_sha256="0" * 64), "crops_sha256"),
        (lambda m: m.update(training_config_sha256="0" * 64), "training_config_sha256"),
        (lambda m: m.update(model_sha256="0" * 64), "model_sha256"),
        (lambda m: m.update(split="val"), "split"),
        (lambda m: m["counts"].update(requested={"punch": 1}), "counts.requested"),
        (
            lambda m: m["implementation"]["files"].update({"bharatface.vision.embed": "0" * 64}),
            "code hash",
        ),
    ],
)
def test_the_check_names_every_tampered_field(world, built, tamper, match):
    pipeline = world["cfg"]["pipelines"][0]
    meta_path = _store(world, pipeline) / "meta.json"
    original = meta_path.read_bytes()
    meta = json.loads(original)
    tamper(meta)
    meta_path.write_text(json.dumps(meta))
    try:
        with pytest.raises(SystemExit, match=match):
            _gate(world, built, pipeline)
    finally:
        meta_path.write_bytes(original)
    assert _gate(world, built, pipeline)["check"] == "passed"


def test_the_check_catches_store_crop_and_weights_problems(world, built, tmp_path):
    pipeline = world["cfg"]["pipelines"][0]
    store = _store(world, pipeline)
    extra = store / "vectors.npy.tmp"
    extra.write_bytes(b"x")
    with pytest.raises(SystemExit, match="the store holds"):
        _gate(world, built, pipeline)
    extra.unlink()

    vectors = store / "vectors.npy"
    keep = tmp_path / "keep.npy"
    shutil.copy2(vectors, keep)
    vectors.unlink()
    vectors.symlink_to(keep)
    with pytest.raises(SystemExit, match="store file is a symlink"):
        _gate(world, built, pipeline)
    vectors.unlink()
    shutil.copy2(keep, vectors)

    weights = world["models"] / world["cfg"]["stores"][pipeline]["weights_file"]
    good = weights.read_bytes()
    weights.write_bytes(b"other weights")
    try:
        with pytest.raises(SystemExit, match="weights hash"):
            _gate(world, built, pipeline)
    finally:
        weights.write_bytes(good)

    tcfg = yaml.safe_load(world["config"].read_bytes())
    image_id, pid, _ = x.split_by_crop(world["root"], x.union(world["root"], tcfg)[0], "scrfd")[0][
        0
    ]
    crop = x.crop_file(world["root"], pid, image_id, "scrfd")  # an embedded training crop
    data = crop.read_bytes()
    crop.write_bytes(data + b"changed")
    try:
        with pytest.raises(SystemExit, match="crops_sha256"):
            _gate(world, built, pipeline)
    finally:
        crop.write_bytes(data)
    crop.unlink()
    try:
        with pytest.raises(SystemExit, match="counts|crops or lists changed|embedded"):
            _gate(world, built, pipeline)
    finally:
        crop.write_bytes(data)
    assert _gate(world, built, pipeline)["check"] == "passed"


def test_expectations_match_r0_on_the_world(world):
    tcfg = yaml.safe_load(world["config"].read_bytes())
    items, merged = x.union(world["root"], tcfg)
    r0_items, facts = fe.training_union(world["root"], tcfg)
    assert items == [(i.image_id, i.pid, i.role) for i in r0_items]
    assert merged == facts["duplicates_merged"] and x.by_role(items) == facts["requested"]
    assert x.manifest(items) == fe.manifest_sha256(r0_items)
    present, _ = x.split_by_crop(world["root"], items, "scrfd")
    pairs = [
        (i, hashlib.sha256(x.crop_file(world["root"], p, i, "scrfd").read_bytes()).hexdigest())
        for i, p, _ in present
    ]
    assert x.crops_digest(world["root"], present, "scrfd") == fe.crops_sha256(pairs)


def test_union_refusals(world, tmp_path):
    tcfg = yaml.safe_load(world["config"].read_bytes())
    bad = json.loads(json.dumps(tcfg))
    first = next(iter(bad["lists"]))
    bad["lists"][first]["p1_sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="differs from its pin"):
        x.union(world["root"], bad)
    with pytest.raises(SystemExit, match="expected hash"):
        x.load_config(world["config"], "0" * 64)


# ----------------------------------------------------------------------- under python -I


def _run_i(args, **env):
    full = {k: v for k, v in os.environ.items() if not k.startswith(("BF_", "PYTHON"))}
    full.update(env)
    return subprocess.run(
        [sys.executable, "-I", *map(str, args)], capture_output=True, text=True, cwd="/", env=full
    )


def test_the_wrapper_swaps_the_configuration_under_isolated_mode(world, tmp_path):
    missing = tmp_path / "missing"
    r = _run_i(
        [OPS / "cli_rehearsal.py", "fusion", "embed", "--pipelines", "bogus@x"],
        BF_REHEARSAL_CONFIG=str(world["config"]),
        BF_PRIVATE_ROOT=str(missing),
    )
    assert r.returncode == 1 and "unknown pipeline" in r.stderr
    r = _run_i(
        [OPS / "cli_rehearsal.py", "fusion", "embed", "--pipelines", "sface@scrfd"],
        BF_REHEARSAL_CONFIG=str(world["config"]),
        BF_PRIVATE_ROOT=str(missing),
    )
    assert (
        r.returncode == 1 and "private root does not exist" in r.stderr
    )  # loader and selection passed
    wrong = tmp_path / "wrong.yaml"
    wrong.write_bytes(world["config"].read_bytes().replace(b"rq6-train/v1", b"rq6-train/v0"))
    r = _run_i(
        [OPS / "cli_rehearsal.py", "fusion", "embed"],
        BF_REHEARSAL_CONFIG=str(wrong),
        BF_PRIVATE_ROOT=str(missing),
    )
    assert (
        r.returncode == 1 and "another version" in r.stderr
    )  # the swapped bytes hit the real loader
    r = _run_i(
        [OPS / "cli_rehearsal.py", "fusion", "embed"], BF_REHEARSAL_CONFIG=str(tmp_path / "none")
    )
    assert r.returncode == 1 and "not a rehearsal" in r.stderr
    assert not missing.exists()


def test_the_mount_derivation_runs_under_isolated_mode(world, tmp_path):
    att = tmp_path / "R0a-20261119T101500Z"
    att.mkdir()
    (att / "access.log").write_text("")
    nonce = r0_records.new_attempt_nonce()
    r = _run_i([OPS / "r0_mounts.py", world["root"], att, world["config"], world["sha"], nonce])
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    n = int(lines[-1].split()[1])
    assert len(lines) == 2 * n + 1 and lines[0] == "--mount"
    first = json.loads((att / "access.log").read_text())
    assert first["action"] == "fusion-embed-mounts"
    assert first["details"]["attempt_nonce"] == nonce  # A114: kept intact by the scrubber
    assert first["details"]["step"] == "R0a"  # A115


def test_make_world_and_the_append_tool_run_under_isolated_mode(tmp_path):
    r = _run_i(
        [
            OPS / "make_world.py",
            tmp_path / "w",
            "--train",
            "12",
            "--val",
            "8",
            "--test",
            "4",
            "--punches",
            "4",
        ]
    )
    assert r.returncode == 0, r.stderr
    data = (tmp_path / "w" / "config.yaml").read_bytes()
    assert (tmp_path / "w" / "config.sha256").read_text() == hashlib.sha256(data).hexdigest()
    r = _run_i([OPS / "make_world.py", ROOT / "inside-repo"])
    assert r.returncode == 1 and "outside the repository" in r.stderr
    assert not (ROOT / "inside-repo").exists()
    r = _run_i([OPS / "r0_append.py", tmp_path / "missing", tmp_path / "x.log"])
    assert r.returncode == 1 and "attempt folder is missing" in r.stderr


# ------------------------------------------------- RQ3 training evidence from a reference

# 60 people x 8 punches: enough impostors for RQ3's threshold at FMR 0.001 (as in
# test_cli_rq6), so every training count is estimable.
EVIDENCE_WORLD = {"train": 60, "val": 8, "test": 4, "punches": 8, "seed": 7}
EVIDENCE_ARGS = [a for k, v in EVIDENCE_WORLD.items() for a in (f"--{k}", str(v))]


def _fit_through_the_wrapper(folder: Path) -> tuple[int, str, str]:
    """'fusion fit' with every pin on, through cli_rehearsal (the config swap R1 uses)."""
    out, err = io.StringIO(), io.StringIO()
    plan_rq6.load_training.cache_clear()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("BF_PRIVATE_ROOT", str(folder / "private"))
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli_rehearsal.main(
                ["fusion", "fit", "--quiet", "--bootstrap", "20"],
                config=folder / "config.yaml",
                patch=mp.setattr,
            )
    plan_rq6.load_training.cache_clear()
    return rc, out.getvalue(), err.getvalue()


def _r0_natively(folder: Path) -> None:
    """R0a and R0b on a rehearsal folder, left as r0-step.sh leaves them, with the
    stub model: the real mount derivation writes each attempt's first line; the real
    CLI (through the wrapper) embeds one pipeline and its two lines go to the attempt
    log (in Docker that log is the container's access.log); result.json is the CLI's
    output; a gate record; then the real append tool."""
    from conftest_rq6 import prepare_r0

    root, config = folder / "private", folder / "config.yaml"
    sha = (folder / "config.sha256").read_text()
    tcfg = {**yaml.safe_load(config.read_bytes()), "sha256": sha}
    log = root / "access.log"
    if not log.exists():
        log.write_text("")
    log.chmod(0o600)  # as r0-rehearsal-setup.sh leaves it (the append tool requires it)
    (folder / "pending").mkdir(mode=0o700, exist_ok=True)
    for n, (step, pipeline) in enumerate(make_world.STEPS):
        att = folder / "pending" / f"{step}-20261122T01000{n}Z"
        att.mkdir(mode=0o700)
        (att / "access.log").write_text("")
        r0_mounts.mounts(root, att, config, sha, r0_records.new_attempt_nonce())
        before = log.stat().st_size
        buffer = io.StringIO()
        plan_rq6.load_training.cache_clear()
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("BF_PRIVATE_ROOT", str(root))
            prepare_r0(root, None, tcfg, mp, require_pins=True, write_registrations=False)
            with contextlib.redirect_stdout(buffer):
                rc = cli_rehearsal.main(
                    ["fusion", "embed", "--quiet", "--split", "train", "--pipelines", pipeline],
                    config=config,
                    patch=mp.setattr,
                )
        plan_rq6.load_training.cache_clear()
        assert rc == 0
        with open(log, "rb+") as h:  # the container's lines belong to the attempt log
            h.seek(before)
            lines = h.read()
            h.truncate(before)
        with open(att / "access.log", "ab") as h:
            h.write(lines)
        (att / "result.json").write_text(buffer.getvalue())
        (att / "gate.json").write_text(json.dumps({"check": "passed", "pipeline": pipeline}))
        assert r0_append.main([str(att), str(log)]) == 0


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """A finished synthetic rehearsal: world, R0a and R0b gated and appended."""
    ref = tmp_path_factory.mktemp("evidence") / "ref"
    make_world.build(ref, **EVIDENCE_WORLD)
    _r0_natively(ref)
    return ref


@pytest.fixture(scope="module")
def evidenced(reference):
    """A second world, built under python -I with --evidence-from the reference, then
    its own independent R0."""
    folder = reference.parent / "evidenced"
    r = _run_i([OPS / "make_world.py", folder, *EVIDENCE_ARGS, "--evidence-from", reference])
    assert r.returncode == 0, r.stderr
    _r0_natively(folder)
    return folder


def _cfg(folder: Path) -> dict:
    return yaml.safe_load((folder / "config.yaml").read_bytes())


def test_reference_evidence_is_rq3s_own_counts_for_all_six(reference, evidenced):
    import pyarrow.parquet as pq

    from bharatface.quality import features as qf
    from bharatface.store import embeddings as store
    from bharatface.studies import fusion as rq6

    ref_cfg, cfg = _cfg(reference), _cfg(evidenced)
    assert ref_cfg["rq3_training_evidence"] == {}  # the reference itself has none
    evidence = cfg.pop("rq3_training_evidence")
    assert cfg == {k: v for k, v in ref_cfg.items() if k != "rq3_training_evidence"}
    data = (evidenced / "config.yaml").read_bytes()
    assert (evidenced / "config.sha256").read_text() == hashlib.sha256(data).hexdigest()

    # recomputed here, independently, from the reference's stores with RQ3's code
    root = reference / "private"
    feats, _ = qf.load(root, "train")
    want = {}
    for pipeline in ref_cfg["pipelines"]:
        st = store.open_store(root / "embeddings" / ref_cfg["stores"][pipeline]["directory"])
        for variant, entry in ref_cfg["lists"].items():
            p1 = pq.read_table(fe.list_path(root, entry["directory"], "P1"))
            c = rq6.rq3_training_counts(p1, st, feats, float(ref_cfg["operating_point_fmr"]))
            want[f"{pipeline}/{variant}"] = {k: c[k] for k in rq6.EVIDENCE_FIELDS}
    assert len(evidence) == 6 and evidence == want
    for entry in evidence.values():
        assert list(entry) == list(rq6.EVIDENCE_FIELDS)
        assert all(type(v) is int for v in entry.values())
        assert entry["training_probes"] > 0 and entry["training_people"] > 0


def test_a_world_with_reference_evidence_fits_through_the_config_swap(evidenced):
    rc, out, err = _fit_through_the_wrapper(evidenced)
    assert rc == 0, err
    result = json.loads(out)
    assert len(result["models"]) == 6
    assert result["training_config_sha256"] == (evidenced / "config.sha256").read_text()
    actions = [e["action"] for e in access_log.read(evidenced / "private")]
    assert actions[-2:] == ["fusion-fit-start", "fusion-fit-end"]


def test_without_the_flag_the_fit_still_refuses_for_missing_evidence(reference, tmp_path):
    copy = tmp_path / "ref"
    shutil.copytree(reference, copy)
    rc, _, err = _fit_through_the_wrapper(copy)  # LOW-2: an empty evidence map
    assert rc == 1 and "has no RQ3 training evidence for sface@scrfd/raw" in err


def test_a_reference_built_with_other_arguments_is_refused(reference, tmp_path):
    out = tmp_path / "w"
    args = [*EVIDENCE_ARGS[:-1], "8"]  # another seed
    r = _run_i([OPS / "make_world.py", out, *args, "--evidence-from", reference])
    assert r.returncode == 1 and "not built with the same arguments" in r.stderr
    assert not (out / "config.yaml").exists() and not (out / "config.sha256").exists()
    cfg = _cfg(reference)
    cfg["features"]["sha256"] = "0" * 64  # another configuration, directly
    with pytest.raises(SystemExit, match="not built with the same arguments"):
        make_world.evidence_from(reference, cfg)


def _extra_attempt(copy: Path, *, gated: bool, appended: bool) -> None:
    """A second R0a attempt in the reference: success-shaped, optionally appended
    with the real tool and gated."""
    att = copy / "pending" / "R0a-20261122T020000Z"
    att.mkdir(mode=0o700)
    (att / "access.log").write_text("")
    access_log.record(
        att,
        "fusion-embed-mounts",
        split="train",
        details={"people": 3, "attempt_nonce": r0_records.new_attempt_nonce(), "step": "R0a"},
    )
    for action in ("fusion-embed-start", "fusion-embed-end"):
        access_log.record(att, action, split="train", details={"pipelines": 1})
    if appended:
        assert r0_append.main([str(att), str(copy / "private" / "access.log")]) == 0
    if gated:
        (att / "gate.json").write_text(json.dumps({"check": "passed", "pipeline": "sface@scrfd"}))


def _edit_json(path: Path, change) -> None:
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def _sface_store(copy: Path) -> Path:
    return copy / "private" / "embeddings" / _cfg(copy)["stores"]["sface@scrfd"]["directory"]


def _arcface_store(copy: Path) -> Path:
    return copy / "private" / "embeddings" / _cfg(copy)["stores"]["arcface_r50@scrfd"]["directory"]


def _sface_attempt(copy: Path) -> Path:
    return copy / "pending" / "R0a-20261122T010000Z"


TAMPER = {
    "vectors file": (
        lambda c: (_sface_store(c) / "vectors.npy").write_bytes(
            (_sface_store(c) / "vectors.npy").read_bytes() + b"\0"
        ),
        "store is not the one",
    ),
    "index file": (
        lambda c: (_sface_store(c) / "index.parquet").write_bytes(b"other index"),
        "store is not the one",
    ),
    "store built under another configuration": (
        lambda c: _edit_json(
            _sface_store(c) / "meta.json",
            lambda d: d.update(training_config_sha256="0" * 64),
        ),
        "it was built under another training configuration",  # the fit's training_store
    ),
    "R0 result disagrees": (
        lambda c: _edit_json(
            _sface_attempt(c) / "result.json",
            lambda d: d["stores"]["sface@scrfd"].update(vectors_sha256="0" * 64),
        ),
        "store is not the one",
    ),
    "gate refused": (
        lambda c: (_sface_attempt(c) / "gate.json").write_text(
            json.dumps({"check": "refused", "pipeline": "sface@scrfd"})
        ),
        "gate did not pass",
    ),
    "gate for another pipeline": (
        lambda c: (_sface_attempt(c) / "gate.json").write_text(
            json.dumps({"check": "passed", "pipeline": "arcface_r50@scrfd"})
        ),
        "gate did not pass",
    ),
    "gate record missing": (
        lambda c: (_sface_attempt(c) / "gate.json").unlink(),
        "0 gated R0a attempts",
    ),
    "append marker missing": (
        lambda c: (_sface_attempt(c) / "APPENDED").unlink(),
        "not verified as appended",
    ),
    "an unappended attempt": (
        lambda c: _extra_attempt(c, gated=False, appended=False),
        "not verified as appended",
    ),
    "two gated attempts": (
        lambda c: _extra_attempt(c, gated=True, appended=True),
        "2 gated R0a attempts",
    ),
    "configuration hash record": (
        lambda c: (c / "config.sha256").write_text("0" * 64),
        "does not match its recorded hash",
    ),
    "store incomplete": (
        lambda c: (_sface_store(c) / "vectors.npy").unlink(),
        "vectors.npy is missing",
    ),
    # MEDIUM-1: the inputs must match the configuration's pins, as the fit requires
    "P1 table": (
        lambda c: _rewrite_table(_list_file(c, "P1"), lambda t: t.slice(1)),
        "does not match its pinned content hash",
    ),
    "P2 table": (
        lambda c: _rewrite_table(_list_file(c, "P2"), lambda t: t.slice(1)),
        "does not match its pinned content hash",
    ),
    "feature table": (
        lambda c: _rewrite_table(_feature_file(c), lambda t: t.slice(1)),
        "no longer matches its hash",
    ),
    "feature table and its own record": (
        lambda c: _rewrite_features_consistently(c),
        "feature table does not match its pinned hash",
    ),
    # LOW-3: a gate record must be a regular file
    "gate record a symlink": (
        lambda c: _gate_symlink(c, dangling=False),
        "gate record of R0a-20261122T010000Z is a symlink",
    ),
    "gate record a dangling symlink": (
        lambda c: _gate_symlink(c, dangling=True),
        "gate record of R0a-20261122T010000Z is a symlink",
    ),
}


def _list_file(copy: Path, table: str, list_name: str | None = None) -> Path:
    lists = _cfg(copy)["lists"]
    entry = lists[list_name] if list_name is not None else next(iter(lists.values()))
    return fe.list_path(copy / "private", entry["directory"], table)


def _feature_file(copy: Path) -> Path:
    from bharatface.quality import features as qf

    return qf.table_path(copy / "private", "train")


def _rewrite_table(path: Path, change) -> None:
    import pyarrow.parquet as pq

    pq.write_table(change(pq.read_table(path)), path)


def _rewrite_features_consistently(copy: Path) -> None:
    """A changed feature table whose own record is updated to match it: qf.load
    accepts it, so only the configuration's pin can refuse it."""
    import pyarrow.parquet as pq

    from bharatface.protocols import build as protocols
    from bharatface.quality import features as qf

    path = _feature_file(copy)
    table = pq.read_table(path).slice(1)
    pq.write_table(table, path)
    _edit_json(
        qf.meta_path(copy / "private", "train"),
        lambda d: d.update(sha256=protocols.content_hash(table)),
    )


def _gate_symlink(copy: Path, *, dangling: bool) -> None:
    gate = _sface_attempt(copy) / "gate.json"
    target = copy.parent / "outside-gate.json"
    if not dangling:
        target.write_bytes(gate.read_bytes())
    gate.unlink()
    gate.symlink_to(target)


@pytest.mark.parametrize("tamper", sorted(TAMPER))
def test_a_reference_with_broken_provenance_is_refused(tmp_path, tamper):
    # A fresh reference each time: a copy can never verify as appended, because the
    # append record binds access.log's device and inode (A113).
    copy = tmp_path / "ref"
    make_world.build(copy, **EVIDENCE_WORLD)
    _r0_natively(copy)
    cfg = _cfg(copy)
    make_world.evidence_from(copy, cfg)  # the untouched copy is accepted
    change, match = TAMPER[tamper]
    change(copy)
    with pytest.raises(SystemExit, match=match):
        make_world.evidence_from(copy, cfg)


def test_non_estimable_counts_are_refused(tmp_path):
    small = tmp_path / "small"
    make_world.build(small, train=12, val=8, test=4, punches=4, seed=31)
    _r0_natively(small)
    with pytest.raises(SystemExit, match="not estimable"):
        make_world.evidence_from(small, _cfg(small))


def test_evidence_is_validated_never_coerced(reference, monkeypatch):
    """LOW-5: a count that is not a plain integer (here a bool) is refused, not cast."""
    from bharatface.studies import fusion as rq6

    real = rq6.rq3_training_counts
    monkeypatch.setattr(
        rq6, "rq3_training_counts", lambda *a: {**real(*a), "training_failures": True}
    )
    with pytest.raises(SystemExit, match="non-integer counts: training_failures"):
        make_world.evidence_from(reference, _cfg(reference))


def test_the_reference_folder_is_confined(reference, tmp_path, monkeypatch):
    cfg = _cfg(reference)
    with pytest.raises(SystemExit, match="outside the repository and the private folder"):
        make_world.evidence_from(ROOT / "no-such-reference", cfg)
    fake_private = tmp_path / "private-home"
    inside = fake_private / "ref"
    shutil.copytree(reference, inside)
    monkeypatch.setattr(make_world, "REAL_PRIVATE", fake_private)
    with pytest.raises(SystemExit, match="outside the repository and the private folder"):
        make_world.evidence_from(inside, cfg)
    out = tmp_path / "w"
    with pytest.raises(SystemExit, match="outside the repository and the private folder"):
        make_world.build(out, **EVIDENCE_WORLD, evidence_ref=inside)
    assert not out.exists()  # refused before anything was written


def _chain(cfg: dict) -> list[str]:
    """The reference folders evidence_from checks, parents first."""
    sface = cfg["stores"]["sface@scrfd"]["directory"]
    arcface = cfg["stores"]["arcface_r50@scrfd"]["directory"]
    first = next(iter(cfg["lists"].values()))["directory"]
    return [
        "private",
        "pending",
        "private/embeddings",
        "private/protocols",
        "private/quality",
        f"private/embeddings/{sface}",
        f"private/embeddings/{arcface}",
        f"private/protocols/{first}",
    ]


@pytest.mark.parametrize("linked", range(8))
def test_a_symlinked_reference_folder_is_refused_before_any_read_through_it(
    reference, tmp_path, monkeypatch, linked
):
    """HIGH-1: a symlink anywhere on the folder chain (here pointing at the real,
    valid reference, standing in for any outside folder) is refused, and nothing
    is opened or listed through it or at its target."""
    from conftest_rq6 import FileWatch

    cfg = _cfg(reference)
    chain = _chain(cfg)
    target_rel = chain[linked]
    alt = tmp_path / "alt"
    alt.mkdir()
    for name in ("config.yaml", "config.sha256"):
        shutil.copy2(reference / name, alt / name)
    for rel in chain[:linked]:  # the folders before it are real
        (alt / rel).mkdir()
    (alt / target_rel).symlink_to(reference / target_rel, target_is_directory=True)
    with (
        FileWatch(monkeypatch) as watch,
        pytest.raises(SystemExit, match=f"folder {target_rel} is a symlink"),
    ):
        make_world.evidence_from(alt, cfg)
    alt_r, ref_r = alt.resolve(), reference.resolve()
    through = [str(alt_r / target_rel), str(ref_r / target_rel)]
    touched = [p for p in watch.paths() if any(p == t or p.startswith(t + os.sep) for t in through)]
    assert touched == []
    # in the test's own folders, only the two configuration files were opened
    mine = {p for p in watch.paths() if p.startswith((str(alt_r), str(ref_r)))}
    assert mine <= {str(alt_r / "config.yaml"), str(alt_r / "config.sha256")}


def test_a_folder_leaving_the_reference_through_its_name_is_refused(reference, tmp_path):
    """A list directory such as '../x' in the configuration cannot walk out."""
    alt = tmp_path / "alt"
    cfg = _cfg(reference)
    first = next(iter(cfg["lists"]))
    cfg["lists"][first]["directory"] = "../../../outside"  # private/protocols/../../.. = tmp
    data = yaml.safe_dump(cfg, sort_keys=False).encode()
    alt.mkdir()
    (alt / "config.yaml").write_bytes(data)
    (alt / "config.sha256").write_text(hashlib.sha256(data).hexdigest())
    for rel in _chain(_cfg(reference))[:7]:  # every folder before the list folders
        (alt / rel).mkdir()
    (tmp_path / "outside").mkdir()  # exists, so only the containment check can refuse
    with pytest.raises(SystemExit, match="does not stay inside the reference"):
        make_world.evidence_from(alt, cfg)


def test_a_reference_that_already_carries_evidence_is_refused(reference, tmp_path):
    alt = tmp_path / "alt"
    alt.mkdir()
    ref_cfg = _cfg(reference)
    carrying = {**ref_cfg, "rq3_training_evidence": {"sface@scrfd/raw": {"training_probes": 1}}}
    data = yaml.safe_dump(carrying, sort_keys=False).encode()
    (alt / "config.yaml").write_bytes(data)
    (alt / "config.sha256").write_text(hashlib.sha256(data).hexdigest())
    with pytest.raises(SystemExit, match="already carries RQ3 training evidence"):
        make_world.evidence_from(alt, ref_cfg)


def test_a_reference_input_changed_during_the_computation_is_refused(tmp_path, monkeypatch):
    """LOW-1: the inputs are fingerprinted before and after; a change in between
    (here to a P2 table, after it was read and checked) refuses."""
    from bharatface.studies import fusion as rq6

    ref = tmp_path / "ref"
    make_world.build(ref, **EVIDENCE_WORLD)
    _r0_natively(ref)
    p2 = _list_file(ref, "P2")
    real = rq6.rq3_training_counts

    def changing(*a):
        with open(p2, "ab") as h:
            h.write(b"\0")
        return real(*a)

    monkeypatch.setattr(rq6, "rq3_training_counts", changing)
    with pytest.raises(SystemExit, match="changed while the evidence was computed"):
        make_world.evidence_from(ref, _cfg(ref))


@pytest.mark.skipif(not (ROOT / ".venv" / "bin" / "python").exists(), reason="needs the .venv")
def test_the_setup_script_passes_evidence_from_through(reference, evidenced, tmp_path):
    """r0-rehearsal-setup.sh hands --evidence-from to make_world.py unchanged (no
    Docker: the setup script never calls it)."""
    w = tmp_path / "w"
    r = _bash(
        "r0-rehearsal-setup.sh",
        *EVIDENCE_ARGS,
        "--evidence-from",
        reference,
        R0_REHEARSAL_DIR=str(w),
        PYTHONDONTWRITEBYTECODE="1",
    )
    assert r.returncode == 0, r.stderr
    evidence = _cfg(w)["rq3_training_evidence"]
    assert len(evidence) == 6 and evidence == _cfg(evidenced)["rq3_training_evidence"]
    bad = tmp_path / "bad"
    r = _bash(
        "r0-rehearsal-setup.sh",
        *EVIDENCE_ARGS,
        "--evidence-from",
        ROOT,
        R0_REHEARSAL_DIR=str(bad),
    )
    assert r.returncode == 1 and "reference rehearsal folder must be outside" in r.stderr
    assert not (bad / "config.yaml").exists()


# --------------------------------------------- attempt folders, access.log, store metadata


def _skeleton(reference: Path, alt: Path) -> dict:
    """A reference folder with the reference's configuration and every folder of
    the validated chain, all real and empty, plus an empty regular access.log:
    enough to reach the attempt and access.log checks, which open nothing."""
    cfg = _cfg(reference)
    alt.mkdir()
    for name in ("config.yaml", "config.sha256"):
        shutil.copy2(reference / name, alt / name)
    folders = ["private", "pending", "private/embeddings", "private/protocols", "private/quality"]
    folders += [f"private/embeddings/{cfg['stores'][p]['directory']}" for p in cfg["pipelines"]]
    folders += [f"private/protocols/{e['directory']}" for e in cfg["lists"].values()]
    for rel in folders:
        (alt / rel).mkdir()
    (alt / "private" / "access.log").write_text("")
    return cfg


def _opened_in(watch, *folders: Path) -> set[str]:
    bases = [str(f.resolve()) for f in folders] + [str(f) for f in folders]
    return {p for p in watch.paths() if any(p == b or p.startswith(b + os.sep) for b in bases)}


ATTEMPT_ENTRIES = {
    "symlink to a folder outside the reference": (
        lambda alt, out: (alt / "pending" / "R0a-20261122T030000Z").symlink_to(
            out, target_is_directory=True
        ),
        "attempt R0a-20261122T030000Z is a symlink or not a folder",
    ),
    "symlink to a folder inside the reference": (
        lambda alt, out: (alt / "pending" / "R0a-20261122T030000Z").symlink_to(
            alt / "private", target_is_directory=True
        ),
        "attempt R0a-20261122T030000Z is a symlink or not a folder",
    ),
    "a regular file": (
        lambda alt, out: (alt / "pending" / "R0a-20261122T030000Z").write_text("not a folder"),
        "attempt R0a-20261122T030000Z is a symlink or not a folder",
    ),
    "a malformed attempt name": (
        lambda alt, out: (alt / "pending" / "R0a-latest").mkdir(),
        "unexpected entry 'R0a-latest'",
    ),
    "an unexpected entry": (
        lambda alt, out: (alt / "pending" / "notes.txt").write_text("x"),
        "unexpected entry 'notes.txt'",
    ),
}


@pytest.mark.parametrize("case", sorted(ATTEMPT_ENTRIES))
def test_an_attempt_entry_that_is_not_a_real_attempt_folder_is_refused_unread(
    reference, tmp_path, monkeypatch, case
):
    from conftest_rq6 import FileWatch

    alt = tmp_path / "alt"
    cfg = _skeleton(reference, alt)
    outside = tmp_path / "outside-attempt"  # a well-formed attempt's files, outside
    outside.mkdir()
    for name in ("access.log", "APPENDING", "APPENDED", "gate.json", "result.json"):
        (outside / name).write_text("{}")
    make, match = ATTEMPT_ENTRIES[case]
    make(alt, outside)
    with FileWatch(monkeypatch) as watch, pytest.raises(SystemExit, match=match):
        make_world.evidence_from(alt, cfg)
    assert _opened_in(watch, outside, alt / "private") == set()  # nothing read through it
    assert _opened_in(watch, alt) <= {
        str((alt / n).resolve()) for n in ("config.yaml", "config.sha256", "pending")
    }  # only the configuration was read and pending listed


ACCESS_LOGS = {
    "missing": (lambda log, out: log.unlink(), "access.log is missing"),
    "a symlink to a regular file": (
        lambda log, out: (log.unlink(), log.symlink_to(out)),
        "access.log is a symlink or not a regular file",
    ),
    "a dangling symlink": (
        lambda log, out: (log.unlink(), out.unlink(), log.symlink_to(out)),
        "access.log is a symlink or not a regular file",
    ),
    "a folder": (
        lambda log, out: (log.unlink(), log.mkdir()),
        "access.log is a symlink or not a regular file",
    ),
}


@pytest.mark.parametrize("case", sorted(ACCESS_LOGS))
def test_an_access_log_that_is_not_a_regular_file_is_refused_unread(
    reference, tmp_path, monkeypatch, case
):
    from conftest_rq6 import FileWatch

    alt = tmp_path / "alt"
    cfg = _skeleton(reference, alt)
    outside = tmp_path / "outside.log"
    outside.write_text('{"action": "fusion-embed-end"}\n')
    log = alt / "private" / "access.log"
    change, match = ACCESS_LOGS[case]
    change(log, outside)
    with FileWatch(monkeypatch) as watch, pytest.raises(SystemExit, match=match):
        make_world.evidence_from(alt, cfg)
    assert str(log) not in watch.paths() and str(outside) not in watch.paths()
    assert str(outside.resolve()) not in watch.paths()


def _drop_last_row_consistently(copy: Path) -> None:
    """The SFace store rebuilt without its last image, with meta.json and R0's
    result.json edited to match: internally consistent, so only the fit's own
    store checks against the training lists can refuse it."""
    import numpy as np
    import pyarrow.parquet as pq

    d = _sface_store(copy)
    index = pq.read_table(d / "index.parquet")
    n = index.num_rows - 1
    pq.write_table(index.slice(0, n), d / "index.parquet")
    np.save(d / "vectors.npy", np.load(d / "vectors.npy")[:n])

    def h(f):
        return hashlib.sha256((d / f).read_bytes()).hexdigest()

    hashes = {"vectors_sha256": h("vectors.npy"), "index_sha256": h("index.parquet")}
    _edit_json(d / "meta.json", lambda m: m.update(rows=n, **hashes))
    _edit_json(
        _sface_attempt(copy) / "result.json",
        lambda r: r["stores"]["sface@scrfd"].update(**hashes),
    )


def _meta(field, value):
    return lambda c: _edit_json(_sface_store(c) / "meta.json", lambda m: m.update({field: value}))


STORE_METADATA = {
    "split": (_meta("split", "val"), "it was not built on the training split"),
    "model_sha256": (_meta("model_sha256", "0" * 64), "its model_sha256 is not the pinned one"),
    "dim": (_meta("dim", 1), "its dimension differs from the recogniser's"),
    "rows (the record)": (_meta("rows", 1), "inconsistent \\(rows differ\\)"),
    "rows (one image dropped, records edited to match)": (
        _drop_last_row_consistently,
        "refusing the training store",
    ),
    "source_lists": (
        lambda c: _edit_json(
            _sface_store(c) / "meta.json",
            lambda m: m["source_lists"].update({next(iter(m["source_lists"])): "0" * 64}),
        ),
        "its source lists are not the pinned training lists",
    ),
}


@pytest.mark.parametrize("field", sorted(STORE_METADATA))
def test_reference_store_metadata_is_checked_before_any_configuration_is_written(tmp_path, field):
    """LOW-2: each field tampered alone in a fresh, otherwise valid reference is
    refused by the fit's own store checks, and the new world gets no config.yaml."""
    ref = tmp_path / "ref"
    make_world.build(ref, **EVIDENCE_WORLD)
    _r0_natively(ref)
    make_world.evidence_from(ref, _cfg(ref))  # the untouched reference is accepted
    change, match = STORE_METADATA[field]
    change(ref)
    out = tmp_path / "w"
    with pytest.raises(SystemExit, match=match):
        make_world.build(out, **EVIDENCE_WORLD, evidence_ref=ref)
    assert not (out / "config.yaml").exists() and not (out / "config.sha256").exists()


# ------------------------------------------------------------- MEDIUM-A: hard links

# "read": the path is one of evidence_from's fingerprinted inputs, opened exactly
# once by _read's os.open(..., O_NOFOLLOW, ...) - the hard-link check on the
# opened descriptor - before any byte is read.
# "lstat": the path is checked by _single_link (gate.json, result.json,
# access.log): lstat only, so it is never opened at all, by anything, once the
# hard link is in place.
HARD_LINKS: dict[str, tuple] = {
    "configuration": (lambda c: c / "config.yaml", "read"),
    "configuration hash record": (lambda c: c / "config.sha256", "read"),
    "store vectors": (lambda c: _sface_store(c) / "vectors.npy", "read"),
    "store index": (lambda c: _sface_store(c) / "index.parquet", "read"),
    "store metadata": (lambda c: _sface_store(c) / "meta.json", "read"),
    "arcface store vectors": (lambda c: _arcface_store(c) / "vectors.npy", "read"),
    "arcface store index": (lambda c: _arcface_store(c) / "index.parquet", "read"),
    "arcface store metadata": (lambda c: _arcface_store(c) / "meta.json", "read"),
    "P1 table": (lambda c: _list_file(c, "P1", "raw"), "read"),
    "P1 table (clean)": (lambda c: _list_file(c, "P1", "clean"), "read"),
    "P1 table (clean-sface)": (lambda c: _list_file(c, "P1", "clean-sface"), "read"),
    "P2 table (raw)": (lambda c: _list_file(c, "P2", "raw"), "read"),
    "P2 table (clean)": (lambda c: _list_file(c, "P2", "clean"), "read"),
    "P2 table (clean-sface)": (lambda c: _list_file(c, "P2", "clean-sface"), "read"),
    "feature table": (lambda c: _feature_file(c), "read"),
    "feature table metadata": (lambda c: _feature_file(c).with_suffix(".json"), "read"),
    "gate record": (lambda c: _sface_attempt(c) / "gate.json", "lstat"),
    "result record": (lambda c: _sface_attempt(c) / "result.json", "lstat"),
    "access.log": (lambda c: c / "private" / "access.log", "lstat"),
}

# One audit hook for the whole test file (a hook, once installed, cannot be
# removed - sys.addaudithook has no counterpart - so a second parametrized case
# must not install a second one). Captures raw (path, mode, flags) for every
# open()/os.open() call while _watch_opens() is active; None otherwise, so a
# hook left over from an earlier, finished test records nothing.
_OPEN_EVENTS: list[tuple] | None = None
_OPEN_HOOK_INSTALLED = False


def _open_audit_hook(event: str, args: tuple) -> None:
    if event == "open" and _OPEN_EVENTS is not None:
        _OPEN_EVENTS.append(args)


@contextlib.contextmanager
def _watch_opens():
    global _OPEN_EVENTS, _OPEN_HOOK_INSTALLED
    if not _OPEN_HOOK_INSTALLED:
        sys.addaudithook(_open_audit_hook)
        _OPEN_HOOK_INSTALLED = True
    _OPEN_EVENTS = events = []
    try:
        yield events
    finally:
        _OPEN_EVENTS = None


def _is_descriptor_check_open(args: tuple) -> bool:
    """True only for the raw os.open(path, O_NOFOLLOW, ...) the hard-link check
    itself makes: mode is None only for os.open (a string for open()/io.open(),
    which also fire the 'open' audit event), and O_NOFOLLOW is the one flag no
    other reader in this path ever passes."""
    _, mode, flags = args
    return mode is None and bool(flags & os.O_NOFOLLOW)


def _make_hard_link(ref: Path, cfg: dict, inside: Path) -> Path:
    """Replaces ``inside`` with a hard link to a same-bytes outside file, after
    confirming the untouched reference (single links throughout) is accepted.
    Returns the outside file's path."""
    files = [p for p in ref.rglob("*") if p.is_file() and not p.is_symlink()]
    assert files and all(p.stat().st_nlink == 1 for p in files)  # ordinary single links...
    make_world.evidence_from(ref, cfg)  # ...are accepted

    outside_dir = ref.parent / "outside"
    outside_dir.mkdir(exist_ok=True)
    outside = outside_dir / f"{inside.parent.name}-{inside.name}"
    outside.write_bytes(inside.read_bytes())
    inside.unlink()
    os.link(outside, inside)
    return outside


@pytest.mark.parametrize("which", sorted(HARD_LINKS))
def test_a_hard_linked_reference_file_is_refused_before_its_bytes_are_read(
    tmp_path, monkeypatch, which
):
    """The file inside the reference becomes a hard link to a file outside it with
    the same bytes, so only the link count can tell. It is refused, nothing reads
    the outside inode's bytes, and the inside path is opened at most once - by the
    hard-link check itself, never by a subsequent reader (pyarrow, numpy, json)."""
    from conftest_rq6 import FileWatch

    ref = tmp_path / "ref"
    make_world.build(ref, **EVIDENCE_WORLD)
    _r0_natively(ref)
    cfg = _cfg(ref)
    make_fn, kind = HARD_LINKS[which]
    inside = make_fn(ref)
    outside = _make_hard_link(ref, cfg, inside)
    target = os.stat(outside)
    read_from_target = []
    real_read = os.read

    def watched_read(fd, n):
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino) == (target.st_dev, target.st_ino):
            read_from_target.append(n)
        return real_read(fd, n)

    monkeypatch.setattr(os, "read", watched_read)
    with (
        FileWatch(monkeypatch) as watch,
        _watch_opens() as opens,
        pytest.raises(SystemExit, match="has more than one link"),
    ):
        make_world.evidence_from(ref, cfg)
    assert read_from_target == []  # the outside inode's bytes are never read
    assert str(outside) not in watch.paths()  # the outside path is never opened either

    inside_opens = [a for a in opens if a[0] == str(inside)]
    if kind == "read":
        # exactly the hard-link check's own open; never a subsequent reader's
        assert len(inside_opens) == 1 and _is_descriptor_check_open(inside_opens[0])
    else:
        # _single_link never opens the file at all - lstat only
        assert inside_opens == []


def test_a_non_chosen_attempts_hard_linked_gate_record_is_refused_before_the_count_check(
    tmp_path, monkeypatch
):
    """A second, appended, gated R0a attempt (as in 'two gated attempts' above)
    whose own gate.json is hard-linked: _reference_attempt scans every attempt's
    gate.json for a hard link before it ever reaches the '2 gated' count refusal,
    so the hard-link check applies to every attempt scanned, not only the one
    that would otherwise be chosen."""
    from conftest_rq6 import FileWatch

    ref = tmp_path / "ref"
    make_world.build(ref, **EVIDENCE_WORLD)
    _r0_natively(ref)
    cfg = _cfg(ref)
    _extra_attempt(ref, gated=True, appended=True)
    inside = ref / "pending" / "R0a-20261122T020000Z" / "gate.json"
    outside = ref.parent / "outside-non-chosen-gate.json"
    outside.write_bytes(inside.read_bytes())
    inside.unlink()
    os.link(outside, inside)
    target = os.stat(outside)
    read_from_target = []
    real_read = os.read

    def watched_read(fd, n):
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino) == (target.st_dev, target.st_ino):
            read_from_target.append(n)
        return real_read(fd, n)

    monkeypatch.setattr(os, "read", watched_read)
    with (
        FileWatch(monkeypatch) as watch,
        _watch_opens() as opens,
        pytest.raises(
            SystemExit, match="gate record of R0a-20261122T020000Z has more than one link"
        ),
    ):
        make_world.evidence_from(ref, cfg)
    assert read_from_target == []
    assert str(outside) not in watch.paths()
    assert [a for a in opens if a[0] == str(inside)] == []  # lstat only, never opened


# ----------------------------------------------------------------------- shell scripts (no Docker)


def _bash(script, *args, **env):
    full = {k: v for k, v in os.environ.items() if not k.startswith(("R0_", "BF_", "LD_"))}
    full.update(env)
    return subprocess.run(
        ["bash", str(OPS / script), *map(str, args)], capture_output=True, text=True, env=full
    )


@pytest.mark.parametrize(
    "script", ["common.sh", "r0-step.sh", "r0-rehearsal-setup.sh", "r0-manifest.sh"]
)
def test_the_scripts_parse(script):
    assert subprocess.run(["bash", "-n", str(OPS / script)]).returncode == 0


@pytest.mark.skipif(
    not (ROOT / ".venv" / "bin" / "python").exists(),
    reason="the runbook scripts run on the host with the repository's .venv",
)
def test_the_step_script_refuses_before_any_docker_call(tmp_path):
    r = _bash("r0-step.sh", "real", "sface")
    assert r.returncode == 1 and "R0_IMAGE_ID" in r.stderr
    image = "sha256:" + "0" * 64
    r = _bash(
        "r0-step.sh", "rehearsal", "sface", R0_IMAGE_ID=image, R0_REHEARSAL_DIR=str(ROOT / "docs")
    )
    assert r.returncode == 1 and "inside the private folder or the repository" in r.stderr

    w = tmp_path / "rehearsal"
    r = _bash(
        "r0-rehearsal-setup.sh",
        "--train",
        "12",
        "--val",
        "8",
        "--test",
        "4",
        "--punches",
        "4",
        R0_REHEARSAL_DIR=str(w),
    )
    assert r.returncode == 0, r.stderr
    assert "NOT owner-approved" in r.stdout  # A119: its manifest is synthetic
    assert (w / "approved-code.sha256").is_file() and (w / "manifest.sha256").is_file()
    store = w / "private" / "embeddings" / "sface__scrfd__train"
    assert store.is_dir() and not any(store.iterdir())
    r = _bash("r0-rehearsal-setup.sh", R0_REHEARSAL_DIR=str(w))
    assert r.returncode == 1 and "already exists" in r.stderr

    (store / "vectors.npy").write_bytes(b"x")
    r = _bash("r0-step.sh", "rehearsal", "sface", R0_IMAGE_ID=image, R0_REHEARSAL_DIR=str(w))
    assert r.returncode == 1 and "not empty" in r.stderr
    (store / "vectors.npy").unlink()
    a = w / "pending" / ATTEMPT
    a.mkdir()
    r = _bash("r0-step.sh", "rehearsal", "sface", R0_IMAGE_ID=image, R0_REHEARSAL_DIR=str(w))
    assert r.returncode == 1 and f"{ATTEMPT} is not verified as appended" in r.stderr

    # A113: a false marker is never enough for the next step
    (a / "access.log").write_text("")
    nonce = r0_records.new_attempt_nonce()
    access_log.record(
        a,
        "fusion-embed-mounts",
        split="train",
        details={"people": 3, "attempt_nonce": nonce, "step": "R0a"},
    )
    for action in ("fusion-embed-start", "fusion-embed-end"):
        access_log.record(a, action, split="train", details={"people": 3})
    (a / "APPENDED").write_text("{}")
    r = _bash("r0-step.sh", "rehearsal", "sface", R0_IMAGE_ID=image, R0_REHEARSAL_DIR=str(w))
    assert r.returncode == 1 and f"{ATTEMPT} is not verified as appended" in r.stderr

    # a genuine append to the rehearsal's own access log passes the loop; the step
    # then stops at the next check (a non-empty store), before any Docker call
    os.replace(a / "APPENDED", w / "false-marker")
    sys.path.insert(0, str(OPS))
    import r0_append

    assert r0_append.main([str(a), str(w / "private" / "access.log")]) == 0
    (store / "vectors.npy").write_bytes(b"x")
    r = _bash("r0-step.sh", "rehearsal", "sface", R0_IMAGE_ID=image, R0_REHEARSAL_DIR=str(w))
    assert r.returncode == 1 and "not empty" in r.stderr and "not verified" not in r.stderr
    assert not list((w / "pending").glob("R0a-2*Z/result.json"))  # no attempt was started
