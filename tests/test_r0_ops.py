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
            world["anchor"],
        ],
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


# ----------------------------------------------------------------------- shell scripts (no Docker)


def _bash(script, *args, **env):
    full = {k: v for k, v in os.environ.items() if not k.startswith(("R0_", "BF_"))}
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
