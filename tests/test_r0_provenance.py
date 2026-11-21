"""A119 (F4, F5): R0 code and image provenance - synthetic files only; no Docker.

The real-mode preflight runs on a temporary copy of ``src/bharatface`` and
``ops/r0`` (the repository itself is never written), with stubs for ``docker``,
``timeout`` and ``pgrep`` first on PATH and ``HOME`` set to an empty temporary
folder, so no real private path can be reached and no container can start. The
check that a step reached the first private-path check ("the attempt folder ...
is missing") proves every preflight check ran before it.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_r0_recovery import _step, _step_world, needs_venv

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops" / "r0"
REAL_TIMEOUT = shutil.which("timeout")
APPROVED = "sha256:" + "a" * 64
OTHER = "sha256:" + "b" * 64
PRIVATE_CHECK = "is missing or a symlink (see PHASE_09 §14.10 Preparation)"


def _covered(repo: Path) -> list[str]:
    """What the manifest must list: every regular file under src/bharatface and
    ops/r0 except bytecode caches and the manifest itself (independent of common.sh)."""
    out = []
    for top in (repo / "src" / "bharatface", repo / "ops" / "r0"):
        for p in top.rglob("*"):
            rel = p.relative_to(repo)
            if "__pycache__" in rel.parts or p.suffix == ".pyc" or not p.is_file():
                continue
            if rel.as_posix() != "ops/r0/approved-code.sha256":
                out.append(rel.as_posix())
    return sorted(out, key=lambda s: s.encode())


def _manifest_files(repo: Path) -> list[str]:
    r = subprocess.run(
        ["bash", "-c", f'source "{repo}/ops/r0/common.sh"; manifest_files "$1"', "_", str(repo)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def container_imports(specs: list[str], repo: Path, view: Path) -> subprocess.CompletedProcess:
    """F-1: the container's import path, rebuilt from a run's ``--mount`` specs.

    A synthetic host tree (``src/bharatface`` plus a stray ``src/json.py``) stands in
    for the repository; every mount whose destination is ``/src`` or under it is
    reproduced as a symlink in ``view``, as Docker would bind it. Then the
    container's interpreter flags (``python -P``, ``PYTHONPATH=/src``; ``-S`` keeps
    the host's editable install out) import ``json`` and ``bharatface``; stdout is
    their two files. The stray file raises if it is imported."""
    host = view / "host"
    (host / "src" / "bharatface").mkdir(parents=True)
    (host / "src" / "bharatface" / "__init__.py").write_text("")
    (host / "src" / "json.py").write_text("raise SystemExit('stray json.py imported')\n")
    root = view / "container"
    root.mkdir()
    for spec in specs:
        fields = dict(f.split("=", 1) for f in spec.split(",") if "=" in f)
        dst = fields["dst"]
        if dst == "/src" or dst.startswith("/src/"):
            target = root / dst.lstrip("/")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(host / Path(fields["src"]).relative_to(repo))
    code = "import json, bharatface; print(json.__file__); print(bharatface.__file__)"
    return subprocess.run(
        [sys.executable, "-P", "-S", "-c", code],
        env={"PYTHONPATH": str(root / "src"), "PATH": "/usr/bin:/bin"},
        cwd=view,
        capture_output=True,
        text=True,
    )


def test_the_container_view_would_catch_a_whole_src_mount(tmp_path):
    """The negative control for the F-1 tests: the old mount (all of src at /src)
    imports the stray file."""
    seen = container_imports([f"type=bind,src={ROOT}/src,dst=/src,readonly"], ROOT, tmp_path)
    assert seen.returncode != 0 and "stray json.py imported" in seen.stderr


def test_the_shared_code_mount_is_the_package_alone():
    r = subprocess.run(
        ["bash", "-c", f'source "{OPS}/common.sh"; printf "%s\\n" "${{CODE[@]}}"'],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [
        "--mount",
        f"type=bind,src={ROOT}/src/bharatface,dst=/src/bharatface,readonly",
        "-e",
        "PYTHONPATH=/src",
        "-e",
        "PYTHONPYCACHEPREFIX=/tmp/pycache",
    ]


# ======================================================================= completeness


def test_the_manifest_lists_every_covered_file_and_nothing_else():
    assert _manifest_files(ROOT) == _covered(ROOT)


def test_every_module_r0_and_its_host_tools_load_is_covered():
    """F4 completeness: whatever the container's entry point and every host tool
    import from bharatface or ops/r0 must be in the manifest. A file that is
    loaded but not listed fails here."""
    sys.path.insert(0, str(OPS))
    import importlib

    for name in (
        "bharatface.cli",
        "bharatface.fusion.embed",
        "bharatface.studies.plan_rq6",
        "bharatface.privacy.r0_records",
        "bharatface.privacy.access_log",
        "r0_expect",
        "r0_gate",
        "r0_mounts",
        "r0_abort",
        "r0_append",
        "r0_pair",
        "cli_rehearsal",
        "make_world",
        "r1_bind",
    ):
        importlib.import_module(name)
    listed = set(_manifest_files(ROOT))
    loaded = set()
    for module in list(sys.modules.values()):
        f = getattr(module, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        for top in (ROOT / "src" / "bharatface", OPS):
            if p.is_relative_to(top):
                loaded.add(p.relative_to(ROOT).as_posix())
    assert loaded, "nothing was loaded from the covered trees"
    assert loaded <= listed, sorted(loaded - listed)
    import r0_expect as x

    assert {x.module_path(m) for m in x.MODULES} <= listed  # the six recorded modules
    for shell in (
        "common.sh",
        "r0-step.sh",
        "r0-rehearsal-setup.sh",
        "r0-manifest.sh",
        "r1-step.sh",
    ):
        assert f"ops/r0/{shell}" in listed
    assert "src/bharatface/studies/plan_rq6_train.yaml" in listed
    assert "src/bharatface/vision/models.yaml" in listed


# ======================================================================= real-mode preflight


def _stubs(tmp_path: Path, image: str, bound: tuple[int, int] = (5, 20)) -> Path:
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (stubs / "docker").write_text(
        "#!/bin/sh\n"
        f"echo \"$*\" >> '{tmp_path / 'docker-calls'}'\n"
        'if [ "$1" = --context ]; then shift 2; fi\n'
        f'case "$1" in\n  image)\n{image}\n  ;;\n  *) exit 97 ;;\nesac\n'
    )
    (stubs / "timeout").write_text(
        f'#!/bin/sh\nshift 3\nexec "{REAL_TIMEOUT}" -k {bound[0]} {bound[1]} "$@"\n'
    )
    (stubs / "pgrep").write_text("#!/bin/sh\nexit 1\n")
    for f in stubs.iterdir():
        f.chmod(0o700)
    return stubs


def _copy_repo(tmp_path: Path, approved: str = APPROVED) -> tuple[Path, str]:
    """A copy of the covered trees with APPROVED_IMAGE_ID set, and its manifest
    written by the owner's own tool. Returns (repo, anchor)."""
    repo = tmp_path / "repo"
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "approved-code.sha256")
    shutil.copytree(ROOT / "src" / "bharatface", repo / "src" / "bharatface", ignore=ignore)
    shutil.copytree(OPS, repo / "ops" / "r0", ignore=ignore)
    common = repo / "ops" / "r0" / "common.sh"
    # whatever the repository holds - empty now, the owner's approved ID later
    text, n = re.subn(
        r'^APPROVED_IMAGE_ID="[^"\n]*"$',
        f'APPROVED_IMAGE_ID="{approved}"',
        common.read_text(),
        flags=re.MULTILINE,
    )
    assert n == 1
    common.write_text(text)
    r = subprocess.run(
        ["bash", str(repo / "ops" / "r0" / "r0-manifest.sh")], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    manifest = repo / "ops" / "r0" / "approved-code.sha256"
    anchor = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert anchor in r.stdout and "private notes" in r.stdout
    assert manifest.read_text().count("\n") == len(_covered(repo))
    again = subprocess.run(
        ["bash", str(repo / "ops" / "r0" / "r0-manifest.sh")], capture_output=True, text=True
    )
    assert again.returncode == 1 and "already exists" in again.stderr  # never overwritten
    return repo, anchor


def _real(tmp_path: Path, repo: Path, image: str = 'echo "$5"', bound=(5, 20), **env):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    stubs = _stubs(tmp_path, image, bound) if not (tmp_path / "bin").exists() else tmp_path / "bin"
    full = {
        "PATH": f"{stubs}:/usr/bin:/bin",
        "HOME": str(home),
        "LANG": "C.UTF-8",
        **env,
    }
    r = subprocess.run(
        ["bash", str(repo / "ops" / "r0" / "r0-step.sh"), "real", "sface"],
        capture_output=True,
        text=True,
        env=full,
        timeout=120,
    )
    calls = tmp_path / "docker-calls"
    lines = calls.read_text().splitlines() if calls.exists() else []
    assert all(c.startswith("--context rootless image inspect ") for c in lines), lines  # no run/ps
    assert not (home / "bharatface-private").exists()  # nothing was created there
    return r, lines


def test_the_approved_image_line_has_one_shape_before_and_after_approval():
    """Empty until the owner approves, then a full image ID - one line either way,
    so the step script and these tests keep working after approval."""
    lines = re.findall(r"^APPROVED_IMAGE_ID=.*$", (OPS / "common.sh").read_text(), re.MULTILINE)
    assert len(lines) == 1
    assert re.fullmatch(r'APPROVED_IMAGE_ID="(sha256:[0-9a-f]{64})?"', lines[0])


@pytest.fixture
def repo(tmp_path):
    return _copy_repo(tmp_path)


def test_a_fully_approved_real_preflight_reaches_the_first_private_check(tmp_path, repo):
    repo, anchor = repo
    r, calls = _real(tmp_path, repo, R0_IMAGE_ID=APPROVED, R0_APPROVED_MANIFEST=anchor)
    assert r.returncode == 1 and PRIVATE_CHECK in r.stderr, r.stderr
    assert calls == [f"--context rootless image inspect --format {{{{.Id}}}} {APPROVED}"]
    assert "REHEARSAL" not in r.stderr


@pytest.mark.parametrize(
    "image, bound",
    [
        (f'echo "{OTHER}"', (5, 20)),  # another image
        ('echo "$5"; echo "$5"', (5, 20)),  # two lines
        ("echo not-an-id", (5, 20)),  # malformed
        ("echo", (5, 20)),  # empty
        ("exit 1", (5, 20)),  # inspection failed (missing image)
        ("exec sleep 600", (1, 2)),  # inspection hangs: bounded, then fails
    ],
    ids=["other", "two-lines", "malformed", "empty", "fails", "hangs"],
)
def test_the_real_image_must_inspect_as_exactly_the_approved_id(tmp_path, repo, image, bound):
    repo, anchor = repo
    r, calls = _real(
        tmp_path, repo, image, bound, R0_IMAGE_ID=APPROVED, R0_APPROVED_MANIFEST=anchor
    )
    assert r.returncode == 1 and "nothing was started (A119)" in r.stderr, r.stderr
    assert PRIVATE_CHECK not in r.stderr and len(calls) == 1


@pytest.mark.parametrize(
    "env, match",
    [
        ({"DOCKER_HOST": "unix:///elsewhere.sock"}, "DOCKER_HOST is set"),
        ({"DOCKER_HOST": ""}, "DOCKER_HOST is set"),  # set, even empty
        ({"R0_IMAGE_ID": OTHER}, "R0_IMAGE_ID is not the approved image ID"),
    ],
)
def test_real_execution_refuses_before_inspecting_anything(tmp_path, repo, env, match):
    repo, anchor = repo
    r, calls = _real(
        tmp_path, repo, **{"R0_IMAGE_ID": APPROVED, "R0_APPROVED_MANIFEST": anchor, **env}
    )
    assert r.returncode == 1 and match in r.stderr, r.stderr
    assert calls == [] and PRIVATE_CHECK not in r.stderr


def test_an_unset_approved_image_refuses(tmp_path):
    repo, anchor = _copy_repo(tmp_path, approved="")
    r, calls = _real(tmp_path, repo, R0_IMAGE_ID=APPROVED, R0_APPROVED_MANIFEST=anchor)
    assert r.returncode == 1 and "no approved image ID is recorded" in r.stderr
    assert calls == []


def _append(path: Path, text: str = "\n# changed\n") -> None:
    path.write_text(path.read_text() + text)


TAMPER = {
    "runner": lambda r: _append(r / "ops/r0/r0-step.sh"),
    "shell-helpers": lambda r: _append(r / "ops/r0/common.sh"),
    "expectations": lambda r: _append(r / "ops/r0/r0_expect.py"),
    "gate": lambda r: _append(r / "ops/r0/r0_gate.py"),
    "append-tool": lambda r: _append(r / "ops/r0/r0_append.py"),
    "recorded-module": lambda r: _append(r / "src/bharatface/fusion/embed.py"),
    "other-module": lambda r: _append(r / "src/bharatface/cli.py"),
    "configuration": lambda r: _append(r / "src/bharatface/vision/models.yaml", "\n"),
}


@pytest.mark.parametrize("change", list(TAMPER))
def test_any_change_to_a_covered_file_refuses_before_docker(tmp_path, repo, change):
    repo, anchor = repo
    TAMPER[change](repo)
    r, calls = _real(tmp_path, repo, R0_IMAGE_ID=APPROVED, R0_APPROVED_MANIFEST=anchor)
    assert r.returncode == 1 and "differs from the approved manifest" in r.stderr, r.stderr
    assert calls == []


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda r: (r / "src/bharatface/fusion/extra.py").write_text(""), "added to or removed"),
        (lambda r: (r / "ops/r0/extra.sh").write_text(""), "added to or removed"),
        (lambda r: (r / "src/bharatface/fusion/thinning.py").unlink(), "added to or removed"),
        (
            # a package of the same name would shadow fusion/embed.py on import
            lambda r: (
                (r / "src/bharatface/fusion/embed").mkdir()
                or (r / "src/bharatface/fusion/embed/__init__.py").write_text("")
            ),
            "added to or removed",
        ),
        (
            lambda r: (r / "src/bharatface/link.py").symlink_to(r / "src/bharatface/cli.py"),
            "non-regular file",
        ),
    ],
    ids=["new-module", "new-ops-file", "removed", "shadowing-package", "symlink"],
)
def test_added_removed_or_linked_files_refuse_before_docker(tmp_path, repo, change, match):
    repo, anchor = repo
    change(repo)
    r, calls = _real(tmp_path, repo, R0_IMAGE_ID=APPROVED, R0_APPROVED_MANIFEST=anchor)
    assert r.returncode == 1 and match in r.stderr, r.stderr
    assert calls == []


def test_bytecode_caches_are_not_covered_and_do_not_refuse(tmp_path, repo):
    """The container reads bytecode only from its own empty /tmp (PYTHONPYCACHEPREFIX),
    so a cache file in src never runs and is not part of the approval."""
    repo, anchor = repo
    cache = repo / "src" / "bharatface" / "__pycache__"
    cache.mkdir()
    (cache / "cli.cpython-312.pyc").write_bytes(b"not run")
    r, _ = _real(tmp_path, repo, R0_IMAGE_ID=APPROVED, R0_APPROVED_MANIFEST=anchor)
    assert PRIVATE_CHECK in r.stderr, r.stderr


@pytest.mark.parametrize(
    "anchor, match",
    [
        (None, "set R0_APPROVED_MANIFEST"),  # missing
        ("0" * 64, "does not match the approved hash"),  # not this manifest
        ("not-hex", "set R0_APPROVED_MANIFEST"),
    ],
)
def test_the_owner_anchor_is_required(tmp_path, repo, anchor, match):
    repo, _ = repo
    env = {"R0_IMAGE_ID": APPROVED}
    if anchor is not None:
        env["R0_APPROVED_MANIFEST"] = anchor
    r, calls = _real(tmp_path, repo, **env)
    assert r.returncode == 1 and match in r.stderr and calls == []


def test_editing_the_manifest_to_match_a_change_needs_a_new_anchor(tmp_path, repo):
    """Changing a file AND rewriting the manifest to match is refused under the
    owner's anchor: only a new owner-held anchor (a new approval) accepts it."""
    repo, anchor = repo
    _append(repo / "ops/r0/r0_gate.py")
    manifest = repo / "ops/r0/approved-code.sha256"
    manifest.unlink()
    r = subprocess.run(
        ["bash", str(repo / "ops/r0/r0-manifest.sh")], capture_output=True, text=True
    )
    assert r.returncode == 0
    r, calls = _real(tmp_path, repo, R0_IMAGE_ID=APPROVED, R0_APPROVED_MANIFEST=anchor)
    assert r.returncode == 1 and "does not match the approved hash" in r.stderr and calls == []


def test_the_real_repository_refuses_without_an_owner_anchor(tmp_path):
    """The repository as committed: no anchor is given, so the real step stops at
    the manifest check, before Docker and before any private path."""
    _stubs(tmp_path, 'echo "$5"')
    r, calls = _real(tmp_path, ROOT, R0_IMAGE_ID=APPROVED)
    assert r.returncode == 1 and "R0_APPROVED_MANIFEST" in r.stderr and calls == []


# ======================================================================= rehearsal separation


@needs_venv
def test_a_rehearsal_never_uses_or_claims_the_owner_approval(tmp_path):
    """A rehearsal ignores R0_APPROVED_MANIFEST and the approved image ID, checks
    its own synthetic manifest, and says it approves nothing."""
    w, env, called = _step_world(tmp_path, "exit 99")
    env = {**env, "R0_APPROVED_MANIFEST": "0" * 64}  # a wrong owner anchor is not read
    r = _step(env)
    assert "R0a failed (exit 99)" in r.stderr, r.stderr  # it ran: the anchor was ignored
    assert "REHEARSAL: synthetic world; code and image are NOT owner-approved" in r.stderr
    assert len(list((w / "pending").glob("R0a-*"))) == 1  # its attempt lives in the rehearsal only


@needs_venv
def test_a_rehearsal_refuses_code_that_differs_from_its_own_manifest(tmp_path):
    w, env, called = _step_world(tmp_path, "exit 0")
    manifest = w / "approved-code.sha256"
    manifest.write_text(
        manifest.read_text().replace("  ops/r0/r0_gate.py", "  ops/r0/r0_pair.py", 1)
    )
    r = _step(env)
    assert r.returncode == 1 and "does not match the approved hash" in r.stderr
    assert not called.exists() and not list((w / "pending").iterdir())
