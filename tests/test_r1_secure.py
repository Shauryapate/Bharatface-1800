"""A135: the standard-library-only binding check, its runtime guard, the hidden
prompts, P2 mode and the bytecode rules of the code manifest.

Synthetic files only; no Docker (stubs), no private data. Hash values used here
are of synthetic files and are never printed by the code under test - the tests
check exactly that.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from importlib import _bootstrap_external as bx
from pathlib import Path

import pytest
import yaml
from test_r0_provenance import _copy_repo
from test_r1_step import (
    CFG,
    CONFIG,
    CONFIG_SHA,
    OPS,
    PROMPT,
    ROOT,
    _anchors,
    _private,
    _r1,
    _stubs,
    _typed,
    needs_venv,
)

# isort: split
import r1_bind  # ops/r0 is on sys.path once test_r1_step is imported

PYSYS = [
    "/usr/bin/python3.12",
    "-I",
    "-S",
    "-B",
    "-X",
    "pycache_prefix=/proc/bf-no-pycache",
    "--check-hash-based-pycs",
    "always",
]
needs_system_python = pytest.mark.skipif(
    not Path("/usr/bin/python3.12").exists(), reason="the binding check uses the system Python 3.12"
)
SUCCESS = '{"bound": ["R0a", "R0b"], "check": "passed"}'


@pytest.fixture
def repo(tmp_path):
    """As test_r1_step's: a copy of the covered trees with its own manifest."""
    repo, anchor = _copy_repo(tmp_path)
    (repo / ".venv").symlink_to(ROOT / ".venv")  # the host tools' interpreter
    return repo, anchor


def _hashes_in(text: str, values) -> list[str]:
    return [v for v in values if v in text]


def _only_image_inspect(calls) -> bool:
    """No container was listed, inspected, created or started: the only Docker
    call allowed before the binding check is A119's read-only image inspection."""
    return all(c.split()[2:4] == ["image", "inspect"] for c in calls)


# ======================================================================= pinned values


def test_the_pinned_values_are_the_approved_configurations():
    assert CFG["version"] == r1_bind.CONFIG_VERSION
    assert CFG["train_split"] == r1_bind.TRAIN_SPLIT
    assert [p for _, p in r1_bind.STEPS] == CFG["pipelines"]
    assert {p: CFG["stores"][p]["directory"] for p in CFG["pipelines"]} == r1_bind.STORE_DIRS
    assert {n: e["directory"] for n, e in CFG["lists"].items()} == r1_bind.LIST_DIRS
    r1_bind.check_config(CONFIG, CONFIG_SHA)


def test_the_pair_fields_are_the_fits_own():
    from bharatface.studies.fusion import SHARED_STORE_FIELDS

    assert r1_bind.SHARED_STORE_FIELDS == SHARED_STORE_FIELDS


def test_r1_bind_and_its_runtime_import_only_the_standard_library():
    for f in ("r1_bind.py", "r0_runtime.py"):
        text = (OPS / f).read_text()
        tops = set(re.findall(r"(?m)^(?:from|import) ([A-Za-z_][\w]*)", text))
        tops |= set(re.findall(r"(?m)^ +(?:from|import) ([A-Za-z_][\w]*)", text))
        allowed = {
            "__future__",
            "hashlib",
            "json",
            "os",
            "re",
            "sys",
            "pathlib",
            "_imp",
            "stat",
            "functools",
            "importlib",
            "warnings",
            "bharatface",
        }
        assert tops <= allowed, (f, tops - allowed)


@pytest.mark.parametrize(
    "edit, match",
    [
        (lambda t: t.replace("version: rq6-train/v1", "version: rq6-train/v2"), "another version"),
        (lambda t: t.replace("train_split: train", "train_split: val"), "another version"),
        (lambda t: t.replace("directory: train-clean\n", "directory: val-clean\n"), "folders"),
    ],
)
def test_a_configuration_with_other_values_refuses_even_with_its_own_hash(tmp_path, edit, match):
    config = tmp_path / "config.yaml"
    config.write_text(edit(CONFIG.read_text()))
    with pytest.raises(SystemExit, match=match):
        r1_bind.check_config(config, hashlib.sha256(config.read_bytes()).hexdigest())


def test_a_rehearsal_style_configuration_passes_the_consistency_check(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_bytes(yaml.safe_dump(CFG, sort_keys=False).encode())
    r1_bind.check_config(config, hashlib.sha256(config.read_bytes()).hexdigest())


# ======================================================================= standard input

GOOD = (
    "a" * 64 + "\n" + ":".join(["b" * 64, "c" * 64]) + "," + ":".join(["d" * 64, "e" * 64]) + "\n"
).encode()


def _pipe(data: bytes) -> int:
    r, w = os.pipe()
    os.write(w, data)
    os.close(w)
    return r


def test_the_input_is_exactly_two_lines():
    anchor, stores = r1_bind.read_input(_pipe(GOOD))
    assert anchor == "a" * 64 and stores == [("b" * 64, "c" * 64), ("d" * 64, "e" * 64)]


@pytest.mark.parametrize(
    "data",
    [
        b"",
        GOOD[:-1],  # no final newline
        GOOD + b"x",  # trailing byte
        GOOD + GOOD,  # a second copy
        GOOD.replace(b"b", b"B"),  # upper case
        GOOD.replace(b",", b";"),
        b"a" * 64 + b"\n",  # the anchor alone
        GOOD.replace(b"a" * 64, b"a" * 63),
    ],
)
def test_malformed_input_refuses(data):
    with pytest.raises(SystemExit, match="not in the expected form"):
        r1_bind.read_input(_pipe(data))


def test_input_from_a_terminal_refuses():
    import pty

    master, slave = pty.openpty()
    try:
        with pytest.raises(SystemExit, match="never from a terminal"):
            r1_bind.read_input(slave)
    finally:
        os.close(master)
        os.close(slave)


# ======================================================================= r0_runtime

DRIVER = """import sys
from pathlib import Path
import importlib.util
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
@PRE@
spec = importlib.util.spec_from_file_location("r0_runtime", HERE / "r0_runtime.py")
rt = importlib.util.module_from_spec(spec)
sys.modules["r0_runtime"] = rt
spec.loader.exec_module(rt)
rt.check_startup()
anchor = sys.stdin.readline().strip()
rt.install(REPO, REPO / "ops" / "r0" / "manifest.sha256", anchor, [REPO / "src"])
try:
    mod = __import__(sys.argv[1], fromlist=["VALUE"])
    print(getattr(mod, "VALUE", "imported"))
except ModuleNotFoundError:
    print("ModuleNotFoundError")
except ImportError:
    print("ImportError")
"""

PACKAGE = {
    "src/pkgx/__init__.py": 'VALUE = "init"\n',
    "src/pkgx/helper.py": 'H = "ok-"\n',
    "src/pkgx/mod.py": "from . import helper\nfrom .sub import leaf\nVALUE = helper.H + leaf.L\n",
    "src/pkgx/sub/__init__.py": "",
    "src/pkgx/sub/leaf.py": 'L = "relative"\n',
    "src/nsx/mod.py": 'VALUE = "namespace"\n',  # no __init__.py: a namespace package
}


def _world(tmp_path: Path, pre: str = "") -> tuple[Path, str]:
    repo = tmp_path / "w"
    (repo / "ops" / "r0").mkdir(parents=True)
    shutil.copy(OPS / "r0_runtime.py", repo / "ops" / "r0" / "r0_runtime.py")
    (repo / "ops" / "r0" / "driver.py").write_text(DRIVER.replace("@PRE@", pre))
    for rel, text in PACKAGE.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    files = sorted(
        p.relative_to(repo).as_posix() for p in repo.rglob("*") if p.is_file() and p.suffix == ".py"
    )
    manifest = "".join(
        f"{hashlib.sha256((repo / f).read_bytes()).hexdigest()}  {f}\n" for f in files
    )
    (repo / "ops" / "r0" / "manifest.sha256").write_text(manifest)
    return repo, hashlib.sha256(manifest.encode()).hexdigest()


def _drive(repo: Path, anchor: str, name: str, flags=None):
    return subprocess.run(
        [*(flags or PYSYS), str(repo / "ops" / "r0" / "driver.py"), name],
        input=anchor + "\n",
        capture_output=True,
        text=True,
        cwd="/",
        env={"LC_ALL": "C"},
        timeout=60,
    )


@needs_system_python
def test_verified_imports_keep_packages_and_relative_imports_working(tmp_path):
    repo, anchor = _world(tmp_path)
    r = _drive(repo, anchor, "pkgx.mod")
    assert (r.returncode, r.stdout, r.stderr) == (0, "ok-relative\n", "")
    r = _drive(repo, anchor, "json")  # the standard library still imports
    assert (r.returncode, r.stdout) == (0, "imported\n")


@needs_system_python
@pytest.mark.parametrize(
    "change, name, expected",
    [
        (
            lambda w: (w / "src/pkgx/helper.py").write_text('H = "changed-"\n'),
            "pkgx.mod",
            "ImportError",
        ),
        (
            lambda w: (w / "src/pkgx/extra.py").write_text('VALUE = "x"\n'),
            "pkgx.extra",
            "ImportError",
        ),
        (
            lambda w: (w / "src/pkgx/bare.pyc").write_bytes(
                bytes(
                    bx._code_to_timestamp_pyc(compile('VALUE = "planted"', "bare.py", "exec"), 0, 0)
                )
            ),
            "pkgx.bare",
            "ModuleNotFoundError",
        ),
        (lambda w: None, "nsx.mod", "ModuleNotFoundError"),  # namespace packages refused
        (lambda w: None, "yaml", "ModuleNotFoundError"),  # no third-party code
    ],
    ids=["changed-source", "unlisted-module", "bare-pyc", "namespace-package", "third-party"],
)
def test_unapproved_code_is_never_imported(tmp_path, change, name, expected):
    repo, anchor = _world(tmp_path)
    change(repo)
    r = _drive(repo, anchor, name)
    assert (r.returncode, r.stdout, r.stderr) == (0, expected + "\n", "")


@needs_system_python
def test_a_planted_cache_file_is_never_read(tmp_path):
    """The bytecode prefix alone ensures this (the cache path is never opened); the
    verified loader itself is tested by the changed-source case above."""
    repo, anchor = _world(tmp_path)
    src = repo / "src" / "pkgx" / "helper.py"
    st = src.stat()
    cache = repo / "src" / "pkgx" / "__pycache__" / "helper.cpython-312.pyc"
    cache.parent.mkdir()
    code = compile('H = "planted-"', str(src), "exec")
    cache.write_bytes(bytes(bx._code_to_timestamp_pyc(code, int(st.st_mtime), st.st_size)))
    r = _drive(repo, anchor, "pkgx.mod")
    assert r.stdout == "ok-relative\n", r.stderr


@needs_system_python
def test_a_wrong_manifest_anchor_or_a_drifted_entry_point_refuses(tmp_path):
    repo, anchor = _world(tmp_path)
    r = _drive(repo, "0" * 64, "pkgx.mod")
    assert (
        r.returncode == 1
        and r.stderr == "STOP: the code manifest does not match the approved hash (A119)\n"
    )
    (repo / "ops" / "r0" / "driver.py").write_text(DRIVER.replace("@PRE@", "# drifted"))
    r = _drive(repo, anchor, "pkgx.mod")
    assert r.returncode == 1 and "own code differs from the approved manifest" in r.stderr


@needs_system_python
@pytest.mark.parametrize(
    "drop, match",
    [
        ("-S", "-I -S -B"),
        ("-B", "-I -S -B"),
        ("-I", "-I -S -B"),
        ("pycache", "empty bytecode prefix"),
        ("hash", "--check-hash-based-pycs always"),
        ("+-v", "without -v, -O, -i or -X dev"),
        ("+-O", "without -v, -O, -i or -X dev"),
        ("+-Ximporttime", "exactly the step's interpreter options"),
        ("+-Wdefault", "exactly the step's interpreter options"),
    ],
)
def test_the_interpreter_must_start_exactly_as_the_step_starts_it(tmp_path, drop, match):
    repo, anchor = _world(tmp_path)
    flags = list(PYSYS)
    if drop.startswith("+"):
        extra = {"+-Ximporttime": ["-X", "importtime"], "+-Wdefault": ["-W", "default"]}
        flags += extra.get(drop, [drop[1:]])
    elif drop == "pycache":
        flags[flags.index("-X") : flags.index("-X") + 2] = []
    elif drop == "hash":
        flags = flags[: flags.index("--check-hash-based-pycs")]
    else:
        flags.remove(drop)
    r = _drive(repo, anchor, "pkgx.mod", flags)
    assert r.returncode == 1 and match in r.stderr, r.stderr


@needs_system_python
def test_project_code_loaded_before_the_checks_refuses(tmp_path):
    repo, anchor = _world(tmp_path, pre='sys.path.insert(0, str(REPO / "src")); import pkgx')
    r = _drive(repo, anchor, "pkgx.mod")
    assert r.returncode == 1 and "outside the standard library was loaded" in r.stderr


# ======================================================================= manifest: bytecode


def _tree(repo: Path) -> str:
    r = subprocess.run(
        ["bash", "-c", f'source "{repo}/ops/r0/common.sh"; tree_problems "{repo}"'],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.mark.parametrize(
    "plant, flagged",
    [
        (lambda r: (r / "ops/r0/yaml.pyc").write_bytes(b"x"), True),  # sourceless shadow
        (lambda r: (r / "src/bharatface/new.pyc").write_bytes(b"x"), True),
        (lambda r: _cache(r, "gone.cpython-312.pyc"), True),  # cache of no source
        (lambda r: _cache(r, "cli.cpython-311.pyc"), True),  # another interpreter's
        (lambda r: _cache(r, "notes.txt"), True),
        (lambda r: (_cache(r, None) / "sub").mkdir(), True),
        (lambda r: (r / "ops/r0/__pycache__").write_text("a file"), True),
        (lambda r: _cache(r, "cli.cpython-312.pyc"), False),  # an ordinary cache
        (lambda r: _cache(r, "cli.cpython-312.opt-1.pyc"), False),
    ],
)
def test_importable_stray_bytecode_is_a_tree_problem(tmp_path, plant, flagged):
    repo, _ = _copy_repo(tmp_path)
    assert _tree(repo) == ""
    plant(repo)
    assert bool(_tree(repo)) == flagged


def _cache(repo: Path, name):
    d = repo / "src" / "bharatface" / "__pycache__"
    d.mkdir(exist_ok=True)
    if name:
        (d / name).write_bytes(b"x")
    return d


def test_the_real_tree_has_no_stray_bytecode():
    assert _tree(ROOT) == ""


# ======================================================================= r1_bind output


def _remanifest(repo: Path) -> str:
    (repo / "ops" / "r0" / "approved-code.sha256").unlink()
    r = subprocess.run(
        ["bash", str(repo / "ops" / "r0" / "r0-manifest.sh")], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    return hashlib.sha256((repo / "ops" / "r0" / "approved-code.sha256").read_bytes()).hexdigest()


def _bind_direct(repo, anchor, private, mode, typed=None):
    stores = typed or _anchors(private)
    data = anchor + "\n" + ",".join(":".join(p) for p in stores) + "\n"
    return subprocess.run(
        [
            *PYSYS,
            str(repo / "ops" / "r0" / "r1_bind.py"),
            mode,
            str(private),
            str(private / "r0-pending"),
            str(CONFIG),
            CONFIG_SHA,
            "R0a-20261121T090000Z",
            "R0b-20261121T100000Z",
            str(repo / "ops" / "r0" / "approved-code.sha256"),
        ],
        input=data,
        capture_output=True,
        text=True,
        cwd="/",
        env={"LC_ALL": "C"},
        timeout=60,
    )


@needs_system_python
def test_p2_mode_prints_nothing_but_the_result_line(tmp_path):
    repo, anchor = _copy_repo(tmp_path)
    private = _private(tmp_path / "home")
    secrets = [h for pair in _anchors(private) for h in pair] + [anchor]
    r = _bind_direct(repo, anchor, private, "p2")
    assert (r.returncode, r.stdout, r.stderr) == (0, "", SUCCESS + "\n")
    r1 = _bind_direct(repo, anchor, private, "r1")
    assert (
        r1.returncode == 0 and r1.stderr == SUCCESS + "\n" and r1.stdout.endswith("END 10\n")
    )  # 2 stores, 6 list tables, 2 feature files
    assert not _hashes_in(r.stdout + r.stderr + r1.stdout + r1.stderr, secrets)


@needs_system_python
@pytest.mark.parametrize("what", ["wrong-hash", "unreadable-store", "pair"])
def test_every_failure_is_one_fixed_line_without_values_or_paths(tmp_path, what):
    repo, anchor = _copy_repo(tmp_path)
    private = _private(tmp_path / "home")
    secrets = [h for pair in _anchors(private) for h in pair] + [anchor]
    typed = _anchors(private)  # computed before any file is made unreadable
    if what == "wrong-hash":
        sa, sb = _anchors(private)
        typed = [sb, sb]
    elif what == "unreadable-store":
        (private / "embeddings" / "sface__scrfd__train" / "vectors.npy").chmod(0)
    else:
        meta = private / "embeddings" / "arcface_r50__scrfd__train" / "meta.json"
        m = json.loads(meta.read_text())
        m["split"] = "other"
        meta.write_text(json.dumps(m))
    try:
        r = _bind_direct(repo, anchor, private, "p2", typed)
    finally:
        (private / "embeddings" / "sface__scrfd__train" / "vectors.npy").chmod(0o600)
    assert r.returncode == 1 and r.stdout == ""
    assert len(r.stderr.splitlines()) == 1 and r.stderr.startswith("STOP: "), r.stderr
    assert str(tmp_path) not in r.stderr and "Traceback" not in r.stderr
    assert not _hashes_in(r.stderr, secrets)


# ======================================================================= r1-step: P2 and prompts


@needs_venv
@needs_system_python
def test_p2_binds_without_any_container_operation(tmp_path, repo):
    repo, anchor = repo
    home = tmp_path / "home"
    home.mkdir()
    private = _private(home)
    (private / "fusion").rmdir()  # P2 runs before fusion/ exists
    r, calls, _, tty = _r1(tmp_path, repo, anchor, mode=("real", "bind"), keep_tty=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout == ""
    assert SUCCESS in r.stderr and "No container was listed, created or started" in r.stderr
    assert calls and _only_image_inspect(calls)  # A119 F5: the one read-only inspection
    assert not (private / "fusion").exists()
    secrets = _typed(_anchors(private)) + [anchor]
    assert not _hashes_in(r.stdout + r.stderr + tty.screen.decode(errors="replace"), secrets)
    assert tty.screen.count(PROMPT) == 4 and tty.echo_on()


@needs_venv
def test_p2_refuses_once_fusion_exists(tmp_path, repo):
    repo, anchor = repo
    r, calls, _ = _r1(tmp_path, repo, anchor, mode=("real", "bind"))
    assert r.returncode == 1 and "fusion/ already exists" in r.stderr
    assert _only_image_inspect(calls)


def _after_prompt(n: int, data: bytes | None = None, sig=None, close=False):
    """An action: types the first n-1 values correctly, then at prompt n sends
    ``data`` (a control character or a bad value), a signal, or closes the terminal."""

    def action(tty, proc, values=None):
        values = action.values
        for i in range(1, n):
            assert tty.wait_prompt(i, proc)
            tty.type(values[i - 1].encode() + b"\n")
        assert tty.wait_prompt(n, proc)
        if data is not None:
            tty.type(data)
        if sig is not None:
            os.kill(proc.pid, sig)
        if close:
            os.close(tty.master)
            tty.master = os.open("/dev/null", os.O_RDONLY)

    return action


@needs_venv
@pytest.mark.parametrize(
    "n, data, sig, close, rc, match",
    [
        (2, b"not-a-hash\n", None, False, 1, "not a SHA-256"),
        (3, b"A" * 64 + b"\n", None, False, 1, "not a SHA-256"),
        (4, b"\x04", None, False, 1, "no input at the prompt"),  # Ctrl-D
        (1, b"\x03", None, False, 130, "Ctrl-C"),
        (2, b"\x1c", None, False, 131, r"Ctrl-\\"),
        (3, b"\x1a", None, False, 148, "Ctrl-Z"),
        (2, None, signal.SIGTERM, False, 143, "terminated at the prompt"),
        (2, None, None, True, (129, 1), "the terminal closed|no input at the prompt"),
    ],
    ids=["malformed", "upper-case", "eof", "ctrl-c", "ctrl-backslash", "ctrl-z", "term", "hangup"],
)
def test_every_prompt_failure_aborts_before_any_check(
    tmp_path, repo, n, data, sig, close, rc, match
):
    repo, anchor = repo
    home = tmp_path / "home"
    home.mkdir()
    private = _private(home)
    action = _after_prompt(n, data, sig, close)
    action.values = _typed(_anchors(private))
    r, calls, _, tty = _r1(tmp_path, repo, anchor, action=action, keep_tty=True)
    codes = rc if isinstance(rc, tuple) else (rc,)
    # a closed terminal can end the read with SIGHUP or with end of input first;
    # both abort the same way, fail closed
    assert r.returncode in codes and re.search(match, r.stderr), (r.returncode, r.stderr)
    assert "nothing was checked or started" in r.stderr
    assert _only_image_inspect(calls)
    assert not list((private / "fusion").iterdir())  # no result file: nothing started
    if not close:
        assert tty.echo_on()  # the terminal settings were restored
    assert not _hashes_in(r.stdout + r.stderr, action.values)


@needs_venv
@pytest.mark.parametrize(
    "env",
    [
        {"BASH_ENV": "/dev/null"},
        {"ENV": "/dev/null"},
        {"SHELLOPTS": "xtrace"},
        {"BASH_FUNC_read%%": '() { builtin read "$@"; }'},
        {"LD_PRELOAD": ""},
        {"LD_LIBRARY_PATH": "/tmp"},
        {"LD_BIND_NOW": "1"},
        {"BASH_XTRACEFD": "2"},
        {"POSIXLY_CORRECT": "1"},
    ],
    ids=[
        "bash-env",
        "env",
        "xtrace",
        "exported-function",
        "ld-preload",
        "ld-library-path",
        "any-ld-variable",
        "xtracefd",
        "posix-mode",
    ],
)
def test_instrumentation_refuses_before_anything(tmp_path, repo, env):
    repo, anchor = repo
    r, calls, _, tty = _r1(tmp_path, repo, anchor, keep_tty=True, **env)
    assert r.returncode == 1 and "STOP:" in r.stderr and "A135" in r.stderr, r.stderr
    assert calls == [] and tty.screen.count(PROMPT) == 0


# ======================================================================= exposure sweep


@needs_venv
@needs_system_python
def test_the_hashes_appear_in_no_argument_environment_output_or_record(tmp_path, repo):
    """A full stubbed R1: the typed values are absent from every process argument
    and environment seen while the step runs (sampled), from Docker's arguments and
    environment, from stdout, stderr and the terminal, and from every file the run
    wrote outside the synthetic stores."""
    repo, anchor = repo
    home = tmp_path / "home"
    home.mkdir()
    private = _private(home)
    values = _typed(_anchors(private))
    stubs = _stubs(tmp_path)
    real = stubs / "docker.real"
    (stubs / "docker").rename(real)
    (stubs / "docker").write_text(
        f'#!/bin/sh\n{{ echo "ARGS $*"; env; }} >> "{tmp_path}/docker-seen"\nexec "{real}" "$@"\n'
    )
    (stubs / "docker").chmod(0o700)
    seen, stop = [], threading.Event()

    def sample():
        while not stop.is_set():
            for pid in os.listdir("/proc"):
                if pid.isdigit():
                    for f in ("cmdline", "environ"):
                        with contextlib.suppress(OSError):
                            seen.append(Path(f"/proc/{pid}/{f}").read_bytes())
            time.sleep(0.005)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        r, calls, _, tty = _r1(tmp_path, repo, anchor, keep_tty=True)
    finally:
        stop.set()
        sampler.join(5)
    assert r.returncode == 0, r.stderr
    blob = b"".join(seen).decode(errors="replace")
    texts = [
        blob,
        r.stdout,
        r.stderr,
        tty.screen.decode(errors="replace"),
        (tmp_path / "docker-seen").read_text(),
        (tmp_path / "docker-calls").read_text(),
    ]
    for f in [*(private / "fusion").iterdir(), private / "access.log"]:
        texts.append(f.read_text(errors="replace"))
    for text in texts:
        assert not _hashes_in(text, values)


# ======================================================================= pipeline failures

PROBES = {
    "exits-without-reading": "import sys\nsys.exit(3)\n",
    "malformed-output": "import sys\nsys.stdin.read()\nprint('--mount')\nprint('x')\n",
    "missing-end": (
        "import sys\nsys.stdin.read()\nprint('--mount')\n"
        "print('type=bind,src=/x,dst=/y,readonly')\n"
    ),
    "wrong-count": "import sys\nsys.stdin.read()\nprint('END 3')\n",
}


@needs_venv
@pytest.mark.parametrize("probe", sorted(PROBES))
def test_a_broken_binding_check_never_reaches_a_container(tmp_path, repo, probe):
    """A test copy replaces r1_bind.py (and re-approves its own manifest): an early
    exit (the step's printf then hits a broken pipe), malformed output or a missing
    or wrong END line all stop before any container is listed or created."""
    repo, _ = repo
    (repo / "ops" / "r0" / "r1_bind.py").write_text(PROBES[probe])
    anchor = _remanifest(repo)
    r, calls, private = _r1(tmp_path, repo, anchor)
    assert r.returncode == 1, r.stderr
    assert _only_image_inspect(calls)
    assert not list((private / "fusion").iterdir())


@needs_venv
@needs_system_python
def test_the_real_binding_check_refusing_never_reaches_a_container(tmp_path, repo):
    repo, anchor = repo
    home = tmp_path / "home"
    home.mkdir()
    private = _private(home)
    sa, sb = _anchors(private)
    r, calls, _ = _r1(tmp_path, repo, anchor, typed=_typed([sb, sa]))
    assert r.returncode == 1 and "not bound to the approved R0 attempts" in r.stderr
    assert len([line for line in r.stderr.splitlines() if line.startswith("STOP")]) == 2
    assert _only_image_inspect(calls)


# ======================================================================= rehearsal P2


@needs_venv
@needs_system_python
def test_the_rehearsal_p2_binds_its_own_world_without_docker(tmp_path):
    """r1-step.sh rehearsal bind on a world made by r0-rehearsal-setup.sh: the
    rehearsal's own manifest, no Docker call at all, and it approves nothing."""
    from test_r1_step import A, B, _attempt, _run_tty

    w = tmp_path / "rehearsal"
    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("R0_", "R1_", "BF_", "DOCKER", "LD_"))
    }
    setup = ["--train", "12", "--val", "8", "--test", "4", "--punches", "4"]
    r = subprocess.run(
        ["bash", str(OPS / "r0-rehearsal-setup.sh"), *setup],
        capture_output=True,
        text=True,
        env={**clean, "R0_REHEARSAL_DIR": str(w)},
    )
    assert r.returncode == 0, r.stderr
    private = w / "private"
    _attempt(private, A, pending=w / "pending")
    _attempt(private, B, pending=w / "pending")
    stubs = _stubs(tmp_path)
    r, tty = _run_tty(
        ["bash", str(OPS / "r1-step.sh"), "rehearsal", "bind"],
        {
            **clean,
            "PATH": f"{stubs}:{clean.get('PATH', '/usr/bin:/bin')}",
            "R0_REHEARSAL_DIR": str(w),
            "R0_IMAGE_ID": "sha256:" + "0" * 64,
            "R1_ATTEMPTS": f"{A},{B}",
        },
        typed=_typed(_anchors(private)),
    )
    assert r.returncode == 0, r.stderr
    assert "REHEARSAL: this was not an approved P2" in r.stderr and SUCCESS in r.stderr
    assert not (tmp_path / "docker-calls").exists()  # no Docker call at all
    assert r.stdout == "" and not (private / "fusion").exists()


@needs_venv
@needs_system_python
def test_inherited_exported_names_and_type_ahead_never_expose_the_values(tmp_path, repo):
    """Security review findings 1 and 3: V1..V4 exported by the caller stay out of
    every child's environment, and all four values typed at once, right after the
    first prompt, are never echoed (echo is off for the whole sequence)."""
    repo, anchor = repo
    home = tmp_path / "home"
    home.mkdir()
    private = _private(home)
    values = _typed(_anchors(private))
    stubs = _stubs(tmp_path)
    real = stubs / "docker.real"
    (stubs / "docker").rename(real)
    (stubs / "docker").write_text(
        f'#!/bin/sh\nenv >> "{tmp_path}/docker-env"\nexec "{real}" "$@"\n'
    )
    (stubs / "docker").chmod(0o700)
    seen, stop = [], threading.Event()

    def sample():
        while not stop.is_set():
            for pid in os.listdir("/proc"):
                if pid.isdigit():
                    with contextlib.suppress(OSError):
                        seen.append(Path(f"/proc/{pid}/environ").read_bytes())
            time.sleep(0.005)

    def type_ahead(tty, proc):
        assert tty.wait_prompt(1, proc)
        tty.type(("\n".join(values) + "\n").encode())

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        r, _, _, tty = _r1(
            tmp_path,
            repo,
            anchor,
            action=type_ahead,
            keep_tty=True,
            V1="exported",
            V2="exported",
            V3="exported",
            V4="exported",
        )
    finally:
        stop.set()
        sampler.join(5)
    assert r.returncode == 0, r.stderr
    texts = [
        b"".join(seen).decode(errors="replace"),
        tty.screen.decode(errors="replace"),
        (tmp_path / "docker-env").read_text(),
        r.stdout,
        r.stderr,
    ]
    for text in texts:
        assert not _hashes_in(text, values)
    assert tty.echo_on()
