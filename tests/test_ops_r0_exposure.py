"""manifest-changeset-1 (ops/r0): what the R0 tools may print or expose.

The manifest anchor never reaches a process argument, the environment or any
printed line (it goes to the gate through a pipe, A135); every host tool ends in
a refusal's own message or one fixed line, never a traceback; the rehearsal
setup checks its folder before creating anything; a rehearsal refuses a
symlinked private/ or pending/; and r0-step.sh refuses the same shell
instrumentation as r1-step.sh. Synthetic files and stub ``docker`` only.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from test_r0_recovery import (
    CONTAINER_LINES,
    KILL_STEP,
    OPS,
    PY,
    ROOT,
    _step,
    _step_world,
    needs_venv,
)

sys.path.insert(0, str(OPS))

import r0_abort  # noqa: E402
import r0_append  # noqa: E402
import r0_gate  # noqa: E402
import r0_mounts  # noqa: E402
import r0_pair  # noqa: E402

SECRET = "/home/someone/" + "bharatface" + "-private/crops/pid-secret"  # built: guard rule
PLACEHOLDER = "<the anchor from your own record>"


def _anchor(w: Path) -> str:
    return (w / "manifest.sha256").read_text().strip()


class _ProcSweep:
    """Polls every readable /proc/<pid>/cmdline and environ while a step runs and
    keeps those that hold ``needle``; ``gate_seen`` proves the gate was observed
    (so the sweep can fail)."""

    def __init__(self, needle: str):
        self.needle = needle.encode()
        self.hits: list[bytes] = []
        self.gate_seen = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        own = str(os.getpid())
        while not self._stop.is_set():
            for proc in Path("/proc").iterdir():
                if not proc.name.isdigit() or proc.name == own:
                    continue
                for part in ("cmdline", "environ"):
                    try:
                        data = (proc / part).read_bytes()
                    except OSError:
                        continue
                    if part == "cmdline" and b"r0_gate.py" in data:
                        self.gate_seen = True
                    if self.needle in data:
                        self.hits.append(data)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


# ============================================================= E1/E2: the manifest anchor


@needs_venv
def test_the_gate_run_never_puts_the_anchor_in_an_argument_or_output(tmp_path):
    """The container ends normally and the gate runs (and refuses: the stub wrote
    no store). No process argument or environment, no Docker argument and no
    output line holds the anchor."""
    w, env, called = _step_world(tmp_path, CONTAINER_LINES.format(py=PY) + "exit 0")
    anchor = _anchor(w)
    with _ProcSweep(anchor) as sweep:
        r = _step(env)
    assert "the gate refused R0a" in r.stderr, r.stderr
    assert sweep.gate_seen  # the gate ran while the sweep watched
    assert sweep.hits == []
    assert anchor not in (tmp_path / "run-args").read_text()
    assert anchor not in r.stdout + r.stderr
    [a] = (w / "pending").glob("R0a-*")
    assert all(anchor not in f.read_text() for f in a.iterdir() if f.is_file())


def test_a_real_step_does_not_pass_the_anchor_to_its_children(tmp_path):
    """Real mode: the owner exports R0_APPROVED_MANIFEST to the step, which still
    checks it, but no child (here the stub ``docker`` that inspects the image)
    inherits it in its environment."""
    from test_r0_provenance import APPROVED, PRIVATE_CHECK, _copy_repo, _real

    repo, anchor = _copy_repo(tmp_path)
    seen = tmp_path / "docker-env"
    r, _ = _real(
        tmp_path,
        repo,
        f"env > '{seen}'; echo \"$5\"",
        R0_IMAGE_ID=APPROVED,
        R0_APPROVED_MANIFEST=anchor,
    )
    assert r.returncode == 1 and PRIVATE_CHECK in r.stderr, r.stderr  # preflight passed
    env = seen.read_text()
    assert "R0_IMAGE_ID=" in env  # the stub saw the step's environment
    assert anchor not in env and "R0_APPROVED_MANIFEST" not in env


@needs_venv
@pytest.mark.parametrize(
    "run, ps, shown",
    [
        # trap path: the container finished; the step prints the gate command
        (
            KILL_STEP + "sleep 0.3\n" + CONTAINER_LINES.format(py=PY) + "exit 0",
            "exit 0",
            "Run the gate next",
        ),
        # trap path: the container may still run; the step prints the recovery
        (KILL_STEP + "exit 0", "echo running", "may still be running"),
        # explicit path: Docker exited but the container may still run
        ("exit 137", "echo running", "Docker exited 137"),
    ],
    ids=["ended", "trap-running", "explicit-running"],
)
def test_printed_recovery_commands_never_hold_the_anchor(tmp_path, run, ps, shown):
    w, env, called = _step_world(tmp_path, run, ps)
    r = _step(env)
    assert shown in r.stderr, r.stderr
    assert "r0_gate.py" in r.stderr and PLACEHOLDER in r.stderr  # still a usable template
    assert _anchor(w) not in r.stdout + r.stderr
    assert _anchor(w) not in (tmp_path / "run-args").read_text()


def _gate_args(tmp_path: Path) -> list[str]:
    p = str(tmp_path / "missing")
    return [p, p, "sface@scrfd", SECRET, "0" * 64, p, p, p]


def _gate(args: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", str(OPS / "r0_gate.py"), *args],
        capture_output=True,
        text=True,
        cwd="/",
        **kw,
    )


@pytest.mark.parametrize(
    "data",
    ["", "abc\n", "0" * 64, "0" * 64 + "\nx", "A" * 64 + "\n", "0" * 64 + "\n\n", "0" * 63 + "\n"],
    ids=["empty", "short", "no-newline", "trailing", "uppercase", "two-lines", "63-digits"],
)
def test_the_gate_refuses_a_malformed_anchor_on_its_input(tmp_path, data):
    r = _gate(_gate_args(tmp_path), input=data)
    assert r.returncode == 1
    assert r.stderr == "STOP: the manifest anchor on standard input is not in the expected form\n"


def test_the_gate_refuses_a_terminal_and_the_old_argument_form(tmp_path):
    master, slave = os.openpty()
    try:
        r = _gate(_gate_args(tmp_path), stdin=slave)
    finally:
        os.close(slave)
        os.close(master)
    assert r.returncode == 1 and "never from a terminal" in r.stderr
    r = _gate([*_gate_args(tmp_path), "0" * 64], input="0" * 64 + "\n")  # anchor as argument
    assert r.returncode == 1 and r.stderr.startswith("STOP: usage: r0_gate.py")


# ================================================================ E3/c02: fixed error lines


def test_a_gate_internal_error_prints_one_fixed_line(tmp_path):
    """The configuration is missing (an OSError naming a path): no traceback."""
    r = _gate(_gate_args(tmp_path), input="0" * 64 + "\n")
    assert r.returncode == 1
    assert r.stderr == "STOP: the gate failed (internal error)\n"


@needs_venv
def test_a_pair_internal_error_prints_one_fixed_line():
    r = subprocess.run(
        [str(PY), "-I", str(OPS / "r0_pair.py"), SECRET],
        capture_output=True,
        text=True,
        cwd="/",
    )
    assert r.returncode == 1
    assert r.stderr == "STOP: the pair check failed (internal error)\n"


@needs_venv
@pytest.mark.parametrize(
    "tool, module, line",
    [
        ("r0_gate.py", "yaml", "STOP: the gate could not load the modules it needs\n"),
        (
            "r0_pair.py",
            "bharatface.studies.fusion",
            "STOP: the pair check could not load the modules it needs\n",
        ),
    ],
)
def test_an_import_failure_prints_one_fixed_line(tool, module, line):
    """A module the tool needs cannot be imported: one fixed line, no traceback."""
    code = (
        "import runpy, sys; sys.modules[sys.argv[1]] = None; "
        "sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    r = subprocess.run(
        [str(PY), "-I", "-c", code, module, str(OPS / tool), SECRET],
        capture_output=True,
        text=True,
        cwd="/",
    )
    assert r.returncode == 1
    assert r.stderr == line


def _boom(*a, **k):
    raise PermissionError(13, "Permission denied", SECRET)


def _interrupt(*a, **k):
    raise KeyboardInterrupt


@pytest.mark.parametrize("error", [_boom, _interrupt], ids=["oserror", "interrupt"])
@pytest.mark.parametrize(
    "module, target, argv, what",
    [
        (r0_mounts, "mounts", ["r", "a", "c", "s", "n"], "the mount derivation"),
        (r0_abort, "record", ["a", "R0a", "run", "1", "n"], "r0_abort.py"),
        (r0_abort, "state", ["--state", "a", "R0a"], "r0_abort.py"),
        (r0_pair, "compare", ["r"], "the pair check"),
        (r0_gate, "check", ["r", "a", "p", "c", "s", "m", "s", "m"], "the gate"),
    ],
)
def test_each_tool_turns_an_unexpected_error_into_one_fixed_line(
    monkeypatch, capsys, module, target, argv, what, error
):
    monkeypatch.setattr(module, target, error)
    if module is r0_gate:
        monkeypatch.setattr(r0_gate, "read_anchor", lambda: "0" * 64)
    rc = module._entry(argv)
    out, err = capsys.readouterr()
    word = "was interrupted" if error is _interrupt else "failed (internal error)"
    assert (rc, err) == (130 if error is _interrupt else 1, f"STOP: {what} {word}\n")
    assert SECRET not in out + err


@pytest.mark.parametrize("action", ["append", "resume", "verify"])
def test_the_append_tool_turns_an_unexpected_error_into_one_fixed_line(
    monkeypatch, capsys, tmp_path, action
):
    monkeypatch.setattr(r0_append, action, _boom)
    flag = {"append": [], "resume": ["--resume"], "verify": ["--verify"]}[action]
    rc = r0_append._entry([str(tmp_path), str(tmp_path / "access.log"), *flag])
    out, err = capsys.readouterr()
    assert rc == 1 and err == "STOP: r0_append.py failed (internal error)\n"
    assert SECRET not in out + err


def test_deliberate_refusals_keep_their_own_message(capsys, tmp_path):
    with pytest.raises(SystemExit, match="usage: r0_abort.py"):
        r0_abort._entry([])
    with pytest.raises(SystemExit, match="the attempt folder is missing"):
        r0_append._entry([str(tmp_path / "none"), str(tmp_path / "log")])
    with pytest.raises(SystemExit, match="usage: r0_pair.py"):
        r0_pair._entry([])
    with pytest.raises(SystemExit, match="not an R0 attempt folder"):
        r0_mounts._entry([str(tmp_path), str(tmp_path), "c", "s", "n"])


# ======================================================= c01: the rehearsal setup's folder


def _setup(target: Path, home: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("R0_", "BF_"))}
    env.update(HOME=str(home), R0_REHEARSAL_DIR=str(target))
    return subprocess.run(
        ["bash", str(OPS / "r0-rehearsal-setup.sh")], capture_output=True, text=True, env=env
    )


def _tree(folder: Path) -> list[tuple[str, int]]:
    return sorted((str(p.relative_to(folder)), p.lstat().st_mode) for p in folder.rglob("*"))


@needs_venv
def test_the_setup_refuses_a_folder_inside_the_private_folder_before_creating_it(tmp_path):
    home = tmp_path / "home"
    private = home / "bharatface-private"
    (private / "crops").mkdir(parents=True)
    (private / "access.log").write_text("{}\n")
    link = tmp_path / "link"
    link.symlink_to(private)  # a path that only resolves into the private folder
    before = _tree(private)
    for target in (private / "rehearsal1", private / "a" / "b", link / "rehearsal2", private):
        r = _setup(target, home)
        assert r.returncode == 1, r.stdout
        assert "inside the private folder or the repository; nothing was created" in r.stderr
        assert _tree(private) == before  # nothing created, nothing changed


@needs_venv
def test_the_setup_refuses_a_folder_inside_the_repository_before_creating_it(tmp_path):
    target = ROOT / "tests" / "no-such-rehearsal-folder"
    try:
        r = _setup(target, tmp_path)
        assert r.returncode == 1
        assert "inside the private folder or the repository; nothing was created" in r.stderr
        assert not target.exists()
    finally:
        if target.exists():
            shutil.rmtree(target)


# ============================================== p00: a symlinked private/ or pending/


@needs_venv
def test_a_rehearsal_refuses_a_symlinked_private_or_pending_folder(tmp_path):
    w, env, called = _step_world(tmp_path, "exit 99")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for name in ("private", "pending"):
        real = elsewhere / name
        (w / name).rename(real)
        (w / name).symlink_to(real)
        try:
            r = _step(env)
            assert r.returncode == 1
            assert f"rehearsal folder's {name}/ is missing or a symlink" in r.stderr
            assert not called.exists()  # Docker was never reached
            assert not list((elsewhere / name).glob("R0a-*"))  # no attempt created
        finally:
            (w / name).unlink()
            real.rename(w / name)
    r = _step(env)  # restored: the step runs (the stub container fails)
    assert "R0a failed (exit 99)" in r.stderr, r.stderr


# ======================================= c00 (partial): instrumentation, as r1-step.sh


def _plain_env() -> dict:
    drop = ("R0_", "BF_", "POSIXLY", "LD_", "BASH_FUNC_", "BASH_ENV", "SHELLOPTS")
    env = {k: v for k, v in os.environ.items() if not k.startswith(drop) and k != "ENV"}
    env["R0_IMAGE_ID"] = "sha256:" + "0" * 64
    return env


@pytest.mark.parametrize(
    "options, extra, message",
    [
        (["-x"], {}, "shell tracing"),
        (["-v"], {}, "shell tracing"),
        (["-a"], {}, "shell tracing"),
        (["-E"], {}, "shell tracing"),
        (["-T"], {}, "shell tracing"),
        ([], {"LD_PRELOAD": ""}, "LD_PRELOAD is set"),
        ([], {"LD_LIBRARY_PATH": "/tmp"}, "LD_LIBRARY_PATH is set"),
        ([], {"BASH_ENV": "/dev/null"}, "a start-up file"),
        ([], {"ENV": "/dev/null"}, "a start-up file"),
        ([], {"BASH_XTRACEFD": "2"}, "a start-up file"),
        ([], {"POSIXLY_CORRECT": "1"}, "a start-up file"),
        ([], {"BASH_FUNC_bf_probe%%": "() { :; }"}, "inherited function"),
    ],
)
def test_the_step_refuses_shell_instrumentation_before_anything(options, extra, message):
    r = subprocess.run(
        ["bash", *options, str(OPS / "r0-step.sh"), "rehearsal", "sface"],
        capture_output=True,
        text=True,
        env={**_plain_env(), **extra},
    )
    assert r.returncode == 1
    lines = [ln for ln in r.stderr.splitlines() if ln.startswith("STOP")]
    assert len(lines) == 1 and message in lines[0] and "A135" in lines[0], r.stderr
    assert "STOP: set R0_REHEARSAL_DIR" not in r.stderr  # it stopped before common.sh's checks


def test_a_plain_shell_passes_the_instrumentation_checks():
    r = subprocess.run(
        ["bash", str(OPS / "r0-step.sh"), "rehearsal", "sface"],
        capture_output=True,
        text=True,
        env=_plain_env(),
    )
    assert r.returncode == 1 and "set R0_REHEARSAL_DIR" in r.stderr, r.stderr
