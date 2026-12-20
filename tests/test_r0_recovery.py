"""A115/A116: R0 attempt recovery, signal safety and step binding - synthetic
files only; no Docker.

r0-step.sh runs on a synthetic rehearsal world with stubs for ``docker`` and
``pgrep`` first on PATH, so the real Docker is never called. Covered: a failed
container, an interrupted run (the EXIT trap), the owner's recovery of an
attempt folder without a log and of an unfinished log, and the step binding of
normal attempt logs.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from bharatface.privacy import access_log, forget
from bharatface.privacy import r0_records as rec

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops" / "r0"
PY = ROOT / ".venv" / "bin" / "python"
sys.path.insert(0, str(OPS))

import r0_abort  # noqa: E402
import r0_append  # noqa: E402
import r0_mounts  # noqa: E402

A = "R0a-20261119T101500Z"
B = "R0b-20261119T101500Z"

# The owner's recovery commands, exactly as PHASE_09 §14.10 documents them.
CREATE_LOG = 'set -o noclobber; umask 077; true > "$1"'
NEW_NONCE = "from bharatface.privacy import r0_records as r; print(r.new_attempt_nonce())"
LOG_NONCE = (
    "import json, sys; "
    'print(json.loads(open(sys.argv[1], "rb").readline())["details"]["attempt_nonce"])'
)

needs_venv = pytest.mark.skipif(
    not PY.exists(), reason="the runbook scripts run on the host with the repository's .venv"
)


def _py(*args, input: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", *map(str, args)],
        capture_output=True,
        text=True,
        cwd="/",
        input=input,
    )


def _verified(attempt: Path, log: Path) -> bool:
    return _py(OPS / "r0_append.py", attempt, log, "--verify").returncode == 0


# ======================================================================= the step script

# A walk up from the stub to the step script's own shell (the highest ancestor
# running r0-step.sh), so a stub can signal it like a kill from outside would.
KILL_STEP = """
p=$PPID; target=
while [ "$p" -gt 1 ]; do
  if tr '\\0' ' ' < /proc/$p/cmdline | grep -q 'r0-step.sh'; then target=$p; fi
  p=$(awk '{print $4}' /proc/$p/stat)
done
kill -TERM "$target"
"""


REAL_TIMEOUT = shutil.which("timeout")


def _step_world(
    tmp_path: Path,
    run: str,
    ps: str = "exit 0",
    extra_stubs: dict | None = None,
    bound: tuple[int, int] = (5, 20),
    image: str = 'echo "$5"',
) -> tuple[Path, dict, Path]:
    """A synthetic rehearsal world, and an environment whose ``docker`` is a stub:
    ``run``, ``ps`` and ``image`` are the shell bodies of its subcommands (``image``
    answers ``image inspect --format {{.Id}} <id>``; by default with that id). The
    global ``--context X`` is recorded in ``docker-context`` and stripped first.
    ``docker run`` and ``docker ps`` are recorded in ``docker-called`` (an image
    inspection in ``image-called``), their arguments in ``run-args`` / ``ps-args``;
    ``timeout`` records its bound in ``timeout-args`` and runs the real ``timeout``
    with ``bound`` (kill, term)."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    called = tmp_path / "docker-called"
    ps_args, timeout_args = tmp_path / "ps-args", tmp_path / "timeout-args"
    (stubs / "docker").write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = --context ]; then echo "$2" >> \'{tmp_path / "docker-context"}\'; shift 2;'
        f" else echo none >> '{tmp_path / 'docker-context'}'; fi\n"
        f"if [ \"$1\" = image ]; then printf '%s\\n' \"$*\" >> '{tmp_path / 'image-called'}';"
        f" else echo \"$1\" >> '{called}'; fi\n"
        'case "$1" in\n'
        f"  run)\nprintf '%s\\n' \"$*\" >> '{tmp_path / 'run-args'}'\n{run}\n  ;;\n"
        f"  ps)\nprintf '%s\\n' \"$*\" >> '{ps_args}'\n{ps}\n  ;;\n"
        f"  image)\n{image}\n  ;;\n"
        "  *) exit 97 ;;\nesac\n"
    )
    (stubs / "timeout").write_text(
        f"#!/bin/sh\necho \"$1 $2 $3\" >> '{timeout_args}'\nshift 3\n"
        f'exec "{REAL_TIMEOUT}" -k {bound[0]} {bound[1]} "$@"\n'
    )
    (stubs / "pgrep").write_text("#!/bin/sh\nexit 1\n")  # quiet_check: nothing else running
    for name, body in (extra_stubs or {}).items():
        (stubs / name).write_text(body)
    for f in stubs.iterdir():
        f.chmod(0o700)
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("R0_", "BF_", "POSIXLY", "LD_"))
    }
    env["PATH"] = f"{stubs}:{env.get('PATH', '/usr/bin:/bin')}"
    w = tmp_path / "rehearsal"
    setup = ["--train", "12", "--val", "8", "--test", "4", "--punches", "4"]
    clean = {**env, "PATH": env["PATH"].split(":", 1)[1], "R0_REHEARSAL_DIR": str(w)}
    r = subprocess.run(
        ["bash", str(OPS / "r0-rehearsal-setup.sh"), *setup],
        capture_output=True,
        text=True,
        env=clean,
    )
    assert r.returncode == 0, r.stderr
    return w, {**env, "R0_IMAGE_ID": "sha256:" + "0" * 64, "R0_REHEARSAL_DIR": str(w)}, called


def _step(env: dict, *bash_options: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", *bash_options, str(OPS / "r0-step.sh"), "rehearsal", "sface"],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )


def _only_attempt(w: Path) -> Path:
    [a] = sorted((w / "pending").glob("R0a-*"))
    return a


def _actions(a: Path) -> list[str]:
    return [e["action"].removeprefix("fusion-embed-") for e in access_log.read(a)]


def _appends_and_verifies(w: Path, a: Path) -> None:
    log = w / "private" / "access.log"
    assert r0_append.main([str(a), str(log)]) == 0
    assert _verified(a, log)


# the stub "container": writes its start and end lines into the mounted attempt log
CONTAINER_LINES = """
for arg in "$@"; do
  case "$arg" in
    type=bind,src=*/access.log,dst=/data/private/access.log)
      log=${{arg#type=bind,src=}}; log=${{log%,dst=*}} ;;
  esac
done
"{py}" -I -c 'import sys; from pathlib import Path; from bharatface.privacy import access_log as a
d = Path(sys.argv[1]).parent
a.record(d, "fusion-embed-start", split="train", details={{"pipelines": 1}})
a.record(d, "fusion-embed-end", split="train", details={{"stores": 1}})' "$log"
"""


@needs_venv
def test_a_failed_container_records_a_run_abort_that_appends(tmp_path):
    w, env, called = _step_world(tmp_path, "exit 99")
    r = _step(env)
    assert r.returncode == 1 and "R0a failed (exit 99)" in r.stderr, r.stderr
    assert "interrupted" not in r.stderr  # the explicit path disarmed the trap
    assert called.read_text() == "run\nps\n"  # stubs only; the container check came first
    a = _only_attempt(w)
    mounts, aborted = access_log.read(a)
    assert mounts["action"] == "fusion-embed-mounts" and mounts["details"]["step"] == "R0a"
    nonce = mounts["details"]["attempt_nonce"]
    assert aborted["action"] == "fusion-embed-aborted"
    assert aborted["details"] == {
        "step": "R0a",
        "stage": "run",
        "exit_status": 99,
        "attempt_nonce": nonce,
    }
    _appends_and_verifies(w, a)


@needs_venv
def test_an_interrupted_run_is_recorded_as_interrupted(tmp_path):
    # the stub sends TERM to r0-step.sh, as a kill from outside would; no end line
    w, env, called = _step_world(tmp_path, KILL_STEP + "exit 0")
    r = _step(env)
    assert r.returncode == 143, r.stderr
    assert "interrupted in the run stage (exit 143); an aborted line was recorded" in r.stderr
    a = _only_attempt(w)
    mounts, aborted = access_log.read(a)
    assert aborted["details"]["stage"] == "interrupted"
    assert aborted["details"]["exit_status"] == 143  # the script's status, not Docker's
    assert aborted["details"]["attempt_nonce"] == mounts["details"]["attempt_nonce"]
    assert not (a / "gate.json").exists()
    _appends_and_verifies(w, a)


@needs_venv
def test_term_during_docker_then_a_valid_end_adds_no_false_abort(tmp_path):
    """A116: TERM arrives while the container runs; the container still finishes
    and logs its end line. No aborted line is added; the owner runs the gate."""
    run = KILL_STEP + "sleep 0.3\n" + CONTAINER_LINES.format(py=PY) + "exit 0"
    w, env, called = _step_world(tmp_path, run)
    r = _step(env)
    assert r.returncode == 143, r.stderr
    assert "after the container finished and logged its end line" in r.stderr
    assert "Run the gate next" in r.stderr and "r0_gate.py" in r.stderr
    a = _only_attempt(w)
    assert _actions(a) == ["mounts", "start", "end"]
    assert called.read_text() == "run\n"  # no container check was needed
    assert not (a / "gate.json").exists()
    _appends_and_verifies(w, a)


@needs_venv
def test_docker_exit_0_without_an_end_line_invents_nothing(tmp_path):
    w, env, called = _step_world(tmp_path, "exit 0")
    r = _step(env)
    assert r.returncode == 1 and "Docker exited 0 but the attempt log has no valid end" in r.stderr
    assert "interrupted" not in r.stderr
    a = _only_attempt(w)
    assert _actions(a) == ["mounts"]  # no aborted line, no invented exit status
    assert not (a / "gate.json").exists()  # the gate did not run
    with pytest.raises(SystemExit, match="has not finished"):
        r0_append.main([str(a), str(w / "private" / "access.log")])


@needs_venv
@pytest.mark.parametrize(
    "run, ps",
    [
        ("exit 99", "echo running"),  # explicit failure path
        (KILL_STEP + "exit 0", "echo running"),  # the trap path
        ("exit 99", "echo exited\necho running"),  # two containers, one still running
        ("exit 99", "echo created"),  # created but not stopped: fail closed
        ("exit 99", "exit 1"),  # Docker cannot tell: fail closed
    ],
)
def test_no_run_stage_abort_while_the_container_may_run(tmp_path, run, ps):
    w, env, called = _step_world(tmp_path, run, ps)
    r = _step(env)
    assert r.returncode != 0 and "may still be running" in r.stderr
    assert "no aborted line was recorded" in r.stderr
    a = _only_attempt(w)
    assert _actions(a) == ["mounts"]  # the log is untouched, byte for byte
    if run == "exit 99":  # A117: Docker's own status is kept for the recovery
        assert (a / "docker_exit").read_text() == "99\n"
    assert "ps" in called.read_text().split()


@needs_venv
def test_a_signal_after_the_explicit_abort_adds_no_duplicate(tmp_path):
    """The container check stub first records the explicit path's aborted line
    (as if abort_line had just finished), then signals the step script: the trap
    finds the aborted line and adds nothing."""
    w_dir = tmp_path / "rehearsal"
    ps = f"""
att=$(ls -d '{w_dir}'/pending/R0a-*)
nonce=$("{PY}" -I -c '{LOG_NONCE}' "$att/access.log")
"{PY}" -I "{OPS / "r0_abort.py"}" "$att" R0a run 99 "$nonce" >/dev/null
{KILL_STEP}
exit 0"""
    w, env, called = _step_world(tmp_path, "exit 99", ps)
    r = _step(env)
    assert r.returncode == 143, r.stderr
    assert (
        "its aborted line already exists. No new aborted line was recorded; "
        "check verification or the recovery table." in r.stderr
    )
    a = _only_attempt(w)
    assert _actions(a) == ["mounts", "aborted"]  # exactly one
    _appends_and_verifies(w, a)


def _exact_process(argv: list[str]) -> bool:
    want = b"\0".join(a.encode() for a in argv) + b"\0"
    for proc in Path("/proc").iterdir():
        try:
            if (proc / "cmdline").read_bytes() == want:
                return True
        except OSError:
            continue
    return False


def _procs_running(fragment: str) -> bool:
    for proc in Path("/proc").iterdir():
        try:
            if fragment.encode() in (proc / "cmdline").read_bytes():
                return True
        except OSError:
            continue
    return False


@needs_venv
def test_a_blocked_mount_derivation_is_stopped_before_the_abort(tmp_path):
    """The training configuration is a FIFO, so r0_mounts.py blocks reading it.
    TERM reaches the step script meanwhile; the trap stops the derivation (A117)
    before recording, so no mounts line can ever follow the aborted line."""
    w, env, called = _step_world(tmp_path, "exit 0")
    config = w / "config.yaml"
    data = config.read_bytes()
    config.unlink()
    os.mkfifo(config, 0o600)
    proc = subprocess.Popen(
        ["bash", str(OPS / "r0-step.sh"), "rehearsal", "sface"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        config.write_bytes(data)  # the step script's own hash check
        for _ in range(600):
            if _procs_running(f"{OPS}/r0_mounts.py"):
                break
            time.sleep(0.05)
        else:
            pytest.fail("the mount derivation never started")
        time.sleep(0.3)
        proc.send_signal(signal.SIGTERM)  # the FIFO is never fed again
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 143, err
    assert "interrupted in the mounts stage (exit 143); an aborted line was recorded" in err
    assert not _procs_running(f"{OPS}/r0_mounts.py")  # stopped, not left behind
    a = _only_attempt(w)
    time.sleep(0.5)
    assert _actions(a) == ["aborted"]  # the derivation never logged; nothing late
    assert access_log.read(a)[0]["details"]["stage"] == "interrupted"
    assert not called.exists()  # Docker was never reached
    config.unlink()
    config.write_bytes(data)
    _appends_and_verifies(w, a)


@needs_venv
def test_the_container_check_asks_docker_exactly_and_bounded(tmp_path):
    w, env, called = _step_world(tmp_path, "exit 99")
    _step(env)
    assert (tmp_path / "ps-args").read_text().splitlines() == [
        "ps --all --filter name=^/?bf-rehearsal-R0a$ --format {{.State}}"
    ]
    assert (tmp_path / "timeout-args").read_text().splitlines() == ["-k 5 20"] * 2  # image, ps


@needs_venv
def test_every_docker_call_names_the_rootless_context_and_never_pulls(tmp_path):
    """A119: inspection, run and the container check all name the context
    themselves; the run never pulls; the rehearsal says it is not approved."""
    w, env, called = _step_world(tmp_path, "exit 99")
    r = _step(env)
    contexts = (tmp_path / "docker-context").read_text().splitlines()
    assert contexts == ["rootless"] * 3  # image inspect, run, ps
    image = env["R0_IMAGE_ID"]
    assert (tmp_path / "image-called").read_text().splitlines() == [
        f"image inspect --format {{{{.Id}}}} {image}"
    ]
    run_args = (tmp_path / "run-args").read_text().split()
    assert run_args[:3] == ["run", "--pull", "never"] and image in run_args
    assert "PYTHONPYCACHEPREFIX=/tmp/pycache" in run_args
    assert "NOT owner-approved" in r.stderr


@needs_venv
def test_a_stray_file_beside_the_package_never_reaches_the_r0_container(tmp_path):
    """F-1: R0's only code mount is src/bharatface at /src/bharatface, so a stray
    src/json.py next to the package cannot be imported in the container."""
    from test_r0_provenance import container_imports

    w, env, called = _step_world(tmp_path, "exit 99")
    _step(env)
    run_args = (tmp_path / "run-args").read_text().split()
    specs = [run_args[i + 1] for i, a in enumerate(run_args) if a == "--mount"]
    code = [s for s in specs if ",dst=/src" in s]
    assert code == [f"type=bind,src={ROOT}/src/bharatface,dst=/src/bharatface,readonly"]
    seen = container_imports(specs, ROOT, tmp_path / "view")
    assert seen.returncode == 0, seen.stderr
    json_file, package = seen.stdout.split()
    assert "view" not in json_file and package.startswith(str(tmp_path / "view"))


@needs_venv
@pytest.mark.parametrize(
    "image",
    ["exit 1", 'echo "sha256:$(printf 1%.0s $(seq 64))"', 'echo "$5"; echo "$5"', "echo garbage"],
    ids=["inspect-fails", "another-image", "two-lines", "malformed"],
)
def test_a_rehearsal_image_that_does_not_inspect_cleanly_starts_nothing(tmp_path, image):
    w, env, called = _step_world(tmp_path, "exit 0", image=image)
    r = _step(env)
    assert r.returncode == 1 and "nothing was started (A119)" in r.stderr, r.stderr
    assert not called.exists()  # no docker run, no container check
    assert not list((w / "pending").iterdir())  # no attempt was created


@needs_venv
def test_a_gate_refusal_keeps_the_append_instruction_and_the_store(tmp_path):
    """F8: the container ends normally but the gate refuses (the stub wrote no
    store). The append instruction is still printed, the step stops for the
    owner, the store is left exactly as it is, and the attempt appends and verifies."""
    w, env, called = _step_world(tmp_path, CONTAINER_LINES.format(py=PY) + "exit 0")
    store = w / "private" / "embeddings" / "sface__scrfd__train"
    before = sorted(store.iterdir())
    r = _step(env)
    assert r.returncode == 1, r.stderr
    assert "the gate refused R0a" in r.stderr and "store is NOT accepted" in r.stderr
    assert "never delete, overwrite or reuse the refused store" in r.stderr
    assert "next: " in r.stdout and "r0_append.py" in r.stdout and "--verify" in r.stdout
    assert "REHEARSAL: this was not an approved R0 run" in r.stderr
    a = _only_attempt(w)
    assert _actions(a) == ["mounts", "start", "end"]  # no aborted line: Docker succeeded
    assert (a / "gate.json").read_text() == ""  # the refusal itself went to stderr
    assert sorted(store.iterdir()) == before  # nothing deleted or overwritten
    assert called.read_text() == "run\n"  # no container check, no second run
    _appends_and_verifies(w, a)
    # a refused store that holds files is never reused: the next attempt refuses
    (store / "vectors.npy").write_bytes(b"refused output")
    r = _step(env)
    assert r.returncode == 1 and "not empty" in r.stderr and "never reused" in r.stderr
    assert (store / "vectors.npy").read_bytes() == b"refused output"
    assert called.read_text() == "run\n"  # no second container


@needs_venv
@pytest.mark.parametrize("run", ["exit 99", KILL_STEP + "exit 0"], ids=["explicit", "trap"])
def test_a_hanging_container_check_times_out_and_writes_nothing(tmp_path, run):
    """Docker hangs: the bounded check (here 2 s + KILL 1 s, through the real
    timeout) gives up, no aborted line is written, and the attempt stays open.
    On the trap path TERM is ignored while cleaning up, so KILL ends the check."""
    w, env, called = _step_world(tmp_path, run, "exec sleep 600", bound=(1, 2))
    started = time.monotonic()
    r = _step(env)
    assert time.monotonic() - started < 60
    assert r.returncode != 0 and "may still be running (or Docker could not tell)" in r.stderr
    a = _only_attempt(w)
    assert _actions(a) == ["mounts"]  # untouched
    with pytest.raises(SystemExit, match="has not finished"):
        r0_append.main([str(a), str(w / "private" / "access.log")])
    assert not _exact_process(["sleep", "600"])  # the hung check was killed, not left behind


@needs_venv
def test_a_container_outliving_the_client_keeps_dockers_exit_status(tmp_path):
    """The Docker client exits 137 while the (stub) container keeps running and
    later logs start and end. The documented recovery records 137 as a run abort:
    the original status, read from docker_exit, never re-typed or invented."""
    # No timing assumption: the stub container writes only after the test creates
    # `release`, and `done` (which makes the ps stub stop reporting "running") is
    # created only after its last line. The wait loop is a safety bound, not a race.
    release = tmp_path / "container-release"
    done = tmp_path / "container-done"
    run = (
        f"(i=0; while [ ! -e '{release}' ] && [ $i -lt 1200 ]; do sleep 0.1; i=$((i+1)); done\n"
        f"[ -e '{release}' ] || exit 0\n"
        f"{CONTAINER_LINES.format(py=PY)}\ntouch '{done}') >/dev/null 2>&1 &\nexit 137"
    )
    ps = f"[ -e '{done}' ] || echo running"
    w, env, called = _step_world(tmp_path, run, ps)
    try:
        r = _step(env)
        # before completion: the writer has not run, whatever the machine speed
        assert not done.exists()
        assert r.returncode == 1
        assert "Docker exited 137 but bf-rehearsal-R0a may still be" in r.stderr
        assert "r0_abort.py --state" in r.stderr and "run 137" in r.stderr
        a = _only_attempt(w)
        assert (a / "docker_exit").read_text() == "137\n"
        assert _actions(a) == ["mounts"]  # no aborted line while it ran
        assert _py(OPS / "r0_abort.py", "--state", a, "R0a").stdout.strip() == "open"
    finally:
        release.touch()  # never leave the stub writer waiting
    for _ in range(600):  # bounded wait for the writer's own completion signal
        if done.exists():
            break
        time.sleep(0.1)
    # after completion: the late start and end lines are in the log
    assert done.exists() and _actions(a) == ["mounts", "start", "end"]

    # the documented recovery, step by step
    state = _py(OPS / "r0_abort.py", "--state", a, "R0a")
    assert state.stdout.strip() == "ended"
    gate = _py(
        OPS / "r0_gate.py",
        w / "private",
        a,
        "sface@scrfd",
        w / "config.yaml",
        (w / "config.sha256").read_text().strip(),
        w / "models",
        ROOT / "src",
        w / "approved-code.sha256",
        input=(w / "manifest.sha256").read_text().strip() + "\n",  # A135: never an argument
    )
    assert gate.returncode == 1 and "STOP" in gate.stderr  # the stub wrote no store: refused
    nonce = subprocess.run(
        [PY, "-I", "-c", LOG_NONCE, a / "access.log"], capture_output=True, text=True
    ).stdout.strip()
    status = (a / "docker_exit").read_text().strip()
    rec_run = _py(OPS / "r0_abort.py", a, "R0a", "run", status, nonce)
    assert rec_run.returncode == 0, rec_run.stderr
    aborted = access_log.read(a)[-1]
    assert aborted["details"]["stage"] == "run" and aborted["details"]["exit_status"] == 137
    assert _actions(a) == ["mounts", "start", "end", "aborted"]
    _appends_and_verifies(w, a)


@needs_venv
@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores the folder mode")
def test_a_log_creation_failure_stops_even_in_posix_mode(tmp_path):
    """A stub mkdir leaves the new attempt folder unwritable, so creating the log
    fails; in POSIX mode a ':' redirection would have ended the script silently.
    POSIX mode itself (POSIXLY_CORRECT, which bash --posix also sets) is now
    refused before anything runs (as r1-step.sh, A135)."""
    real = shutil.which("mkdir")
    mkdir = f'#!/bin/sh\n"{real}" "$@" || exit $?\nfor a; do last=$a; done\nchmod 500 "$last"\n'
    w, env, called = _step_world(tmp_path, "exit 0", extra_stubs={"mkdir": mkdir})
    for posix in (_step({**env, "POSIXLY_CORRECT": "1"}), _step(env, "--posix")):
        assert posix.returncode == 1 and "run the step in a plain bash (A135)" in posix.stderr
        assert not list((w / "pending").iterdir())
    r = _step(env)
    try:
        assert r.returncode == 1, r.stderr
        assert "could not be created; owner recovery: 'attempt folder without a log'" in r.stderr
        a = _only_attempt(w)
        assert list(a.iterdir()) == [] and not called.exists()
    finally:
        for d in (w / "pending").glob("R0a-*"):
            d.chmod(0o700)


# ======================================================================= owner recovery


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "private"
    r.mkdir()
    log = r / "access.log"
    log.write_bytes(b'{"action":"earlier"}\n' * 3)
    log.chmod(0o600)
    return r


def _log(root: Path) -> Path:
    return root / "access.log"


def _blocked(root: Path, name: str) -> bool:
    return f"the R0 attempt '{name}' is unresolved (log not appended)" in forget.r0_blockers(root)


@needs_venv
def test_owner_recovery_of_an_attempt_folder_without_a_log(root):
    a = root / "r0-pending" / A
    a.mkdir(parents=True, mode=0o700)
    assert _blocked(root, A)
    with pytest.raises(SystemExit, match="missing"):
        r0_append.main([str(a), str(_log(root))])
    with pytest.raises(SystemExit, match="missing, a symlink"):
        r0_abort.record(a, "R0a", "mounts", 1, rec.new_attempt_nonce())
    assert not (a / "access.log").exists()  # the tools never create it

    # the documented procedure
    create = ["bash", "-c", CREATE_LOG, "_", str(a / "access.log")]
    assert subprocess.run(create).returncode == 0
    assert (a / "access.log").stat().st_mode & 0o777 == 0o600
    nonce = subprocess.run([PY, "-I", "-c", NEW_NONCE], capture_output=True, text=True).stdout
    r = _py(OPS / "r0_abort.py", a, "R0a", "recovered", "null", nonce.strip())
    assert r.returncode == 0, r.stderr
    assert access_log.read(a)[0]["details"]["exit_status"] is None  # never invented
    assert subprocess.run(create, capture_output=True).returncode != 0  # never over a log
    assert _blocked(root, A)
    assert r0_append.main([str(a), str(_log(root))]) == 0
    assert _verified(a, _log(root))
    assert not _blocked(root, A) and forget.r0_blockers(root) == []


def _unfinished(root: Path, *actions: str) -> tuple[Path, str]:
    a = root / "r0-pending" / A
    a.mkdir(parents=True)
    (a / "access.log").write_text("")
    nonce = rec.new_attempt_nonce()
    details = {"people": 3, "attempt_nonce": nonce, "step": "R0a"}
    access_log.record(a, "fusion-embed-mounts", split="train", details=details)
    for action in actions:
        access_log.record(a, action, split="train", details={"pipelines": 1})
    return a, nonce


@needs_venv
@pytest.mark.parametrize(
    "actions",
    [
        ("fusion-embed-start",),  # killed (SIGKILL) while the container ran
        (),  # killed after the mounts line, before or after Docker started
    ],
)
def test_owner_recovery_of_an_unfinished_log(root, actions):
    a, nonce = _unfinished(root, *actions)
    with pytest.raises(SystemExit, match="has not finished"):
        r0_append.main([str(a), str(_log(root))])
    assert _blocked(root, A)
    before = (a / "access.log").read_bytes()
    wrong = _py(OPS / "r0_abort.py", a, "R0a", "recovered", "null", rec.new_attempt_nonce())
    assert wrong.returncode == 1 and (a / "access.log").read_bytes() == before

    # the documented procedure: the nonce comes from the log's first line
    read = subprocess.run(
        [PY, "-I", "-c", LOG_NONCE, a / "access.log"], capture_output=True, text=True
    )
    assert read.stdout.strip() == nonce
    r = _py(OPS / "r0_abort.py", a, "R0a", "recovered", "null", read.stdout.strip())
    assert r.returncode == 0, r.stderr
    assert access_log.read(a)[-1]["details"]["stage"] == "recovered"
    assert r0_append.main([str(a), str(_log(root))]) == 0
    assert _verified(a, _log(root)) and forget.r0_blockers(root) == []


def test_a_mounts_stage_abort_after_a_start_line_is_refused(root):
    a, nonce = _unfinished(root, "fusion-embed-start")
    before = (a / "access.log").read_bytes()
    with pytest.raises(SystemExit, match="would not make an appendable"):
        r0_abort.record(a, "R0a", "mounts", 1, nonce)
    assert (a / "access.log").read_bytes() == before


def test_a_container_line_after_the_abort_stays_unresolved(root):
    """A container still running after the abort was recorded adds its end line:
    the log no longer has an accepted shape, so it fails closed for the owner."""
    a, nonce = _unfinished(root, "fusion-embed-start")
    r0_abort.record(a, "R0a", "run", 143, nonce)
    access_log.record(a, "fusion-embed-end", split="train", details={"stores": 1})
    with pytest.raises(SystemExit, match="missing, duplicated or out of order"):
        r0_append.main([str(a), str(_log(root))])
    with pytest.raises(SystemExit, match="would not make an appendable"):
        r0_abort.record(a, "R0a", "run", 1, nonce)
    assert _blocked(root, A)


# ======================================================================= step binding


def _finished(root: Path, folder: str, logged_step: str) -> Path:
    a = root / "r0-pending" / folder
    a.mkdir(parents=True)
    (a / "access.log").write_text("")
    details = {"people": 3, "attempt_nonce": rec.new_attempt_nonce(), "step": logged_step}
    access_log.record(a, "fusion-embed-mounts", split="train", details=details)
    access_log.record(a, "fusion-embed-start", split="train", details={"pipelines": 1})
    access_log.record(a, "fusion-embed-end", split="train", details={"stores": 1})
    return a


@pytest.mark.parametrize("folder, logged", [(B, "R0a"), (A, "R0b")])
def test_a_log_of_one_step_is_refused_in_the_other_steps_folder(root, folder, logged):
    a = _finished(root, folder, logged)
    data = (a / "access.log").read_bytes()
    assert rec.payload_problems(data, logged) == []  # valid for its own step
    assert rec.payload_problems(data, folder[:3]) == [
        "attempt log line 1 names no step or another step than this attempt"
    ]
    before = _log(root).read_bytes()
    with pytest.raises(SystemExit, match="another step than this attempt"):
        r0_append.main([str(a), str(_log(root))])
    assert _log(root).read_bytes() == before and _blocked(root, folder)


def test_a_moved_appended_log_does_not_verify_in_the_other_steps_folder(root):
    a = _finished(root, A, "R0a")
    assert r0_append.main([str(a), str(_log(root))]) == 0
    b = root / "r0-pending" / B
    b.mkdir()
    for name in ("access.log", "APPENDING", "APPENDED"):
        os.replace(a / name, b / name)
    intent = json.loads((b / "APPENDING").read_text())
    intent["attempt"] = B  # even with the folder name forged
    (b / "APPENDING").write_text(json.dumps(intent))
    assert rec.verify_appended(b, _log(root))
    assert _blocked(root, B) and _blocked(root, A)


@pytest.mark.parametrize(
    "details",
    [
        {"people": 3, "attempt_nonce": "g" * 32},  # no step (a pre-A115 mounts line)
        {"people": 3, "attempt_nonce": "g" * 32, "step": "R0c"},
        {"people": 3, "attempt_nonce": "g" * 32, "step": 7},
    ],
)
def test_a_mounts_line_without_a_valid_step_is_refused(details):
    line = {"action": "fusion-embed-mounts", "dataset_read": False, "split": "train"}
    end = {"action": "fusion-embed-end", "dataset_read": False, "split": "train"}
    data = b"".join(
        (json.dumps(e) + "\n").encode()
        for e in (
            {**line, "details": details},
            {**end, "action": "fusion-embed-start", "details": {}},
            {**end, "details": {}},
        )
    )
    for step in ("R0a", None):
        assert rec.payload_problems(data, step) == [
            "attempt log line 1 names no step or another step than this attempt"
        ]


def test_mounts_and_aborted_lines_must_name_the_same_step():
    def line(action, **details):
        entry = {"action": action, "dataset_read": False, "split": "train", "details": details}
        return (json.dumps(entry) + "\n").encode()

    data = line("fusion-embed-mounts", attempt_nonce="g" * 32, step="R0a") + line(
        "fusion-embed-aborted", step="R0b", stage="run", exit_status=1, attempt_nonce="g" * 32
    )
    assert rec.payload_problems(data) == ["the attempt log's lines name different steps"]


def test_the_mount_derivation_refuses_a_folder_that_is_not_an_attempt(tmp_path):
    other = tmp_path / "not-an-attempt"
    other.mkdir()
    (other / "access.log").write_text("")
    with pytest.raises(SystemExit, match="not an R0 attempt folder"):
        r0_mounts.mounts(tmp_path, other, tmp_path / "none", "0" * 64, rec.new_attempt_nonce())
    assert (other / "access.log").read_bytes() == b""


# ======================================================================= trailer nonce


@pytest.mark.parametrize("record", ["APPENDING", "APPENDED"])
def test_a_32_letter_trailer_nonce_is_refused(root, record):
    a = _finished(root, A, "R0a")
    assert r0_append.main([str(a), str(_log(root))]) == 0
    path = a / record
    data = json.loads(path.read_text())
    if record == "APPENDING":
        old = json.loads(data["trailer"])["details"]["nonce"]
        data["trailer"] = data["trailer"].replace(old, "g" * 32)
        problem = "APPENDED without a valid APPENDING"
    else:
        data["nonce"] = "g" * 32
        problem = "APPENDED is not a valid marker for this attempt"
    path.write_text(json.dumps(data))
    assert rec.verify_appended(a, _log(root)) == [problem]
    assert _blocked(root, A)


# ======================================================================= A116 stages

NONCE = "g" * 32


def _l(action, **details):
    entry = {"action": action, "dataset_read": False, "split": "train", "details": details}
    return (json.dumps(entry) + "\n").encode()


MOUNTS = _l("fusion-embed-mounts", attempt_nonce=NONCE, step="R0a")
START = _l("fusion-embed-start")
END = _l("fusion-embed-end")


def _ab(stage, status):
    return _l(
        "fusion-embed-aborted", step="R0a", stage=stage, exit_status=status, attempt_nonce=NONCE
    )


@pytest.mark.parametrize(
    "data",
    [
        _ab("interrupted", 143),
        _ab("recovered", None),
        MOUNTS + _ab("interrupted", 130),
        MOUNTS + _ab("recovered", None),
        MOUNTS + START + _ab("interrupted", 129),
        MOUNTS + START + _ab("recovered", None),
    ],
)
def test_interrupted_and_recovered_stages_are_accepted(data):
    assert rec.payload_problems(data, "R0a") == []


@pytest.mark.parametrize(
    "data",
    [
        _ab("recovered", 1),  # a recovered status is never a number
        _ab("recovered", 0),
        MOUNTS + START + _ab("recovered", 137),
        _ab("interrupted", None),  # interrupted carries the script's status
        _ab("interrupted", 0),
        MOUNTS + _ab("run", None),
        MOUNTS + START + END + _ab("interrupted", 143),  # never after a finished run
        MOUNTS + START + END + _ab("recovered", None),
        _ab("run", 1),  # a lone line is never a container failure
        MOUNTS + START + _ab("mounts", 1),
    ],
)
def test_invalid_stage_and_status_pairs_are_refused(data):
    assert rec.payload_problems(data, "R0a")


@pytest.mark.parametrize(
    "stage, status, match",
    [
        ("recovered", 1, "records no exit status"),
        ("interrupted", None, "not a failure status"),
        ("run", None, "not a failure status"),
        ("unknown", 1, "the stage is not one of"),
    ],
)
def test_the_abort_writer_enforces_stage_and_status(tmp_path, stage, status, match):
    a = tmp_path / A
    a.mkdir()
    (a / "access.log").write_text("")
    with pytest.raises(SystemExit, match=match):
        r0_abort.record(a, "R0a", stage, status, rec.new_attempt_nonce())
    assert (a / "access.log").read_bytes() == b""
    r = _py(OPS / "r0_abort.py", a, "R0a", "run", "null", rec.new_attempt_nonce())
    assert r.returncode == 1 and (a / "access.log").read_bytes() == b""


def test_recording_recovered_prints_the_container_reminder(tmp_path):
    a = tmp_path / A
    a.mkdir()
    (a / "access.log").write_text("")
    r = _py(OPS / "r0_abort.py", a, "R0a", "recovered", "null", rec.new_attempt_nonce())
    assert r.returncode == 0, r.stderr
    assert "REMINDER: record 'recovered' only after confirming" in r.stderr
    assert "bf-<mode>-<step>" in r.stderr and "has stopped" in r.stderr
    b = tmp_path / B
    b.mkdir()
    (b / "access.log").write_text("")
    r = _py(OPS / "r0_abort.py", b, "R0b", "mounts", 1, rec.new_attempt_nonce())
    assert r.returncode == 0 and "REMINDER" not in r.stderr


@pytest.mark.parametrize(
    "data, expected",
    [
        (MOUNTS + START + END, "ended"),
        (MOUNTS + START + _ab("run", 2), "aborted"),
        (MOUNTS + START + END + _ab("run", 2), "aborted"),
        (MOUNTS + START, "open"),
        (b"", "open"),
        (MOUNTS + START + _ab("run", 2) + END, "open"),  # invalid: never "ended"
    ],
)
def test_the_log_state_query_is_read_only(tmp_path, data, expected):
    a = tmp_path / A
    a.mkdir()
    (a / "access.log").write_bytes(data)
    assert r0_abort.state(a, "R0a") == expected
    r = _py(OPS / "r0_abort.py", "--state", a, "R0a")
    assert r.returncode == 0 and r.stdout.strip() == expected
    assert (a / "access.log").read_bytes() == data
    assert r0_abort.state(tmp_path / B, "R0b") == "open"  # no folder, no log


def test_the_mount_derivation_refuses_a_log_that_changed_before_its_line(tmp_path, monkeypatch):
    a = tmp_path / A
    a.mkdir()
    (a / "access.log").write_text("")
    real = r0_mounts._empty_log
    calls = []

    def changed_on_second_check(attempt):
        calls.append(1)
        if len(calls) == 2:  # an aborted line arrived while the crops were checked
            (Path(attempt) / "access.log").write_bytes(_ab("interrupted", 143))
        return real(attempt)

    monkeypatch.setattr(r0_mounts, "_empty_log", changed_on_second_check)
    monkeypatch.setattr(r0_mounts.x, "load_config", lambda *a: {"stores": {"crops": {}}})
    monkeypatch.setattr(r0_mounts.x, "union", lambda *a: ([], 0))
    monkeypatch.setattr(r0_mounts.x, "split_by_crop", lambda *a: ([], []))
    with pytest.raises(SystemExit, match="changed during mount derivation"):
        r0_mounts.mounts(tmp_path, a, tmp_path / "c", "0" * 64, rec.new_attempt_nonce())
    assert (a / "access.log").read_bytes() == _ab("interrupted", 143)  # no mounts line after it
