"""A120 (F2, F3): the restricted R1 step and its binding to the approved R0 attempts.
Synthetic files only; no Docker.

``r1_bind.py`` is tested on a synthetic private folder whose two R0 attempts are
appended with the real append tool. ``r1-step.sh real`` runs on a temporary copy
of ``src/bharatface`` and ``ops/r0`` (the repository is never written), with stubs
for ``docker``, ``timeout`` and ``pgrep`` first on PATH and ``HOME`` set to a
temporary folder holding a synthetic private folder - never the real one.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import pty
import select
import shutil
import subprocess
import sys
import termios
import threading
import time
from pathlib import Path

import pytest
import yaml
from test_r0_provenance import APPROVED, _copy_repo

from bharatface.privacy import access_log, r0_records

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops" / "r0"
PY = ROOT / ".venv" / "bin" / "python"
sys.path.insert(0, str(OPS))

import r0_abort  # noqa: E402
import r0_append  # noqa: E402
import r1_bind  # noqa: E402

CONFIG = ROOT / "src" / "bharatface" / "studies" / "plan_rq6_train.yaml"
CONFIG_SHA = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
CFG = yaml.safe_load(CONFIG.read_bytes())
A, B = "R0a-20261121T090000Z", "R0b-20261121T100000Z"
STEP_PIPE = {"R0a": "sface@scrfd", "R0b": "arcface_r50@scrfd"}

needs_venv = pytest.mark.skipif(not PY.exists(), reason="the runbook scripts use the .venv")


def _attempt(
    private: Path,
    name: str,
    *,
    aborted: bool = False,
    append: bool = True,
    pending: Path | None = None,
) -> Path:
    """An R0 attempt as r0-step.sh leaves it: log, result.json, gate.json; appended.
    ``pending`` is the attempt folder's parent (a rehearsal keeps it outside private)."""
    step = name[:3]
    pipeline = STEP_PIPE[step]
    a = (pending or private / "r0-pending") / name
    a.mkdir(parents=True, mode=0o700)
    (a / "access.log").write_text("")
    nonce = r0_records.new_attempt_nonce()
    access_log.record(
        a,
        "fusion-embed-mounts",
        split="train",
        details={"people": 3, "attempt_nonce": nonce, "step": step},
    )
    if aborted:
        assert r0_abort.main([str(a), step, "run", "99", nonce]) == 0
    else:
        for action in ("fusion-embed-start", "fusion-embed-end"):
            access_log.record(a, action, split="train", details={"people": 3})
    directory = CFG["stores"][pipeline]["directory"]
    store = private / "embeddings" / directory
    store.mkdir(parents=True, exist_ok=True)
    (store / "vectors.npy").write_bytes(f"vectors of {pipeline}".encode())
    (store / "index.parquet").write_bytes(b"index")
    hashes = {  # W-1: both files, as R0's store metadata and result record them
        "index_sha256": hashlib.sha256((store / "index.parquet").read_bytes()).hexdigest(),
        "vectors_sha256": hashlib.sha256((store / "vectors.npy").read_bytes()).hexdigest(),
    }
    (store / "meta.json").write_text(json.dumps(hashes))
    result = {"stores": {pipeline: {"directory": directory, **hashes}}}
    (a / "result.json").write_text(json.dumps(result))
    (a / "gate.json").write_text(json.dumps({"check": "passed", "pipeline": pipeline}))
    if append:
        assert r0_append.main([str(a), str(private / "access.log")]) == 0
    return a


def _private(top: Path) -> Path:
    """A synthetic private folder holding exactly R1's inputs, two appended attempts
    and an empty fusion/ folder - plus things R1 must never see."""
    private = top / "bharatface-private"
    private.mkdir(parents=True, mode=0o700)
    (private / "access.log").write_text("")
    (private / "access.log").chmod(0o600)
    for entry in CFG["lists"].values():
        for table in ("P1", "P2"):
            p = private / "protocols" / entry["directory"] / f"{table}.parquet"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(table.encode())
    (private / "quality").mkdir()
    for suffix in ("parquet", "json"):
        (private / "quality" / f"features-train.{suffix}").write_text("features")
    (private / "fusion").mkdir(mode=0o700)
    # never mounted for R1:
    (private / "protocols" / "val").mkdir()
    (private / "protocols" / "val" / "P1.parquet").write_bytes(b"validation")
    (private / "quality" / "features-val.parquet").write_text("validation features")
    (private / "crops").mkdir()
    (private / "splits.parquet").write_bytes(b"splits")
    _attempt(private, A)
    _attempt(private, B)
    return private


def _anchors(private: Path) -> list[tuple[str, str]]:
    """The owner's A120 anchors: (vectors, index) SHA-256 per store, SFace first."""
    out = []
    for p in ("sface@scrfd", "arcface_r50@scrfd"):
        store = private / "embeddings" / CFG["stores"][p]["directory"]
        out.append(
            tuple(
                hashlib.sha256((store / f).read_bytes()).hexdigest()
                for f in ("vectors.npy", "index.parquet")
            )
        )
    return out


def _env_anchors(anchors) -> str:
    """R1_APPROVED_STORES: SFACE_V:SFACE_I,ARCFACE_V:ARCFACE_I."""
    return ",".join(":".join(a) for a in anchors)


def _typed(anchors) -> list[str]:
    """What the owner types at the four hidden prompts: SFace vectors, SFace index,
    ArcFace vectors, ArcFace index (A135)."""
    return [h for pair in anchors for h in pair]


PROMPT = b"SHA-256 of "


class _Tty:
    """A pseudo-terminal that becomes the controlling terminal of a new session led
    by the started process, as the owner's own terminal is. Records everything the
    step writes to the terminal (``screen``)."""

    def __init__(self):
        self.master, self.slave = pty.openpty()
        self.screen = b""
        self._lock = threading.Lock()
        self._done = False
        self.final_echo = None
        self._thread = threading.Thread(target=self._drain, daemon=True)

    def preexec(self):
        os.setsid()
        fcntl.ioctl(self.slave, termios.TIOCSCTTY, 0)

    def start(self):
        self._thread.start()

    def _drain(self):
        while not self._done:
            r, _, _ = select.select([self.master], [], [], 0.05)
            if not r:
                continue
            try:
                data = os.read(self.master, 4096)
            except OSError:
                return
            if not data:
                return
            with self._lock:
                self.screen += data

    def prompts(self) -> int:
        with self._lock:
            return self.screen.count(PROMPT)

    def wait_prompt(self, n: int, proc, timeout=60.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.prompts() >= n:
                time.sleep(0.05)  # the read has started; echo is off by now
                return True
            if proc.poll() is not None:
                return False
            time.sleep(0.02)
        return False

    def type(self, data: bytes):
        os.write(self.master, data)

    def echo_on(self) -> bool:
        """Whether echo is on: now, or as it was when the run ended."""
        if self.final_echo is not None:
            return self.final_echo
        return bool(termios.tcgetattr(self.master)[3] & termios.ECHO)

    def close(self):
        try:
            self.final_echo = bool(termios.tcgetattr(self.master)[3] & termios.ECHO)
        except termios.error:
            self.final_echo = False
        self._done = True
        self._thread.join(timeout=2)
        for fd in (self.master, self.slave):
            with contextlib.suppress(OSError):
                os.close(fd)


def _run_tty(cmd, env, typed=None, action=None, wrapper=False, timeout=120):
    """Runs ``cmd`` as the leader of a new session whose controlling terminal is a
    pseudo-terminal, types each value of ``typed`` only once its prompt is shown,
    and returns (CompletedProcess, tty). ``action(tty, proc)`` replaces the typing
    (interruption tests). The step's stdout and stderr stay separate pipes."""
    tty = _Tty()
    if wrapper:  # a leader that is not the step; never exec'd away
        cmd = ["/bin/sh", "-c", '"$@"; exit $?', "wrapper", *cmd]
    p = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        preexec_fn=tty.preexec,
        pass_fds=(tty.slave,),
    )
    assert os.getpgid(p.pid) == p.pid != os.getpgid(0)  # its own group, not ours
    tty.start()
    out = {}

    def collect():
        out["o"], out["e"] = p.communicate()

    reader = threading.Thread(target=collect, daemon=True)
    reader.start()
    try:
        if action is not None:
            action(tty, p)
        elif typed:
            for i, value in enumerate(typed, 1):
                if not tty.wait_prompt(i, p):
                    break
                tty.type(value.encode() + b"\n")
        reader.join(timeout)
        if reader.is_alive():
            os.killpg(p.pid, 9)  # the group made for this run only
            reader.join(10)
            raise subprocess.TimeoutExpired(cmd, timeout)
    finally:
        tty.close()
    return subprocess.CompletedProcess(cmd, p.returncode, out.get("o", ""), out.get("e", "")), tty


def _bind(private: Path, attempts=(A, B), anchors=None):
    return r1_bind.bind(
        private,
        private / "r0-pending",
        CONFIG,
        CONFIG_SHA,
        list(attempts),
        list(anchors or _anchors(private)),
    )


# ======================================================================= r1_bind


def _specs(mounts: list[str]) -> list[str]:
    assert mounts[::2] == ["--mount"] * (len(mounts) // 2)
    return mounts[1::2]


def test_a_bound_r1_mounts_exactly_its_inputs_read_only(tmp_path):
    private = _private(tmp_path)
    specs = _specs(_bind(private))
    assert all(s.endswith(",readonly") for s in specs)
    dsts = sorted(s.split(",dst=")[1].removesuffix(",readonly") for s in specs)
    want = sorted(
        [f"/data/private/embeddings/{CFG['stores'][p]['directory']}" for p in STEP_PIPE.values()]
        + [
            f"/data/private/protocols/{e['directory']}/{t}.parquet"
            for e in CFG["lists"].values()
            for t in ("P1", "P2")
        ]
        + [
            "/data/private/quality/features-train.parquet",
            "/data/private/quality/features-train.json",
        ]
    )
    assert dsts == want  # 2 stores, 6 list tables, 2 feature files - nothing else
    joined = "\n".join(specs)
    for never in ("crops", "splits", "/val/", "features-val", "r0-pending", "access.log"):
        assert never not in joined


def _refuse(private, match, **kw):
    with pytest.raises(SystemExit, match=match):
        _bind(private, **kw)


SFACE_STORE = CFG["stores"]["sface@scrfd"]["directory"]
ARC_STORE = CFG["stores"]["arcface_r50@scrfd"]["directory"]


def _edit_json(path: Path, change) -> None:
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def test_matching_vectors_and_index_hashes_bind(tmp_path):
    """W-1: file == owner anchor == meta.json == result.json, for both files of both
    stores: R1 is bound."""
    private = _private(tmp_path)
    assert len(_specs(_bind(private))) == 10


def test_the_owner_anchor_must_match_the_store(tmp_path):
    private = _private(tmp_path)
    (sv, si), (av, ai) = _anchors(private)
    _refuse(private, "R0a store is not the one.*vectors hash", anchors=[(av, si), (av, ai)])
    _refuse(private, "R0b store is not the one.*index hash", anchors=[(sv, si), (av, "0" * 64)])
    for bad in ["x", (sv,), (sv, si, si), (sv, "x"), (sv, None), sv]:
        _refuse(private, "not two SHA-256 values", anchors=[bad, (av, ai)])


@pytest.mark.parametrize("file", ["vectors.npy", "index.parquet"])
def test_a_store_file_rebuilt_or_erased_after_the_gate_refuses(tmp_path, file):
    private = _private(tmp_path)
    anchors = _anchors(private)
    (private / "embeddings" / SFACE_STORE / file).write_bytes(b"rebuilt outside R0")
    what = file.split(".")[0]
    _refuse(private, f"R0a store is not the one.*{what} hash differs", anchors=anchors)


@pytest.mark.parametrize("key", ["vectors_sha256", "index_sha256"])
def test_the_store_metadata_must_agree(tmp_path, key):
    private = _private(tmp_path)
    _edit_json(
        private / "embeddings" / ARC_STORE / "meta.json", lambda m: m.update({key: "0" * 64})
    )
    _refuse(private, "R0b store is not the one")


@pytest.mark.parametrize("key", ["vectors_sha256", "index_sha256"])
def test_the_r0_result_must_agree(tmp_path, key):
    private = _private(tmp_path)
    result = private / "r0-pending" / A / "result.json"
    _edit_json(result, lambda r: r["stores"]["sface@scrfd"].update({key: "f" * 64}))
    _refuse(private, "R0a store is not the one")


@pytest.mark.parametrize("value", [None, "", "0" * 63, "A" * 64, 7, ["0" * 64]])
@pytest.mark.parametrize("where", ["result", "meta"])
def test_a_missing_or_malformed_index_hash_refuses(tmp_path, where, value):
    private = _private(tmp_path)
    if where == "result":
        path, label = private / "r0-pending" / A / "result.json", "R0 result"

        def change(r):
            r["stores"]["sface@scrfd"]["index_sha256"] = value
    else:
        path, label = private / "embeddings" / SFACE_STORE / "meta.json", "store metadata"

        def change(m):
            m["index_sha256"] = value

    _edit_json(path, change)
    _refuse(private, f"R0a {label} has no well-formed index_sha256")


def test_a_legacy_result_without_an_index_hash_is_refused(tmp_path):
    """W-1: a result.json from before R0 recorded index_sha256 never binds on the
    vectors alone, even if every vectors hash agrees."""
    private = _private(tmp_path)
    result = private / "r0-pending" / B / "result.json"
    _edit_json(result, lambda r: r["stores"]["arcface_r50@scrfd"].pop("index_sha256"))
    _refuse(private, "R0b R0 result has no well-formed index_sha256.*before W-1")


@pytest.mark.parametrize("stores", [{}, [], {"sface@scrfd": "x"}, None])
def test_a_result_without_its_store_entry_refuses(tmp_path, stores):
    private = _private(tmp_path)
    (private / "r0-pending" / A / "result.json").write_text(json.dumps({"stores": stores}))
    _refuse(private, "R0a result records no store for sface@scrfd")


def test_an_unappended_or_aborted_attempt_refuses(tmp_path):
    private = _private(tmp_path)
    late = "R0a-20261121T110000Z"
    _attempt(private, late, append=False)
    _refuse(private, "not verified as appended", attempts=(late, B))
    aborted = "R0a-20261121T120000Z"
    _attempt(private, aborted, aborted=True)
    _refuse(private, "did not end successfully", attempts=(aborted, B))


@pytest.mark.parametrize(
    "gate, match",
    [
        ({"check": "failed", "pipeline": "sface@scrfd"}, "gate did not pass"),
        ({"check": "passed", "pipeline": "arcface_r50@scrfd"}, "gate did not pass"),
        (None, "gate result is missing"),
    ],
)
def test_the_gate_must_have_passed_for_that_pipeline(tmp_path, gate, match):
    private = _private(tmp_path)
    path = private / "r0-pending" / A / "gate.json"
    if gate is None:
        path.unlink()
    else:
        path.write_text(json.dumps(gate))
    _refuse(private, match)


def test_attempts_must_be_named_for_their_steps_and_be_real_folders(tmp_path):
    private = _private(tmp_path)
    _refuse(private, "R0a attempt is not named", attempts=(B, A))
    link = "R0a-20261121T130000Z"
    (private / "r0-pending" / link).symlink_to(private / "r0-pending" / A)
    _refuse(private, "attempt folder is missing or a symlink", attempts=(link, B))


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda p: (p / "protocols/train-clean/P2.parquet").unlink(), "P2 table is missing"),
        (
            lambda p: (
                (p / "quality/features-train.json").unlink()
                or (p / "quality/features-train.json").symlink_to(p / "splits.parquet")
            ),
            "feature json file is missing or a symlink",
        ),
        (
            lambda p: (p / "embeddings/sface__scrfd__train/extra.tmp").write_bytes(b"x"),
            "does not hold exactly its three regular files",
        ),
    ],
)
def test_inputs_must_be_present_regular_files(tmp_path, change, match):
    private = _private(tmp_path)
    change(private)
    _refuse(private, match)


def test_a_path_that_would_change_a_mount_specification_refuses(tmp_path):
    private = _private(tmp_path / "a,b")  # a comma would end the src= field
    _refuse(private, "comma or a line break")


def test_the_configuration_hash_is_checked(tmp_path):
    private = _private(tmp_path)
    with pytest.raises(SystemExit, match="differs from the expected hash"):
        r1_bind.bind(private, private / "r0-pending", CONFIG, "0" * 64, [A, B], _anchors(private))


# ======================================================================= r1-step.sh real


def _line(action: str) -> str:
    return "echo '" + json.dumps({"action": action}) + '\' >> "$LOG"\n'


# The stub Docker models what W-B depends on: containers apart from their clients.
# T/containers holds one line per container: 'NAME STATE ID LABEL STARTED IMAGE'
# (STARTED 0 = never started). Lines written by a test may give only 'NAME STATE'
# (an unrelated or pre-existing container without this run's label).
#   create  records 'NAME created ID LABEL 0 IMAGE' and prints the ID; T/create-fails
#           (an exit status) fails it before anything exists; T/create-signal (a
#           signal name) signals the script first and then hangs like a client
#           still waiting; T/create-late (seconds) then makes the daemon finish
#           that create later, in a detached process that outlives the killed
#           client, as Docker's daemon does. T/create-label and T/create-image
#           override what the daemon records (another run's label, another image).
#   start   runs @START@ for that ID ($ID, $NAME, $LOG, $T); T/start-signal
#           signals the script before the start takes effect and hangs (the
#           container stays created); T/start-fails fails before any start.
#   kill    SIGINT to a running container: it logs fusion-fit-failed and exits
#           (--rm removes it), unless T/unstoppable exists. stop: same, no line.
#   rm      removes a created container, refuses a running one (as without -f);
#           T/rm-fails makes it fail; T/start-wins-at-rm: a late start reaches the
#           daemon first, so the container runs (fusion-fit-start logged) and rm is
#           refused; T/vanish-at-rm: the container is gone by the time rm arrives.
#           inspect prints name, label, image, status, StartedAt in the script's
#           format order.
#   T/create-late also applies with T/create-fails: the client reports a failure
#   although the daemon still finishes the create (W-B, MEDIUM-2).
#   T/cleanup-signal (a signal name): once the create or the start has failed, the
#   first label-filtered ps - the explicit clean-up - signals the step itself
#   once (a second Ctrl-C during the clean-up, MEDIUM-1).
#   T/cleanup-group-signal (a signal name): the same, but to the step's whole
#   process group (kill -s SIG -- -PGID), as a terminal's Ctrl-C reaches it; sent
#   only when the step leads its own group (T/group-signalled), else refused
#   (T/group-refused) - the test runner's group is never signalled.
#   T/<ps|inspect|rm>-times-out: after the create, that call exits 124, as
#   timeout(1) does when its bound expires (deterministic, no 20 s wait).
# The timeout stub records the script's own arguments in T/timeout-calls and runs
# the real timeout(1) with them unchanged, so a missing or wrong bound shows.
UP = 'set_state "$ID" running 1\n'
DOWN = 'drop "$ID"\n'  # the fit exited: --rm removes the container
FIT_OK = UP + _line("fusion-fit-start") + _line("fusion-fit-end") + DOWN
FIT_OK += "echo '{\"models\": {}}'\nexit 0"
FIT_FAILS = UP + _line("fusion-fit-start") + _line("fusion-fit-failed") + DOWN + "exit 3"
EXIT0_NO_END = UP + _line("fusion-fit-start") + DOWN + "exit 0"
# 'docker start' fails before the container starts: no fit line, the container
# stays created and never started.
START_FAILS = "echo 'a start-up error' >&2\nexit 1"


# A signal to the script mid-fit while the attached client never returns by itself.
def interrupted(sig: str = "TERM") -> str:
    return UP + _line("fusion-fit-start") + f"kill -{sig} $PPID\nexec /bin/sleep 30"


INTERRUPTED = interrupted("TERM")

DOCKER_STUB = r"""#!/bin/sh
T='@T@'
C="$T/containers"
echo "$*" >> "$T/docker-calls"
if [ "$1" = --context ]; then shift 2; fi
field() { awk -v id="$1" -v k="$2" '$3 == id { print $k }' "$C" 2>/dev/null; }
set_state() {  # ID STATE [STARTED]
  awk -v id="$1" -v st="$2" -v s="$3" '$3 == id { $2 = st; if (s != "") $5 = s } { print }' \
    "$C" > "$C.new" && mv "$C.new" "$C"
}
drop() { awk -v id="$1" '$3 != id' "$C" > "$C.new" && mv "$C.new" "$C"; }
fit_failed() { echo '{"action": "fusion-fit-failed"}' >> "$(cat "$T/logpath")"; }
signal_step() {
  # The step's own process, and nothing outside it: climb from this stub through
  # its ancestors (timeout, the step's command-substitution subshells) and stop at
  # the first parent that is not running the script. A process counts only when
  # its argv[1] IS .../ops/r0/r1-step.sh - never a shell whose command text merely
  # mentions it (such a shell may be the one that started the tests).
  p=$PPID; top=""
  while [ -n "$p" ] && [ "$p" -gt 1 ]; do
    a1=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n 2p)
    case "$a1" in
      */ops/r0/r1-step.sh) top=$p ;;
      *) [ -n "$top" ] && break ;;  # left the step's process tree
    esac
    p=$(sed 's/^.*) //' "/proc/$p/stat" 2>/dev/null | cut -d' ' -f2)
  done
  [ -n "$top" ] || return 0
  if [ "${2:-}" = group ]; then
    # As a terminal's Ctrl-C does, to the step's whole process group - but only
    # when the step leads a group of its own (started in a new session by the
    # test), never a group it shares with the test runner or a wrapper.
    pg=$(sed 's/^.*) //' "/proc/$top/stat" 2>/dev/null | cut -d' ' -f3)
    if [ -z "$pg" ] || [ "$pg" != "$top" ]; then echo "$top $pg" > "$T/group-refused"; return 0; fi
    # The marker only once the signal was delivered: a failed kill leaves it absent,
    # and the test asserting it fails. (This stub runs in timeout's own group.)
    kill -s "$1" -- "-$pg" && touch "$T/group-signalled"
  else
    kill -"$1" "$top"
  fi
}
times_out() { [ -f "$T/$1-times-out" ] && [ -f "$T/create-called" ]; }
case "$1" in
  image) echo "$5" ;;
  ps)
    [ -f "$T/ps-fails" ] && exit 1
    [ -f "$T/ps-fails-after-create" ] && [ -f "$T/create-called" ] && exit 1
    case "$*" in
      *label=bf.r1.run=*)
        times_out ps && exit 124
        if [ -f "$T/cleanup-signal" ] && [ -f "$T/cleanup-armed" ]; then
          sig=$(cat "$T/cleanup-signal"); rm -f "$T/cleanup-signal"; signal_step "$sig"
        fi
        if [ -f "$T/cleanup-group-signal" ] && [ -f "$T/cleanup-armed" ]; then
          sig=$(cat "$T/cleanup-group-signal"); rm -f "$T/cleanup-group-signal"
          signal_step "$sig" group
        fi ;;
    esac
    name=""; label=""; fmt=""; prev=""
    for a in "$@"; do
      case "$a" in
        name=*) name=$(printf '%s' "$a" | sed 's/^name=^\/?//; s/\$$//') ;;
        label=bf.r1.run=*) label=${a#label=bf.r1.run=} ;;
      esac
      [ "$prev" = --format ] && fmt="$a"
      prev="$a"
    done
    [ -f "$C" ] || exit 0
    awk -v n="$name" -v l="$label" -v f="$fmt" '$1 == n && (l == "" || $4 == l) {
      if (index(f, "{{.ID}}")) print $3, $2; else print $2 }' "$C"
    exit 0 ;;
  create)
    touch "$T/create-called"
    LOG=""; NAME=""; LABEL=""; IMAGE=""; prev=""
    for a in "$@"; do
      case "$a" in
        *,dst=/data/private/access.log) LOG=${a#type=bind,src=}; LOG=${LOG%%,dst=*} ;;
        sha256:*) IMAGE="$a" ;;
      esac
      [ "$prev" = --name ] && NAME="$a"
      [ "$prev" = --label ] && LABEL=${a#bf.r1.run=}
      prev="$a"
    done
    printf '%s' "$LOG" > "$T/logpath"
    [ -f "$T/create-label" ] && LABEL=$(cat "$T/create-label")
    [ -f "$T/create-image" ] && IMAGE=$(cat "$T/create-image")
    ID=$(printf '%s %s' "$LABEL" "$(cat "$T/create-count" 2>/dev/null)" | sha256sum | cut -c1-64)
    echo "x" >> "$T/create-count"
    if [ -f "$T/create-late" ] && { [ -f "$T/create-signal" ] || [ -f "$T/create-fails" ]; }; then
      late=$(cat "$T/create-late")  # the daemon finishes the create after the client is gone
      # Detached like the daemon: immune to the hang-up the step's terminal session
      # sends when the step (its leader) exits (A135: the step runs under a terminal).
      ( trap '' HUP; /bin/sleep "$late"; echo "$NAME created $ID $LABEL 0 $IMAGE" >> "$C" ) \
        < /dev/null > /dev/null 2>&1 &
    fi
    if [ -f "$T/create-fails" ]; then
      touch "$T/cleanup-armed"
      echo 'docker: Error response from daemon: Conflict. The container name is in use' >&2
      exit "$(cat "$T/create-fails")"
    fi
    if [ -f "$T/create-signal" ]; then
      kill -"$(cat "$T/create-signal")" $PPID
      exec /bin/sleep 30
    fi
    echo "$NAME created $ID $LABEL 0 $IMAGE" >> "$C"
    echo "$ID"
    exit 0 ;;
  start)
    for a in "$@"; do ID="$a"; done
    NAME=$(field "$ID" 1)
    [ -n "$NAME" ] || { echo "Error response from daemon: No such container: $ID" >&2; exit 1; }
    LOG=$(cat "$T/logpath")
    if [ -f "$T/start-signal" ]; then kill -"$(cat "$T/start-signal")" $PPID; exec /bin/sleep 30; fi
    if [ -f "$T/start-fails" ]; then
      touch "$T/cleanup-armed"; echo 'a start-up error' >&2; exit 1
    fi
@START@
  ;;
  inspect)
    times_out inspect && exit 124
    for a in "$@"; do ID="$a"; done
    NAME=$(field "$ID" 1)
    [ -n "$NAME" ] || { echo "Error: No such object: $ID" >&2; exit 1; }
    at="0001-01-01T00:00:00Z"; [ "$(field "$ID" 5)" = 1 ] && at="2026-11-22T08:00:00Z"
    echo "/$NAME $(field "$ID" 4) $(field "$ID" 6) $(field "$ID" 2) $at"
    exit 0 ;;
  rm)
    for a in "$@"; do ID="$a"; case "$a" in -f|--force) touch "$T/rm-force-used" ;; esac; done
    touch "$T/rm-called"
    times_out rm && exit 124
    [ -f "$T/rm-fails" ] && { echo 'Error response from daemon: removal failed' >&2; exit 1; }
    [ -f "$T/rm-lies" ] && exit 0  # reports success, the container stays
    if [ -f "$T/start-wins-at-rm" ] && [ "$(field "$ID" 2)" = created ]; then
      rm -f "$T/start-wins-at-rm"  # the late start was processed first: it runs now
      set_state "$ID" running 1
      echo '{"action": "fusion-fit-start"}' >> "$(cat "$T/logpath")"
      echo 'cannot remove a running container' >&2; exit 1
    fi
    if [ -f "$T/vanish-at-rm" ]; then
      drop "$ID"; echo "Error response from daemon: No such container: $ID" >&2; exit 1
    fi
    [ "$(field "$ID" 2)" = running ] && { echo 'cannot remove a running container' >&2; exit 1; }
    [ -n "$(field "$ID" 1)" ] || { echo "No such container: $ID" >&2; exit 1; }
    drop "$ID"
    exit 0 ;;
  kill|stop)  # one container, by its ID (the last argument)
    for a in "$@"; do ID="$a"; done
    touch "$T/$1-called"
    [ -f "$T/unstoppable" ] && exit 0
    if [ "$(field "$ID" 2)" = running ]; then
      [ "$1" = kill ] && fit_failed
      drop "$ID"
      exit 0
    fi
    echo "Error response from daemon: container $ID is not running" >&2
    exit 1 ;;
  *) exit 97 ;;
esac
"""


def _stubs(tmp_path: Path, run: str = FIT_OK, pgrep: str = "exit 1") -> Path:
    """docker (container state in T/containers, see above), timeout, pgrep and a
    fast sleep, first on PATH. ``run`` is the container body run by 'docker start'."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (stubs / "docker").write_text(DOCKER_STUB.replace("@T@", str(tmp_path)).replace("@START@", run))
    (stubs / "timeout").write_text(
        f'#!/bin/sh\necho "$*" >> "{tmp_path}/timeout-calls"\n'
        f'exec "{shutil.which("timeout")}" "$@"\n'
    )
    (stubs / "pgrep").write_text(f"#!/bin/sh\n{pgrep}\n")
    (stubs / "sleep").write_text("#!/bin/sh\nexec /bin/sleep 0.1\n")
    for f in stubs.iterdir():
        f.chmod(0o700)
    return stubs


def _create_call(calls: list[str]) -> list[str]:
    creates = [c.split() for c in calls if c.split()[2:3] == ["create"]]
    assert len(creates) == 1, calls
    return creates[0]


def _calls_of(calls: list[str], *verbs: str) -> list[list[str]]:
    return [c.split()[2:] for c in calls if c.split()[2:3] and c.split()[2] in verbs]


def _containers(tmp_path: Path) -> str:
    f = tmp_path / "containers"
    return f.read_text() if f.exists() else ""


def _label(r) -> str:
    """This run's label, as the step names it in its messages."""
    import re

    m = re.search(r"bf\.r1\.run=([0-9a-f]{32})", r.stderr)
    assert m, r.stderr
    return m.group(1)


def _r1(
    tmp_path: Path,
    repo: Path,
    anchor: str,
    run: str = FIT_OK,
    pgrep: str = "exit 1",
    session: str | None = None,
    typed: list[str] | None = None,
    mode: tuple[str, ...] = ("real",),
    action=None,
    keep_tty: bool = False,
    **env,
):
    """Runs ``r1-step.sh`` on a synthetic world under a pseudo-terminal (A135): the
    step leads a new session whose controlling terminal it is ('wrapped': a shell
    leads it instead), so the test runner's group is never the step's. ``typed``:
    the four values typed at the hidden prompts (default: the world's anchors)."""
    home = tmp_path / "home"
    private = home / "bharatface-private"
    if not private.exists():
        home.mkdir()
        _private(home)
    stubs = _stubs(tmp_path, run, pgrep) if not (tmp_path / "bin").exists() else tmp_path / "bin"
    full = {
        "PATH": f"{stubs}:/usr/bin:/bin",
        "HOME": str(home),
        "LANG": "C.UTF-8",
        "R0_IMAGE_ID": APPROVED,
        "R0_APPROVED_MANIFEST": anchor,
        "R1_ATTEMPTS": f"{A},{B}",
        **env,
    }
    full = {k: v for k, v in full.items() if v is not None}
    cmd = ["bash", str(repo / "ops" / "r0" / "r1-step.sh"), *mode]
    r, tty = _run_tty(
        cmd,
        full,
        typed=_typed(_anchors(private)) if typed is None else typed,
        action=action,
        wrapper=session == "wrapped",
    )
    calls_file = tmp_path / "docker-calls"
    calls = calls_file.read_text().splitlines() if calls_file.exists() else []
    if keep_tty:
        return r, calls, private, tty
    return r, calls, private


@pytest.fixture
def repo(tmp_path):
    repo, anchor = _copy_repo(tmp_path)
    (repo / ".venv").symlink_to(ROOT / ".venv")  # the host tools' interpreter
    return repo, anchor


@needs_venv
def test_a_bound_real_r1_runs_with_exactly_its_mounts(tmp_path, repo):
    repo, anchor = repo
    r, calls, private = _r1(tmp_path, repo, anchor)
    assert r.returncode == 0, r.stderr
    assert calls[0] == f"--context rootless image inspect --format {{{{.Id}}}} {APPROVED}"
    assert calls[1:3] == [  # W-2: no R1 container of either mode exists
        f"--context rootless ps --all --filter name=^/?{n}$ --format {{{{.State}}}}"
        for n in ("bf-real-R1", "bf-rehearsal-R1")
    ]
    run = _create_call(calls)
    assert run[:5] == ["--context", "rootless", "create", "--pull", "never"]
    assert run[-4:] == ["fit", "--split", "train", "--quiet"]  # fixed: no --lists/--bootstrap
    # W-B: this run's label on the container, then a start by its full ID
    label = run[run.index("--label") + 1]
    assert label.startswith("bf.r1.run=") and len(label) == len("bf.r1.run=") + 32
    (start,) = _calls_of(calls, "start")
    assert start[:2] == ["start", "--attach"] and len(start[2]) == 64
    assert not _calls_of(calls, "rm", "kill", "stop") and _containers(tmp_path) == ""
    assert run[-7:-4] == ["-m", "bharatface.cli", "fusion"] and APPROVED in run
    for flag in ("--rm", "--read-only", "--cap-drop", "no-new-privileges:true", "--network"):
        assert flag in run
    specs = [run[i + 1] for i, a in enumerate(run) if a == "--mount"]
    writable = [s for s in specs if not s.endswith(",readonly")]
    assert sorted(s.split(",dst=")[1] for s in writable) == [
        "/data/private/access.log",
        "/data/private/fusion",
    ]
    readonly = sorted(
        s.split(",dst=")[1].removesuffix(",readonly") for s in specs if s not in writable
    )
    # F-1: the code is src/bharatface alone, at /src/bharatface
    assert f"type=bind,src={repo}/src/bharatface,dst=/src/bharatface,readonly" in specs
    assert "/src/bharatface" in readonly and len(readonly) == 1 + 10  # code + ten inputs
    joined = " ".join(specs)
    for never in ("/data/dataset", "crops", "splits", "/val/", "features-val", "r0-pending"):
        assert never not in joined
    assert "/data/models" not in joined  # R1 reads no weights
    assert "next: the owner reviews" in r.stdout
    assert len(list((private / "fusion").glob("r1-result-*.json"))) == 1


@needs_venv
@pytest.mark.parametrize(
    "env, match",
    [
        ({"R1_ATTEMPTS": ""}, "set R1_ATTEMPTS"),
        ({"R1_ATTEMPTS": f"{B},{A}"}, "set R1_ATTEMPTS"),
        # A135: the old environment interface is refused, whatever it holds
        ({"R1_APPROVED_STORES": "abc,def"}, "R1_APPROVED_STORES is set"),
        (
            {"R1_APPROVED_STORES": f"{'a' * 64}:{'b' * 64},{'c' * 64}:{'d' * 64}"},
            "R1_APPROVED_STORES is set",
        ),
        ({"R1_APPROVED_STORES": ""}, "R1_APPROVED_STORES is set"),
        ({"R0_APPROVED_MANIFEST": "0" * 64}, "does not match the approved hash"),
        ({"DOCKER_HOST": ""}, "DOCKER_HOST is set"),
    ],
)
def test_r1_refuses_before_any_private_path_or_container(tmp_path, repo, env, match):
    repo, anchor = repo
    r, calls, _ = _r1(tmp_path, repo, anchor, **env)
    assert r.returncode == 1 and match in r.stderr, r.stderr
    assert not any(" run " in f" {c} " for c in calls)


@needs_venv
def test_an_unbound_store_starts_nothing(tmp_path, repo):
    repo, anchor = repo
    home = tmp_path / "home"
    home.mkdir()
    private = _private(home)
    sa, sb = _anchors(private)
    r, calls, _ = _r1(tmp_path, repo, anchor, typed=_typed([sb, sb]))
    assert r.returncode == 1 and "not bound to the approved R0 attempts" in r.stderr, r.stderr
    assert not any(" run " in f" {c} " for c in calls)


@needs_venv
def test_a_missing_output_folder_starts_nothing(tmp_path, repo):
    repo, anchor = repo
    home = tmp_path / "home"
    home.mkdir()
    private = _private(home)
    (private / "fusion").rmdir()
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 1 and "§14.11 Preparation" in r.stderr
    assert not any(" run " in f" {c} " for c in calls)


def _with_kept_model(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    private = _private(home)
    (private / "fusion" / "models").mkdir()
    (private / "fusion" / "models" / "kept.json").write_text("{}")
    return private


def _kept(private: Path) -> bool:
    return (private / "fusion" / "models" / "kept.json").read_text() == "{}"


@needs_venv
def test_a_failed_fit_keeps_its_exit_status_deletes_nothing_and_names_the_recovery(tmp_path, repo):
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    r, _, _ = _r1(tmp_path, repo, anchor, run=FIT_FAILS)
    assert r.returncode == 3, r.stderr  # Docker's own status, never re-typed
    assert "the fit failed (exit 3) and recorded fusion-fit-failed" in r.stderr
    assert "§14.11" in r.stderr and _kept(private)


@needs_venv
@pytest.mark.parametrize("failing, rc", [("create", 125), ("start", 1)])
def test_a_run_that_never_started_the_fit_is_not_called_a_fit_failure(tmp_path, repo, failing, rc):
    """W-2: Docker 125 at the create (a name conflict that appears after the check)
    or a start-up error writes no fit line, so it is reported as 'never started',
    with its status. A failed start leaves this run's container created and never
    started: it is removed by its ID and verified gone (W-B)."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    (tmp_path / f"{failing}-fails").write_text(str(rc))
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == rc, r.stderr
    assert "the fit never started" in r.stderr and "the fit wrote no model" in r.stderr
    assert "fusion-fit-failed" not in r.stderr and _kept(private)
    assert not (tmp_path / "rm-force-used").exists() and _containers(tmp_path) == ""
    if failing == "create":
        assert "Conflict" in r.stderr  # Docker's own error is passed through
        assert not _calls_of(calls, "start", "rm")  # nothing of this run existed
    else:
        (rm,) = _calls_of(calls, "rm")
        (start,) = _calls_of(calls, "start")
        assert rm == ["rm", start[2]]  # by the ID it created, never by name
        assert "was created but never started" in r.stderr


@needs_venv
@pytest.mark.parametrize(
    "run, kept",
    [
        (START_FAILS, "it is empty"),
        ("echo 'partial client output'\nexit 1", "it holds 22 bytes of Docker client output"),
    ],
)
def test_a_never_started_run_names_the_result_file_it_left_and_keeps_it(tmp_path, repo, run, kept):
    """W-C: the step makes fusion/r1-result-<UTC>.json before the launch, so the
    message names that file and what it holds; the file is kept as it is."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    r, _, _ = _r1(tmp_path, repo, anchor, run=run)
    assert r.returncode == 1, r.stderr
    (result,) = (private / "fusion").glob("r1-result-*.json")
    assert f"The only file this run made in fusion/ is {result}" in r.stderr
    assert kept in r.stderr and "kept, never deleted or overwritten" in r.stderr
    assert result.read_text() == ("" if run == START_FAILS else "partial client output\n")
    assert sorted(p.name for p in (private / "fusion").iterdir()) == ["models", result.name]
    assert "changed nothing" not in r.stderr


@needs_venv
def test_a_docker_failure_while_the_container_still_runs_is_never_classified(tmp_path, repo):
    """W-2: the client exits non-zero but the container is still up: a late line
    could change the outcome, so nothing is classified; the status is kept."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    run = UP + _line("fusion-fit-start") + "exit 7"  # the container line stays 'running'
    r, _, _ = _r1(tmp_path, repo, anchor, run=run)
    assert r.returncode == 7, r.stderr
    assert "Docker exited 7 but bf-real-R1 may still be running" in r.stderr
    assert "r1_bind.py --state" in r.stderr and "the fit" not in r.stderr and _kept(private)


@needs_venv
def test_docker_exit_0_without_an_end_line_is_ambiguous(tmp_path, repo):
    repo, anchor = repo
    r, _, _ = _r1(tmp_path, repo, anchor, run=EXIT0_NO_END)
    assert r.returncode == 1 and "did not log its end line (state: started)" in r.stderr
    assert "ambiguous R1" in r.stderr and "next: the owner reviews" not in r.stdout


@needs_venv
@pytest.mark.parametrize(
    "existing", ["bf-real-R1 running", "bf-rehearsal-R1 running", "bf-real-R1 created"]
)
def test_an_existing_r1_container_of_either_mode_starts_nothing(tmp_path, repo, existing):
    """W-2: any R1 container, real or rehearsal, in any state, refuses before the run,
    so a name conflict never reaches Docker and a running fit is never joined."""
    repo, anchor = repo
    (tmp_path / "containers").write_text(existing + "\n")
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 1 and "an R1 container" in r.stderr, r.stderr
    assert existing.split()[0] in r.stderr and "nothing was started" in r.stderr
    assert not any(c.split()[2:3] == ["run"] for c in calls)


@needs_venv
def test_a_docker_that_cannot_list_containers_starts_nothing(tmp_path, repo):
    repo, anchor = repo
    (tmp_path / "ps-fails").write_text("")
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 1 and "could not list the R1 containers" in r.stderr
    assert not any(c.split()[2:3] == ["run"] for c in calls)


@needs_venv
def test_a_running_rehearsal_process_starts_nothing(tmp_path, repo):
    repo, anchor = repo
    pgrep = 'case "$*" in *cli_rehearsal*) exit 0 ;; esac\nexit 1'
    r, calls, _ = _r1(tmp_path, repo, anchor, pgrep=pgrep)
    assert r.returncode == 1 and "a rehearsal BharatFace command is running" in r.stderr
    assert not any(c.split()[2:3] == ["run"] for c in calls)


@needs_venv
def test_an_interrupted_r1_stops_its_container_and_reports_what_the_fit_logged(tmp_path, repo):
    """W-2: TERM mid-fit: SIGINT to the container (it logs fusion-fit-failed), the
    container is confirmed stopped, then the state is reported with status 143."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    r, calls, _ = _r1(tmp_path, repo, anchor, run=INTERRUPTED)
    assert r.returncode == 143, r.stderr
    assert "R1 was interrupted (exit 143): the fit failed" in r.stderr
    (start,) = _calls_of(calls, "start")
    assert _calls_of(calls, "kill") == [["kill", "--signal", "INT", start[2]]]  # by its ID
    assert not (tmp_path / "stop-called").exists()  # SIGINT sufficed: no docker stop
    assert not _calls_of(calls, "rm") and _kept(private)


def _clean_up_calls(calls: list[str]) -> list[list[str]]:
    return [c.split() for c in calls if c.split()[2:3] in (["kill"], ["stop"], ["rm"])]


@needs_venv
def test_a_signal_while_the_container_runs_and_the_client_has_not_returned(tmp_path, repo):
    """W-B: the container started and the attached client never returns by itself;
    the client is ended first, then only this run's container is stopped (SIGINT);
    other containers, including one with a similar name, are never touched."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    others = "bf-real-R1x running\nunrelated running\nbf-real-R0a exited\n"
    (tmp_path / "containers").write_text(others)
    r, calls, _ = _r1(tmp_path, repo, anchor, run=INTERRUPTED)
    assert r.returncode == 143, r.stderr
    assert "R1 was interrupted (exit 143): the fit failed" in r.stderr
    assert (tmp_path / "containers").read_text() == others  # this run's line alone removed
    (start,) = _calls_of(calls, "start")
    assert [c[2:] for c in _clean_up_calls(calls)] == [["kill", "--signal", "INT", start[2]]]
    assert _kept(private)


def test_the_own_child_check_refuses_a_process_that_is_not_the_scripts_child():
    """W-B: the clean-up signals a client PID only if it is still this script's own
    child, so a PID reused by another process is never signalled."""
    script = (OPS / "r1-step.sh").read_text()
    body = script[
        script.index("own_child() {") : script.index("\n}\n", script.index("own_child() {")) + 3
    ]
    check = subprocess.run(
        [
            "bash",
            "-c",
            body
            + '/bin/sleep 5 & child=$!\nown_child "$child" && echo child-yes\n'
            + 'own_child "$PPID" || echo parent-no\nown_child 999999999 || echo gone-no\n'
            + 'kill "$child"',
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert check.stdout.split() == ["child-yes", "parent-no", "gone-no"], check.stderr


def test_the_own_child_check_survives_a_gone_process_under_set_e_in_the_exit_trap():
    """W-B: the clean-up runs in the EXIT trap under the script's set -euo pipefail,
    often after its client has already exited. Checking a gone PID must return
    'not a child' - never end the shell, which would skip the whole clean-up."""
    script = (OPS / "r1-step.sh").read_text()
    body = script[
        script.index("own_child() {") : script.index("\n}\n", script.index("own_child() {")) + 3
    ]
    check = subprocess.run(
        [
            "bash",
            "-c",
            "set -euo pipefail\n"
            + body
            + "on_exit() {\n"
            + "  own_child 999999999 || echo gone-no\n"
            + "  /bin/sleep 5 & c=$!\n"
            + '  own_child "$c" && echo child-yes\n'
            + '  kill "$c"\n'
            + "  echo clean-up-finished\n"
            + "}\n"
            + "trap on_exit EXIT\nexit 3\n",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert check.stdout.split() == ["gone-no", "child-yes", "clean-up-finished"], check.stderr
    assert check.returncode == 3


@needs_venv
def test_an_interrupted_r1_whose_container_will_not_stop_records_nothing(tmp_path, repo):
    """W-2: if the container survives SIGINT and a bounded docker stop, the step
    refuses to classify, keeps the status and names the owner recovery."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    (tmp_path / "unstoppable").write_text("")
    r, calls, _ = _r1(tmp_path, repo, anchor, run=INTERRUPTED)
    assert r.returncode == 143, r.stderr
    assert "bf-real-R1 may still exist or run" in r.stderr and "ambiguous R1" in r.stderr
    assert "r1_bind.py --state" in r.stderr  # how to classify it once it has stopped
    assert (tmp_path / "stop-called").exists()  # the bounded docker stop was tried
    (start,) = _calls_of(calls, "start")
    assert [c[2:] for c in _clean_up_calls(calls)] == [
        ["kill", "--signal", "INT", start[2]],
        ["stop", "--time", "30", start[2]],
    ]
    assert "was created but never started" not in r.stderr  # no clean-up claimed
    assert not _calls_of(calls, "rm")  # a running container is never removed
    assert _kept(private)


# ======================================================================= W-B late create

EXIT = {"INT": 130, "TERM": 143, "HUP": 129}


def _interrupt_create(tmp_path: Path, sig: str, late: float | None = None, **daemon) -> None:
    """The script is signalled while 'docker create' is in flight; with ``late`` the
    daemon still finishes that create ``late`` seconds after the client is gone."""
    (tmp_path / "create-signal").write_text(sig)
    if late is not None:
        (tmp_path / "create-late").write_text(str(late))
    for key, value in daemon.items():  # label=..., image=...: what the daemon records
        (tmp_path / f"create-{key}").write_text(value)


def _wait_for(predicate, seconds: float = 10.0) -> bool:
    import time

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.1)
    return predicate()


def _watch_calls(calls: list[str], nonce: str) -> list[list[str]]:
    return [c for c in _calls_of(calls, "ps") if f"label=bf.r1.run={nonce}" in c]


@needs_venv
@pytest.mark.parametrize("sig", sorted(EXIT))
def test_a_signal_before_the_create_lands_leaves_nothing_and_says_so_honestly(tmp_path, repo, sig):
    """W-B: the client is ended before the daemon has the create. The bounded watch
    finds nothing of this run's; the run is 'never started', nothing is removed or
    signalled, and the message names this run's label because a request already
    sent could still complete after the watch (not claimed impossible)."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    _interrupt_create(tmp_path, sig)
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == EXIT[sig], r.stderr
    assert f"R1 was interrupted (exit {EXIT[sig]}): the fit never started" in r.stderr
    assert "could still complete after the bounded watch" in r.stderr
    nonce = _label(r)
    assert f"bf.r1.run={nonce}" in _create_call(calls)  # the label the container would carry
    assert 15 <= len(_watch_calls(calls, nonce)) <= 17  # bounded: the watch, then settle
    assert not _calls_of(calls, "start", "rm", "kill", "stop")
    assert _containers(tmp_path) == "" and _kept(private)


@needs_venv
@pytest.mark.parametrize("sig", sorted(EXIT))
def test_a_container_created_after_the_interruption_is_found_and_removed_by_its_id(
    tmp_path, repo, sig
):
    """W-B, as observed in the rehearsal: the client is killed with a create in
    flight, and the daemon finishes it 0.3 s later. The watch finds the container
    by this run's label, proves it is this run's (name, label, image) and never
    started, removes it by its full ID without -f, and verifies it gone."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    _interrupt_create(tmp_path, sig, late=0.3)
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == EXIT[sig], r.stderr
    assert f"R1 was interrupted (exit {EXIT[sig]}): the fit never started" in r.stderr
    assert "was created but never started, so it ran nothing" in r.stderr
    assert "could still complete" not in r.stderr  # the late create was caught
    (rm,) = _calls_of(calls, "rm")
    assert len(rm) == 2 and len(rm[1]) == 64 and rm[1] in r.stderr  # full ID, no -f
    assert not (tmp_path / "rm-force-used").exists()
    assert not _calls_of(calls, "start", "kill", "stop")  # it never started
    assert _containers(tmp_path) == "" and _kept(private)
    assert "fusion-fit" not in (private / "access.log").read_text()


@needs_venv
def test_a_create_landing_after_the_watch_is_inert_labelled_and_blocks_the_next_run(tmp_path, repo):
    """W-B residual: a create the daemon finishes only after the bounded watch is
    not removed (the step has exited). It is created and never started - only the
    step starts a container, by its ID - and carries the label the step printed,
    so its ownership is provable; the next run refuses before any create."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    _interrupt_create(tmp_path, "INT", late=5)
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 130, r.stderr
    assert "could still complete after the bounded watch" in r.stderr
    nonce = _label(r)
    assert not _calls_of(calls, "rm", "start")
    assert _wait_for(lambda: _containers(tmp_path) != "", 10)
    name, state, _cid, label, started, _image = _containers(tmp_path).split()
    assert (name, state, label, started) == ("bf-real-R1", "created", nonce, "0")
    for f in ("create-signal", "create-late"):
        (tmp_path / f).unlink()
    subprocess.run(["/bin/sleep", "1.1"])  # a new result-file name
    r2, calls2, _ = _r1(tmp_path, repo, anchor)
    assert r2.returncode == 1 and "an R1 container (bf-real-R1: created) exists" in r2.stderr
    assert len(_calls_of(calls2, "create")) == 1  # the second run created nothing
    assert not _calls_of(calls2, "rm") and _kept(private)


@needs_venv
@pytest.mark.parametrize("sig", sorted(EXIT))
def test_a_signal_between_create_and_start_removes_the_never_started_container(tmp_path, repo, sig):
    """W-B: the container exists, the start has not taken effect when the signal
    arrives. Nothing ran; the container is removed by its ID, verified gone."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    (tmp_path / "start-signal").write_text(sig)
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == EXIT[sig], r.stderr
    assert f"R1 was interrupted (exit {EXIT[sig]}): the fit never started" in r.stderr
    assert "was created but never started" in r.stderr
    (start,) = _calls_of(calls, "start")
    assert _calls_of(calls, "rm") == [["rm", start[2]]]
    assert not _calls_of(calls, "kill", "stop") and not (tmp_path / "rm-force-used").exists()
    assert _containers(tmp_path) == "" and _kept(private)


@needs_venv
@pytest.mark.parametrize("sig", sorted(EXIT))
def test_a_signal_while_the_fit_runs_stops_only_this_container_and_reports_failed(
    tmp_path, repo, sig
):
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    r, calls, _ = _r1(tmp_path, repo, anchor, run=interrupted(sig))
    assert r.returncode == EXIT[sig], r.stderr
    assert f"R1 was interrupted (exit {EXIT[sig]}): the fit failed" in r.stderr
    (start,) = _calls_of(calls, "start")
    assert _calls_of(calls, "kill") == [["kill", "--signal", "INT", start[2]]]
    assert not _calls_of(calls, "rm")  # a container that ran is never removed by the step
    assert _containers(tmp_path) == "" and _kept(private)


@needs_venv
def test_a_removal_that_fails_is_bounded_and_never_reported_as_done(tmp_path, repo):
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    _interrupt_create(tmp_path, "INT", late=0.3)
    (tmp_path / "rm-fails").write_text("")
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 130, r.stderr
    assert "bf-real-R1 may still exist or run" in r.stderr and "ambiguous R1" in r.stderr
    assert "was created but never started" not in r.stderr  # no clean-up claimed
    rms = _calls_of(calls, "rm")
    assert 1 <= len(rms) <= 21 and all(len(c) == 2 for c in rms)  # bounded retries, by ID
    assert _containers(tmp_path).split()[1] == "created" and _kept(private)


@needs_venv
def test_a_removal_is_claimed_only_once_docker_no_longer_lists_the_container(tmp_path, repo):
    """'docker rm' reports success but the container is still listed: the step
    does not take the exit status as proof, keeps verifying (bounded) and, since
    the container remains, claims no clean-up and names the owner recovery."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    _interrupt_create(tmp_path, "INT", late=0.3)
    (tmp_path / "rm-lies").write_text("")
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 130, r.stderr
    assert "was created but never started" not in r.stderr  # no clean-up claimed
    assert "bf-real-R1 may still exist or run" in r.stderr and "ambiguous R1" in r.stderr
    assert 2 <= len(_calls_of(calls, "rm")) <= 21  # re-verified, bounded
    assert _containers(tmp_path).split()[1] == "created" and _kept(private)


@needs_venv
def test_docker_failing_during_the_clean_up_records_and_removes_nothing(tmp_path, repo):
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    _interrupt_create(tmp_path, "INT", late=0.3)
    (tmp_path / "ps-fails-after-create").write_text("")
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 130, r.stderr
    assert "while its container was being created" in r.stderr and "ambiguous R1" in r.stderr
    assert "could not tell" in r.stderr and "the fit never started" not in r.stderr
    assert not _calls_of(calls, "rm", "kill", "stop") and _kept(private)


@needs_venv
def test_a_late_container_with_another_runs_label_is_never_touched(tmp_path, repo):
    """A container named bf-real-R1 that the daemon creates in the window but that
    carries another label is not this run's: it is never inspected as ours,
    removed or signalled; unrelated and similarly named containers stay as they are."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    others = "bf-real-R1x created\nunrelated running\nbf-rehearsal-R1x exited\n"
    (tmp_path / "containers").write_text(others)
    _interrupt_create(tmp_path, "INT", late=0.3, label="f" * 32)
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 130, r.stderr
    assert "the fit never started" in r.stderr and "could still complete" in r.stderr
    assert not _calls_of(calls, "rm", "kill", "stop", "inspect", "start")
    assert _wait_for(lambda: "bf-real-R1 created" in _containers(tmp_path), 5)
    assert _containers(tmp_path).startswith(others)  # the others are untouched
    assert f" {'f' * 32} " in _containers(tmp_path) and _kept(private)


@needs_venv
@pytest.mark.parametrize("interrupted", [True, False])
def test_a_container_that_cannot_be_proven_this_runs_is_never_removed(tmp_path, repo, interrupted):
    """This run's label but another image: ownership is not proven, so the step
    removes nothing - whether the container appeared after an interruption or
    from an ordinary create - and names the owner recovery."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    if interrupted:
        _interrupt_create(tmp_path, "INT", late=0.3, image="sha256:" + "e" * 64)
    else:
        (tmp_path / "create-image").write_text("sha256:" + "e" * 64)
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == (130 if interrupted else 1), r.stderr
    assert "could not be proven to be this run's" in r.stderr and "ambiguous R1" in r.stderr
    assert not _calls_of(calls, "rm", "start", "kill", "stop")
    assert _wait_for(lambda: "bf-real-R1 created" in _containers(tmp_path), 5)
    assert "was created but never started" not in r.stderr and _kept(private)


@needs_venv
def test_repeated_interruptions_each_remove_only_their_own_container_then_a_fit_runs(
    tmp_path, repo
):
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    for sig in ("INT", "TERM"):
        _interrupt_create(tmp_path, sig, late=0.3)
        r, _, _ = _r1(tmp_path, repo, anchor)
        assert r.returncode == EXIT[sig] and "was created but never started" in r.stderr
        assert _containers(tmp_path) == ""
        subprocess.run(["/bin/sleep", "1.1"])  # a new result-file name
    for f in ("create-signal", "create-late"):
        (tmp_path / f).unlink()
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 0 and "next: the owner reviews" in r.stdout, r.stderr
    labels = [c[c.index("--label") + 1] for c in _calls_of(calls, "create")]
    assert len(labels) == 3 and len(set(labels)) == 3  # a fresh label per invocation
    rms = _calls_of(calls, "rm")
    assert len(rms) == 2 and rms[0][1] != rms[1][1]  # each run removed only its own
    assert _containers(tmp_path) == "" and _kept(private)


# ----------------------------------------------- MEDIUM-2: a failed create is watched too

OTHERS = "bf-real-R1x created\nunrelated running\nbf-rehearsal-R1x exited\n"


def _fail_create(tmp_path: Path, rc: int = 1, late: float | None = None) -> None:
    """'docker create' reports failure; with ``late`` the daemon still finishes
    the create it had accepted, ``late`` seconds afterwards."""
    (tmp_path / "create-fails").write_text(str(rc))
    if late is not None:
        (tmp_path / "create-late").write_text(str(late))


@needs_venv
def test_a_failed_create_with_no_container_is_watched_then_reported_never_started(tmp_path, repo):
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    (tmp_path / "containers").write_text(OTHERS)
    _fail_create(tmp_path)
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 1, r.stderr
    assert "the fit never started" in r.stderr
    assert "could still complete after the bounded watch" in r.stderr  # the honest residual
    nonce = _label(r)
    assert f"bf.r1.run={nonce}" in _create_call(calls)  # the label the message names
    assert 15 <= len(_watch_calls(calls, nonce)) <= 17  # the bounded watch ran
    assert not _calls_of(calls, "start", "rm", "kill", "stop", "inspect")
    assert _containers(tmp_path) == OTHERS and _kept(private)


@needs_venv
def test_a_failed_create_whose_container_arrives_within_the_watch_is_removed(tmp_path, repo):
    """MEDIUM-2: the client reports a failure, the daemon finishes the create 0.3 s
    later. The watch finds it by this run's label; it is proven this run's, never
    started, removed by its full ID without -f, and verified gone."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    (tmp_path / "containers").write_text(OTHERS)
    _fail_create(tmp_path, late=0.3)
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 1, r.stderr
    assert "the fit never started" in r.stderr
    assert "was created but never started, so it ran nothing" in r.stderr
    assert "could still complete" not in r.stderr  # the late create was caught
    (rm,) = _calls_of(calls, "rm")
    assert len(rm) == 2 and len(rm[1]) == 64 and rm[1] in r.stderr
    assert not (tmp_path / "rm-force-used").exists()
    assert not _calls_of(calls, "start", "kill", "stop")
    assert _containers(tmp_path) == OTHERS and _kept(private)  # only its own was removed


@needs_venv
def test_a_failed_create_whose_container_arrives_after_the_watch_is_inert_and_labelled(
    tmp_path, repo
):
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    _fail_create(tmp_path, late=5)
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 1, r.stderr
    assert "could still complete after the bounded watch" in r.stderr
    nonce = _label(r)
    assert not _calls_of(calls, "rm", "start")
    assert _wait_for(lambda: _containers(tmp_path) != "", 10)
    name, state, _cid, label, started, _image = _containers(tmp_path).split()
    assert (name, state, label, started) == ("bf-real-R1", "created", nonce, "0")
    (tmp_path / "create-fails").unlink()
    (tmp_path / "create-late").unlink()
    subprocess.run(["/bin/sleep", "1.1"])  # a new result-file name
    r2, calls2, _ = _r1(tmp_path, repo, anchor)
    assert r2.returncode == 1 and "an R1 container (bf-real-R1: created) exists" in r2.stderr
    assert len(_calls_of(calls2, "create")) == 1 and not _calls_of(calls2, "rm")
    assert _kept(private)


# ----------------------------------------- MEDIUM-1: a second signal during the clean-up


@needs_venv
@pytest.mark.parametrize("sig", sorted(EXIT))
def test_a_second_signal_cannot_cut_short_the_failed_create_clean_up(tmp_path, repo, sig):
    """The create failed and its container is arriving late; a signal to the step
    during the explicit clean-up is ignored, so the watch and settle finish: the
    container is removed and verified gone, and the status stays Docker's own."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    (tmp_path / "containers").write_text(OTHERS)
    _fail_create(tmp_path, late=0.3)
    (tmp_path / "cleanup-signal").write_text(sig)
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert not (tmp_path / "cleanup-signal").exists()  # the signal was delivered
    assert r.returncode == 1, r.stderr  # not 128 + signal: the clean-up was not cut short
    assert "was created but never started" in r.stderr and "the fit never started" in r.stderr
    (rm,) = _calls_of(calls, "rm")
    assert len(rm[1]) == 64 and _containers(tmp_path) == OTHERS and _kept(private)


@needs_venv
@pytest.mark.parametrize("sig", sorted(EXIT))
def test_a_second_signal_cannot_cut_short_the_failed_start_clean_up(tmp_path, repo, sig):
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    (tmp_path / "containers").write_text(OTHERS)
    (tmp_path / "start-fails").write_text("")
    (tmp_path / "cleanup-signal").write_text(sig)
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert not (tmp_path / "cleanup-signal").exists()  # the signal was delivered
    assert r.returncode == 1, r.stderr
    assert "was created but never started" in r.stderr and "the fit never started" in r.stderr
    (start,) = _calls_of(calls, "start")
    assert _calls_of(calls, "rm") == [["rm", start[2]]]
    assert _containers(tmp_path) == OTHERS and _kept(private)


@needs_venv
def test_a_successful_run_is_unchanged_and_needs_no_clean_up(tmp_path, repo):
    """The successful path is unchanged: the fit ends, no clean-up is needed, and
    the step prints its result; no rm, kill or stop is ever sent."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 0 and "next: the owner reviews" in r.stdout, r.stderr
    assert not _calls_of(calls, "rm", "kill", "stop") and _kept(private)


def test_source_order_restores_default_signals_only_after_the_post_start_clean_up():
    """A SOURCE-TEXT ordering check, not a behavioural one: it reads r1-step.sh and
    asserts the order of its statements after 'docker start' returns. It cannot
    observe a signal's disposition at run time. Asserted: signals are ignored
    before the EXIT trap is cleared (Low-1); default signals are restored exactly
    once in the script, only after the post-start settle and removal_note, and
    before the final explain."""
    lines = [s.strip() for s in (OPS / "r1-step.sh").read_text().splitlines()]
    start = next(i for i, s in enumerate(lines) if "start --attach" in s and not s.startswith("#"))
    after = lines[start:]

    def at(stmt: str) -> int:
        hits = [i for i, s in enumerate(after) if s.split("  #")[0].strip() == stmt]
        assert len(hits) == 1, (stmt, hits)
        return hits[0]

    assert sum(s.split("  #")[0].strip() == "trap - INT TERM HUP" for s in lines) == 1
    order = [
        "trap '' INT TERM HUP",
        "trap - EXIT",
        "if ! settle; then",
        "removal_note",
        "trap - INT TERM HUP",
        'explain "$RC" "R1: "',
    ]
    idx = [at(s) for s in order]
    assert idx == sorted(idx), dict(zip(order, idx, strict=True))


@needs_venv
@pytest.mark.parametrize("path", ["failed-create-late", "failed-create-none", "failed-start"])
def test_a_ctrl_c_to_the_steps_whole_process_group_cannot_cut_short_the_clean_up(
    tmp_path, repo, path
):
    """Low-2: a terminal's Ctrl-C reaches the whole foreground process group, not
    only the step. The group signal is sent during the clean-up's label-filtered
    'docker ps', when the group holds the step and its '$(ours)' command-substitution
    subshell (a subshell killed there would fail the watch); a 'sleep' is not
    running at that moment, so its survival is not tested here. The step runs in a
    new session it leads, so 'kill -s INT -- -PGID' reaches only this run's
    processes; the clean-up still finishes, only this run's never-started container
    is removed (by its full ID, no -f), and the recovery text is printed."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    (tmp_path / "containers").write_text(OTHERS)
    if path == "failed-start":
        (tmp_path / "start-fails").write_text("")
    else:
        _fail_create(tmp_path, late=0.3 if path == "failed-create-late" else None)
    (tmp_path / "cleanup-group-signal").write_text("INT")
    r, calls, _ = _r1(tmp_path, repo, anchor, session="lead")
    assert (tmp_path / "group-signalled").exists(), r.stderr  # the group signal was sent
    assert not (tmp_path / "group-refused").exists()
    assert r.returncode == 1, r.stderr  # Docker's status, not 130: nothing was cut short
    assert "the fit never started" in r.stderr
    if path == "failed-create-none":
        nonce = _label(r)
        assert 15 <= len(_watch_calls(calls, nonce)) <= 17  # the whole watch ran
        assert "could still complete after the bounded watch" in r.stderr
        assert f"--filter label=bf.r1.run={nonce}', then remove it by its ID" in r.stderr
        assert not _calls_of(calls, "rm")
    else:
        assert "was created but never started" in r.stderr
        (rm,) = _calls_of(calls, "rm")
        assert len(rm) == 2 and len(rm[1]) == 64 and rm[1] in r.stderr
    assert not (tmp_path / "rm-force-used").exists()
    assert not _calls_of(calls, "kill", "stop")
    assert _containers(tmp_path) == OTHERS and _kept(private)  # nothing unrelated touched


@needs_venv
def test_the_group_signal_is_refused_unless_the_step_leads_its_own_group(tmp_path, repo):
    """Harness safety for Low-2: when the step shares its group with another process
    (here a wrapper shell leading the new session), the stub refuses to signal that
    group at all; the clean-up then runs undisturbed. The test runner's group is
    never the step's in either mode."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    _fail_create(tmp_path, late=0.3)
    (tmp_path / "cleanup-group-signal").write_text("INT")
    r, calls, _ = _r1(tmp_path, repo, anchor, session="wrapped")
    step, group = (tmp_path / "group-refused").read_text().split()
    assert step != group and not (tmp_path / "group-signalled").exists()
    assert r.returncode == 1 and "was created but never started" in r.stderr, r.stderr
    assert _containers(tmp_path) == "" and _kept(private)


# Low-3: the bound every clean-up Docker call must run under ('timeout <bound> docker').
TIMEOUT_BOUNDS = {"ps": "-k 5 20", "inspect": "-k 5 20", "rm": "-k 5 20", "kill": "-k 5 20"}
TIMEOUT_BOUNDS["stop"] = "-k 5 40"  # docker stop --time 30, plus headroom


@needs_venv
@pytest.mark.parametrize("scenario", ["never-started", "will-not-stop"])
def test_every_clean_up_docker_call_runs_under_its_timeout_bound(tmp_path, repo, scenario):
    """Low-3: each ps, inspect, rm, kill and stop the stub Docker received was
    launched by timeout(1) with exactly its bound (the timeout stub records the
    script's own arguments). A call without its wrapper, or with another bound,
    fails here; create and start are deliberately unbounded (the fit's duration)."""
    repo, anchor = repo
    _with_kept_model(tmp_path)
    if scenario == "never-started":  # ps, inspect and rm
        _fail_create(tmp_path, late=0.3)
        r, calls, _ = _r1(tmp_path, repo, anchor)
        assert r.returncode == 1 and "was created but never started" in r.stderr, r.stderr
        need = {"ps", "inspect", "rm"}
    else:  # ps, inspect, kill and the bounded stop
        (tmp_path / "unstoppable").write_text("")
        r, calls, _ = _r1(tmp_path, repo, anchor, run=INTERRUPTED)
        assert r.returncode == 143 and (tmp_path / "stop-called").exists(), r.stderr
        need = {"ps", "inspect", "kill", "stop"}
    clean_up = [c for c in calls if c.split()[2:3] and c.split()[2] in TIMEOUT_BOUNDS]
    assert {c.split()[2] for c in clean_up} == need
    timed = (tmp_path / "timeout-calls").read_text().splitlines()
    under = [t for t in timed if t.split()[3:4] == ["docker"]]
    got = sorted(t for t in under if t.split()[6] in TIMEOUT_BOUNDS)
    want = sorted(f"{TIMEOUT_BOUNDS[c.split()[2]]} docker {c}" for c in clean_up)
    assert got == want  # every clean-up call, each under its own bound, and no other
    assert not [t for t in under if t.split()[6] in ("create", "start")]


# ------------------------------------------- races between clean-up and the daemon


@needs_venv
@pytest.mark.parametrize("sig", sorted(EXIT))
def test_a_late_start_that_wins_against_rm_is_stopped_never_removed(tmp_path, repo, sig):
    """The start request reached the daemon before the removal: rm (without -f)
    is refused for the now running container, and the next round stops it with
    SIGINT by its ID. The fit is classified from its own lines; nothing is
    claimed removed."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    (tmp_path / "start-signal").write_text(sig)
    (tmp_path / "start-wins-at-rm").write_text("")
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == EXIT[sig], r.stderr
    assert f"R1 was interrupted (exit {EXIT[sig]}): the fit failed" in r.stderr
    assert "was created but never started" not in r.stderr
    (start,) = _calls_of(calls, "start")
    assert _calls_of(calls, "rm") == [["rm", start[2]]]  # tried once, refused
    assert _calls_of(calls, "kill") == [["kill", "--signal", "INT", start[2]]]
    assert not (tmp_path / "rm-force-used").exists()
    assert _containers(tmp_path) == "" and _kept(private)


@needs_venv
def test_a_container_gone_between_inspect_and_rm_is_not_claimed_removed(tmp_path, repo):
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    (tmp_path / "start-signal").write_text("INT")
    (tmp_path / "vanish-at-rm").write_text("")
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 130, r.stderr
    assert "the fit never started" in r.stderr  # Docker no longer lists it: settled
    assert "was created but never started" not in r.stderr  # but not claimed as removed
    assert len(_calls_of(calls, "rm")) == 1 and _containers(tmp_path) == "" and _kept(private)


@needs_venv
@pytest.mark.parametrize("verb", ["ps", "inspect", "rm"])
def test_a_docker_call_that_times_out_during_the_clean_up_fails_closed(tmp_path, repo, verb):
    """timeout(1)'s exit 124 on a clean-up call: nothing is removed or claimed;
    the run is left for the owner with this run's label named."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    _interrupt_create(tmp_path, "INT", late=0.3)
    (tmp_path / f"{verb}-times-out").write_text("")
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 130, r.stderr
    assert "ambiguous R1" in r.stderr and "bf.r1.run=" in r.stderr
    assert "was created but never started" not in r.stderr and "the fit" not in r.stderr
    assert not _calls_of(calls, "kill", "stop", "start")
    assert len(_calls_of(calls, "rm")) <= 21  # bounded, even when every rm times out
    assert _wait_for(lambda: "bf-real-R1 created" in _containers(tmp_path), 5)
    assert _kept(private)


def test_the_stubs_signal_reaches_only_the_step_never_a_shell_that_names_it(tmp_path):
    """Test-harness safety: the stub signals the step's own process. A shell whose
    command text merely mentions ops/r0/r1-step.sh - such as the one that started
    the tests - is above the step and must never be signalled."""
    start = DOCKER_STUB.index("signal_step() {")
    body = DOCKER_STUB[start : DOCKER_STUB.index("\n}\n", start) + 3]
    (tmp_path / "probe.sh").write_text(body + "signal_step INT\n")
    step = tmp_path / "ops" / "r0" / "r1-step.sh"
    step.parent.mkdir(parents=True)
    step.write_text(
        f"trap 'echo got > \"{tmp_path}/step-signalled\"; exit 0' INT\n"
        f'( sh "{tmp_path}/probe.sh" ) &\nwait\n/bin/sleep 3\n'
    )
    decoy = (
        f"trap 'echo got > \"{tmp_path}/decoy-signalled\"' INT\n"
        f": this shell names ops/r0/r1-step.sh in its own command text\n"
        f'bash "{step}" real\n/bin/sleep 0.3\n'
    )
    r = subprocess.run(["bash", "-c", decoy], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "step-signalled").exists()  # the step got it
    assert not (tmp_path / "decoy-signalled").exists()  # the shell above it never did


# ======================================================================= F-1


@needs_venv
def test_a_stray_file_beside_the_package_never_reaches_the_r1_container(tmp_path, repo):
    """F-1: a src/json.py outside the manifest's scope passes the preflight, but R1's
    only code mount is src/bharatface, so the container cannot import it."""
    from test_r0_provenance import container_imports

    repo, anchor = repo
    (repo / "src" / "json.py").write_text("raise SystemExit('stray json.py imported')\n")
    r, calls, _ = _r1(tmp_path, repo, anchor)
    assert r.returncode == 0, r.stderr  # the manifest does not cover src/json.py ...
    run = _create_call(calls)
    specs = [run[i + 1] for i, a in enumerate(run) if a == "--mount"]
    seen = container_imports(specs, repo, tmp_path / "view")  # ... and it is not visible
    assert seen.returncode == 0, seen.stderr
    json_file, package = seen.stdout.split()
    assert "view" not in json_file and package.startswith(str(tmp_path / "view"))


# ======================================================================= W-2 log state


def _log(tmp_path: Path, *actions: str, tail: bytes = b"") -> tuple[Path, int]:
    log = tmp_path / "access.log"
    log.write_text('{"action":"earlier"}\n')
    offset = log.stat().st_size
    with open(log, "ab") as handle:
        for a in actions:
            handle.write(json.dumps({"action": a}).encode() + b"\n")
        handle.write(tail)
    return log, offset


@pytest.mark.parametrize(
    "actions, state",
    [
        ((), "none"),
        (("fusion-fit-start",), "started"),
        (("fusion-fit-start", "fusion-fit-end"), "ended"),
        (("fusion-fit-start", "fusion-fit-failed"), "failed"),
        (("fusion-fit-start", "fusion-fit-end", "fusion-fit-start"), "unknown"),
        (("forget",), "unknown"),  # another command wrote meanwhile
    ],
)
def test_the_fit_state_reads_only_this_runs_lines(tmp_path, actions, state):
    log, offset = _log(tmp_path, *actions)
    assert r1_bind.fit_state(log, offset) == state


def test_an_unreadable_or_moved_log_is_unknown(tmp_path):
    # a last line without its newline is still being written, even if it parses
    log, offset = _log(tmp_path, "fusion-fit-start", tail=b'{"action":"fusion-fit-end"}')
    assert r1_bind.fit_state(log, offset) == "unknown"
    # the offset must be a line start: here the earlier line had no newline, so
    # the run's first line was glued to it, although what follows parses
    glued = tmp_path / "glued.log"
    glued.write_bytes(b'{"action":"earlier"}')
    start = glued.stat().st_size
    with open(glued, "ab") as handle:
        handle.write(b'{"action":"fusion-fit-start"}\n{"action":"fusion-fit-end"}\n')
    assert r1_bind.fit_state(glued, start) == "unknown"
    log, offset = _log(tmp_path, "fusion-fit-start")
    assert r1_bind.fit_state(log, offset + 1) == "unknown"  # not at a line start
    assert r1_bind.fit_state(log, log.stat().st_size + 1) == "unknown"  # the log shrank
    link = tmp_path / "link.log"
    link.symlink_to(log)
    assert r1_bind.fit_state(link, offset) == "unknown"
    assert r1_bind.fit_state(tmp_path / "missing.log", 0) == "unknown"


def test_the_state_command_prints_one_word(tmp_path, capsys):
    log, offset = _log(tmp_path, "fusion-fit-start", "fusion-fit-failed")
    assert r1_bind.main(["--state", str(log), str(offset)]) == 0
    assert capsys.readouterr().out == "failed\n"
    with pytest.raises(SystemExit, match="usage"):
        r1_bind.main(["--state", str(log), "-1"])


def test_the_r1_scripts_parse():
    assert subprocess.run(["bash", "-n", str(OPS / "r1-step.sh")]).returncode == 0
    assert os.access(OPS / "r1_bind.py", os.R_OK)


# ======================================================================= r1-step.sh rehearsal


@needs_venv
def test_the_rehearsal_r1_runs_on_its_own_world_and_approves_nothing(tmp_path):
    """r1-step.sh rehearsal on a real rehearsal world (r0-rehearsal-setup.sh), after
    two appended, gated R0 attempts: it uses the rehearsal's own manifest, ignores
    the owner's anchor, mounts the swapped configuration and says it approves nothing."""
    w = tmp_path / "rehearsal"
    setup = ["--train", "12", "--val", "8", "--test", "4", "--punches", "4"]
    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("R0_", "R1_", "BF_", "DOCKER", "LD_"))
    }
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
    (private / "fusion").mkdir(mode=0o700)
    stubs = _stubs(tmp_path)
    image = "sha256:" + "0" * 64
    r, _tty = _run_tty(
        ["bash", str(OPS / "r1-step.sh"), "rehearsal"],
        {
            **clean,
            "PATH": f"{stubs}:{clean.get('PATH', '/usr/bin:/bin')}",
            "R0_REHEARSAL_DIR": str(w),
            "R0_IMAGE_ID": image,
            "R0_APPROVED_MANIFEST": "0" * 64,  # the owner's anchor is never read here
            "R1_ATTEMPTS": f"{A},{B}",
        },
        typed=_typed(_anchors(private)),
    )
    assert r.returncode == 0, r.stderr
    assert "REHEARSAL: synthetic world; code and image are NOT owner-approved" in r.stderr
    assert "REHEARSAL: this was not an approved R1 run" in r.stderr
    calls = (tmp_path / "docker-calls").read_text().splitlines()
    run = _create_call(calls)
    assert run[-6:] == [
        "/rehearsal/cli_rehearsal.py",
        "fusion",
        "fit",
        "--split",
        "train",
        "--quiet",
    ]
    assert f"type=bind,src={w / 'config.yaml'},dst=/rehearsal/config.yaml,readonly" in run
    assert not any(str(ROOT / "ops" / "r0" / "approved-code.sha256") in c for c in calls)
