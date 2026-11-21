"""A120 (F2, F3): the restricted R1 step and its binding to the approved R0 attempts.
Synthetic files only; no Docker.

``r1_bind.py`` is tested on a synthetic private folder whose two R0 attempts are
appended with the real append tool. ``r1-step.sh real`` runs on a temporary copy
of ``src/bharatface`` and ``ops/r0`` (the repository is never written), with stubs
for ``docker``, ``timeout`` and ``pgrep`` first on PATH and ``HOME`` set to a
temporary folder holding a synthetic private folder - never the real one.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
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


# Stub container bodies ($LOG: the host access.log the run mounts; $NAME; $T).
UP = 'echo "$NAME running" >> "$T/containers"\n'
DOWN = 'sed -i "/^$NAME /d" "$T/containers"\n'
FIT_OK = UP + _line("fusion-fit-start") + _line("fusion-fit-end") + DOWN
FIT_OK += "echo '{\"models\": {}}'\nexit 0"
FIT_FAILS = UP + _line("fusion-fit-start") + _line("fusion-fit-failed") + DOWN + "exit 3"
START_FAILS = "echo 'a start-up error' >&2\nexit 1"  # no container, no fit line
NAME_CONFLICT = (
    "echo 'docker: Error response from daemon: Conflict. The container name is in use' >&2\n"
    "exit 125"
)
EXIT0_NO_END = UP + _line("fusion-fit-start") + DOWN + "exit 0"
# TERM to the script mid-fit while the client stays attached (it never returns by
# itself). The container is modelled apart from the client, as in Docker: it
# outlives a killed client, and honours SIGINT (docker kill) by logging
# fusion-fit-failed and exiting - unless T/unstoppable exists.
INTERRUPTED = UP + _line("fusion-fit-start") + "kill -TERM $PPID\nexec /bin/sleep 30"
# W-B: the signal arrives at the launch itself, before the client has created the
# container; a client left alive would create and start it 0.5 s later.
LAUNCH_RACE = (
    "kill -TERM $PPID\n/bin/sleep 0.5\n" + UP + _line("fusion-fit-start") + "exec /bin/sleep 30"
)

DOCKER_STUB = r"""#!/bin/sh
T='@T@'
echo "$*" >> "$T/docker-calls"
if [ "$1" = --context ]; then shift 2; fi
case "$1" in
  image) echo "$5" ;;
  ps)
    [ -f "$T/ps-fails" ] && exit 1
    name=""
    for a in "$@"; do
      case "$a" in name=*) name=$(printf '%s' "$a" | sed 's/^name=^\/?//; s/\$$//') ;; esac
    done
    if [ -f "$T/containers" ]; then grep "^$name " "$T/containers" | cut -d' ' -f2; fi
    exit 0 ;;
  kill|stop)  # the named container only; the last argument is its name
    for a in "$@"; do target="$a"; done
    touch "$T/$1-called"
    [ -f "$T/unstoppable" ] && exit 0
    if grep -q "^$target running" "$T/containers" 2>/dev/null; then
      [ "$1" = kill ] && echo '{"action": "fusion-fit-failed"}' >> "$(cat "$T/logpath")"
      sed -i "/^$target /d" "$T/containers"
    fi
    exit 0 ;;
  run)
    LOG=""; NAME=""; prev=""
    for a in "$@"; do
      case "$a" in
        *,dst=/data/private/access.log) LOG=${a#type=bind,src=}; LOG=${LOG%%,dst=*} ;;
      esac
      [ "$prev" = --name ] && NAME="$a"
      prev="$a"
    done
    printf '%s' "$LOG" > "$T/logpath"
@RUN@
  ;;
  *) exit 97 ;;
esac
"""


def _stubs(tmp_path: Path, run: str = FIT_OK, pgrep: str = "exit 1") -> Path:
    """docker (with container state in T/containers: 'NAME STATE' lines), timeout,
    pgrep and a fast sleep, first on PATH."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (stubs / "docker").write_text(DOCKER_STUB.replace("@T@", str(tmp_path)).replace("@RUN@", run))
    (stubs / "timeout").write_text(
        f'#!/bin/sh\nshift 3\nexec "{shutil.which("timeout")}" -k 5 20 "$@"\n'
    )
    (stubs / "pgrep").write_text(f"#!/bin/sh\n{pgrep}\n")
    (stubs / "sleep").write_text("#!/bin/sh\nexec /bin/sleep 0.1\n")
    for f in stubs.iterdir():
        f.chmod(0o700)
    return stubs


def _run_call(calls: list[str]) -> list[str]:
    runs = [c.split() for c in calls if c.split()[2:3] == ["run"]]
    assert len(runs) == 1, calls
    return runs[0]


def _r1(tmp_path: Path, repo: Path, anchor: str, run: str = FIT_OK, pgrep: str = "exit 1", **env):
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
        "R1_APPROVED_STORES": _env_anchors(_anchors(private)),
        **env,
    }
    r = subprocess.run(
        ["bash", str(repo / "ops" / "r0" / "r1-step.sh"), "real"],
        capture_output=True,
        text=True,
        env=full,
        timeout=120,
    )
    calls_file = tmp_path / "docker-calls"
    calls = calls_file.read_text().splitlines() if calls_file.exists() else []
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
    run = _run_call(calls)
    assert run[:5] == ["--context", "rootless", "run", "--pull", "never"]
    assert run[-4:] == ["fit", "--split", "train", "--quiet"]  # fixed: no --lists/--bootstrap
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
        ({"R1_APPROVED_STORES": "abc,def"}, "set R1_APPROVED_STORES"),
        # W-1: the vectors-only format (before the index anchor) is refused
        ({"R1_APPROVED_STORES": f"{'a' * 64},{'b' * 64}"}, "set R1_APPROVED_STORES"),
        ({"R1_APPROVED_STORES": f"{'a' * 64}:{'b' * 64},{'c' * 64}"}, "set R1_APPROVED_STORES"),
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
    r, calls, _ = _r1(tmp_path, repo, anchor, R1_APPROVED_STORES=_env_anchors([sb, sb]))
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
@pytest.mark.parametrize("run, rc", [(NAME_CONFLICT, 125), (START_FAILS, 1)])
def test_a_run_that_never_started_the_fit_is_not_called_a_fit_failure(tmp_path, repo, run, rc):
    """W-2: Docker 125 (a name conflict that appears after the check) or a start-up
    error writes no fit line, so it is reported as 'never started', with its status."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    r, _, _ = _r1(tmp_path, repo, anchor, run=run)
    assert r.returncode == rc, r.stderr
    assert "the fit never started" in r.stderr and "the fit wrote no model" in r.stderr
    assert "fusion-fit-failed" not in r.stderr and _kept(private)
    if rc == 125:
        assert "Conflict" in r.stderr  # Docker's own error is passed through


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
    assert "--context rootless kill --signal INT bf-real-R1" in calls
    assert not (tmp_path / "stop-called").exists()  # SIGINT sufficed: no docker stop
    assert _kept(private)


def _clean_up_calls(calls: list[str]) -> list[list[str]]:
    return [c.split() for c in calls if c.split()[2:3] in (["kill"], ["stop"])]


@needs_venv
def test_a_signal_at_the_launch_leaves_no_untracked_container(tmp_path, repo):
    """W-B: the signal arrives as the client is launched, before it creates the
    container. The client (found through bash's $!, set by the launch itself) is
    ended first, so it never creates the container; the run is reported as never
    started, and nothing of this run's survives."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    r, calls, _ = _r1(tmp_path, repo, anchor, run=LAUNCH_RACE)
    assert r.returncode == 143, r.stderr
    assert "R1 was interrupted (exit 143): the fit never started" in r.stderr
    subprocess.run(["/bin/sleep", "1"])  # longer than a surviving client's 0.5 s delay
    containers = tmp_path / "containers"
    assert not containers.exists() or "bf-real-R1 " not in containers.read_text()
    log = private / "access.log"
    assert "fusion-fit-start" not in log.read_text()  # the client never got further
    for call in _clean_up_calls(calls):
        assert call[-1] == "bf-real-R1"  # only this run's container, by its name
    assert _kept(private)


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
    assert [c[2:] for c in _clean_up_calls(calls)] == [["kill", "--signal", "INT", "bf-real-R1"]]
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


@needs_venv
def test_an_interrupted_r1_whose_container_will_not_stop_records_nothing(tmp_path, repo):
    """W-2: if the container survives SIGINT and a bounded docker stop, the step
    refuses to classify, keeps the status and names the owner recovery."""
    repo, anchor = repo
    private = _with_kept_model(tmp_path)
    (tmp_path / "unstoppable").write_text("")
    r, calls, _ = _r1(tmp_path, repo, anchor, run=INTERRUPTED)
    assert r.returncode == 143, r.stderr
    assert "bf-real-R1 may still be running" in r.stderr and "ambiguous R1" in r.stderr
    assert "r1_bind.py --state" in r.stderr  # how to classify it once it has stopped
    assert (tmp_path / "stop-called").exists()  # the bounded docker stop was tried
    assert [c[2:] for c in _clean_up_calls(calls)] == [
        ["kill", "--signal", "INT", "bf-real-R1"],
        ["stop", "--time", "30", "bf-real-R1"],
    ]
    assert _kept(private)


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
    run = _run_call(calls)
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
        k: v for k, v in os.environ.items() if not k.startswith(("R0_", "R1_", "BF_", "DOCKER"))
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
    r = subprocess.run(
        ["bash", str(OPS / "r1-step.sh"), "rehearsal"],
        capture_output=True,
        text=True,
        env={
            **clean,
            "PATH": f"{stubs}:{clean.get('PATH', '/usr/bin:/bin')}",
            "R0_REHEARSAL_DIR": str(w),
            "R0_IMAGE_ID": image,
            "R0_APPROVED_MANIFEST": "0" * 64,  # the owner's anchor is never read here
            "R1_ATTEMPTS": f"{A},{B}",
            "R1_APPROVED_STORES": _env_anchors(_anchors(private)),
        },
        timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert "REHEARSAL: synthetic world; code and image are NOT owner-approved" in r.stderr
    assert "REHEARSAL: this was not an approved R1 run" in r.stderr
    calls = (tmp_path / "docker-calls").read_text().splitlines()
    run = calls[-1].split()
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
