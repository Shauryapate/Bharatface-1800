# Sourced by the R0 runbook scripts (docs/phases/PHASE_09_RQ6.md §14.10).
# Defines settings and helpers only; reads no private data.
set -euo pipefail
set -o noclobber
umask 077
export DOCKER_CONTEXT=rootless

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPTS/../.." && pwd)"
PY="$REPO/.venv/bin/python"
# A135: no host tool reads or writes bytecode. The prefix lies in procfs, where no
# one can create it, so no cache can exist there; hash-based caches are always
# checked. The host tools that need third-party libraries (numpy, pyarrow, PyYAML)
# still run from the .venv (A119 Limits).
NO_PYCACHE=(-B -X pycache_prefix=/proc/bf-no-pycache --check-hash-based-pycs always)
PYH=("$PY" -I "${NO_PYCACHE[@]}")
# A135: the binding check (r1_bind.py) uses the standard library alone and runs
# under the root-owned system interpreter, without site start-up code (-S).
PYSYS=(/usr/bin/python3.12 -I -S "${NO_PYCACHE[@]}")
REAL_H="$HOME/bharatface-private"
M="$HOME/bharatface-models"
APPROVED_CONFIG_SHA256=452944d854f320e2c647d2d7acb67403289072acb59a1fd5e77f12e658b6fd97
REAL_CONFIG="$REPO/src/bharatface/studies/plan_rq6_train.yaml"
# A119: the owner-approved lab image (`docker image inspect --format '{{.Id}}'`).
# Empty until the owner records it; a real step refuses while it is empty. This
# file is covered by the approved manifest, whose hash the owner holds outside
# the repository - so this value is anchored by that hash, not by itself.
APPROVED_IMAGE_ID="sha256:c17e1c7dbd649f835896aecb1cb821db0a0274601d75f023d2ba446454bf1f12"
MANIFEST_NAME=approved-code.sha256

HARDEN=(--rm --network none --read-only --tmpfs /tmp --cap-drop ALL
        --security-opt no-new-privileges:true --log-driver none
        --cpus 3 --memory 4g --memory-swap 4g)
# Only src/bharatface is mounted, at /src/bharatface: the image has no /src, so
# the PYTHONPATH folder holds that one package and nothing else. A stray file
# next to it on the host (src/json.py) is never visible to the container, where
# it would otherwise shadow the standard library (A119, F-1).
# PYTHONPYCACHEPREFIX: bytecode is read and written only under the container's
# empty /tmp, never from src/**/__pycache__, so the container runs exactly the
# source files the approved manifest covers (A119).
CODE=(--mount "type=bind,src=$REPO/src/bharatface,dst=/src/bharatface,readonly"
      -e PYTHONPATH=/src -e PYTHONPYCACHEPREFIX=/tmp/pycache)
ENV=(-e BF_PRIVATE_ROOT=/data/private -e BF_MODELS_ROOT=/data/models
     -e BF_MAX_WORKERS=3 -e BF_MEMORY_LIMIT_GB=4)
# A119: every Docker call names the rootless context itself (inspect, run, ps).
DOCKER=(docker --context rootless)

stop() { echo "STOP: $*" >&2; exit 1; }

# No other BharatFace command (a forget, the app, another step) may run alongside.
quiet_check() {
  if pgrep -u "$(id -u)" -f -- '(^|/)bharatface( |$)|bharatface\.cli|bharatface_api|r0_append\.py' >/dev/null; then
    stop "another BharatFace command is running (stop the review app with 'make down' and wait for other commands to finish; never kill an unidentified process; PHASE_09 §14.10 Preparation)"
  fi
}

# ----------------------------------------------------------- A119: code provenance
# The manifest covers every regular file under src/bharatface and ops/r0 except
# bytecode caches and the manifest itself. Only root-owned coreutils read it.

# Anything but a regular file or a folder there (a symlink, a FIFO) is refused.
# A135: so is any bytecode the manifest does not cover and Python could import: a
# .pyc outside a __pycache__ folder (a sourceless module), a __pycache__ that is not
# a folder, and anything in a __pycache__ but a regular file named
# <module>.cpython-312[.opt-N].pyc whose <module>.py sits next to that folder.
# (No host tool reads such caches any more - NO_PYCACHE - but the check keeps the
# tree free of anything that could be imported in their place.)
tree_problems() {  # $1 repository
  (cd "$1" && {
    /usr/bin/find src/bharatface ops/r0 -name __pycache__ -prune -o ! -type f ! -type d -print
    /usr/bin/find src/bharatface ops/r0 -name __pycache__ -prune -o -name '*.pyc' -print
    /usr/bin/find src/bharatface ops/r0 -name __pycache__ ! -type d -print
    local d e n
    while IFS= read -r -d '' d; do
      while IFS= read -r -d '' e; do
        n="${e##*/}"
        if [ -L "$e" ] || [ ! -f "$e" ] \
          || ! [[ "$n" =~ ^([A-Za-z_][A-Za-z0-9_]*)\.cpython-312(\.opt-[12])?\.pyc$ ]] \
          || [ ! -f "${d%/__pycache__}/${BASH_REMATCH[1]}.py" ]; then
          printf '%s\n' "$e"
        fi
      done < <(/usr/bin/find "$d" -mindepth 1 -print0)
    done < <(/usr/bin/find src/bharatface ops/r0 -name __pycache__ -type d -print0)
  })
}

manifest_files() {  # $1 repository; sorted repository-relative paths
  (cd "$1" && /usr/bin/find src/bharatface ops/r0 -name __pycache__ -prune -o \
    -type f ! -name '*.pyc' ! -path "ops/r0/$MANIFEST_NAME" -print | LC_ALL=C /usr/bin/sort)
}

write_manifest() {  # $1 repository  $2 output file (never overwritten: noclobber)
  [ -z "$(tree_problems "$1")" ] || stop "a symlink, other non-regular file or importable stray bytecode is in src/bharatface or ops/r0"
  local files
  files="$(manifest_files "$1")"
  [ -n "$files" ] || stop "no files to list"
  (cd "$1" && printf '%s\n' "$files" | /usr/bin/xargs -d '\n' /usr/bin/sha256sum --) > "$2"
}

# The anchor ($3) is the manifest's own SHA-256, supplied by the owner from a
# record kept outside the repository. Stops unless the manifest has that hash,
# lists exactly the files present, and every one of them is unchanged.
verify_manifest() {  # $1 repository  $2 manifest  $3 anchor
  [[ "$3" =~ ^[0-9a-f]{64}$ ]] || stop "set R0_APPROVED_MANIFEST to the approved manifest hash from your own record (A119)"
  [ -f "$2" ] && [ ! -L "$2" ] || stop "the code manifest is missing or a symlink (A119)"
  [ "$(/usr/bin/sha256sum < "$2" | /usr/bin/cut -d' ' -f1)" = "$3" ] \
    || stop "the code manifest does not match the approved hash (A119)"
  ! LC_ALL=C /usr/bin/grep -qvE '^[0-9a-f]{64}  [^\\]+$' "$2" || stop "the code manifest is malformed (A119)"
  [ -z "$(tree_problems "$1")" ] || stop "a symlink, other non-regular file or importable stray bytecode is in src/bharatface or ops/r0 (A119)"
  [ "$(/usr/bin/cut -c67- "$2")" = "$(manifest_files "$1")" ] \
    || stop "files were added to or removed from src/bharatface or ops/r0 since the manifest was made (A119)"
  (cd "$1" && /usr/bin/sha256sum --strict --check --quiet "$2") >&2 \
    || stop "a covered file differs from the approved manifest (A119)"
}

# A119: a real step (R0 or R1) proves its code and image before it reads any
# private path or starts anything. Sets MANIFEST and ANCHOR for the gate.
approved_preflight() {
  verify_manifest "$REPO" "$SCRIPTS/$MANIFEST_NAME" "${R0_APPROVED_MANIFEST:-}"
  [ -z "${DOCKER_HOST+set}" ] \
    || stop "DOCKER_HOST is set; unset it so that inspection and the run both use the rootless context (A119)"
  [[ "$APPROVED_IMAGE_ID" =~ ^sha256:[0-9a-f]{64}$ ]] || stop "no approved image ID is recorded in common.sh (A119)"
  [ "$R0_IMAGE_ID" = "$APPROVED_IMAGE_ID" ] || stop "R0_IMAGE_ID is not the approved image ID (A119)"
  verify_local_image "$APPROVED_IMAGE_ID"
  MANIFEST="$SCRIPTS/$MANIFEST_NAME"; ANCHOR="$R0_APPROVED_MANIFEST"
}

# A rehearsal checks the code against its own synthetic manifest (written by
# r0-rehearsal-setup.sh from the current tree): this proves the mechanism, never
# approval. It never reads the approved manifest or the approved image ID.
rehearsal_preflight() {  # $1 rehearsal folder
  [ -f "$1/manifest.sha256" ] || stop "the rehearsal folder has no manifest; make it with r0-rehearsal-setup.sh"
  MANIFEST="$1/$MANIFEST_NAME"; ANCHOR="$(cat "$1/manifest.sha256")"
  verify_manifest "$REPO" "$MANIFEST" "$ANCHOR"
  echo "REHEARSAL: synthetic world; code and image are NOT owner-approved (A119)" >&2
}

# The rehearsal folder named by R0_REHEARSAL_DIR, resolved; never inside the
# private folder or the repository. Its private/ and pending/ are real folders
# in it, never symlinks (to anywhere).
rehearsal_dir() {
  local w="${R0_REHEARSAL_DIR:-}" d
  [ -n "$w" ] && [ -d "$w" ] || stop "set R0_REHEARSAL_DIR to the folder made by r0-rehearsal-setup.sh"
  w="$(realpath "$w")"
  case "$w/" in
    "$(realpath -m "$REAL_H")/"*|"$REPO/"*) stop "the rehearsal folder is inside the private folder or the repository" ;;
  esac
  for d in private pending; do
    [ -d "$w/$d" ] && [ ! -L "$w/$d" ] \
      || stop "the rehearsal folder's $d/ is missing or a symlink; make the folder with r0-rehearsal-setup.sh"
  done
  printf '%s\n' "$w"
}

# The image ID Docker reports for $1, bounded; stops on a failure, a timeout or
# anything but exactly one well-formed ID equal to $1.
verify_local_image() {  # $1 image ID
  local got
  got="$(timeout -k 5 20 "${DOCKER[@]}" image inspect --format '{{.Id}}' "$1")" \
    || stop "docker image inspect failed or timed out; nothing was started (A119)"
  [[ "$got" =~ ^sha256:[0-9a-f]{64}$ ]] && [ "$got" = "$1" ] \
    || stop "the local image is not exactly $1; nothing was started (A119)"
}

# The three pinned training P1 tables of a private root, read-only.
p1_mounts() {
  P1=()
  local l
  for l in train train-clean train-clean-sface; do
    P1+=(--mount "type=bind,src=$1/protocols/$l/P1.parquet,dst=/data/private/protocols/$l/P1.parquet,readonly")
  done
}

# Training-only crop mounts, kept in memory only.
#   $1 root  $2 attempt  $3 config  $4 config sha  $5 attempt nonce (A114)
# Returns non-zero on failure (the caller records an aborted line, A114).
# A116/A117: MOUNTS_PID and MOUNTS_FD name the running derivation (exec: the PID
# is r0_mounts.py itself), so an interruption can stop it before recording.
derive_mounts() {
  exec {MOUNTS_FD}< <(cd / && exec "${PYH[@]}" "$SCRIPTS/r0_mounts.py" "$1" "$2" "$3" "$4" "$5")
  MOUNTS_PID=$!
  readarray -t -u "$MOUNTS_FD" CROP_MOUNTS
  exec {MOUNTS_FD}<&-
  local status=0
  wait "$MOUNTS_PID" || status=$?
  MOUNTS_PID="" MOUNTS_FD=""
  (( status == 0 )) || { echo "mount derivation failed" >&2; return 1; }
  local n=${#CROP_MOUNTS[@]}
  (( n > 0 )) || { echo "mount derivation failed" >&2; return 1; }
  local last=${CROP_MOUNTS[n-1]}
  [[ $last == "END "* ]] || { echo "mount derivation failed" >&2; return 1; }
  unset "CROP_MOUNTS[n-1]"
  (( ${#CROP_MOUNTS[@]} == 2 * ${last#END } )) || { echo "mount count mismatch" >&2; return 1; }
}
