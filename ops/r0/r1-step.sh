#!/usr/bin/env bash
# R1 (fusion fit) through the real CLI with only its inputs mounted (PHASE_09 §14.11, A120).
#   R0_IMAGE_ID=sha256:... R0_APPROVED_MANIFEST=<A119 anchor> \
#   R1_ATTEMPTS=<R0a attempt folder>,<R0b attempt folder> \
#   R1_APPROVED_STORES=<SFace vectors>:<SFace index>,<ArcFace vectors>:<ArcFace index> \
#   r1-step.sh real                      (each a SHA-256: vectors.npy, index.parquet; W-1)
#   (the same with R0_REHEARSAL_DIR=/path and 'rehearsal' after both R0 rehearsal steps)
# Needs the owner's approval. Never deletes, overwrites or retries anything. The fit
# command is fixed: every list, the plan's bootstrap (no --lists, --bootstrap, --seed).
source "$(dirname "$0")/common.sh"
[[ "${R0_IMAGE_ID:-}" =~ ^sha256:[0-9a-f]{64}$ ]] \
  || stop "set R0_IMAGE_ID to the image ID recorded in A119 (docs/04_DECISIONS.md); a rehearsal takes any local image ID"
[[ "${R1_ATTEMPTS:-}" =~ ^(R0a-[0-9]{8}T[0-9]{6}Z),(R0b-[0-9]{8}T[0-9]{6}Z)$ ]] \
  || stop "set R1_ATTEMPTS to the R0a and R0b attempt folder names recorded in A120 (R0a-...,R0b-...)"
A="${BASH_REMATCH[1]}"; B="${BASH_REMATCH[2]}"
# W-1: per store, the vectors and the index hash: SFACE_V:SFACE_I,ARCFACE_V:ARCFACE_I
[[ "${R1_APPROVED_STORES:-}" =~ ^([0-9a-f]{64}:[0-9a-f]{64}),([0-9a-f]{64}:[0-9a-f]{64})$ ]] \
  || stop "set R1_APPROVED_STORES to <SFace vectors>:<SFace index>,<ArcFace vectors>:<ArcFace index> SHA-256 values from your own record (A120)"
SA="${BASH_REMATCH[1]}"; SB="${BASH_REMATCH[2]}"

# A119: the same approval and the same checks as R0, before any private path.
case "${1:-}" in
  real)
    approved_preflight
    H="$REAL_H"; CONFIG="$REAL_CONFIG"; CONFIG_SHA="$APPROVED_CONFIG_SHA256"; P="$H/r0-pending"
    RUN=(python -P -m bharatface.cli); EXTRA=() ;;
  rehearsal)
    W="$(rehearsal_dir)" || exit 1
    rehearsal_preflight "$W"
    H="$W/private"; CONFIG="$W/config.yaml"; CONFIG_SHA="$(cat "$W/config.sha256")"; P="$W/pending"
    RUN=(python -P /rehearsal/cli_rehearsal.py)
    EXTRA=(--mount "type=bind,src=$SCRIPTS/cli_rehearsal.py,dst=/rehearsal/cli_rehearsal.py,readonly"
           --mount "type=bind,src=$CONFIG,dst=/rehearsal/config.yaml,readonly") ;;
  *) stop "usage: $0 real|rehearsal" ;;
esac

[ "$(/usr/bin/sha256sum < "$CONFIG" | /usr/bin/cut -d' ' -f1)" = "$CONFIG_SHA" ] || stop "training configuration hash"
F="$H/fusion"; LOG="$H/access.log"
[ -d "$F" ] && [ ! -L "$F" ] \
  || stop "the output folder $F is missing or a symlink (see PHASE_09 §14.11 Preparation)"
[ -f "$LOG" ] && [ ! -L "$LOG" ] || stop "access.log is missing, a symlink or not a regular file"
quiet_check  # also refuses while an earlier real R1 container still runs (its CLI is visible)
# W-2: a rehearsal container runs cli_rehearsal.py, which quiet_check does not match.
if pgrep -u "$(id -u)" -f -- 'cli_rehearsal\.py' >/dev/null; then
  stop "a rehearsal BharatFace command is running; wait for it to finish (PHASE_09 §14.11 Preparation)"
fi
if [ "$1" = rehearsal ]; then  # the image must exist; it is not compared with A119
  verify_local_image "$R0_IMAGE_ID"
fi

# F3: both stores must be the ones the approved R0 attempts built and the owner
# anchored; only then are R1's read-only input mounts printed.
BIND="$(cd / && "$PY" -I "$SCRIPTS/r1_bind.py" "$H" "$P" "$CONFIG" "$CONFIG_SHA" "$A" "$B" "$SA" "$SB")" \
  || stop "R1 is not bound to the approved R0 attempts and stores; nothing was started (A120)"
readarray -t R1_MOUNTS <<< "$BIND"
n=${#R1_MOUNTS[@]}
last="${R1_MOUNTS[n-1]}"
[[ "$last" =~ ^END\ ([0-9]+)$ ]] || stop "the R1 mount list is malformed; nothing was started"
unset "R1_MOUNTS[n-1]"
(( ${#R1_MOUNTS[@]} == 2 * BASH_REMATCH[1] )) || stop "the R1 mount count does not match; nothing was started"

# ------------------------------------------------- W-2: container lifecycle
NAME="bf-$1-R1"
R1_NAMES=(bf-real-R1 bf-rehearsal-R1)
RECOVERY="owner recovery 'ambiguous R1' (PHASE_09 §14.11): no erasure, no rerun until resolved"

# The states of every container named $1 (any state), bounded; non-zero if Docker
# fails or times out.
container_states() {
  timeout -k 5 20 "${DOCKER[@]}" ps --all --filter "name=^/?$1\$" --format '{{.State}}'
}
# 0 only if Docker answers within the bound and no container named $NAME exists or
# each one has stopped; 1 if one may still run, or Docker fails or times out.
container_stopped() {
  local states s
  states="$(container_states "$NAME")" || return 1
  for s in $states; do
    case "$s" in exited|dead|removing) ;; *) return 1 ;; esac
  done
  return 0
}
# Up to $1 checks two seconds apart (bounded).
wait_stopped() {
  local i
  for (( i = 0; i < $1; i++ )); do
    container_stopped && return 0
    sleep 2
  done
  return 1
}

# No R1 container of either mode may exist in any state, so a name conflict is
# refused here and a running fit is never joined.
for c in "${R1_NAMES[@]}"; do
  states="$(container_states "$c")" \
    || stop "Docker could not list the R1 containers within the bound; nothing was started (fail closed)"
  [ -z "$states" ] \
    || stop "an R1 container ($c: $(echo $states)) exists; nothing was started. Wait until it has stopped, then resolve its run first; $RECOVERY"
done

STATE_CMD=""
fit_state() {  # none | started | ended | failed | unknown (only this run's lines)
  (cd / && "$PY" -I "$SCRIPTS/r1_bind.py" --state "$LOG" "$OFFSET") 2>/dev/null || echo unknown
}
# Exits with $1 (Docker's or the interruption's status) after naming what happened;
# returns only when the fit ended and Docker exited 0.
explain() {  # $1 status  $2 prefix
  local rc=$1 st
  st="$(fit_state)"
  if (( rc == 0 )); then
    [ "$st" = ended ] && return 0
    echo "STOP: $2Docker exited 0 but the fit did not log its end line (state: $st); $RECOVERY" >&2
    exit 1
  fi
  case "$st" in
    none)  # W-C: the step itself made $OUT before the launch; it is kept as it is
      local kept
      if [ -s "$OUT" ]; then kept="it holds $(/usr/bin/stat -c %s -- "$OUT") bytes of Docker client output, possibly partial"
      elif [ -e "$OUT" ]; then kept="it is empty"
      else kept="it was not created"; fi
      echo "STOP: $2the fit never started (Docker exit $rc: 125 is a Docker error such as a container-name conflict or a missing image; 126/127 the command could not run; otherwise a start-up error before the fit). No fusion-fit line was written, so the fit wrote no model and no proposal. The only file this run made in fusion/ is $OUT, which the step created before the launch: $kept. It is kept, never deleted or overwritten, and nothing reads it. Fix the cause, then rerun." >&2 ;;
    failed) echo "STOP: $2the fit failed (exit $rc) and recorded fusion-fit-failed; output in $OUT. Nothing was deleted. Follow PHASE_09 §14.11 (R1 recovery); never delete or overwrite a frozen model or the proposal." >&2 ;;
    started) echo "STOP: $2the fit started but logged no end or failed line (exit $rc; the container was killed?); $RECOVERY" >&2 ;;
    *) echo "STOP: $2this run's access.log lines cannot be classified (state: $st, exit $rc); $RECOVERY" >&2 ;;
  esac
  exit "$rc"
}

# 0 if PID $1 is still this script's own child (its parent is $$), so that a PID
# the kernel has reused for another process is never signalled.
own_child() {
  local s
  { s="$(< "/proc/$1/stat")"; } 2>/dev/null || return 1
  s="${s##*) }"  # the fields after the command name: state, parent, ...
  read -r _ s _ <<< "$s"
  [ "$s" = "$$" ]
}

# On an interruption (Ctrl-C, TERM, HUP) or an error after LAUNCHED=1 (W-B):
#  1. End the Docker client (KILL, if it is still this script's child), so it can
#     send no further create or start request; the daemon finishes any request
#     already sent, so the container's state settles.
#  2. Only then stop this run's container, by its exact name (checked absent
#     before the launch): SIGINT first, as Ctrl-C does, so the fit records
#     fusion-fit-failed; then a bounded docker stop.
#  3. Classify only once the container has stopped; otherwise record nothing and
#     name the owner recovery. Nothing is ever deleted; no other container is touched.
# The client is found through $!, which bash sets as part of the '&' launch itself,
# not through a variable assigned afterwards: a signal is handled either before
# the launch (then there is no client) or after it (then $! names it).
LAUNCHED=""
on_exit() {
  local rc=$?
  trap - EXIT
  trap '' INT TERM HUP  # let the clean-up finish
  (( rc > 0 )) || rc=1
  if [ -n "$LAUNCHED" ]; then
    local client="${!:-}"
    if [ -n "$client" ] && own_child "$client"; then
      kill -KILL "$client" 2>/dev/null || true
      wait "$client" 2>/dev/null || true
    fi
    timeout -k 5 20 "${DOCKER[@]}" kill --signal INT "$NAME" >/dev/null 2>&1 || true
    if ! wait_stopped 15; then
      timeout -k 5 40 "${DOCKER[@]}" stop --time 30 "$NAME" >/dev/null 2>&1 || true
      wait_stopped 5 || true
    fi
  fi
  if ! container_stopped; then
    echo "STOP: R1 was interrupted (exit $rc) and $NAME may still be running (or Docker could not tell); nothing was recorded or deleted. When '${DOCKER[*]} ps --all --filter name=^/?$NAME\$' shows it gone or exited, classify it with $STATE_CMD; $RECOVERY" >&2
    exit "$rc"
  fi
  explain "$rc" "R1 was interrupted (exit $rc): "
}

# F2: R1 sees only its inputs (read-only), its output folder and the access log.
# Never mounted: the raw dataset, crops, other splits or the rest of the private folder.
OUT="$F/r1-result-$(date -u +%Y%m%dT%H%M%SZ).json"
OFFSET="$(/usr/bin/stat -c %s -- "$LOG")"
STATE_CMD="$PY -I $SCRIPTS/r1_bind.py --state $LOG $OFFSET"
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
# In the background, so that a signal is handled at once; a background command
# ignores Ctrl-C, so only on_exit decides how the container is stopped. LAUNCHED is
# set before the launch, so on_exit treats any signal from here on as one that may
# have a client and a container to stop.
LAUNCHED=1
"${DOCKER[@]}" run --pull never "${HARDEN[@]}" --name "$NAME" "${CODE[@]}" "${ENV[@]}" \
  "${R1_MOUNTS[@]}" "${EXTRA[@]}" \
  --mount "type=bind,src=$F,dst=/data/private/fusion" \
  --mount "type=bind,src=$LOG,dst=/data/private/access.log" \
  "$R0_IMAGE_ID" "${RUN[@]}" fusion fit --split train --quiet > "$OUT" &
set +e
wait "$!"
RC=$?
set -e
trap - EXIT INT TERM HUP
if [ "$1" = rehearsal ]; then
  echo "REHEARSAL: this was not an approved R1 run; its result approves nothing (A119)" >&2
fi
if (( RC != 0 )) && ! container_stopped; then  # a late line would change the classification
  echo "STOP: Docker exited $RC but $NAME may still be running (or Docker could not tell); nothing was recorded or deleted. When it has stopped, classify it with $STATE_CMD; $RECOVERY" >&2
  exit "$RC"
fi
explain "$RC" "R1: "
cat "$OUT"
echo "next: the owner reviews $F/appendix-proposal.json (R2)"
