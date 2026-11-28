#!/usr/bin/env bash
# R1 (fusion fit), or P2 (the binding check alone), through the real CLI with only
# its inputs mounted (PHASE_09 §14.11, A120, A135).
#   R0_IMAGE_ID=sha256:... R0_APPROVED_MANIFEST=<A119 anchor> \
#   R1_ATTEMPTS=<R0a attempt folder>,<R0b attempt folder> \
#   r1-step.sh real          R1: bind, then the fit in its container
#   r1-step.sh real bind     P2: bind only; never lists, creates or starts a container
#   (the same with R0_REHEARSAL_DIR=/path and 'rehearsal' after both R0 rehearsal steps)
# The four store hashes (SFace vectors and index, ArcFace vectors and index; W-1)
# are typed by the owner at hidden prompts on the terminal, from the owner's private
# record (A132). They are never arguments or environment variables, never printed,
# and reach the binding check only through a pipe (A135).
# Needs the owner's approval. Never deletes, overwrites or retries a file. The one
# thing it ever removes is its own container when that never started (W-B: proven by
# this run's name, label and image, removed by ID with 'docker rm', never -f). The fit
# command is fixed: every list, the plan's bootstrap (no --lists, --bootstrap, --seed).

# A135: nothing that could trace or replace this shell may run while the hashes are
# typed: no tracing, verbose or allexport mode, no start-up file, no inherited
# function or trap, no debugging or POSIX mode, no dynamic-loader variable.
case "$-" in
  *x*|*v*|*a*|*E*|*T*)
    echo "STOP: shell tracing, verbose, allexport, errtrace or functrace is on; run the step in a plain bash (A135)" >&2
    exit 1 ;;
esac
for _v in $(compgen -e); do
  case "$_v" in LD_*)
    echo "STOP: $_v is set; no dynamic-loader variable may be set for this step (A135)" >&2
    exit 1 ;;
  esac
done
unset _v
if [ -n "${BASH_ENV+set}${ENV+set}${BASH_XTRACEFD+set}${POSIXLY_CORRECT+set}" ] \
  || [[ ":${SHELLOPTS:-}:" =~ :(xtrace|verbose|allexport|errtrace|functrace): ]] \
  || [ -n "$(declare -F)" ] || [ -n "$(trap -p DEBUG RETURN ERR)" ] || shopt -q extdebug; then
  echo "STOP: a start-up file, inherited function, trap, debugging mode or preloaded library is set; unset it and run the step in a plain bash (A135)" >&2
  exit 1
fi
source "$(dirname "$0")/common.sh"
[ -z "${R1_APPROVED_STORES+set}" ] \
  || stop "R1_APPROVED_STORES is set; unset it - the store hashes are typed only at the hidden prompts (A135)"
[[ "${R0_IMAGE_ID:-}" =~ ^sha256:[0-9a-f]{64}$ ]] \
  || stop "set R0_IMAGE_ID to the image ID recorded in A119 (docs/04_DECISIONS.md); a rehearsal takes any local image ID"
[[ "${R1_ATTEMPTS:-}" =~ ^(R0a-[0-9]{8}T[0-9]{6}Z),(R0b-[0-9]{8}T[0-9]{6}Z)$ ]] \
  || stop "set R1_ATTEMPTS to the R0a and R0b attempt folder names recorded in A120 (R0a-...,R0b-...)"
A="${BASH_REMATCH[1]}"; B="${BASH_REMATCH[2]}"
BIND_ONLY=""
case "${2:-}" in
  "") ;;
  bind) BIND_ONLY=1 ;;
  *) stop "usage: $0 real|rehearsal [bind]" ;;
esac
(( $# <= 2 )) || stop "usage: $0 real|rehearsal [bind]"

# A119: the same approval and the same checks as R0, before any private path
# (P2 included: the one read-only image inspection of F5).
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
  *) stop "usage: $0 real|rehearsal [bind]" ;;
esac

[ "$(/usr/bin/sha256sum < "$CONFIG" | /usr/bin/cut -d' ' -f1)" = "$CONFIG_SHA" ] || stop "training configuration hash"
F="$H/fusion"; LOG="$H/access.log"
if [ -n "$BIND_ONLY" ]; then  # A135: P2 comes before fusion/ is created
  [ ! -e "$F" ] && [ ! -L "$F" ] \
    || stop "fusion/ already exists; P2 runs only before it is created (A130, A135)"
else
  [ -d "$F" ] && [ ! -L "$F" ] \
    || stop "the output folder fusion/ is missing or a symlink (see PHASE_09 §14.11 Preparation)"
fi
[ -f "$LOG" ] && [ ! -L "$LOG" ] || stop "access.log is missing, a symlink or not a regular file"
quiet_check  # also refuses while an earlier real R1 container still runs (its CLI is visible)
# W-2: a rehearsal container runs cli_rehearsal.py, which quiet_check does not match.
if pgrep -u "$(id -u)" -f -- 'cli_rehearsal\.py' >/dev/null; then
  stop "a rehearsal BharatFace command is running; wait for it to finish (PHASE_09 §14.11 Preparation)"
fi
if [ "$1" = rehearsal ] && [ -z "$BIND_ONLY" ]; then  # the image must exist; not compared with A119
  verify_local_image "$R0_IMAGE_ID"
fi

# A135: the hidden prompts. The values live only in these shell variables, which are
# never exported; on any interruption, end of input or malformed value they are
# cleared, the terminal settings restored and the step ends: no retry, no partial use.
unset V1 V2 V3 V4  # drops an export attribute the caller's environment may have set
declare +x V1="" V2="" V3="" V4=""
TTY_FD=""; TTY_SAVED=""
clear_hashes() { V1=""; V2=""; V3=""; V4=""; unset V1 V2 V3 V4; }
abort_input() {  # $1 message  $2 exit status
  trap '' INT QUIT TSTP TERM HUP
  clear_hashes
  if [ -n "$TTY_FD" ]; then
    [ -z "$TTY_SAVED" ] || stty "$TTY_SAVED" <&"$TTY_FD" 2>/dev/null || true
    printf '\n' >&"$TTY_FD" 2>/dev/null || true
  fi
  echo "STOP: $1; nothing was checked or started (A135)" >&2
  exit "$2"
}
read_store_hashes() {
  local label value n=0
  # A failed 'exec' redirection would end the shell without a message: test first.
  { : <>/dev/tty; } 2>/dev/null \
    || stop "no terminal: the store hashes are typed only at a hidden prompt (A132, A135)"
  exec {TTY_FD}<>/dev/tty
  [ -t "$TTY_FD" ] || abort_input "no terminal for the hidden prompts" 1
  TTY_SAVED="$(stty -g <&"$TTY_FD" 2>/dev/null)" || abort_input "the terminal settings could not be read" 1
  ulimit -c 0
  # Echo is switched off once, below, with stty; 'read' runs without -s, so it keeps
  # no terminal state of its own that would be put back after these traps restore it.
  trap 'abort_input "interrupted at the prompt (Ctrl-C)" 130' INT
  trap 'abort_input "interrupted at the prompt (Ctrl-\\)" 131' QUIT
  trap 'abort_input "suspended at the prompt (Ctrl-Z); the step does not wait suspended" 148' TSTP
  trap 'abort_input "terminated at the prompt" 143' TERM
  trap 'abort_input "the terminal closed at the prompt" 129' HUP
  # Echo stays off from before the first prompt until the restore below: nothing
  # typed ahead or pasted in pieces is ever shown, even between two reads.
  stty -echo <&"$TTY_FD" 2>/dev/null || abort_input "the terminal echo could not be switched off" 1
  for label in "SFace vectors.npy" "SFace index.parquet" "ArcFace vectors.npy" "ArcFace index.parquet"; do
    n=$((n + 1))
    builtin printf 'SHA-256 of %s (typed, not shown): ' "$label" >&"$TTY_FD"
    value=""
    if ! IFS= builtin read -r -u "$TTY_FD" value; then
      value=""
      abort_input "no input at the prompt (end of input or a closed terminal)" 1
    fi
    builtin printf '\n' >&"$TTY_FD" 2>/dev/null || true
    [[ "$value" =~ ^[0-9a-f]{64}$ ]] \
      || { value=""; abort_input "a value typed at the prompt is not a SHA-256 (64 lower-case hex)" 1; }
    builtin printf -v "V$n" '%s' "$value"
    value=""
  done
  stty "$TTY_SAVED" <&"$TTY_FD" 2>/dev/null || true
  exec {TTY_FD}>&-
  TTY_FD=""
  trap - INT QUIT TSTP TERM HUP
}
read_store_hashes

# F3, A135: both stores must be the ones the approved R0 attempts built and the
# owner anchored. The manifest anchor and the four hashes go to the binding check
# through a pipe only (the writer is the shell's own printf), and the check starts
# with an empty environment (env -i: it inherits no variable at all); the variables are
# cleared before the result is looked at. Any failure - a refusal, an early exit,
# a broken pipe - stops here, before any container is listed, created or started.
BMODE=r1; [ -z "$BIND_ONLY" ] || BMODE=p2
BIND_RC=0
BIND="$( { builtin printf '%s\n%s:%s,%s:%s\n' "$ANCHOR" "$V1" "$V2" "$V3" "$V4"; } \
  | (cd / && exec /usr/bin/env -i LC_ALL=C "${PYSYS[@]}" "$SCRIPTS/r1_bind.py" "$BMODE" "$H" "$P" "$CONFIG" "$CONFIG_SHA" "$A" "$B" "$MANIFEST") )" \
  || BIND_RC=$?
clear_hashes
(( BIND_RC == 0 )) || stop "R1 is not bound to the approved R0 attempts and stores; nothing was started (A120)"
if [ -n "$BIND_ONLY" ]; then
  [ -z "$BIND" ] || stop "the binding check wrote output in P2 mode; nothing else was done"
  if [ "$1" = rehearsal ]; then
    echo "REHEARSAL: this was not an approved P2; its result approves nothing (A119)" >&2
  fi
  echo "P2: the binding check passed. No container was listed, created or started. Next: fusion/ and R1, each with its own approval." >&2
  exit 0
fi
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

# W-B: a 128-bit label only this invocation knows. Every container this step acts
# on must carry it, have this run's name and this run's image (exact identity), so
# a container of another run, or one that merely shares the name, is never touched.
NONCE="$(cd / && /usr/bin/env -i LC_ALL=C "${PYSYS[@]}" -c 'import secrets; print(secrets.token_hex(16))')"
[[ "$NONCE" =~ ^[0-9a-f]{32}$ ]] || stop "could not make an R1 run label; nothing was started"
LABEL="bf.r1.run=$NONCE"
NEVER_STARTED="0001-01-01T00:00:00Z"  # Docker's StartedAt for a container never started
LATE_CREATE_CHECKS=15                 # one second apart: the watch after an interrupted create

# The states of every container named $1 (any state), bounded; non-zero if Docker
# fails or times out.
container_states() {
  timeout -k 5 20 "${DOCKER[@]}" ps --all --filter "name=^/?$1\$" --format '{{.State}}'
}
# This run's containers - name AND label - as 'full-ID state' lines, bounded;
# non-zero if Docker fails or times out.
ours() {
  timeout -k 5 20 "${DOCKER[@]}" ps --all --no-trunc --filter "name=^/?$NAME\$" \
    --filter "label=$LABEL" --format '{{.ID}} {{.State}}'
}
# Prints 'status startedAt' for container $1 only if it is exactly this run's: its
# name, this run's label and this run's image. 1 if Docker fails, 2 if not ours.
owned() {
  local got n l i st at
  got="$(timeout -k 5 20 "${DOCKER[@]}" inspect --format \
    '{{.Name}} {{index .Config.Labels "bf.r1.run"}} {{.Image}} {{.State.Status}} {{.State.StartedAt}}' \
    "$1")" || return 1
  read -r n l i st at _ <<< "$got"
  [ "$n" = "/$NAME" ] && [ "$l" = "$NONCE" ] && [ "$i" = "$R0_IMAGE_ID" ] || return 2
  printf '%s %s\n' "$st" "$at"
}
# W-B: brings every container of this run to a final state, then verifies it.
# 0 only when, by Docker's own answer, none of this run's remains or each one has
# exited; 1 when one may still run, cannot be proven to be this run's, or Docker
# fails or times out. Bounded: at most 21 rounds two seconds apart.
#  - created and never started: it ran nothing, and only this step ever starts it.
#    It is removed by its full ID with 'docker rm' (never -f: Docker refuses to
#    remove a running container), then its absence is verified in the next round.
#  - running: SIGINT first, as Ctrl-C does, so the fit records fusion-fit-failed;
#    then, after 15 rounds, a bounded 'docker stop'.
#  - exited, dead, removing: stopped (--rm removes it).
REMOVED=""
settle() {
  local round lines id st info status at busy int_at="" stop_at=""
  for (( round = 0; round < 21; round++ )); do
    lines="$(ours)" || return 1
    [ -n "$lines" ] || return 0
    busy=0
    while read -r id st; do
      [ -n "$id" ] || continue
      case "$st" in exited|dead|removing) continue ;; esac
      busy=1
      info="$(owned "$id")" || return 1  # identity not proven: touch nothing
      read -r status at <<< "$info"
      case "$status" in
        created)
          [ "$at" = "$NEVER_STARTED" ] || return 1
          timeout -k 5 20 "${DOCKER[@]}" rm "$id" >/dev/null 2>&1 && REMOVED="$id" ;;
        running|restarting|paused)
          if [ -z "$int_at" ]; then
            timeout -k 5 20 "${DOCKER[@]}" kill --signal INT "$id" >/dev/null 2>&1 || true
            int_at=$round
          elif [ -z "$stop_at" ] && (( round - int_at >= 15 )); then
            timeout -k 5 40 "${DOCKER[@]}" stop --time 30 "$id" >/dev/null 2>&1 || true
            stop_at=$round
          fi ;;
        exited|dead|removing) ;;
        *) return 1 ;;
      esac
    done <<< "$lines"
    (( busy )) || return 0
    sleep 2
  done
  return 1
}
# W-B: after an interrupted create the daemon may still finish a request the
# client had already sent. Watches for this run's container for a bounded time;
# 0 when one appeared or the watch ended, 1 if Docker fails or times out.
watch_late_create() {
  local i lines
  for (( i = 0; i < LATE_CREATE_CHECKS; i++ )); do
    lines="$(ours)" || return 1
    [ -n "$lines" ] && return 0
    sleep 1
  done
  return 0
}
removal_note() {
  [ -n "$REMOVED" ] || return 0
  echo "R1: this run's container $REMOVED ($LABEL) was created but never started, so it ran nothing; it was removed by its ID ('docker rm', never -f) and Docker no longer lists it." >&2
}
LATE_NOTE=""
late_note() {
  [ -n "$LATE_NOTE" ] || return 0
  echo "R1: a create request already sent to Docker could still complete after the bounded watch. A container labelled $LABEL that appears later never started (only this step starts it); confirm the label with '${DOCKER[*]} ps --all --filter label=$LABEL', then remove it by its ID ('docker rm', never -f)." >&2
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
  (cd / && /usr/bin/env -i LC_ALL=C "${PYSYS[@]}" "$SCRIPTS/r1_bind.py" --state "$LOG" "$OFFSET") 2>/dev/null || echo unknown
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
# the kernel has reused for another process is never signalled. 'read <' fails as
# an ordinary command when the process is gone; '$(< file)' would be an expansion
# error, which ends a non-interactive shell under set -e despite '|| return 1' -
# and with it the whole clean-up (W-B).
own_child() {
  local s
  { read -r s < "/proc/$1/stat"; } 2>/dev/null || return 1
  s="${s##*) }"  # the fields after the command name: state, parent, ...
  read -r _ s _ <<< "$s"
  [ "$s" = "$$" ]
}

# On an interruption (Ctrl-C, TERM, HUP) or an error once STAGE is set (W-B):
#  1. End the Docker client (KILL, if it is still this script's child), so it can
#     send no further request; the daemon finishes any request already sent.
#  2. If the create was in flight, watch for a late create (bounded).
#  3. settle: a container of this run that never started is removed by its ID;
#     one that runs gets SIGINT, then a bounded docker stop. Every action needs
#     this run's name, label and image; no other container is ever touched.
#  4. Classify only once Docker confirms that none of this run's remains or each
#     has exited; otherwise record nothing and name the owner recovery.
# The client is found through $!, which bash sets as part of the '&' launch itself,
# not through a variable assigned afterwards: a signal is handled either before
# the launch (then there is no client) or after it (then $! names it).
# STAGE: create (docker create in flight), created (this run's container exists,
# never started), start (docker start --attach in flight).
STAGE=""
on_exit() {
  local rc=$?
  trap '' INT TERM HUP  # let the clean-up finish (ignored first: no gap without a handler)
  trap - EXIT
  (( rc > 0 )) || rc=1
  if [ -n "$STAGE" ]; then
    local client="${!:-}"
    if [ -n "$client" ] && own_child "$client"; then
      kill -KILL "$client" 2>/dev/null || true
      wait "$client" 2>/dev/null || true
    fi
    if [ "$STAGE" = create ]; then
      if ! watch_late_create; then
        echo "STOP: R1 was interrupted (exit $rc) while its container was being created, and a container of this run may exist $UNSETTLED" >&2
        exit "$rc"
      fi
      [ -n "$(ours 2>/dev/null)" ] || LATE_NOTE=1
    fi
    if ! settle; then
      echo "STOP: R1 was interrupted (exit $rc) and $NAME may still exist or run $UNSETTLED" >&2
      exit "$rc"
    fi
    removal_note
    late_note
  fi
  explain "$rc" "R1 was interrupted (exit $rc): "
}

# F2: R1 sees only its inputs (read-only), its output folder and the access log.
# Never mounted: the raw dataset, crops, other splits or the rest of the private folder.
OUT="$F/r1-result-$(date -u +%Y%m%dT%H%M%SZ).json"
OFFSET="$(/usr/bin/stat -c %s -- "$LOG")"
STATE_CMD="${PYSYS[*]} $SCRIPTS/r1_bind.py --state $LOG $OFFSET"
UNSETTLED="(or Docker could not tell, or it could not be proven to be this run's); nothing was recorded, and only a container proven to be this run's that never started is ever removed. Inspect it with '${DOCKER[*]} ps --all --filter label=$LABEL'; when it is gone or exited, classify the run with $STATE_CMD; $RECOVERY"
# W-C: the result file is made here, before any Docker call (noclobber: never over
# an existing file), so every message can name it.
true > "$OUT" || stop "could not create the result file $OUT; nothing was started"
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
# W-B: create, then start, each in the background so that a signal is handled at
# once (a background command ignores Ctrl-C, so only on_exit decides what happens
# to the container). STAGE is set before each launch, so on_exit treats any signal
# from there on as one that may have a client and a container to settle. Only this
# step ever starts the container, by its ID: one created but not started by this
# step can run nothing.
STAGE=create
"${DOCKER[@]}" create --pull never "${HARDEN[@]}" --label "$LABEL" --name "$NAME" \
  "${CODE[@]}" "${ENV[@]}" "${R1_MOUNTS[@]}" "${EXTRA[@]}" \
  --mount "type=bind,src=$F,dst=/data/private/fusion" \
  --mount "type=bind,src=$LOG,dst=/data/private/access.log" \
  "$R0_IMAGE_ID" "${RUN[@]}" fusion fit --split train --quiet > /dev/null &
set +e
wait "$!"
RC=$?
set -e
if (( RC != 0 )); then
  # The create failed: a daemon refusal (125, a name conflict) or a client-side
  # failure after the daemon had already accepted the request, which it may then
  # still complete (W-B). The clean-up is the interrupted create's: the bounded
  # late-create watch, then settle. A second signal must not cut it short (as in
  # on_exit), and the EXIT trap is off, so nothing runs twice. Signals are ignored
  # before EXIT is cleared, so no signal can find neither on_exit nor the ignore.
  trap '' INT TERM HUP
  trap - EXIT
  if [ "$1" = rehearsal ]; then
    echo "REHEARSAL: this was not an approved R1 run; its result approves nothing (A119)" >&2
  fi
  if ! watch_late_create; then
    echo "STOP: Docker exited $RC creating $NAME, and a container of this run may exist $UNSETTLED" >&2
    exit "$RC"
  fi
  [ -n "$(ours 2>/dev/null)" ] || LATE_NOTE=1
  if ! settle; then
    echo "STOP: Docker exited $RC creating $NAME, and a container of this run may exist $UNSETTLED" >&2
    exit "$RC"
  fi
  removal_note
  late_note
  explain "$RC" "R1: "
fi
STAGE=created
LINES="$(ours)" || stop "Docker could not list this run's container after creating it"
[ "$(printf '%s\n' "$LINES" | grep -c .)" = 1 ] \
  || stop "Docker does not list exactly one container of this run after creating it"
read -r CID _ <<< "$LINES"
INFO="$(owned "$CID")" || stop "the created container $CID cannot be proven to be this run's"
read -r CSTATE CSTARTED <<< "$INFO"
[ "$CSTATE" = created ] && [ "$CSTARTED" = "$NEVER_STARTED" ] \
  || stop "the created container $CID is not in the created, never-started state ($CSTATE)"
STAGE=start
"${DOCKER[@]}" start --attach "$CID" >> "$OUT" &
set +e
wait "$!"
RC=$?
set -e
# The client returned. EXIT off (nothing runs twice); INT, TERM and HUP ignored
# until any clean-up below has finished, so a second signal cannot cut it short
# (ignored before EXIT is cleared: no gap in which neither applies).
trap '' INT TERM HUP
trap - EXIT
if [ "$1" = rehearsal ]; then
  echo "REHEARSAL: this was not an approved R1 run; its result approves nothing (A119)" >&2
fi
if (( RC != 0 )); then
  # A late fit line would change the classification: one that may still run is
  # never classified; one that never started is removed (settle) first.
  LINES="$(ours)" || { echo "STOP: Docker exited $RC but Docker could not list $NAME $UNSETTLED" >&2; exit "$RC"; }
  if printf '%s\n' "$LINES" | grep -qvE '^$|[[:space:]](created|exited|dead|removing)$'; then
    echo "STOP: Docker exited $RC but $NAME may still be running $UNSETTLED" >&2
    exit "$RC"
  fi
  if ! settle; then
    echo "STOP: Docker exited $RC and $NAME may still exist $UNSETTLED" >&2
    exit "$RC"
  fi
  removal_note
fi
trap - INT TERM HUP  # no container of this run is left to settle: default signals again
explain "$RC" "R1: "
cat "$OUT"
echo "next: the owner reviews $F/appendix-proposal.json (R2)"
