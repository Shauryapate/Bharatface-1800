#!/usr/bin/env bash
# One R0 step through the real CLI, one pipeline per step (PHASE_09 §14.10).
#   R0_IMAGE_ID=sha256:... R0_APPROVED_MANIFEST=<hash> r0-step.sh real sface|arcface
#   R0_IMAGE_ID=sha256:... R0_REHEARSAL_DIR=/path r0-step.sh rehearsal sface|arcface
# Each needs the owner's approval. Never deletes, overwrites or retries anything.
# Needs bash 5.1 or later (waiting on a process substitution, A116).

# As r1-step.sh (A135): nothing that could trace or replace this shell may run
# while it holds the manifest anchor and the training crop mounts: no tracing,
# verbose or allexport mode, no start-up file, no inherited function or trap, no
# debugging or POSIX-mode variable, no dynamic-loader variable.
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
[[ "${R0_IMAGE_ID:-}" =~ ^sha256:[0-9a-f]{64}$ ]] \
  || stop "set R0_IMAGE_ID to the image ID recorded in A119 (docs/04_DECISIONS.md); a rehearsal takes any local image ID"

# A119: approved_preflight (real) and rehearsal_preflight are in common.sh, shared
# with r1-step.sh. Neither path reads the other's approval.
case "${1:-}" in
  real)
    # A135: keep the anchor as a shell variable only; no child (docker, the
    # gate, the other host tools) inherits it in its environment.
    export -n R0_APPROVED_MANIFEST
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
  *) stop "usage: $0 real|rehearsal sface|arcface" ;;
esac
case "${2:-}" in
  sface)   PIPE=sface@scrfd;       STORE=sface__scrfd__train;       W8=face_recognition_sface_2021dec.onnx; STEP=R0a ;;
  arcface) PIPE=arcface_r50@scrfd; STORE=arcface_r50__scrfd__train; W8=w600k_r50.onnx;                   STEP=R0b ;;
  *) stop "usage: $0 real|rehearsal sface|arcface" ;;
esac

[ "$(sha256sum < "$CONFIG" | cut -d' ' -f1)" = "$CONFIG_SHA" ] || stop "training configuration hash"
[ -d "$P" ] && [ ! -L "$P" ] || stop "the attempt folder $P is missing or a symlink (see PHASE_09 §14.10 Preparation)"
LOG="$H/access.log"
for a in "$P"/R0*-*; do
  [ -e "$a" ] || continue
  # A113: never trust a marker file alone; re-prove the block in the log.
  (cd / && "${PYH[@]}" "$SCRIPTS/r0_append.py" "$a" "$LOG" --verify) >/dev/null \
    || stop "$(basename "$a") is not verified as appended (r0_append.py --verify)"
done
OUT="$H/embeddings/$STORE"
[ -d "$OUT" ] && [ ! -L "$OUT" ] && [ -z "$(ls -A "$OUT")" ] \
  || stop "$STORE is missing, a symlink or not empty (see PHASE_09 §14.10 Preparation; a refused or failed store is never reused)"
quiet_check
if [ "$1" = rehearsal ]; then  # the image must exist; it is not compared with A119
  verify_local_image "$R0_IMAGE_ID"
fi

# A114: one 128-bit attempt nonce, made before the attempt exists; it goes into
# the mounts line or, if mount derivation fails, into the aborted line.
NONCE="$(cd / && "${PYH[@]}" -c 'from bharatface.privacy import r0_records as r; print(r.new_attempt_nonce())')"
[[ "$NONCE" =~ ^[ghjkmnpqrstvwxyz]{32}$ ]] || stop "could not make an attempt nonce"
ATT="$P/$STEP-$(date -u +%Y%m%dT%H%M%SZ)"
NAME="bf-$1-$STEP"
mkdir -m 700 "$ATT" || stop "could not create the attempt folder $ATT"
# noclobber: never over an existing file. A115/A116: a failure here is never
# silent ('true' is a regular builtin, so even POSIX mode reaches the stop).
true > "$ATT/access.log" \
  || stop "the attempt log of $ATT could not be created; owner recovery: 'attempt folder without a log' (PHASE_09 §14.10)"
abort_line() {  # $1 stage  $2 exit status (or null)
  (cd / && "${PYH[@]}" "$SCRIPTS/r0_abort.py" "$ATT" "$STEP" "$1" "$2" "$NONCE") >/dev/null
}
log_state() {  # ended | aborted | open (r0_abort.py --state, read-only)
  (cd / && "${PYH[@]}" "$SCRIPTS/r0_abort.py" --state "$ATT" "$STEP") || echo open
}
# 0 only if Docker answers within the bound and no container of this step exists
# or each one has stopped; 1 if one may still run, Docker fails, times out or
# answers anything else (A116/A117: fail closed). -k: KILL if TERM is ignored.
container_stopped() {
  local states s
  states="$(timeout -k 5 20 "${DOCKER[@]}" ps --all --filter "name=^/?$NAME\$" --format '{{.State}}')" \
    || return 1
  for s in $states; do
    case "$s" in exited|dead|removing) ;; *) return 1 ;; esac
  done
  return 0
}
OWNER_RECOVERY="owner recovery: 'unfinished attempt log' (PHASE_09 §14.10)"
NO_NEW="No new aborted line was recorded; check verification or the recovery table."
# A135: the anchor is never printed and never an argument; the gate reads it from
# a pipe. The owner types it at a silent prompt from their own record (a
# rehearsal: its manifest.sha256).
GATE_CMD="read -rs ANCHOR_IN; builtin printf '%s\\n' \"\$ANCHOR_IN\" | (cd / && ${PYH[*]} $SCRIPTS/r0_gate.py $H $ATT $PIPE $CONFIG $CONFIG_SHA $M $REPO/src $MANIFEST) > $ATT/gate.json; unset ANCHOR_IN   (type <the anchor from your own record> at the silent prompt)"
OUTLIVED="when it has stopped: ${PYH[*]} $SCRIPTS/r0_abort.py --state $ATT $STEP; if 'ended', run the gate ($GATE_CMD)"

# A117: stop the tracked mount derivation (KILL; one write() is never split) and
# reap it, within about 5 s; 1 if it is still there (uninterruptible I/O).
stop_derivation() {
  [ -n "${MOUNTS_PID:-}" ] || return 0
  [ -n "${MOUNTS_FD:-}" ] && exec {MOUNTS_FD}<&-
  kill -KILL "$MOUNTS_PID" 2>/dev/null || true
  local i st
  for i in $(seq 50); do
    st="$(awk '{print $3}' "/proc/$MOUNTS_PID/stat" 2>/dev/null)" || st=""
    if [ -z "$st" ] || [ "$st" = Z ]; then
      wait "$MOUNTS_PID" 2>/dev/null || true
      MOUNTS_PID="" MOUNTS_FD=""
      return 0
    fi
    sleep 0.1
  done
  return 1
}

# A115-A117: from here until the step's result is recorded, any unexpected exit -
# an error under set -e, Ctrl-C, TERM or HUP - ends in on_exit. It stops a running
# mount derivation first, never adds an aborted line to a finished log or while
# the container may still run, and otherwise records stage "interrupted" with
# the script's own exit status. Every wait is bounded. The explicit paths below
# disarm first.
on_exit() {
  local rc=$?
  trap - EXIT
  trap '' INT TERM HUP  # let the clean-up finish
  (( rc > 0 )) || rc=1
  if ! stop_derivation; then  # its mounts line must never follow the aborted line
    echo "STOP: $STEP was interrupted (exit $rc) and its mount derivation could not be stopped; no aborted line was recorded. When it has ended, $OWNER_RECOVERY" >&2
    exit "$rc"
  fi
  case "$(log_state)" in
    ended)
      echo "STOP: $STEP stopped (exit $rc) after the container finished and logged its end line; no aborted line was added. Run the gate next: $GATE_CMD" >&2 ;;
    aborted)
      echo "STOP: $STEP stopped (exit $rc); its aborted line already exists. $NO_NEW" >&2 ;;
    *)
      if [ "$STAGE" = run ] && ! container_stopped; then
        echo "STOP: $STEP stopped (exit $rc) while $NAME may still be running (or Docker could not tell); no aborted line was recorded. $OUTLIVED, then append; if 'open', $OWNER_RECOVERY" >&2
      elif abort_line interrupted "$rc"; then
        echo "STOP: $STEP was interrupted in the $STAGE stage (exit $rc); an aborted line was recorded. Append $ATT next." >&2
      else
        echo "STOP: $STEP was interrupted in the $STAGE stage (exit $rc). $NO_NEW" >&2
      fi ;;
  esac
  exit "$rc"
}
disarm() { trap - EXIT INT TERM HUP; }
STAGE=mounts MOUNTS_PID="" MOUNTS_FD=""
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

p1_mounts "$H"
if ! derive_mounts "$H" "$ATT" "$CONFIG" "$CONFIG_SHA" "$NONCE"; then
  if ! abort_line mounts 1; then
    disarm
    stop "mount derivation failed. $NO_NEW"
  fi
  disarm
  stop "mount derivation failed before Docker; append $ATT next (r0_append.py), then fix the cause"
fi
STAGE=run

set +e
"${DOCKER[@]}" run --pull never "${HARDEN[@]}" --name "$NAME" "${CODE[@]}" "${ENV[@]}" "${P1[@]}" "${CROP_MOUNTS[@]}" "${EXTRA[@]}" \
  --mount "type=bind,src=$ATT/access.log,dst=/data/private/access.log" \
  --mount "type=bind,src=$M/$W8,dst=/data/models/$W8,readonly" \
  --mount "type=bind,src=$OUT,dst=/data/private/embeddings/$STORE" \
  "$R0_IMAGE_ID" "${RUN[@]}" fusion embed --split train --pipelines "$PIPE" > "$ATT/result.json"
RC=$?
set -e
unset CROP_MOUNTS

if (( RC != 0 )); then
  if ! container_stopped; then  # A116: a late container line would corrupt the log
    # A117: keep Docker's own exit status for the recovery; never re-typed or guessed
    printf '%s\n' "$RC" > "$ATT/docker_exit" || true
    disarm
    stop "$STEP: Docker exited $RC but $NAME may still be running (or Docker could not tell); no aborted line was recorded; the status is kept in $ATT/docker_exit. $OUTLIVED, then record it: ${PYH[*]} $SCRIPTS/r0_abort.py $ATT $STEP run $RC <nonce of the log's first line>, then append; if 'open', $OWNER_RECOVERY"
  fi
  if ! abort_line run "$RC"; then
    disarm
    stop "$STEP failed (exit $RC). $NO_NEW"
  fi
  disarm
  stop "$STEP failed (exit $RC); the store folder holds $(find "$OUT" -mindepth 1 -maxdepth 1 -printf . | wc -c) entries. Append $ATT next, then see the recovery table."
fi
if [ "$(log_state)" != ended ]; then  # A116: never invent an exit status, never gate
  disarm
  stop "Docker exited 0 but the attempt log has no valid end line; no aborted line was recorded and the gate was not run; $OWNER_RECOVERY"
fi
disarm  # the container logged its own end line
# F8: a refusal never hides the append instruction. The attempt is appended and
# verified either way; a refused store is never deleted, overwritten or reused.
set +e
# A135: the anchor reaches the gate through a pipe from the shell's own printf
# (a builtin: no process argument holds it), never an argument or the environment.
{ builtin printf '%s\n' "$ANCHOR"; } \
  | (cd / && "${PYH[@]}" "$SCRIPTS/r0_gate.py" "$H" "$ATT" "$PIPE" "$CONFIG" "$CONFIG_SHA" "$M" \
    "$REPO/src" "$MANIFEST") > "$ATT/gate.json"
GATE_RC=$?
set -e
if [ -s "$ATT/gate.json" ]; then cat "$ATT/gate.json"; fi
echo "next: ${PYH[*]} $SCRIPTS/r0_append.py $ATT <access.log>   (A112; --resume after an interruption)"
echo "then: ${PYH[*]} $SCRIPTS/r0_append.py $ATT <access.log> --verify"
if [ "$1" = rehearsal ]; then
  echo "REHEARSAL: this was not an approved R0 run; its result approves nothing (A119)" >&2
fi
if (( GATE_RC != 0 )); then
  stop "the gate refused $STEP (exit $GATE_RC): the store is NOT accepted. Append and verify $ATT next anyway (the commands above; erasure stays blocked until you do). Then stop: never delete, overwrite or reuse the refused store; owner-directed recovery (PHASE_09 §14.10)"
fi
