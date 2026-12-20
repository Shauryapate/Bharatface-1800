"""Record that an R0 attempt aborted (A114-A116, docs/phases/PHASE_09_RQ6.md §14.10).

    python -I r0_abort.py ATTEMPT_DIR STEP STAGE EXIT_STATUS ATTEMPT_NONCE
    python -I r0_abort.py --state ATTEMPT_DIR STEP     read-only: ended|aborted|open

STAGE is "mounts" (mount derivation failed), "run" (the container failed;
EXIT_STATUS is Docker's), "interrupted" (the step script was stopped; its own
exit status) or "recovered" (owner recovery; EXIT_STATUS must be "null" - an
unknown status is never invented). Appends one aggregate line - step, stage,
exit status and the attempt's nonce, no ids - to the attempt's own log. It first
checks that the log with that line would be a finished, appendable attempt log
(``r0_records.payload_problems``), writing nothing otherwise, and checks the
written log again. Refusals are for the owner. Never deletes or rewrites anything.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from bharatface.privacy import access_log
from bharatface.privacy import r0_records as rec

ACTION = "fusion-embed-aborted"


def refuse(message: str):
    raise SystemExit(f"STOP: {message}")


def record(attempt: Path, step: str, stage: str, exit_status: int | None, nonce: str) -> None:
    m = rec.ATTEMPT.fullmatch(Path(attempt).name)
    if not m or m.group(1) != step:
        refuse("the step does not match the attempt folder")
    if stage not in rec.ABORT_STAGES:
        refuse("the stage is not one of " + ", ".join(sorted(rec.ABORT_STAGES)))
    if stage == "recovered":
        if exit_status is not None:
            refuse("a recovered abort records no exit status (null): it is unknown")
    elif isinstance(exit_status, bool) or not isinstance(exit_status, int) or exit_status < 1:
        refuse("the exit status is not a failure status")
    if not rec.ATTEMPT_NONCE.fullmatch(nonce):
        refuse("the attempt nonce is malformed")
    if stage == "recovered":  # A117: a reminder only; this tool never calls Docker
        print(
            "REMINDER: record 'recovered' only after confirming that the step's container "
            "(bf-<mode>-<step>) has stopped; a later container line leaves it unresolved.",
            file=sys.stderr,
        )
    log = Path(attempt) / "access.log"
    current = rec.read_payload(log)
    if current is None:  # never creates it, never follows a symlink
        refuse("the attempt log is missing, a symlink, not a regular file or too large")
    details = {"step": step, "stage": stage, "exit_status": exit_status, "attempt_nonce": nonce}
    line = {"action": ACTION, "dataset_read": False, "split": "train", "details": details}
    problems = rec.payload_problems(current + (json.dumps(line) + "\n").encode(), step)
    if problems:  # nothing written
        refuse(f"an aborted line would not make an appendable attempt log: {problems[0]}")
    access_log.record(Path(attempt), ACTION, split="train", details=details)
    data = rec.read_payload(log)
    problems = ["the attempt log could not be read back"] if data is None else []
    problems = problems or rec.payload_problems(data, step)
    if problems:
        refuse(f"the attempt log is not appendable: {problems[0]}; owner decision")


def state(attempt: Path, step: str) -> str:
    """Read-only (A116): "ended" - a valid, finished log whose last line is the end
    line; "aborted" - a valid log already holding its aborted line; "open" -
    anything else (unfinished, missing, unreadable or invalid)."""
    data = rec.read_payload(Path(attempt) / "access.log")
    if data is None or rec.payload_problems(data, step):
        return "open"
    last = json.loads(data.splitlines()[-1])["action"]
    return "ended" if last == "fusion-embed-end" else "aborted"


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "--state":
        print(state(Path(argv[1]), argv[2]))
        return 0
    if len(argv) != 5 or not (argv[3].isdigit() or argv[3] == "null"):
        refuse("usage: r0_abort.py ATTEMPT_DIR STEP STAGE EXIT_STATUS|null ATTEMPT_NONCE")
    status = None if argv[3] == "null" else int(argv[3])
    record(Path(argv[0]), argv[1], argv[2], status, argv[4])
    print("aborted line recorded")
    return 0


def _entry(argv: list[str]) -> int:
    """A refusal's own message, or one fixed line for anything unexpected (no
    traceback, which could name a path)."""
    try:
        return main(argv)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("STOP: r0_abort.py was interrupted", file=sys.stderr)
        return 130
    except Exception:  # noqa: BLE001 - never print details
        print("STOP: r0_abort.py failed (internal error)", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(_entry(sys.argv[1:]))
