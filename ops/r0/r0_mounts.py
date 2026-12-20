"""Training-only crop mounts for one R0 step (runbook PHASE_09 §14.10).

    python -I r0_mounts.py PRIVATE_ROOT ATTEMPT_DIR CONFIG CONFIG_SHA256 ATTEMPT_NONCE

Reads the three pinned training P1 tables and checks each training crop the way
the container will see it. Prints ``--mount`` argument pairs, one per training
person with a crop folder, then ``END <n>``; the caller keeps them in memory
only. Appends one aggregate line (counts by role, no ids, the attempt's 128-bit
nonce, A114, and its step, A115) as the first line of the attempt's own, still empty access
log. Refuses - printing no mount - on any pin, symlink, permission or emptiness
problem.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script folder out
import r0_expect as x  # noqa: E402

from bharatface.privacy import access_log  # noqa: E402
from bharatface.privacy import r0_records as rec  # noqa: E402


def _empty_log(attempt: Path) -> bool:
    try:
        st = os.lstat(attempt / "access.log")
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size == 0


def mounts(
    root: Path, attempt: Path, config: Path, config_sha: str, nonce: str
) -> tuple[list[str], dict]:
    name = rec.ATTEMPT.fullmatch(Path(attempt).name)
    if not name:
        x.refuse("not an R0 attempt folder")
    if not rec.ATTEMPT_NONCE.fullmatch(nonce):
        x.refuse("the attempt nonce is malformed")
    if not _empty_log(attempt):  # A114: the mounts line must be the first line
        x.refuse("the attempt access log is missing, not a regular file or not empty")
    cfg = x.load_config(config, config_sha)
    items, _ = x.union(root, cfg)
    present, missing = x.split_by_crop(root, items, cfg["stores"]["crops"])
    pids = sorted({pid for _, pid, _ in items})
    args: list[str] = []
    for pid in pids:
        folder = Path(root) / "crops" / pid
        try:
            mode = os.lstat(folder).st_mode
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            x.refuse("a training crop folder is a symlink or not a folder")
        args += ["--mount", f"type=bind,src={folder},dst=/data/private/crops/{pid},readonly"]
    details = {
        "people": len(pids),
        "mounted": len(args) // 2,
        "requested": x.by_role(items),
        "expected_no_crop": x.by_role(missing),
        "attempt_nonce": nonce,
        "step": name.group(1),  # A115: the log is bound to its step
    }
    if not _empty_log(attempt):  # A116: re-checked just before writing
        x.refuse("the attempt access log changed during mount derivation")
    access_log.record(attempt, "fusion-embed-mounts", split="train", details=details)
    return args, details


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        x.refuse("usage: r0_mounts.py PRIVATE_ROOT ATTEMPT_DIR CONFIG CONFIG_SHA256 ATTEMPT_NONCE")
    root, attempt, config = Path(argv[0]), Path(argv[1]), Path(argv[2])
    args, details = mounts(root, attempt, config, argv[3], argv[4])
    for a in args:
        print(a)
    print(details, file=sys.stderr)
    print(f"END {len(args) // 2}")
    return 0


def _entry(argv: list[str]) -> int:
    """A refusal's own message, or one fixed line for anything unexpected (no
    traceback, which could name a path)."""
    try:
        return main(argv)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("STOP: the mount derivation was interrupted", file=sys.stderr)
        return 130
    except Exception:  # noqa: BLE001 - never print details
        print("STOP: the mount derivation failed (internal error)", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(_entry(sys.argv[1:]))
