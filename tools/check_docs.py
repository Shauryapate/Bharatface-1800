"""Documentation and manifest consistency checks (standard library only).

Run as ``.venv/bin/python -I tools/check_docs.py [REPO_ROOT]``. Exit 0 if clean,
otherwise 1 with one line per problem. Output never contains row contents or hashes.

Checks:
  a. docs/04_DECISIONS.md: decision IDs from A119 onward are unique and strictly
     consecutive, and each such row has exactly 5 ``|`` characters. Older rows
     (A91, A99 and A109 legitimately have more pipes) are out of scope for the
     pipe check; rows with a letter suffix (A5b) are not decision rows here.
  b. Relative Markdown links in docs/**/*.md and README.md point to existing
     files (http(s)/mailto, pure #anchor and absolute links are ignored, as are
     anchors themselves and fenced code blocks).
  c. ops/r0/approved-code.sha256 lists exactly the files found by manifest_files()
     in ops/r0/common.sh (files under src/bharatface and ops/r0, pruning
     __pycache__, excluding *.pyc and the manifest itself), in sorted order
     with no duplicate path (as verify_manifest in common.sh requires), and
     each file's SHA-256 equals its entry. Only paths are reported, never hashes.

Limits of the link check (b): anchors are not verified; reference-style and
``<...>`` links are not checked; a target containing ``)`` is cut short; a
folder counts as an existing target; percent-encoded targets and other schemes
may be reported as broken; links inside inline code are checked.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

FIRST_STRICT_ID = 119
PIPES = 5
ROW = re.compile(r"^\| A(\d+) \|")
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
MANIFEST_LINE = re.compile(r"^([0-9a-f]{64})  ([^\\]+)$")
MANIFEST_NAME = "approved-code.sha256"


def check_decisions(root: Path) -> list[str]:
    path = root / "docs" / "04_DECISIONS.md"
    if not path.is_file():
        return ["docs/04_DECISIONS.md: missing"]
    problems: list[str] = []
    ids: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = ROW.match(line)
        if not m or int(m.group(1)) < FIRST_STRICT_ID:
            continue
        n = int(m.group(1))
        ids.append(n)
        if line.count("|") != PIPES:
            problems.append(f"decisions: A{n} does not have exactly {PIPES} pipes")
    for prev, cur in zip(ids, ids[1:], strict=False):
        if cur == prev:
            problems.append(f"decisions: A{cur} is duplicated")
        elif cur != prev + 1:
            problems.append(f"decisions: A{cur} follows A{prev} (not consecutive)")
    return problems


def check_links(root: Path) -> list[str]:
    files = sorted((root / "docs").rglob("*.md")) + [root / "README.md"]
    problems: list[str] = []
    for f in files:
        if not f.is_file():
            continue
        rel = f.relative_to(root).as_posix()
        in_fence = False
        for no, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith(("```", "~~~")):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for target in LINK.findall(line):
                if target.startswith(("#", "/")) or re.match(r"^(https?|mailto):", target):
                    continue
                file_part = target.split("#", 1)[0]
                if file_part and not (f.parent / file_part).exists():
                    problems.append(f"{rel}:{no}: broken link target {file_part}")
    return problems


def manifest_files(root: Path) -> set[str]:
    found: set[str] = set()
    for base in ("src/bharatface", "ops/r0"):
        top = root / base
        if not top.is_dir():
            continue
        stack = [top]
        while stack:
            d = stack.pop()
            for p in d.iterdir():
                if p.is_dir() and not p.is_symlink():
                    if p.name != "__pycache__":
                        stack.append(p)
                elif p.is_file() and not p.is_symlink() and p.suffix != ".pyc":
                    rel = p.relative_to(root).as_posix()
                    if rel != f"ops/r0/{MANIFEST_NAME}":
                        found.add(rel)
    return found


def check_manifest(root: Path) -> list[str]:
    manifest = root / "ops" / "r0" / MANIFEST_NAME
    if not manifest.is_file():
        return [f"manifest: ops/r0/{MANIFEST_NAME} missing"]
    problems: list[str] = []
    listed: dict[str, str] = {}
    order: list[str] = []
    for no, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        m = MANIFEST_LINE.match(line)
        if not m:
            problems.append(f"manifest: line {no} is malformed")
            continue
        if m.group(2) in listed:
            problems.append(f"manifest: line {no} repeats a listed path: {m.group(2)}")
        listed[m.group(2)] = m.group(1)
        order.append(m.group(2))
    if order != sorted(order, key=lambda p: p.encode()):
        problems.append("manifest: paths are not in sorted (LC_ALL=C) order")
    actual = manifest_files(root)
    problems += [f"manifest: missing from manifest: {p}" for p in sorted(actual - listed.keys())]
    problems += [f"manifest: listed but not covered: {p}" for p in sorted(listed.keys() - actual)]
    for p in sorted(actual & listed.keys()):
        if hashlib.sha256((root / p).read_bytes()).hexdigest() != listed[p]:
            problems.append(f"manifest: content differs from entry: {p}")
    return problems


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parent.parent
    problems = check_decisions(root) + check_links(root) + check_manifest(root)
    for p in problems:
        print(p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
