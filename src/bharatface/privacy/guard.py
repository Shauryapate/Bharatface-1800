"""Privacy guard: stops private data from entering Git.

Runs as a pre-commit hook (``--staged``), in CI (``--tracked``) and on demand
(``--tree`` or explicit paths). Standard library only.

What is blocked
---------------
* Data, model and archive file types: images, arrays, tables, weights,
  spreadsheets, archives, databases.
* Any binary file and any file over the size limit, unless it is listed with
  its SHA-256 in ``.privacy-allowlist``.
* Paths inside private folders, and real ``.env`` files.
* Text that contains a dataset-style image filename.
* Text that contains a known employee ID. IDs are never stored in the
  repository: the check compares HMAC-SHA256 digests of every 5–8 digit
  token against a denylist kept in the private folder (created in phase 2).

What is printed
---------------
Only the file path and the rule that fired, never the matched text. A path
that itself looks sensitive is printed as ``<redacted path N>``.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import os
import re
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

MAX_BYTES_DEFAULT = 1_500_000
SNIFF_BYTES = 8192

BLOCKED_EXTENSIONS = frozenset(
    {
        # images
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".gif",
        ".webp",
        ".tif",
        ".tiff",
        ".heic",
        ".ico",
        # arrays, tables, serialised objects
        ".npy",
        ".npz",
        ".parquet",
        ".feather",
        ".arrow",
        ".pkl",
        ".pickle",
        ".h5",
        ".hdf5",
        ".joblib",
        ".mat",
        # model weights
        ".onnx",
        ".pt",
        ".pth",
        ".ckpt",
        ".safetensors",
        ".tflite",
        ".pb",
        ".params",
        ".dat",
        # spreadsheets and documents that may hold labels
        ".xlsx",
        ".xls",
        ".xlsm",
        ".ods",
        # archives and databases
        ".zip",
        ".tar",
        ".gz",
        ".tgz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".duckdb",
    }
)
BLOCKED_DIR_NAMES = frozenset({"bharatface-private", "crops", "embeddings", "secrets"})
BLOCKED_TOP_LEVEL = frozenset({"models", "data", "private", "runs"})
ALLOWED_ENV_FILES = frozenset({".env.example", ".env.private", ".env.demo"})

IMAGE_NAME = re.compile(r"(?:punch_photo|profile)_\d{10,}_\d{3,}", re.IGNORECASE)
# 5-8 digits not inside a longer number or a decimal ("1.234567"), but allowed before a
# file extension ("234567.md"), which is how an ID in a filename appears.
ID_TOKEN = re.compile(r"(?<!\d)(?<!\d\.)\d{5,8}(?!\d)(?!\.\d)")
# The same id written as a spreadsheet number ("234567.0"), which is how Excel
# stores it. Only an all-zero fraction counts, so "1.234567" and "234567.5" are
# still treated as measurements, not ids.
ID_AS_FLOAT = re.compile(r"(?<!\d)(?<!\d\.)(\d{5,8})\.0+(?!\d)")

ALLOWLIST_FILE = ".privacy-allowlist"
DENYLIST_KEY = "secrets/id_hmac.key"
DENYLIST_DIGESTS = "secrets/id_denylist.txt"


@dataclass(frozen=True)
class Finding:
    path: str
    rule: str


@dataclass(frozen=True)
class IdDenylist:
    key: bytes
    digests: frozenset[str]

    @classmethod
    def load(cls, private_root: Path) -> IdDenylist | None:
        key_file, digest_file = private_root / DENYLIST_KEY, private_root / DENYLIST_DIGESTS
        if not (key_file.is_file() and digest_file.is_file()):
            return None
        digests = frozenset(
            line.strip().lower() for line in digest_file.read_text().splitlines() if line.strip()
        )
        return cls(key=key_file.read_bytes().strip(), digests=digests)

    def digest(self, token: str) -> str:
        return hmac.new(self.key, token.encode(), hashlib.sha256).hexdigest()

    def contains_known_id(self, text: str) -> bool:
        tokens = set(ID_TOKEN.findall(text)) | set(ID_AS_FLOAT.findall(text))
        return any(self.digest(tok) in self.digests for tok in tokens)


def load_allowlist(repo_root: Path) -> dict[str, str]:
    """Map path -> expected SHA-256 from ``.privacy-allowlist`` (``<sha256>  <path>`` lines)."""
    file = repo_root / ALLOWLIST_FILE
    allowed: dict[str, str] = {}
    if not file.is_file():
        return allowed
    for line in file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, path = line.partition(" ")
        allowed[path.strip()] = digest.strip().lower()
    return allowed


def _path_rules(path: PurePosixPath) -> str | None:
    parts = path.parts
    if parts and parts[0] in BLOCKED_TOP_LEVEL:
        return f"private top-level folder '{parts[0]}/'"
    for part in parts[:-1]:
        if part in BLOCKED_DIR_NAMES:
            return f"private folder '{part}/'"
    name = path.name
    if name == ".env" or (name.startswith(".env.") and name not in ALLOWED_ENV_FILES):
        return "environment file"
    if path.suffix.lower() in BLOCKED_EXTENSIONS:
        return f"blocked file type '{path.suffix.lower()}'"
    return None


def check_file(
    rel_path: str,
    data: bytes,
    allowlist: dict[str, str],
    denylist: IdDenylist | None,
    max_bytes: int = MAX_BYTES_DEFAULT,
) -> list[str]:
    """Return the rules a single file breaks (empty list = clean)."""
    rules: list[str] = []
    path = PurePosixPath(rel_path)
    expected = allowlist.get(rel_path)
    allowlisted = False
    if expected is not None:
        if hashlib.sha256(data).hexdigest() == expected:
            allowlisted = True
        else:
            rules.append("allowlisted file changed (SHA-256 mismatch)")

    if not allowlisted:
        rule = _path_rules(path)
        if rule:
            rules.append(rule)
        if len(data) > max_bytes:
            rules.append(f"file larger than {max_bytes} bytes")
        if b"\x00" in data[:SNIFF_BYTES]:
            rules.append("binary file")

    if b"\x00" not in data[:SNIFF_BYTES]:
        text = data.decode("utf-8", errors="ignore")
        if IMAGE_NAME.search(text) or IMAGE_NAME.search(rel_path):
            rules.append("dataset image filename in content or path")
        if denylist and (denylist.contains_known_id(text) or denylist.contains_known_id(rel_path)):
            rules.append("known employee ID (value not shown)")
    return rules


def _display_path(rel_path: str, denylist: IdDenylist | None, counter: list[int]) -> str:
    sensitive = IMAGE_NAME.search(rel_path) or (denylist and denylist.contains_known_id(rel_path))
    if sensitive:
        counter[0] += 1
        return f"<redacted path {counter[0]}>"
    return rel_path


def _git(repo_root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=repo_root, check=True, capture_output=True).stdout


def iter_staged(repo_root: Path) -> Iterable[tuple[str, bytes]]:
    out = _git(repo_root, "diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR")
    for raw in filter(None, out.split(b"\x00")):
        rel = raw.decode("utf-8", errors="replace")
        yield rel, _git(repo_root, "show", f":{rel}")  # staged content, not the working copy


def iter_tracked(repo_root: Path) -> Iterable[tuple[str, bytes]]:
    out = _git(repo_root, "ls-files", "-z")
    for raw in filter(None, out.split(b"\x00")):
        rel = raw.decode("utf-8", errors="replace")
        file = repo_root / rel
        if file.is_file():
            yield rel, file.read_bytes()


TREE_SKIP = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "dist",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "htmlcov",
        ".coverage",
    }
)


# Local tool artifacts already excluded by .gitignore. Skipped in --tree mode only;
# --staged and --tracked still check every file Git would see.
TREE_SKIP_FILES = frozenset({".coverage"})


def iter_tree(repo_root: Path) -> Iterable[tuple[str, bytes]]:
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in TREE_SKIP and not d.endswith(".egg-info")
        )
        for name in sorted(filenames):
            if name in TREE_SKIP_FILES:
                continue
            file = Path(dirpath) / name
            yield file.relative_to(repo_root).as_posix(), file.read_bytes()


def run(
    files: Iterable[tuple[str, bytes]],
    repo_root: Path,
    private_root: Path | None,
    max_bytes: int = MAX_BYTES_DEFAULT,
    out=None,
) -> int:
    out = out or sys.stdout
    allowlist = load_allowlist(repo_root)
    denylist = IdDenylist.load(private_root) if private_root else None
    counter = [0]
    findings: list[Finding] = []
    checked = 0
    for rel, data in files:
        checked += 1
        for rule in check_file(rel, data, allowlist, denylist, max_bytes):
            findings.append(Finding(_display_path(rel, denylist, counter), rule))

    for finding in findings:
        print(f"BLOCKED  {finding.path}  -- {finding.rule}", file=out)
    status = "ID denylist active" if denylist else "ID denylist not configured"
    verdict = "FAILED" if findings else "passed"
    print(
        f"privacy guard {verdict}: {checked} file(s) checked, {len(findings)} finding(s); {status}",
        file=out,
    )
    return 1 if findings else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="privacy-guard", description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true", help="check files staged for commit")
    mode.add_argument("--tracked", action="store_true", help="check every file tracked by Git")
    mode.add_argument("--tree", action="store_true", help="walk the folder (no Git needed)")
    mode.add_argument("--paths", nargs="+", help="check these files")
    parser.add_argument("--repo", default=".", help="repository root (default: current folder)")
    parser.add_argument("--max-bytes", type=int, default=MAX_BYTES_DEFAULT)
    args = parser.parse_args(argv)

    repo_root = Path(args.repo).resolve()
    private_env = os.environ.get("BF_PRIVATE_ROOT", "~/bharatface-private")
    private_root = Path(private_env).expanduser()
    try:
        if args.staged:
            files = iter_staged(repo_root)
        elif args.tracked:
            files = iter_tracked(repo_root)
        elif args.tree:
            files = iter_tree(repo_root)
        else:
            files = (
                (Path(p).resolve().relative_to(repo_root).as_posix(), Path(p).read_bytes())
                for p in args.paths
            )
        return run(files, repo_root, private_root, args.max_bytes)
    except (subprocess.CalledProcessError, OSError, ValueError) as exc:
        print(f"privacy guard ERROR: {type(exc).__name__}; refusing to pass", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
