"""No source file may be hidden from Git by an ignore rule.

Regression for a phase-3 finding: the bare ``data/`` and ``private/`` rules in
``.gitignore`` (meant for stray private-data folders) matched three source
folders at any depth, so the whole data layer was silently left out of every
commit. Runs where Git and the repository exist (native runs); skips in the
test container, which has neither.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("src", "backend", "frontend/src", "tests", "docs", "docker", "discovery")
SOURCE_SUFFIXES = {".py", ".js", ".yaml", ".yml", ".md", ".toml", ".json", ".css", ".html"}
SKIP_DIRS = {"__pycache__", "node_modules", "dist"}

needs_git = pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT / ".git").exists(),
    reason="needs git and the repository",
)


def _source_files() -> list[str]:
    files = []
    for top in SOURCE_DIRS:
        for dirpath, dirnames, filenames in os.walk(ROOT / top):
            dirnames[:] = [
                d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")
            ]
            for name in filenames:
                if Path(name).suffix in SOURCE_SUFFIXES:
                    files.append((Path(dirpath) / name).relative_to(ROOT).as_posix())
    return files


@needs_git
def test_no_source_file_is_git_ignored():
    files = _source_files()
    assert len(files) > 50
    done = subprocess.run(  # noqa: S603 - fixed arguments, no shell
        ["git", "check-ignore", "--no-index", "--stdin"],  # noqa: S607 - git from PATH
        cwd=ROOT,
        input="\n".join(files),
        capture_output=True,
        text=True,
        check=False,
    )
    ignored = done.stdout.split()
    assert ignored == [], f"{len(ignored)} source file(s) ignored, e.g. {ignored[:3]}"


@needs_git
def test_stray_private_data_folders_are_still_ignored():
    """The fix must not weaken the protection it was carved out of."""
    probes = ["runs/x/data/emb.npy", "data/photo.jpg", "notes/private/x.txt", "crops/a/b.png"]
    done = subprocess.run(  # noqa: S603 - fixed arguments, no shell
        ["git", "check-ignore", "--no-index", "--stdin"],  # noqa: S607 - git from PATH
        cwd=ROOT,
        input="\n".join(probes),
        capture_output=True,
        text=True,
        check=False,
    )
    assert sorted(done.stdout.split()) == sorted(probes)
