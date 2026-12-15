"""Tests for tools/check_docs.py using synthetic trees only."""

import hashlib
import re
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "check_docs.py"
HEX64 = re.compile(r"[0-9a-f]{64}")


def row(n, extra=""):
    return f"| A{n} | x{extra} | y | z |\n"


def build(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "04_DECISIONS.md").write_text(
        "| A91 | a | b | c | d | e | f | g |\n" + row(119) + row(120) + row(121)
    )
    (tmp_path / "README.md").write_text("[d](docs/other.md#top) [w](https://x.y/z) [a](#a)\n")
    (tmp_path / "docs" / "other.md").write_text("ok\n")
    (tmp_path / "src" / "bharatface" / "__pycache__").mkdir(parents=True)
    (tmp_path / "src" / "bharatface" / "m.py").write_text("print(1)\n")
    (tmp_path / "src" / "bharatface" / "__pycache__" / "m.pyc").write_bytes(b"x")
    (tmp_path / "ops" / "r0").mkdir(parents=True)
    (tmp_path / "ops" / "r0" / "s.sh").write_text("echo\n")
    write_manifest(tmp_path)


def write_manifest(tmp_path):
    lines = []
    for rel in ("ops/r0/s.sh", "src/bharatface/m.py"):
        digest = hashlib.sha256((tmp_path / rel).read_bytes()).hexdigest()
        lines.append(f"{digest}  {rel}\n")
    (tmp_path / "ops" / "r0" / "approved-code.sha256").write_text("".join(lines))


def run(tmp_path):
    r = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), str(tmp_path)], capture_output=True, text=True
    )
    assert not HEX64.search(r.stdout + r.stderr)
    return r.returncode, r.stdout


def test_clean(tmp_path):
    build(tmp_path)
    assert run(tmp_path) == (0, "")


def test_bad_pipes_from_a119_only(tmp_path):
    build(tmp_path)
    (tmp_path / "docs" / "04_DECISIONS.md").write_text(
        "| A91 | a | b | c | d | e | f | g |\n" + row(119) + row(120, " | extra")
    )
    code, out = run(tmp_path)
    assert code == 1
    assert out.strip() == "decisions: A120 does not have exactly 5 pipes"


def test_gap_and_duplicate(tmp_path):
    build(tmp_path)
    (tmp_path / "docs" / "04_DECISIONS.md").write_text(row(119) + row(121) + row(121))
    code, out = run(tmp_path)
    assert code == 1
    assert "A121 follows A119" in out
    assert "A121 is duplicated" in out


def test_broken_link(tmp_path):
    build(tmp_path)
    (tmp_path / "docs" / "sub").mkdir()
    (tmp_path / "docs" / "sub" / "p.md").write_text("x\n[t](../nope.md#a)\n")
    code, out = run(tmp_path)
    assert code == 1
    assert out.strip() == "docs/sub/p.md:2: broken link target ../nope.md"


def test_manifest_missing_extra_and_mismatch(tmp_path):
    build(tmp_path)
    (tmp_path / "ops" / "r0" / "new.py").write_text("n\n")
    (tmp_path / "ops" / "r0" / "s.sh").write_text("changed\n")
    man = tmp_path / "ops" / "r0" / "approved-code.sha256"
    man.write_text(man.read_text() + "0" * 64 + "  ops/r0/gone.py\n")
    code, out = run(tmp_path)
    assert code == 1
    assert "missing from manifest: ops/r0/new.py" in out
    assert "listed but not covered: ops/r0/gone.py" in out
    assert "content differs from entry: ops/r0/s.sh" in out
    assert "m.py" not in out and "pyc" not in out


def test_manifest_order_and_duplicate_paths(tmp_path):
    build(tmp_path)
    man = tmp_path / "ops" / "r0" / "approved-code.sha256"
    first, second = man.read_text().splitlines(keepends=True)
    man.write_text(second + first)
    code, out = run(tmp_path)
    assert code == 1
    assert out.strip() == "manifest: paths are not in sorted (LC_ALL=C) order"
    man.write_text(first + first + second)
    code, out = run(tmp_path)
    assert code == 1
    assert out.strip() == "manifest: line 2 repeats a listed path: ops/r0/s.sh"
