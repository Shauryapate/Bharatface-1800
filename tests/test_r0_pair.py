"""The R0 pair check (ops/r0/r0_pair.py) - synthetic stores only, in tmp_path.

Pins the tool's behaviour (manifest-changeset-1: fixed error lines, no traceback).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from bharatface.studies.fusion import SHARED_STORE_FIELDS

OPS = Path(__file__).resolve().parents[1] / "ops" / "r0"
sys.path.insert(0, str(OPS))
sys.dont_write_bytecode = True  # keep ops/r0 free of new caches (A135: no host tool reads them)

import r0_pair  # noqa: E402

SCRIPT = OPS / "r0_pair.py"
A, B = r0_pair.STORES
PY = [
    sys.executable,
    "-I",
    "-B",
    "-X",
    "pycache_prefix=/proc/bf-no-pycache",
    "--check-hash-based-pycs",
    "always",
]


def _meta(tag="common"):
    return {f: f"VALUE-SENTINEL-{tag}-{f}" for f in SHARED_STORE_FIELDS}


def _write(root, name, meta):
    d = root / "embeddings" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(meta))


def _world(tmp_path, a=None, b=None):
    _write(tmp_path, A, a if a is not None else _meta())
    _write(tmp_path, B, b if b is not None else _meta())
    return tmp_path


def _snapshot(root):
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
    }


def _run(root, *args):
    before = _snapshot(root)
    proc = subprocess.run(
        [*PY, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        cwd="/",
        env={"PATH": "/usr/bin:/bin"},
    )
    assert _snapshot(root) == before  # the script writes nothing
    return proc


def test_there_are_twelve_shared_fields():
    assert len(SHARED_STORE_FIELDS) == 12


# ---------------------------------------------------------------- compare()


def test_compare_agreeing_stores_return_nothing(tmp_path):
    assert r0_pair.compare(_world(tmp_path)) == []


@pytest.mark.parametrize(
    "fields",
    [
        ["version"],
        ["rows"],
        ["split", "counts"],
        list(SHARED_STORE_FIELDS),
    ],
)
def test_compare_returns_exactly_the_differing_fields_in_shared_order(tmp_path, fields):
    b = _meta()
    for f in fields:
        b[f] = "VALUE-SENTINEL-other"
    expected = [f for f in SHARED_STORE_FIELDS if f in fields]
    assert r0_pair.compare(_world(tmp_path, b=b)) == expected


def test_compare_ignores_fields_outside_shared_store_fields_even_index_sha256(tmp_path):
    """Pins a gap: P2's own pair condition compares index_sha256; this check does not.

    A differing index_sha256 or an extra key on one store is NOT reported.
    """
    a, b = _meta(), _meta()
    a["index_sha256"], b["index_sha256"] = "VALUE-SENTINEL-1", "VALUE-SENTINEL-2"
    b["extra_key"] = "VALUE-SENTINEL-3"
    assert r0_pair.compare(_world(tmp_path, a, b)) == []


def test_compare_reports_a_field_missing_from_one_store(tmp_path):
    a, b = _meta(), _meta()
    del a["crops"]  # missing in the first store only
    del b["rows"]  # missing in the second store only
    assert r0_pair.compare(_world(tmp_path, a, b)) == ["crops", "rows"]


# ------------------------------------------------------------ as a subprocess


def test_subprocess_agreement_exits_zero_with_exact_message(tmp_path):
    proc = _run(_world(tmp_path), str(tmp_path))
    assert proc.returncode == 0
    assert proc.stdout == "stores agree on 12 fields\n"
    assert proc.stderr == ""


def test_subprocess_mismatch_exits_one_naming_fields_but_no_values(tmp_path):
    a, b = _meta("left"), _meta("right")
    b["version"] = "VALUE-SENTINEL-1"
    b["rows"] = "VALUE-SENTINEL-2"
    proc = _run(_world(tmp_path, a, b), str(tmp_path))
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert proc.stderr.startswith("STOP: the stores differ in")
    # every field differs because the tags differ; only names are printed
    for f in SHARED_STORE_FIELDS:
        assert f in proc.stderr
    assert "VALUE-SENTINEL" not in proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr


def test_subprocess_mismatch_in_one_field_names_only_that_field(tmp_path):
    b = _meta()
    b["counts"] = "VALUE-SENTINEL-1"
    proc = _run(_world(tmp_path, b=b), str(tmp_path))
    assert proc.returncode == 1 and proc.stdout == ""
    assert proc.stderr == "STOP: the stores differ in ['counts']\n"
    assert "VALUE-SENTINEL" not in proc.stderr


# ---------------------------------------------------------------- error paths


def test_unexpected_error_prints_one_fixed_line_without_the_path(tmp_path):
    # The former known gap (A138 draft), closed on manifest-changeset-1: an error
    # other than a mismatch prints one fixed line, never a traceback or a path.
    _write(tmp_path, A, _meta())  # the second store is missing
    proc = _run(tmp_path, str(tmp_path))
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert proc.stderr == "STOP: the pair check failed (internal error)\n"


def test_malformed_json_fails_without_printing_any_metadata_value(tmp_path):
    _world(tmp_path)
    (tmp_path / "embeddings" / B / "meta.json").write_text('{"version": "VALUE-SENTINEL-1" oops')
    proc = _run(tmp_path, str(tmp_path))
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert proc.stderr == "STOP: the pair check failed (internal error)\n"


def test_no_argument_is_refused_with_the_usage(tmp_path):
    proc = _run(_world(tmp_path))
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert proc.stderr == "STOP: usage: r0_pair.py PRIVATE_ROOT\n"
