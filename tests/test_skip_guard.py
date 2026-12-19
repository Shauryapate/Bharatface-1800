"""The opt-in BF_FAIL_ON_SKIP guard in tests/conftest.py (synthetic test files only)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

CONFTEST = Path(__file__).with_name("conftest.py")


@pytest.fixture
def sandbox(pytester):
    shutil.copy(CONFTEST, pytester.path / "conftest.py")
    return pytester


def _run(sandbox, monkeypatch, enabled: bool, **files):
    monkeypatch.setenv("BF_FAIL_ON_SKIP", "1" if enabled else "0")
    sandbox.makepyfile(**files)
    return sandbox.runpytest_subprocess("-p", "no:cacheprovider")


SKIPPED = "import pytest\n\ndef test_a():\n    pytest.skip('x')\n\ndef test_b():\n    pass\n"


def test_inert_without_the_variable(sandbox, monkeypatch):
    assert _run(sandbox, monkeypatch, False, test_s=SKIPPED).ret == 0


def test_an_unexpected_skip_fails_the_run(sandbox, monkeypatch):
    result = _run(sandbox, monkeypatch, True, test_s=SKIPPED)
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.stdout.fnmatch_lines(["*1 unexpected skip(s):*"])


def test_xfail_is_not_a_skip(sandbox, monkeypatch):
    src = "import pytest\n\n@pytest.mark.xfail\ndef test_x():\n    assert False\n"
    assert _run(sandbox, monkeypatch, True, test_x=src).ret == 0


def test_a_module_level_skip_fails_the_run(sandbox, monkeypatch):
    mod = "import pytest\npytest.skip('x', allow_module_level=True)\n"
    ok = "def test_ok():\n    pass\n"
    result = _run(sandbox, monkeypatch, True, test_m=mod, test_ok=ok)
    assert result.ret == pytest.ExitCode.TESTS_FAILED
