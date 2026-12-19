from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    """Tests never see the owner's real configuration or private folder."""
    for var in (
        "BF_CONFIG",
        "BF_DATASET_ROOT",
        "BF_MODELS_ROOT",
        "BF_MAX_WORKERS",
        "BF_MEMORY_LIMIT_GB",
        "BF_API_HOST",
        "BF_API_PORT",
        "CORS_ORIGINS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(tmp_path / "private-root"))


# Opt-in guard against silent skips (CI sets BF_FAIL_ON_SKIP=1). Skips in the
# vision-model tests are expected (models are not present), all others fail the run.
_SKIP_ALLOWED = "tests/test_vision_models.py"
_unexpected_skips: list[str] = []


def _fail_on_skip_enabled() -> bool:
    return os.environ.get("BF_FAIL_ON_SKIP") == "1"


def _record_skip(report):
    if (
        _fail_on_skip_enabled()
        and report.skipped
        and not hasattr(report, "wasxfail")
        and not report.nodeid.startswith(_SKIP_ALLOWED)
    ):
        _unexpected_skips.append(report.nodeid)


def pytest_runtest_logreport(report):
    _record_skip(report)


def pytest_collectreport(report):
    _record_skip(report)


def pytest_sessionfinish(session, exitstatus):
    if _fail_on_skip_enabled() and _unexpected_skips and session.exitstatus == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter):
    if _fail_on_skip_enabled() and _unexpected_skips:
        terminalreporter.section("BF_FAIL_ON_SKIP")
        terminalreporter.write_line(f"{len(_unexpected_skips)} unexpected skip(s):")
        for nodeid in _unexpected_skips[:20]:
            terminalreporter.write_line(f"  {nodeid}")
