from __future__ import annotations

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
