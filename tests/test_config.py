from pathlib import Path

import pytest

from bharatface.config import ConfigError, load_settings


def test_defaults_match_owner_budget():
    s = load_settings(env={"BF_PRIVATE_ROOT": "/tmp/x"})
    assert s.resources.max_workers == 3
    assert s.resources.memory_limit_gb == 4
    assert s.paths.dataset_root is None
    assert s.api.host == "127.0.0.1"
    assert s.source == "defaults+env:BF_PRIVATE_ROOT"


def test_env_overrides_and_home_expansion():
    s = load_settings(env={"BF_DATASET_ROOT": "~/somewhere", "BF_MAX_WORKERS": "2"})
    assert s.paths.dataset_root == Path.home() / "somewhere"
    assert s.resources.max_workers == 2
    assert s.paths.private_root == Path.home() / "bharatface-private"


def test_file_override_is_deep_merged(tmp_path):
    cfg = tmp_path / "local.yaml"
    cfg.write_text("resources:\n  max_workers: 1\napi:\n  port: 9000\n")
    s = load_settings(cfg, env={})
    assert s.resources.max_workers == 1
    assert s.resources.memory_limit_gb == 4  # untouched key survives the merge
    assert s.api.port == 9000
    assert s.api.cors_origins  # list kept from defaults


@pytest.mark.parametrize(
    "env",
    [
        {"BF_MAX_WORKERS": "0"},
        {"BF_MAX_WORKERS": "99"},
        {"BF_MAX_WORKERS": "three"},
        {"BF_MEMORY_LIMIT_GB": "64"},
        {"BF_API_PORT": "70000"},
    ],
)
def test_invalid_values_are_rejected(env):
    with pytest.raises(ConfigError):
        load_settings(env=env)


def test_missing_config_file_message_has_no_path(tmp_path):
    missing = tmp_path / "secret-folder" / "nope.yaml"
    with pytest.raises(ConfigError) as err:
        load_settings(missing, env={})
    assert "secret-folder" not in str(err.value)


def test_settings_are_immutable():
    s = load_settings(env={})
    with pytest.raises(AttributeError):
        s.resources.max_workers = 8  # type: ignore[misc]
