"""Configuration loading.

Order of precedence, lowest to highest:

1. ``defaults.yaml`` shipped inside the package.
2. A YAML file named by ``BF_CONFIG`` (or passed to :func:`load_settings`).
3. Environment variables listed in :data:`ENV_OVERRIDES`.

Settings are immutable dataclasses so nothing can change them mid-run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

ENV_OVERRIDES: dict[str, tuple[str, ...]] = {
    "BF_DATASET_ROOT": ("paths", "dataset_root"),
    "BF_PRIVATE_ROOT": ("paths", "private_root"),
    "BF_MODELS_ROOT": ("paths", "models_root"),
    "BF_MAX_WORKERS": ("resources", "max_workers"),
    "BF_MEMORY_LIMIT_GB": ("resources", "memory_limit_gb"),
    "BF_API_HOST": ("api", "host"),
    "BF_API_PORT": ("api", "port"),
}


class ConfigError(ValueError):
    """Raised when configuration is missing or invalid."""


@dataclass(frozen=True)
class Paths:
    dataset_root: Path | None
    private_root: Path
    models_root: Path


@dataclass(frozen=True)
class Resources:
    max_workers: int
    memory_limit_gb: float
    worker_ceiling: int
    memory_ceiling_gb: float


@dataclass(frozen=True)
class ServerSettings:
    host: str
    port: int
    cors_origins: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Settings:
    project_name: str
    paths: Paths
    resources: Resources
    api: ServerSettings
    demo: ServerSettings
    source: str  # where the non-default values came from, for diagnostics


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path.name}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config file must contain a mapping: {path.name}")
    return data


def _apply_env(tree: dict[str, Any], env: dict[str, str]) -> list[str]:
    applied = []
    for var, (section, key) in ENV_OVERRIDES.items():
        if var in env and env[var] != "":
            tree.setdefault(section, {})[key] = env[var]
            applied.append(var)
    return applied


def _as_int(value: Any, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be an integer") from exc


def _as_float(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be a number") from exc


def _server(tree: dict[str, Any], name: str) -> ServerSettings:
    section = tree.get(name) or {}
    port = _as_int(section.get("port"), f"{name}.port")
    if not 1 <= port <= 65535:
        raise ConfigError(f"{name}.port out of range")
    return ServerSettings(
        host=str(section.get("host", "127.0.0.1")),
        port=port,
        cors_origins=tuple(str(o) for o in section.get("cors_origins", []) or []),
    )


def load_settings(
    config_file: str | os.PathLike[str] | None = None,
    env: dict[str, str] | None = None,
) -> Settings:
    """Build validated settings from defaults, an optional file and the environment."""
    env = dict(os.environ if env is None else env)
    defaults_text = resources.files("bharatface").joinpath("defaults.yaml").read_text("utf-8")
    tree: dict[str, Any] = yaml.safe_load(defaults_text)
    sources = ["defaults"]

    file_name = config_file or env.get("BF_CONFIG")
    if file_name:
        tree = _deep_merge(tree, _read_yaml(Path(file_name).expanduser()))
        sources.append("file")
    applied = _apply_env(tree, env)
    if applied:
        sources.append("env:" + ",".join(sorted(applied)))

    paths = tree.get("paths") or {}
    dataset_raw = str(paths.get("dataset_root") or "").strip()
    private_raw = str(paths.get("private_root") or "").strip()
    models_raw = str(paths.get("models_root") or "~/bharatface-models").strip()
    if not private_raw:
        raise ConfigError("paths.private_root must be set")

    res = tree.get("resources") or {}
    resources_ = Resources(
        max_workers=_as_int(res.get("max_workers"), "resources.max_workers"),
        memory_limit_gb=_as_float(res.get("memory_limit_gb"), "resources.memory_limit_gb"),
        worker_ceiling=_as_int(res.get("worker_ceiling", 8), "resources.worker_ceiling"),
        memory_ceiling_gb=_as_float(
            res.get("memory_ceiling_gb", 12), "resources.memory_ceiling_gb"
        ),
    )
    if not 1 <= resources_.max_workers <= resources_.worker_ceiling:
        raise ConfigError(
            f"resources.max_workers must be between 1 and {resources_.worker_ceiling}"
        )
    if not 0.5 <= resources_.memory_limit_gb <= resources_.memory_ceiling_gb:
        raise ConfigError(
            f"resources.memory_limit_gb must be between 0.5 and {resources_.memory_ceiling_gb}"
        )

    return Settings(
        project_name=str((tree.get("project") or {}).get("name", "BharatFace-1800")),
        paths=Paths(
            dataset_root=Path(dataset_raw).expanduser() if dataset_raw else None,
            private_root=Path(private_raw).expanduser(),
            models_root=Path(models_raw).expanduser(),
        ),
        resources=resources_,
        api=_server(tree, "api"),
        demo=_server(tree, "demo"),
        source="+".join(sources),
    )
