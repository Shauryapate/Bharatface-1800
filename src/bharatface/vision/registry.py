"""Model registry: which weight files exist, where they come from, and whether
the file on disk is the one that was vetted.

Every model is named in ``models.yaml`` (shipped inside the package) with its
file name, SHA-256, licence and source. :func:`require` is the only way the rest
of the code obtains a model path, and it refuses a file whose hash differs from
the pinned value. That gives three guarantees:

* a truncated download or a corrupted file fails loudly instead of producing
  subtly wrong detections;
* a substituted file (a different model under the same name) cannot be used;
* every result can be traced to an exact model, because the hash is recorded
  next to it.

Weights are never stored in the repository (the privacy guard blocks ``.onnx``)
and never baked into an image: they are mounted read-only.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from ..errors import BharatFaceError

MAX_DOWNLOAD_BYTES = 400 * 1024 * 1024
DOWNLOAD_TIMEOUT_S = 120


class ModelError(BharatFaceError):
    """A model is missing, unpinned or does not match its pinned hash."""


@dataclass(frozen=True)
class ModelSpec:
    name: str
    file: str
    sha256: str | None
    kind: str
    licence: str
    import_from: str | None
    url: str | None

    def path(self, models_root: Path) -> Path:
        return models_root / self.file


def manifest() -> dict[str, ModelSpec]:
    text = resources.files("bharatface.vision").joinpath("models.yaml").read_text("utf-8")
    data: dict[str, Any] = yaml.safe_load(text) or {}
    return {
        name: ModelSpec(
            name=name,
            file=str(entry["file"]),
            sha256=(str(entry["sha256"]).lower() if entry.get("sha256") else None),
            kind=str(entry.get("kind", "")),
            licence=str(entry.get("licence", "")),
            import_from=entry.get("import_from"),
            url=entry.get("url"),
        )
        for name, entry in data.items()
    }


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Verification:
    name: str
    present: bool
    pinned: bool
    matches: bool
    sha256: str | None
    size_bytes: int | None

    @property
    def ok(self) -> bool:
        return self.present and self.pinned and self.matches

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.name,
            "present": self.present,
            "pinned": self.pinned,
            "hash_matches": self.matches,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "ok": self.ok,
        }


def verify(models_root: Path, spec: ModelSpec) -> Verification:
    path = spec.path(models_root)
    if not path.is_file():
        return Verification(spec.name, False, spec.sha256 is not None, False, None, None)
    actual = sha256_of(path)
    return Verification(
        name=spec.name,
        present=True,
        pinned=spec.sha256 is not None,
        matches=spec.sha256 == actual,
        sha256=actual,
        size_bytes=path.stat().st_size,
    )


def require(models_root: Path, name: str) -> Path:
    """Return the path of a verified model, or raise :class:`ModelError`."""
    specs = manifest()
    if name not in specs:
        raise ModelError(f"unknown model '{name}'")
    result = verify(models_root, specs[name])
    if not result.present:
        raise ModelError(f"model '{name}' is not installed; run 'make models'")
    if not result.pinned:
        raise ModelError(f"model '{name}' has no pinned SHA-256 in models.yaml")
    if not result.matches:
        raise ModelError(f"model '{name}' does not match its pinned SHA-256; refusing it")
    return specs[name].path(models_root)


def _download(url: str, target: Path) -> None:
    if not url.startswith("https://"):
        raise ModelError("only https downloads are allowed")
    # The scheme is checked above: only https reaches urlopen.
    request = urllib.request.Request(url, headers={"User-Agent": "model-fetch/1.0"})  # noqa: S310
    tmp = target.with_suffix(target.suffix + ".part")
    received = 0
    with (
        urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_S) as response,  # noqa: S310
        tmp.open("wb") as handle,
    ):
        for block in iter(lambda: response.read(1 << 20), b""):
            received += len(block)
            if received > MAX_DOWNLOAD_BYTES:
                handle.close()
                tmp.unlink(missing_ok=True)
                raise ModelError("download exceeds the size limit")
            handle.write(block)
    tmp.replace(target)


def install(models_root: Path, spec: ModelSpec, import_root: Path | None = None) -> str:
    """Put one model in place: import a local copy if one is configured, else download.

    Returns what happened: ``present``, ``imported`` or ``downloaded``. A file
    that is already present and matches is left untouched. A pinned file that
    does not match after installing is deleted again and an error is raised.
    """
    target = spec.path(models_root)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and spec.sha256 and sha256_of(target) == spec.sha256:
        return "present"

    if spec.import_from:
        if import_root is None:
            raise ModelError(f"'{spec.name}' is imported from a local copy; no import folder given")
        source = import_root / spec.import_from
        if not source.is_file():
            raise ModelError(f"local copy for '{spec.name}' not found in the import folder")
        shutil.copyfile(source, target)
        action = "imported"
    elif spec.url:
        _download(spec.url, target)
        action = "downloaded"
    else:
        raise ModelError(f"'{spec.name}' has neither a local source nor a URL")

    if spec.sha256 and sha256_of(target) != spec.sha256:
        target.unlink(missing_ok=True)
        raise ModelError(f"'{spec.name}' did not match its pinned SHA-256 and was removed")
    return action
