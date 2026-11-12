"""Model registry: hashes are enforced, sources are restricted."""

from __future__ import annotations

import hashlib

import pytest

from bharatface.vision import registry


def _spec(tmp_path, content: bytes, *, pinned: bool = True, import_from=None, url=None):
    sha = hashlib.sha256(content).hexdigest() if pinned else None
    return registry.ModelSpec(
        name="m",
        file="sub/m.onnx",
        sha256=sha,
        kind="detector",
        licence="test",
        import_from=import_from,
        url=url,
    )


def test_manifest_lists_the_phase3_models():
    specs = registry.manifest()
    assert {"scrfd_10g", "yunet_2023mar", "astronaut_png"} <= set(specs)
    for spec in specs.values():
        assert spec.sha256 and len(spec.sha256) == 64, spec.name  # every entry pinned
        assert spec.licence
        assert spec.import_from or (spec.url and spec.url.startswith("https://"))


def test_verify_reports_missing_file(tmp_path):
    result = registry.verify(tmp_path, _spec(tmp_path, b"weights"))
    assert not result.present and not result.ok


def test_verify_detects_a_changed_file(tmp_path):
    spec = _spec(tmp_path, b"weights")
    path = spec.path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"different weights")
    result = registry.verify(tmp_path, spec)
    assert result.present and not result.matches and not result.ok


def test_unpinned_model_is_not_ok(tmp_path):
    spec = _spec(tmp_path, b"weights", pinned=False)
    path = spec.path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"weights")
    assert not registry.verify(tmp_path, spec).ok


def test_require_refuses_a_mismatched_model(tmp_path, monkeypatch):
    spec = _spec(tmp_path, b"weights")
    monkeypatch.setattr(registry, "manifest", lambda: {"m": spec})
    path = spec.path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"tampered")
    with pytest.raises(registry.ModelError, match="does not match"):
        registry.require(tmp_path, "m")
    path.write_bytes(b"weights")
    assert registry.require(tmp_path, "m") == path


def test_require_unknown_and_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "manifest", lambda: {"m": _spec(tmp_path, b"w")})
    with pytest.raises(registry.ModelError, match="unknown"):
        registry.require(tmp_path, "other")
    with pytest.raises(registry.ModelError, match="not installed"):
        registry.require(tmp_path, "m")


def test_install_imports_a_local_copy_and_verifies_it(tmp_path):
    source_root = tmp_path / "import"
    (source_root / "pack").mkdir(parents=True)
    (source_root / "pack" / "m.onnx").write_bytes(b"weights")
    spec = _spec(tmp_path, b"weights", import_from="pack/m.onnx")
    models = tmp_path / "models"
    assert registry.install(models, spec, source_root) == "imported"
    assert registry.install(models, spec, source_root) == "present"  # idempotent
    assert registry.verify(models, spec).ok


def test_install_removes_a_file_that_fails_its_hash(tmp_path):
    source_root = tmp_path / "import"
    source_root.mkdir()
    (source_root / "m.onnx").write_bytes(b"not the vetted weights")
    spec = _spec(tmp_path, b"weights", import_from="m.onnx")
    models = tmp_path / "models"
    with pytest.raises(registry.ModelError, match="removed"):
        registry.install(models, spec, source_root)
    assert not spec.path(models).exists()


def test_install_without_a_source_fails(tmp_path):
    with pytest.raises(registry.ModelError):
        registry.install(tmp_path, _spec(tmp_path, b"w"))


def test_only_https_downloads(tmp_path):
    for url in ("http://example.org/m.onnx", "file:///etc/passwd", "ftp://example.org/m"):
        with pytest.raises(registry.ModelError, match="https"):
            registry._download(url, tmp_path / "m.onnx")
