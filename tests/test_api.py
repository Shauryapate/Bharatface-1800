import subprocess
import sys

from fastapi.responses import HTMLResponse
from fastapi.testclient import TestClient

from bharatface_api import app_demo, app_private


def test_private_health_and_system():
    client = TestClient(app_private.create_app())
    assert client.get("/api/v1/health").json()["mode"] == "private"
    system = client.get("/api/v1/system").json()
    assert system["max_workers"] == 3 and system["memory_limit_gb"] == 4
    assert set(system) == {
        "mode",
        "max_workers",
        "memory_limit_gb",
        "dataset_configured",
        "private_root_configured",
        "phase",
    }


def test_private_app_serves_no_swagger_ui_or_absolute_urls():
    client = TestClient(app_private.create_app())
    for path in ("/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"):
        r = client.get(path)
        assert r.status_code == 404, path
    app = app_private.create_app()
    html_routes = [
        r.path
        for r in app.routes
        if isinstance(getattr(r, "response_class", None), type)
        and issubclass(r.response_class, HTMLResponse)
    ]
    assert html_routes == []
    for path in ("/", "/docs", "/api/v1/health", "/api/v1/auth/session"):
        r = client.get(path)
        if "html" in r.headers.get("content-type", ""):
            assert "http://" not in r.text and "https://" not in r.text, path


def test_demo_default_cors_is_the_demo_ui_origin(monkeypatch):
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    client = TestClient(app_demo.create_app())
    for origin in ("http://localhost:5174", "http://127.0.0.1:5174"):
        r = client.get("/api/v1/health", headers={"Origin": origin})
        assert r.headers["access-control-allow-origin"] == origin
    r = client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
    assert "access-control-allow-origin" not in r.headers


def test_demo_has_no_private_routes():
    client = TestClient(app_demo.create_app())
    assert client.get("/api/v1/health").json()["mode"] == "demo"
    assert client.get("/api/v1/demo/info").json()["data"] == "synthetic"
    assert client.get("/api/v1/system").status_code == 404
    assert client.get("/docs").status_code == 404
    paths = set(app_demo.create_app().openapi()["paths"])
    assert paths == {"/api/v1/health", "/api/v1/demo/info"}


def test_demo_import_does_not_load_private_code():
    code = (
        "import sys, bharatface_api.app_demo;"
        "bad=[m for m in sys.modules if m.startswith('bharatface_api.routers.private')"
        " or m=='bharatface_api.app_private'];"
        "print(','.join(bad)); sys.exit(1 if bad else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout


def test_security_headers_and_cors():
    client = TestClient(app_private.create_app())
    r = client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-store"
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
    other = client.get("/api/v1/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in other.headers


def test_demo_cors_from_env(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "https://demo.example")
    client = TestClient(app_demo.create_app())
    r = client.get("/api/v1/health", headers={"Origin": "https://demo.example"})
    assert r.headers["access-control-allow-origin"] == "https://demo.example"


def test_no_telemetry_exporter_even_when_the_environment_asks(monkeypatch, caplog):
    """FastAPI tries to set up OpenTelemetry export at start-up when the environment
    asks for it (it only fails today because the exporter package is absent). The
    factory pins that off, so not even the attempt happens (phase 6 finding)."""
    import logging

    from fastapi.telemetry import _runtime

    monkeypatch.setenv("FASTAPI_OTEL_AUTO_CONFIGURE", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector.invalid:4318")
    before = list(_runtime._owned)
    with caplog.at_level(logging.DEBUG), TestClient(app_private.create_app()) as client:
        assert client.get("/api/v1/health").status_code == 200
    assert _runtime._owned == before
    assert "telemetry" not in caplog.text.lower()
