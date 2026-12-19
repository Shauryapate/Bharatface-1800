"""The private app's login and review API, on the synthetic sandbox."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from bharatface.data import catalog, research_set, splits
from bharatface.noise import audit, review, sandbox
from bharatface.privacy import access_log, credentials
from bharatface_api import app_demo, app_private
from bharatface_api.security import (
    ABSOLUTE_TTL,
    IDLE_TTL,
    LoginThrottle,
    SessionStore,
)

PASSWORD = "correct horse battery"
CSRF = {"X-BF-Request": "1"}


@pytest.fixture
def root(tmp_path, monkeypatch):
    root = tmp_path / "private"
    sandbox.create(root)
    audit.run(root, catalog.read_catalog(root), research_set.read(root), splits.read(root))
    review.build(root, size=20, controls=4, pair_items=2)
    monkeypatch.setenv("BF_PRIVATE_ROOT", str(root))
    return root


@pytest.fixture
def client(root):
    credentials.set_password(root, PASSWORD)
    return TestClient(app_private.create_app())


def _login(client):
    r = client.post("/api/v1/auth/login", json={"password": PASSWORD}, headers=CSRF)
    assert r.status_code == 204
    return r


# --------------------------------------------------------------------- login


def test_session_state_before_and_after_login(client):
    assert client.get("/api/v1/auth/session").json() == {
        "authenticated": False,
        "password_set": True,
    }
    _login(client)
    assert client.get("/api/v1/auth/session").json()["authenticated"] is True


def test_no_password_set_means_no_login(root):
    client = TestClient(app_private.create_app())
    assert client.get("/api/v1/auth/session").json()["password_set"] is False
    r = client.post("/api/v1/auth/login", json={"password": "anything at all"}, headers=CSRF)
    assert r.status_code == 503


def test_cookie_is_httponly_strict_and_scoped_to_the_api(client):
    cookie = _login(client).headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "path=/api" in cookie


def test_login_needs_the_csrf_header(client):
    r = client.post("/api/v1/auth/login", json={"password": PASSWORD})
    assert r.status_code == 403


def test_wrong_password_and_throttling(client, root):
    for _ in range(5):
        r = client.post("/api/v1/auth/login", json={"password": "wrong password!!"}, headers=CSRF)
        assert r.status_code == 401
    r = client.post("/api/v1/auth/login", json={"password": PASSWORD}, headers=CSRF)
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
    events = [e for e in access_log.read(root) if e["action"] == "review-login"]
    assert [e["details"]["ok"] for e in events] == [False] * 5


def test_logout_ends_the_session(client):
    _login(client)
    assert client.post("/api/v1/auth/logout", headers=CSRF).status_code == 204
    assert client.get("/api/v1/review/queue").status_code == 401


# --------------------------------------------------------------------- review routes


@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/api/v1/review/queue"),
        ("get", "/api/v1/review/items/1"),
        ("get", "/api/v1/review/items/1/photos/0"),
        ("post", "/api/v1/review/items/1/decision"),
    ],
)
def test_every_review_route_needs_a_session(client, method, path):
    kwargs = {"json": {"verdict": "cannot_tell"}, "headers": CSRF} if method == "post" else {}
    assert getattr(client, method)(path, **kwargs).status_code == 401


def test_queue_and_item_are_blinded(client, root):
    _login(client)
    queue = client.get("/api/v1/review/queue").json()
    assert queue["items"] == len(review.Queue(root)) and queue["decided"] == 0
    texts = [json.dumps(queue)]
    for entry in queue["entries"]:
        texts.append(client.get(f"/api/v1/review/items/{entry['item']}").text)
    blob = "\n".join(texts)
    for word in ("control", "outlier", "mismatch", "mixed", "stratum", "near_duplicate", "in_main"):
        assert word not in blob
    images, identities, _, _ = audit.read(root)
    for image_id in images.column("image_id").to_pylist():
        assert image_id not in blob
    for pid in identities.column("pid").to_pylist():
        assert pid[:8] not in blob  # no part of a pid is shown (A107)


def test_item_shape(client, root):
    _login(client)
    q = review.Queue(root)
    number = next(n for n, it in q.items.items() if it["kind"] == "pair")
    item = client.get(f"/api/v1/review/items/{number}").json()
    assert item["kind"] == "pair" and [s["label"] for s in item["sides"]] == [
        "Person A",
        "Person B",
    ]
    assert item["verdicts"] == list(review.VERDICTS["pair"])
    assert all(set(s) == {"label", "photos"} for s in item["sides"])  # no per-person code
    urls = [p["url"] for s in item["sides"] for p in s["photos"]]
    assert urls[0] == f"/api/v1/review/items/{number}/photos/0"
    assert client.get("/api/v1/review/items/9999").status_code == 404


def test_photos_are_png_bytes_and_not_cached(client):
    _login(client)
    r = client.get("/api/v1/review/items/1/photos/0")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert r.content.startswith(b"\x89PNG") and r.headers["cache-control"] == "no-store"
    assert client.get("/api/v1/review/items/1/photos/999").status_code == 404
    assert client.get("/api/v1/review/items/1/photos/-1").status_code == 404


def test_decisions_are_validated_and_logged(client, root):
    _login(client)
    q = review.Queue(root)
    identity = next(n for n, it in q.items.items() if it["kind"] == "identity")
    url = f"/api/v1/review/items/{identity}/decision"
    body = {"verdict": "contains_other_person", "marked": [1]}
    assert client.post(url, json=body).status_code == 403  # no CSRF header
    assert client.post(url, json={"verdict": "same_person"}, headers=CSRF).status_code == 422
    bad = {"verdict": "contains_other_person", "marked": [500]}
    assert client.post(url, json=bad, headers=CSRF).status_code == 422
    r = client.post(url, json=body, headers=CSRF)
    assert r.status_code == 200 and r.json() == {"verdict": "contains_other_person", "marked": [1]}
    assert client.get(f"/api/v1/review/items/{identity}").json()["decision"]["marked"] == [1]
    assert client.get("/api/v1/review/queue").json()["decided"] == 1
    logged = [e for e in access_log.read(root) if e["action"] == "review-decision"]
    assert logged[-1]["details"] == {"verdict": "contains_other_person", "marked": 1}


def test_the_demo_app_has_no_auth_or_review_routes():
    paths = set(app_demo.create_app().openapi()["paths"])
    assert not any(p.startswith(("/api/v1/auth", "/api/v1/review")) for p in paths)


# --------------------------------------------------------------------- sessions and throttle


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_sessions_expire_when_idle_and_absolutely():
    clock = Clock()
    store = SessionStore(clock=clock)
    token = store.create()
    clock.now += IDLE_TTL - 1
    assert store.valid(token)
    clock.now += IDLE_TTL + 1
    assert not store.valid(token)
    token = store.create()
    for _ in range(ABSOLUTE_TTL // (IDLE_TTL // 2) + 1):
        clock.now += IDLE_TTL // 2
        store.valid(token)
    assert not store.valid(token)
    assert not store.valid(None) and not store.valid("forged")


def test_throttle_doubles_and_resets():
    clock = Clock()
    t = LoginThrottle(clock=clock)
    for _ in range(4):
        t.failed()
    assert t.retry_after() == 0
    t.failed()
    first = t.retry_after()
    clock.now += first
    t.failed()
    assert t.retry_after() > first
    t.succeeded()
    assert t.retry_after() == 0


def test_parallel_wrong_passwords_stop_at_the_failure_limit(client, monkeypatch):
    import threading
    import time

    checked = []

    def slow_wrong(_root, _password):
        checked.append(1)
        time.sleep(0.2)
        return False

    monkeypatch.setattr(credentials, "verify", slow_wrong)
    codes = []

    def attempt():
        r = client.post("/api/v1/auth/login", json={"password": "wrong password!!"}, headers=CSRF)
        codes.append(r.status_code)

    threads = [threading.Thread(target=attempt) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(checked) <= 5
    assert codes.count(401) <= 5 and codes.count(429) >= 15


def test_throttle_begin_reserves_and_releases():
    t = LoginThrottle(clock=Clock())
    assert [t.begin() for _ in range(5)] == [0] * 5
    assert t.begin() > 0
    t.succeeded()
    assert t.begin() == 0


def test_password_rules_and_storage(tmp_path):
    with pytest.raises(credentials.CredentialError):
        credentials.set_password(tmp_path, "short")
    with pytest.raises(credentials.CredentialError):
        credentials.set_password(tmp_path, "aaaaaaaaaaaaaaaa")
    credentials.set_password(tmp_path, PASSWORD)
    path = credentials.password_path(tmp_path)
    assert path.stat().st_mode & 0o077 == 0
    assert PASSWORD not in path.read_text()
    assert credentials.verify(tmp_path, PASSWORD)
    assert not credentials.verify(tmp_path, PASSWORD + "x")
