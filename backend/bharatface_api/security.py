"""Sessions, login throttling and request checks for the private app.

**Threat model.** The app listens on 127.0.0.1 only, so the attackers that
remain are (a) another web page open in the owner's browser trying to use the
owner's session (cross-site request forgery, or reading responses), and (b)
another local user or process guessing the password. Defences:

* **Session cookie** ``bf_session``: random 256-bit token, ``HttpOnly`` (page
  scripts cannot read it), ``SameSite=Strict`` (the browser does not send it on
  requests started by another site), path ``/api``. Sessions live in this
  process's memory only: restarting the API logs everyone out. Absolute
  lifetime 8 h, idle timeout 60 min. (``Secure`` is not set because localhost
  is plain HTTP; the cookie never travels over a network.)
* **CSRF header**: every state-changing request must carry ``X-BF-Request: 1``.
  A cross-site form cannot set a custom header, and a cross-site script that
  tries needs a CORS pre-flight, which only the frontend's own origin passes.
* **Login throttling**: after 5 consecutive failures, logins are refused for
  60 s, doubling up to 15 min. One user, so one global counter.
* **No caching**: every response is ``Cache-Control: no-store`` (factory), so
  photos do not stay in the browser's disk cache.
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, field

from fastapi import HTTPException, Request, status

COOKIE = "bf_session"
CSRF_HEADER = "X-BF-Request"
ABSOLUTE_TTL = 8 * 3600
IDLE_TTL = 60 * 60
MAX_FAILURES = 5
BASE_LOCK = 60
MAX_LOCK = 15 * 60


@dataclass
class _Session:
    created: float
    seen: float


@dataclass
class SessionStore:
    clock: callable = time.monotonic
    _sessions: dict[str, _Session] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def create(self) -> str:
        token = secrets.token_urlsafe(32)
        now = self.clock()
        with self._lock:
            self._sessions[token] = _Session(now, now)
        return token

    def valid(self, token: str | None) -> bool:
        if not token:
            return False
        now = self.clock()
        with self._lock:
            session = self._sessions.get(token)
            if session is None:
                return False
            if now - session.created > ABSOLUTE_TTL or now - session.seen > IDLE_TTL:
                del self._sessions[token]
                return False
            session.seen = now
            return True

    def end(self, token: str | None) -> None:
        with self._lock:
            self._sessions.pop(token or "", None)


@dataclass
class LoginThrottle:
    clock: callable = time.monotonic
    failures: int = 0
    locked_until: float = 0.0
    in_flight: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def retry_after(self) -> int:
        with self._lock:
            return self._wait()

    def _wait(self) -> int:
        remaining = self.locked_until - self.clock()
        return int(remaining) + 1 if remaining > 0 else 0

    def begin(self) -> int:
        """Reserve one attempt before the slow password check; 0 means reserved.

        A non-zero result is the seconds to wait and nothing is reserved. Every
        reservation must end in ``failed()`` or ``succeeded()``. Counting
        attempts that are still being checked keeps parallel wrong guesses from
        passing the limit. After a lock expires one attempt at a time is let in.
        """
        with self._lock:
            wait = self._wait()
            if wait:
                return wait
            if self.in_flight >= max(1, MAX_FAILURES - self.failures):
                return 1
            self.in_flight += 1
            return 0

    def failed(self) -> None:
        with self._lock:
            self.in_flight = max(0, self.in_flight - 1)
            self.failures += 1
            if self.failures >= MAX_FAILURES:
                steps = self.failures - MAX_FAILURES
                self.locked_until = self.clock() + min(BASE_LOCK * 2**steps, MAX_LOCK)

    def succeeded(self) -> None:
        with self._lock:
            self.in_flight = max(0, self.in_flight - 1)
            self.failures = 0
            self.locked_until = 0.0


def require_session(request: Request) -> None:
    """Dependency: 401 unless the request carries a valid session cookie."""
    sessions: SessionStore = request.app.state.sessions
    if not sessions.valid(request.cookies.get(COOKIE)):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="login required")


def require_csrf_header(request: Request) -> None:
    """Dependency for state-changing routes."""
    if request.headers.get(CSRF_HEADER) != "1":
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="missing request header")
