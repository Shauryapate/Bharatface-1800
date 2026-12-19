"""Login, logout and session status for the private app (one user: the owner)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from bharatface.privacy import access_log, credentials

from ...schemas import LoginRequest, SessionState
from ...security import (
    ABSOLUTE_TTL,
    COOKIE,
    LoginThrottle,
    SessionStore,
    require_csrf_header,
)

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


@router.get("/session", response_model=SessionState)
def session(request: Request) -> SessionState:
    root = request.app.state.private_root
    sessions: SessionStore = request.app.state.sessions
    return SessionState(
        authenticated=sessions.valid(request.cookies.get(COOKIE)),
        password_set=credentials.is_set(root),
    )


@router.post("/login", status_code=204, dependencies=[Depends(require_csrf_header)])
def login(body: LoginRequest, request: Request, response: Response) -> Response:
    root = request.app.state.private_root
    throttle: LoginThrottle = request.app.state.throttle
    if not credentials.is_set(root):
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="no password set")
    wait = throttle.begin()
    if wait:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            detail="too many failed logins; wait and try again",
            headers={"Retry-After": str(wait)},
        )
    try:
        ok = credentials.verify(root, body.password)
    except BaseException:
        throttle.failed()
        raise
    if not ok:
        throttle.failed()
        access_log.record(root, "review-login", details={"ok": False})
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="wrong password")
    throttle.succeeded()
    token = request.app.state.sessions.create()
    access_log.record(root, "review-login", details={"ok": True})
    response.set_cookie(
        COOKIE,
        token,
        max_age=ABSOLUTE_TTL,
        httponly=True,
        samesite="strict",
        path="/api",
        secure=False,  # localhost over plain HTTP; never leaves this machine
    )
    response.status_code = 204
    return response


@router.post("/logout", status_code=204, dependencies=[Depends(require_csrf_header)])
def logout(request: Request, response: Response) -> Response:
    request.app.state.sessions.end(request.cookies.get(COOKIE))
    response.delete_cookie(COOKIE, path="/api")
    response.status_code = 204
    return response
