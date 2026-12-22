"""Bearer token authentication dependency.

Fail-closed: if MEDIA_TOOLS_TOKEN is not configured the service answers 500
instead of running unauthenticated. A wrong token answers 401.
"""
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app import config

_bearer = HTTPBearer(auto_error=False)


def token_problem(token: str | None) -> tuple[int, str] | None:
    """Why this bearer token is not accepted, as (status, detail); None if it is."""
    expected = config.media_tools_token()
    if not expected:
        return 500, "MEDIA_TOOLS_TOKEN is not configured; service is fail-closed"
    if token != expected:
        return 401, "invalid or missing bearer token"
    return None


def require_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> None:
    problem = token_problem(credentials.credentials if credentials else None)
    if problem:
        raise HTTPException(status_code=problem[0], detail=problem[1])
