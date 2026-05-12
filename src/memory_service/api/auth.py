"""Optional bearer-token auth.

Spec: `Authorization: Bearer <token>` is honored if `MEMORY_AUTH_TOKEN` is
set, ignored otherwise. Constant-time compare to avoid the obvious timing leak.
"""

from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, status

from memory_service.config import settings


def require_token(authorization: str | None = Header(default=None)) -> None:
    expected = settings.auth_token
    if not expected:
        return
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="missing bearer token")
    presented = authorization.split(" ", 1)[1].strip()
    if not hmac.compare_digest(presented, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid token")
