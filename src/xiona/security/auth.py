"""Optional constant-time bearer-token authentication for API routes."""
from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status


class Authenticator:
    def __init__(self, token: str | None) -> None:
        self.token = token

    @property
    def enabled(self) -> bool:
        return bool(self.token)

    def verify(self, authorization: str | None) -> None:
        if not self.token:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing bearer token (XIONA_API_TOKEN is enabled).",
            )
        presented = authorization[len("Bearer ") :]
        if not hmac.compare_digest(presented.encode("utf-8"), self.token.encode("utf-8")):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid bearer token.",
            )


async def require_auth(request: Request, authorization: Annotated[str | None, Header()] = None) -> None:
    auth: Authenticator = request.app.state.authenticator
    auth.verify(authorization)
