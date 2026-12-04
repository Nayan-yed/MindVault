"""Pure-ASGI Origin check middleware for CSRF defense on state-changing requests.

Cookies use ``SameSite=Lax``; verifying ``Origin`` (falling back to ``Referer``'s
origin only when ``Origin`` is absent) adds defense-in-depth against cross-site
state-changing requests.
"""

from collections.abc import Sequence
from urllib.parse import urlsplit

from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.core.errors import error_body

_STATE_CHANGING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _normalize_origin(raw: str) -> str | None:
    parsed = urlsplit(raw.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def _extract_request_origin(scope: Scope) -> str | None:
    origin_val: str | None = None
    referer_val: str | None = None
    for name, value in scope.get("headers", []):
        if name == b"origin":
            origin_val = value.decode("latin-1")
        elif name == b"referer":
            referer_val = value.decode("latin-1")

    if origin_val is not None:
        return _normalize_origin(origin_val)
    if referer_val is not None:
        return _normalize_origin(referer_val)
    return None


class OriginCheckMiddleware:
    def __init__(self, app: ASGIApp, *, allowed_origins: Sequence[str]) -> None:
        self.app = app
        self._allowed = frozenset(
            normalized for raw in allowed_origins if (normalized := _normalize_origin(raw))
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method: str = scope["method"].upper()
        path: str = scope["path"]
        if method in _STATE_CHANGING_METHODS and path.startswith("/api/"):
            origin = _extract_request_origin(scope)
            if origin is None or origin not in self._allowed:
                response = JSONResponse(
                    status_code=403,
                    content=error_body("forbidden_origin", "Invalid or missing Origin header"),
                )
                await response(scope, receive, send)
                return

        await self.app(scope, receive, send)
