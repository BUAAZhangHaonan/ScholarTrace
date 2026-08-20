"""Access-token middleware for the MCP SSE + REST surface."""

from __future__ import annotations

import hmac
import logging
from collections.abc import Mapping

from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.types import ASGIApp, Receive, Scope, Send

from scholartrace.api.contracts import error_response

logger = logging.getLogger(__name__)

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

# Paths and methods that are part of the MCP SSE handshake and must be
# reachable without a Bearer token. Standard MCP SSE clients (Claude Desktop,
# Cline) open the SSE stream via GET /sse and read session messages via
# GET /messages/.  Tool invocations are still POSTs and go through normal
# token verification.
_HANDSHAKE_PATHS: dict[str, set[str]] = {
    "/sse": {"GET"},
    "/messages/": {"GET"},
}


def is_loopback_host(host: str) -> bool:
    return host in _LOOPBACK_HOSTS


def extract_access_token(headers: Headers | Mapping[str, str]) -> str:
    auth_header = headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header.split(" ", 1)[1].strip()
    return headers.get("x-scholartrace-token", "").strip()


def is_valid_access_token(expected_token: str, provided_token: str) -> bool:
    return bool(expected_token) and bool(provided_token) and hmac.compare_digest(
        expected_token,
        provided_token,
    )


def is_handshake(path: str, method: str) -> bool:
    """Whether a request is part of the SSE handshake and should bypass auth."""
    methods = _HANDSHAKE_PATHS.get(path)
    if methods is None:
        return False
    return method.upper() in methods


def rest_auth_error_response(request: Request):
    logger.warning("REST auth failure for %s", request.url.path)
    return error_response(401, "unauthorized", "Authentication required")


class AccessTokenMiddleware:
    def __init__(self, app: ASGIApp, access_token: str):
        self._app = app
        self._access_token = access_token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not self._access_token:
            await self._app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "")

        # SSE handshake endpoints bypass Bearer auth — see module docstring.
        # Tool-call POSTs and every other path/method still require the token.
        if is_handshake(path, method):
            await self._app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        provided = extract_access_token(headers)
        if is_valid_access_token(self._access_token, provided):
            await self._app(scope, receive, send)
            return

        logger.warning("MCP auth failure for %s %s", method, path)
        response = error_response(401, "unauthorized", "Authentication required")
        await response(scope, receive, send)
