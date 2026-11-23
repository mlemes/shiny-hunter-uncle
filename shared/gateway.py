"""The only module that talks to the outside world.

All third-party access (OpenRouter, Slack, ...) goes through the Sprites
gateway.  Credentials live in connectors, so requests made here deliberately
carry no ``Authorization`` or cookie headers.
"""

from __future__ import annotations

import json as _json
import urllib.error
import urllib.request
from collections import deque
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "DEFAULT_BASE_URL",
    "Transport",
    "UrllibTransport",
    "FakeTransport",
    "GatewayError",
    "GatewayClient",
]

DEFAULT_BASE_URL = "https://api.sprites.dev/v1/gateway"


@runtime_checkable
class Transport(Protocol):
    def request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
    ) -> tuple[int, bytes]:  # pragma: no cover - protocol definition
        ...


class UrllibTransport:
    """Minimal stdlib HTTP transport used in production."""

    def __init__(self, timeout: float = 30.0):
        self.timeout = timeout

    def request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
    ) -> tuple[int, bytes]:
        req = urllib.request.Request(
            url,
            data=body,
            headers=dict(headers or {}),
            method=method.upper(),
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return int(resp.status), resp.read()
        except urllib.error.HTTPError as exc:  # still a real response
            return int(exc.code), exc.read()


class FakeTransport:
    """Scripted transport for tests and the replay rig.

    Responses are matched by URL suffix (and method), FIFO per route.  An
    unmatched request returns 404.  Every request is recorded in ``calls``.
    """

    def __init__(self, routes: Any = None):
        self.calls: list[dict[str, Any]] = []
        self._routes: list[dict[str, Any]] = []
        if isinstance(routes, dict):
            for key, value in routes.items():
                if isinstance(key, tuple):
                    method, suffix = key
                else:
                    method, suffix = "POST", key
                entries = value if isinstance(value, list) else [value]
                for entry in entries:
                    if isinstance(entry, (tuple, list)) and len(entry) == 2:
                        self.add(method, suffix, entry[0], entry[1])
                    elif isinstance(entry, dict) and "status" in entry:
                        self.add(
                            method,
                            suffix,
                            entry["status"],
                            entry.get("body", b""),
                        )
                    else:
                        self.add(method, suffix, 200, entry)
        else:
            for route in routes or ():
                self._load_route(route)

    # -- scripting ---------------------------------------------------------
    def _load_route(self, route: Any) -> None:
        if isinstance(route, dict):
            self.add(
                route.get("method", "POST"),
                route.get("url_suffix", route.get("suffix", "")),
                route.get("status", 200),
                route.get("body", route.get("body_obj", b"")),
            )
        else:
            self.add(*route)

    def _route_for(self, method: str, url: str) -> dict[str, Any] | None:
        for route in self._routes:
            if (
                route["method"] == method
                and url.endswith(route["suffix"])
                and route["responses"]
            ):
                return route
        return None

    def add(
        self,
        method: str,
        url_suffix: str,
        status: int,
        body_obj_or_bytes: Any,
    ) -> "FakeTransport":
        method = str(method).upper()
        suffix = str(url_suffix)
        for route in self._routes:
            if route["method"] == method and route["suffix"] == suffix:
                break
        else:
            route = {"method": method, "suffix": suffix, "responses": deque()}
            self._routes.append(route)
        route["responses"].append((int(status), _encode_body(body_obj_or_bytes)))
        return self

    # -- transport ---------------------------------------------------------
    def request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
    ) -> tuple[int, bytes]:
        method = str(method).upper()
        self.calls.append(
            {
                "method": method,
                "url": url,
                "headers": dict(headers or {}),
                "body": body,
            }
        )
        route = self._route_for(method, url)
        if route is not None:
            return route["responses"].popleft()
        return 404, b""


def _encode_body(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    return _json.dumps(value).encode("utf-8")


class GatewayError(Exception):
    """A gateway call failed, either at the network or HTTP level."""

    def __init__(self, status: int | None, body: bytes = b""):
        if not isinstance(body, (bytes, bytearray, memoryview)):
            body = str(body).encode("utf-8")
        self.status = status
        self.body = bytes(body)
        super().__init__(
            f"gateway call failed (status={status}): {self.body[:200]!r}"
        )


class GatewayClient:
    """Call connector operations via the Sprites gateway."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        transport: Transport | None = None,
    ):
        self.base_url = str(base_url).rstrip("/")
        self.transport: Transport = (
            transport if transport is not None else UrllibTransport()
        )

    def _url(self, provider: str, connection_id: str, path: str) -> str:
        return (
            f"{self.base_url}/{provider}/{connection_id}/"
            f"{str(path).lstrip('/')}"
        )

    def call(
        self,
        provider: str,
        connection_id: str,
        path: str,
        *,
        method: str = "POST",
        json: object | None = None,
        data: bytes | None = None,
        content_type: str | None = None,
    ) -> dict:
        if json is not None:
            body = _json.dumps(json).encode("utf-8")
            ctype = content_type or "application/json"
        elif data is not None:
            body = bytes(data)
            ctype = content_type or "application/octet-stream"
        else:
            body = None
            ctype = content_type

        # Never send credentials: the gateway injects the connector's own.
        headers: dict[str, str] = {"Accept": "application/json"}
        if ctype:
            headers["Content-Type"] = ctype

        url = self._url(provider, connection_id, path)
        try:
            status, raw = self.transport.request(
                method.upper(), url, headers, body
            )
        except Exception as exc:  # network/timeout/failed transport
            raise GatewayError(None, str(exc).encode("utf-8")) from exc

        status = int(status)
        raw = bytes(raw or b"")
        if status >= 400:
            raise GatewayError(status, raw)

        if not raw.strip():
            return {}
        try:
            decoded = _json.loads(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise GatewayError(status, raw) from exc
        if not isinstance(decoded, dict):
            raise GatewayError(status, raw)
        return decoded
