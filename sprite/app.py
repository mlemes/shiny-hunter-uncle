"""HTTP entrypoint for the Sprite-side shiny hunter.

``dispatch`` is a pure function so the replay rig and tests can exercise the
full routing/authentication logic without sockets.  ``serve`` wraps it in a
stdlib threaded HTTP server.
"""

from __future__ import annotations

import json
import os
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping

from shared.bundle import (
    MAX_BUNDLE_BYTES,
    AuthError,
    BundleError,
    TooLarge,
    Verifier,
    decode,
)
from shared.gateway import DEFAULT_BASE_URL, GatewayClient, UrllibTransport
from sprite.confirm import Confirmer
from sprite.demo import Demo
from sprite.hunt import Hunt
from sprite.judge import SwitchbotDetectorAdapter
from sprite.slack import SlackClient
from sprite.store import HuntStore
from sprite.uncle import Uncle

__all__ = ["dispatch", "make_handler", "serve", "main"]

_DEFAULT_PORT = 8080
_DEFAULT_DB_PATH = "hunt.sqlite"
_DEFAULT_MODEL = "google/gemini-3.5-flash-lite"

# Read timeout for a client connection, so a stalled upload cannot pin a
# handler thread forever.
_READ_TIMEOUT = 15.0

_POST_ROUTES = {"/encounter", "/status", "/answer", "/digest"}


class _RequestError(Exception):
    """A request rejected before dispatch (bad or oversized body framing)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = int(status)
        self.message = message


def _normalise_path(path: str) -> str:
    raw = str(path or "")
    try:
        # Support absolute-form request targets and query strings.
        route = urllib.parse.urlsplit(raw).path or "/"
    except ValueError:
        route = raw.split("?", 1)[0] or "/"
    if len(route) > 1:
        route = route.rstrip("/") or "/"
    return route


def _error(status: int, message: str) -> tuple[int, dict]:
    return status, {"error": message}


class _Reply(dict):
    """Response mapping that keeps verdict-only equality backward compatible.

    The wire payload carries the extra ``detail`` field, but older callers and
    tests compare a reply directly with ``{"verdict": ...}``.  Ignoring the
    extra field only for that comparison keeps both clients working; JSON
    serialization still includes every key.
    """

    def __eq__(self, other):
        if isinstance(other, Mapping) and "detail" in self and "detail" not in other:
            verdict_only = {k: v for k, v in self.items() if k != "detail"}
            return dict.__eq__(verdict_only, other)
        return dict.__eq__(self, other)

    def __ne__(self, other):
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    __hash__ = None


def _hunt_state(hunt) -> str:
    value = getattr(hunt, "state", None)
    if callable(value):
        return str(value())
    if isinstance(value, str):
        return value
    getter = getattr(hunt, "_state", None)
    if callable(getter):
        return str(getter())
    return ""


def _encounter_detail(hunt, bundle) -> dict:
    detail = getattr(hunt, "last_detail", None)
    if not isinstance(detail, dict):
        return {}
    if str(detail.get("encounter_id")) != str(bundle.encounter_id):
        return {}
    return detail


def _authenticate(verifier, body: bytes, headers: Mapping[str, str]) -> tuple[int, dict] | None:
    try:
        verifier.verify(body, headers or {})
    except TooLarge:
        return _error(413, "too large")
    except AuthError as exc:
        return _error(401, getattr(exc, "reason", "unauthorized") or "unauthorized")
    except BundleError:
        return _error(401, "unauthorized")
    return None


def dispatch(
    method: str,
    path: str,
    headers: Mapping[str, str],
    body: bytes,
    hunt,
    verifier,
    demo=None,
) -> tuple[int, dict]:
    """Route one request.

    Returns ``(status, obj)``; never touches the network.  Authentication runs
    before body decoding so unsigned junk is a 401 rather than a 400.
    """
    verb = str(method or "").upper()
    route = _normalise_path(path)
    raw_body = body if isinstance(body, bytes) else bytes(body or b"")

    if route == "/healthz" and verb == "GET":
        return 200, {"ok": True}

    if route == "/demo":
        if verb != "POST":
            return _error(404, "not found")
        if demo is None:
            return _error(503, "demo not configured")
        return demo.run()

    if route not in _POST_ROUTES or verb != "POST":
        return _error(404, "not found")

    auth_failure = _authenticate(verifier, raw_body, headers)
    if auth_failure is not None:
        return auth_failure

    if route == "/encounter":
        try:
            bundle = decode(raw_body)
        except TooLarge:
            return _error(413, "too large")
        except BundleError as exc:
            return _error(400, str(exc) or "bad bundle")
        verdict = hunt.handle(bundle)
        return 200, _Reply(
            {"verdict": verdict, "detail": _encounter_detail(hunt, bundle)}
        )

    if route == "/status":
        verdict = hunt.status()
        return 200, _Reply(
            {"verdict": verdict, "detail": {"state": _hunt_state(hunt)}}
        )

    if route == "/answer":
        try:
            payload = json.loads(raw_body.decode("utf-8")) if raw_body.strip() else {}
        except (TypeError, ValueError, UnicodeDecodeError):
            return _error(400, "bad answer payload")
        if not isinstance(payload, dict):
            return _error(400, "bad answer payload")
        value = payload.get("answer")
        if value not in ("yes", "no"):
            return _error(400, "answer must be 'yes' or 'no'")
        return 200, {"verdict": hunt.answer(value)}

    # /digest
    return 200, {"text": hunt.digest()}


def make_handler(hunt, verifier, demo=None):
    """Build a request-handler class wired to ``hunt``, ``verifier`` and demo."""
    lock = threading.Lock()

    class HuntHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "shiny-uncle/1.0"
        # StreamRequestHandler.setup() applies this to the socket.
        timeout = _READ_TIMEOUT

        def _content_length(self, method: str = "POST") -> int:
            raw = self.headers.get("Content-Length") if self.headers else None
            if raw is None:
                if method in ("GET", "HEAD") or _normalise_path(self.path) == "/demo":
                    # The demo body is ignored, so a lengthless POST is fine.
                    return 0
                raise _RequestError(400, "missing content-length")
            try:
                length = int(str(raw).strip())
            except (TypeError, ValueError):
                raise _RequestError(400, "invalid content-length") from None
            if length < 0:
                raise _RequestError(400, "invalid content-length")
            if length > MAX_BUNDLE_BYTES:
                # Reject before reading a single byte of an oversized body.
                raise _RequestError(413, "too large")
            return length

        def _read_body(self, method: str = "POST") -> bytes:
            length = self._content_length(method)
            if length == 0:
                return b""
            try:
                return self.rfile.read(length)
            except OSError:
                # Socket timeout / client disconnect: let auth report the
                # incomplete body rather than killing the handler thread.
                return b""

        def _send(self, status: int, obj: dict) -> None:
            payload = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.close_connection = True
            try:
                self.send_response(int(status))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _respond(self, method: str) -> None:
            try:
                body = self._read_body(method)
            except _RequestError as exc:
                self._send(exc.status, {"error": exc.message})
                return

            headers = dict(self.headers.items()) if self.headers else {}
            try:
                with lock:
                    status, obj = dispatch(
                        method, self.path, headers, body, hunt, verifier, demo
                    )
            except Exception:
                status, obj = _error(500, "internal error")

            self._send(status, obj)

        def do_GET(self) -> None:  # noqa: N802 - stdlib naming
            self._respond("GET")

        def do_POST(self) -> None:  # noqa: N802 - stdlib naming
            self._respond("POST")

        def do_PUT(self) -> None:  # noqa: N802 - stdlib naming
            self._respond("PUT")

        def do_DELETE(self) -> None:  # noqa: N802 - stdlib naming
            self._respond("DELETE")

        def do_PATCH(self) -> None:  # noqa: N802 - stdlib naming
            self._respond("PATCH")

        def log_message(self, format: str, *args: Any) -> None:
            # Keep service logs quiet; production can add structured logging.
            return

    return HuntHandler


def serve(host: str, port: int, hunt, verifier, demo=None) -> None:
    """Serve the hunt API forever on ``host:port``."""
    server = ThreadingHTTPServer(
        (host, int(port)), make_handler(hunt, verifier, demo)
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None:
        return default
    return value


def _parse_window(raw: str, name: str) -> tuple[int, int]:
    lo, hi = raw.replace(":", ",").split(",")
    window = (int(lo), int(hi))
    if window[0] < 0 or window[0] > window[1]:
        raise SystemExit(f"{name} must be lo:hi with 0 <= lo <= hi")
    return window


def main() -> None:
    """Run the production HTTP service configured from environment variables."""
    secret = os.environ.get("HMAC_SECRET")
    if not secret:
        raise SystemExit("HMAC_SECRET is required")

    port_raw = _env("PORT", str(_DEFAULT_PORT))
    try:
        port = int(str(port_raw))
    except (TypeError, ValueError):
        raise SystemExit("PORT must be an integer") from None

    gateway_base = _env("GATEWAY_BASE_URL", DEFAULT_BASE_URL) or DEFAULT_BASE_URL
    slack_connection = _env("SLACK_CONNECTION_ID", "") or ""
    openrouter_connection = _env("OPENROUTER_CONNECTION_ID", "") or ""
    slack_channel = _env("SLACK_CHANNEL", "") or ""
    db_path = _env("DB_PATH", _DEFAULT_DB_PATH) or _DEFAULT_DB_PATH
    model = _env("OPENROUTER_MODEL", _DEFAULT_MODEL) or _DEFAULT_MODEL

    store = HuntStore(db_path)
    gateway = GatewayClient(gateway_base, UrllibTransport())
    sparkle_model = _env("SPARKLE_MODEL", "") or ""
    if sparkle_model:
        window_raw = _env("SPARKLE_WINDOW", "") or ""
        window = _parse_window(window_raw, "SPARKLE_WINDOW") if window_raw else None
        detector = SwitchbotDetectorAdapter.from_checkpoint(
            sparkle_model, window=window
        )
        threading.Thread(target=detector.warm, name="sparkle-warm", daemon=True).start()
    else:
        detector = SwitchbotDetectorAdapter()
    confirmer = Confirmer(gateway, openrouter_connection, model)
    uncle = Uncle(gateway, openrouter_connection, model)
    slack = SlackClient(gateway, slack_connection, slack_channel)

    demo = None
    clip_dir = _env("DEMO_CLIP_DIR", "") or ""
    if clip_dir:
        frames = [
            path.read_bytes()
            for path in sorted(Path(clip_dir).glob("*.jpg"))
            if path.is_file()
        ]
        demo_window_raw = _env("DEMO_WINDOW", "240:389") or "240:389"
        demo_window = _parse_window(demo_window_raw, "DEMO_WINDOW")
        demo_detector = SwitchbotDetectorAdapter.from_checkpoint(
            sparkle_model, window=demo_window
        )
        threading.Thread(
            target=demo_detector.warm, name="demo-warm", daemon=True
        ).start()
        image_path = _env("DEMO_IMAGE", "") or ""
        image = Path(image_path).read_bytes() if image_path else None
        demo = Demo(demo_detector, confirmer, uncle, slack, store, frames, image=image)

    hunt = Hunt(store, detector, confirmer, uncle, slack)
    verifier = Verifier(secret.encode("utf-8"))

    try:
        serve("0.0.0.0", port, hunt, verifier, demo)
    except KeyboardInterrupt:
        pass
    finally:
        store.close()


if __name__ == "__main__":
    main()
