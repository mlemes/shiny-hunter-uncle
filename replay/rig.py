"""In-process replay rig: relay -> uploader -> Sprite app -> Hunt.

The rig keeps everything in memory.  It uses a scripted ``FakeTransport`` for
the Slack/OpenRouter gateway calls so an end-to-end replay needs no network and
carries no credentials.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from edge.relay import Relay
from shared.bundle import Bundle, Verifier
from shared.gateway import FakeTransport, GatewayClient
from sprite.app import dispatch
from sprite.confirm import Confirmer
from sprite.hunt import Hunt
from sprite.judge import FakeDetector
from sprite.slack import SlackClient
from sprite.store import HuntStore
from sprite.uncle import Uncle

from replay.fixtures import make_bundle

__all__ = [
    "ReplayController",
    "ReplayRecorder",
    "InProcessUploader",
    "Rig",
    "build_rig",
    "DEFAULT_SECRET",
]

DEFAULT_SECRET = b"test-secret"

_BASE_URL = "https://replay.test/v1/gateway"
_SLACK_CONNECTION = "replay-slack"
_OPENROUTER_CONNECTION = "replay-openrouter"
_SLACK_CHANNEL = "replay-channel"
_MODEL = "replay-model"
_UPLOAD_URL = "https://files.slack.com/upload/v1/file"

_SHINY_REPLY = {
    "choices": [
        {
            "message": {
                "content": '{"shiny": true, "reason": "synthetic replay shiny"}'
            }
        }
    ]
}


def _noop_sleep(_seconds: float) -> None:
    return None


class ReplayController:
    """Stand-in controller that counts every soft reset."""

    def __init__(self) -> None:
        self.resets = 0

    @property
    def reset_count(self) -> int:
        return self.resets

    def soft_reset(self) -> None:
        self.resets += 1


class ReplayRecorder:
    """Produce fixture bundles, flagging the requested sequence numbers."""

    def __init__(self, shiny_at: set[int] | None = None) -> None:
        self.shiny_at = set(shiny_at or ())
        self.seqs: list[int] = []

    def record(self, seq: int) -> Bundle:
        seq = int(seq)
        self.seqs.append(seq)
        return make_bundle(seq, shiny=seq in self.shiny_at)


class InProcessUploader:
    """Relay uploader that calls the Sprite ``dispatch`` directly.

    Set :attr:`fail` to simulate a network outage: ``post`` then raises
    ``ConnectionError`` exactly as a real transport would, and the relay's
    hold/retry safety rules apply.
    """

    def __init__(self, hunt, verifier) -> None:
        self.hunt = hunt
        self.verifier = verifier
        self.fail = False
        self.calls: list[dict[str, Any]] = []

    def post(
        self, path: str, body: bytes, headers: dict[str, str]
    ) -> tuple[int, dict]:
        call = {
            "path": str(path),
            "body": body,
            "headers": dict(headers or {}),
        }
        self.calls.append(call)
        if self.fail:
            call["error"] = "ConnectionError"
            raise ConnectionError("simulated replay network loss")

        status, reply = dispatch(
            "POST", path, headers, body, self.hunt, self.verifier
        )
        call["status"] = status
        call["reply"] = reply
        return status, reply


@dataclass
class Rig:
    """Everything a replay test needs, wired together."""

    relay: Relay
    controller: ReplayController
    recorder: ReplayRecorder
    transport: Any
    hunt: Hunt
    uploader: InProcessUploader
    store: HuntStore = field(repr=False)
    gateway: Any = field(repr=False)
    secret: bytes = field(default=DEFAULT_SECRET, repr=False)


def _script_defaults(transport: FakeTransport) -> None:
    """Install the happy-path Slack/OpenRouter script.

    Multiple responses are queued because the uncle also uses the
    ``chat/completions`` route and the final celebration posts to Slack again.
    """
    for index in range(8):
        transport.add(
            "POST",
            "chat.postMessage",
            200,
            {"ok": True, "ts": f"1700000000.{index:06d}"},
        )
    for index in range(8):
        transport.add(
            "POST",
            "files.getUploadURLExternal",
            200,
            {"ok": True, "upload_url": _UPLOAD_URL, "file_id": f"F{index}"},
        )
        transport.add("POST", "/upload/v1/file", 200, b"")
        transport.add(
            "POST", "files.completeUploadExternal", 200, {"ok": True}
        )
    for _ in range(32):
        transport.add("POST", "chat/completions", 200, _SHINY_REPLY)
    for _ in range(8):
        transport.add(
            "POST",
            "reactions.get",
            200,
            {
                "ok": True,
                "message": {"reactions": [{"name": "white_check_mark"}]},
            },
        )


def build_rig(
    shiny_at: set[int] | None = None,
    secret: bytes = DEFAULT_SECRET,
    gateway: GatewayClient | None = None,
) -> Rig:
    """Wire a complete offline hunt and return the :class:`Rig`."""
    controller = ReplayController()
    recorder = ReplayRecorder(shiny_at)

    if gateway is None:
        transport: Any = FakeTransport()
        _script_defaults(transport)
        gateway = GatewayClient(_BASE_URL, transport)
    else:
        transport = getattr(gateway, "transport", None)
        if transport is None and hasattr(gateway, "request"):
            # Allow a bare transport to be passed as ``gateway``.
            transport = gateway
            gateway = GatewayClient(_BASE_URL, transport)
        if isinstance(transport, FakeTransport) and not transport._routes:
            # An explicitly supplied but empty fake gets the normal script;
            # an already scripted fake is left untouched.
            _script_defaults(transport)

    store = HuntStore(":memory:")
    detector = FakeDetector()
    confirmer = Confirmer(gateway, _OPENROUTER_CONNECTION, _MODEL)
    uncle = Uncle(gateway, _OPENROUTER_CONNECTION, _MODEL)
    slack = SlackClient(gateway, _SLACK_CONNECTION, _SLACK_CHANNEL)
    hunt = Hunt(store, detector, confirmer, uncle, slack)

    verifier = Verifier(secret)
    uploader = InProcessUploader(hunt, verifier)

    relay = Relay(
        controller,
        recorder,
        uploader,
        secret,
        poll_interval=0.0,
        sleep=_noop_sleep,
    )

    return Rig(
        relay=relay,
        controller=controller,
        recorder=recorder,
        transport=transport,
        hunt=hunt,
        uploader=uploader,
        store=store,
        gateway=gateway,
        secret=secret,
    )
