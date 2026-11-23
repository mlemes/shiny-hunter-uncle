"""Focused helper tests for the confirm-reply and Verifier hardening fixes."""

from __future__ import annotations

import json

import pytest

from shared.bundle import AuthError, Verifier, sign
from shared.gateway import FakeTransport, GatewayClient
from sprite.confirm import Confirmation, Confirmer, _parse_reply

JPEG = b"\xff\xd8\xff\xe0fake-jpeg"
SECRET = b"fix-a-secret"
UNAVAILABLE = Confirmation(shiny=True, reason="confirm unavailable")


def _gateway_with(content: object) -> GatewayClient:
    transport = FakeTransport()
    transport.add(
        "POST",
        "chat/completions",
        200,
        {"choices": [{"message": {"content": content}}]},
    )
    return GatewayClient("https://gw.test/v1/gateway", transport)


def _confirm(content: object) -> Confirmation:
    return Confirmer(_gateway_with(content), "c", "m").confirm([JPEG])


# ---------------------------------------------------------------------------
# sprite/confirm.py: ``shiny`` must be a real JSON bool, ``reason`` a str
# ---------------------------------------------------------------------------


def test_parse_reply_accepts_contract_shape_only():
    assert _parse_reply('{"shiny": false, "reason": "plain"}') == Confirmation(
        shiny=False, reason="plain"
    )
    assert _parse_reply('{"shiny": true, "reason": "sparkles"}') == Confirmation(
        shiny=True, reason="sparkles"
    )


@pytest.mark.parametrize(
    "content",
    [
        '{"shiny": "yes", "reason": "string bool"}',
        '{"shiny": "true", "reason": "string bool"}',
        '{"shiny": 1, "reason": "int bool"}',
        '{"shiny": null, "reason": "null bool"}',
        '{"reason": "missing bool"}',
        '{"shiny": true, "reason": 1}',
        '{"shiny": true, "reason": null}',
        '{"shiny": true}',
        '{"shiny": true, "reason": ["nested"]}',
    ],
)
def test_parse_reply_rejects_non_contract_fields(content):
    assert _parse_reply(content) is None


@pytest.mark.parametrize(
    "content",
    [
        '{"shiny": "yes", "reason": "string bool"}',
        '{"shiny": 0, "reason": "int bool"}',
        '{"shiny": null, "reason": "null bool"}',
        '{"reason": "missing bool"}',
        '{"shiny": true, "reason": 42}',
        '{"shiny": true}',
    ],
)
def test_confirmer_falls_back_on_invalid_reply_fields(content):
    assert _confirm(content) == UNAVAILABLE


def test_confirmer_still_uses_valid_bool_reply():
    assert _confirm('{"shiny": false, "reason": "plain"}') == Confirmation(
        shiny=False, reason="plain"
    )


# ---------------------------------------------------------------------------
# shared/bundle.py: Verifier hardening
# ---------------------------------------------------------------------------


def _verify(verifier: Verifier, body: bytes, headers: dict[str, str]) -> str:
    with pytest.raises(AuthError) as excinfo:
        verifier.verify(body, headers)
    return excinfo.value.reason


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "Infinity"])
def test_verifier_rejects_non_finite_timestamp(raw):
    body = b"payload"
    headers = sign(body, SECRET, timestamp=1000.0, nonce="n")
    headers["X-Timestamp"] = raw
    assert _verify(Verifier(SECRET, clock=lambda: 1000.0), body, headers) == "stale"


@pytest.mark.parametrize("bad", ["z" * 64, "0" * 63 + "g", "é" * 64, "not-hex"])
def test_verifier_non_hex_signature_is_bad_signature(bad):
    body = b"payload"
    headers = sign(body, SECRET, timestamp=1000.0, nonce="n")
    headers["X-Signature"] = bad
    assert _verify(Verifier(SECRET, clock=lambda: 1000.0), body, headers) == "bad_signature"


def test_verifier_non_ascii_signature_bytes_never_typeerror():
    body = b"payload"
    headers = sign(body, SECRET, timestamp=1000.0, nonce="n")
    headers["X-Signature"] = "\u00e9".encode("utf-8")  # type: ignore[assignment]
    assert _verify(Verifier(SECRET, clock=lambda: 1000.0), body, headers) == "bad_signature"


def test_future_dated_nonce_survives_clock_relative_eviction():
    now = [1000.0]
    verifier = Verifier(SECRET, max_skew=10, clock=lambda: now[0])
    body = b"payload"
    headers = sign(body, SECRET, timestamp=1008.0, nonce="future")

    verifier.verify(body, headers)  # inside the acceptance window
    now[0] = 1015.0  # older than now - max_skew, but ts + max_skew is 1018
    assert _verify(verifier, body, headers) == "replay"

    # Once its own timestamp leaves the window the nonce may be evicted.
    now[0] = 1030.0
    refreshed = sign(body, SECRET, timestamp=1030.0, nonce="future")
    verifier.verify(body, refreshed)


def test_valid_signature_still_verifies_and_replays():
    now = [1000.0]
    verifier = Verifier(SECRET, max_skew=10, clock=lambda: now[0])
    body = b"payload"
    headers = sign(body, SECRET, timestamp=1000.0, nonce="n1")
    verifier.verify(body, headers)
    assert _verify(verifier, body, headers) == "replay"
    assert json.loads(json.dumps(headers))  # headers remain plain strings
