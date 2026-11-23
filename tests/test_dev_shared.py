"""Developer helper tests for shared/bundle.py and shared/gateway.py."""

from __future__ import annotations

import hashlib
import hmac
import json
import time

import pytest

from shared import bundle as bmod
from shared.bundle import (
    MAX_BUNDLE_BYTES,
    AuthError,
    Bundle,
    BundleError,
    TooLarge,
    Verifier,
    decode,
    encode,
    sign,
)
from shared.gateway import (
    DEFAULT_BASE_URL,
    FakeTransport,
    GatewayClient,
    GatewayError,
)

JPEG = b"\xff\xd8\xff\xe0" + b"jpegdata"
WAV = b"RIFF" + (36).to_bytes(4, "little") + b"WAVE" + b"fmt " + b"\x00" * 32
SECRET = b"dev-secret"


def make_bundle(**overrides):
    kwargs = dict(
        encounter_id="enc-1",
        seq=7,
        captured_at=1234.5,
        frames=[JPEG, JPEG + b"2"],
        audio_wav=WAV,
        meta={"synthetic_shiny": True},
    )
    kwargs.update(overrides)
    return Bundle(**kwargs)


# --------------------------------------------------------------------------
# bundle format
# --------------------------------------------------------------------------


def test_max_bundle_bytes_is_8_mib():
    assert MAX_BUNDLE_BYTES == 8 * 1024 * 1024


def test_encode_decode_roundtrip():
    original = make_bundle()
    data = encode(original)
    assert isinstance(data, bytes)
    raw = json.loads(data)
    assert isinstance(raw["frames"][0], str)

    parsed = decode(data)
    assert parsed.encounter_id == original.encounter_id
    assert parsed.seq == original.seq
    assert parsed.captured_at == original.captured_at
    assert parsed.frames == original.frames
    assert parsed.audio_wav == original.audio_wav
    assert parsed.meta == original.meta


@pytest.mark.parametrize("bad", [b"", b"not json", b"[1,2,3]", b"\xff"])
def test_decode_bad_json(bad):
    with pytest.raises(BundleError):
        decode(bad)


def test_decode_missing_each_field():
    payload = json.loads(encode(make_bundle()))
    for name in ("encounter_id", "seq", "captured_at", "frames", "audio_wav", "meta"):
        broken = dict(payload)
        del broken[name]
        with pytest.raises(BundleError):
            decode(json.dumps(broken).encode())


def test_decode_rejects_no_frames():
    payload = json.loads(encode(make_bundle()))
    payload["frames"] = []
    with pytest.raises(BundleError):
        decode(json.dumps(payload).encode())


def test_decode_rejects_bad_jpeg_magic():
    payload = json.loads(encode(make_bundle()))
    payload["frames"][0] = bmod._b64_encode(b"GIF89a")
    with pytest.raises(BundleError):
        decode(json.dumps(payload).encode())


def test_decode_rejects_bad_wav_magic():
    payload = json.loads(encode(make_bundle()))
    payload["audio_wav"] = bmod._b64_encode(b"XXXX" + b"\x00" * 16)
    with pytest.raises(BundleError):
        decode(json.dumps(payload).encode())


def test_decode_rejects_bad_base64():
    payload = json.loads(encode(make_bundle()))
    payload["frames"][0] = "!!!not base64!!!"
    with pytest.raises(BundleError):
        decode(json.dumps(payload).encode())


def test_decode_too_large_is_checked_before_parsing():
    oversized = b"{" + b"x" * MAX_BUNDLE_BYTES
    with pytest.raises(TooLarge) as excinfo:
        decode(oversized)
    assert isinstance(excinfo.value, BundleError)


def test_encode_too_large():
    huge = make_bundle(frames=[JPEG + b"\x00" * MAX_BUNDLE_BYTES])
    with pytest.raises(TooLarge):
        encode(huge)


def test_encode_rejects_empty_frames_and_bad_magic():
    with pytest.raises(BundleError):
        encode(make_bundle(frames=[]))
    with pytest.raises(BundleError):
        encode(make_bundle(frames=[b"not-a-jpeg"]))
    with pytest.raises(BundleError):
        encode(make_bundle(audio_wav=b"not-a-wav"))


# --------------------------------------------------------------------------
# signing / verification
# --------------------------------------------------------------------------


def test_sign_headers_and_hmac_formula():
    body = b"payload"
    headers = sign(body, SECRET, timestamp=1234.5, nonce="abc123")
    assert headers["X-Timestamp"] == "1234.5"
    assert headers["X-Nonce"] == "abc123"
    expected = hmac.new(
        SECRET, b"1234.5\nabc123\n" + body, hashlib.sha256
    ).hexdigest()
    assert headers["X-Signature"] == expected
    assert SECRET not in "".join(headers.values()).encode()


def test_sign_defaults_timestamp_and_nonce():
    first = sign(b"x", SECRET)
    second = sign(b"x", SECRET)
    assert first["X-Nonce"] != second["X-Nonce"]
    assert float(first["X-Timestamp"]) > 0
    assert set(first) == {"X-Timestamp", "X-Nonce", "X-Signature"}


def test_verifier_accepts_valid_headers_case_insensitively():
    body = b"hello"
    headers = sign(body, SECRET)
    lowered = {k.lower(): v for k, v in headers.items()}
    assert Verifier(SECRET).verify(body, lowered) is None


def test_verifier_rejects_bad_signature():
    body = b"hello"
    headers = sign(body, SECRET)
    with pytest.raises(AuthError) as excinfo:
        Verifier(SECRET).verify(b"tampered", headers)
    assert excinfo.value.reason == "bad_signature"

    with pytest.raises(AuthError) as excinfo:
        Verifier(b"wrong").verify(body, headers)
    assert excinfo.value.reason == "bad_signature"


def test_verifier_missing_headers():
    body = b"hello"
    headers = sign(body, SECRET)
    for name in ("X-Timestamp", "X-Nonce", "X-Signature"):
        partial = dict(headers)
        del partial[name]
        with pytest.raises(AuthError) as excinfo:
            Verifier(SECRET).verify(body, partial)
        assert excinfo.value.reason == "missing"


def test_verifier_stale_past_and_future():
    body = b"hello"
    for ts in (time.time() - 10_000, time.time() + 10_000):
        headers = sign(body, SECRET, timestamp=ts)
        with pytest.raises(AuthError) as excinfo:
            Verifier(SECRET, max_skew=300).verify(body, headers)
        assert excinfo.value.reason == "stale"


def test_verifier_rejects_replay():
    body = b"hello"
    headers = sign(body, SECRET)
    verifier = Verifier(SECRET)
    verifier.verify(body, headers)
    with pytest.raises(AuthError) as excinfo:
        verifier.verify(body, headers)
    assert excinfo.value.reason == "replay"


def test_verifier_evicts_old_nonces():
    now = [1000.0]
    verifier = Verifier(SECRET, max_skew=10, clock=lambda: now[0])
    body = b"hello"

    first = sign(body, SECRET, timestamp=now[0], nonce="n1")
    verifier.verify(body, first)

    # Still inside the window: replay.
    now[0] = 1005.0
    with pytest.raises(AuthError) as excinfo:
        verifier.verify(body, first)
    assert excinfo.value.reason == "replay"

    # Beyond the window the old nonce is evicted, so reuse is allowed.
    now[0] = 1020.0
    refreshed = sign(body, SECRET, timestamp=now[0], nonce="n1")
    verifier.verify(body, refreshed)


def test_verifier_too_large_body_before_auth():
    with pytest.raises(TooLarge):
        Verifier(SECRET).verify(b"x" * (MAX_BUNDLE_BYTES + 1), {})


# --------------------------------------------------------------------------
# gateway
# --------------------------------------------------------------------------


def test_default_base_url():
    assert DEFAULT_BASE_URL == "https://api.sprites.dev/v1/gateway"


def test_call_builds_url_and_carries_no_auth():
    transport = FakeTransport()
    transport.add("POST", "/chat/completions", 200, {"choices": []})
    client = GatewayClient("https://gw.test/v1/gateway/", transport)

    result = client.call(
        "openrouter", "conn-1", "/chat/completions", json={"model": "m"}
    )

    assert result == {"choices": []}
    assert len(transport.calls) == 1
    call = transport.calls[0]
    assert call["method"] == "POST"
    assert call["url"] == "https://gw.test/v1/gateway/openrouter/conn-1/chat/completions"
    assert json.loads(call["body"]) == {"model": "m"}
    lower_headers = {k.lower(): v for k, v in call["headers"].items()}
    assert "authorization" not in lower_headers
    assert "cookie" not in lower_headers
    assert lower_headers["content-type"] == "application/json"


def test_client_uses_default_base_url():
    transport = FakeTransport()
    transport.add("GET", "/health", 200, {"ok": True})
    client = GatewayClient(transport=transport)
    assert client.call("p", "c", "health", method="GET") == {"ok": True}
    assert transport.calls[0]["url"] == f"{DEFAULT_BASE_URL}/p/c/health"
    assert transport.calls[0]["body"] is None


def test_call_raw_data_and_content_type():
    transport = FakeTransport()
    transport.add("POST", "/files", 200, b"")
    client = GatewayClient("https://gw.test", transport)
    assert client.call("slack", "c", "files", data=b"raw") == {}
    call = transport.calls[0]
    assert call["body"] == b"raw"
    assert call["headers"]["Content-Type"] == "application/octet-stream"


def test_call_json_overrides_data_and_custom_content_type():
    transport = FakeTransport()
    transport.add("POST", "/x", 200, {})
    client = GatewayClient("https://gw.test", transport)
    client.call("p", "c", "x", json={"a": 1}, data=b"ignored", content_type="text/plain")
    call = transport.calls[0]
    assert json.loads(call["body"]) == {"a": 1}
    assert call["headers"]["Content-Type"] == "text/plain"


def test_empty_response_becomes_empty_dict():
    transport = FakeTransport()
    transport.add("POST", "/empty", 200, b"")
    client = GatewayClient("https://gw.test", transport)
    assert client.call("p", "c", "empty") == {}


def test_gateway_error_on_http_failure():
    transport = FakeTransport()
    transport.add("POST", "/bad", 500, b"boom")
    client = GatewayClient("https://gw.test", transport)
    with pytest.raises(GatewayError) as excinfo:
        client.call("p", "c", "bad")
    assert excinfo.value.status == 500
    assert excinfo.value.body == b"boom"


def test_gateway_error_on_transport_failure():
    class Boom:
        def request(self, method, url, headers, body):
            raise TimeoutError("no network")

    client = GatewayClient("https://gw.test", Boom())
    with pytest.raises(GatewayError) as excinfo:
        client.call("p", "c", "x")
    assert excinfo.value.status is None
    assert b"no network" in excinfo.value.body


def test_gateway_error_on_unparseable_response():
    transport = FakeTransport()
    transport.add("POST", "/junk", 200, b"not json")
    client = GatewayClient("https://gw.test", transport)
    with pytest.raises(GatewayError):
        client.call("p", "c", "junk")


def test_fake_transport_fifo_and_recording():
    transport = FakeTransport()
    transport.add("POST", "reactions.get", 200, {"first": True})
    transport.add("POST", "reactions.get", 200, {"second": True})
    transport.add("GET", "healthz", 200, b"ok")

    assert transport.request("POST", "https://x/a/reactions.get", {}, b"{}") == (
        200,
        b'{"first": true}',
    )
    assert transport.request("POST", "https://x/b/reactions.get", {}, None) == (
        200,
        b'{"second": true}',
    )
    # Method must match; GET route only matches healthz.
    assert transport.request("POST", "https://x/healthz", {}, None) == (404, b"")
    # Unmatched request is a recorded 404.
    assert transport.request("DELETE", "https://x/nope", {"A": "b"}, b"z") == (
        404,
        b"",
    )

    assert len(transport.calls) == 4
    assert transport.calls[3]["method"] == "DELETE"
    assert transport.calls[3]["headers"] == {"A": "b"}
    assert transport.calls[3]["body"] == b"z"


def test_fake_transport_routes_constructor():
    transport = FakeTransport([("POST", "/x", 201, {"ok": 1})])
    status, body = transport.request("POST", "https://h/x", {}, None)
    assert status == 201
    assert json.loads(body) == {"ok": 1}


def test_fake_transport_routes_mapping():
    transport = FakeTransport({"/any": {"a": 1}})
    status, body = transport.request("POST", "https://h/any", {}, None)
    assert status == 200
    assert json.loads(body) == {"a": 1}
