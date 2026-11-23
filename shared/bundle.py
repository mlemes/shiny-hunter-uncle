"""Encounter bundle wire format and HMAC request signing (shared by edge and Sprite).

The bundle is a single JSON document with base64-encoded binary payloads.  The
bundle is also what gets signed, so the edge relay and the Sprite agent only
need this module to agree on the protocol.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Mapping

__all__ = [
    "MAX_BUNDLE_BYTES",
    "Bundle",
    "BundleError",
    "TooLarge",
    "encode",
    "decode",
    "sign",
    "AuthError",
    "Verifier",
]

#: Hard upper bound for a serialized bundle.  Checked *before* parsing.
MAX_BUNDLE_BYTES = 8 * 1024 * 1024

_JPEG_MAGIC = b"\xff\xd8"
_RIFF_MAGIC = b"RIFF"
_WAVE_MAGIC = b"WAVE"

_TS_HEADER = "X-Timestamp"
_NONCE_HEADER = "X-Nonce"
_SIG_HEADER = "X-Signature"


class BundleError(Exception):
    """Raised when a bundle cannot be serialized or parsed."""


class TooLarge(BundleError):
    """Raised when a bundle exceeds :data:`MAX_BUNDLE_BYTES`."""


@dataclass
class Bundle:
    encounter_id: str
    seq: int
    captured_at: float
    frames: list[bytes]
    audio_wav: bytes
    meta: dict = field(default_factory=dict)


def _as_bytes(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    raise BundleError(f"expected bytes, got {type(value).__name__}")


def _b64_encode(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


def _b64_decode(value: Any, name: str) -> bytes:
    if not isinstance(value, str):
        raise BundleError(f"{name} must be a base64 string")
    try:
        # validate=True rejects junk instead of silently skipping it.
        return base64.b64decode(value.encode("ascii"), validate=True)
    except (binascii.Error, ValueError, UnicodeEncodeError) as exc:
        raise BundleError(f"{name} is not valid base64") from exc


def _check_jpeg(frame: Any, index: int) -> bytes:
    data = _as_bytes(frame)
    if not data.startswith(_JPEG_MAGIC):
        raise BundleError(f"frame {index} is not a JPEG (bad magic)")
    return data


def _check_wav(audio: Any) -> bytes:
    data = _as_bytes(audio)
    if len(data) < 12 or not data.startswith(_RIFF_MAGIC) or data[8:12] != _WAVE_MAGIC:
        raise BundleError("audio_wav is not a RIFF/WAVE file (bad magic)")
    return data


def encode(b: Bundle) -> bytes:
    """Serialize a bundle to compact JSON with base64 payloads."""
    if not isinstance(b, Bundle):
        raise BundleError("encode() expects a Bundle")

    frames = list(b.frames) if b.frames is not None else []
    if not frames:
        raise BundleError("bundle has no frames")
    encoded_frames = [_b64_encode(_check_jpeg(frame, i)) for i, frame in enumerate(frames)]
    encoded_audio = _b64_encode(_check_wav(b.audio_wav))

    if not isinstance(b.meta, Mapping):
        raise BundleError("meta must be a mapping")

    payload = {
        "encounter_id": b.encounter_id,
        "seq": b.seq,
        "captured_at": b.captured_at,
        "frames": encoded_frames,
        "audio_wav": encoded_audio,
        "meta": dict(b.meta),
    }
    try:
        data = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise BundleError(f"bundle is not JSON serializable: {exc}") from exc

    if len(data) > MAX_BUNDLE_BYTES:
        raise TooLarge(f"bundle is {len(data)} bytes (max {MAX_BUNDLE_BYTES})")
    return data


def decode(data: bytes) -> Bundle:
    """Parse and validate a serialized bundle."""
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    elif isinstance(data, str):
        data = data.encode("utf-8")
    elif not isinstance(data, bytes):
        raise BundleError(f"decode() expects bytes, got {type(data).__name__}")

    # Size is checked before any parsing so oversized input is cheap to reject.
    if len(data) > MAX_BUNDLE_BYTES:
        raise TooLarge(f"bundle is {len(data)} bytes (max {MAX_BUNDLE_BYTES})")

    try:
        payload = json.loads(data)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise BundleError(f"invalid bundle JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise BundleError("bundle JSON must be an object")

    required = ("encounter_id", "seq", "captured_at", "frames", "audio_wav", "meta")
    missing = [name for name in required if name not in payload]
    if missing:
        raise BundleError(f"missing field(s): {', '.join(missing)}")

    encounter_id = payload["encounter_id"]
    if not isinstance(encounter_id, str):
        raise BundleError("encounter_id must be a string")

    seq = payload["seq"]
    if isinstance(seq, bool) or not isinstance(seq, int):
        raise BundleError("seq must be an integer")

    captured_at = payload["captured_at"]
    if isinstance(captured_at, bool) or not isinstance(captured_at, (int, float)):
        raise BundleError("captured_at must be a number")

    raw_frames = payload["frames"]
    if not isinstance(raw_frames, list):
        raise BundleError("frames must be a list")
    if not raw_frames:
        raise BundleError("bundle has no frames")
    frames = [
        _check_jpeg(_b64_decode(raw_frame, f"frame {i}"), i)
        for i, raw_frame in enumerate(raw_frames)
    ]

    audio_wav = _check_wav(_b64_decode(payload["audio_wav"], "audio_wav"))

    meta = payload["meta"]
    if not isinstance(meta, dict):
        raise BundleError("meta must be an object")

    return Bundle(
        encounter_id=encounter_id,
        seq=seq,
        captured_at=float(captured_at),
        frames=frames,
        audio_wav=audio_wav,
        meta=meta,
    )


class AuthError(Exception):
    """Raised when a signed request fails authentication."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def _signature(secret: bytes, timestamp: str, nonce: str, body: bytes) -> str:
    message = f"{timestamp}\n{nonce}\n".encode("utf-8") + body
    return hmac.new(secret, message, hashlib.sha256).hexdigest()


def sign(
    body: bytes,
    secret: bytes,
    *,
    timestamp: float | None = None,
    nonce: str | None = None,
) -> dict[str, str]:
    """Return the signed headers for ``body``."""
    if isinstance(secret, str):
        secret = secret.encode("utf-8")
    if isinstance(body, (bytearray, memoryview)):
        body = bytes(body)

    ts = time.time() if timestamp is None else timestamp
    ts_raw = str(ts)
    nce = uuid.uuid4().hex if nonce is None else str(nonce)
    signature = _signature(secret, ts_raw, nce, body)
    return {
        _TS_HEADER: ts_raw,
        _NONCE_HEADER: nce,
        _SIG_HEADER: signature,
    }


class Verifier:
    """Verify signed requests and reject replays within the skew window."""

    def __init__(self, secret: bytes, *, max_skew: float = 300.0, clock=time.time):
        if isinstance(secret, str):
            secret = secret.encode("utf-8")
        self._secret = secret
        self.max_skew = float(max_skew)
        self._clock = clock
        self._nonces: dict[str, float] = {}

    def verify(self, body: bytes, headers: Mapping[str, str]) -> None:
        if not isinstance(body, bytes):
            if isinstance(body, (bytearray, memoryview)):
                body = bytes(body)
            else:
                raise BundleError("body must be bytes")
        if len(body) > MAX_BUNDLE_BYTES:
            raise TooLarge(f"body is {len(body)} bytes (max {MAX_BUNDLE_BYTES})")

        lowered: dict[str, str] = {}
        for key, value in (headers or {}).items():
            lowered[str(key).lower()] = value

        ts_raw = lowered.get("x-timestamp")
        nonce = lowered.get("x-nonce")
        signature = lowered.get("x-signature")
        if not ts_raw or not nonce or not signature:
            raise AuthError("missing")

        try:
            ts = float(ts_raw)
        except (TypeError, ValueError):
            raise AuthError("stale") from None

        # NaN/inf parse as floats but have no meaningful skew relationship.
        if not math.isfinite(ts):
            raise AuthError("stale")

        now = float(self._clock())
        if not math.isfinite(now) or abs(now - ts) > self.max_skew:
            raise AuthError("stale")

        expected = _signature(self._secret, str(ts_raw), str(nonce), body)
        # Never let a malformed signature reach compare_digest: non-ASCII str
        # values raise TypeError there instead of failing authentication.
        if isinstance(signature, bytes):
            try:
                supplied = signature.decode("ascii")
            except UnicodeDecodeError:
                raise AuthError("bad_signature") from None
        elif isinstance(signature, str):
            supplied = signature
        else:
            raise AuthError("bad_signature")
        supplied = supplied.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", supplied):
            raise AuthError("bad_signature")
        if not hmac.compare_digest(expected, supplied):
            raise AuthError("bad_signature")

        # Only remember nonces we actually authenticated.  A nonce is retained
        # until *its own* timestamp leaves the acceptance window, so a
        # future-dated request cannot be replayed after a clock-relative
        # eviction that ignores its timestamp.
        self._nonces = {
            n: seen
            for n, seen in self._nonces.items()
            if seen + self.max_skew >= now
        }
        key = str(nonce)
        if key in self._nonces:
            raise AuthError("replay")
        self._nonces[key] = ts
