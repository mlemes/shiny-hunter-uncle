"""Synthetic encounter fixtures for the offline replay rig.

Nothing here is real game footage: frames are generated with Pillow, audio is
a tiny generated WAV, and every bundle is explicitly labelled as a replay.
"""

from __future__ import annotations

import io
import math
import struct
import wave

from PIL import Image

from shared.bundle import Bundle

__all__ = ["make_jpeg", "make_wav", "make_bundle"]

_SAMPLE_RATE = 8000


def make_jpeg(color, size=(64, 64)) -> bytes:
    """Return a valid JPEG image filled with ``color``."""
    width, height = size
    image = Image.new("RGB", (int(width), int(height)), color)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def make_wav(seconds: float = 0.2) -> bytes:
    """Return a small mono 16-bit PCM WAV (a quiet tone) of ``seconds``."""
    duration = max(0.0, float(seconds))
    frame_count = int(round(_SAMPLE_RATE * duration))

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(_SAMPLE_RATE)
        frames = bytearray()
        for index in range(frame_count):
            # A very quiet 440 Hz tone; the replay detector does not need it.
            sample = int(3000 * math.sin(2.0 * math.pi * 440.0 * index / _SAMPLE_RATE))
            frames.extend(struct.pack("<h", sample))
        wav.writeframes(bytes(frames))
    return buffer.getvalue()


def make_bundle(seq: int, shiny: bool = False) -> Bundle:
    """Build one deterministic, clearly-labelled replay encounter."""
    seq = int(seq)
    is_shiny = bool(shiny)
    # Gold for a synthetic shiny, muted slate for an ordinary encounter.
    color = (212, 175, 55) if is_shiny else (88, 96, 112)
    return Bundle(
        encounter_id=f"replay-{seq}",
        seq=seq,
        captured_at=1000.0 + seq,
        frames=[make_jpeg(color)],
        audio_wav=make_wav(),
        meta={"synthetic_shiny": is_shiny, "replay": True},
    )
