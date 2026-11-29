"""The capture's formats, shared by capture/ (which records them) and detectors/ (which
scores them): video frame rate and clip scale, audio rate, and 16-bit PCM WAV files.

Numpy and stdlib only; imports nothing from switchbot.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

FPS = 30  # measured 30.0 on this dongle, see docs/DATA.md
DOWNSAMPLE = 4  # a clip is the 720p capture block-averaged 4x in both axes
RATE = 48000  # the dongle's sound card, measured 2026-10-09 (docs/DATA.md)
CHANNELS = 2


def to_mono(raw: bytes, channels: int = CHANNELS) -> np.ndarray:
    """S16_LE interleaved bytes -> mono float32 in [-1, 1]."""
    x = np.frombuffer(raw[: len(raw) // (2 * channels) * 2 * channels], dtype="<i2")
    return x.reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768.0


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """(mono float32 samples, rate) of a 16-bit PCM WAV file."""
    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit PCM, got {8 * w.getsampwidth()}-bit")
        return to_mono(w.readframes(w.getnframes()), w.getnchannels()), w.getframerate()


def write_wav(path: str | Path, samples: np.ndarray, rate: int = RATE) -> Path:
    """Write mono float samples as a 16-bit PCM WAV file and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return path
