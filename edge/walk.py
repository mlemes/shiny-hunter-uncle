"""Walking the game until the next wild battle, and recording the encounter.

This module is deliberately hardware free: the pad, the capture feed, timing and
logging are all injected.  ``WalkController`` implements the relay's
``Controller`` protocol (``soft_reset`` means "flee any current battle, then walk
until flash cue starts a new one") and ``ClipRecorder`` implements ``Recorder``.
"""

from __future__ import annotations

import io
import threading
import time
import wave
from collections import deque
from typing import Callable, Protocol, Sequence, runtime_checkable

import numpy as np

from edge.relay import format_log

__all__ = [
    "NoBattle",
    "FlashDetector",
    "silent_wav",
    "FrameFeed",
    "WalkController",
    "ClipRecorder",
]


class NoBattle(RuntimeError):
    """Raised when walking did not start a battle within the timeout."""


class FlashDetector:
    """Detect the white flash that starts a wild encounter.

    A frame is a flash when its mean luminance jumps far compared with the recent
    history of jumps.  Keeping the comparison relative lets the detector work on
    both a dark cave and a bright route without retuning the absolute threshold.
    """

    def __init__(self, flash_min: float = 20.0, ratio: float = 2.0, history: int = 30):
        self.flash_min = float(flash_min)
        self.ratio = float(ratio)
        self.history = int(history)
        self.reset()

    def reset(self) -> None:
        self._prev_lum: float | None = None
        # ``history <= 0`` means that no previous jump is remembered.
        self._jumps: deque[float] | None = (
            deque(maxlen=self.history) if self.history > 0 else None
        )

    def push(self, frame: np.ndarray) -> bool:
        """Feed one uint8 HxWx3 frame; return True on the first flash frame."""
        luminance = float(np.asarray(frame).mean())

        # The very first frame has nothing to compare with, so it can never be a
        # flash.  It only establishes the baseline for the next frame.
        if self._prev_lum is None:
            self._prev_lum = luminance
            return False

        jump = abs(luminance - self._prev_lum)
        self._prev_lum = luminance

        previous = max(self._jumps, default=0.0) if self._jumps is not None else 0.0
        is_flash = jump >= self.flash_min and jump >= self.ratio * previous

        # Jumps are always part of the history, including one that is not, yet,
        # far enough above the old maximum to be accepted as a flash.
        if self._jumps is not None:
            self._jumps.append(jump)
        return is_flash


def silent_wav(seconds: float = 0.1, rate: int = 48000) -> bytes:
    """A valid 16-bit mono PCM WAV containing ``seconds`` of silence."""
    nframes = int(seconds * rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * max(0, nframes))
    return buffer.getvalue()


@runtime_checkable
class FrameFeed(Protocol):
    """Read-only view of the capture stream used by the walker and recorder."""

    def count(self) -> int:  # pragma: no cover - protocol definition
        """Number of frames captured so far; monotonic."""
        ...

    def get(self, i: int) -> np.ndarray | None:  # pragma: no cover - protocol definition
        """Small (180x320 BGR) frame with absolute 0-based index ``i``, if held."""
        ...

    def latest_full(self) -> np.ndarray | None:  # pragma: no cover - protocol definition
        """Newest full-resolution 720p BGR frame, if any."""
        ...


class WalkController:
    """Flee any battle, walk, and stop on the flash that starts the next battle."""

    def __init__(
        self,
        pad,
        feed: FrameFeed,
        steps: Sequence,
        *,
        in_battle: Callable[[np.ndarray], bool],
        flee: Callable[[Callable[[], np.ndarray | None]], bool],
        play_step: Callable[[object], None],
        detector: FlashDetector | None = None,
        timeout_s: float = 300.0,
        poll_s: float = 0.02,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
    ):
        self.pad = pad
        self.feed = feed
        self.steps = tuple(steps)
        self.in_battle = in_battle
        self._battle_open = False
        self.flee = flee
        self.play_step = play_step
        self.detector = detector if detector is not None else FlashDetector()
        self._owns_detector = detector is None
        self.timeout_s = float(timeout_s)
        self.poll_s = float(poll_s)
        self.sleep = sleep
        self.clock = clock
        self.log = log

        self.cue_index: int | None = None
        self.stuck = False

        self._stop: threading.Event | None = None
        self._walker: threading.Thread | None = None
        self._walker_error: BaseException | None = None

    def _emit(self, message: str) -> None:
        line = format_log("PC", message)
        try:
            self.log(line, flush=True)
        except TypeError:
            self.log(line)

    # ------------------------------------------------------------------
    # Walker thread
    # ------------------------------------------------------------------
    def _walk_loop(self, stop: threading.Event) -> None:
        try:
            while not stop.is_set():
                for step in self.steps:
                    if stop.is_set():
                        return
                    self.play_step(step)
        except BaseException as exc:  # noqa: BLE001 - re-raised in soft_reset
            self._walker_error = exc
            stop.set()

    def _stop_walker(self) -> None:
        stop, walker = self._stop, self._walker
        if stop is not None:
            stop.set()
        if walker is not None and walker.is_alive():
            walker.join()
        self._stop = None
        self._walker = None

    def _neutral(self) -> None:
        try:
            self.pad.neutral()
        except Exception as exc:  # pragma: no cover - defensive cleanup
            self._emit(f"error: pad.neutral failed: {exc}")

    # ------------------------------------------------------------------
    # Relay Controller protocol
    # ------------------------------------------------------------------
    def soft_reset(self) -> None:
        """Flee the current battle (if any), then walk until a battle starts."""
        if self.stuck:
            raise RuntimeError("controller is stuck")

        self._emit("walking started")
        self.cue_index = None
        # The detector is reset for every walk so its first frame can never be
        # a flash left over from the previous encounter.
        detector = self.detector
        detector.reset()
        try:
            latest = self.feed.latest_full()
            # After a recorded encounter we KNOW a battle is open, even if the
            # intro is still animating and no menu/text cue is visible yet; the
            # frame check alone missed those and walked inside the battle.
            battle_open = self._battle_open or (
                latest is not None and self.in_battle(latest)
            )
            if battle_open:
                def grab():
                    return self.feed.latest_full()

                self._emit("fleeing current battle")
                flee_started = self.clock()
                if not self.flee(grab):
                    self.stuck = True
                    raise RuntimeError("flee failed")
                self._emit(
                    f"flee done in {max(0.0, self.clock() - flee_started):.1f} s"
                )
            self._battle_open = False
        except BaseException:
            self._neutral()
            raise

        self.cue_index = None
        self._walker_error = None
        stop = threading.Event()
        self._stop = stop
        walker = threading.Thread(target=self._walk_loop, args=(stop,), daemon=True)
        self._walker = walker
        try:
            walker.start()
            start = self.clock()
            index = int(self.feed.count())
            while True:
                error = self._walker_error
                if error is not None:
                    raise error

                feed_error = getattr(self.feed, "error", None)
                if feed_error:
                    self._emit(f"error: capture failed: {feed_error}")
                    raise RuntimeError(f"capture failed: {feed_error}")

                elapsed = max(0.0, self.clock() - start)
                if elapsed >= self.timeout_s:
                    self._emit(f"no battle detected after {elapsed:.1f} s")
                    raise NoBattle("no battle detected")

                available = int(self.feed.count())
                if index >= available:
                    self.sleep(self.poll_s)
                    continue

                frame = self.feed.get(index)
                current = index
                index += 1
                if frame is None:
                    # Evicted before we got to it; keep moving in index order.
                    continue

                if detector.push(frame):
                    self._battle_open = True
                    self.cue_index = current
                    self._emit(
                        f"battle detected after "
                        f"{max(0.0, self.clock() - start):.1f} s"
                    )
                    return
        finally:
            try:
                self._stop_walker()
            finally:
                self._neutral()


class ClipRecorder:
    """Turn the frames around ``controller.cue_index`` into a relay Bundle."""

    def __init__(
        self,
        controller,
        feed: FrameFeed,
        *,
        encode: Callable[[np.ndarray], bytes],
        frames: int = 152,
        target: str = "bdsp_gastly",
        timeout_s: float = 30.0,
        poll_s: float = 0.02,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        run_id: str | None = None,
        log: Callable[[str], None] = print,
    ):
        from shared.bundle import Bundle

        self._bundle_cls = Bundle
        self.controller = controller
        self.feed = feed
        self.encode = encode
        self.frames = int(frames)
        self.target = str(target)
        self.timeout_s = float(timeout_s)
        self.poll_s = float(poll_s)
        self.sleep = sleep
        self.clock = clock
        self.wall = wall
        self.run_id = str(int(wall())) if run_id is None else str(run_id)
        self.log = log

    def _emit(self, message: str) -> None:
        line = format_log("PC", message)
        try:
            self.log(line, flush=True)
        except TypeError:
            self.log(line)

    def record(self, seq: int):
        """Wait for and encode the encounter frames; return a :class:`Bundle`."""
        cue = self.controller.cue_index
        if cue is None:
            raise RuntimeError("no cue_index; nothing to record")
        cue = int(cue)

        self._emit(f"recording {self.frames} frames from cue {cue}")
        start = self.clock()
        while int(self.feed.count()) < cue + self.frames:
            if self.clock() - start >= self.timeout_s:
                raise RuntimeError("timed out waiting for encounter frames")
            self.sleep(self.poll_s)

        encoded: list[bytes] = []
        for i in range(cue, cue + self.frames):
            frame = self.feed.get(i)
            if frame is None:
                raise RuntimeError(f"missing frame {i}")
            encoded.append(self.encode(frame))

        bundle = self._bundle_cls(
            encounter_id=f"{self.target}-{self.run_id}-{seq}",
            seq=seq,
            captured_at=self.wall(),
            frames=encoded,
            audio_wav=silent_wav(),
            meta={
                "target": self.target,
                "fps": 30,
                "frames": len(encoded),
                "cue_index": 0,
                "source": "live",
            },
        )
        self.controller.cue_index = None
        self._emit(f"recorded {len(encoded)} frames")
        return bundle
