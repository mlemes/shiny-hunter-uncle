"""Focused offline tests for the edge walker/recorder and secret loading."""

from __future__ import annotations

import io
import threading
import wave

import numpy as np
import pytest

from edge.live import read_secret
from edge.walk import (
    ClipRecorder,
    FlashDetector,
    NoBattle,
    WalkController,
    silent_wav,
)


def frame(level: int, size: int = 4) -> np.ndarray:
    return np.full((size, size, 3), level, dtype=np.uint8)


class FakeFeed:
    """A feed whose visible frame count is advanced by the fake sleeper."""

    def __init__(self, frames=(), visible: int | None = None):
        self.frames = list(frames)
        self.visible = len(self.frames) if visible is None else visible

    def count(self) -> int:
        return self.visible

    def get(self, i: int):
        if 0 <= i < self.visible and i < len(self.frames):
            return self.frames[i]
        return None

    def latest_full(self):
        return self.frames[self.visible - 1] if self.visible else None

    def reveal_one(self) -> None:
        self.visible = min(len(self.frames), self.visible + 1)


class FakePad:
    def __init__(self):
        self.neutral_calls = 0

    def neutral(self) -> None:
        self.neutral_calls += 1


class FakeTime:
    def __init__(self, feed: FakeFeed | None = None, step: float = 0.01):
        self.now = 0.0
        self.feed = feed
        self.step = step

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += self.step
        if self.feed is not None:
            self.feed.reveal_one()


# ----------------------------------------------------------------------
# FlashDetector
# ----------------------------------------------------------------------
def test_flash_detector_first_push_never_flashes():
    det = FlashDetector(flash_min=1.0)
    assert det.push(frame(0)) is False
    assert det.push(frame(255)) is True


def test_flash_detector_requires_both_thresholds_and_history_expires():
    det = FlashDetector(flash_min=20.0, ratio=2.0, history=1)
    assert det.push(frame(0)) is False
    assert det.push(frame(100)) is True  # jump 100, no previous jump

    # A very small jump is not a flash, but it replaces the old maximum.
    assert det.push(frame(101)) is False
    # Now the big jump is out of the one-entry history, so 50 is a flash.
    assert det.push(frame(151)) is True


def test_flash_detector_reset_starts_over():
    det = FlashDetector(flash_min=10.0)
    det.push(frame(0))
    assert det.push(frame(100)) is True
    det.reset()
    assert det.push(frame(0)) is False
    assert det.push(frame(200)) is True


# ----------------------------------------------------------------------
# silent_wav
# ----------------------------------------------------------------------
def test_silent_wav_is_valid_16_bit_mono_pcm():
    data = silent_wav(seconds=0.01, rate=8000)
    assert data[:4] == b"RIFF"
    assert data[8:12] == b"WAVE"
    with wave.open(io.BytesIO(data), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 8000
        assert wav.getnframes() == 80
        assert wav.readframes(80) == b"\x00" * 160


# ----------------------------------------------------------------------
# WalkController
# ----------------------------------------------------------------------
def make_walker(feed, pad, steps=(), **overrides):
    fake = FakeTime(feed)
    options = dict(
        in_battle=lambda f: False,
        flee=lambda grab: True,
        play_step=lambda step: None,
        timeout_s=5.0,
        poll_s=0.1,
        sleep=fake.sleep,
        clock=fake.clock,
        log=lambda line: None,
    )
    options.update(overrides)
    return WalkController(pad, feed, steps, **options)


def test_walk_starts_at_current_count_and_reports_cue_index():
    frames = [frame(0), frame(0), frame(255)]
    feed = FakeFeed(frames, visible=1)
    pad = FakePad()
    walker = make_walker(feed, pad, steps=[1, 2])

    walker.soft_reset()

    assert walker.cue_index == 2  # frame 0 is before count() and was ignored
    assert pad.neutral_calls >= 1
    assert walker.stuck is False


def test_walk_flees_only_when_a_battle_is_shown():
    battle = frame(9)
    feed = FakeFeed([battle, frame(0), frame(255)], visible=1)
    pad = FakePad()
    flee_calls = []

    def flee(grab):
        flee_calls.append(grab())
        return True

    walker = make_walker(
        feed,
        pad,
        in_battle=lambda f: f is battle,
        flee=flee,
    )

    walker.soft_reset()

    assert len(flee_calls) == 1
    assert flee_calls[0] is battle
    assert walker.cue_index == 2


def test_walk_does_not_flee_without_a_battle():
    feed = FakeFeed([frame(0), frame(0), frame(255)], visible=1)
    pad = FakePad()
    flee_calls = []
    walker = make_walker(feed, pad, flee=lambda grab: flee_calls.append(grab) or True)

    walker.soft_reset()

    assert flee_calls == []
    assert walker.cue_index == 2


def test_failed_flee_sets_stuck_and_stops_before_walking():
    battle = frame(9)
    feed = FakeFeed([battle], visible=1)
    pad = FakePad()
    played = []
    walker = make_walker(
        feed,
        pad,
        in_battle=lambda f: True,
        flee=lambda grab: False,
        play_step=played.append,
    )

    with pytest.raises(RuntimeError, match="flee failed"):
        walker.soft_reset()

    assert walker.stuck is True
    assert walker.cue_index is None
    assert pad.neutral_calls == 1
    assert played == []


def test_stuck_walker_raises_without_touching_anything():
    feed = FakeFeed([frame(9)], visible=1)
    pad = FakePad()
    walker = make_walker(feed, pad, in_battle=lambda f: True)
    walker.stuck = True

    with pytest.raises(RuntimeError):
        walker.soft_reset()

    assert pad.neutral_calls == 0


def test_walk_times_out_and_leaves_pad_neutral():
    feed = FakeFeed([], visible=0)
    pad = FakePad()
    walker = make_walker(feed, pad, steps=[1], timeout_s=0.5, poll_s=0.1)

    with pytest.raises(NoBattle):
        walker.soft_reset()

    assert walker.cue_index is None
    assert pad.neutral_calls >= 1


def test_pad_error_from_walker_thread_is_reraised():
    class Boom(RuntimeError):
        pass

    feed = FakeFeed([], visible=0)
    pad = FakePad()
    ready = threading.Event()

    def play_step(step):
        ready.set()
        raise Boom("serial write failed")

    fake = FakeTime(feed)
    real_sleep = fake.sleep

    def sleep(seconds):
        # Wait for the walker to fail rather than sleeping for real.
        assert ready.wait(timeout=1.0)
        real_sleep(seconds)

    walker = WalkController(
        pad,
        feed,
        [1],
        in_battle=lambda f: False,
        flee=lambda grab: True,
        play_step=play_step,
        timeout_s=5.0,
        poll_s=0.01,
        sleep=sleep,
        clock=fake.clock,
        log=lambda line: None,
    )

    with pytest.raises(Boom, match="serial write failed"):
        walker.soft_reset()

    assert pad.neutral_calls >= 1


# ----------------------------------------------------------------------
# ClipRecorder
# ----------------------------------------------------------------------
class CueController:
    def __init__(self, cue):
        self.cue_index = cue


class BrokenFeed(FakeFeed):
    def get(self, i):
        if i == 1:
            return None
        return super().get(i)


def jpeg(frame_array) -> bytes:
    return b"\xff\xd8" + bytes([int(frame_array[0, 0, 0])])


def test_clip_recorder_builds_the_bundle_and_clears_the_cue():
    feed = FakeFeed([frame(7)] * 5, visible=5)
    controller = CueController(2)
    recorder = ClipRecorder(
        controller,
        feed,
        encode=jpeg,
        frames=3,
        target="bdsp_gastly",
        sleep=lambda s: None,
        clock=lambda: 0.0,
        wall=lambda: 1234.9,
    )

    bundle = recorder.record(7)

    assert bundle.encounter_id == "bdsp_gastly-1234-7"
    assert bundle.seq == 7
    assert bundle.captured_at == 1234.9
    assert bundle.frames == [jpeg(frame(7)) for _ in range(3)]
    assert bundle.meta == {
        "target": "bdsp_gastly",
        "fps": 30,
        "frames": 3,
        "cue_index": 0,
        "source": "live",
    }
    with wave.open(io.BytesIO(bundle.audio_wav), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getframerate() == 48000
    assert controller.cue_index is None


def test_clip_recorder_rejects_missing_cue():
    recorder = ClipRecorder(
        CueController(None),
        FakeFeed([frame(1)], visible=1),
        encode=jpeg,
        frames=1,
    )
    with pytest.raises(RuntimeError):
        recorder.record(0)


def test_clip_recorder_times_out_waiting_for_frames():
    feed = FakeFeed([], visible=0)
    fake = FakeTime(feed, step=0.1)
    recorder = ClipRecorder(
        CueController(0),
        feed,
        encode=jpeg,
        frames=2,
        timeout_s=0.2,
        poll_s=0.1,
        sleep=fake.sleep,
        clock=fake.clock,
    )
    with pytest.raises(RuntimeError):
        recorder.record(0)


def test_clip_recorder_rejects_an_evicted_frame():
    feed = BrokenFeed([frame(1)] * 4, visible=4)
    recorder = ClipRecorder(
        CueController(0),
        feed,
        encode=jpeg,
        frames=3,
        sleep=lambda s: None,
        clock=lambda: 0.0,
    )
    with pytest.raises(RuntimeError, match="missing frame"):
        recorder.record(0)


# ----------------------------------------------------------------------
# read_secret
# ----------------------------------------------------------------------
def test_read_secret_returns_bytes():
    assert read_secret({"UNCLE_HMAC_SECRET": "abc123"}) == b"abc123"


@pytest.mark.parametrize("env", [{}, {"UNCLE_HMAC_SECRET": ""}])
def test_read_secret_exits_naming_the_variable_only(env):
    with pytest.raises(SystemExit) as excinfo:
        read_secret(env)
    message = str(excinfo.value)
    assert "UNCLE_HMAC_SECRET" in message
    assert "abc123" not in message


def test_walk_always_flees_after_a_detected_battle_even_without_a_visible_cue():
    # Encounter 1 is detected; when the next walk starts, the intro is still
    # animating, so in_battle() sees no menu/text. The walker must flee anyway.
    frames = [frame(0), frame(0), frame(255), frame(0), frame(0), frame(255)]
    feed = FakeFeed(frames, visible=1)
    pad = FakePad()
    flee_calls = []

    def flee(grab):
        flee_calls.append(1)
        return True

    walker = make_walker(feed, pad, flee=flee)  # in_battle always False

    walker.soft_reset()  # first walk: overworld, nothing to flee
    assert flee_calls == []
    assert walker.cue_index == 2

    feed.visible = 4  # next walk starts mid-intro
    walker.soft_reset()
    assert flee_calls == [1]
    assert walker.cue_index == 5

    feed.visible = 6
    feed.frames += [frame(0), frame(0), frame(255)]
    walker.soft_reset()
    assert flee_calls == [1, 1]  # flees again after every detected battle
