"""Developer tests for the pure-stdlib Sparkle decision logic."""

from __future__ import annotations

import pytest

from sprite.judge import Evidence, SwitchbotDetectorAdapter, Verdict
from sprite.sparkle import SparkleImpl, longest_run

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt "
FRAMES = [b"frame-0", b"frame-1", b"frame-2"]


def evidence(n: int = 3) -> Evidence:
    return Evidence(frames=FRAMES[:n], audio_wav=WAV, meta={"tag": "keep"})


def impl(probs, **kwargs):
    calls = []

    def score_fn(frames):
        calls.append(frames)
        return probs

    return SparkleImpl(score_fn, **kwargs), calls


# ---------------------------------------------------------------------------
# longest_run
# ---------------------------------------------------------------------------


def test_longest_run_handles_empty_and_threshold_edges():
    assert longest_run([], 0.5) == 0
    assert longest_run([0.5, 0.5, 0.5], 0.5) == 3
    assert longest_run([0.49, 0.5, 0.49], 0.5) == 1
    assert longest_run([0.9, 0.0, 0.9, 0.8], 0.5) == 2


# ---------------------------------------------------------------------------
# SparkleImpl
# ---------------------------------------------------------------------------


def test_score_fn_is_called_once_with_all_frames_and_evidence_is_kept():
    sparkle, calls = impl([0.1, 0.2, 0.3])
    ev = evidence()
    before_frames = list(ev.frames)
    before_meta = dict(ev.meta)

    result = sparkle.judge(ev)

    assert len(calls) == 1
    assert calls[0] == before_frames
    assert result == Verdict(False, 0.3, "no sparkle run=2 peak=0.30")
    assert ev.frames == before_frames
    assert ev.meta == before_meta


def test_length_mismatch_raises_value_error():
    sparkle, _ = impl([0.9, 0.9])
    with pytest.raises(ValueError):
        sparkle.judge(evidence())


def test_strict_alarm_reason_does_not_mention_relaxed():
    sparkle, _ = impl([0.9] * 12, tau=0.5, r=12, tau_relaxed=0.14, r_relaxed=12)
    result = sparkle.judge(Evidence(frames=[b"f"] * 12, audio_wav=WAV))

    assert result.alarm is True
    assert result.score == pytest.approx(0.9)
    assert "strict" in result.reason
    assert "relaxed" not in result.reason
    assert "run=12" in result.reason
    assert "peak=0.90" in result.reason


def test_relaxed_only_alarm_reason_does_not_mention_strict():
    sparkle, _ = impl([0.2] * 12, tau=0.5, r=12, tau_relaxed=0.14, r_relaxed=12)
    result = sparkle.judge(Evidence(frames=[b"f"] * 12, audio_wav=WAV))

    assert result.alarm is True
    assert result.score == pytest.approx(0.2)
    assert "relaxed" in result.reason
    assert "strict" not in result.reason
    assert "run=12" in result.reason


def test_below_relaxed_run_is_no_sparkle():
    sparkle, _ = impl(
        [0.2] * 11 + [0.0], tau=0.5, r=12, tau_relaxed=0.14, r_relaxed=12
    )
    result = sparkle.judge(Evidence(frames=[b"f"] * 12, audio_wav=WAV))

    assert result.alarm is False
    assert result.score == pytest.approx(0.2)
    assert "no sparkle" in result.reason
    assert "relaxed" not in result.reason


def test_window_is_inclusive_and_only_window_probabilities_count():
    probs = [0.99, 0.1, 0.2, 0.3, 0.99]
    sparkle, _ = impl(probs, window=(1, 3))
    result = sparkle.judge(Evidence(frames=[b"f"] * 5, audio_wav=WAV))

    assert result.score == pytest.approx(0.3)
    assert result.reason.endswith("peak=0.30")


def test_window_is_clamped_to_the_clip_bounds():
    sparkle, _ = impl([0.1, 0.2, 0.7], window=(1, 99))
    assert sparkle.judge(evidence()).score == pytest.approx(0.7)

    sparkle, _ = impl([0.7, 0.2, 0.1], window=(-99, 0))
    assert sparkle.judge(evidence()).score == pytest.approx(0.7)


def test_empty_window_after_clamping_is_a_safe_non_alarm():
    sparkle, _ = impl([0.9, 0.9, 0.9], window=(2, 1))
    result = sparkle.judge(evidence())

    assert result.alarm is False
    assert result.score == 0.0
    assert "empty window" in result.reason


def test_no_frames_is_an_empty_non_alarm_window():
    sparkle, calls = impl([])
    result = sparkle.judge(Evidence(frames=[], audio_wav=WAV, meta={}))

    assert calls == [[]]
    assert result.alarm is False
    assert result.score == 0.0
    assert "empty window" in result.reason


def test_from_checkpoint_wires_the_lazy_impl(monkeypatch):
    import sprite.sparkle_torch as sparkle_torch

    seen = {}

    def fake_make_score_fn(path, *, threads=None):
        seen["path"] = path
        seen["threads"] = threads
        return lambda frames: [0.9 for _ in frames]

    monkeypatch.setattr(sparkle_torch, "make_score_fn", fake_make_score_fn)

    adapter = SwitchbotDetectorAdapter.from_checkpoint("model.pt", threads=2)
    result = adapter.judge(Evidence(frames=[b"f"] * 12, audio_wav=WAV))

    assert seen == {"path": "model.pt", "threads": 2}
    assert result.alarm is True
    assert result.score == pytest.approx(0.9)


def test_from_checkpoint_defers_model_load_until_warm_or_judge(monkeypatch):
    import sprite.sparkle_torch as sparkle_torch

    loads = []

    def fake_make_score_fn(path, *, threads=None):
        loads.append(path)
        return lambda frames: [0.9 for _ in frames]

    monkeypatch.setattr(sparkle_torch, "make_score_fn", fake_make_score_fn)

    adapter = SwitchbotDetectorAdapter.from_checkpoint("model.pt")
    assert loads == []  # cold boot can listen before torch is imported

    adapter.warm()
    adapter.warm()
    adapter.judge(Evidence(frames=[b"f"] * 12, audio_wav=WAV))
    assert loads == ["model.pt"]  # loaded exactly once


def test_warm_without_checkpoint_is_a_no_op():
    SwitchbotDetectorAdapter().warm()
