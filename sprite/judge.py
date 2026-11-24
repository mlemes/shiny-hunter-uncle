"""Encounter judging: the detector seam for the Sprite agent.

The production detector (Switchbot/SparkleNet) is deliberately kept behind an
adapter so this module imports without any external machine-learning package.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol, runtime_checkable

__all__ = [
    "Evidence",
    "Verdict",
    "Detector",
    "FakeDetector",
    "SwitchbotDetectorAdapter",
]


@dataclass
class Evidence:
    frames: list[bytes]
    audio_wav: bytes
    meta: dict = field(default_factory=dict)


@dataclass
class Verdict:
    alarm: bool
    score: float
    reason: str


@runtime_checkable
class Detector(Protocol):
    def judge(self, evidence: Evidence) -> Verdict:  # pragma: no cover - protocol
        ...


class FakeDetector:
    """Deterministic detector used by the replay rig and tests."""

    def __init__(self, alarm_when: Callable[[Evidence], bool] | None = None):
        self.alarm_when = alarm_when

    def judge(self, evidence: Evidence) -> Verdict:
        if self.alarm_when is not None:
            alarm = bool(self.alarm_when(evidence))
        else:
            alarm = evidence.meta.get("synthetic_shiny") is True
        score = 1.0 if alarm else 0.0
        reason = "synthetic shiny clip" if alarm else "no shiny detected"
        return Verdict(alarm=alarm, score=score, reason=reason)


class SwitchbotDetectorAdapter:
    """Production adapter around the existing Switchbot detector.

    The real detector has heavy dependencies, so it is injected at runtime.
    Constructing this class never imports or initialises those dependencies.
    """

    def __init__(self, impl: Detector | None = None):
        self.impl = impl

    @classmethod
    def from_checkpoint(
        cls,
        model_path,
        *,
        window=None,
        tau: float = 0.5,
        r: int = 12,
        tau_relaxed: float = 0.14,
        r_relaxed: int = 12,
        threads: int | None = None,
    ) -> "SwitchbotDetectorAdapter":
        """Build an adapter backed by a SparkleNet checkpoint.

        Imports the torch-backed detector lazily so this module stays free of
        numpy/torch at import time.
        """

        from sprite.sparkle import SparkleImpl
        from sprite.sparkle_torch import make_score_fn

        score_fn = make_score_fn(model_path, threads=threads)
        impl = SparkleImpl(
            score_fn,
            tau=tau,
            r=r,
            tau_relaxed=tau_relaxed,
            r_relaxed=r_relaxed,
            window=window,
        )
        return cls(impl=impl)

    def judge(self, evidence: Evidence) -> Verdict:
        if self.impl is None:
            raise NotImplementedError(
                "SwitchbotDetectorAdapter is not configured: pass an "
                "implementation with a judge(evidence) method via impl=..."
            )

        judge = getattr(self.impl, "judge", None)
        if callable(judge):
            return judge(evidence)
        if callable(self.impl):
            return self.impl(evidence)
        raise NotImplementedError(
            "SwitchbotDetectorAdapter impl must be callable or expose "
            "a judge(evidence) method"
        )
