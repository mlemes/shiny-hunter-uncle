"""Pure-stdlib SparkleNet decision logic.

This module deliberately has no third-party dependencies.  The expensive part
of the detector -- decoding frames and running the network -- is injected as a
``score_fn`` by :mod:`sprite.sparkle_torch`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Callable

from sprite.judge import Evidence, Verdict

__all__ = ["longest_run", "SparkleImpl"]


def longest_run(probs: Sequence[float], tau: float) -> int:
    """Return the longest run of consecutive probabilities >= ``tau``."""

    best = 0
    current = 0
    for value in probs:
        if value >= tau:
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return best


class SparkleImpl:
    """Judge a clip from a per-frame sparkle probability function."""

    def __init__(
        self,
        score_fn: Callable[[list[bytes]], Sequence[float]],
        *,
        tau: float = 0.5,
        r: int = 12,
        tau_relaxed: float = 0.14,
        r_relaxed: int = 12,
        window: tuple[int, int] | None = None,
    ):
        self.score_fn = score_fn
        self.tau = tau
        self.r = r
        self.tau_relaxed = tau_relaxed
        self.r_relaxed = r_relaxed
        self.window = window

    def judge(self, evidence: Evidence) -> Verdict:
        frames = evidence.frames
        probs = list(self.score_fn(frames))
        if len(probs) != len(frames):
            raise ValueError(
                "score_fn returned "
                f"{len(probs)} probabilities for {len(frames)} frames"
            )

        n = len(probs)
        if self.window is None:
            lo, hi = 0, n - 1
        else:
            lo, hi = self.window
            lo = max(lo, 0)
            hi = min(hi, n - 1)

        if n == 0 or lo > hi:
            return Verdict(
                alarm=False,
                score=0.0,
                reason="empty window after clamping",
            )

        win = probs[lo : hi + 1]
        peak = float(max(win)) if win else 0.0
        strict_run = longest_run(win, self.tau)
        relaxed_run = longest_run(win, self.tau_relaxed)
        strict = strict_run >= self.r
        alarm = strict or relaxed_run >= self.r_relaxed

        if strict:
            reason = f"sparkle strict run={strict_run} peak={peak:.2f}"
        elif alarm:
            reason = f"sparkle relaxed run={relaxed_run} peak={peak:.2f}"
        else:
            reason = f"no sparkle run={relaxed_run} peak={peak:.2f}"

        return Verdict(alarm=alarm, score=peak, reason=reason)
