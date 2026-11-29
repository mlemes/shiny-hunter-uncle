"""Public, rate-limited replay demo for hackathon judges.

The demo deliberately does not touch the live hunt: it only reads counters for
the uncle's commentary and stores its own last-run timestamp under a
demo-specific state key.  All Slack work goes through the same injected client
as the real hunt, so no HMAC secret or live alarm state is needed.
"""

from __future__ import annotations

import math
import threading
import time

from sprite.judge import Evidence
from sprite.hunt import SECONDS_PER_ENCOUNTER
from sprite.uncle import Stats

__all__ = ["Demo"]

# Keep this key separate from the hunt's state/alert/held keys.
_LAST_RUN_KEY = "demo_last_run"
_FALLBACK_LINE = "Shiny odds are cruel, kid."
_TAG = "DEMO (a visitor replayed a recorded shiny Arceus clip; not the live hunt):"


def _value(obj, name: str, default=None):
    """Read a field from either a small object or a mapping test double."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class Demo:
    """Replay ``frames`` through the real judge/confirm/Slack stack."""

    def __init__(
        self,
        detector,
        confirmer,
        uncle,
        slack,
        store,
        frames,
        *,
        min_interval_s=600,
        clock=time.time,
        image=None,
    ):
        self.detector = detector
        self.confirmer = confirmer
        self.uncle = uncle
        self.slack = slack
        self.store = store
        self.frames = list(frames)
        # Picture for Slack: a chosen high-resolution still if given, else the
        # last clip frame (frame 0 is the dark battle transition).
        self.image = image if image else (self.frames[-1] if self.frames else None)
        self.min_interval_s = max(0.0, float(min_interval_s))
        self.clock = clock
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Rate limiting
    # ------------------------------------------------------------------
    def _last_run(self) -> float | None:
        try:
            value = self.store.get_state(_LAST_RUN_KEY, None)
        except Exception:
            return None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None

    def _remember_run(self, now: float) -> None:
        try:
            self.store.set_state(_LAST_RUN_KEY, float(now))
        except Exception:
            # Rate limiting is best effort if the store is temporarily down;
            # it must never stop the demo itself from running.
            pass

    # ------------------------------------------------------------------
    # Commentary
    # ------------------------------------------------------------------
    def _stats(self, now: float) -> Stats:
        resets = 0
        elapsed = 0.0
        alarms = 1

        count = getattr(self.store, "count", None)
        if callable(count):
            try:
                resets = int(count())
            except Exception:
                pass

        elapsed = resets * SECONDS_PER_ENCOUNTER

        alarm_count = getattr(self.store, "alarms", None)
        if callable(alarm_count):
            try:
                alarms = max(1, int(alarm_count()))
            except Exception:
                pass

        return Stats(resets=resets, elapsed_s=elapsed, alarms=alarms, odds=4096)

    def _uncle_line(self, now: float) -> str:
        stats = self._stats(now)
        try:
            return str(self.uncle.commentary(stats, caught=False))
        except TypeError:
            try:
                # Tolerate a minimal fake that only accepts stats.
                return str(self.uncle.commentary(stats))
            except Exception:
                return _FALLBACK_LINE
        except Exception:
            return _FALLBACK_LINE

    # ------------------------------------------------------------------
    # Slack best effort
    # ------------------------------------------------------------------
    def _post(self, text: str) -> bool:
        try:
            self.slack.post(text)
        except Exception:
            return False
        return True

    def _upload_first_frame(self, line: str) -> None:
        if not self.image:
            return
        try:
            self.slack.upload(
                "demo-shiny-arceus.jpg",
                self.image,
                f"{line} Replayed demo frame.",
            )
        except Exception:
            # A failed attachment must never hide the demo verdict.
            pass

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(self) -> tuple[int, dict]:
        """Run the demo once, or return a 429 while rate limited."""
        with self._lock:
            now = float(self.clock())
            last = self._last_run()
            if last is not None:
                remaining = self.min_interval_s - (now - last)
                if remaining > 0:
                    retry_after = max(1, int(math.ceil(remaining)))
                    return 429, {
                        "error": "rate limited",
                        "retry_after_s": retry_after,
                    }
            self._remember_run(now)

            evidence = Evidence(frames=self.frames, audio_wav=b"")
            verdict = self.detector.judge(evidence)
            alarm = bool(_value(verdict, "alarm", False))
            score = float(_value(verdict, "score", 0.0) or 0.0)

            confirmed = False
            if alarm:
                confirmation = self.confirmer.confirm(self.frames)
                confirmed = bool(_value(confirmation, "shiny", False))

            if not confirmed:
                text = f"{_TAG} no shiny was confirmed."
                return 200, {
                    "demo": True,
                    "alarm": alarm,
                    "score": score,
                    "confirmed": False,
                    "uncle_line": "",
                    "slack_posted": self._post(text),
                }

            line = self._uncle_line(now)
            text = f"{_TAG} Shiny confirmed! {line}"
            posted = self._post(text)
            self._upload_first_frame(line)
            return 200, {
                "demo": True,
                "alarm": alarm,
                "score": score,
                "confirmed": True,
                "uncle_line": line,
                "slack_posted": posted,
            }
