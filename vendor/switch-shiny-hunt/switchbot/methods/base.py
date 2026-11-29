"""What makes one hunt method differ from another, as data.

A `Method` names how an attempt is played and recorded and what scores it. The generic code
reads its fields and never tests a method's name: session/setup_target.py (window, label)
and hunt.py (sound template). Imports nothing from switchbot.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Method:
    name: str
    label: str  # its choice in the setup's "Hunt method" question
    # (t, offset) of the histogram window a new target scores: t frames at cue + offset.
    # None: no histogram, no calibration, no warm-ups; SparkleNet and the sound decide.
    window: tuple[int, int] | None = None
    sound_kind: str | None = "battle"  # its shiny-sound template (detectors/sound); None: none
    reset: bool = True  # control/soft_reset.reset before every attempt but a session's first
    walk: bool = False  # the attempt walks (buttons.csv, looped) until a battle starts
    flee: bool = False  # targets/<id>/flee.csv is played after an attempt that is not shiny
    record_s: float | None = None  # seconds per recorded chunk, for a method without window

    @property
    def histogram(self) -> bool:
        """Whether the method is scored by the histogram (and so has a calibration)."""
        return self.window is not None
