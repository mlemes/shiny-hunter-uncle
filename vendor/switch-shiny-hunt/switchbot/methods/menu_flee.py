"""Flee a wild battle by reading its menu (detectors/menu_cue does the reading).

flee.csv plays blind timings: B out of the text boxes, a settle wait, DOWN x3 and A. A text
box that is still up, a menu that opened late, or a cursor that started elsewhere makes those
timings press the wrong entry (the Items page got stuck). Here every step is checked on the
screen instead: tap B until the dialogue box (text_box cue) is gone, wait for the battle menu
(battle_started), step DOWN until Run is highlighted (run_selected), and only then press A.
A wild-battle run can fail by chance: the game then returns to the menu with Battle
highlighted, or shows a "Can't escape!" dialogue box, so the sequence is retried up to `runs`
times; a retry whose battle menu never reappears and whose text box is gone means the battle
ended and A did work. When the menu never appears on the first
attempt, Run is never selected, or no attempt ends the battle, no A is pressed on that attempt
and the caller pauses the hunt.

The profile is the game's JSON (games/<game>.json, load_profile) and is passed in; nothing
here knows a game. `grab()` returns the current BGR frame or None. All timing is injectable.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from switchbot.control.controller import SwitchController
from switchbot.detectors.menu_cue import battle_started, run_selected, text_box_open

POLL_S = 0.5  # seconds between two frames read from the screen
B_HOLD, B_WAIT = 0.15, 0.5  # one tap that clears a text box
DOWN_HOLD, DOWN_WAIT = 0.2, 0.6  # one cursor step in the battle menu
DOWN_SETTLE_S = 1.2  # the screen shows a press about a second late: wait before reading
A_HOLD, A_WAIT = 0.15, 0.5  # the Run choice
CLEAR_TAPS = 3  # fixed B taps for a profile with no text_box cue
CLEAR_TAPS_MAX = 6  # B taps before the menu is read even if a text box seems to stay up
ENDED_READS = 2  # consecutive frames without the menu and the text box that mean it is over


def _await(
    grab: Callable[[], np.ndarray | None],
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    seconds: float,
    test: Callable[[np.ndarray], bool],
    need: int = 1,
) -> np.ndarray | None:
    """Read a frame every POLL_S until test holds `need` times in a row (that frame) or
    `seconds` pass (None). A missing frame breaks the run of reads."""
    t0, hits, frame = clock(), 0, None
    while True:
        frame = grab()
        hits = hits + 1 if frame is not None and test(frame) else 0
        if hits >= need:
            return frame
        if clock() - t0 >= seconds:
            return None
        sleep(POLL_S)


def _clear_text(
    c: SwitchController,
    grab: Callable[[], np.ndarray | None],
    profile: Mapping[str, Any],
) -> int:
    """Tap B until the dialogue box is gone (CLEAR_TAPS_MAX taps at most) and return the tap
    count. A profile without a text_box cue keeps the old fixed CLEAR_TAPS taps. B does nothing
    in the menu, so one tap on an already closed box is harmless; a missing frame keeps tapping."""
    if "text_box" not in profile:
        for _ in range(CLEAR_TAPS):
            c.tap("B", B_HOLD, B_WAIT)
        return CLEAR_TAPS
    for taps in range(1, CLEAR_TAPS_MAX + 1):
        c.tap("B", B_HOLD, B_WAIT)
        frame = grab()
        if frame is not None and not text_box_open(frame, profile):
            return taps
    return CLEAR_TAPS_MAX


def flee_by_cue(
    c: SwitchController,
    grab: Callable[[], np.ndarray | None],
    profile: Mapping[str, Any],
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = print,
    max_downs: int = 6,
    settle_s: float = 15.0,
    gone_s: float = 10.0,
    runs: int = 3,
) -> bool:
    """Clear the text, wait for the battle menu, step to Run, press A and wait for the battle
    to end; True when it ended. The menu comes back with Battle highlighted when a run fails,
    and a failed run shows a "Can't escape!" dialogue box, so the battle counts as over only
    when both the menu and the text box stay away (a text box keeps the retry going and its
    B taps clear it). The sequence is retried up to `runs` times; a retry whose menu never
    reappears counts as an ended battle. False never pressed A on any attempt: the hunt must
    pause."""
    for run in range(1, runs + 1):
        if run > 1:
            log(f"flee: run {run - 1} failed, retrying")
        taps = _clear_text(c, grab, profile)
        log(f"flee: text cleared after {taps} B taps")
        frame = _await(grab, clock, sleep, settle_s, lambda f: battle_started(f, profile))
        if frame is None:
            if run > 1:  # no menu after a retry's clear taps: the battle is already over
                log(f"flee: no battle menu after run {run - 1}")
                return True
            log("flee: no battle menu")
            return False
        for _ in range(max_downs):
            if run_selected(frame, profile):
                break
            c.dpad("DOWN", DOWN_HOLD, DOWN_WAIT)
            sleep(DOWN_SETTLE_S)  # reading at once shows the old cursor and overshoots Run
            frame = grab()
        if frame is None or not run_selected(frame, profile):
            log(f"flee: Run not selected after {max_downs} downs")
            return False
        if _await(grab, clock, sleep, 4 * POLL_S, lambda f: run_selected(f, profile), 2) is None:
            log("flee: Run not confirmed")
            return False  # never A on an unconfirmed Run
        c.tap("A", A_HOLD, A_WAIT)
        ended = _await(
            grab,
            clock,
            sleep,
            gone_s,
            lambda f: not battle_started(f, profile) and not text_box_open(f, profile),
            ENDED_READS,
        )
        if ended is not None:
            return True
    log(f"flee: the battle did not end after {runs} runs")
    return False
