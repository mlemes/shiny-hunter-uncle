"""The press log: the last KEEP presses made through a SwitchController, in a JSON file.

data/processed/press_log.json is a list, oldest first. Each entry has the vocabulary of a
targets/<id>/buttons.csv row, so a log can become a button sequence:
  t          epoch seconds when the press started
  action     "tap", "dpad", or "stick"
  input      a SwitchController.BTN name, a HAT direction, or the stick "L" / "R"
  x, y       the stick position in [-1, 1] (null for tap and dpad)
  hold, wait seconds held and waited after (wait is null for stick, which has none)
  source     "hunt", "setup", "calibration", or "manual"
Only one process presses at a time (controller_lock.py), so read-modify-write is safe. The
write is atomic (os.replace); a failed write is logged and never raises.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path

from switchbot.core.paths import PROCESSED_DIR

PATH = PROCESSED_DIR / "press_log.json"
KEEP = 100


def read(path: Path | None = None) -> list[dict]:
    """The logged entries, oldest first; [] when the file is missing, unreadable, or not a
    JSON list. `path` None reads PATH."""
    try:
        data = json.loads((path or PATH).read_text())
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def record(
    source: str, action: str, name: str, hold: float, wait: float | None = None,
    x: float | None = None, y: float | None = None, path: Path | None = None,
    log: Callable[[str], None] = print, now: Callable[[], float] = time.time,
) -> None:  # fmt: skip
    """Append one press entry (module docstring vocabulary) and keep the last KEEP; an OSError
    is reported through `log` and never raised. `now` supplies the timestamp."""
    path = path or PATH
    entry = {"t": round(now(), 3), "action": action, "input": name, "x": x, "y": y,
             "hold": hold, "wait": wait, "source": source}  # fmt: skip
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps((read(path) + [entry])[-KEEP:]))
        os.replace(tmp, path)
    except OSError as e:
        log(f"press log not written: {e}")
