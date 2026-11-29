"""Button sequences: the rows of a target's buttons.csv (session/target.py has the format) and
`play`, which sends them to the controller.
"""

from __future__ import annotations

import csv
import os
import time
from collections.abc import Callable
from dataclasses import dataclass

from switchbot.control.controller import SwitchController

COLUMNS = ["action", "input", "x", "y", "hold", "wait"]


@dataclass(frozen=True)
class Step:
    """One row of buttons.csv."""

    action: str  # "tap" | "dpad" | "stick" | "sleep"
    input: str = ""
    x: float = 0.0
    y: float = 0.0
    hold: float = 0.1
    wait: float = 0.1


def load_steps(path: str | os.PathLike) -> tuple[Step, ...]:
    """The rows of a buttons.csv (module docstring). ValueError names the file and line."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path}: the header must be {','.join(COLUMNS)}")
        steps = []
        for row in reader:
            if not row["action"].strip() or row["action"].lstrip().startswith("#"):
                continue
            try:
                steps.append(_step({k: (v or "").strip() for k, v in row.items()}))
            except ValueError as e:
                raise ValueError(f"{path} line {reader.line_num}: {e}") from None
    if not steps:
        raise ValueError(f"{path}: no inputs")
    return tuple(steps)


def _step(row: dict[str, str]) -> Step:
    """Turn one stripped CSV row into a Step; ValueError says what is wrong with it."""
    action, name = row["action"], row["input"]

    def num(key: str, default: float) -> float:
        """The row's non-negative float for `key`, or `default` when the cell is empty."""
        v = float(row[key]) if row[key] else default
        if v < 0:
            raise ValueError(f"{key} must be 0 or more, got {v}")
        return v

    if action == "tap" and name in SwitchController.BTN:
        return Step(action, name, hold=num("hold", 0.1), wait=num("wait", 0.1))
    if action == "dpad" and name in SwitchController.HAT and name != "CENTER":
        return Step(action, name, hold=num("hold", 0.1), wait=num("wait", 0.1))
    if action == "stick" and name in ("L", "R"):
        if not row["x"] or not row["y"]:
            raise ValueError("a stick needs x and y")
        x, y = float(row["x"]), float(row["y"])
        if not (-1 <= x <= 1 and -1 <= y <= 1):
            raise ValueError(f"stick x and y must be in [-1, 1], got {x}, {y}")
        return Step(action, name, x, y, hold=num("hold", 0.5), wait=num("wait", 0.0))
    if action == "sleep" and not name:
        if not row["wait"]:
            raise ValueError("a sleep needs a wait")
        return Step(action, wait=num("wait", 0.0))
    raise ValueError(f"unknown action {action!r} with input {name!r}")


def play(
    c: SwitchController, steps: tuple[Step, ...], sleep: Callable[[float], None] | None = None
) -> None:
    """Send the steps to the controller, in order. sleep None: time.sleep at call time."""
    sleep = sleep or time.sleep
    for s in steps:
        if s.action == "tap":
            c.tap(s.input, hold=s.hold, wait=s.wait)
        elif s.action == "dpad":
            c.dpad(s.input, hold=s.hold, wait=s.wait)
        elif s.action == "stick":
            c.stick(s.input, s.x, s.y, hold=s.hold)
            if s.wait:
                sleep(s.wait)
        else:
            sleep(s.wait)
