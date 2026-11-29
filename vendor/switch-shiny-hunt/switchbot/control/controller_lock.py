"""One process at a time drives the Pico: an exclusive flock on data/processed/controller.lock.

SwitchController takes it when it opens and drops it in close(); the hunt, the target setup, the
calibration, and the dashboard's manual presses all go through it. The kernel frees the lock
when its holder dies, so a crash never leaves it stuck.
"""

from __future__ import annotations

import fcntl
import os
import time
from pathlib import Path

from switchbot.core.paths import PROCESSED_DIR

PATH = PROCESSED_DIR / "controller.lock"
RETRY_S = 0.1


class ControllerBusy(OSError):
    """Another process holds the controller."""


def acquire(path: Path | None = None, timeout: float = 5.0) -> int:
    """The lock's file descriptor; ControllerBusy if it stays held for `timeout` seconds
    (0: try once). Pass the descriptor to release()."""
    path = path or PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    end = time.monotonic() + timeout
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.monotonic() >= end:
                os.close(fd)
                raise ControllerBusy(f"another process is using the controller ({path})") from None
            time.sleep(RETRY_S)


def release(fd: int) -> None:
    """Drop the lock by closing its descriptor; closing twice is the caller's error."""
    os.close(fd)  # closing the descriptor drops the flock


def free(path: Path | None = None) -> bool:
    """True if nobody holds the lock right now (it is not kept)."""
    try:
        release(acquire(path, 0))
    except ControllerBusy:
        return False
    return True
