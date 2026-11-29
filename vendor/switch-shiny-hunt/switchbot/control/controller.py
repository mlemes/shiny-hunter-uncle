import os
import time

import serial

from switchbot.control import button_log, controller_lock

# The CH343 USB-serial adapter wired to the Pico (docs/HARDWARE.md). Resolved by id, never by
# /dev/ttyACMn: the number moves across replugs and ttyACM0 is the Pico's own console.
# Shiny Hunter Uncle: SWITCH_SERIAL_PORT overrides it for other adapters.
DEFAULT_PORT = os.environ.get(
    "SWITCH_SERIAL_PORT", "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B90014679-if00"
)


class SwitchController:
    BTN = {
        "Y": 0x0001,
        "B": 0x0002,
        "A": 0x0004,
        "X": 0x0008,
        "L": 0x0010,
        "R": 0x0020,
        "ZL": 0x0040,
        "ZR": 0x0080,
        "MINUS": 0x0100,
        "PLUS": 0x0200,
        "LSTICK": 0x0400,
        "RSTICK": 0x0800,
        "HOME": 0x1000,
        "CAPTURE": 0x2000,
    }
    HAT = {
        "UP": 0,
        "UP_RIGHT": 1,
        "RIGHT": 2,
        "DOWN_RIGHT": 3,
        "DOWN": 4,
        "DOWN_LEFT": 5,
        "LEFT": 6,
        "UP_LEFT": 7,
        "CENTER": 8,
    }

    def __init__(
        self, device: str = DEFAULT_PORT, *, lock_path=None, lock_timeout: float = 5.0,
        log_path=None, source: str = "hunt",
    ):  # fmt: skip
        """Takes the exclusive controller lock (controller_lock.py; ControllerBusy after
        lock_timeout seconds) until close(). Presses go to the press log (button_log.py)
        under `source`: "hunt", "setup", "calibration", or "manual"."""
        self.source, self.log_path = source, log_path
        self._lock: int | None = controller_lock.acquire(lock_path, lock_timeout)
        try:
            # write_timeout: a stalled port raises SerialTimeoutException (an OSError) instead
            # of blocking forever; hunt.py counts it as a failed attempt.
            self.dev = serial.Serial(device, 115200, write_timeout=2.0)
            self.buttons = 0
            self.hat = self.HAT["CENTER"]
            self.lx = self.ly = self.rx = self.ry = 0x80
            self._send()
        except BaseException:
            self._unlock()
            raise

    def _send(self):
        """Write the current button, hat, and stick state to the Pico as one 8-byte report."""
        report = bytes(
            [
                self.buttons & 0xFF,
                (self.buttons >> 8) & 0xFF,
                self.hat,
                self.lx,
                self.ly,
                self.rx,
                self.ry,
                0x00,
            ]
        )
        self.dev.write(b"\xaa\x55" + report)

    def neutral(self):
        """Release everything: no buttons, centered hat and sticks, then send the report."""
        self.buttons = 0
        self.hat = self.HAT["CENTER"]
        self.lx = self.ly = self.rx = self.ry = 0x80
        self._send()

    def _unlock(self):
        """Release the controller lock once, then forget its descriptor."""
        if self._lock is not None:
            controller_lock.release(self._lock)
            self._lock = None

    def _note(self, action, name, hold, wait=None, x=None, y=None):
        """Record the press in the press log under this controller's source and log_path."""
        button_log.record(self.source, action, name, hold, wait, x, y, self.log_path)

    def tap(self, name, hold=0.1, wait=0.1):
        """Press and release one button."""
        self._note("tap", name, hold, wait)
        self.buttons |= self.BTN[name]
        self._send()
        time.sleep(hold)
        self.buttons &= ~self.BTN[name]
        self._send()
        time.sleep(wait)

    def dpad(self, direction, hold=0.1, wait=0.1):
        """Hold a hat direction for `hold` seconds, center it, then wait `wait` seconds."""
        self._note("dpad", direction, hold, wait)
        self.hat = self.HAT[direction]
        self._send()
        time.sleep(hold)
        self.hat = self.HAT["CENTER"]
        self._send()
        time.sleep(wait)

    def stick(self, which, x, y, hold=0.5):
        """which: 'L' or 'R'. x,y in [-1.0, 1.0]. y=-1.0 is up."""
        self._note("stick", which, hold, None, x, y)
        vx = max(0, min(255, int(round(128 + 127 * x))))
        vy = max(0, min(255, int(round(128 + 127 * y))))
        if which == "L":
            self.lx, self.ly = vx, vy
        else:
            self.rx, self.ry = vx, vy
        self._send()
        time.sleep(hold)
        if which == "L":
            self.lx = self.ly = 0x80
        else:
            self.rx = self.ry = 0x80
        self._send()

    def close(self):
        """Send a neutral report, close the serial port, and release the controller lock."""
        try:
            self.neutral()
        finally:
            try:
                self.dev.close()
            finally:
                self._unlock()
