"""Edge relay: drive controller resets and upload encounters safely.

The relay is deliberately conservative.  A new reset is only issued after the
previous encounter has been answered with ``"continue"``.  Anything unexpected
(network error, timeout, non-200 response, malformed reply, unknown verdict)
puts the relay into ``"hold"`` and it keeps asking about the *same* encounter
until the Sprite gives a definitive answer.
"""

from __future__ import annotations

import json
import time
from typing import Protocol, runtime_checkable
import urllib.error
import urllib.request

from shared.bundle import Bundle, encode, sign

__all__ = ["Controller", "Recorder", "Uploader", "HttpUploader", "Relay"]

# Cap on the amount of work spent on a single encounter when ``max_iterations``
# is supplied.  Without this, a permanently unreachable Sprite would make a
# bounded test (or a shutdown attempt) wait forever.
_MAX_WORK_PER_ENCOUNTER = 1000

_VALID_VERDICTS = frozenset({"continue", "hold", "catch"})


@runtime_checkable
class Controller(Protocol):
    """Hardware/controller abstraction used by the relay."""

    def soft_reset(self) -> None:  # pragma: no cover - protocol definition
        ...


@runtime_checkable
class Recorder(Protocol):
    """Produces one evidence bundle for a sequence number."""

    def record(self, seq: int) -> Bundle:  # pragma: no cover - protocol definition
        ...


@runtime_checkable
class Uploader(Protocol):
    """Minimal transport for signed relay requests.

    ``post`` must raise on network failures.  HTTP status errors are returned
    as a normal ``(status, body)`` tuple so the relay can treat them as holds.
    """

    def post(
        self, path: str, body: bytes, headers: dict[str, str]
    ) -> tuple[int, dict]:  # pragma: no cover - protocol definition
        ...


class HttpUploader:
    """Small stdlib ``urllib`` client used by the real edge process."""

    def __init__(self, base_url: str, timeout: float = 30.0):
        self.base_url = str(base_url).rstrip("/")
        self.timeout = timeout

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{str(path).lstrip('/')}"

    def post(self, path: str, body: bytes, headers: dict[str, str]) -> tuple[int, dict]:
        headers = dict(headers or {})
        headers.setdefault("Content-Type", "application/octet-stream")
        request = urllib.request.Request(
            self._url(path),
            data=body,
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                status = int(response.getcode())
                raw = response.read()
        except urllib.error.HTTPError as exc:
            # An HTTP error is an answer from the server, not a network
            # failure.  The relay decides that non-200 means "hold".
            status = int(exc.code)
            raw = exc.read()

        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
        except (TypeError, ValueError, UnicodeDecodeError):
            # Malformed JSON is left as an empty mapping; the relay sees that
            # there is no verdict and holds/retries.
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {}
        return status, parsed


class Relay:
    """Reset/record/upload loop protected by the previous verdict."""

    def __init__(
        self,
        controller: Controller,
        recorder: Recorder,
        uploader: Uploader,
        secret: bytes,
        *,
        poll_interval: float = 5.0,
        sleep=time.sleep,
        max_hold_s: float | None = None,
    ):
        self.controller = controller
        self.recorder = recorder
        self.uploader = uploader
        self.secret = secret
        self.poll_interval = poll_interval
        self.sleep = sleep
        self.max_hold_s = max_hold_s
        self._seq = 0

    # ------------------------------------------------------------------
    # Protocol helpers
    # ------------------------------------------------------------------
    def _post(self, path: str, body: bytes) -> tuple[int, dict]:
        headers = sign(body, self.secret)
        return self.uploader.post(path, body, headers)

    @staticmethod
    def _reply_verdict(status: int, reply: object) -> str | None:
        """Return one of the explicit protocol verdicts, else ``None``.

        Only a 200 response containing a dict with a string ``verdict`` of
        exactly ``"continue"``, ``"hold"`` or ``"catch"`` is usable.  In
        particular an unknown verdict string is *not* silently treated as a
        hold: callers must retry the request instead of changing protocol
        phases based on something they do not understand.
        """
        if status != 200 or not isinstance(reply, dict):
            return None
        if "verdict" not in reply:
            return None
        verdict = reply.get("verdict")
        if not isinstance(verdict, str):
            return None
        if verdict not in _VALID_VERDICTS:
            return None
        return verdict

    def _prepare_encounter(self) -> bytes:
        """Soft-reset and produce the serialized bundle for one encounter."""
        self.controller.soft_reset()
        seq = self._seq
        bundle = self.recorder.record(seq)
        body = encode(bundle)
        self._seq += 1
        return body

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run_once(self) -> str:
        """Run exactly one reset/record/upload attempt and return its verdict.

        Any failure is reported as ``"hold"`` rather than a reset or an
        exception.  A caller that wants retries should use :meth:`run`.
        """
        try:
            body = self._prepare_encounter()
        except Exception:
            return "hold"

        try:
            status, reply = self._post("/encounter", body)
        except Exception:
            return "hold"

        return self._reply_verdict(status, reply) or "hold"

    def run(self, max_iterations: int | None = None) -> str:
        """Run encounters until ``"catch"`` or the iteration budget is spent.

        ``max_iterations`` limits the number of encounters that may be started.
        An encounter that is held, or whose upload fails, is retried without
        consuming another encounter slot.  When no budget is supplied the relay
        retries indefinitely, as required by the safety contract.
        """
        encounters = 0
        work = 0
        max_work = (
            None
            if max_iterations is None
            else max(_MAX_WORK_PER_ENCOUNTER, int(max_iterations) * _MAX_WORK_PER_ENCOUNTER)
        )

        last_verdict = "continue"
        pending_body: bytes | None = None
        pending_hold = False
        reset_done = False
        in_hold = False
        hold_started = 0.0
        held_slept = 0.0

        def start_hold() -> None:
            nonlocal in_hold, hold_started, held_slept
            if not in_hold:
                in_hold = True
                hold_started = time.monotonic()
                held_slept = 0.0

        def clear_hold() -> None:
            nonlocal in_hold, hold_started, held_slept
            in_hold = False
            hold_started = 0.0
            held_slept = 0.0

        def do_sleep() -> None:
            nonlocal held_slept
            delay = float(self.poll_interval or 0.0)
            if in_hold:
                held_slept += max(delay, 0.0)
            self.sleep(delay)

        while True:
            # A new encounter is only allowed after the previous one resolved.
            if pending_body is None and not reset_done:
                if max_iterations is not None and encounters >= int(max_iterations):
                    return last_verdict

            if max_work is not None and work >= max_work:
                return "hold" if (pending_body is not None or reset_done or in_hold) else last_verdict
            work += 1

            if in_hold and self.max_hold_s is not None:
                elapsed = max(time.monotonic() - hold_started, held_slept)
                if elapsed >= float(self.max_hold_s):
                    return "hold"

            # 1. Start a new encounter if the previous one was cleared.
            if pending_body is None and not reset_done:
                try:
                    self.controller.soft_reset()
                except Exception:
                    last_verdict = "hold"
                    start_hold()
                    do_sleep()
                    continue
                reset_done = True
                encounters += 1

            # 2. Record the encounter (retried without another soft reset).
            if pending_body is None:
                try:
                    seq = self._seq
                    bundle = self.recorder.record(seq)
                    pending_body = encode(bundle)
                    self._seq += 1
                    reset_done = False
                    pending_hold = False
                except Exception:
                    last_verdict = "hold"
                    start_hold()
                    do_sleep()
                    continue

            # 3. Submit the bundle, or poll an already-held encounter.
            if not pending_hold:
                try:
                    status, reply = self._post("/encounter", pending_body)
                except Exception:
                    last_verdict = "hold"
                    start_hold()
                    do_sleep()
                    continue

                verdict = self._reply_verdict(status, reply)
                if verdict is None:
                    # Timeout/non-200/unparseable/unknown: the same bundle is
                    # re-sent (fresh signature, same body), never a reset.
                    last_verdict = "hold"
                    start_hold()
                    do_sleep()
                    continue

                if verdict == "continue":
                    last_verdict = "continue"
                    pending_body = None
                    pending_hold = False
                    clear_hold()
                    continue
                if verdict == "catch":
                    return "catch"

                # Explicit, well-formed hold: switch to polling /status and
                # never reset until it resolves.
                last_verdict = "hold"
                pending_hold = True
                start_hold()
                continue

            # Poll status for the held encounter.  The full bundle is not
            # needed; any signed body is accepted by the app.
            do_sleep()
            if in_hold and self.max_hold_s is not None:
                elapsed = max(time.monotonic() - hold_started, held_slept)
                if elapsed >= float(self.max_hold_s):
                    return "hold"

            try:
                status, reply = self._post("/status", b"")
            except Exception:
                # A failed status poll is not trustworthy: fall back to
                # re-sending the same bundle to /encounter (never a reset).
                last_verdict = "hold"
                start_hold()
                do_sleep()
                pending_hold = False
                continue

            verdict = self._reply_verdict(status, reply)
            if verdict is None:
                # Non-200/unparseable/unknown status replies are just as
                # untrustworthy: re-send the same bundle after the poll delay.
                last_verdict = "hold"
                do_sleep()
                pending_hold = False
                continue

            if verdict == "continue":
                last_verdict = "continue"
                pending_body = None
                pending_hold = False
                clear_hold()
                continue
            if verdict == "catch":
                return "catch"

            # Still held; keep polling.
            last_verdict = "hold"
