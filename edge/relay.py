"""Edge relay: drive controller resets and upload encounters safely.

The relay is deliberately conservative.  A new reset is only issued after the
previous encounter has been answered with ``"continue"``.  Anything unexpected
(network error, timeout, non-200 response, malformed reply, unknown verdict)
puts the relay into ``"hold"`` and it keeps asking about the *same* encounter
until the Sprite gives a definitive answer.

The pending encounter is instance state: a timeout or ``"hold"`` in one
``run_once``/``run`` call is resumed by the next call instead of being silently
forgotten (which would allow an unsafe reset).  ``"catch"`` is sticky for the
lifetime of the relay as well.
"""

from __future__ import annotations

import json
import time
from typing import Protocol, runtime_checkable
import urllib.error
import urllib.request

from shared.bundle import Bundle, encode, sign

__all__ = ["Controller", "Recorder", "Uploader", "HttpUploader", "Relay", "format_log"]

# Cap on the amount of work spent on a single encounter when ``max_iterations``
# is supplied.  Without this, a permanently unreachable Sprite would make a
# bounded test (or a shutdown attempt) wait forever.
_MAX_WORK_PER_ENCOUNTER = 1000

_VALID_VERDICTS = frozenset({"continue", "hold", "catch"})


def format_log(who: str, message: str) -> str:
    """Format one edge log line with a local ``HH:MM:SS`` timestamp."""
    stamp = time.strftime("%H:%M:%S", time.localtime())
    return f"{stamp} {str(who):<6} {message}"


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
    """Reset/record/upload loop protected by the previous verdict.

    Safety-critical state lives on the instance, not in a single call's local
    variables:

    * ``_pending_body`` is the serialized bundle that has not yet been cleared
      by a ``"continue"`` verdict.  While it exists no reset may happen.
    * ``_pending_hold`` says the pending encounter was explicitly held, so the
      next step is to poll ``/status`` rather than re-post the bundle.
    * ``_reset_done`` remembers that a reset was already performed (or failed
      and was treated as done) for the current sequence, so it is never
      repeated for the same sequence.
    * ``_caught`` is sticky: once catch is seen, every later call returns
      ``"catch"`` without touching the controller.
    """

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
        log=print,
    ):
        self.controller = controller
        self.recorder = recorder
        self.uploader = uploader
        self.secret = secret
        self.poll_interval = poll_interval
        self.sleep = sleep
        self.max_hold_s = max_hold_s
        self.log = log

        self._seq = 0
        self._pending_body: bytes | None = None
        self._pending_hold = False
        self._reset_done = False
        self._caught = False
        self._last_verdict = "continue"
        self.last_detail: dict = {}
        self._hold_log_started: float | None = None

    # ------------------------------------------------------------------
    # Logging helpers (never affect relay safety decisions)
    # ------------------------------------------------------------------
    def _emit(self, who: str, message: str) -> None:
        line = format_log(who, message)
        try:
            self.log(line, flush=True)
        except TypeError:
            # Callbacks such as ``list.append`` accept only the line.
            self.log(line)

    def _log_error(self, context: str, exc: BaseException) -> None:
        self._emit("PC", f"error: {context}: {exc}")

    @staticmethod
    def _reply_detail(reply: object) -> dict:
        if not isinstance(reply, dict):
            return {}
        detail = reply.get("detail")
        return dict(detail) if isinstance(detail, dict) else {}

    def _log_sprite_reply(self, reply: object, verdict: str) -> None:
        detail = self._reply_detail(reply)
        self.last_detail = detail

        pieces = []
        judge_s = detail.get("judge_s")
        if isinstance(judge_s, (int, float)) and not isinstance(judge_s, bool):
            pieces.append(f"judge_s={float(judge_s):.3f}")
        else:
            pieces.append("judge_s=?")

        score = detail.get("score")
        pieces.append(f"SparkleNet score={score}")

        alarm = detail.get("alarm")
        if isinstance(alarm, bool):
            pieces.append(f"alarm={'yes' if alarm else 'no'}")
        else:
            pieces.append("alarm=?")

        confirmed = detail.get("confirmed")
        if confirmed is None:
            pieces.append("vision=not run")
        else:
            pieces.append(
                f"vision={'confirmed' if bool(confirmed) else 'rejected'}"
            )
            reason = detail.get("confirm_reason")
            if reason is not None:
                reason_text = " ".join(str(reason).splitlines())
                pieces.append(f"confirm_reason={reason_text}")

        pieces.append(f"verdict={verdict}")
        state = detail.get("state")
        if state is not None:
            pieces.append(f"state={state}")
        self._emit("SPRITE", "reply: " + " ".join(pieces))

    def _log_upload(self, body: bytes) -> None:
        size_mb = len(body) / 1_000_000.0
        self._emit("PC", f"uploading {size_mb:.1f} MB signed clip")

    def _log_hold_wait(self) -> None:
        if self._hold_log_started is None:
            self._hold_log_started = time.monotonic()
        elapsed = max(0.0, time.monotonic() - self._hold_log_started)
        self._emit(
            "PC",
            "waiting for a Slack reaction on the alert "
            f"(elapsed {elapsed:.1f} s)",
        )

    def _log_hold_end(self, verdict: str) -> None:
        if self._hold_log_started is None:
            self._hold_log_started = time.monotonic()
        elapsed = max(0.0, time.monotonic() - self._hold_log_started)
        self._emit("PC", f"wait ended: {verdict} after {elapsed:.1f} s")
        self._hold_log_started = None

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

    def _soft_reset_for_current_sequence(self) -> None:
        """Reset once per sequence; a failure is treated as a completed reset.

        If the controller raises we deliberately do *not* retry the reset for
        the same sequence: proceeding to record and upload is safer than
        risking a second, unexpected reset of the hardware.
        """
        if self._reset_done:
            return
        try:
            self.controller.soft_reset()
        except Exception as exc:
            # Treat the failed reset as done for this sequence.
            self._log_error("soft reset failed", exc)
        self._reset_done = True

    def _record_pending(self) -> None:
        """Record the current sequence and remember the encoded bundle."""
        seq = self._seq
        bundle = self.recorder.record(seq)
        self._pending_body = encode(bundle)
        self._pending_hold = False
        self._seq += 1
        # The reset (or its failure) belongs to the now-recorded sequence; the
        # next sequence needs a fresh one only after this one is cleared.
        self._reset_done = False

    def _apply_verdict(self, verdict: str) -> str:
        """Update the persisted encounter state for a trusted verdict."""
        was_held = self._pending_hold
        if verdict == "continue":
            self._last_verdict = "continue"
            self._pending_body = None
            self._pending_hold = False
            self._reset_done = False
            if was_held:
                self._log_hold_end("continue")
            return "continue"
        if verdict == "catch":
            self._last_verdict = "catch"
            self._caught = True
            self._pending_body = None
            self._pending_hold = False
            if was_held:
                self._log_hold_end("catch")
            return "catch"
        # Explicit, well-formed hold: keep the same bundle and poll /status.
        self._last_verdict = "hold"
        self._pending_hold = True
        if not was_held and self._hold_log_started is None:
            self._hold_log_started = time.monotonic()
        return "hold"

    def _resolve_pending_once(self) -> str:
        """Make one attempt to clear the pending encounter.

        Holds poll ``/status``; all other unresolved states re-send the exact
        same bundle to ``/encounter``.  Any failure stays a hold and never
        resets.
        """
        body = self._pending_body
        if body is None:  # pragma: no cover - caller checks first
            return "hold"

        try:
            if self._pending_hold:
                self._log_hold_wait()
                status, reply = self._post("/status", b"")
            else:
                self._log_upload(body)
                status, reply = self._post("/encounter", body)
        except Exception as exc:
            self._log_error("request failed", exc)
            self._last_verdict = "hold"
            self._pending_hold = False
            return "hold"

        verdict = self._reply_verdict(status, reply)
        if verdict is None:
            # Timeout/non-200/unparseable/unknown: keep the same bundle and
            # retry /encounter next time.  Never reset.
            self._emit("PC", f"untrusted Sprite reply (status={status})")
            self._last_verdict = "hold"
            self._pending_hold = False
            return "hold"

        self._log_sprite_reply(reply, verdict)
        return self._apply_verdict(verdict)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run_once(self) -> str:
        """Run exactly one reset/record/upload attempt and return its verdict.

        A pending encounter left by a previous call is resumed first (re-sent
        or polled) without a reset.  After a ``"catch"`` every call returns
        ``"catch"`` and the controller is never touched again.  Any failure is
        reported as ``"hold"`` rather than a reset or an exception.
        """
        if self._caught:
            return "catch"

        if self._pending_body is not None:
            return self._resolve_pending_once()

        self._soft_reset_for_current_sequence()
        try:
            self._record_pending()
        except Exception:
            self._last_verdict = "hold"
            return "hold"

        return self._resolve_pending_once()

    def run(self, max_iterations: int | None = None) -> str:
        """Run encounters until ``"catch"`` or the iteration budget is spent.

        ``max_iterations`` limits the number of encounters that may be handled.
        An encounter that is held, or whose upload fails, is retried without
        consuming another encounter slot.  When no budget is supplied the relay
        retries indefinitely, as required by the safety contract.

        All unlock/reset decisions use instance state, so a bounded call that
        ends while an encounter is pending cannot cause the next call to reset
        without clearance.
        """
        if self._caught:
            return "catch"

        remaining = None if max_iterations is None else max(0, int(max_iterations))
        # A pending or partially-recorded encounter from an earlier call is
        # resumed first and consumes one slot of this call's budget.
        slot_used = self._pending_body is not None or self._reset_done
        if slot_used and remaining is not None:
            if remaining <= 0:
                return self._last_verdict
            remaining -= 1

        work = 0
        max_work = (
            None
            if max_iterations is None
            else max(_MAX_WORK_PER_ENCOUNTER, int(max_iterations) * _MAX_WORK_PER_ENCOUNTER)
        )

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

        def hold_timed_out() -> bool:
            if not (in_hold and self.max_hold_s is not None):
                return False
            elapsed = max(time.monotonic() - hold_started, held_slept)
            return elapsed >= float(self.max_hold_s)

        while True:
            if self._caught:
                return "catch"

            if hold_timed_out():
                if self._hold_log_started is not None:
                    self._log_hold_end("timeout")
                else:
                    self._emit("PC", "wait timed out")
                return "hold"

            if max_work is not None and work >= max_work:
                blocking = (
                    self._pending_body is not None or self._reset_done or in_hold
                )
                return "hold" if blocking else self._last_verdict
            work += 1

            # 1. Resume the pending encounter before anything else.  No reset
            #    happens while it exists.
            if self._pending_body is not None:
                if self._pending_hold:
                    self._log_hold_wait()
                    do_sleep()
                    if hold_timed_out():
                        if self._hold_log_started is not None:
                            self._log_hold_end("timeout")
                        else:
                            self._emit("PC", "wait timed out")
                        return "hold"
                    try:
                        status, reply = self._post("/status", b"")
                    except Exception as exc:
                        # An untrustworthy status poll falls back to re-sending
                        # the same bundle, never to a reset.
                        self._log_error("status poll failed", exc)
                        self._last_verdict = "hold"
                        start_hold()
                        do_sleep()
                        self._pending_hold = False
                        continue

                    verdict = self._reply_verdict(status, reply)
                    if verdict is None:
                        self._emit("PC", f"untrusted Sprite reply (status={status})")
                        self._last_verdict = "hold"
                        start_hold()
                        do_sleep()
                        self._pending_hold = False
                        continue

                    self._log_sprite_reply(reply, verdict)
                    result = self._apply_verdict(verdict)
                    if result == "continue":
                        clear_hold()
                        slot_used = False
                        continue
                    if result == "catch":
                        return "catch"
                    # Still held; poll again.
                    continue

                # Unresolved timeout/bad reply: re-send the exact same bundle.
                self._log_upload(self._pending_body)
                try:
                    status, reply = self._post("/encounter", self._pending_body)
                except Exception as exc:
                    self._log_error("encounter upload failed", exc)
                    self._last_verdict = "hold"
                    start_hold()
                    do_sleep()
                    continue

                verdict = self._reply_verdict(status, reply)
                if verdict is None:
                    self._emit("PC", f"untrusted Sprite reply (status={status})")
                    self._last_verdict = "hold"
                    start_hold()
                    do_sleep()
                    continue

                self._log_sprite_reply(reply, verdict)
                result = self._apply_verdict(verdict)
                if result == "continue":
                    clear_hold()
                    slot_used = False
                    continue
                if result == "catch":
                    return "catch"
                # Explicit hold: next iteration polls /status.
                continue

            # 2. No pending encounter: only now may a new one start, and only
            #    when the iteration budget allows it.
            if not slot_used:
                if remaining is not None and remaining <= 0:
                    return self._last_verdict
                if remaining is not None:
                    remaining -= 1
                slot_used = True

            # 3. Reset once for this sequence.  A reset failure counts as done
            #    so the same sequence is never reset twice.
            self._soft_reset_for_current_sequence()

            # 4. Record the encounter (retried without another soft reset).
            try:
                self._record_pending()
            except Exception as exc:
                # ``_reset_done`` stays True, so the next attempt records this
                # same sequence without resetting again.
                self._log_error("recording failed", exc)
                self._last_verdict = "hold"
                start_hold()
                do_sleep()
                continue
