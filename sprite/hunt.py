"""The hunt state machine: judge, confirm, alert, and wait for a human.

All safety-critical decisions live here.  A shiny alarm puts the hunt into
``alarm_held`` and it only leaves that state when a human answers in Slack (or
through the explicit ``/answer`` endpoint).  Repeats of the same encounter are
idempotent and never double-count.
"""

from __future__ import annotations

import time

from shared.bundle import Bundle
from sprite.judge import Evidence
from sprite.slack import classify_reactions
from sprite.uncle import Stats

__all__ = ["Hunt", "VERDICTS"]

VERDICTS = ("continue", "hold", "catch")

_STATE_KEY = "state"
_ALERT_TS_KEY = "alert_ts"
_ALERT_ENCOUNTER_KEY = "alert_encounter_id"
_ALERT_SEQ_KEY = "alert_seq"
_ALERT_TEXT_KEY = "alert_text"
_ALERT_LINE_KEY = "alert_line"
_ALERT_UPLOADED_KEY = "alert_uploaded"

_HELD_ENCOUNTER_KEY = "held_encounter_id"

_HUNTING = "hunting"
_ALARM_HELD = "alarm_held"
_CAUGHT = "caught"


# Estimated hunting time per encounter (walk, battle, flee), used for commentary.
SECONDS_PER_ENCOUNTER = 60

class Hunt:
    """Drive one hunt from a stream of encounter bundles."""

    def __init__(
        self,
        store,
        detector,
        confirmer,
        uncle,
        slack,
        clock=time.time,
    ):
        self.store = store
        self.detector = detector
        self.confirmer = confirmer
        self.uncle = uncle
        self.slack = slack
        self.clock = clock
        self.last_detail: dict | None = None
        if self.store.get_state(_STATE_KEY) is None:
            self._set_state(_HUNTING)

    # ------------------------------------------------------------------
    # Store helpers
    # ------------------------------------------------------------------
    def _state(self) -> str:
        state = self.store.get_state(_STATE_KEY, _HUNTING)
        return state if state in {_HUNTING, _ALARM_HELD, _CAUGHT} else _HUNTING

    def _set_state(self, state: str) -> None:
        self.store.set_state(_STATE_KEY, state)

    @property
    def state(self) -> str:
        """The current hunt state (``hunting``, ``alarm_held`` or ``caught``)."""
        return self._state()

    def _alert_ts(self) -> str:
        value = self.store.get_state(_ALERT_TS_KEY, "")
        return "" if value is None else str(value)

    def _alert_encounter_id(self) -> str:
        value = self.store.get_state(_ALERT_ENCOUNTER_KEY, "")
        return "" if value is None else str(value)

    def _clear_alert(self) -> None:
        self.store.set_state(_ALERT_TS_KEY, "")
        self.store.set_state(_ALERT_ENCOUNTER_KEY, "")
        self.store.set_state(_ALERT_SEQ_KEY, "")
        self.store.set_state(_ALERT_TEXT_KEY, "")
        self.store.set_state(_ALERT_LINE_KEY, "")
        self.store.set_state(_ALERT_UPLOADED_KEY, False)

    def _stats(self, *, caught: bool = False) -> Stats:
        # Hunting time is estimated from the reset count (about one minute per
        # encounter): wall-clock time since the database was created counts
        # idle days and made the uncle claim e.g. "39 resets and 107 hours".
        resets = int(self.store.count())
        return Stats(
            resets=resets,
            elapsed_s=resets * SECONDS_PER_ENCOUNTER,
            alarms=int(self.store.alarms()),
            odds=4096,
        )

    # ------------------------------------------------------------------
    # Alert / human answer handling
    # ------------------------------------------------------------------
    def _uncle_line(self, *, caught: bool = False) -> str:
        stats = self._stats(caught=caught)
        try:
            return str(self.uncle.commentary(stats, caught=caught))
        except TypeError:
            try:
                # Be tolerant of minimal test doubles.
                return str(self.uncle.commentary(stats))
            except Exception:
                return "Shiny odds are cruel, kid."
        except Exception:
            return "Shiny odds are cruel, kid."

    def _held_encounter_id(self) -> str:
        """Return the encounter whose alarm is currently held, if known."""
        for key in (_ALERT_ENCOUNTER_KEY, _HELD_ENCOUNTER_KEY):
            value = self.store.get_state(key, "")
            if value:
                return str(value)
        return ""

    def _is_held_bundle(self, bundle: Bundle | None) -> bool:
        """True only when ``bundle`` is the encounter the alarm belongs to.

        A different bundle arriving while held may be used to retry the alert
        text, but never to upload its own frame: the held encounter's evidence
        is the only evidence a human is being asked to confirm.
        """
        if bundle is None:
            return False
        held = self._held_encounter_id()
        return bool(held) and str(bundle.encounter_id) == held

    def _alert_line(self, bundle: Bundle | None = None) -> str:
        stored = self.store.get_state(_ALERT_LINE_KEY, "")
        if stored:
            return str(stored)
        line = self._uncle_line()
        self.store.set_state(_ALERT_LINE_KEY, line)
        return line

    def _alert_text(self, bundle: Bundle | None = None) -> str:
        stored = self.store.get_state(_ALERT_TEXT_KEY, "")
        if stored:
            return str(stored)
        held = self._held_encounter_id()
        if held:
            encounter_id = held
            seq = self.store.get_state(_ALERT_SEQ_KEY, "")
            if seq in ("", None) and self._is_held_bundle(bundle):
                seq = bundle.seq
        elif bundle is not None:
            encounter_id = bundle.encounter_id
            seq = bundle.seq
        else:
            encounter_id = ""
            seq = ""
        line = self._alert_line(bundle)
        text = (
            f"Shiny alarm! Encounter {encounter_id} (seq {seq}). "
            f"{line} React :tada: to confirm or :x: to keep hunting."
        )
        self.store.set_state(_ALERT_TEXT_KEY, text)
        return text

    def _upload_first_frame(self, bundle: Bundle | None) -> None:
        if bool(self.store.get_state(_ALERT_UPLOADED_KEY, False)):
            return
        if not self._is_held_bundle(bundle) or not bundle.frames:
            # The held frame is unavailable (or absent).  Retry the text
            # only; never attach another encounter's frame to this alarm.
            return
        line = self._alert_line(bundle)
        try:
            self.slack.upload(
                f"encounter-{bundle.encounter_id}-last-frame.jpg",
                # The last frame shows the Pokemon on screen; frame 0 is the
                # dark battle transition and showed nothing useful.
                bundle.frames[-1],
                f"{line} Last frame of the alarm clip; confirm in Slack.",
            )
        except Exception:
            # A missing attachment must not lose the alert itself.  Leave the
            # flag unset so a later repeat of the held bundle can retry it.
            return
        self.store.set_state(_ALERT_UPLOADED_KEY, True)

    def _attempt_alert(self, bundle: Bundle | None = None) -> str:
        """Post the alert if it has no ts yet; return the stored/posted ts.

        The held state is persisted *before* this is called, so a gateway
        failure can never turn an unanswered alarm into a ``continue``.  Each
        call makes at most one post attempt.
        """
        ts = self._alert_ts()
        if ts:
            self._upload_first_frame(bundle)
            return ts

        text = self._alert_text(bundle)
        try:
            posted = str(self.slack.post(text) or "")
        except Exception:
            posted = ""
        if posted:
            ts = posted
            self.store.set_state(_ALERT_TS_KEY, ts)

        # Preserve the original single attachment attempt, even when the text
        # post failed; a later retry only needs to post the text again.
        self._upload_first_frame(bundle)
        return ts

    def _arm_alert(self, bundle: Bundle, *, score: float = 0.0) -> None:
        """Record and arm the alarm before any Slack call.

        The encounter row and the ``alarm_held`` state are written together in
        this single step.  Arming happens before the insert so a crash between
        the two can only leave the hunt safely held, never an encounter with a
        lone ``hold`` verdict and a hunting state.
        """
        self._clear_alert()
        self.store.set_state(_HELD_ENCOUNTER_KEY, bundle.encounter_id)
        self.store.set_state(_ALERT_ENCOUNTER_KEY, bundle.encounter_id)
        self.store.set_state(_ALERT_SEQ_KEY, bundle.seq)
        # Persist the unresolved alarm before any external alert work, even
        # the uncle's gateway call that builds the alert text.
        self.store.set_state(_STATE_KEY, _ALARM_HELD)
        self.store.record_encounter(
            bundle.encounter_id,
            bundle.seq,
            bundle.captured_at,
            True,
            score,
        )
        self.store.set_verdict(bundle.encounter_id, "hold")
        self._alert_text(bundle)
        self._attempt_alert(bundle)

    def _celebrate(self) -> None:
        line = self._uncle_line(caught=True)
        text = f"Shiny caught and confirmed! {line}"
        try:
            self.slack.post(text)
        except Exception:
            # The catch verdict still matters more than the celebration.
            pass

    def _check_reactions(self) -> str | None:
        ts = self._alert_ts()
        if not ts:
            return None
        try:
            names = self.slack.reactions(ts)
        except Exception:
            return None
        return classify_reactions(names)

    def _resolve_held(self, verdict: str) -> str:
        """Finish the held encounter and move to caught/hunting."""
        encounter_id = self._alert_encounter_id()
        if not encounter_id:
            # Fall back to the most recent held encounter, if any.
            encounter_id = str(self.store.get_state(_HELD_ENCOUNTER_KEY, "") or "")
        if encounter_id and self.store.seen(encounter_id) is not None:
            self.store.set_verdict(encounter_id, verdict)

        if verdict == "catch":
            self._set_state(_CAUGHT)
        else:
            self._set_state(_HUNTING)
            self._clear_alert()
        return verdict

    def _handle_held(self, bundle: Bundle | None = None) -> str:
        if not self._alert_ts():
            # Post failed or we crashed before recording its ts.  Retry once
            # per call, but this call still holds: never continue without a
            # human answer.
            self._attempt_alert(bundle)
            return "hold"

        # The ts exists, so an upload interrupted by a crash can be retried
        # when a repeat bundle gives us the frame again.
        self._upload_first_frame(bundle)

        answer = self._check_reactions()
        if answer == "yes":
            verdict = self._resolve_held("catch")
            self._celebrate()
            return verdict
        if answer == "no":
            return self._resolve_held("continue")
        return "hold"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def _log_detail(self, detail: dict) -> None:
        """Print one diagnostic line per handled encounter."""
        reason = detail.get("confirm_reason")
        if reason is None:
            reason_text = "None"
        else:
            reason_text = " ".join(str(reason).splitlines())
        line = (
            f"encounter {detail['encounter_id']} frames={detail['frames']} "
            f"alarm={detail['alarm']} score={detail['score']:.3f} "
            f"confirmed={detail['confirmed']} confirm_reason={reason_text} "
            f"judge_s={detail['judge_s']:.3f} state={detail['state']} "
            f"verdict={detail['verdict']}"
        )
        try:
            print(line, flush=True)
        except TypeError:  # a test may replace print with a one-argument sink
            print(line)

    def handle(self, bundle: Bundle) -> str:
        """Process an encounter bundle and return one of the verdict strings."""
        started = time.monotonic()
        detail = {
            "encounter_id": str(bundle.encounter_id),
            "frames": len(bundle.frames) if bundle.frames is not None else 0,
            "alarm": False,
            "score": 0.0,
            "confirmed": None,
            "confirm_reason": None,
            "judge_s": 0.0,
            "state": self._state(),
            "verdict": "hold",
        }

        def finish(verdict: str) -> str:
            detail["judge_s"] = max(0.0, float(time.monotonic() - started))
            detail["state"] = self._state()
            detail["verdict"] = str(verdict)
            self.last_detail = dict(detail)
            self._log_detail(detail)
            return verdict

        state = self._state()
        if state == _CAUGHT:
            # Once a shiny is caught the hunt never resumes automatically.
            return finish("catch")

        encounter_id = str(bundle.encounter_id)
        seen = self.store.seen(encounter_id)
        if seen is not None:
            detail["alarm"] = bool(seen.get("alarm", False))
            detail["score"] = float(seen.get("score", 0.0) or 0.0)

        if state == _ALARM_HELD:
            # Idempotency only applies while hunting.  A repeat of this alarm
            # (or an older bundle) must never replay a stale "continue"; use
            # exactly the same reaction check as status().
            return finish(self._handle_held(bundle))

        if seen is not None:
            stored = seen.get("verdict")
            if stored == "hold":
                # A hold is only authoritative while the alarm is actually
                # held.  An orphaned hold (crash between record and arm) is
                # re-evaluated from the live state, never replayed blindly.
                return finish(self.status())
            if stored in VERDICTS:
                if stored == "catch":
                    self._set_state(_CAUGHT)
                return finish(str(stored))
            # Recorded but never completed (crash between insert and verdict):
            # do not double-count, and do not blind-reset.
            return finish("hold")

        evidence = Evidence(
            frames=list(bundle.frames),
            audio_wav=bundle.audio_wav,
            meta=dict(bundle.meta or {}),
        )
        verdict = self.detector.judge(evidence)
        alarm = bool(getattr(verdict, "alarm", False))
        score = float(getattr(verdict, "score", 0.0) or 0.0)
        detail["alarm"] = alarm
        detail["score"] = score

        if not alarm:
            self._record_continue(bundle, alarm=False, score=score)
            return finish("continue")

        confirmation = self.confirmer.confirm(list(bundle.frames))
        confirmed = bool(getattr(confirmation, "shiny", False))
        reason = getattr(confirmation, "reason", None)
        detail["confirmed"] = confirmed
        detail["confirm_reason"] = None if reason is None else str(reason)
        if not confirmed:
            # False alarm: logged as an alarm encounter, but the hunt goes on.
            self._record_continue(bundle, alarm=True, score=score)
            return finish("continue")

        # Confirmed shiny: record and arm in one step before any Slack call.
        self._arm_alert(bundle, score=score)
        return finish("hold")

    def _record_continue(self, bundle: Bundle, *, alarm: bool, score: float) -> None:
        """Record a non-holding encounter and mark it resolved."""
        self.store.record_encounter(
            bundle.encounter_id,
            bundle.seq,
            bundle.captured_at,
            alarm,
            score,
        )
        self.store.set_verdict(bundle.encounter_id, "continue")

    def status(self) -> str:
        """Return the current verdict without submitting a bundle."""
        if self._state() == _CAUGHT:
            return "catch"
        if self._state() == _ALARM_HELD:
            return self._handle_held()
        return "continue"

    def answer(self, value: str) -> str:
        """Resolve a held alarm explicitly with ``"yes"`` or ``"no"``."""
        if self._state() != _ALARM_HELD:
            return self.status()
        if value == "yes":
            verdict = self._resolve_held("catch")
            self._celebrate()
            return verdict
        if value == "no":
            return self._resolve_held("continue")
        return self.status()

    def digest(self) -> str:
        """Return the uncle's commentary for the current hunt stats."""
        caught = self._state() == _CAUGHT
        return self._uncle_line(caught=caught)
