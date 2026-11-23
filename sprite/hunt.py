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

_HUNTING = "hunting"
_ALARM_HELD = "alarm_held"
_CAUGHT = "caught"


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

    def _alert_ts(self) -> str:
        value = self.store.get_state(_ALERT_TS_KEY, "")
        return "" if value is None else str(value)

    def _alert_encounter_id(self) -> str:
        value = self.store.get_state(_ALERT_ENCOUNTER_KEY, "")
        return "" if value is None else str(value)

    def _clear_alert(self) -> None:
        self.store.set_state(_ALERT_TS_KEY, "")
        self.store.set_state(_ALERT_ENCOUNTER_KEY, "")

    def _stats(self, *, caught: bool = False) -> Stats:
        try:
            started = float(self.store.started_at())
        except (TypeError, ValueError):
            started = float(self.clock())
        elapsed = max(0.0, float(self.clock()) - started)
        return Stats(
            resets=int(self.store.count()),
            elapsed_s=elapsed,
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

    def _post_alert(self, bundle: Bundle) -> None:
        line = self._uncle_line()
        text = (
            f"Shiny alarm! Encounter {bundle.encounter_id} (seq {bundle.seq}). "
            f"{line} React :tada: to confirm or :x: to keep hunting."
        )
        ts = ""
        try:
            ts = str(self.slack.post(text) or "")
        except Exception:
            ts = ""

        if bundle.frames:
            try:
                self.slack.upload(
                    f"encounter-{bundle.encounter_id}-frame-0.jpg",
                    bundle.frames[0],
                    f"{line} First frame from the alarm; confirm in Slack.",
                )
            except Exception:
                # A missing attachment must not lose the alert itself.
                pass

        self.store.set_state(_ALERT_TS_KEY, ts)
        self.store.set_state(_ALERT_ENCOUNTER_KEY, bundle.encounter_id)
        self.store.set_state(_STATE_KEY, _ALARM_HELD)
        self.store.set_verdict(bundle.encounter_id, "hold")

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
            encounter_id = str(self.store.get_state("held_encounter_id", "") or "")
        if encounter_id and self.store.seen(encounter_id) is not None:
            self.store.set_verdict(encounter_id, verdict)

        if verdict == "catch":
            self._set_state(_CAUGHT)
        else:
            self._set_state(_HUNTING)
            self._clear_alert()
        return verdict

    def _handle_held(self) -> str:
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
    def handle(self, bundle: Bundle) -> str:
        """Process an encounter bundle and return one of the verdict strings."""
        if self._state() == _CAUGHT:
            # Once a shiny is caught the hunt never resumes automatically.
            return "catch"

        encounter_id = str(bundle.encounter_id)
        seen = self.store.seen(encounter_id)

        if seen is not None:
            stored = seen.get("verdict")
            if stored in VERDICTS:
                if stored == "hold" and self._state() == _ALARM_HELD:
                    # The relay resends the held bundle while it polls; a
                    # human may have answered in the meantime.
                    return self._handle_held()
                if stored == "catch":
                    self._set_state(_CAUGHT)
                return str(stored)
            # Recorded but never completed (crash between insert and verdict):
            # do not double-count, and do not blind-reset.
            if self._state() == _ALARM_HELD:
                return self._handle_held()
            return "hold"

        if self._state() == _ALARM_HELD:
            # A new encounter must not be judged while the previous alarm is
            # unresolved.  Keep holding until a human answers.
            return self._handle_held()

        evidence = Evidence(
            frames=list(bundle.frames),
            audio_wav=bundle.audio_wav,
            meta=dict(bundle.meta or {}),
        )
        verdict = self.detector.judge(evidence)
        alarm = bool(getattr(verdict, "alarm", False))
        score = float(getattr(verdict, "score", 0.0) or 0.0)

        self.store.record_encounter(
            encounter_id,
            bundle.seq,
            bundle.captured_at,
            alarm,
            score,
        )

        if not alarm:
            self.store.set_verdict(encounter_id, "continue")
            return "continue"

        confirmation = self.confirmer.confirm(list(bundle.frames))
        if not bool(getattr(confirmation, "shiny", False)):
            # False alarm: logged as an alarm encounter, but the hunt goes on.
            self.store.set_verdict(encounter_id, "continue")
            return "continue"

        self.store.set_state("held_encounter_id", encounter_id)
        self._post_alert(bundle)
        return "hold"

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
