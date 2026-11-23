"""Developer helper tests for edge/relay.py."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from edge.relay import HttpUploader, Relay
from shared.bundle import Bundle, Verifier, decode

JPEG = b"\xff\xd8\xff\xe0" + b"jpegdata"
WAV = b"RIFF" + (36).to_bytes(4, "little") + b"WAVE" + b"fmt " + b"\x00" * 32
SECRET = b"edge-test-secret"


class Controller:
    def __init__(self):
        self.resets = 0

    def soft_reset(self):
        self.resets += 1


class Recorder:
    def __init__(self):
        self.seqs = []

    def record(self, seq):
        self.seqs.append(seq)
        return Bundle(
            encounter_id=f"enc-{seq}",
            seq=seq,
            captured_at=1000.0 + seq,
            frames=[JPEG],
            audio_wav=WAV,
            meta={"replay": True},
        )


class FailingController(Controller):
    """Counts reset attempts but raises, like a flaky hardware link."""

    def __init__(self):
        super().__init__()
        self.attempts = 0

    def soft_reset(self):
        self.attempts += 1
        self.resets += 1
        raise RuntimeError("reset line dropped")


class RecordingControllerWithFirstFailure(Controller):
    def __init__(self):
        super().__init__()
        self.failures = 1

    def soft_reset(self):
        self.resets += 1
        if self.failures:
            self.failures -= 1
            raise RuntimeError("first reset failed")


class ScriptedUploader:
    """Route responses by path; each response is a tuple or an exception."""

    def __init__(self, encounter=None, status=None, controller=None):
        self.encounter = list(encounter or [])
        self.status = list(status or [])
        self.calls = []
        self.controller = controller
        self.verifier = Verifier(SECRET)

    def _next(self, queue):
        if not queue:
            return (200, {"verdict": "continue"})
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def post(self, path, body, headers):
        self.verifier.verify(body, headers)
        self.calls.append(
            {
                "path": path,
                "body": body,
                "headers": headers,
                "resets": self.controller.resets if self.controller else None,
            }
        )
        if path.endswith("/encounter"):
            return self._next(self.encounter)
        return self._next(self.status)


def make_relay(uploader, controller=None, recorder=None, **kwargs):
    controller = controller or Controller()
    recorder = recorder or Recorder()
    uploader.controller = controller
    sleeps = []
    kwargs.setdefault("poll_interval", 0.0)
    kwargs.setdefault("sleep", sleeps.append)
    relay = Relay(controller, recorder, uploader, SECRET, **kwargs)
    return relay, controller, recorder, sleeps


def encounter_calls(uploader):
    return [call for call in uploader.calls if call["path"].endswith("/encounter")]


def status_calls(uploader):
    return [call for call in uploader.calls if call["path"].endswith("/status")]


# --------------------------------------------------------------------------
# run_once
# --------------------------------------------------------------------------


def test_run_once_soft_resets_records_and_uploads_signed_bundle():
    uploader = ScriptedUploader(encounter=[(200, {"verdict": "continue"})])
    relay, controller, recorder, _ = make_relay(uploader)

    assert relay.run_once() == "continue"
    assert controller.resets == 1
    assert recorder.seqs == [0]

    calls = encounter_calls(uploader)
    assert len(calls) == 1
    assert calls[0]["path"] == "/encounter"
    parsed = decode(calls[0]["body"])
    assert parsed.encounter_id == "enc-0"
    assert parsed.seq == 0
    assert "authorization" not in {
        key.lower() for key in calls[0]["headers"]
    }


def test_run_once_timeout_then_resumes_same_bundle_before_any_reset():
    uploader = ScriptedUploader(
        encounter=[
            TimeoutError("timed out"),
            (200, {"verdict": "continue"}),
            (200, {"verdict": "catch"}),
        ]
    )
    relay, controller, recorder, _ = make_relay(uploader)

    assert relay.run_once() == "hold"
    assert controller.resets == 1
    assert recorder.seqs == [0]
    first_bodies = {call["body"] for call in encounter_calls(uploader)}

    # A later call resumes the pending encounter; it must not reset first.
    assert relay.run_once() == "continue"
    assert controller.resets == 1
    assert recorder.seqs == [0]
    assert {call["body"] for call in encounter_calls(uploader)} == first_bodies

    # Only after the explicit continue may a new reset happen.
    assert relay.run_once() == "catch"
    assert controller.resets == 2
    assert recorder.seqs == [0, 1]


def test_run_once_after_catch_is_sticky_and_never_resets():
    uploader = ScriptedUploader(encounter=[(200, {"verdict": "catch"})])
    relay, controller, recorder, _ = make_relay(uploader)

    assert relay.run_once() == "catch"
    assert relay.run_once() == "catch"
    assert relay.run_once() == "catch"
    assert controller.resets == 1
    assert recorder.seqs == [0]
    assert len(encounter_calls(uploader)) == 1


def test_run_once_explicit_hold_polls_status_without_resetting():
    uploader = ScriptedUploader(
        encounter=[(200, {"verdict": "hold"})],
        status=[
            (200, {"verdict": "hold"}),
            (200, {"verdict": "catch"}),
        ],
    )
    relay, controller, recorder, _ = make_relay(uploader)

    assert relay.run_once() == "hold"
    assert relay.run_once() == "hold"
    assert relay.run_once() == "catch"
    assert relay.run_once() == "catch"

    assert controller.resets == 1
    assert recorder.seqs == [0]
    assert len(encounter_calls(uploader)) == 1
    assert len(status_calls(uploader)) == 2
    assert all(call["resets"] == 1 for call in status_calls(uploader))


def test_soft_reset_failure_is_treated_as_done_for_the_same_sequence():
    uploader = ScriptedUploader(
        encounter=[
            ConnectionError("offline"),
            (200, {"verdict": "continue"}),
        ]
    )
    controller = FailingController()
    relay, _, recorder, _ = make_relay(uploader, controller=controller)

    assert relay.run_once() == "hold"
    assert controller.attempts == 1
    assert recorder.seqs == [0]

    # Same sequence, still pending: record/upload continues without another
    # reset attempt even though the first one raised.
    assert relay.run_once() == "continue"
    assert controller.attempts == 1
    assert recorder.seqs == [0]


def test_soft_reset_failure_proceeds_to_record_and_upload_in_run():
    uploader = ScriptedUploader(encounter=[(200, {"verdict": "continue"})])
    controller = FailingController()
    relay, _, recorder, _ = make_relay(uploader, controller=controller)

    assert relay.run(max_iterations=1) == "continue"
    assert controller.attempts == 1
    assert recorder.seqs == [0]
    assert len(encounter_calls(uploader)) == 1


def test_run_resumes_pending_timeout_from_previous_call_without_reset():
    uploader = ScriptedUploader(
        encounter=[
            TimeoutError("timed out"),
            (200, {"verdict": "continue"}),
            (200, {"verdict": "catch"}),
        ]
    )
    relay, controller, recorder, _ = make_relay(uploader)

    assert relay.run_once() == "hold"
    assert controller.resets == 1
    body = encounter_calls(uploader)[0]["body"]

    # The bounded run first clears the pending encounter, using its one slot.
    assert relay.run(max_iterations=1) == "continue"
    assert controller.resets == 1
    assert recorder.seqs == [0]
    assert {call["body"] for call in encounter_calls(uploader)} == {body}

    assert relay.run(max_iterations=1) == "catch"
    assert controller.resets == 2
    assert recorder.seqs == [0, 1]


def test_run_after_catch_returns_catch_without_resetting():
    uploader = ScriptedUploader(encounter=[(200, {"verdict": "catch"})])
    relay, controller, recorder, _ = make_relay(uploader)

    assert relay.run_once() == "catch"
    assert relay.run(max_iterations=3) == "catch"
    assert controller.resets == 1
    assert recorder.seqs == [0]
    assert len(encounter_calls(uploader)) == 1


def test_run_resumes_pending_hold_from_previous_call_via_status():
    uploader = ScriptedUploader(
        encounter=[(200, {"verdict": "hold"})],
        status=[(200, {"verdict": "catch"})],
    )
    relay, controller, recorder, _ = make_relay(uploader)

    assert relay.run_once() == "hold"
    assert relay.run(max_iterations=1) == "catch"
    assert controller.resets == 1
    assert recorder.seqs == [0]
    assert len(encounter_calls(uploader)) == 1
    assert len(status_calls(uploader)) == 1


def test_second_reset_failure_after_successful_sequence_still_resets_once():
    uploader = ScriptedUploader(
        encounter=[
            (200, {"verdict": "continue"}),
            (200, {"verdict": "catch"}),
        ]
    )
    controller = RecordingControllerWithFirstFailure()
    relay, _, recorder, _ = make_relay(uploader, controller=controller)

    assert relay.run(max_iterations=2) == "catch"
    assert controller.resets == 2
    assert recorder.seqs == [0, 1]


def test_run_once_increments_sequence_for_cleared_encounters():
    uploader = ScriptedUploader(
        encounter=[
            (200, {"verdict": "continue"}),
            (200, {"verdict": "continue"}),
            (200, {"verdict": "hold"}),
        ],
        status=[(200, {"verdict": "continue"})],
    )
    relay, controller, recorder, _ = make_relay(uploader)

    assert relay.run_once() == "continue"
    assert relay.run_once() == "continue"
    assert relay.run_once() == "hold"
    # The hold is resumed through /status, not by resetting a new sequence.
    assert relay.run_once() == "continue"
    assert controller.resets == 3
    assert recorder.seqs == [0, 1, 2]


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------


def test_run_continue_starts_one_reset_per_encounter():
    uploader = ScriptedUploader(
        encounter=[
            (200, {"verdict": "continue"}),
            (200, {"verdict": "continue"}),
            (200, {"verdict": "continue"}),
        ]
    )
    relay, controller, recorder, _ = make_relay(uploader)

    assert relay.run(max_iterations=3) == "continue"
    assert controller.resets == 3
    assert recorder.seqs == [0, 1, 2]


def test_run_holds_then_catches_without_resetting_again():
    uploader = ScriptedUploader(
        encounter=[(200, {"verdict": "hold"})],
        status=[
            (200, {"verdict": "hold"}),
            (200, {"verdict": "catch"}),
        ],
    )
    relay, controller, _, _ = make_relay(uploader)

    assert relay.run(max_iterations=1) == "catch"
    assert controller.resets == 1
    assert len(encounter_calls(uploader)) == 1
    assert len(status_calls(uploader)) == 2
    assert all(call["resets"] == 1 for call in status_calls(uploader))


def test_run_hold_then_continue_allows_the_next_reset():
    uploader = ScriptedUploader(
        encounter=[
            (200, {"verdict": "hold"}),
            (200, {"verdict": "catch"}),
        ],
        status=[(200, {"verdict": "continue"})],
    )
    relay, controller, recorder, _ = make_relay(uploader)

    assert relay.run(max_iterations=2) == "catch"
    assert controller.resets == 2
    assert recorder.seqs == [0, 1]
    # The second reset only happened after /status returned continue.
    second_encounter = encounter_calls(uploader)[1]
    assert second_encounter["resets"] == 2


def test_run_network_failure_retries_same_bundle_and_never_blind_resets():
    uploader = ScriptedUploader(
        encounter=[
            ConnectionError("offline"),
            TimeoutError("still offline"),
            (200, {"verdict": "continue"}),
        ]
    )
    relay, controller, recorder, sleeps = make_relay(uploader)

    assert relay.run(max_iterations=1) == "continue"
    assert controller.resets == 1
    assert recorder.seqs == [0]
    bodies = [call["body"] for call in encounter_calls(uploader)]
    assert len(bodies) == 3
    assert len(set(bodies)) == 1
    assert len(sleeps) == 2


def test_run_non_200_and_malformed_replies_resend_same_encounter():
    uploader = ScriptedUploader(
        encounter=[
            (503, {"verdict": "hold"}),
            (200, {}),
            (200, {"no_verdict": True}),
            (200, {"verdict": "continue"}),
        ]
    )
    relay, controller, recorder, _ = make_relay(uploader)

    assert relay.run(max_iterations=1) == "continue"
    assert controller.resets == 1
    assert recorder.seqs == [0]
    bodies = [call["body"] for call in encounter_calls(uploader)]
    assert len(bodies) == 4
    assert len(set(bodies)) == 1


def test_run_unknown_verdict_resends_the_same_encounter_before_status():
    uploader = ScriptedUploader(
        encounter=[
            (200, {"verdict": "surprise"}),
            (200, {"verdict": "hold"}),
        ],
        status=[(200, {"verdict": "catch"})],
    )
    relay, controller, recorder, _ = make_relay(uploader)

    assert relay.run(max_iterations=1) == "catch"
    assert controller.resets == 1
    assert recorder.seqs == [0]

    encounters = encounter_calls(uploader)
    assert len(encounters) == 2
    assert len({call["body"] for call in encounters}) == 1
    assert len(status_calls(uploader)) == 1
    # Signing is fresh for every retry even though the bundle body is identical.
    assert len({call["headers"]["X-Nonce"] for call in encounters}) == 2


@pytest.mark.parametrize(
    "bad_reply",
    [
        TimeoutError("timed out"),
        ConnectionError("offline"),
        (500, {"verdict": "hold"}),
        (200, {}),
        (200, {"no_verdict": True}),
        (200, {"verdict": "mystery"}),
        (200, {"verdict": None}),
        (200, ["hold"]),
    ],
)
def test_run_bad_encounter_reply_resends_same_bundle_and_never_resets(bad_reply):
    uploader = ScriptedUploader(
        encounter=[bad_reply, (200, {"verdict": "continue"})],
    )
    relay, controller, recorder, sleeps = make_relay(uploader)

    assert relay.run(max_iterations=1) == "continue"
    assert controller.resets == 1
    assert recorder.seqs == [0]
    assert status_calls(uploader) == []

    encounters = encounter_calls(uploader)
    assert len(encounters) == 2
    assert len({call["body"] for call in encounters}) == 1
    assert len(sleeps) == 1


def test_run_only_explicit_hold_switches_to_status_polling():
    uploader = ScriptedUploader(
        encounter=[(200, {"verdict": "hold"})],
        status=[
            (200, {"verdict": "hold"}),
            (200, {"verdict": "continue"}),
        ],
    )
    relay, controller, _, sleeps = make_relay(uploader)

    assert relay.run(max_iterations=1) == "continue"
    assert controller.resets == 1
    assert len(encounter_calls(uploader)) == 1
    assert len(status_calls(uploader)) == 2
    # One sleep before each status poll; no extra encounter retry happened.
    assert len(sleeps) == 2


def test_run_bad_status_replies_resend_same_bundle_to_encounter():
    uploader = ScriptedUploader(
        encounter=[(200, {"verdict": "hold"})] * 5,
        status=[
            ConnectionError("offline"),
            (503, {"verdict": "hold"}),
            (200, {}),
            (200, {"verdict": "surprise"}),
            (200, {"verdict": "catch"}),
        ],
    )
    relay, controller, recorder, _ = make_relay(uploader)

    assert relay.run(max_iterations=1) == "catch"
    assert controller.resets == 1
    assert recorder.seqs == [0]

    encounters = encounter_calls(uploader)
    statuses = status_calls(uploader)
    assert len(encounters) == 5
    assert len({call["body"] for call in encounters}) == 1
    assert len(statuses) == 5
    assert all(call["resets"] == 1 for call in statuses)

    # Every untrustworthy /status reply falls back to /encounter, never to a
    # reset or to another blind /status poll.
    paths = [call["path"] for call in uploader.calls]
    for index, path in enumerate(paths):
        if path.endswith("/status") and index + 1 < len(paths):
            assert paths[index + 1].endswith("/encounter")


def test_run_status_network_failure_falls_back_without_reset():
    uploader = ScriptedUploader(
        encounter=[
            (200, {"verdict": "hold"}),
            (200, {"verdict": "continue"}),
        ],
        status=[ConnectionError("offline")],
    )
    relay, controller, recorder, _ = make_relay(uploader)

    assert relay.run(max_iterations=1) == "continue"
    assert controller.resets == 1
    assert recorder.seqs == [0]

    encounters = encounter_calls(uploader)
    assert len(encounters) == 2
    assert len({call["body"] for call in encounters}) == 1
    status = status_calls(uploader)
    assert len(status) == 1
    assert status[0]["resets"] == 1


def test_run_zero_iterations_does_not_reset():
    relay, controller, _, _ = make_relay(ScriptedUploader())
    assert relay.run(max_iterations=0) in {"continue", "hold"}
    assert controller.resets == 0


# --------------------------------------------------------------------------
# HttpUploader
# --------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, status, body):
        self._status = status
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def getcode(self):
        return self._status

    def read(self):
        return self._body


def test_http_uploader_posts_json_with_signed_headers(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["body"] = request.data
        seen["method"] = request.get_method()
        seen["headers"] = {k.lower(): v for k, v in request.header_items()}
        seen["timeout"] = timeout
        return _FakeResponse(200, b'{"verdict": "continue"}')

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    uploader = HttpUploader("https://edge.test/api/", timeout=7.5)
    status, reply = uploader.post(
        "/encounter", b"payload", {"X-Signature": "abc", "X-Nonce": "n"}
    )

    assert (status, reply) == (200, {"verdict": "continue"})
    assert seen["url"] == "https://edge.test/api/encounter"
    assert seen["body"] == b"payload"
    assert seen["method"] == "POST"
    assert seen["timeout"] == 7.5
    assert seen["headers"]["x-signature"] == "abc"
    assert seen["headers"]["content-type"] == "application/octet-stream"
    assert "authorization" not in seen["headers"]
    assert "cookie" not in seen["headers"]


def test_http_uploader_returns_http_error_status_and_body(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url,
            413,
            "too large",
            {},
            io.BytesIO(b'{"error": "too big"}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    uploader = HttpUploader("https://edge.test", 1)
    assert uploader.post("/encounter", b"x", {}) == (413, {"error": "too big"})


def test_http_uploader_bad_json_becomes_empty_dict(monkeypatch):
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda request, timeout: _FakeResponse(200, b"not json"),
    )
    assert HttpUploader("https://edge.test", 1).post("/x", b"", {}) == (200, {})


def test_http_uploader_network_errors_propagate(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(urllib.error.URLError):
        HttpUploader("https://edge.test", 1).post("/x", b"", {})
