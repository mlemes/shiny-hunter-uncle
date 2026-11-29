"""Focused developer tests for the hunt state machine and HTTP dispatch."""

from __future__ import annotations

import http.client
import json
import threading
import urllib.parse
from http.server import ThreadingHTTPServer

import pytest

from shared.bundle import Bundle, MAX_BUNDLE_BYTES, TooLarge, Verifier, encode, sign
from shared.gateway import FakeTransport, GatewayClient
from sprite.app import dispatch, main, make_handler
from sprite.confirm import Confirmer
from sprite.hunt import Hunt
from sprite.judge import FakeDetector
from sprite.slack import SlackClient
from sprite.store import HuntStore
from sprite.uncle import Uncle

JPEG = b"\xff\xd8\xff\xe0dev-jpeg-data"
JPEG2 = b"\xff\xd8\xff\xe0second-frame"
WAV = b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + b"\x00" * 32
SECRET = b"dev-secret"


def make_bundle(encounter_id="enc-1", seq=1, shiny=False):
    return Bundle(
        encounter_id=encounter_id,
        seq=seq,
        captured_at=1000.0,
        frames=[JPEG, JPEG2],
        audio_wav=WAV,
        meta={"synthetic_shiny": shiny},
    )


def build_hunt(transport=None, *, detector=None, uncle=None, clock=lambda: 1000.0):
    store = HuntStore(":memory:")
    transport = transport if transport is not None else FakeTransport()
    gateway = GatewayClient("https://gw.test/v1/gateway", transport)
    confirmer = Confirmer(gateway, "or-conn", "vision-model")
    slack = SlackClient(gateway, "slack-conn", "#family")
    uncle = uncle if uncle is not None else Uncle(gateway, "or-conn", "uncle-model")
    detector = detector if detector is not None else FakeDetector()
    hunt = Hunt(store, detector, confirmer, uncle, slack, clock=clock)
    return hunt, store, transport


def add_confirm(transport, shiny, reason="reason"):
    transport.add(
        "POST",
        "/chat/completions",
        200,
        {"choices": [{"message": {"content": json.dumps({"shiny": shiny, "reason": reason})}}]},
    )


def add_uncle(transport, text):
    transport.add(
        "POST",
        "/chat/completions",
        200,
        {"choices": [{"message": {"content": text}}]},
    )


def add_slack_post(transport, ts):
    transport.add("POST", "chat.postMessage", 200, {"ok": True, "ts": ts})


def add_upload(transport):
    transport.add(
        "POST",
        "files.getUploadURLExternal",
        200,
        {
            "ok": True,
            "upload_url": "https://files.slack.com/upload/v1/file",
            "file_id": "F123",
        },
    )
    transport.add("POST", "/upload/v1/file", 200, b"")
    transport.add("POST", "files.completeUploadExternal", 200, {"ok": True})


def add_reactions(transport, names):
    transport.add(
        "POST",
        "reactions.get",
        200,
        {"ok": True, "message": {"reactions": [{"name": n} for n in names]}},
    )


def setup_alarm(transport, *, uncle_line="Alert uncle line"):
    add_confirm(transport, True, "sparkles")
    add_uncle(transport, uncle_line)
    add_slack_post(transport, "111.222")
    add_upload(transport)


# ---------------------------------------------------------------------------
# hunt: hunting -> continue
# ---------------------------------------------------------------------------


def test_no_alarm_continues_and_repeat_is_idempotent():
    calls = []
    detector = FakeDetector(alarm_when=lambda ev: calls.append(ev) or False)
    hunt, store, _ = build_hunt(detector=detector, uncle=Uncle(None))

    bundle = make_bundle(shiny=False)
    assert hunt.handle(bundle) == "continue"
    assert store.count() == 1
    assert store.alarms() == 0
    assert store.seen(bundle.encounter_id)["verdict"] == "continue"

    assert hunt.handle(bundle) == "continue"
    assert store.count() == 1
    assert len(calls) == 1  # no re-judging on a repeat
    assert hunt.status() == "continue"

    digest = hunt.digest()
    assert isinstance(digest, str) and digest.strip()
    assert "1" in digest


def test_false_alarm_is_logged_but_continues():
    transport = FakeTransport()
    add_confirm(transport, False, "just a normal bird")
    hunt, store, _ = build_hunt(
        transport,
        detector=FakeDetector(alarm_when=lambda ev: True),
        uncle=Uncle(None),
    )

    assert hunt.handle(make_bundle(shiny=False)) == "continue"
    assert store.count() == 1
    assert store.alarms() == 1
    assert store.get_state("state") == "hunting"
    assert not any("chat.postMessage" in call["url"] for call in transport.calls)


# ---------------------------------------------------------------------------
# hunt: alarm -> hold -> human answer
# ---------------------------------------------------------------------------


def test_alarm_holds_posts_alert_and_upload_without_auth_headers():
    transport = FakeTransport()
    setup_alarm(transport)
    judged = []
    detector = FakeDetector(alarm_when=lambda ev: judged.append(ev) or True)
    hunt, store, _ = build_hunt(transport, detector=detector)

    bundle = make_bundle(shiny=True)
    assert hunt.handle(bundle) == "hold"
    assert len(judged) == 1
    assert store.count() == 1
    assert store.alarms() == 1
    assert store.get_state("state") == "alarm_held"
    assert store.get_state("alert_ts") == "111.222"
    assert store.seen(bundle.encounter_id)["verdict"] == "hold"

    post = next(c for c in transport.calls if "chat.postMessage" in c["url"])
    assert "Alert uncle line" in json.loads(post["body"])["text"]

    start = next(
        c for c in transport.calls if "files.getUploadURLExternal" in c["url"]
    )
    form = urllib.parse.parse_qs(start["body"].decode())
    assert form["filename"][0].endswith(".jpg")
    raw = next(c for c in transport.calls if c["url"].endswith("/upload/v1/file"))
    assert raw["body"] == JPEG2  # last frame of the clip (frame 0 is the dark transition)
    complete = next(
        c for c in transport.calls if "files.completeUploadExternal" in c["url"]
    )
    assert json.loads(complete["body"])["files"][0]["id"] == "F123"

    for call in transport.calls:
        lowered = {k.lower() for k in call["headers"]}
        assert "authorization" not in lowered
        assert "cookie" not in lowered


def test_alert_holds_until_reaction_and_repeat_does_not_double_count():
    transport = FakeTransport()
    setup_alarm(transport)
    judged = []
    detector = FakeDetector(alarm_when=lambda ev: judged.append(ev) or True)
    hunt, store, _ = build_hunt(transport, detector=detector)
    bundle = make_bundle(shiny=True)

    assert hunt.handle(bundle) == "hold"
    # No reactions route yet: FakeTransport 404 -> SlackClient -> no answer.
    assert hunt.handle(bundle) == "hold"
    assert hunt.status() == "hold"
    assert len(judged) == 1
    assert store.count() == 1

    add_uncle(transport, "Caught uncle line")
    add_slack_post(transport, "222.333")
    add_reactions(transport, ["tada"])
    assert hunt.handle(bundle) == "catch"
    assert store.get_state("state") == "caught"
    assert store.seen(bundle.encounter_id)["verdict"] == "catch"
    assert store.count() == 1

    celebration = [
        json.loads(c["body"])["text"]
        for c in transport.calls
        if "chat.postMessage" in c["url"]
    ][-1]
    assert "Caught uncle line" in celebration

    # Caught is sticky: even a brand-new encounter never gets recorded.
    assert hunt.status() == "catch"
    assert hunt.handle(make_bundle("enc-2", 2, shiny=False)) == "catch"
    assert store.count() == 1


def test_reaction_no_returns_to_hunting_and_clears_the_alarm():
    transport = FakeTransport()
    setup_alarm(transport)
    hunt, store, _ = build_hunt(transport)
    bundle = make_bundle(shiny=True)

    assert hunt.handle(bundle) == "hold"
    add_reactions(transport, ["x"])
    assert hunt.status() == "continue"
    assert store.get_state("state") == "hunting"
    assert store.seen(bundle.encounter_id)["verdict"] == "continue"
    assert store.count() == 1

    assert hunt.handle(bundle) == "continue"
    assert store.count() == 1


def test_explicit_answer_yes_and_no_and_invalid_value():
    transport = FakeTransport()
    setup_alarm(transport)
    hunt, store, _ = build_hunt(transport)
    bundle = make_bundle(shiny=True)

    assert hunt.handle(bundle) == "hold"
    add_uncle(transport, "Caught via answer")
    add_slack_post(transport, "333.444")
    assert hunt.answer("yes") == "catch"
    assert store.get_state("state") == "caught"

    # answer() is only valid while alarmed; otherwise it reports status().
    assert hunt.answer("no") == "catch"

    hunt2, store2, _ = build_hunt(uncle=Uncle(None))
    assert hunt2.answer("yes") == "continue"
    assert store2.count() == 0


# ---------------------------------------------------------------------------
# app.dispatch
# ---------------------------------------------------------------------------


def build_dispatch_hunt():
    transport = FakeTransport()
    hunt, store, _ = build_hunt(transport, uncle=Uncle(None))
    verifier = Verifier(SECRET)
    return hunt, store, verifier


def signed(body, secret=SECRET):
    return sign(body, secret)


def test_dispatch_healthz_is_unsigned_and_unknown_is_404():
    hunt, _, verifier = build_dispatch_hunt()
    assert dispatch("GET", "/healthz", {}, b"", hunt, verifier) == (
        200,
        {"ok": True},
    )
    assert dispatch("GET", "/nope", {}, b"", hunt, verifier)[0] == 404
    assert dispatch("GET", "/encounter", {}, b"", hunt, verifier)[0] == 404


def test_dispatch_encounter_auth_and_verdict():
    hunt, store, verifier = build_dispatch_hunt()
    body = encode(make_bundle())

    assert dispatch("POST", "/encounter", {}, body, hunt, verifier)[0] == 401
    bad = signed(body, b"wrong-secret")
    assert dispatch("POST", "/encounter", bad, body, hunt, verifier)[0] == 401

    good = signed(body)
    assert dispatch("POST", "/encounter", good, body, hunt, verifier) == (
        200,
        {"verdict": "continue"},
    )
    assert store.count() == 1
    # Same nonce is a replay even with the identical body.
    assert dispatch("POST", "/encounter", good, body, hunt, verifier)[0] == 401


def test_dispatch_status_answer_digest():
    hunt, _, verifier = build_dispatch_hunt()

    body = b""
    assert dispatch("POST", "/status", signed(body), body, hunt, verifier) == (
        200,
        {"verdict": "continue"},
    )

    answer = b'{"answer": "no"}'
    assert dispatch("POST", "/answer", signed(answer), answer, hunt, verifier) == (
        200,
        {"verdict": "continue"},
    )

    invalid = b"{}"
    assert dispatch("POST", "/answer", signed(invalid), invalid, hunt, verifier)[0] == 400
    junk = b"not-json"
    assert dispatch("POST", "/answer", signed(junk), junk, hunt, verifier)[0] == 400

    digest_body = b""
    status, obj = dispatch(
        "POST", "/digest", signed(digest_body), digest_body, hunt, verifier
    )
    assert status == 200
    assert isinstance(obj.get("text"), str) and obj["text"].strip()


def test_dispatch_bad_bundle_and_oversized_body():
    hunt, _, verifier = build_dispatch_hunt()

    bad = b"not a bundle"
    assert dispatch("POST", "/encounter", signed(bad), bad, hunt, verifier)[0] == 400

    huge = b"x" * (MAX_BUNDLE_BYTES + 1)
    assert dispatch("POST", "/encounter", {}, huge, hunt, verifier)[0] == 413
    assert dispatch("POST", "/status", {}, huge, hunt, verifier)[0] == 413


def test_main_requires_hmac_secret(monkeypatch):
    monkeypatch.delenv("HMAC_SECRET", raising=False)
    with pytest.raises(SystemExit):
        main()


# ---------------------------------------------------------------------------
# review fixes: held-state idempotency, alert persistence/retry
# ---------------------------------------------------------------------------


def test_repeat_older_encounter_while_held_uses_reaction_check():
    transport = FakeTransport()
    setup_alarm(transport)
    hunt, store, _ = build_hunt(transport)

    # An encounter that was already resolved to continue before the alarm.
    store.record_encounter("old", 0, 900.0, False, 0.0)
    store.set_verdict("old", "continue")

    assert hunt.handle(make_bundle("held", 1, shiny=True)) == "hold"
    assert store.get_state("state") == "alarm_held"

    # Without a reaction, a repeat/older bundle holds; it never replays the
    # stored "continue".
    assert hunt.handle(make_bundle("old", 0, shiny=False)) == "hold"
    assert hunt.status() == "hold"

    add_uncle(transport, "Caught after old repeat")
    add_slack_post(transport, "444.555")
    add_reactions(transport, ["white_check_mark"])
    assert hunt.handle(make_bundle("old", 0, shiny=False)) == "catch"
    assert store.get_state("state") == "caught"

    # Caught is sticky for old and new bundles alike.
    assert hunt.handle(make_bundle("old", 0, shiny=False)) == "catch"
    assert store.count() == 2  # old + the held alarm; no double count


def test_alarm_state_is_persisted_before_slack_post():
    store = HuntStore(":memory:")
    observed = {}

    class ObservingTransport(FakeTransport):
        def request(self, method, url, headers, body):
            if "chat.postMessage" in url:
                observed["state"] = store.get_state("state")
                observed["count"] = store.count()
                seen = store.seen("held")
                observed["verdict"] = None if seen is None else seen.get("verdict")
            return super().request(method, url, headers, body)

    transport = ObservingTransport()
    add_confirm(transport, True, "sparkles")
    add_uncle(transport, "Observed uncle line")
    add_slack_post(transport, "123.456")
    add_upload(transport)

    gateway = GatewayClient("https://gw.test/v1/gateway", transport)
    hunt = Hunt(
        store,
        FakeDetector(),
        Confirmer(gateway, "or-conn", "vision-model"),
        Uncle(gateway, "or-conn", "uncle-model"),
        SlackClient(gateway, "slack-conn", "#family"),
        clock=lambda: 1000.0,
    )

    assert hunt.handle(make_bundle("held", 1, shiny=True)) == "hold"
    assert observed == {"state": "alarm_held", "count": 1, "verdict": "hold"}
    assert store.get_state("alert_ts") == "123.456"


def test_alert_post_failure_retries_once_per_call_and_never_continues():
    transport = FakeTransport()
    add_confirm(transport, True)
    add_uncle(transport, "Retry uncle line")
    transport.add("POST", "chat.postMessage", 500, b"slack down")
    transport.add("POST", "chat.postMessage", 500, b"slack down")
    add_slack_post(transport, "999.000")
    add_upload(transport)

    hunt, store, _ = build_hunt(transport)
    bundle = make_bundle("held", 1, shiny=True)

    assert hunt.handle(bundle) == "hold"
    assert store.get_state("state") == "alarm_held"
    assert store.get_state("alert_ts") in ("", None)
    assert store.seen("held")["verdict"] == "hold"

    # A repeat retries the post once, still fails, still holds.
    assert hunt.handle(bundle) == "hold"
    assert store.get_state("alert_ts") in ("", None)

    # The next call succeeds but still returns hold; no human has answered.
    assert hunt.status() == "hold"
    assert store.get_state("alert_ts") == "999.000"

    posts = [c for c in transport.calls if "chat.postMessage" in c["url"]]
    assert len(posts) == 3  # one attempt per handle/handle/status call
    assert hunt.status() == "hold"


def test_held_alarm_without_ts_retries_persisted_alert_after_restart():
    transport = FakeTransport()
    add_confirm(transport, True)
    add_uncle(transport, "Persisted uncle line")
    transport.add("POST", "chat.postMessage", 500, b"slack down")
    add_upload(transport)

    hunt, store, _ = build_hunt(transport)
    assert hunt.handle(make_bundle("crash", 1, shiny=True)) == "hold"
    assert store.get_state("state") == "alarm_held"
    assert store.get_state("alert_ts") in ("", None)

    # Simulate a restart: a fresh Slack client over the same store.
    transport2 = FakeTransport()
    add_slack_post(transport2, "777.888")
    gateway2 = GatewayClient("https://gw.test/v1/gateway", transport2)
    hunt2 = Hunt(
        store,
        hunt.detector,
        hunt.confirmer,
        hunt.uncle,
        SlackClient(gateway2, "slack-conn", "#family"),
        clock=lambda: 1000.0,
    )

    assert hunt2.status() == "hold"
    assert store.get_state("alert_ts") == "777.888"
    posts = [c for c in transport2.calls if "chat.postMessage" in c["url"]]
    assert len(posts) == 1
    assert "Persisted uncle line" in json.loads(posts[0]["body"])["text"]


# ---------------------------------------------------------------------------
# review fixes: atomic arming, orphan holds, held-frame attribution
# ---------------------------------------------------------------------------


def _hunt_for_store(store, transport, *, uncle=None):
    gateway = GatewayClient("https://gw.test/v1/gateway", transport)
    return Hunt(
        store,
        FakeDetector(),
        Confirmer(gateway, "or-conn", "vision-model"),
        uncle if uncle is not None else Uncle(gateway, "or-conn", "uncle-model"),
        SlackClient(gateway, "slack-conn", "#family"),
        clock=lambda: 1000.0,
    )


def test_confirmed_shiny_arms_state_before_recording_the_encounter():
    observed = {}

    class CheckingStore(HuntStore):
        def record_encounter(self, encounter_id, seq, ts, alarm, score):
            observed["state"] = self.get_state("state")
            observed["held"] = self.get_state("held_encounter_id")
            super().record_encounter(encounter_id, seq, ts, alarm, score)

    store = CheckingStore(":memory:")
    transport = FakeTransport()
    setup_alarm(transport)
    hunt = _hunt_for_store(store, transport)

    assert hunt.handle(make_bundle("held", 1, shiny=True)) == "hold"
    assert observed == {"state": "alarm_held", "held": "held"}
    assert store.get_state("state") == "alarm_held"
    assert store.seen("held")["verdict"] == "hold"


def test_confirmer_crash_leaves_no_orphan_hold_record():
    class BrokenConfirmer:
        def confirm(self, frames):
            raise RuntimeError("confirmer crashed")

    transport = FakeTransport()
    hunt, store, _ = build_hunt(transport, uncle=Uncle(None))
    hunt.confirmer = BrokenConfirmer()

    with pytest.raises(RuntimeError):
        hunt.handle(make_bundle("held", 1, shiny=True))

    # The encounter is recorded only after confirmation, so a crash during
    # confirmation never leaves a bare row/verdict behind.
    assert store.count() == 0
    assert store.get_state("state") == "hunting"


def test_orphan_hold_verdict_is_re_evaluated_through_status():
    transport = FakeTransport()
    store = HuntStore(":memory:")
    store.record_encounter("orphan", 1, 1000.0, True, 1.0)
    store.set_verdict("orphan", "hold")
    hunt = _hunt_for_store(store, transport, uncle=Uncle(None))

    # No alarm is actually held, so the stale hold must not pin the hunt.
    assert store.get_state("state") in (None, "hunting")
    assert hunt.handle(make_bundle("orphan", 1, shiny=True)) == "continue"
    assert store.count() == 1


def test_held_retry_with_other_bundle_posts_text_and_declines_its_frame():
    store = HuntStore(":memory:")
    store.set_state("state", "alarm_held")
    store.set_state("held_encounter_id", "held")
    store.set_state("alert_encounter_id", "held")
    store.set_state("alert_seq", 7)
    store.set_state("alert_ts", "")

    transport = FakeTransport()
    add_slack_post(transport, "555.666")
    add_upload(transport)
    hunt = _hunt_for_store(store, transport, uncle=Uncle(None))

    other = make_bundle("other", 8, shiny=False)
    assert hunt.handle(other) == "hold"
    assert store.get_state("alert_ts") == "555.666"
    posts = [c for c in transport.calls if "chat.postMessage" in c["url"]]
    assert len(posts) == 1
    posted = json.loads(posts[0]["body"])["text"]
    assert "Encounter held" in posted and "seq 7" in posted
    assert "other" not in posted
    assert not [
        c for c in transport.calls if "files.getUploadURLExternal" in c["url"]
    ]

    # Only a repeat of the actual held encounter may supply its frame.
    held = make_bundle("held", 7, shiny=True)
    assert hunt.handle(held) == "hold"
    uploads = [
        c for c in transport.calls if "files.getUploadURLExternal" in c["url"]
    ]
    assert len(uploads) == 1
    raw = next(c for c in transport.calls if c["url"].endswith("/upload/v1/file"))
    assert raw["body"] == JPEG2  # last frame of the clip (frame 0 is the dark transition)
    assert not [c for c in transport.calls if "chat.postMessage" in c["url"]][1:]


# ---------------------------------------------------------------------------
# review fixes: handler body framing and read timeout
# ---------------------------------------------------------------------------


def _start_server(hunt, verifier):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(hunt, verifier))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop_server(server, thread):
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def _raw_request(server, method, path, headers=None):
    conn = http.client.HTTPConnection(
        "127.0.0.1", server.server_address[1], timeout=3
    )
    try:
        conn.putrequest(method, path)
        for name, value in (headers or {}).items():
            conn.putheader(name, value)
        conn.endheaders()
        response = conn.getresponse()
        body = response.read()
        return response.status, body
    finally:
        conn.close()


def test_handler_sets_a_socket_read_timeout():
    hunt, _, verifier = build_dispatch_hunt()
    handler = make_handler(hunt, verifier)
    assert handler.timeout == 15.0


def test_handler_rejects_oversized_length_before_reading_the_body():
    hunt, _, verifier = build_dispatch_hunt()
    server, thread = _start_server(hunt, verifier)
    try:
        # Deliberately send no body.  A handler that reads first would block
        # until its read timeout; this must answer immediately with 413.
        status, _ = _raw_request(
            server,
            "POST",
            "/encounter",
            {"Content-Length": str(MAX_BUNDLE_BYTES + 1)},
        )
        assert status == 413
    finally:
        _stop_server(server, thread)


def test_handler_rejects_missing_negative_and_invalid_content_length():
    hunt, _, verifier = build_dispatch_hunt()
    server, thread = _start_server(hunt, verifier)
    try:
        assert _raw_request(server, "POST", "/status")[0] == 400
        assert (
            _raw_request(server, "POST", "/status", {"Content-Length": "-1"})[0]
            == 400
        )
        assert (
            _raw_request(server, "POST", "/status", {"Content-Length": "abc"})[0]
            == 400
        )
    finally:
        _stop_server(server, thread)


def test_handler_healthz_without_content_length_still_works():
    hunt, _, verifier = build_dispatch_hunt()
    server, thread = _start_server(hunt, verifier)
    try:
        conn = http.client.HTTPConnection(
            "127.0.0.1", server.server_address[1], timeout=3
        )
        try:
            conn.request("GET", "/healthz")
            response = conn.getresponse()
            body = response.read()
            assert response.status == 200
            assert json.loads(body) == {"ok": True}
        finally:
            conn.close()
    finally:
        _stop_server(server, thread)
