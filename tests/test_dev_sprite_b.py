"""Focused developer tests for the hunt state machine and HTTP dispatch."""

from __future__ import annotations

import base64
import json

import pytest

from shared.bundle import Bundle, MAX_BUNDLE_BYTES, TooLarge, Verifier, encode, sign
from shared.gateway import FakeTransport, GatewayClient
from sprite.app import dispatch, main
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
    transport.add("POST", "files.uploadV2", 200, {"ok": True})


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

    upload = next(c for c in transport.calls if "files.uploadV2" in c["url"])
    payload = json.loads(upload["body"])
    assert payload["filename"].endswith(".jpg")
    assert base64.b64decode(payload["content"]) == JPEG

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
