"""Focused developer tests for the Sprite-side contract modules."""

from __future__ import annotations

import base64
import json
import urllib.parse
from pathlib import Path

import pytest

from shared.gateway import FakeTransport, GatewayClient, GatewayError
from sprite.confirm import Confirmation, Confirmer
from sprite.judge import (
    Evidence,
    FakeDetector,
    SwitchbotDetectorAdapter,
    Verdict,
)
from sprite.slack import SlackClient, classify_reactions
from sprite.store import HuntStore
from sprite.uncle import Stats, Uncle, mood

JPEG = b"\xff\xd8\xff\xe0fake-jpeg"
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt "


def evidence(**meta):
    return Evidence(frames=[JPEG], audio_wav=WAV, meta=meta)


def client_with(transport):
    return GatewayClient("https://gw.test/v1/gateway", transport)


# ---------------------------------------------------------------------------
# judge
# ---------------------------------------------------------------------------


def test_fake_detector_defaults_to_synthetic_meta():
    detector = FakeDetector()
    assert detector.judge(evidence(synthetic_shiny=True)).alarm is True
    assert detector.judge(evidence(synthetic_shiny=False)).alarm is False
    assert detector.judge(evidence()).alarm is False


def test_fake_detector_custom_predicate_and_scores():
    detector = FakeDetector(alarm_when=lambda ev: b"shiny" in ev.frames[0])
    assert detector.judge(evidence()).alarm is False
    result = detector.judge(Evidence([b"shiny"], WAV, {}))
    assert result.alarm is True
    assert result.score > 0
    assert result.reason


def test_switchbot_adapter_is_a_stub_until_injected():
    with pytest.raises(NotImplementedError):
        SwitchbotDetectorAdapter().judge(evidence())

    class Impl:
        def judge(self, ev):
            return Verdict(True, 0.9, "from impl")

    assert SwitchbotDetectorAdapter(Impl()).judge(evidence()) == Verdict(
        True, 0.9, "from impl"
    )


# ---------------------------------------------------------------------------
# confirm
# ---------------------------------------------------------------------------


def test_confirmer_sends_openai_style_vision_request():
    transport = FakeTransport()
    transport.add(
        "POST",
        "/chat/completions",
        200,
        {"choices": [{"message": {"content": '{"shiny": false, "reason": "plain"}'}}]},
    )
    gateway = client_with(transport)
    result = Confirmer(gateway, "conn-openrouter", "vision-model").confirm([JPEG])

    assert result.shiny is False
    assert result.reason == "plain"

    call = transport.calls[0]
    assert "openrouter/conn-openrouter/v1/chat/completions" in call["url"]
    body = json.loads(call["body"])
    assert body["model"] == "vision-model"
    text = body["messages"][0]["content"][0]["text"]
    assert text.strip()
    expected = base64.b64encode(JPEG).decode()
    assert any(
        item.get("image_url", {}).get("url")
        == f"data:image/jpeg;base64,{expected}"
        for item in body["messages"][0]["content"]
    )
    headers = {k.lower(): v for k, v in call["headers"].items()}
    assert "authorization" not in headers
    assert "cookie" not in headers


def test_confirmer_tolerates_code_fences_and_true():
    transport = FakeTransport()
    transport.add(
        "POST",
        "chat/completions",
        200,
        {"choices": [{"message": {"content": '```json\n{"shiny": true, "reason": "sparkles"}\n```'}}]},
    )
    result = Confirmer(client_with(transport), "c", "m").confirm([JPEG])
    assert result == Confirmation(shiny=True, reason="sparkles")


def test_confirmer_fails_toward_alerting():
    transport = FakeTransport()
    transport.add("POST", "chat/completions", 500, b"down")
    result = Confirmer(client_with(transport), "c", "m").confirm([JPEG])
    assert result == Confirmation(shiny=True, reason="confirm unavailable")

    transport2 = FakeTransport()
    transport2.add(
        "POST", "chat/completions", 200, {"choices": [{"message": {"content": "nope"}}]}
    )
    assert Confirmer(client_with(transport2), "c", "m").confirm([JPEG]) == Confirmation(
        shiny=True, reason="confirm unavailable"
    )


# ---------------------------------------------------------------------------
# uncle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "resets,expected",
    [
        (0, "hopeful"),
        (199, "hopeful"),
        (200, "grumpy"),
        (1499, "grumpy"),
        (1500, "furious"),
        (6144, "furious"),
        (6145, "resigned"),
    ],
)
def test_mood_thresholds(resets, expected):
    assert mood(Stats(resets=resets, elapsed_s=0, alarms=0)) == expected


def test_mood_ecstatic_only_when_caught_and_alarmed():
    caught = Stats(resets=10, elapsed_s=0, alarms=1)
    assert mood(caught, caught=True) == "ecstatic"
    assert mood(caught, caught=False) == "hopeful"
    assert mood(Stats(resets=10, elapsed_s=0, alarms=0), caught=True) == "hopeful"


def test_uncle_template_includes_resets_and_hours_without_gateway():
    uncle = Uncle(None)
    line = uncle.commentary(Stats(resets=123, elapsed_s=7200, alarms=0))
    assert "123" in line
    assert "2.0" in line


def test_uncle_uses_llm_when_gateway_present():
    transport = FakeTransport()
    transport.add(
        "POST",
        "chat/completions",
        200,
        {"choices": [{"message": {"content": "model line"}}]},
    )
    uncle = Uncle(client_with(transport), "conn", "uncle-model")
    assert uncle.commentary(Stats(resets=500, elapsed_s=3600, alarms=0)) == "model line"
    body = json.loads(transport.calls[0]["body"])
    assert body["model"] == "uncle-model"
    assert "500" in body["messages"][1]["content"]


def test_uncle_llm_failure_falls_back_to_template(tmp_path):
    (tmp_path / "uncle.json").write_text(
        json.dumps({"grumpy": ["Custom {resets} resets, {hours:.1f} hours."]})
    )
    transport = FakeTransport()
    transport.add("POST", "chat/completions", 500, b"down")
    uncle = Uncle(client_with(transport), "c", "m", prompts_dir=tmp_path)
    line = uncle.commentary(Stats(resets=250, elapsed_s=1800, alarms=0))
    assert line == "Custom 250 resets, 0.5 hours."


# ---------------------------------------------------------------------------
# slack
# ---------------------------------------------------------------------------


def _add_upload_flow(transport, *, upload_status=200, complete_ok=True):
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
    transport.add("POST", "/upload/v1/file", upload_status, b"")
    transport.add(
        "POST", "files.completeUploadExternal", 200, {"ok": complete_ok}
    )


def test_slack_post_upload_reactions_and_no_auth():
    transport = FakeTransport()
    transport.add("POST", "chat.postMessage", 200, {"ok": True, "ts": "111.222"})
    _add_upload_flow(transport)
    transport.add(
        "POST",
        "reactions.get",
        200,
        {"ok": True, "message": {"reactions": [{"name": "tada"}, {"name": "x"}]}},
    )
    slack = SlackClient(client_with(transport), "conn-slack", "#family")

    assert slack.post("hello") == "111.222"
    assert slack.upload("frame.jpg", JPEG, "the suspect") is None
    assert slack.reactions("111.222") == ["tada", "x"]

    urls = [call["url"] for call in transport.calls]
    assert any("slack/conn-slack/chat.postMessage" in url for url in urls)
    assert any("slack/conn-slack/files.getUploadURLExternal" in url for url in urls)
    assert "https://files.slack.com/upload/v1/file" in urls
    assert any(
        "slack/conn-slack/files.completeUploadExternal" in url for url in urls
    )
    assert any("slack/conn-slack/reactions.get" in url for url in urls)

    start = next(
        c for c in transport.calls if "files.getUploadURLExternal" in c["url"]
    )
    form = urllib.parse.parse_qs(start["body"].decode())
    assert form == {"filename": ["frame.jpg"], "length": [str(len(JPEG))]}
    assert start["headers"]["Content-Type"] == "application/x-www-form-urlencoded"

    raw = next(c for c in transport.calls if c["url"].endswith("/upload/v1/file"))
    assert raw["body"] == JPEG
    assert raw["headers"] == {"Content-Type": "application/octet-stream"}

    complete = next(
        c for c in transport.calls if "files.completeUploadExternal" in c["url"]
    )
    assert json.loads(complete["body"]) == {
        "files": [{"id": "F123", "title": "frame.jpg"}],
        "channel_id": "#family",
        "initial_comment": "the suspect",
    }

    reaction = next(c for c in transport.calls if "reactions.get" in c["url"])
    form = urllib.parse.parse_qs(reaction["body"].decode())
    assert form == {"channel": ["#family"], "timestamp": ["111.222"]}

    for call in transport.calls:
        headers = {k.lower(): v for k, v in call["headers"].items()}
        assert "authorization" not in headers
        assert "cookie" not in headers


def test_slack_upload_never_raises_when_gateway_unavailable():
    empty = FakeTransport()
    assert SlackClient(client_with(empty), "c", "chan").upload("f", JPEG, "c") is None
    assert SlackClient(client_with(FakeTransport()), "c", "chan").reactions("1") == []


@pytest.mark.parametrize(
    "names,expected",
    [
        (["white_check_mark"], "yes"),
        (["+1"], "yes"),
        (["tada"], "yes"),
        (["star"], "yes"),
        (["x"], "no"),
        (["-1"], "no"),
        (["no_entry"], "no"),
        (["thumbsup"], None),
        ([], None),
        (["tada", "x"], None),
        ([":TADA:"], "yes"),
    ],
)
def test_classify_reactions(names, expected):
    assert classify_reactions(names) == expected


# ---------------------------------------------------------------------------
# store
# ---------------------------------------------------------------------------


def test_store_counts_seen_verdicts_and_kv(tmp_path):
    path = tmp_path / "hunt.sqlite"
    store = HuntStore(str(path))
    store.record_encounter("enc-1", 1, 1000.0, True, 0.8)
    store.record_encounter("enc-2", 2, 1010.0, False, 0.1)
    store.record_encounter("enc-1", 1, 1000.0, True, 0.8)  # idempotent

    assert store.count() == 2
    assert store.alarms() == 1
    # started_at is a persisted kv value, not derived from encounter ts.
    started = store.started_at()
    assert isinstance(started, float)
    assert started != 1000.0
    assert store.started_at() == started
    row = store.seen("enc-1")
    assert row is not None
    assert row["alarm"] is True
    assert row["verdict"] is None
    assert store.seen("missing") is None

    store.set_verdict("enc-1", "hold")
    assert store.seen("enc-1")["verdict"] == "hold"

    store.set_state("state", "hunting")
    store.set_state("stats", {"resets": 2})
    assert store.get_state("state") == "hunting"
    assert store.get_state("stats") == {"resets": 2}
    assert store.get_state("missing", "fallback") == "fallback"
    store.close()

    reopened = HuntStore(str(path))
    assert reopened.count() == 2
    assert reopened.alarms() == 1
    assert reopened.seen("enc-1")["verdict"] == "hold"
    assert reopened.get_state("state") == "hunting"
    reopened.close()


def test_store_memory_and_empty_started_at():
    store = HuntStore(":memory:")
    assert store.count() == 0
    assert store.alarms() == 0
    assert isinstance(store.started_at(), float)
    assert store.seen("nope") is None
    store.close()
