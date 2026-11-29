"""Verbose per-encounter detail and relay logging tests."""

from __future__ import annotations

import json

from edge.relay import Relay
from shared.bundle import Bundle, Verifier, encode, sign
from shared.gateway import FakeTransport, GatewayClient
from sprite.app import dispatch
from sprite.confirm import Confirmer
from sprite.hunt import Hunt
from sprite.judge import FakeDetector
from sprite.slack import SlackClient
from sprite.store import HuntStore
from sprite.uncle import Uncle

JPEG = b"\xff\xd8\xff\xe0verbose-jpeg"
WAV = b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + b"\x00" * 32
SECRET = b"verbose-secret"


def make_bundle(encounter_id="enc-1", seq=1, shiny=False):
    return Bundle(
        encounter_id=encounter_id,
        seq=seq,
        captured_at=1000.0,
        frames=[JPEG, JPEG],
        audio_wav=WAV,
        meta={"synthetic_shiny": shiny},
    )


def add_confirm(transport, shiny, reason):
    transport.add(
        "POST",
        "/chat/completions",
        200,
        {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"shiny": shiny, "reason": reason}
                        )
                    }
                }
            ]
        },
    )


def build_hunt(transport, detector):
    store = HuntStore(":memory:")
    gateway = GatewayClient("https://gw.test/v1/gateway", transport)
    return (
        Hunt(
            store,
            detector,
            Confirmer(gateway, "or-conn", "vision-model"),
            Uncle(None),
            SlackClient(gateway, "slack-conn", "#family"),
        ),
        store,
    )


def test_no_alarm_detail_and_stdout_line(capsys):
    hunt, _ = build_hunt(FakeTransport(), FakeDetector())
    bundle = make_bundle(shiny=False)

    assert hunt.handle(bundle) == "continue"
    detail = hunt.last_detail
    assert detail["encounter_id"] == bundle.encounter_id
    assert detail["frames"] == 2
    assert detail["alarm"] is False
    assert detail["score"] == 0.0
    assert detail["confirmed"] is None
    assert detail["confirm_reason"] is None
    assert isinstance(detail["judge_s"], float)
    assert detail["state"] == "hunting"
    assert detail["verdict"] == "continue"
    assert bundle.encounter_id in capsys.readouterr().out


def test_rejected_alarm_detail_keeps_confirm_reason():
    transport = FakeTransport()
    add_confirm(transport, False, "just a normal bird")
    hunt, _ = build_hunt(
        transport, FakeDetector(alarm_when=lambda evidence: True)
    )

    assert hunt.handle(make_bundle(shiny=True)) == "continue"
    detail = hunt.last_detail
    assert detail["alarm"] is True
    assert detail["confirmed"] is False
    assert detail["confirm_reason"] == "just a normal bird"
    assert detail["state"] == "hunting"
    assert detail["verdict"] == "continue"


def test_confirmed_alarm_detail_holds_with_reason():
    transport = FakeTransport()
    add_confirm(transport, True, "sparkles")
    transport.add("POST", "chat.postMessage", 200, {"ok": True, "ts": "111.222"})
    hunt, _ = build_hunt(
        transport, FakeDetector(alarm_when=lambda evidence: True)
    )

    assert hunt.handle(make_bundle(shiny=True)) == "hold"
    detail = hunt.last_detail
    assert detail["alarm"] is True
    assert detail["score"] == 1.0
    assert detail["confirmed"] is True
    assert detail["confirm_reason"] == "sparkles"
    assert detail["state"] == "alarm_held"
    assert detail["verdict"] == "hold"


def test_app_includes_encounter_and_status_detail():
    hunt, _ = build_hunt(FakeTransport(), FakeDetector())
    verifier = Verifier(SECRET)
    bundle = make_bundle(shiny=False)
    body = encode(bundle)

    status, reply = dispatch(
        "POST", "/encounter", sign(body, SECRET), body, hunt, verifier
    )
    assert status == 200
    assert reply["verdict"] == "continue"
    assert reply["detail"]["encounter_id"] == bundle.encounter_id
    assert reply["detail"]["frames"] == 2

    empty = b""
    status, reply = dispatch(
        "POST", "/status", sign(empty, SECRET), empty, hunt, verifier
    )
    assert status == 200
    assert reply == {
        "verdict": "continue",
        "detail": {"state": "hunting"},
    }


class _Controller:
    def __init__(self):
        self.resets = 0

    def soft_reset(self):
        self.resets += 1


class _Recorder:
    def record(self, seq):
        return make_bundle(f"enc-{seq}", seq)


class _Uploader:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def post(self, path, body, headers):
        self.calls.append(path)
        return 200, self.reply


def test_relay_logs_sprite_score_and_confirm_reason():
    reply = {
        "verdict": "continue",
        "detail": {
            "encounter_id": "enc-0",
            "frames": 2,
            "alarm": True,
            "score": 0.87,
            "confirmed": False,
            "confirm_reason": "just a normal bird",
            "judge_s": 0.25,
            "state": "hunting",
            "verdict": "continue",
        },
    }
    lines = []
    relay = Relay(
        _Controller(),
        _Recorder(),
        _Uploader(reply),
        SECRET,
        poll_interval=0.0,
        sleep=lambda seconds: None,
        log=lines.append,
    )

    assert relay.run_once() == "continue"
    sprite = [line for line in lines if " SPRITE " in line]
    assert sprite
    assert "0.87" in sprite[-1]
    assert "just a normal bird" in sprite[-1]
    assert "alarm=yes" in sprite[-1]
    assert "verdict=continue" in sprite[-1]
