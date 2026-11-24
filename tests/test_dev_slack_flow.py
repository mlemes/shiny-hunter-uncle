"""Focused tests for Slack's external upload flow and form-encoded reads."""

from __future__ import annotations

import json
import urllib.parse

import pytest

from shared.gateway import FakeTransport, GatewayClient
from sprite.slack import SlackClient

FRAME = b"\xff\xd8\xff\xe0slack-flow-frame"
UPLOAD_URL = "https://files.slack.com/upload/v1/file"


def _client(transport):
    return SlackClient(
        GatewayClient("https://gw.test/v1/gateway", transport),
        "slack-conn",
        "#family",
    )


def _script_upload(transport, *, upload_status=200, complete_ok=True):
    transport.add(
        "POST",
        "files.getUploadURLExternal",
        200,
        {"ok": True, "upload_url": UPLOAD_URL, "file_id": "F123"},
    )
    transport.add("POST", "/upload/v1/file", upload_status, b"")
    transport.add(
        "POST",
        "files.completeUploadExternal",
        200,
        {"ok": complete_ok},
    )


def test_upload_uses_the_three_step_external_flow():
    transport = FakeTransport()
    _script_upload(transport)

    assert _client(transport).upload("frame.jpg", FRAME, "the suspect") is None

    assert [call["url"] for call in transport.calls] == [
        "https://gw.test/v1/gateway/slack/slack-conn/files.getUploadURLExternal",
        UPLOAD_URL,
        "https://gw.test/v1/gateway/slack/slack-conn/files.completeUploadExternal",
    ]

    start, raw, complete = transport.calls
    assert start["headers"]["Content-Type"] == "application/x-www-form-urlencoded"
    assert urllib.parse.parse_qs(start["body"].decode()) == {
        "filename": ["frame.jpg"],
        "length": [str(len(FRAME))],
    }
    assert raw["method"] == "POST"
    assert raw["headers"] == {"Content-Type": "application/octet-stream"}
    assert raw["body"] == FRAME
    assert json.loads(complete["body"]) == {
        "files": [{"id": "F123", "title": "frame.jpg"}],
        "channel_id": "#family",
        "initial_comment": "the suspect",
    }
    for call in transport.calls:
        assert "Authorization" not in call["headers"]


@pytest.mark.parametrize(
    "response",
    [
        {
            "ok": False,
            "upload_url": UPLOAD_URL,
            "file_id": "F123",
        },
        {"upload_url": UPLOAD_URL, "file_id": "F123"},
        {"ok": True, "file_id": "F123"},
        {"ok": True, "upload_url": UPLOAD_URL},
    ],
)
def test_upload_stops_when_start_response_is_incomplete(response):
    transport = FakeTransport()
    transport.add("POST", "files.getUploadURLExternal", 200, response)
    transport.add("POST", "/upload/v1/file", 200, b"")
    transport.add("POST", "files.completeUploadExternal", 200, {"ok": True})

    assert _client(transport).upload("frame.jpg", FRAME, "comment") is None
    assert len(transport.calls) == 1
    assert "files.getUploadURLExternal" in transport.calls[0]["url"]


def test_upload_stops_on_non_2xx_raw_upload():
    transport = FakeTransport()
    _script_upload(transport, upload_status=500)

    assert _client(transport).upload("frame.jpg", FRAME, "comment") is None
    assert len(transport.calls) == 2
    assert transport.calls[1]["url"] == UPLOAD_URL
    assert not any(
        "files.completeUploadExternal" in call["url"]
        for call in transport.calls
    )


def test_upload_stops_when_complete_reports_not_ok():
    transport = FakeTransport()
    _script_upload(transport, complete_ok=False)

    assert _client(transport).upload("frame.jpg", FRAME, "comment") is None
    assert len(transport.calls) == 3
    assert "files.completeUploadExternal" in transport.calls[-1]["url"]


def test_upload_swallows_transport_exceptions_without_later_steps():
    class FailingRawTransport(FakeTransport):
        def request(self, method, url, headers, body):
            if url.endswith("/upload/v1/file"):
                self.calls.append(
                    {"method": method, "url": url, "headers": headers, "body": body}
                )
                raise RuntimeError("upload socket died")
            return super().request(method, url, headers, body)

    transport = FailingRawTransport()
    _script_upload(transport)

    assert _client(transport).upload("frame.jpg", FRAME, "comment") is None
    assert len(transport.calls) == 2
    assert transport.calls[-1]["url"] == UPLOAD_URL


def test_reactions_use_form_encoding_and_handle_failures():
    transport = FakeTransport()
    transport.add(
        "POST",
        "reactions.get",
        200,
        {"ok": True, "message": {"reactions": [{"name": "tada"}]}},
    )

    assert _client(transport).reactions("111.222") == ["tada"]
    call = transport.calls[0]
    assert call["headers"]["Content-Type"] == "application/x-www-form-urlencoded"
    assert urllib.parse.parse_qs(call["body"].decode()) == {
        "channel": ["#family"],
        "timestamp": ["111.222"],
    }

    not_ok = FakeTransport()
    not_ok.add("POST", "reactions.get", 200, {"ok": False})
    assert _client(not_ok).reactions("1") == []

    unavailable = FakeTransport()
    unavailable.add("POST", "reactions.get", 403, b"denied")
    assert _client(unavailable).reactions("1") == []


def test_upload_refuses_non_slack_upload_url():
    from shared.gateway import FakeTransport, GatewayClient
    from sprite.slack import SlackClient

    transport = FakeTransport()
    transport.add(
        "POST",
        "files.getUploadURLExternal",
        200,
        {"ok": True, "upload_url": "https://evil.example/upload", "file_id": "F1"},
    )
    client = SlackClient(GatewayClient("https://gw.invalid/v1", transport), "c", "ch")
    client.upload("a.jpg", b"x", "hi")
    assert len(transport.calls) == 1
