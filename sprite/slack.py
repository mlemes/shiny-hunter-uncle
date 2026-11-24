"""Slack connector client: post alerts, upload frames and read reactions."""

from __future__ import annotations

import urllib.parse

from shared.gateway import GatewayClient, GatewayError

__all__ = ["SlackClient", "classify_reactions"]

_YES_REACTIONS = {"white_check_mark", "+1", "tada", "star"}
_NO_REACTIONS = {"x", "-1", "no_entry"}


def _normalise_reaction(name: object) -> str:
    text = str(name).strip().lower()
    if len(text) >= 2 and text.startswith(":") and text.endswith(":"):
        text = text[1:-1]
    return text


def classify_reactions(names) -> str | None:
    """Map Slack reaction names to a yes/no answer.

    If both a yes and a no reaction are present, they cancel out and the
    result is ``None`` so the hunt keeps holding.
    """
    if not names:
        return None

    has_yes = False
    has_no = False
    for name in names:
        normalised = _normalise_reaction(name)
        if normalised in _YES_REACTIONS:
            has_yes = True
        elif normalised in _NO_REACTIONS:
            has_no = True

    if has_yes and has_no:
        return None
    if has_yes:
        return "yes"
    if has_no:
        return "no"
    return None


def _is_slack_upload_url(url: str) -> bool:
    """Only upload to https Slack hosts; the URL comes from an API reply."""
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and (host == "slack.com" or host.endswith(".slack.com"))


def _reaction_names(response: dict) -> list[str]:
    candidates = []
    if isinstance(response, dict):
        message = response.get("message")
        if isinstance(message, dict):
            candidates.append(message.get("reactions"))
        candidates.append(response.get("reactions"))

    for candidate in candidates:
        if not isinstance(candidate, list):
            continue
        names: list[str] = []
        for item in candidate:
            if isinstance(item, dict):
                name = item.get("name")
                if isinstance(name, str):
                    names.append(name)
            elif isinstance(item, str):
                names.append(item)
        return names
    return []


class SlackClient:
    def __init__(self, gateway: GatewayClient, connection_id: str, channel: str):
        self.gateway = gateway
        self.connection_id = connection_id
        self.channel = channel

    def post(self, text: str) -> str:
        response = self.gateway.call(
            "slack",
            self.connection_id,
            "chat.postMessage",
            json={"channel": self.channel, "text": text},
        )
        ts = response.get("ts")
        if ts is None and isinstance(response.get("message"), dict):
            ts = response["message"].get("ts")
        return "" if ts is None else str(ts)

    def upload(self, filename: str, data: bytes, comment: str) -> None:
        try:
            response = self.gateway.call(
                "slack",
                self.connection_id,
                "files.getUploadURLExternal",
                data=urllib.parse.urlencode(
                    {"filename": filename, "length": len(data)}
                ).encode(),
                content_type="application/x-www-form-urlencoded",
            )
            upload_url = response.get("upload_url")
            file_id = response.get("file_id")
            if not response.get("ok") or not upload_url or not file_id:
                return None
            if not _is_slack_upload_url(str(upload_url)):
                return None

            status, _ = self.gateway.transport.request(
                "POST",
                str(upload_url),
                {"Content-Type": "application/octet-stream"},
                bytes(data),
            )
            if not 200 <= int(status) < 300:
                return None

            completed = self.gateway.call(
                "slack",
                self.connection_id,
                "files.completeUploadExternal",
                json={
                    "files": [{"id": file_id, "title": filename}],
                    "channel_id": self.channel,
                    "initial_comment": comment,
                },
            )
            if completed.get("ok") is False:
                return None
        except (GatewayError, Exception):
            # An unavailable attachment should not stop the alert text itself.
            pass
        return None

    def reactions(self, ts: str) -> list[str]:
        try:
            response = self.gateway.call(
                "slack",
                self.connection_id,
                "reactions.get",
                data=urllib.parse.urlencode(
                    {"channel": self.channel, "timestamp": ts}
                ).encode(),
                content_type="application/x-www-form-urlencoded",
            )
        except GatewayError:
            return []
        if response.get("ok") is False:
            return []
        return _reaction_names(response)
