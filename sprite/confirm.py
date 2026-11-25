"""Shiny confirmation through an OpenRouter vision model."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from pathlib import Path

from shared.gateway import GatewayClient, GatewayError

__all__ = ["Confirmation", "Confirmer"]

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_CONFIRM_PROMPT_PATH = _PROMPTS_DIR / "confirm.txt"
_FALLBACK_PROMPT = (
    "You are checking a video-game encounter for a shiny Pokémon. "
    "Reply with JSON only: {\"shiny\": true or false, \"reason\": \"short explanation\"}."
)
_FALLBACK = "confirm unavailable"


@dataclass
class Confirmation:
    shiny: bool
    reason: str


def _load_prompt() -> str:
    try:
        text = _CONFIRM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        return _FALLBACK_PROMPT
    return text or _FALLBACK_PROMPT


def _data_url(frame: bytes) -> str:
    encoded = base64.b64encode(bytes(frame)).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _parse_reply(content: object) -> Confirmation | None:
    """Parse a model reply, tolerating markdown fences and stray prose."""
    if isinstance(content, dict):
        obj = content
    elif isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        if not parts:
            return None
        return _parse_reply("\n".join(parts))
    elif isinstance(content, str):
        text = content.strip()
        if not text:
            return None

        fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL)
        if fence:
            text = fence.group(1).strip()

        try:
            obj = json.loads(text)
        except (TypeError, ValueError):
            start, end = text.find("{"), text.rfind("}")
            if start < 0 or end <= start:
                return None
            try:
                obj = json.loads(text[start : end + 1])
            except (TypeError, ValueError):
                return None
    else:
        return None

    if not isinstance(obj, dict) or "shiny" not in obj:
        return None
    shiny = obj.get("shiny")
    reason = obj.get("reason")
    # The reply is only trustworthy when it matches the contract exactly:
    # ``shiny`` must be a real JSON boolean and ``reason`` a string.  Anything
    # else is treated as an unusable reply by the caller (fail toward alerting).
    if not isinstance(shiny, bool) or not isinstance(reason, str):
        return None
    return Confirmation(shiny=shiny, reason=reason)


MAX_CONFIRM_FRAMES = 6


def select_frames(frames: list[bytes], limit: int = MAX_CONFIRM_FRAMES) -> list[bytes]:
    """At most ``limit`` evenly spaced frames from the second half of the clip.

    A whole clip is 150-400 JPEGs: far too many images for one vision call (the
    call failed and the confirmer failed toward alerting).  The first half of a
    live encounter is often the battle transition, so sample the later half,
    where the Pokemon is on screen.
    """
    frames = list(frames)
    if len(frames) <= limit:
        return frames
    start = len(frames) // 2
    span = len(frames) - 1 - start
    picks = sorted({start + round(i * span / (limit - 1)) for i in range(limit)})
    return [frames[i] for i in picks]


class Confirmer:
    """Ask a vision model whether the alarm frames really contain a shiny."""

    def __init__(self, gateway: GatewayClient, connection_id: str, model: str):
        self.gateway = gateway
        self.connection_id = connection_id
        self.model = model
        self.prompt = _load_prompt()

    def _body(self, frames: list[bytes]) -> dict:
        content: list[dict] = [{"type": "text", "text": self.prompt}]
        for frame in select_frames(frames):
            content.append(
                {"type": "image_url", "image_url": {"url": _data_url(frame)}}
            )
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
        }

    def confirm(self, frames: list[bytes]) -> Confirmation:
        try:
            response = self.gateway.call(
                "openrouter",
                self.connection_id,
                "v1/chat/completions",
                json=self._body(frames),
            )
            choices = response.get("choices") or []
            message = choices[0].get("message") or {}
            parsed = _parse_reply(message.get("content"))
        except (GatewayError, Exception):
            # Fail toward alerting a human: an unavailable confirmer must not
            # silently drop a possible shiny.
            return Confirmation(shiny=True, reason=_FALLBACK)

        if parsed is None:
            return Confirmation(shiny=True, reason=_FALLBACK)
        return parsed
