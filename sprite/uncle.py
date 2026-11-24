"""The grumpy-uncle persona: mood, commentary and prompt handling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from shared.gateway import GatewayClient, GatewayError

__all__ = ["Stats", "mood", "Uncle"]

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_UNCLEAN_JSON = _PROMPTS_DIR / "uncle.json"
_SYSTEM_PROMPT_PATH = _PROMPTS_DIR / "uncle_system.txt"

_DEFAULT_SYSTEM_PROMPT = (
    "You are the user's grumpy but affectionate uncle, watching a long shiny "
    "Pokémon hunt. Write exactly one short, funny line of commentary. Mention "
    "the reset count and elapsed hours naturally. Do not use markdown."
)

_DEFAULT_TEMPLATES: dict[str, list[str]] = {
    "hopeful": [
        "Only {resets} resets in {hours:.1f} hours. Keep going, the shiny can feel your optimism.",
        "{resets} resets and {hours:.1f} hours in. This is practically a warm-up.",
    ],
    "grumpy": [
        "{resets} resets over {hours:.1f} hours. My thumb remembers a simpler time.",
        "We are at {resets} resets and {hours:.1f} hours. Even the couch is getting impatient.",
    ],
    "furious": [
        "{resets} resets across {hours:.1f} hours. The odds owe us an apology.",
        "{hours:.1f} hours and {resets} resets. I have started negotiating with the RNG.",
    ],
    "resigned": [
        "{resets} resets and {hours:.1f} hours. Fine. This is our life now.",
        "{hours:.1f} hours, {resets} resets. The shiny is out there, probably laughing.",
    ],
    "ecstatic": [
        "{resets} resets over {hours:.1f} hours, and we finally caught it. Worth every second.",
        "After {resets} resets in {hours:.1f} hours: shiny confirmed. I am not crying, you are.",
    ],
}


def _load_system_prompt() -> str:
    try:
        text = _SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        return _DEFAULT_SYSTEM_PROMPT
    return text or _DEFAULT_SYSTEM_PROMPT


def _load_templates(prompts_dir: Path) -> dict[str, list[str]]:
    path = Path(prompts_dir) / "uncle.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}

    templates: dict[str, list[str]] = {}
    for name, default_lines in _DEFAULT_TEMPLATES.items():
        lines = data.get(name)
        if isinstance(lines, str):
            lines = [lines]
        if not isinstance(lines, list):
            lines = []
        cleaned = [line for line in lines if isinstance(line, str) and line.strip()]
        templates[name] = cleaned or list(default_lines)
    return templates


@dataclass
class Stats:
    resets: int
    elapsed_s: float
    alarms: int
    odds: int = 4096


def mood(stats: Stats, caught: bool = False) -> str:
    """Return a deterministic mood for the current hunt stats."""
    if caught and stats.alarms > 0:
        return "ecstatic"
    if stats.resets < 200:
        return "hopeful"
    if stats.resets < 1500:
        return "grumpy"
    if stats.resets <= stats.odds * 1.5:
        return "furious"
    return "resigned"


class Uncle:
    """Generate a line of commentary, via OpenRouter when available."""

    def __init__(
        self,
        gateway: GatewayClient | None,
        connection_id: str = "",
        model: str = "",
        prompts_dir: Path | None = None,
    ):
        self.gateway = gateway
        self.connection_id = connection_id
        self.model = model
        self.prompts_dir = Path(prompts_dir) if prompts_dir is not None else _PROMPTS_DIR
        self.templates = _load_templates(self.prompts_dir)
        self.system_prompt = _load_system_prompt()

    def _template_line(self, stats: Stats, current_mood: str) -> str:
        lines = self.templates.get(current_mood) or self.templates["grumpy"]
        line = lines[int(stats.resets) % len(lines)]
        values = {
            "resets": stats.resets,
            "hours": stats.elapsed_s / 3600.0,
            "elapsed_hours": stats.elapsed_s / 3600.0,
            "elapsed_s": stats.elapsed_s,
            "alarms": stats.alarms,
            "odds": stats.odds,
            "mood": current_mood,
        }
        try:
            return line.format(**values)
        except (KeyError, IndexError, ValueError):
            # A custom template should never take down the hunt.
            fallback = _DEFAULT_TEMPLATES[current_mood][0]
            return fallback.format(**values)

    def _llm_body(self, stats: Stats, caught: bool, current_mood: str) -> dict:
        hours = stats.elapsed_s / 3600.0
        context = (
            f"Resets: {stats.resets}. Elapsed hours: {hours:.1f}. "
            f"Alarms: {stats.alarms}. Odds: 1/{stats.odds}. "
            f"Mood: {current_mood}. Caught: {bool(caught)}. "
            "Write one line of uncle commentary."
        )
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": context},
            ],
        }

    def commentary(self, stats: Stats, caught: bool = False) -> str:
        current_mood = mood(stats, caught=caught)

        if self.gateway is not None:
            try:
                response = self.gateway.call(
                    "openrouter",
                    self.connection_id,
                    "v1/chat/completions",
                    json=self._llm_body(stats, caught, current_mood),
                )
                choices = response.get("choices") or []
                content = ((choices[0].get("message") or {}).get("content"))
                if isinstance(content, str) and content.strip():
                    return content.strip()
            except (GatewayError, Exception):
                pass

        return self._template_line(stats, current_mood)
