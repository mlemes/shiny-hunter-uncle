# Shiny Hunter Uncle

![Shiny Hunter Uncle: Switch + PC capture each encounter, the Sprite judge runs SparkleNet and a vision check, the uncle writes the Slack alert, and you react to catch or resume.](docs/hero.png)

Your Switch keeps resetting at home. A grumpy uncle on a Fly Sprite judges every encounter, posts to Slack when a shiny shows up, and waits for a human reaction before the hunt continues.

Built for the Fly.io Hacksgiving 2026 Weird Uncle Award. The hardware is real: a Pico 2 W, HDMI capture, and a Switch running Pokemon Brilliant Diamond in the Old Chateau.

![Architecture: the Switch, Pico 2 W and HDMI dongle stay at home with the edge PC; the edge sends HMAC-signed clips to the Fly.io Sprite, whose judge (SparkleNet v4 on CPU plus a vision confirm) and uncle (an LLM one-liner) call google/gemini-3.5-flash-lite through the Sprites OpenRouter connector; alerts go to Slack, and a human reaction releases the hunt.](docs/architecture.png)

Models: **SparkleNet v4** (`models/sparkle_v4.pt`, CPU on the Sprite) flags possible sparkles; **google/gemini-3.5-flash-lite** (OpenRouter, via the Sprites connector) double-checks the frames and writes the uncle's line.

## Documentation

| Doc | Covers |
| --- | --- |
| [Overview](docs/overview.md) | What it does, one encounter end to end, hunt states, the human-release rule, models, repo map |
| [Hardware](docs/hardware.md) | Parts, wiring, flashing the Pico, finding the serial and video devices, game setup, troubleshooting |
| [Local code](docs/local.md) | The home-PC edge: `edge/live.py`, `walk.py`, `relay.py`, the `scripts/shiny-hunt` launcher, logs, tests |
| [Sprite](docs/sprite.md) | The Fly.io Sprite service: routes, state machine, judge, vision confirm, uncle, Slack, storage, env vars, deploy |

## Replicate and audit

**This repo contains everything needed to replicate and audit the submission.** Follow [REPLICATE.md](REPLICATE.md) for commands and hardware steps.

| Folder | What is here | How to use it |
|---|---|---|
| `edge/`, `sprite/`, `shared/` | Edge relay, Sprite service, judge, connectors, and protocol | Run tests or start the service and edge; see REPLICATE.md |
| `vendor/switch-shiny-hunt/` | Vendored edge drivers, BDSP config and targets, Pico firmware, and `sparkle_net.py` | Used by default by the edge and SparkleNet; no prior checkout needed |
| `models/` | Deployed SparkleNet v4 checkpoint and metadata | Loaded by the Sprite with `SPARKLE_MODEL` |
| `replay/clips/`, `replay/` | Five colour-corrected console clips and an offline replay rig | Replay known shiny and normal encounters; the demo uses the shiny Arceus clip |
| `eval/` | v3/v4 comparisons, per-frame analysis, trigger-frame dumps, recording, fine-tuning and evaluation scripts; result logs and JSON | Reproduce recorded comparisons; scripts using the old training/test data need `SHINY_DATA_DIR` |
| `tests/` | Unit and end-to-end tests with fakes | `uv run pytest -q` (no hardware or network) |

Not included: HMAC, Slack, and OpenRouter secrets. They live in Sprites connectors or deployment configuration. SparkleNet's training data, including about 170 YouTube-derived clips, is not redistributable. The rest of the private `switch-shiny-hunt` project, including its training pipeline and dashboards, is not part of this submission.

## Try it in 10 seconds

This replays the stored shiny Arceus clip through the deployed SparkleNet judge and vision confirm, then posts a `DEMO ...` message to Slack. It never touches the live hunt.

```sh
curl -X POST https://shiny-uncle-spike-b3xej.sprites.app/demo
```

The JSON response contains `demo`, `alarm`, `score`, `confirmed`, `uncle_line`, and `slack_posted`. The endpoint allows one run every 10 minutes for everyone. A limited request returns HTTP 429 with `retry_after_s`. Verified 2026-11-28: score 0.96, confirmed, and posted in 11 seconds. The code is in `sprite/demo.py`.

## How it works

- **Edge** (`edge/`): `relay.py` is the safety loop. It never resets after anything but an explicit `continue`. `walk.py` walks until the battle flash and records the intro clip. `live.py` connects the serial pad and V4L2 capture ring.
- **Sprite** (`sprite/`): `app.py` serves HTTP. `hunt.py` holds on an alarm until a Slack reaction. `sparkle*.py` detects sparkles. `confirm.py` checks six frames. `uncle.py` writes commentary. `slack.py` calls the connector client. External calls go through `shared/gateway.py`.
- **Safety**: Only a signed `continue` clears an encounter. Network errors, bad replies, and timeouts mean hold and retry. `hold` and `catch` stop the walk. The edge never presses a button that can save the game.

## Run it

For local Sprite setup, replay, and hardware instructions, see [REPLICATE.md](REPLICATE.md). The service needs `HMAC_SECRET`; it accepts optional `PORT` (8080), `GATEWAY_BASE_URL`, `SLACK_CONNECTION_ID`, `OPENROUTER_CONNECTION_ID`, `SLACK_CHANNEL`, `OPENROUTER_MODEL` (`google/gemini-3.5-flash-lite`), `SPARKLE_MODEL`, `SPARKLE_WINDOW`, `DB_PATH` (`hunt.sqlite`), `DEMO_CLIP_DIR`, and `DEMO_WINDOW` (default `240:389`). Connector IDs and credentials belong in deployment configuration, not this repository.

For a live edge, set `UNCLE_HMAC_SECRET` and `UNCLE_URL`. `SHINY_PRIOR` is optional; its default is `vendor/switch-shiny-hunt`. `SPARKLE_NET_DIR` is also an optional override; the default is the vendored code. See REPLICATE.md for the full command.

## Prior work and what was built this week

This entry reuses parts of my earlier private project, `switch-shiny-hunt` (Sept to Nov 2026). The pieces needed by the edge are vendored under `vendor/switch-shiny-hunt/`, from commit `5ac125d`: the Pico controller driver, button steps, capture lookup and frame downsampling (`capture/recorder.py`, `core/media.py`), BDSP menu cues, flee macro, `games/bdsp.json`, targets, Pico CircuitPython firmware (`boot.py`, `code.py`), and SparkleNet code (`sparkle_net.py`). Two local changes: `control/button_log.py` parenthesizes a multi-exception `except` so it imports on Python 3.11 to 3.13, and `control/controller.py` reads the serial port from `SWITCH_SERIAL_PORT`. `SHINY_PRIOR` and `SPARKLE_NET_DIR` can override the vendored defaults.

`models/sparkle_v4.pt` and its JSON metadata are included. The model was trained 2026-11-16, before Hacksgiving week. It replaced v3 on 2026-11-28. The five colour-corrected clips in `replay/clips/` are from my console: one shiny Arceus, two normal Arceus, and two normal Gastly.

Built during Hacksgiving week (Nov 23 to 29, 2026): the Sprite HTTP service, signed evidence bundles, vision confirmation, hold/catch relay, encounter walking and clip recording, Slack alerts and reaction release, SQLite stats, replay rig, and tests. The previous project ran locally and had no Sprite, connectors, Slack alerts, remote judge, or uncle.

## What was measured

In the unsealed evaluation, Sprite rule v3 caught 11/11 shinies and raised 49/49 false alarms on 15 local clips and the old test split (11 shiny, 49 normal). Rule v4 caught 10/11 and raised 6/49 false alarms. Gastly false alarms came from the black battle-transition screen (about frames 18–57), not Gastly; vision confirmation rejected them. Fine-tunes v5 did not beat v4. A guarded re-estimation is planned but not done. See [STATUS.md](STATUS.md) and the `eval/results/` artifacts.

## Notes

- **Single-player only.** The hunt walks in an offline single-player area of Pokemon Brilliant Diamond/Shining Pearl. It never plays online and never saves the game.
- **Not affiliated** with Nintendo, The Pokemon Company, or Game Freak. Pokemon and Nintendo Switch are trademarks of their owners. The replay clips are short gameplay captures from my console.
- **AI assistance:** built with Claude Code and other coding models; commits carry co-author trailers.
- License: MIT (see `LICENSE`).
