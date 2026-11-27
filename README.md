# Shiny Hunter Uncle

Your Switch keeps resetting at home. A grumpy uncle on a Fly Sprite judges every encounter, posts to the family Slack when a shiny shows up, and **will not let the hunt continue until a human reacts to the alert**.

Built for the Fly.io Hacksgiving (Weird Uncle Award). The hardware is real: a Pico 2 W pretending to be a HORIPAD, an HDMI capture dongle, a Switch running Pokemon Brilliant Diamond (Old Chateau, Gastly).

## How it works

```
Switch --HDMI--> capture dongle --> edge (home PC) --HMAC-signed POST /encounter--> Sprite `uncle` service
   ^                                  |  walk / flee / record 152 frames             |  SparkleNet (CPU) -> vision confirm
   '---- Pico 2 W <-- serial ---------'                                              |  (OpenRouter via Sprites gateway)
                                                                                     '--> Slack (Sprites gateway) + SQLite stats
```

- **Edge** (`edge/`): `relay.py` is the safety loop (never resets after anything but an explicit `continue`), `walk.py` walks until the battle flash and records the intro clip, `live.py` is the hardware glue (serial pad, V4L2 capture ring).
- **Sprite** (`sprite/`): `app.py` HTTP service, `hunt.py` state machine (alarm -> hold until a Slack reaction), `sparkle*.py` the detector, `confirm.py` the vision check (6 frames), `uncle.py` the persona, `slack.py` the connector client. All external calls go through the Sprites gateway (`shared/gateway.py`); the Sprite never holds a Slack or OpenRouter key.
- **Safety**: the encounter is only cleared by a signed `continue`; network errors, bad replies and timeouts all mean "hold" and re-ask the same encounter. `hold` and `catch` stop the walk, and the controller is left neutral. The edge never presses a button that can save the game.

## Run it

Sprite (already deployed as service `uncle`, HMAC guarded): env `HMAC_SECRET`, `SLACK_CONNECTION_ID`, `OPENROUTER_CONNECTION_ID`, `SLACK_CHANNEL`, `SPARKLE_MODEL`, `SPARKLE_WINDOW=0:120` (Gastly), `DB_PATH`.

Edge (Switch on the BDSP overworld, nothing else using the Pico):

```
SHINY_PRIOR=<switch-shiny-hunt checkout> UNCLE_HMAC_SECRET=... UNCLE_URL=https://<sprite>.sprites.app \
  <switch-shiny-hunt>/.venv/bin/python -m edge.live --max-encounters 10 --log-dir logs
```

Add `--record-video PATH` to also save the HDMI feed (960x540 mp4) while hunting.

Tests: `uv run pytest -q` (no hardware, no network; fakes for pad, capture, gateway and Slack).

## Prior work and what was built this week

This entry stands on an earlier personal project of mine, `switch-shiny-hunt` (Sept to Nov 2026, private repo), which hunts shinies on the same hardware with everything running on the home PC. Reused from it, unchanged:

- **SparkleNet**: the shiny-sparkle classifier (`sparkle_net.py`) and its trained checkpoint `sparkle_v3.pt`. Training data: my own console recordings plus about 170 public shiny and normal encounter videos from YouTube (78 shiny, 92 normal), downloaded with yt-dlp for this personal project; the deployed checkpoint is tuned for Arceus. Neither the videos nor the weights are in this repo. The Sprite loads them through `SPARKLE_NET_DIR` and `SPARKLE_MODEL`.
- **Hardware drivers**, imported by `edge/live.py`: the Pico serial pad (`switchbot.control.controller.SwitchController`), button sequences (`switchbot.control.steps`), capture-device lookup and downsampling (`switchbot.capture`), BDSP battle and menu cues (`switchbot.detectors.menu_cue`) and the flee macro (`switchbot.methods.menu_flee.flee_by_cue`).
- **The Pico firmware**, the wiring, and the idea of a Gastly walk hunt (the old project already had one, run locally).

Built during Hacksgiving week (Nov 23 to 29, 2026), everything in this repo:

- **The Sprite side** (`sprite/`): the HTTP service, HMAC-checked encounters, the judge that combines SparkleNet with a vision confirm through the Sprites OpenRouter connector, the hunt state machine and SQLite store, the Slack alerts, file uploads and reaction release through the Sprites Slack connector, and the uncle.
- **The edge relay** (`edge/relay.py`, `edge/walk.py`, `edge/live.py`): signed evidence bundles, hold/catch handling, a new walk controller and clip recorder for the relay (walk until a battle, record the intro, flee), sending only the sparkle window, and `--record-video`.
- **Shared contract and tests** (`shared/`, `replay/`, `tests/`): bundle format, gateway client, replay rig, and the unit and end-to-end tests.

Before this week the old project had no Sprite, no connectors, no Slack, no remote judge, no vision confirm in the hunt loop (Gemini only helped annotate and label its training videos) and no uncle: it judged locally and showed results on a local dashboard.

**What this means for running it:** the old repo is private, so two parts are not runnable from this repo alone: the edge hardware loop (`edge/live.py` needs a `switch-shiny-hunt` checkout via `SHINY_PRIOR`) and the SparkleNet detector (`SPARKLE_NET_DIR`, `SPARKLE_MODEL`). Without SparkleNet the Sprite service still runs; its detector then never alarms. Everything else (Sprite service, judge, relay protocol, Slack flow, replay rig) runs and is tested here with fakes: `uv run pytest -q`.


## What was measured (real run, 10 encounters)

Mean 32 s per encounter at the edge (flee + walk + record + judge); Sprite judge 3-7 s per clip. SparkleNet is trained on Arceus, so on Gastly it false-alarms (6 of 10); the vision confirm rejected all 6, so Slack stays quiet until something actually looks shiny. Details and open problems: `STATUS.md`. Design: `ARCHITECTURE.md`, `CONTRACT.md`.

## Notes

- **Single-player only.** The hunt walks in an offline single-player area of Pokemon Brilliant Diamond/Shining Pearl; it never plays online and never saves the game.
- **Not affiliated** with Nintendo, The Pokemon Company or Game Freak. Pokemon and Nintendo Switch are trademarks of their owners. No game assets are included in this repo; the demo video shows short gameplay captured from my own console.
- **AI assistance:** built with Claude Code and other coding models; commits carry co-author trailers.
- License: MIT (see `LICENSE`).
