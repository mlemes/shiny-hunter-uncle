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
cd 3-shiny-hunter-uncle
UNCLE_HMAC_SECRET=... UNCLE_URL=https://<sprite>.sprites.app \
  <prior-project>/.venv/bin/python -m edge.live --max-encounters 10 --log-dir logs
```

Add `--record-video PATH` to also save the HDMI feed (960x540 mp4) while hunting.

Tests: `uv run pytest -q` (no hardware, no network; fakes for pad, capture, gateway and Slack).

## What was measured (real run, 10 encounters)

Mean 32 s per encounter at the edge (flee + walk + record + judge); Sprite judge 3-7 s per clip. SparkleNet is trained on Arceus, so on Gastly it false-alarms (6 of 10); the vision confirm rejected all 6, so Slack stays quiet until something actually looks shiny. Details and open problems: `STATUS.md`. Design: `ARCHITECTURE.md`, `CONTRACT.md`.
