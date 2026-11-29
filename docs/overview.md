# Shiny Hunter Uncle

In Pokémon Brilliant Diamond, the hunt uses base shiny odds of 1 in 4,096. Shiny Hunter Uncle automates the repeated soft-reset loop so the player can step away until a possible shiny needs a decision. The live Gastly hunt implements a soft reset by fleeing the current wild battle and walking into another. The player handles the catch on the Switch. [`sprite/hunt.py`](../sprite/hunt.py) · [`edge/walk.py`](../edge/walk.py)

![The home PC drives the Switch through a Pico and captures HDMI. It sends signed clips to a Fly.io Sprite, which judges the encounter and uses Slack to get a human decision.](architecture.png)

The diagram shows an earlier attachment choice. The current live alert attaches the **last** frame, after the battle transition. [`sprite/hunt.py`](../sprite/hunt.py)

## One encounter

1. The home PC sends left and right stick inputs through the Pico until the HDMI feed shows the battle-start flash. It stops walking, releases the controls, and records the intro from the flash onward. [`edge/walk.py`](../edge/walk.py)
2. The PC signs the bundle with HMAC and posts it to the Fly.io Sprite. The Sprite runs **SparkleNet v4** on the CPU when configured with the shipped checkpoint. If the sparkle score triggers an alarm, **`google/gemini-3.5-flash-lite`** checks the Pokémon's body colour through the Sprites OpenRouter connector. A non-alarm or a vision rejection clears the encounter with `continue`. [`edge/relay.py`](../edge/relay.py) · [`sprite/judge.py`](../sprite/judge.py) · [`sprite/confirm.py`](../sprite/confirm.py) · [`sprite/app.py`](../sprite/app.py)
3. If the vision check confirms the alarm or is unavailable, the Sprite saves the hold and uses the same Gemini model to write the uncle's line. It posts the alert to Slack and attempts to upload the last frame. The PC polls while the controller stays neutral. [`sprite/hunt.py`](../sprite/hunt.py) · [`sprite/uncle.py`](../sprite/uncle.py) · [`edge/relay.py`](../edge/relay.py)
4. A human can react to the alert in Slack. A yes reaction such as `:tada:` returns `catch` and stops automation for a manual catch. A no reaction such as `:x:` returns `continue`, allowing the PC to flee and resume walking. [`sprite/slack.py`](../sprite/slack.py) · [`sprite/hunt.py`](../sprite/hunt.py) · [`edge/live.py`](../edge/live.py)

## Hunt states

| State | What moves the hunt |
| --- | --- |
| `hunting` | The initial state. Normal encounters and rejected alarms return `continue`. An alarm accepted by the vision check, including its unavailable fallback, enters `alarm_held` and returns `hold`. |
| `alarm_held` | A yes moves to `caught`. A no returns to `hunting`. Missing, conflicting, and unrecognized reactions leave the alarm held. |
| `caught` | Returns `catch` on future polls and uploads. The hunt stays stopped. |

Only an explicit human decision releases an alarm. The live path reads a reaction on the alert message. The signed `POST /answer` route also accepts an explicit `yes` or `no`. The hold survives a timeout, a Slack failure, or another upload with no answer. [`sprite/hunt.py`](../sprite/hunt.py) · [`sprite/app.py`](../sprite/app.py)

## Build and audit

- [Hardware and game setup](hardware.md)
- [Home PC and relay](local.md)
- [Fly.io Sprite service](sprite.md)
- [Replication commands](../REPLICATE.md)
- [Protocol and interfaces](../CONTRACT.md)
- [Demo shot list and replay notes](../DEMO.md)

| Directory | Contents |
| --- | --- |
| [`docs/`](.) | Build notes and architecture diagram. |
| [`edge/`](../edge/) | Live capture, walking, clip recording, and upload relay. |
| [`eval/`](../eval/) | Model comparison, training and evaluation scripts, and saved results. |
| [`models/`](../models/) | SparkleNet v4 checkpoint and metadata. |
| [`replay/`](../replay/) | Recorded clips, synthetic fixtures, and the in-process replay rig. |
| [`shared/`](../shared/) | Bundle format, request signing, and connector gateway client. |
| [`sprite/`](../sprite/) | HTTP service, hunt state, model inference, prompts, Slack, and storage. |
| [`tests/`](../tests/) | Unit and in-process integration tests. |
| [`vendor/`](../vendor/) | Reused Switch controller, capture and detector code, game profiles, targets, and Pico firmware. |
