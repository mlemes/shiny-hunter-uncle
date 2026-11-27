# Status and measurements

Everything below was measured on the real setup during Hacksgiving week (Nov 23 to 29, 2026). Tests: `uv run pytest -q` (209 passed, no hardware or network needed).

## Live hunt (BDSP Old Chateau, Gastly, walk method)

10 encounters on 2026-11-24, all judged `continue`, controller neutral at the end, game never saved.

| | edge seconds per encounter (flee + walk + 5 s record + upload + judge) |
|---|---|
| 1-10 | 29.7, 15.7, 33.0, 22.1, 22.7, 50.6, 14.9, 35.8, 72.3, 24.1 (mean 32 s, median 25 s) |

- Walk time to a battle varies from 7 to 60 s, so about 110 encounters per hour.
- Sprite judge time: 3.0-5.0 s without an alarm, 5.4-6.8 s with one. Sending only the sparkle window (152 frames) instead of the whole clip cut it from 8-30 s.
- SparkleNet is trained on Arceus, so on Gastly it false-alarmed 6 of 10 times (peak score 0.967). The vision confirm rejected all 6, so Slack stayed quiet. No shiny in 10 encounters (odds 1/4096).
- A second short run while recording the HDMI feed for the demo: 4 encounters, mean 21 s, 2 false alarms rejected.

## Shiny alarm path (replay)

A recorded shiny Arceus clip from my earlier project was replayed through the real signed `/encounter` path (labelled REPLAY in the demo): SparkleNet scored 0.796, the Sprite posted the alert, the uncle's commentary and the first frame to Slack, and the edge polled `hold` for 142 s until a check-mark reaction on the alert released it as `catch`. The uncle's "N resets later" line uses the replay's counters, not a real 9-hour hunt.

## Vision confirm model choice

10 frames (4 shiny Arceus, 6 not shiny; small sample). Prompt v2 (identify the Pokemon, recall its normal palette, ignore lighting): `google/gemini-3.5-flash-lite` 9/10, median 1.4 s, max 2.6 s (4/4 shiny found, 1 false positive); claude-sonnet-5.5 9/10 (5.3 s); claude-haiku-5.5 7/10 (4.6 s); gpt-6-luna 7/10 (17 s). Chosen: `google/gemini-3.5-flash-lite` (env `OPENROUTER_MODEL`). A false positive only costs a human glance, because the confirm fails toward alerting. The confirm sends at most 6 frames: sending all 152 made the call fail and raised one false alarm during development.

## Sprite service

- Service `uncle` (`sprite-env services create uncle --http-port 8080`), HMAC guarded, credentials only in Sprites connectors (OpenRouter, Slack).
- Signed POSTs from home: 1.0 MB in 2.8 s, 4.8 MB in 9.0 s, 8.3 MB (697 frames) in 30 s; time is SparkleNet scoring, not transfer.
- Startup: `import sprite.app` 88 ms; torch loads lazily in a background thread, so `/healthz` answers in 1-2 ms after a restart. A resume from sleep answered in about 0.5 s; one true cold boot took 9.6 s (not reproduced since).
- Slack: `chat.postMessage`, the external file upload flow (`files.getUploadURLExternal`, upload to `files.slack.com`, `files.completeUploadExternal`) and `reactions.get` all verified through the gateway. Gateway paths: `.../gateway/slack/<conn>/chat.postMessage`, `.../gateway/openrouter/<conn>/v1/chat/completions`.

## Known limits

- SparkleNet is Arceus-trained; other Pokemon rely on the vision confirm.
- No sound detector yet (the clip's audio is silent).
- An empty window (evidence shorter than the window) gives no alarm, so the edge always sends the full window.
- A failed Slack attachment upload is not retried.
- A failed reset (no battle within 300 s, or a stuck flee) shows up as a record error plus a hold, not as a named "stuck" state.
