# Status and measurements

Everything below was measured on the real setup during Hacksgiving week (Nov 23 to 29, 2026). Tests: `uv run pytest -q` (209 passed, no hardware or network needed).

## 2026-11-28: model audit and public demo

The repo now contains the deployed SparkleNet v4 checkpoint (`models/sparkle_v4.pt`) and metadata. It was trained 2026-11-16, before Hacksgiving week, and replaced v3 on 2026-11-28. The comparison was unsealed and used 15 local clips plus the old test split (11 shiny, 49 normal): v3 caught 11/11 shinies and raised 49/49 false alarms; v4 caught 10/11 and raised 6/49. See `eval/compare_v3_v4.py` and `eval/results/`. The old test data is not included; scripts that use it require `SHINY_DATA_DIR`.

Gastly false alarms came from the black battle-transition screen at about frames 18–57, not from Gastly. The vision confirmation (`google/gemini-3.5-flash-lite` through the Sprites OpenRouter connector) rejected those alarms. Fine-tune attempts v5 used four Gastly negatives, three epochs on the full training set, and black-screen negatives. None beat v4; see `eval/finetune*.py`, `eval/eval*.py`, and `eval/results/`. A guarded re-estimation is planned but has not been run.

The public `POST /demo` endpoint replays the stored shiny Arceus clip through the deployed SparkleNet judge and vision confirmation, then posts a `DEMO ...` message to Slack. It does not touch the live hunt. It is limited to one request every 10 minutes for all callers; a limited request returns 429 with `retry_after_s`. On 2026-11-28 it scored 0.96, was confirmed, and posted in 11 seconds. See `sprite/demo.py` and `sprite/app.py`; configure `DEMO_CLIP_DIR` and optional `DEMO_WINDOW` (default `240:389`).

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

That first replay fed the Sprite frames with red and blue swapped (a BGR/RGB bug in my clip export, so the gold Arceus looked blue). A second replay with corrected colours also raised the alarm and posted the Slack alert; it was left on `hold` and not released. The demo video shows the corrected clip next to the first run's log.

## Vision confirm model choice

10 frames (4 shiny Arceus, 6 not shiny; small sample), re-run after the colour fix. Prompt v2 (identify the Pokemon, recall its normal palette, ignore lighting): `google/gemini-3.5-flash-lite` 10/10, 1.1-1.8 s; claude-sonnet-5.5 8/10, 1.8-6.8 s (missed 2 shiny frames); claude-haiku-5.5 6/10, 2.4-5.2 s (missed all 4 shiny frames). Chosen: `google/gemini-3.5-flash-lite` (env `OPENROUTER_MODEL`). A false positive only costs a human glance, because the confirm fails toward alerting. The confirm sends at most 6 frames: sending all 152 made the call fail and raised one false alarm during development.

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
