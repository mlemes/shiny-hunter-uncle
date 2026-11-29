# Fly.io Sprite service

`sprite.app` runs a threaded HTTP server and verifies signed requests before decoding their payloads. The Sprite judges encounters, persists the hunt state, and uses Slack and OpenRouter through the Sprites gateway. [`sprite/app.py`](../sprite/app.py) · [`shared/gateway.py`](../shared/gateway.py)

## HTTP routes

| Method and route in [`sprite/app.py`](../sprite/app.py) | Access | Behavior |
| --- | --- | --- |
| `GET /healthz` | Public | Returns `{"ok": true}`. |
| `POST /encounter` | Signed | Accepts an encoded bundle and returns a verdict plus diagnostic detail. |
| `POST /status` | Signed | The edge signs an empty body to poll for the current verdict. The detail carries the hunt state. |
| `POST /answer` | Signed | Accepts a JSON object with `"answer": "yes"` or `"answer": "no"` and returns the verdict. A valid answer resolves an existing hold. |
| `POST /digest` | Signed | Returns the uncle's commentary for current hunt stats as `text`. |
| `POST /demo` | Public, rate limited | Replays the configured clip. Returns 503 if unconfigured, or 429 with `retry_after_s` during the cooldown. |

The verifier checks HMAC-SHA256, a default clock-skew allowance of 300 seconds, and nonce reuse. Signed requests with bad authentication return 401. The HTTP handler rejects oversized bodies at 8 MiB before reading them when their declared length exceeds the limit. [`shared/bundle.py`](../shared/bundle.py) · [`sprite/app.py`](../sprite/app.py)

## Hunt and storage

In `hunting`, SparkleNet runs first. No detector alarm returns `continue`. A detector alarm rejected by vision is recorded as an alarm and also returns `continue`. When vision accepts the alarm, including its fallback on failure, the Sprite persists `alarm_held` before generating commentary or calling Slack. [`sprite/hunt.py`](../sprite/hunt.py)

While held, repeat uploads and status polls check the same alert. A yes reaction or signed yes answer changes the state to `caught` and returns `catch`. A no clears the alert, returns to `hunting`, and returns `continue`. Missing or conflicting reactions, Slack errors, and elapsed time leave the hunt held. `caught` keeps returning `catch`. [`sprite/hunt.py`](../sprite/hunt.py)

`HuntStore` uses SQLite. The `encounters` table is keyed by encounter ID and stores sequence, capture and recording timestamps, detector alarm, score, and verdict. A retry with the same ID cannot add another row. The `state` table stores JSON values for hunt state and alert metadata, including the Slack message timestamp. The held state takes priority over previously stored verdicts. [`sprite/store.py`](../sprite/store.py) · [`sprite/hunt.py`](../sprite/hunt.py)

Commentary counts each stored encounter as one reset, each detector alarm as one alarm, and estimates **one minute per encounter**. The stored start time is separate from this estimate. The odds field is 4,096. [`sprite/hunt.py`](../sprite/hunt.py) · [`sprite/store.py`](../sprite/store.py)

## SparkleNet and vision

`judge.py` loads the scoring implementation lazily, and startup attempts to warm it in a background thread. `sparkle_torch.py` loads the v4 checkpoint on CPU, reads `k` and `stem_maxpool` from the adjacent JSON, and converts the model's logits to one sparkle probability per JPEG frame. The bundled metadata lists `window: 64`, `tau: 0.5`, and `r: 12`. Its `window` is metadata. The service's scoring bounds come from `SPARKLE_WINDOW` or default to the full live clip. [`sprite/judge.py`](../sprite/judge.py) · [`sprite/sparkle_torch.py`](../sprite/sparkle_torch.py) · [`models/sparkle_v4.json`](../models/sparkle_v4.json) · [`sprite/app.py`](../sprite/app.py)

The metadata's strict alarm rule is a run of at least 12 consecutive probabilities at or above 0.5. The running service gets these same strict defaults from code and also accepts a relaxed run of at least 12 at or above 0.14. Both rules operate inside the inclusive scoring bounds, clamped to the clip. The displayed score is the highest probability in those bounds. An empty window gives no alarm. [`models/sparkle_v4.json`](../models/sparkle_v4.json) · [`sprite/judge.py`](../sprite/judge.py) · [`sprite/sparkle.py`](../sprite/sparkle.py)

On a detector alarm, `confirm.py` sends at most six frames to OpenRouter using `OPENROUTER_MODEL`. It keeps short clips whole and samples evenly from the second half of longer clips. The prompt asks the model to compare the Pokémon's body colour with its normal palette and ignore lighting and effects. A usable answer has a Boolean `shiny` and a string `reason`. A gateway failure or unusable reply yields `shiny=True` with reason `confirm unavailable`, so a human gets the alert. [`sprite/confirm.py`](../sprite/confirm.py) · [`prompts/confirm.txt`](../sprite/prompts/confirm.txt)

## Uncle commentary and Slack

`uncle.py` chooses the uncle's mood from the reset count and catch status, then asks the same OpenRouter model for a short line using the system prompt and current stats. A failed or empty model reply uses a template from `uncle.json`, with built-in templates available as a fallback. A confirmed catch triggers a celebration message. [`sprite/uncle.py`](../sprite/uncle.py) · [`sprite/prompts/`](../sprite/prompts/) · [`sprite/hunt.py`](../sprite/hunt.py)

`slack.py` posts the alert with `chat.postMessage`. The live hunt tries to attach the held encounter's last JPEG. The client gets an upload URL with `files.getUploadURLExternal`, posts the bytes to the returned HTTPS Slack host, then calls `files.completeUploadExternal` to share the image. Attachments are best effort. The hunt can retry an interrupted attachment when a repeat of the held bundle supplies the image and the upload flag is still unset. [`sprite/slack.py`](../sprite/slack.py) · [`sprite/hunt.py`](../sprite/hunt.py)

`reactions.get` reads reactions from the stored alert timestamp. `white_check_mark`, `+1`, `tada`, and `star` mean yes. `x`, `-1`, and `no_entry` mean no. Both kinds present together leave the alarm held. [`sprite/slack.py`](../sprite/slack.py) · [`sprite/hunt.py`](../sprite/hunt.py)

## Public replay

At startup the app loads the sorted `*.jpg` files directly inside `DEMO_CLIP_DIR`. The documented setup uses the recorded shiny Arceus clip. `demo.py` runs the judge with its own bounds and confirms any detector alarm using the same vision client. It posts a message labelled `DEMO` either way and attempts an image upload if confirmed. A configured still takes precedence over the last clip frame. [`sprite/app.py`](../sprite/app.py) · [`sprite/demo.py`](../sprite/demo.py) · [`REPLICATE.md`](../REPLICATE.md#2-run-the-sprite-service)

The 600-second cooldown is shared across callers through SQLite. The demo writes its own `demo_last_run` key and can read live counters for commentary. Live encounter records and alarm state stay as they were. [`sprite/demo.py`](../sprite/demo.py)

## Environment variables

The startup variables come from [`sprite/app.py`](../sprite/app.py). The scorer reads its source directory in [`sprite/sparkle_torch.py`](../sprite/sparkle_torch.py).

| Variable | Default | Meaning |
| --- | --- | --- |
| `HMAC_SECRET` | Required, no default | Shared request-signing secret. Startup fails if missing or empty. |
| `PORT` | `8080` | Integer listen port. |
| `GATEWAY_BASE_URL` | `https://api.sprites.dev/v1/gateway` | Sprites connector gateway base URL. [`shared/gateway.py`](../shared/gateway.py) |
| `SLACK_CONNECTION_ID` | Empty | Slack connector to call through the gateway. |
| `OPENROUTER_CONNECTION_ID` | Empty | OpenRouter connector to call through the gateway. |
| `SLACK_CHANNEL` | Empty | Destination Slack channel ID. |
| `DB_PATH` | `hunt.sqlite` | SQLite path, relative to the service working directory by default. |
| `OPENROUTER_MODEL` | `google/gemini-3.5-flash-lite` | Model for vision confirmation and uncle commentary. |
| `SPARKLE_MODEL` | Empty | Checkpoint path. Set to `models/sparkle_v4.pt` for v4 and keep the adjacent JSON. An empty setting leaves the live detector unconfigured. |
| `SPARKLE_WINDOW` | Unset, scores the full clip | Inclusive zero-based scoring bounds as `lo:hi` or `lo,hi`. Read when `SPARKLE_MODEL` is set. |
| `SPARKLE_NET_DIR` | `vendor/switch-shiny-hunt/switchbot/detectors/sparkle` under the project | Directory containing the importable `sparkle_net.py` used by the scorer. |
| `DEMO_CLIP_DIR` | Empty, demo disabled | Directory containing the demo JPEGs. The demo detector uses the configured checkpoint. |
| `DEMO_WINDOW` | `240:389` | Inclusive zero-based scoring bounds for the loaded demo, using the same syntax as the live window. |
| `DEMO_IMAGE` | Empty, uses the last demo frame when available | Optional path to a still image read at startup for the demo's Slack attachment. |

## Deploy or update

On the Sprite, put the project files and checkpoint in the service's working directory, configure the environment above, and use the entry point documented in the replication guide. Model inference also imports PyTorch and torchvision, which are outside the base project dependencies. [`REPLICATE.md`](../REPLICATE.md#2-run-the-sprite-service) · [`pyproject.toml`](../pyproject.toml) · [`sprite/sparkle_torch.py`](../sprite/sparkle_torch.py) · [`sparkle_net.py`](../vendor/switch-shiny-hunt/switchbot/detectors/sparkle/sparkle_net.py)

```sh
uv run python -m sprite.app
```

The deployed service is named `uncle` and was registered with HTTP port 8080 according to the run notes. To update it, replace the application files or model and its sidecar, retain the SQLite file and configuration, and restart the service with the same entry point. Check `GET /healthz` after the restart. The replication guide provides the launch configuration. The exact file transfer and service restart commands are unspecified in the project. [`STATUS.md`](../STATUS.md#sprite-service) · [`REPLICATE.md`](../REPLICATE.md#2-run-the-sprite-service) · [`sprite/app.py`](../sprite/app.py)

Keep `HMAC_SECRET` in deployment configuration and its matching `UNCLE_HMAC_SECRET` on the PC. Slack and OpenRouter credentials live in the Sprites connectors. Set their connection IDs and `SLACK_CHANNEL` in deployment configuration. The gateway injects the connector credentials when forwarding requests. [`REPLICATE.md`](../REPLICATE.md#2-run-the-sprite-service) · [`shared/gateway.py`](../shared/gateway.py)
