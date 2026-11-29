# Replicate and audit

This guide covers the offline tests and replay, the Sprite service, the hardware edge, and the evaluation artifacts. The repo includes the vendored edge code and deployed v4 model. Training-data-dependent evaluations need the original data outside this repo.

## 1. Run the tests

Install Python 3.11+ and uv, then run:

```sh
uv sync
uv run pytest -q
```

Tests run with fakes. They need no Switch, Pico, capture device, credentials, or network.

## 2. Run the Sprite service

The production entry point is `sprite.app`. It requires `HMAC_SECRET`. Set these optional variables as needed:

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8080` | HTTP listen port |
| `GATEWAY_BASE_URL` | Sprites gateway URL | Connector gateway base |
| `SLACK_CONNECTION_ID` | empty | Slack connector selected in Sprites |
| `OPENROUTER_CONNECTION_ID` | empty | OpenRouter connector selected in Sprites |
| `SLACK_CHANNEL` | empty | Destination channel |
| `OPENROUTER_MODEL` | `google/gemini-3.5-flash-lite` | Vision and uncle model |
| `SPARKLE_MODEL` | empty | Checkpoint path; use `models/sparkle_v4.pt` for v4 |
| `SPARKLE_WINDOW` | unset | Optional `lo:hi` frame window |
| `DB_PATH` | `hunt.sqlite` | SQLite file |
| `DEMO_CLIP_DIR` | empty | Flat directory of JPEG frames for `/demo` |
| `DEMO_WINDOW` | `240:389` | Demo scoring window |

Secrets and connector IDs come from your own Sprites configuration. For an offline fake run, use the in-process rig; it wires a fake gateway, detector, store, and relay without starting a server:

```sh
uv run python -c 'from replay.rig import build_rig; rig = build_rig(shiny_at={1}); print(rig.relay.run(max_iterations=1))'
```

For real connectors, configure the gateway and connector IDs above, plus the HMAC secret and model. Run the HTTP service with:

```sh
HMAC_SECRET="$UNCLE_HMAC_SECRET" \
SLACK_CONNECTION_ID="$SLACK_CONNECTION_ID" \
OPENROUTER_CONNECTION_ID="$OPENROUTER_CONNECTION_ID" \
SLACK_CHANNEL="$SLACK_CHANNEL" \
SPARKLE_MODEL=models/sparkle_v4.pt \
DEMO_CLIP_DIR=replay/clips/bdsp_arceus__shiny__21_094113_31 \
uv run python -m sprite.app
```

The demo directory must contain the shiny clip's JPEG frames directly. `/healthz` checks the server. `POST /demo` runs the stored clip through SparkleNet and the vision confirm. It posts a `DEMO` message, is shared across callers, and is limited to one run every 10 minutes. It does not access live hunt state.

## 3. Run the replay rig

`replay/rig.py` builds a complete in-process relay-to-Sprite path with fake Slack/OpenRouter replies and an in-memory store. The command above exercises it without network access. For the stored console clips, inspect the five named clip directories under `replay/clips/`; `eval/compare_v3_v4.py` uses all five. The public demo uses the shiny Arceus directory listed above.

## 4. Run the edge on real hardware

Use a Linux host with Python 3.11+, uv, an HDMI-to-USB capture device, and the Pico 2 W. Put the Switch in Pokemon Brilliant Diamond's Old Chateau, with the Gastly target available. Flash the Pico 2 W with `vendor/switch-shiny-hunt/pico/boot.py` and `code.py` using CircuitPython. Connect the Pico as the controller and the Switch HDMI output to the capture device.

Install project dependencies and run tests first. Put the same HMAC secret the service uses in `~/.config/shiny-uncle/hmac.secret` (chmod 600), set the Sprite URL, and if your USB-serial adapter differs from the original, its `/dev/serial/by-id/` link. The vendored driver is the default; no `SHINY_PRIOR` is needed:

```sh
uv sync --group live
export UNCLE_URL="https://<your-sprite>.sprites.app"
export SWITCH_SERIAL_PORT=/dev/serial/by-id/<your-adapter>   # optional
scripts/shiny-hunt 10
```

Optionally add `--video-dev N` to select the capture node or `--record-video logs/hunt.mp4` to save the HDMI feed. The edge saves sample frames under `logs/clips/`. Stop the process to end the hunt; the controller is left neutral.

`SHINY_PRIOR` can point to a different compatible checkout. `SPARKLE_NET_DIR` can override the vendored SparkleNet source directory when running the Sprite.

## 5. Re-run evaluations

The scripts in `eval/` include `compare_v3_v4.py`, `perframe_gastly.py`, `dump_trigger_frames.py`, `record.py`, `finetune.py`, `finetune2.py`, `finetune3.py`, `eval.py`, and `eval3.py`. The repository contains the scripts and recorded logs/JSON under `eval/results/`. `compare_v3_v4.py` requires the old train/test data; set `SHINY_DATA_DIR` to its root before running it. The other scripts that load the old train/test split or YouTube-derived clips also require `SHINY_DATA_DIR`. The roughly 170 YouTube-derived clips and the full training/test dataset are not included because they are not redistributable.

For example, after making that data available locally:

```sh
SHINY_DATA_DIR=/path/to/private-data uv run python eval/compare_v3_v4.py
```

`eval/record.py` records new local Gastly clips and requires the hardware setup. Fine-tuning writes checkpoints; use a separate output/data copy if you want to preserve the published artifacts.

## Audit checklist

| Claim in `STATUS.md` | Source to inspect |
|---|---|
| 10 live encounters, seconds per encounter, 32 s mean and 25 s median | `STATUS.md` table; originally recorded during the 2026-11-24 hardware run |
| Gastly false alarms in the live run and vision rejection | `STATUS.md` live hunt notes; `eval/results/` and `eval/perframe_gastly.py` document the broader analysis |
| Shiny Arceus replay score and Slack hold/reaction flow | `STATUS.md` replay notes; shiny frames in `replay/clips/`; replay and flow tests in `tests/` |
| Vision model comparison | `STATUS.md` model-choice table and `sprite/confirm.py` configuration |
| Service, signed uploads, health startup, Slack connector calls | `STATUS.md` service section; `sprite/app.py`, `shared/gateway.py`, and connector client code |
| v3/v4 unsealed comparison: 11/11 vs 10/11 shiny catches; 49/49 vs 6/49 normal alarms | `eval/compare_v3_v4.py` and matching logs/JSON in `eval/results/`; test split is external under `SHINY_DATA_DIR` |
| Black transition screen finding, frames about 18–57 | `eval/perframe_gastly.py`, `eval/dump_trigger_frames.py`, and saved evaluation outputs under `eval/results/` |
| v5 fine-tunes did not beat v4 | `eval/finetune*.py`, `eval/eval*.py`, and training/evaluation logs and JSON in `eval/results/` |
| v4 checkpoint, metadata, and training date | `models/sparkle_v4.pt` and `models/sparkle_v4.json` |
| Public demo response and rate limit | `sprite/demo.py`, route setup in `sprite/app.py`; verified 2026-11-28 as recorded in `STATUS.md` |

All reported comparisons are unsealed measurements. They are not a guarded re-estimation. A guarded re-estimation is planned and has not been run.
