# Offline contract (binding for all workers)

Python 3.11+, stdlib first, Pillow only for synthetic images. Tests live in `tests/` (flat files, pytest). Imports are top-level packages: `shared`, `sprite`, `edge`, `replay`. Never put tokens in code, defaults or fixtures. No real network in tests.

## shared/bundle.py
- `MAX_BUNDLE_BYTES = 8*1024*1024`
- `@dataclass Bundle: encounter_id: str; seq: int; captured_at: float; frames: list[bytes] (JPEG, magic FFD8); audio_wav: bytes (RIFF/WAVE); meta: dict`
- `encode(b: Bundle) -> bytes` (JSON with base64), `decode(data: bytes) -> Bundle`. Errors: `BundleError` (bad JSON, bad JPEG/WAV magic, missing field, no frames), `TooLarge(BundleError)` when len(data) > MAX_BUNDLE_BYTES (checked before parsing).
- `sign(body: bytes, secret: bytes, *, timestamp: float|None=None, nonce: str|None=None) -> dict[str,str]` returns headers `X-Timestamp`, `X-Nonce`, `X-Signature`; signature = hex HMAC-SHA256(secret, f"{ts}\n{nonce}\n".encode()+body). Default timestamp=time.time(), nonce=uuid4 hex.
- `class AuthError(Exception)` with `.reason` in {"missing","bad_signature","stale","replay"}.
- `class Verifier(secret: bytes, *, max_skew: float=300.0, clock=time.time)`; `.verify(body: bytes, headers: Mapping[str,str]) -> None` raises AuthError. Header lookup is case-insensitive. Constant-time compare. Remembers nonces within skew window (replay -> "replay"); evicts old ones. Verify signature before recording the nonce. Raises TooLarge if body > MAX_BUNDLE_BYTES.

## shared/gateway.py (the ONLY module doing external calls)
- `class Transport(Protocol): def request(self, method: str, url: str, headers: dict[str,str], body: bytes|None) -> tuple[int, bytes]`
- `UrllibTransport` (stdlib, timeout param). `FakeTransport(routes=None)`: records `.calls` (list of dicts method,url,headers,body); `.add(method, url_suffix, status, body_obj_or_bytes)` scripted responses matched by url suffix, FIFO per route; unmatched -> 404 and records.
- `class GatewayError(Exception)` (status, body).
- `class GatewayClient(base_url: str, transport: Transport)`. Default base `https://api.sprites.dev/v1/gateway` (constant DEFAULT_BASE_URL). `.call(provider: str, connection_id: str, path: str, *, method="POST", json: object|None=None, data: bytes|None=None, content_type: str|None=None) -> dict` builds `{base}/{provider}/{connection_id}/{path.lstrip('/')}`, sends NO Authorization or cookie header, JSON-decodes response (empty -> {}), raises GatewayError on status>=400 or transport failure.

## sprite/judge.py
- `@dataclass Evidence: frames: list[bytes]; audio_wav: bytes; meta: dict`; `@dataclass Verdict: alarm: bool; score: float; reason: str`
- `class Detector(Protocol): def judge(self, evidence: Evidence) -> Verdict`
- `FakeDetector(alarm_when: Callable[[Evidence],bool]|None=None)`: default alarm iff `evidence.meta.get("synthetic_shiny") is True`.
- `SwitchbotDetectorAdapter`: production stub; constructor accepts optional `impl`; `judge` calls impl or raises NotImplementedError with a clear message. No import of external packages at module import time.

## sprite/confirm.py
- `@dataclass Confirmation: shiny: bool; reason: str`
- `Confirmer(gateway: GatewayClient, connection_id: str, model: str)`; `.confirm(frames: list[bytes]) -> Confirmation`: POST `chat/completions` on provider `openrouter`, body OpenAI-style with image data URLs (base64 JPEG) and prompt from `sprite/prompts/confirm.txt`; parses `choices[0].message.content` as JSON `{"shiny": bool, "reason": str}` (tolerate code fences); on GatewayError or unparseable reply returns Confirmation(shiny=True, reason="confirm unavailable") (fail toward alerting a human).

## sprite/uncle.py
- `@dataclass Stats: resets: int; elapsed_s: float; alarms: int; odds: int = 4096`
- `mood(stats) -> str` in {"hopeful","grumpy","furious","resigned"}: deterministic (resets<200 hopeful; <1500 grumpy; <=odds*1.5 furious... ; beyond resigned) and also "ecstatic" when stats.alarms>0 and caught flag via param `caught: bool=False`.
- `Uncle(gateway: GatewayClient|None, connection_id: str="", model: str="", prompts_dir: Path|None=None)`; `.commentary(stats, caught=False) -> str` uses LLM when gateway set (provider `openrouter`), else/on failure a template line from `sprite/prompts/uncle.json` (per-mood lists) that includes the reset count and elapsed hours. Prompts live in files under `sprite/prompts/`.

## sprite/slack.py
- `SlackClient(gateway, connection_id, channel)`: `post(text) -> str` (chat.postMessage, returns ts), `upload(filename: str, data: bytes, comment: str) -> None` (files upload via gateway; any flow), `reactions(ts) -> list[str]` (reactions.get, returns reaction names). Provider `slack`.
- `classify_reactions(names) -> "yes"|"no"|None`: yes for white_check_mark,+1,tada,star; no for x,-1,no_entry; yes wins nothing if both -> None.

## sprite/store.py
- `HuntStore(path: str)` sqlite (":memory:" ok). `record_encounter(encounter_id, seq, ts, alarm, score)`, `seen(encounter_id) -> dict|None` (stored verdict for idempotency), `set_verdict(encounter_id, verdict)`, `count() -> int`, `alarms() -> int`, `started_at() -> float`, kv: `get_state(key, default=None)`, `set_state(key, value)`. Survives reopen on file path.

## sprite/hunt.py (state machine)
- Verdict strings: "continue", "hold", "catch". States in store key `state`: "hunting" | "alarm_held" | "caught".
- `Hunt(store, detector, confirmer, uncle, slack, clock=time.time)`.
- `handle(bundle: Bundle) -> str`: idempotent by encounter_id (repeat returns stored verdict, no double count). hunting: judge; no alarm -> continue; alarm -> confirmer; not shiny -> continue (false alarm logged); shiny -> post Slack alert + upload first frame + uncle line, store alert ts, state alarm_held, return hold. alarm_held: check reactions on alert ts: yes -> caught, post celebration, return catch; no -> back to hunting, continue; none -> hold (encounter NOT counted as a reset-clearing continue). caught: always catch.
- `status() -> str`: current verdict without a bundle (same reaction check in alarm_held). `answer(value: "yes"|"no") -> str`: explicit answer, same transitions; valid only in alarm_held, otherwise returns status().
- `digest() -> str`: uncle commentary from stats (hourly, called by app on /digest).

## sprite/app.py
- `make_handler(hunt, verifier)` and `serve(host, port, hunt, verifier)` on stdlib http.server (ThreadingHTTPServer), plus pure function `dispatch(method, path, headers, body, hunt, verifier) -> (status:int, obj:dict)` used by tests and the replay rig.
- POST /encounter (signed): 200 {"verdict": ...}; 401 bad/missing/stale/replay signature; 413 too large; 400 bad bundle. POST /status (signed, any body): {"verdict"}. POST /answer (signed, JSON {"answer":"yes"|"no"}): {"verdict"}. POST /digest (signed): {"text"}. GET /healthz: 200 {"ok": true} (unsigned). Unknown -> 404. A lock serializes hunt access.
- `python -m sprite.app` reads env HMAC_SECRET (required, no default), PORT, GATEWAY_BASE_URL, SLACK_CONNECTION_ID, OPENROUTER_CONNECTION_ID, SLACK_CHANNEL, DB_PATH.

## edge/relay.py
- `class Controller(Protocol): def soft_reset(self) -> None`. `class Recorder(Protocol): def record(self, seq: int) -> Bundle`. `class Uploader(Protocol): def post(self, path: str, body: bytes, headers: dict[str,str]) -> tuple[int, dict]` (raises on network error). `HttpUploader(base_url, timeout)` stdlib.
- `Relay(controller, recorder, uploader, secret: bytes, *, poll_interval=5.0, sleep=time.sleep, max_hold_s=None)`.
- `run_once() -> str`: soft_reset, record, upload signed bundle to /encounter, return the verdict. `run(max_iterations=None) -> str`: loops; "continue" -> next reset; "hold" -> NEVER reset; poll POST /status every poll_interval until continue/catch; "catch" -> stop and return "catch".
- Safety: any timeout, exception, non-200, or unparseable reply = hold: keep retrying (re-send the SAME bundle for /encounter, idempotent) with sleep; NEVER call soft_reset until a "continue" verdict for the previous encounter has been received. First iteration has no previous encounter. Unknown verdict strings = hold.

## replay/
- `replay/fixtures.py`: `make_jpeg(color, size=(64,64)) -> bytes` (Pillow), `make_wav(seconds=0.2) -> bytes` (wave stdlib), `make_bundle(seq, shiny=False) -> Bundle` with meta `{"synthetic_shiny": shiny, "replay": True}`. No game footage.
- `replay/rig.py`: `ReplayController` (counts resets), `ReplayRecorder(shiny_at: set[int])` producing fixture bundles, `InProcessUploader(hunt, verifier)` calling `sprite.app.dispatch`, with `.fail = True` switch simulating network loss (raises ConnectionError), `build_rig(shiny_at, secret=b"test-secret", gateway=None) -> Rig` wiring Hunt (FakeDetector, Confirmer/Uncle/Slack over a FakeTransport) + Relay; Rig exposes `.relay .controller .transport .hunt .uploader`.
- E2E (tests/test_e2e.py): 50 encounters, shiny at seq 25: relay holds, controller reset count stops, Slack reaction (scripted in FakeTransport reactions.get) arrives, relay returns catch. Network-loss test: uploader.fail=True during a hunt -> no resets, recovers when restored.
