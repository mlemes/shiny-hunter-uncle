# Shiny Hunter Uncle: architecture

A Weird Uncle Award entry. Your real Switch keeps soft-resetting at home. A Sprite agent judges every encounter, keeps a running commentary as a grumpy uncle, and pings Slack when a shiny appears. A family member confirms it with a reaction before the hunt stops.

## Constraint that shapes everything

A Sprite cannot reach USB or HDMI hardware. Timing-critical work (button presses, capture) stays on the home PC. The Sprite gets one short evidence bundle per encounter, about every 30–60 s, so network latency doesn't matter.

## Components

| Component | Where it runs | Responsibility |
|---|---|---|
| **Pico 2 W** | Home | Emulates the controller (existing CircuitPython firmware) |
| **Edge relay** | Home PC | Runs the reset sequence, records each encounter clip (frames + audio), uploads the bundle, waits for a verdict |
| **Uncle agent** | Sprite `shiny-uncle`, `sprite-env` service on the HTTP port | Receives bundles, runs the existing detectors on CPU, asks a vision model to confirm alarms, writes commentary, keeps stats |
| **OpenRouter Connector** | Sprites gateway | Vision model for alarm confirmation and the uncle's commentary |
| **Slack Connector** | Sprites gateway | Posts the hourly commentary, the shiny alert with a frame, and reads the confirmation reaction |
| **Object storage (S3 connector)** (stretch) | Sprites gateway | Stores alarm clips for the dataset |

## Diagram

```mermaid
flowchart LR
  subgraph HOME[Home]
    SW[Nintendo Switch]
    PICO[Pico 2 W<br/>controller]
    CAP[HDMI capture<br/>dongle]
    EDGE[Edge relay<br/>reset loop + clip recorder]
    PICO -->|buttons| SW
    SW -->|HDMI| CAP --> EDGE
    EDGE -->|USB serial / Wi-Fi| PICO
  end

  subgraph SPRITE[Sprite: shiny-uncle]
    API[POST /encounter<br/>HMAC-signed]
    DET[Detectors<br/>histogram + SparkleNet + sound<br/>CPU]
    DEC{alarm?}
    VLM[Vision confirm]
    UNC[Uncle persona<br/>commentary + stats]
    DB[(hunt.sqlite<br/>encounters, verdicts)]
    API --> DET --> DEC
    DEC -- no --> DB
    DEC -- yes --> VLM --> UNC
    DB --> UNC
  end

  subgraph CP[Fly control plane]
    GW[Sprites gateway]
  end

  SLACK[Slack channel<br/>family]

  EDGE -->|clip bundle ~every 45 s| API
  API -->|verdict: continue / hold| EDGE
  VLM -->|via GW| GW
  UNC -->|post + read reactions via GW| GW
  GW --> SLACK
  SLACK -->|reaction on alert| GW
```

## Encounter sequence

```mermaid
sequenceDiagram
  participant E as Edge relay (home)
  participant U as Uncle agent (Sprite)
  participant M as Vision model (OpenRouter connector)
  participant S as Slack (connector)
  loop every reset
    E->>E: soft reset, record encounter clip
    E->>U: POST /encounter (frames + audio, HMAC)
    U->>U: run detectors
    alt no alarm
      U-->>E: continue
    else alarm
      U-->>E: hold (do not reset)
      U->>M: frames + "is this Pokémon shiny?"
      M-->>U: yes/no + reason
      U->>S: alert with frame + uncle line
      S-->>U: reaction (yes / no)
      U-->>E: catch (stop) or continue
    end
  end
  U->>S: hourly commentary (resets, odds, mood)
```

## Safety rule carried over from the existing project

**A reset never happens while an alarm is unresolved.** The edge relay waits for an explicit verdict. On timeout or network loss it holds, it does not reset. This keeps the "resume resets the encounter" danger from the original hunt.

## Security notes

- The `/encounter` endpoint is public (the edge relay has no org token) and checks an HMAC signature with a shared secret, a timestamp, and a nonce. Unsigned requests get 401. The request size limit is 8 MB.
- The OpenRouter and Slack credentials stay in connectors. The only secret on the Sprite is the HMAC key, which can't reach any third-party service.
- The Slack connector policy allows only `chat.postMessage`, `files.uploadV2` (or the current upload flow), and `reactions.get` for one channel.

## Reuse from existing work (ideas, not code copied)

- `switch-shiny-hunt`: detector design, encounter timing, target configs, Pico firmware (the hardware side is prior work and is disclosed as such in the README).
- The new code this week: the edge relay protocol, the Sprite agent, the connectors, the uncle persona.
