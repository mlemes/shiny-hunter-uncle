# Demo video shot list (target 85 s)

Show real hardware, label anything replayed. Terminal left, Slack right, Switch screen picture-in-picture (HDMI capture preview or a phone shot).

| t (s) | Shot | Voice-over / caption |
|---|---|---|
| 0-8 | Phone shot: Switch, Pico on a breadboard, capture dongle, PC. Title card "Shiny Hunter Uncle". | "My Switch resets Pokemon all day. My uncle judges it." |
| 8-18 | Architecture diagram (README ASCII or ARCHITECTURE mermaid). Highlight: hardware stays home, judgement runs on a Sprite. | "A Sprite can't touch USB, so the edge records, the Sprite thinks." |
| 18-35 | Terminal: `python -m edge.live --max-encounters 10`. Cut between the log lines (`enc=N verdict=continue seconds=..`) and the Switch screen: walking, battle flash, Gastly intro, flee. | "Walk until a wild battle, record the intro, flee, repeat. Every clip is HMAC-signed to the Sprite." |
| 35-50 | Sprite side: `sprite exec ... sqlite3 ... select seq, alarm, score` rows (3-7 s per clip), then the confirm rejecting a SparkleNet false alarm (6 of 10). | "SparkleNet false-alarms on Gastly; a vision model through the Sprites gateway says no. The Sprite holds no keys." |
| 50-70 | Replay of a saved shiny clip (caption REPLAY) posted through `edge` to the Sprite: Slack alert with a frame, uncle commentary, edge terminal stuck on `hold`. | "A shiny alarm freezes the reset loop." |
| 70-80 | In Slack, add the tada reaction; terminal shows `catch`, controller neutral, the uncle celebrates. | "Only a human reaction releases it." |
| 80-85 | End card: repo, "10 live encounters, mean 32 s, never saves the game". | |

Before shooting: a replay needs a saved shiny arceus clip pushed through `/encounter` (not done yet, see STATUS.md open items); the live hunt segment is real.
