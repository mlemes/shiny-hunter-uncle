"""Record N Gastly encounters locally (no upload). Frames: BGR uint8 (T,180,320,3) as npy.zst."""
import os, sys, time, subprocess
from pathlib import Path
import numpy as np, cv2
PRIOR = str(Path(__file__).resolve().parents[1] / "vendor" / "switch-shiny-hunt")
PROJ = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, PRIOR); sys.path.insert(0, PROJ)
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "clips"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
from switchbot.control.controller import SwitchController
from switchbot.control.steps import load_steps, play
from switchbot.detectors.menu_cue import battle_started, load_profile, text_box_open
from switchbot.methods.menu_flee import flee_by_cue
from edge.live import CvFeed
from edge.walk import WalkController, ClipRecorder
steps = load_steps(Path(PRIOR) / "targets/bdsp_gastly/buttons.csv")
profile = load_profile(Path(PRIOR) / "games/bdsp.json")
pad = SwitchController(source="hunt")
feed = CvFeed(0); feed.start()
ctl = WalkController(pad, feed, steps,
    in_battle=lambda f: battle_started(f, profile) or text_box_open(f, profile),
    flee=lambda grab: flee_by_cue(pad, grab, profile),
    play_step=lambda s: play(pad, (s,)))
rec = ClipRecorder(ctl, feed, encode=lambda f: f, target="bdsp_gastly")
OUT.mkdir(parents=True, exist_ok=True)
try:
    for n in range(1, N + 1):
        t0 = time.monotonic()
        ctl.soft_reset()
        b = rec.record(n)
        clip = np.stack(b.frames)
        stem = f"gastly_v5_{time.strftime('%Y%m%d_%H%M%S')}_{n:02d}"
        np.save(OUT / f"{stem}.npy", clip)
        subprocess.run(["zstd", "-q", "-f", "--rm", str(OUT / f"{stem}.npy"), "-o", str(OUT / f"{stem}.npy.zst")], check=True)
        for k in (0, 60, 120, 151):
            cv2.imwrite(str(OUT / f"{stem}_{k:03d}.jpg"), clip[k])
        print(f"enc={n} {stem} shape={clip.shape} seconds={time.monotonic()-t0:.1f}", flush=True)
    # leave the battle: flee the last one
    time.sleep(1)
    ok = flee_by_cue(pad, lambda: feed.latest_full(), profile)
    print("final flee", ok, flush=True)
finally:
    try: pad.neutral()
    except Exception as e: print("neutral", e)
    try: pad.close()
    except Exception: pass
    feed.stop()
