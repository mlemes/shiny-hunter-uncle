import os
DATA_DIR = os.environ.get("SHINY_DATA_DIR")
if not DATA_DIR:
    raise SystemExit("SHINY_DATA_DIR is required for the old train/test split and YouTube-derived clips")
import os, sys, io, glob, subprocess, shutil, tempfile
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["SPARKLE_NET_DIR"] = str(Path(__file__).resolve().parents[1] / "vendor" / "switch-shiny-hunt" / "switchbot" / "detectors" / "sparkle")
from sprite.judge import Evidence, SwitchbotDetectorAdapter
S = DATA_DIR
N = os.path.join(DATA_DIR, "nn")
def jpgs(d): return [open(f, "rb").read() for f in sorted(glob.glob(d + "/*.jpg"))]
def npyzst(p):  # stored BGR uint8 (T,180,320,3) -> JPEG bytes like the Sprite gets
    raw = subprocess.run(["zstd", "-dc", p], capture_output=True, check=True).stdout
    a = np.load(io.BytesIO(raw))
    return [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() for f in a]
clips = []  # (name, label, window, frames_fn, source)
C = str(Path(__file__).resolve().parents[1] / "replay" / "clips") + "/"
for n, lab, w in [("bdsp_arceus__shiny__21_094113_31","shiny",(240,389)),("bdsp_arceus__not_shiny__0_213721_266","normal",(240,389)),
    ("bdsp_arceus__not_shiny__8_145240_470","normal",(240,389)),("bdsp_gastly__not_shiny__114_190326_2","normal",(0,120)),("bdsp_gastly__not_shiny__114_190326_5","normal",(0,120))]:
    clips.append((n, lab, w, (lambda d=C+n: jpgs(d)), "given"))
for n in ["bdsp_arceus_20260928_194705_01","bdsp_arceus_20260928_210729_01","bdsp_arceus_20260928_210729_03","bdsp_arceus_20260929_235534_01"]:
    clips.append((n, "normal", (240,389), (lambda p=f"{N}/public/own/{n}.npy.zst": npyzst(p)), "own test"))
for n, lab in [("69IoOzDQArw_01","shiny"),("j_9h4hLp31w_03","shiny"),("nA8vLTmqp5M_00","shiny"),("2nBxyjAg6cg_00","shiny"),("j_9h4hLp31w_01","normal"),("ldF7u003KHA_01","normal")]:
    clips.append((n, lab, None, (lambda p=f"{N}/public/{n.rsplit('_',1)[0]}/{n}.npy.zst": npyzst(p)), "public test"))
models = {"v3": N+"/sparkle_v3.pt", "v4": str(Path(__file__).resolve().parents[1] / "models" / "sparkle_v4.pt")}
dets = {k: SwitchbotDetectorAdapter.from_checkpoint(p, threads=4) for k, p in models.items()}
# v4 strict-only variant (json has no relaxed tau)
dets["v4strict"] = SwitchbotDetectorAdapter.from_checkpoint(models["v4"], tau_relaxed=2.0, threads=4)
for k in dets: dets[k].warm()
from sprite.sparkle import SparkleImpl
res = {k: [] for k in dets}
print("clip | label | win | " + " | ".join(dets))
for n, lab, w, fn, src in clips:
    fr = fn(); row = []
    for k, d in dets.items():
        d.impl.window = w
        v = d.judge(Evidence(frames=fr, audio_wav=b""))
        res[k].append((lab, v.alarm)); row.append(f"{v.score:.2f}/{'ALARM' if v.alarm else 'no'} ({v.reason.split()[0:3][1]})")
    print(f"{n} | {lab} | {w} | n={len(fr)} | " + " | ".join(row), flush=True)
for k, r in res.items():
    print(k, "shiny caught", sum(a for l, a in r if l=="shiny"), "/", sum(l=="shiny" for l,_ in r), "false alarms", sum(a for l,a in r if l=="normal"), "/", sum(l=="normal" for l,_ in r))
