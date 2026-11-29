"""Evaluate v3/v4/v5: old rule (json tau/r, raw frames, whole clip) and Sprite rule (JPEG, strict OR relaxed 0.14/12, window)."""
import sys, os, io, csv, json, glob, subprocess, hashlib
from pathlib import Path

DATA_DIR = os.environ.get("SHINY_DATA_DIR")
if not DATA_DIR:
    raise SystemExit("SHINY_DATA_DIR is required for the old train/test split and YouTube-derived clips")
import numpy as np, cv2
PRIOR = str(Path(__file__).resolve().parents[1] / "vendor" / "switch-shiny-hunt")
PROJ = str(Path(__file__).resolve().parents[1])
SP = DATA_DIR
W = Path(SP) / "v5"
os.environ["SPARKLE_NET_DIR"] = PRIOR + "/switchbot/detectors/sparkle"
sys.path.insert(0, PRIOR); sys.path.insert(0, PROJ)
from switchbot.detectors.sparkle import sparkle, nn_metrics
from sprite.sparkle_torch import make_score_fn
from sprite.sparkle import longest_run
N = os.path.join(DATA_DIR, "nn")
MODELS = {"v3": f"{N}/sparkle_v3.pt", "v4": str(Path(__file__).resolve().parents[1] / "models" / "sparkle_v4.pt"), "v5e1": str(W / "sparkle_v5e1.pt"), "v5e2": str(W / "sparkle_v5e2.pt"), "v5e3": str(W / "sparkle_v5e3.pt")}
HELD = sys.argv[1]  # held-out new clip path (npy.zst)
CACHE = W / "cache"; CACHE.mkdir(exist_ok=True)

def zload(p):
    return np.load(io.BytesIO(subprocess.run(["zstd", "-dc", p], capture_output=True, check=True).stdout))
def jpgdir(d):
    return np.stack([cv2.imread(f) for f in sorted(glob.glob(d + "/*.jpg"))])
def to_jpeg(clip, q):
    return [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes() for f in clip]

# (name, group, label, sprite_window, loader, jpeg_q or None(already jpeg), intervals)
items = []
rows = list(csv.DictReader(open(f"{N}/dataset_v4/splits.csv")))
for r in rows:
    if r["split"] != "test": continue
    t = np.load(f"{N}/dataset_v4/targets/{r['clip']}.npy")
    iv = nn_metrics._runs(t == 1, 0.5)  # intervals of target==1
    iv = [(int(a), int(b)) for a, b in iv]
    own = r["dir"] == "own"
    items.append((r["clip"], "test-own" if own else ("test-shiny" if iv else "test-normal"),
                  "shiny" if iv else "normal", (240, 389) if own else None,
                  (lambda p=f"{N}/public/{r['dir']}/{r['clip']}.npy.zst": zload(p)), 90, iv))
for n in ["bdsp_gastly__not_shiny__114_190326_2", "bdsp_gastly__not_shiny__114_190326_5"]:
    items.append((n, "gastly-old", "normal", (0, 120), (lambda d=f"{SP}/clips_rgb/{n}": jpgdir(d)), 0, []))
items.append((Path(HELD).name.split(".")[0], "gastly-heldout", "normal", (0, 120), (lambda: zload(HELD)), 85, []))

nets = {k: sparkle.load(Path(p)) for k, p in MODELS.items()}
sfn = {k: make_score_fn(p, threads=4) for k, p in MODELS.items()}
meta = {k: json.load(open(Path(p).with_suffix(".json"))) for k, p in MODELS.items()}

res = {k: [] for k in MODELS}
for name, grp, lab, win, loader, q, iv in items:
    clip = loader()
    jp = to_jpeg(clip, q) if q else to_jpeg(clip, 95)  # q==0: already decoded jpgs; re-encode near-losslessly
    if q == 0: jp = [open(f, "rb").read() for f in sorted(glob.glob(f"{SP}/clips_rgb/{name}/*.jpg"))]
    for k in MODELS:
        key = hashlib.md5(f"{k}{name}{os.path.getmtime(MODELS[k])}".encode()).hexdigest()
        cp = CACHE / f"{key}.npz"
        if cp.exists():
            z = np.load(cp); praw, pjpg = z["raw"], z["jpg"]
        else:
            praw = sparkle.score(nets[k], clip); pjpg = np.array(sfn[k](jp), dtype=np.float32)
            np.savez(cp, raw=praw, jpg=pjpg)
        tau, r = meta[k]["tau"], meta[k]["r"]
        old_fire = nn_metrics.fires(praw, tau, r)
        old_found = nn_metrics.events_found(praw, iv, tau, r) if iv else 0
        lo, hi = (0, len(pjpg) - 1) if win is None else (max(win[0], 0), min(win[1], len(pjpg) - 1))
        wp = pjpg[lo:hi + 1]
        strict = longest_run(wp, 0.5) >= 12; relaxed = longest_run(wp, 0.14) >= 12
        res[k].append(dict(name=name, grp=grp, lab=lab, n=len(clip), old_peak=float(praw.max()), old_alarm=bool(old_fire if not iv else old_found > 0),
                           sp_peak=float(wp.max()), strict=strict, relaxed_only=(relaxed and not strict), sprite=strict or relaxed))
    print(name, grp, {k: ("A" if res[k][-1]["sprite"] else "-") + ("o" if res[k][-1]["old_alarm"] else "-") + f" {res[k][-1]['sp_peak']:.2f}" for k in MODELS}, flush=True)
json.dump(res, open(W / "eval_results.json", "w"), indent=1)

def summ(k, grps, lab, field):
    rs = [x for x in res[k] if x["grp"] in grps and x["lab"] == lab]
    return sum(x[field] for x in rs), len(rs)
print("\nmodel | test shiny recall old/sprite | test normal FA old/sprite | gastly old2 FA old/sprite | heldout FA old/sprite")
for k in MODELS:
    a = summ(k, {"test-shiny"}, "shiny", "old_alarm"); b = summ(k, {"test-shiny"}, "shiny", "sprite")
    c = summ(k, {"test-normal", "test-own"}, "normal", "old_alarm"); d = summ(k, {"test-normal", "test-own"}, "normal", "sprite")
    e = summ(k, {"gastly-old"}, "normal", "old_alarm"); f = summ(k, {"gastly-old"}, "normal", "sprite")
    g = summ(k, {"gastly-heldout"}, "normal", "old_alarm"); h = summ(k, {"gastly-heldout"}, "normal", "sprite")
    print(k, f"| {a[0]}/{a[1]} {b[0]}/{b[1]} | {c[0]}/{c[1]} {d[0]}/{d[1]} | {e[0]}/{e[1]} {f[0]}/{f[1]} | {g[0]}/{g[1]} {h[0]}/{h[1]}")
