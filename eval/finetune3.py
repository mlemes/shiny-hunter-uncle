"""v4 -> v5b: full v4 train split + black/transition negatives from new Gastly clips 02-04 (frames 18-57 + 24 black pad = 64 frames), 1 epoch x 200 steps."""
import sys, json, io, csv, importlib.util, subprocess, gc
from pathlib import Path

DATA_DIR = os.environ.get("SHINY_DATA_DIR")
if not DATA_DIR:
    raise SystemExit("SHINY_DATA_DIR is required for the old train/test split and YouTube-derived clips")
import numpy as np, torch
PRIOR = str(Path(__file__).resolve().parents[1] / "vendor" / "switch-shiny-hunt")
sys.path.insert(0, PRIOR)
spec = importlib.util.spec_from_file_location("nn_train", str(Path(DATA_DIR) / "pipelines" / "11_nn_train.py"))
nt = importlib.util.module_from_spec(spec); spec.loader.exec_module(nt)
sn = nt.sn
W = Path(__file__).parent
N = Path(os.path.join(DATA_DIR, "nn"))
DS, ROOT = N / "dataset_v4", N / "public"
new = sys.argv[1:]
meta = json.load(open(N / "sparkle_v4.json"))
train = nt.load_split(DS, ROOT, "train")
print("train clips from split:", len(train), flush=True)
for p in new:
    c = np.load(io.BytesIO(subprocess.run(["zstd", "-dc", p], capture_output=True, check=True).stdout))
    seg = c[18:58]                      # striped wipe -> black (frames 18-57)
    pad = np.repeat(c[40:41], 24, axis=0)  # pure-black frames to reach the 64-frame window
    assert pad.mean() < 1, pad.mean()
    b = np.concatenate([seg, pad])
    train.append(("black_" + Path(p).name, b, np.zeros(len(b), np.int8)))
print("train clips total:", len(train), "frames", sum(len(c[1]) for c in train), flush=True)
val_rows = [r for r in csv.DictReader(open(DS / "splits.csv")) if r["split"] == "val"]

def val_eval(model, dev):
    model.eval(); w = kept = found = events = alarms = normal = 0
    w = 0.0
    for r in val_rows:
        clip = np.asarray(nt.sf.load_clip(ROOT / r["dir"] / f"{r['clip']}.npy.zst"))
        t = np.load(DS / "targets" / f"{r['clip']}.npy")
        logits = nt.predict(model, clip, dev)
        tg = torch.from_numpy(np.asarray(t).astype(np.int64))
        n = int(((tg == 0) | (tg == 1)).sum())
        w += float(sn.focal_loss(logits, tg)) * n; kept += n
        f, e, a = nt.clip_metrics(torch.sigmoid(logits).numpy(), np.asarray(t))
        found += f; events += e; alarms += a; normal += (e == 0)
        del clip
    return {"loss": w / kept, "event_recall": found / events, "events": events,
            "false_alarm_clips": alarms, "normal_clips": normal, "clips": len(val_rows)}

dev = torch.device("cuda")
torch.manual_seed(0)
model = sn.SparkleNet(k=meta["k"], stem_maxpool=meta["stem_maxpool"], pretrained=False)
model.load_state_dict(torch.load(N / "sparkle_v4.pt", map_location="cpu")); model.to(dev)
opt = torch.optim.AdamW([{"params": list(model.backbone_parameters()), "lr": 1e-4},
                         {"params": list(model.head_parameters()), "lr": 1e-3}], weight_decay=1e-4)
scaler = torch.amp.GradScaler(enabled=True)
steps = 200
data = nt.WindowDataset(train, meta["window"], steps, seed=0)
counts = {}
class CR:
    def __init__(s, r): s.r = r
    def __getattr__(s, a): return getattr(s.r, a)
    def choice(s, seq):
        x = s.r.choice(seq)
        if isinstance(x, tuple) and isinstance(x[0], str): counts[x[0]] = counts.get(x[0], 0) + 1
        return x
data.rng = CR(data.rng)
for epoch in (1,):
    model.train(); run = 0.0
    for i in range(steps):
        frames, tg = data[i]
        with torch.autocast("cuda", enabled=True):
            logits, _ = model(frames.to(dev))
        loss = sn.focal_loss(logits.float(), tg.to(dev))
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        run += float(loss.detach())
    m = val_eval(model, dev)
    print(f"epoch {epoch}/1 train_loss {run/steps:.4f} val_loss {m['loss']:.4f} recall {m['event_recall']} "
          f"false_alarm_clips {m['false_alarm_clips']}/{m['normal_clips']} (val {m['clips']} clips)", flush=True)
    torch.save(model.state_dict(), W / f"sparkle_v5b.pt")
    side = dict(meta, version="v5b", epochs=epoch, best_epoch=epoch, parent="v4", val=m,
                note="v4 + 1 epoch x 200 steps on v4 train split + 3 black-transition negative clips (Gastly 02-04 frames 18-57 + 24 black pad); tau/r inherited from v4",
                new_clips=[Path(p).name for p in new])
    (W / f"sparkle_v5b.json").write_text(json.dumps(side, indent=2))

print("black draws:", {k: v for k, v in counts.items() if k.startswith("black_")}, "of", steps, "windows")
