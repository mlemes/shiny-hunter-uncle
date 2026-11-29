"""One epoch (200 steps) of v4 -> v5 on the given new normal clips, v4 hyperparameters."""
import os, sys, json, subprocess, io, importlib.util, glob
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
N = os.path.join(DATA_DIR, "nn")
train_files = sys.argv[1:]
def load(p):
    return np.load(io.BytesIO(subprocess.run(["zstd", "-dc", p], capture_output=True, check=True).stdout))
clips = []
for p in train_files:
    c = load(p); clips.append((Path(p).name, c, np.zeros(len(c), np.int8))); print("train clip", p, c.shape)
meta = json.load(open(f"{N}/sparkle_v4.json"))
torch.manual_seed(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = sn.SparkleNet(k=meta["k"], stem_maxpool=meta["stem_maxpool"], pretrained=False)
model.load_state_dict(torch.load(f"{N}/sparkle_v4.pt", map_location="cpu")); model.to(dev).train()
opt = torch.optim.AdamW([{"params": list(model.backbone_parameters()), "lr": 1e-4},
                         {"params": list(model.head_parameters()), "lr": 1e-3}], weight_decay=1e-4)
amp = dev.type == "cuda"; scaler = torch.amp.GradScaler(enabled=amp)
steps = 200
data = nt.WindowDataset(clips, meta["window"], steps, seed=0)
run = 0.0; first = []
for i in range(steps):
    frames, tg = data[i]
    with torch.autocast(dev.type, enabled=amp):
        logits, _ = model(frames.to(dev))
    loss = sn.focal_loss(logits.float(), tg.to(dev))
    opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    run += float(loss.detach())
    if i in (0, 49, 99, 149, 199): print(f"step {i+1} loss {float(loss.detach()):.5f}", flush=True)
print(f"epoch 1/1 train_loss {run/steps:.5f}")
torch.save(model.state_dict(), W / "sparkle_v5.pt")
side = dict(meta, version="v5", epochs=1, best_epoch=1, parent="v4",
            note="v4 fine-tuned 1 epoch (200 steps, v4 hyperparameters) on 4 new Gastly normal clips only; val not recomputed",
            train_clips=[Path(p).name for p in train_files])
side.pop("val", None)
(W / "sparkle_v5.json").write_text(json.dumps(side, indent=2))
print("saved", W / "sparkle_v5.pt")
