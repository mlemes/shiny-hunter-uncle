import os
DATA_DIR = os.environ.get("SHINY_DATA_DIR")
if not DATA_DIR:
    raise SystemExit("SHINY_DATA_DIR is required for the old train/test split and YouTube-derived clips")
import sys,glob,os
sys.argv=[sys.argv[0]]
src=open("v3v4/compare.py").read().split("clips = []")[0]
exec(src)
import numpy as np, cv2
from sprite.judge import SwitchbotDetectorAdapter
dets={k:SwitchbotDetectorAdapter.from_checkpoint(N+f"/sparkle_{k}.pt",threads=4) for k in ("v3","v4")}
for d in dets.values(): d.warm()
C=S+"/clips_rgb/"
clips=[(n,jpgs(C+n)) for n in ("bdsp_gastly__not_shiny__114_190326_2",)]
clips+=[(os.path.basename(p)[:-8],npyzst(p)) for p in sorted(glob.glob(S+"/v5/clips/*.npy.zst"))]
def runs(p,t):
    out=[];s=None
    for i,v in enumerate(list(p)+[0]):
        if v>=t and s is None: s=i
        if v<t and s is not None: out.append((s,i-1)); s=None
    return out
for n,fr in clips:
    print("==",n,len(fr))
    for k,d in dets.items():
        p=np.array(list(d.impl.score_fn(fr)))
        np.save(f"why/{n}_{k}.npy",p)
        print(f" {k} peak {p.max():.2f}@{p.argmax()}  >=0.5 {runs(p,0.5)}  >=0.14 {runs(p,0.14)}")
    for i in range(0,len(fr),8):
        open(f"why/{n}_{i:03d}.jpg","wb").write(fr[i])
