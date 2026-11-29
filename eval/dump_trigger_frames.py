import sys,glob,os
from pathlib import Path
DATA_DIR = os.environ.get("SHINY_DATA_DIR")
if not DATA_DIR:
    raise SystemExit("SHINY_DATA_DIR is required for the old train/test split and YouTube-derived clips")
src=(Path(__file__).resolve().parent / "compare_v3_v4.py").read_text().split("clips = []")[0]
exec(src, globals())
import numpy as np
from PIL import Image, ImageDraw
OUT=str(Path(__file__).resolve().parent / "trigger-frames"); os.makedirs(OUT,exist_ok=True)
C=str(Path(__file__).resolve().parents[1] / "replay" / "clips")+"/"
clips=[(n,jpgs(C+n)) for n in ("bdsp_gastly__not_shiny__114_190326_2","bdsp_gastly__not_shiny__114_190326_5")]
clips+=[(os.path.basename(p)[:-8],npyzst(p)) for p in sorted(glob.glob(S+"/v5/clips/*.npy.zst"))]
for n,fr in clips:
    pf=f"why/{n}_v4.npy"
    if not os.path.exists(pf): continue
    p=np.load(pf); hit=[i for i,v in enumerate(p) if v>=0.14]
    d=f"{OUT}/{n}"; os.makedirs(d,exist_ok=True)
    for i in hit: open(f"{d}/f{i:03d}_p{p[i]:.2f}.jpg","wb").write(fr[i])
    # contact sheet with score labels
    cols=8; rows=max(1,(len(hit)+cols-1)//cols); sh=Image.new("RGB",(cols*240,rows*135),(20,20,20)); dr=ImageDraw.Draw(sh)
    for j,i in enumerate(hit):
        import io; im=Image.open(io.BytesIO(fr[i])).convert("RGB").resize((240,135)); x,y=(j%cols)*240,(j//cols)*135
        sh.paste(im,(x,y)); dr.rectangle((x,y,x+92,y+14),fill=(0,0,0)); dr.text((x+2,y+1),f"#{i} p={p[i]:.2f}",fill=(255,220,0) if p[i]>=0.5 else (255,255,255))
    if hit: sh.save(f"{OUT}/{n}__sheet.jpg",quality=90)
    print(n,len(hit),"frames >=0.14", "max",round(float(p.max()),2))
