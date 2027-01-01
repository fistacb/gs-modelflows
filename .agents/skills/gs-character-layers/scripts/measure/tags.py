"""Name what each figure shows with the WD14 tagger, on the CPU. Usage: python tags.py figures.json tags.json --model DIR"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from PIL import Image

p = argparse.ArgumentParser(); p.add_argument("figures",type=Path); p.add_argument("out",type=Path)
p.add_argument("--model",type=Path,required=True,help="folder with wd-*.onnx and its .csv")
a = p.parse_args()
import onnxruntime as ort
net = sorted(a.model.glob("*.onnx"))[0]
names = [r["name"] for r in csv.DictReader(net.with_suffix(".csv").open(encoding="utf8"))]
run = ort.InferenceSession(str(net),providers=["CPUExecutionProvider"])
size = run.get_inputs()[0].shape[1]
cfg = json.loads(a.figures.read_text(encoding="utf8"))
im = Image.open(a.figures.parent/cfg["sheet"]).convert("RGB")
back = tuple(int(cfg["background"][i:i+2],16) for i in (0,2,4))
out = {}
for k in cfg["figures"]:
    pic = im.crop(cfg[k]["crop"]); n = max(pic.size)
    sq = Image.new("RGB",(n,n),back); sq.paste(pic,((n-pic.width)//2,(n-pic.height)//2))
    x = np.asarray(sq.resize((size,size),Image.Resampling.BICUBIC),np.float32)[None,:,:,::-1]
    s = run.run(None,{run.get_inputs()[0].name:x})[0][0]
    out[k] = {names[i]:round(float(s[i]),3) for i in np.argsort(-s) if s[i]>.1}
    print(k,{t:v for t,v in list(out[k].items())[:70]},flush=True)
a.out.write_text(json.dumps(out,indent=1),encoding="utf8")
