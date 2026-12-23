"""Measure every part of a drawing from one short stroke per part and view.

python -B measure_parts.py STROKES.json OUT

STROKES.json: {"sheet": "sheet.png", "front": {"crop": [l,t,r,b], "strokes": {"boot_R": [[[220,285],[220,312]]]}},
"side": {"crop": [..], "origin": 494, "facing": -1, "strokes": {..}}, "back": {..},
"leaning": {"hat_body": {"parts": ["hat","band","brim"], "along": "brim"}}}
OUT gets parts.json (rows, colors, hidden edges) and one picture per view to check.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared.drawing_parts import read, strangers, upright
from shared.size_report import solid


def main():
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("strokes",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--tolerance",type=float,default=1.,help="pixels the outline may differ between two rows")
    a = ap.parse_args()
    cfg = json.loads(a.strokes.read_text(encoding="utf-8-sig"))
    with Image.open(a.strokes.parent/cfg["sheet"]) as im:
        image = np.array(im.convert("RGBA"))
    if (image[...,3]>250).all() and "background" not in cfg:
        cfg["background"] = "%02x%02x%02x"%tuple(np.median(np.r_[image[0],image[-1]],axis=0)[:3].astype(int))
    views = {v:cfg[v] for v in ("front","side","back") if v in cfg}
    labels,parts = read(image,{v:solid(cfg,s,image) for v,s in views.items()},views,a.tolerance)
    for name,spec in cfg.get("leaning",{}).items():
        parts[name] = upright(labels,views,spec["parts"],spec["along"],a.tolerance)
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/"parts.json").write_text(json.dumps(parts,indent=1),encoding="utf8")
    for v,label in labels.items():
        l,t,r,b = views[v].get("crop",[0,0,label.shape[1],label.shape[0]])
        k = max(1,int(1400/max(r-l,b-t)))
        big = np.kron(label[t:b,l:r],np.ones((k,k),int))
        pic = np.array(Image.fromarray(image[t:b,l:r,:3]).resize(((r-l)*k,(b-t)*k),Image.BICUBIC))
        line = np.zeros(big.shape,bool)
        line[:-1] |= big[:-1]!=big[1:]
        line[:,:-1] |= big[:,:-1]!=big[:,1:]
        pic[line] = [255,0,80]
        out = Image.fromarray(pic)
        d = ImageDraw.Draw(out)
        for n,name in enumerate(views[v]["strokes"],1):
            y,x = np.nonzero(big==n)
            if len(x):
                i = np.argmin((x-x.mean())**2+(y-y.mean())**2)
                d.text((x[i],y[i]),name,fill="white",stroke_fill="black",stroke_width=3,anchor="mm",font_size=16)
        for s in strangers(image,label,views[v]["strokes"]):
            x,y = (s["at"][0]-l)*k,(s["at"][1]-t)*k
            d.ellipse([x-14,y-14,x+14,y+14],outline="yellow",width=4)
            print(f"{v}: something at {s['at']} looks unlike the strokes of {s['part']} ({s['pixels']} pixels). Mark it as its own part, or add a stroke there")
        out.save(a.output/f"{v}.png")
    for name,p in parts.items():
        cover = sorted({h["by"] for v in p.get("hidden",{}).values() for h in v})
        print(f"{name}: {len(p.get('rows',[]))} rows, {p.get('color')}"+(f", partly bounded by {', '.join(cover)}" if cover else ""))


if __name__ == "__main__":
    main()
