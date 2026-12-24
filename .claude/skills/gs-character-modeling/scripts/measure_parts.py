"""Measure every part of a drawing from one short stroke per part and view.

python -B measure_parts.py STROKES.json OUT

STROKES.json: {"sheet": "sheet.png", "front": {"crop": [l,t,r,b], "strokes": {"boot_R": [[[220,285],[220,312]]]}},
"side": {"crop": [..], "origin": 494, "facing": -1, "strokes": {..}}, "back": {..},
"volumes": {"hair": {"parts": ["bangs","hair_side","hair_back"]}},
"leaning": {"hat_body": {"parts": ["hat","band","brim"], "along": "brim"}}}
volumes: the outside of several parts together, for guides. front and back need origin, the image x of the middle of the body.
OUT gets parts.json (rows, colors, hidden edges), a mask per volume and view, and one picture per view to check.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared.drawing_parts import read, strangers, upright
from shared.masses import loosens, pooled, volume
from shared.size_report import rgb, solid


def inked(cfg, image):
    mask = image[...,3]>127
    if "background" in cfg:
        mask &= np.abs(image[...,:3].astype(float)-rgb(cfg["background"])).sum(2)>cfg.get("threshold",40)
    return mask


def paper(cfg, image):
    """The background, also inside loops of hair. A white shine on the hair is a thin line and stays."""
    blank = ~inked(cfg,image)
    label,_ = nd.label(blank)
    wide = np.unique(label[nd.binary_erosion(blank,np.ones((3,3)))])
    return blank&np.isin(label,wide[wide>0])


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
    paper_mask = paper(cfg,image) if cfg.get("volumes") else None
    if paper_mask is not None:
        Image.fromarray(np.uint8(paper_mask)*255).save(a.output/"paper.png")
    for name,spec in cfg.get("volumes",{}).items():
        unknown = set(spec["parts"])-{n for s in views.values() for n in s["strokes"]}
        if unknown:
            raise ValueError(f"volume {name}: no strokes for {sorted(unknown)}")
        parts[name] = {}
        for v,label in labels.items():
            one,n = pooled(label,list(views[v]["strokes"]),spec["parts"])
            if n:
                # Paper between the tips is not hair.
                Image.fromarray(np.uint8((one==n)&~paper_mask)*255).save(a.output/f"{name}_{v}.png")
        if {"front","side"}<=set(views):
            parts[name]["rows"] = volume(labels,views,spec["parts"],a.tolerance,{v:inked(cfg,image) for v in labels})
            if "back" in labels:
                one,n = pooled(labels["back"],list(views["back"]["strokes"]),spec["parts"])
                end = loosens((one==n)&inked(cfg,image)) if n else None
                if end is not None:
                    parts[name]["guide"] = volume(labels,views,spec["parts"],a.tolerance,{v:inked(cfg,image) for v in labels},tips=True)
                    print(f"{name}: below y {end} it falls apart into single tips, so its rows end there. Measure the tips with measure_locks.py, from inside the mass to the point")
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
