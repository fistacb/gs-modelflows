"""Measure locks of hair, ribbons or tails along center lines drawn by eye.

python -B measure_locks.py LOCKS.json OUT

LOCKS.json: {"image": "front.png", "match": [[[x,y in the design],[x,y in the image]], ..],
"parts": {"hair_front": [{"path": [[527,88],[505,112],[500,183]]}], "hair_loops": [{"path": [..], "depth": [-20,-34]}]},
"other": {"face": [[[520,200],[533,135]]], "ribbon": [[[..]]]}}
The image may show another view: "view": "side" with "facing" (-1 when the face looks left) and "origin" (image x of
depth 0), or "view": "back" with "origin" (image x of the middle) and "center" (x of the middle in the design).
Match points of a side view are [depth, y]. "both": true copies a side view to the other side of the head.
A lock of the front view that the side view shows too: give "side_path", its middle line there, and the setting
"side": {"origin":..,"facing":..}. Its depth is then measured, not taken from the shape of the head.
A path runs from root to tip along the middle of a lock. "hidden" lists the points from the root to where the lock
comes out below a hat or another lock. Locks fan out from the parting: the root gets half of the first measured width. depth covers hidden and path together. other marks what is not hair.
OUT gets locks.json (path and width of every lock in design pixels) and locks.png to check.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared.closeup import fit
from shared.drawing_parts import divide, trace
from shared.size_report import rgb


def join(root, center, width):
    """Lead a lock from its hidden root to where it is first seen at full width.

    What covers the root also cuts the first measured points, so they are too narrow and off the middle."""
    full = int(np.argmax(width[:3]))
    path = np.r_[root,center[full:]]
    along = np.r_[0,np.cumsum(np.linalg.norm(np.diff(path[:len(root)+1],axis=0),axis=1))]
    return path,np.r_[(.5+.5*along[:-1]/max(along[-1],1e-9))*width[full],width[full:]]


def main():
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("locks",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--points",type=int,default=8,help="path points per lock")
    a = ap.parse_args()
    # Old output must not stay if this run stops on an error.
    (a.output/"locks.json").unlink(missing_ok=True)
    cfg = json.loads(a.locks.read_text(encoding="utf-8-sig"))
    with Image.open(a.locks.parent/cfg["image"]) as im:
        image = np.array(im.convert("RGBA"))
    if (image[...,3]>250).all() and "background" not in cfg:
        cfg["background"] = "%02x%02x%02x"%tuple(np.median(image[0],axis=0)[:3].astype(int))
    view = cfg.get("view","front")
    if view not in ("front","side","back"):
        raise ValueError("view: front, side or back")
    # Seen from behind or facing left, x runs the other way. Turn the picture around, then it reads like the front.
    flip = view=="back" or view=="side" and cfg["facing"]==-1
    turn = lambda x: image.shape[1]-1-x if flip else x
    if flip:
        image = image[:,::-1].copy()
        for group in (*cfg["parts"].values(),):
            for spec in group:
                for key in ("path","hidden"):
                    if key in spec:
                        spec[key] = [[turn(p[0]),p[1]] for p in spec[key]]
        cfg["other"] = {n:[[[turn(p[0]),p[1]] for p in s] for s in ls] for n,ls in cfg.get("other",{}).items()}
        if "match" in cfg:
            cfg["match"] = [[d,[turn(p[0]),p[1]]] for d,p in cfg["match"]]
    if view!="front" and "match" not in cfg:
        zero = cfg["center"] if view=="back" else 0
        # Two points at the scale of the design fix the shift.
        cfg["match"] = [[[zero,0],[turn(cfg["origin"]),0]],[[zero,100],[turn(cfg["origin"]),100]]]
    k,move,_ = fit(cfg["match"]) if "match" in cfg else (1.,np.zeros(2),None)
    lines = [(part,n,np.asarray(s["path"],float)) for part,ls in cfg["parts"].items() for n,s in enumerate(ls)]
    every = np.concatenate([p for _,_,p in lines])
    margin = int(np.ptp(every,axis=0).max()*.2)+4
    l,t = np.maximum(every.min(0)-margin,0).astype(int)
    r,b = np.minimum(every.max(0)+margin,[image.shape[1],image.shape[0]]).astype(int)
    crop = image[t:b,l:r]
    strokes = {f"{part} {n}":[(p-[l,t]).tolist()] for part,n,p in lines}
    for name,ls in cfg.get("other",{}).items():
        # Only the part near the hair matters. Marks may run past it.
        near = []
        for s in ls:
            q = np.asarray(s,float)-[l,t]
            q = np.concatenate([np.linspace(u,v,int(np.ceil(np.abs(v-u).max()))+1) for u,v in zip(q,q[1:])]) if len(q)>1 else q
            inside = ((q>=0)&(q<=[r-l-1,b-t-1])).all(1)
            near += [run.tolist() for run in np.split(q,np.flatnonzero(np.diff(inside.astype(int)))+1) if ((run[0]>=0)&(run[0]<=[r-l-1,b-t-1])).all()]
        if near:
            strokes[f"other {name}"] = near
    # Holes stay open: the background shows through loops.
    figure = crop[...,3]>127
    if "background" in cfg:
        figure &= np.abs(crop[...,:3].astype(float)-rgb(cfg["background"])).sum(2)>cfg.get("threshold",40)
    label = divide(crop,figure,strokes)
    big = max(1,round(1500/max(crop.shape[:2])))
    out = Image.fromarray(crop[...,:3]).resize((crop.shape[1]*big,crop.shape[0]*big),Image.BICUBIC)
    pen = ImageDraw.Draw(out)
    found = {part:[] for part in cfg["parts"]}
    for i,(part,n,p) in enumerate(lines,1):
        center,width = trace(label==i,p-[l,t],a.points,(label>0)&(label<=len(lines))&(label!=i))
        spec = cfg["parts"][part][n]
        if spec.get("hidden"):
            root = np.asarray(spec["hidden"],float)-[l,t]
            center,width = join(root,center,width)
        path = (center+[l,t]-move)/k
        if "side_path" in spec:
            if view!="front" or not {"origin","facing"}<=set(cfg.get("side",{})):
                raise ValueError(f"{part} {n}: side_path belongs to the front view and needs side: origin and facing")
            q = np.asarray(spec["side_path"],float)
            q = q[np.argsort(q[:,1])]
            path = np.c_[path,(np.interp(path[:,1],q[:,1],q[:,0])-cfg["side"]["origin"])*cfg["side"]["facing"]]
        elif "depth" in spec:
            along = np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
            along /= along[-1]
            path = np.c_[path,np.interp(along,np.linspace(0,1,len(spec["depth"])),spec["depth"])]
        one = dict(path=path.round(2).tolist(),width=(width/k).round(2).tolist())
        if view=="back":
            one["side"] = "back"
        elif view=="side":
            one["side"] = "right" if cfg["facing"]==-1 else "left"
            if cfg.get("both"):
                found[part].append({**one,"side":"left" if one["side"]=="right" else "right"})
        found[part].append(one)
        q = (center+.5)*big
        for color,more in (("black",3),("yellow",0)):
            pen.line([tuple(v) for v in q],fill=color,width=2+more)
        for v,w in zip(q,width*big/2):
            pen.ellipse([v[0]-w-1,v[1]-w-1,v[0]+w+1,v[1]+w+1],outline="black",width=3)
            pen.ellipse([v[0]-w,v[1]-w,v[0]+w,v[1]+w],outline="cyan")
        pen.text(tuple(q[len(q)//2]),f"{part} {n}",fill="white",stroke_fill="black",stroke_width=2,font_size=12)
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/"locks.json").write_text(json.dumps(found,indent=1),encoding="utf8")
    from measured_design import record
    record(a.output/"locks.json", a.locks, a.locks.parent/cfg["image"])

    out.save(a.output/"locks.png")
    print(sum(map(len,found.values())),"locks measured")
    if flip:
        print("locks.png shows the drawing turned around, left to right")


if __name__ == "__main__":
    main()
