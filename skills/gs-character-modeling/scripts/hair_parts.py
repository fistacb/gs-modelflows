"""Turn the measured hair into the hair parts of a design.

python -B hair_parts.py HAIR.json OUT.json

HAIR.json: {"design": "design.json", "measured": "OUT of measure_parts.py", "left": "the same for the left view",
"volume": "hair", "beneath": "beneath", "over": ["head","cranium"], "behind": ["torso_base","blouse"], "locks": ["OUT/locks.json", ..],
"look": {"color": "d8b1a8", "shade_color": "ab7f7c"}, "strand": {"thickness": 5}, "each": {"bangs": {"thickness": 3}}}
beneath is a second volume in the strokes: the face, eyes, ear, neck and clothes, in the front and the side views.
The hair body begins behind their rear edge, height by height.
The design holds every part but the hair. over lists what the hair lies on, the face first. behind lists what it hangs behind: the body
first, then all clothes there. left, behind, locks, strand and each are optional. OUT.json must be in the folder of the design.
Read what it prints: it names every lock that it leaves out, and why.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared.hair_parts import back_bottoms, body, choose, rear_edge, table
from shared.masses import simplify
from shared.size_report import rgb
from shared.strands import SPREAD

KEYS = {"beneath","design","measured","left","volume","over","behind","locks","look","strand","each"}


def sheet_paper(design, base_dir):
    """Background mask from the projection sheet when paper.png is absent in an older measured folder."""
    proj = design["projection"]
    with Image.open(base_dir/proj["sheet"]) as im:
        rgba = np.array(im.convert("RGBA"))
    ink = rgba[...,3]>127
    if "background" in proj:
        ink &= np.abs(rgba[...,:3].astype(float)-rgb(proj["background"])).sum(2)>proj.get("threshold",40)
    blank = ~ink
    lbl,_ = nd.label(blank)
    wide = np.unique(lbl[nd.binary_erosion(blank,np.ones((3,3)))])
    return blank&np.isin(lbl,wide[wide>0])


def main():
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hair",type=Path)
    ap.add_argument("output",type=Path)
    a = ap.parse_args()
    read = lambda f: json.loads(f.read_text(encoding="utf-8-sig"))
    cfg,at = read(a.hair),a.hair.parent
    if set(cfg)-KEYS or not {"beneath","design","measured","over","look"}<=set(cfg):
        raise ValueError(f"needs beneath, design, measured, over and look. Allowed: {sorted(KEYS)}")
    if (at/cfg["design"]).parent.resolve()!=a.output.parent.resolve():
        raise ValueError("write OUT.json beside the design, so that its image paths stay right")
    design,name = read(at/cfg["design"]),cfg.get("volume","hair")
    parts = {p["id"]:p for p in design["parts"]}
    missing = set(cfg["over"]+cfg.get("behind",[]))-set(parts)
    if missing:
        raise ValueError(f"not in the design: {sorted(missing)}")
    mdir = at/cfg["measured"]
    ldir = at/cfg["left"] if "left" in cfg else None
    found = read(mdir/"parts.json")[name]
    masks = {v:mdir/f"{name}_{f}.png" for v,f in (("front","front"),("right","side"),("back","back"))}
    if ldir is not None:
        masks["left"] = ldir/f"{name}_side.png"
    masks = {v:f for v,f in masks.items() if f.is_file()}
    look = dict(bone="head",contact=0,**cfg["look"])
    link = lambda f: Path(os.path.relpath(f.resolve(),a.output.parent.resolve())).as_posix()
    look["paint"] = {"only":{v:link(f) for v,f in masks.items()},"hue":"own"}
    groups = [(k,v) for f in cfg.get("locks",[]) for k,v in read(at/f).items()]
    over = [parts[n] for n in cfg["over"]]
    step = look.get("step",design["step"])
    beneath = []
    cut = {}
    proj = design.get("projection",{})
    skull = over[1:] if len(over)>1 else over
    skull_hi = max(p["rows"][-1][0] for p in skull)
    over_bottom = max(p["rows"][-1][0] for p in over)
    for view,folder,facing in (("front",mdir,None),("right",mdir,-1),("left",ldir,1)):
        file = folder/f"{cfg['beneath']}_side.png" if view in ("right","left") and folder else (folder/f"{cfg['beneath']}_front.png" if folder else None)
        if file is not None and file.is_file() and view in proj:
            plan = proj[view]
            rule = {"mask":link(file),"origin":plan["origin"],"y":[0,skull_hi]}
            for k in ("scale","scale_y","offset_y","crop","flip"):
                if k in plan:
                    rule[k] = plan[k]
            if facing is not None:
                rule["facing"] = facing
                with Image.open(file) as im:
                    beneath.append(rear_edge(np.array(im.convert("L"))>127,plan["origin"],facing,plan.get("scale",1)))
            cut[view] = rule
    if not beneath:
        raise ValueError(f"no {cfg['beneath']}_side.png: measure what the hair lies on as a second volume")
    # Extend hair_base down to the contiguous back-hair core bottom when available, and cut the measured
    # central opening and wavy bottom silhouette through the back mask instead of chopping flat horizontally.
    src_rows = found["rows"]
    end_for_locks = src_rows[-1][0]
    back_hair_file = masks.get("back")
    if back_hair_file is not None and "back" in proj:
        bplan = proj["back"]
        with Image.open(back_hair_file) as im:
            hb_mask = np.array(im.convert("L"))>127
        paper_file = mdir/"paper.png"
        if paper_file.is_file():
            with Image.open(paper_file) as im:
                pmask = np.array(im.convert("L"))>127
        else:
            pmask = sheet_paper(design,a.output.parent)
        fig_back = ~pmask
        if "crop" in bplan:
            bl,bt,br,bb = bplan["crop"]
            cropped = np.zeros_like(fig_back)
            cropped[bt:bb,bl:br] = fig_back[bt:bb,bl:br]
            fig_back = cropped
        core_max,end_fn = back_bottoms(hb_mask,fig_back,bplan["origin"],design["frame"][0],bplan.get("scale",1))
        if core_max is not None and "guide" in found:
            gt = table(found["guide"])
            keep = gt[:,0]<=core_max
            if keep.sum()>2:
                src_rows = np.round(gt[keep][simplify(gt[keep],SPREAD*step/2)],2).tolist()
                end_for_locks = end_fn
        elif core_max is not None:
            end_for_locks = end_fn
        nohair = (~hb_mask)&pmask
        cut_file = a.output.parent/f"{name}_back_cut.png"
        Image.fromarray(np.uint8(nohair)*255).save(cut_file)
        brule = {"mask":link(cut_file),"origin":bplan["origin"],"through":True,"y":[over_bottom,src_rows[-1][0]+1]}
        for k in ("scale","scale_y","offset_y","crop","flip"):
            if k in bplan:
                brule[k] = bplan[k]
        cut["back"] = brule
    rows = body(src_rows,over,step,() if cfg.get("behind") else beneath)
    # Only add dome.top for the measured gap between the drawn hair top and the first row.
    mask_tops = []
    for v in ("front","right","back"):
        if v in masks and v in proj:
            with Image.open(masks[v]) as im:
                ys_v = np.flatnonzero((np.array(im.convert("L"))>127).any(1))
            if len(ys_v):
                p = proj[v]
                sy = p.get("scale_y",p.get("scale",1))
                mask_tops.append((float(ys_v[0])-p.get("offset_y",0))/sy)
    if mask_tops and rows[0][0]-min(mask_tops)>step:
        look.setdefault("dome",{"top":round(rows[0][0]-min(mask_tops),2)})
    behind = {"behind":{"parts":cfg["behind"],"from":skull_hi}} if cfg.get("behind") else {}
    base,guide = f"{name}_base",f"{name}_volume"
    new = [dict(look,id=base,layer="hair_under",surface="plain",rows=rows,cut=cut,**behind)]
    whole,tips,notes = choose(groups,end_for_locks)
    strand_opt = dict(cfg.get("strand",{}))
    if "projection" in design and (strand_opt.get("grooves") or any(v.get("grooves") for v in cfg.get("each",{}).values())):
        print("note: projection is set, so grooves on hair locks will double-shade them; omit grooves for clean projected hair")
    strand = dict({k:v for k,v in look.items() if k!="dome"},kind="strand",layer="hair",ends=["round","point"],**strand_opt)
    lie = [guide] if "guide" in found else [base]
    for group,end,host in ((whole,"",[*cfg["over"],base]),(tips,"_tips",lie)):
        for k,v in group.items():
            # A lock with a measured depth stands where it was measured. The others lie on what is beneath them.
            free = [l for l in v if len(l["path"][0])==3 or "depth" in l]
            laid = [l for l in v if l not in free]
            new += [dict(strand,id=k+end,locks=laid,host=host)] if laid else []
            new += [dict(strand,id=f"{k}{end}_free",locks=free)] if free else []
    for p in new[1:]:
        p.update(cfg.get("each",{}).get(p["id"].removesuffix("_free").removesuffix("_tips"),{}))
    clash = {p["id"] for p in new}&set(parts)
    if clash:
        raise ValueError(f"the design has these already, take them out: {sorted(clash)}")
    design["parts"] += new
    if "guide" in found:
        design.setdefault("guides",[]).append(dict(id=guide,rows=found["guide"],**behind))
    views = {v:look["paint"]["only"][k] for v,k in (("front","front"),("side","right"),("back","back")) if k in masks}
    design.setdefault("reference",{})["masses"] = {name:dict(parts=[p["id"] for p in new],**views)}
    a.output.write_text(json.dumps(design,indent=1),encoding="utf8")
    print(f"{base}: y {rows[0][0]:.0f} to {rows[-1][0]:.0f}, cut {sorted(cut)}")
    for p in new[1:]:
        print(f"{p['id']}: {len(p['locks'])} locks on {', '.join(p.get('host',['their measured depth']))}")
    print("\n".join("left out "+n for n in notes))
    if not behind:
        print("behind is empty: nothing keeps the hair out of the body and the clothes")


if __name__ == "__main__":
    main()
