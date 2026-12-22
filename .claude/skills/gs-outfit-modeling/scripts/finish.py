"""Build a complete look from a drawing checklist and inspect it on the wearer."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import quality_fit
import outfit
from shared.gaussian_preview import preview


def check(plan, cfg):
    if not plan.get("features") or not plan.get("views"):
        raise ValueError("List drawing features and full-length reference regions first")
    ids = [p["id"] for p in cfg["parts"]]
    ids.extend(t["id"] for p in cfg["parts"] for t in p.get("trims",[]))
    expected = set()
    for label, entry in plan["features"].items():
        if not entry.get("parts") and not entry.get("retain") and not entry.get("unresolved"):
            raise ValueError("Missing treatment for "+label)
        if not entry.get("inspect") or not entry.get("box"):
            raise ValueError("Need drawing region and visual criterion for "+label)
        expected.update(entry.get("parts",[]))
    if expected!=set(ids) or len(ids)!=len(set(ids)):
        raise ValueError(f"Drawing vs design: missing {expected-set(ids)}, unlisted {set(ids)-expected}, check duplicates")
    return sorted(expected)


def reference(image, box):
    x,y,r,b = box
    if not (0<=x<r<=image.width and 0<=y<b<=image.height):
        raise ValueError("Reference region outside image")
    return image.crop(box)


def inspect(out, plan, source, selected, size):
    meta,blocks = outfit.load(selected)
    groups = outfit.read(selected/"review.json")["features"]
    data = np.vstack(list(blocks.values()))
    angles = [0,45,90,180]
    width,height = size
    preview(data,out/"views.png",angles=angles,size=size)
    sheet = Image.open(out/"views.png")
    # Reuse preview's orthographic registration for detail crops.
    low,high = data[:,:3].min(0), data[:,:3].max(0)
    x,y,z = (data[:,:3]-(low+high)/2).T
    radius = np.exp(data[:,10].astype(float))
    trig = [(np.cos(a),np.sin(a)) for a in np.deg2rad(angles)]
    half = max(np.max(abs(x*c+y*s)+3.2*radius) for c,s in trig)
    scale = .47*min(width/half,height/np.max(abs(z)+3.2*radius))
    v = height/2-z*scale
    review = {}
    details = out/"details"
    details.mkdir()
    for i,(label,entry) in enumerate(plan["features"].items()):
        names = [n for key in entry.get("parts",[]) for n in groups[key]] + entry.get("retain",[])
        if not names:
            review[label] = dict(status="unresolved",reason=entry["unresolved"])
            continue
        if entry.get("side"):
            suffix = "_"+entry["side"]
            names = [n for n in names if n.endswith(suffix)]
            if not names:
                raise ValueError("No requested side for "+label)
        idx = np.concatenate([np.arange(meta["parts"][n]["start"],meta["parts"][n]["stop"]) for n in names])
        idx = idx[data[idx,9]>-15]
        if not len(idx):
            review[label] = dict(status="hidden")
            continue
        tiles = [reference(source,entry["box"])]
        for angle in entry.get("angles",[0,45]):
            j = angles.index(angle)
            c,s = trig[j]
            u = width/2+(x[idx]*c+y[idx]*s)*scale
            l,r = max(0,int(u.min())-12), min(width,int(u.max())+13)
            t,b = max(0,int(v[idx].min())-12), min(height,int(v[idx].max())+13)
            tiles.append(sheet.crop((j*width+l,t,j*width+r,b)))
        detail = Image.new("RGB",(360*len(tiles),320),"#202331")
        for j,tile in enumerate(tiles):
            detail.paste(ImageOps.pad(tile,(356,316),color="#202331"),(360*j+2,2))
        path = f"details/{i:02}.png"
        detail.save(out/path)
        review[label] = dict(status="inspect",sheet=path,inspect=entry["inspect"],parts=names)
    tiles = [reference(source,box) for box in plan["views"]]
    tiles += [sheet.crop((j*width,0,(j+1)*width,height)) for j in range(4)]
    board = Image.new("RGB",(len(tiles)*width,height),"#202331")
    for j,tile in enumerate(tiles):
        board.paste(ImageOps.pad(tile,size,color="#202331"),(j*width,0))
    board.save(out/"look.png")
    outfit.write(out/"inspection.json",review)


def run(body, checklist, design, out):
    plan,cfg = outfit.read(checklist),outfit.read(design)
    source = Image.open(checklist.parent/plan["image"]).convert("RGB")
    for box in plan["views"]+[e["box"] for e in plan["features"].values()]:
        reference(source,box)
    expected = check(plan,cfg)
    if set(cfg["inventory"])!=set(expected):
        raise ValueError("Inventory must match independent feature list")
    if cfg.get("anisotropic"):
        raise ValueError("Use isotropic splats for the inspection renderer")
    result = quality_fit.run(body,design,out)
    selected = out/result["selected"]
    rigid = [p["id"] for p in cfg["parts"] if "asset" in p]
    if rigid:
        verified = outfit.read(selected/"accessories.json")
        groups = outfit.read(selected/"review.json")["features"]
        if any(not groups[k] for k in rigid) or set(verified)!={n for k in rigid for n in groups[k]}:
            raise ValueError("Accessory inventory differs from verification report")
        result["verified_components"] = sorted(verified)
        outfit.write(out/"result.json",result)
    inspect(out,plan,source,selected,tuple(plan.get("size",[560,860])))
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("body","checklist","design","out"):
        cli.add_argument(key,type=Path)
    print(run(**vars(cli.parse_args())))
