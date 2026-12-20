"""Inspect static part openings with temporary rigid rotations, before binding."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

import character_audit
import character_layers  # locate the installed shared package
from shared.character_projection import ownership


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--poses", type=Path)
    parser.add_argument("--hide", default="")
    parser.add_argument("--ids", action="store_true")
    parser.add_argument("--yaws", default="0,45,90,180")
    args = parser.parse_args()
    character_audit.read(args.model)
    info = json.loads((args.model/"parts.json").read_text(encoding="utf8"))
    parts = info["parts"]
    cx, floor, unit = info["frame"]
    poses = {"neutral":[]}
    if args.poses:
        poses.update(json.loads(args.poses.read_text(encoding="utf-8-sig")))
    hidden = set(filter(None,args.hide.split(",")))
    if hidden-parts.keys():
        raise ValueError(f"Unknown parts: {hidden-parts.keys()}")
    blob = (args.model/"static.ply").read_bytes()
    data = np.frombuffer(blob.split(b"end_header\n",1)[1],"<f4").reshape(-1,17)
    color = np.clip((data[:,6:9]*.28209479+.5)*255,0,255).astype("uint8")
    mask = np.ones(len(data),bool)
    palette = np.random.default_rng(36).integers(32,234,(len(parts),3),dtype="uint8")
    for name,p in parts.items():
        sl = slice(p["start"],p["stop"])
        mask[sl] = name not in hidden
        if args.ids:
            color[sl] = palette[p["index"]]
            print(name, palette[p["index"]].tolist())
    if not mask.any():
        raise ValueError("All parts hidden")
    yaws = [float(a) for a in args.yaws.split(",")]
    size = 420
    sheet = Image.new("RGB",(size*len(yaws),size*len(poses)))
    for row,(label,moves) in enumerate(poses.items()):
        xyz = data[:,:3].copy()
        for move in moves:
            x,y,z = move["pivot"]
            pivot = np.array([x-cx,-z,floor-y])/unit
            rot = Rotation.from_euler("xyz", move["degrees"], degrees=True)
            for key in move["parts"]:
                p = parts[key]
                sl = slice(p["start"],p["stop"])
                xyz[sl] = pivot + rot.apply(xyz[sl]-pivot)
        x,y,z = xyz[mask].T
        for col,deg in enumerate(yaws):
            a = np.radians(deg)
            u = .5+.75*(x*np.cos(a)-y*np.sin(a))
            v = .875-.75*z
            _,_,_,ids,_ = ownership(u*size,v*size,-x*np.sin(a)-y*np.cos(a),
                                    np.arange(len(x)),size,size)
            tile = np.full((size,size,3),244,"uint8")
            tile[ids>=0] = color[mask][ids[ids>=0]]
            im = Image.fromarray(tile)
            ImageDraw.Draw(im).text((6,6),f"{label}  {deg:g}",fill="black")
            sheet.paste(im,(col*size,row*size))
    with args.output.open("xb") as f:
        sheet.save(f,format="PNG")


if __name__=="__main__":
    main()
