"""Lay splats directly from the placed shapes and write them in the form wardrobe.py assembles. Reads placed/ only.

No mesh is built: each part is sampled directly from its placed parametric shape, given its outward normal and color,
and thinned to at most one splat per cell of step on each side of the surface.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
import color
import shape
import solid
from schema import kept

SH = .28209479 # The constant term of the spherical harmonics, by which the PLY format scales colors.


def rows_of(p, n, rgb, floor, spacing):
    """Splats in the 17 columns every tool of this repository reads. The figure stands on height 0, 100 pixels are 1 unit."""
    out = np.zeros((len(p),17),"<f4")
    out[:,:3] = np.c_[p[:,0],-p[:,2],floor-p[:,1]]/100; out[:,3:6] = np.c_[n[:,0],-n[:,2],-n[:,1]]
    out[:,6:9] = (rgb/255-.5)/SH; out[:,9] = 4.; out[:,10:13] = np.log(spacing*.8/100); out[:,13] = 1
    return out


def thin(p, n, step):
    """Keep at most one splat per cell of step on each side of a surface."""
    cell = np.floor(p/step).astype(np.int64); off = np.linalg.norm(p/step-cell-.5,axis=1); cell -= cell.min(0); size = cell.max(0)+1
    side = n[np.arange(len(n)),np.abs(n).argmax(1)]>0
    key = ((cell[:,0]*size[1]+cell[:,1])*size[2]+cell[:,2])*2+side; o = np.lexsort((off,key)); return o[np.r_[True,np.diff(key[o])>0]]


def splats_of(val, col, views, line, step):
    """Sample places, outward normals and colors directly from one placed part."""
    p = shape.sample(val,step); n = shape.normal(val,p); keep = thin(p,n,step); p,n = p[keep],n[keep]
    return p,n,color.color(col,views,line,p,n)


def spans(p):
    """Height, left, right, back and front of a part, from its top to its end. The skeleton of the character reads them."""
    y = p[:,1]; at = np.searchsorted(np.linspace(y.min(),y.max(),24+1)[1:-1],y,side="right") # Stretches of equal height, so no two are the same.
    return [[float(q[:,1].mean()),float(q[:,0].min()),float(q[:,0].max()),float(q[:,2].min()),float(q[:,2].max())] for q in (p[at==i] for i in np.unique(at))]


def build(work, out, step):
    import wardrobe
    import measured_design as md
    from shared.ply_io import splat_ply_bytes
    work,out = Path(work),Path(out); cfg = json.loads((work/"placed/placement.json").read_text(encoding="utf8")); floor = cfg["floor"]; frame = [0,floor,100]; line = cfg["line"]
    write = lambda p,v: p.write_text(json.dumps(v),encoding="utf8")
    values = kept(work/"placed/values.npz"); views = {k:solid.views_from(q) for k,q in kept(work/"placed/ink.npz").items()}
    out.mkdir(parents=True); units = {}
    for n,q in cfg["parts"].items(): units.setdefault(q["unit"],[]).append(n)
    body = units.pop("body"); worn = dict(sorted(units.items(),key=lambda u:min(cfg["parts"][n]["layer"] for n in u[1]))); units = dict(body=body,**worn); step = step or 0.
    def make_one(n):
        q = values[n]; s = max(step,cfg["parts"][n]["spacing"]); p,nrm,rgb = splats_of(q["value"],q["color"],views[q["drawn"]],line,s)
        return s,p+np.asarray(q["move"],float),nrm,rgb
    made = {n:make_one(n) for n in cfg["parts"]}
    hexed = lambda c: "#"+"".join(f"{int(v):02x}" for v in np.clip(np.median(c,axis=0),0,255)); rows = {n:spans(p) for n,(_,p,_,_) in made.items()}
    write(out/"design.json",dict(frame=frame,step=max(step,min(q["spacing"] for q in cfg["parts"].values())),parts=[dict(id=n,bone=cfg["parts"][n]["bone"],layer=dict(body="base").get(u,u),color=hexed(made[n][3]),rows=rows[n]) for u,ns in units.items() for n in ns]))
    plan = {u:dict(slots=[u],order=i+1,parts=ns,covers={n:cfg["parts"][n]["around"] for n in ns if cfg["parts"][n]["around"]}) for i,(u,ns) in enumerate(worn.items(),1)}
    write(out/"plan.json",plan); sha = md.digest(out/"design.json")
    write(out/"measurement.json",dict(design_sha256=sha,wardrobe=plan,sources={},units=units,parts={n:dict(origin=cfg["parts"][n].get("origin","measured")) for n in made},version=1))
    count = {}
    for u,ns in units.items():
        d = out/"units"/u; d.mkdir(parents=True); at = 0; info,blocks,files = {},[],{}
        for i,n in enumerate(ns):
            s,p,nrm,rgb = made[n]; data = rows_of(p,nrm,rgb,floor,s)
            info[n] = dict(index=i,start=at,stop=at+len(data),bone=cfg["parts"][n]["bone"],hash=hashlib.sha256(data.tobytes()).hexdigest(),rows=rows[n]); at += len(data); blocks.append(data); files[n] = f"{i}.npz"
            np.savez(d/files[n],data=data,mask=np.zeros(len(data),bool),meta=json.dumps(dict(id=n,part=info[n],frame=frame,host=None,textures={},deviations=[])))
        (d/"static.ply").write_bytes(splat_ply_bytes(np.vstack(blocks))); write(d/"parts.json",dict(frame=frame,parts=info,layers={})); count[u] = at
        write(d/"unit.json",dict(design=sha,files=files,signature=wardrobe.unit_signature(out,u),ply=md.digest(d/"static.ply"),parts=md.digest(d/"parts.json"),hashes={n:md.digest(d/f) for n,f in files.items()}))
    wardrobe.assemble_units(out)
    return count
