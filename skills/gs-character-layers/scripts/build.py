"""Lay splats on the settled surfaces and write them in the form wardrobe.py assembles. Reads placed/placement.json and surface/, and nothing else.

The surfaces are made before, see surface.py. Here splats are laid on them, one to every square of step by step. No place, size or order is
decided here, and no splat is moved or left out afterwards. A changed shape is a changed placement, laid anew.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import mesh

SH = .28209479 # The constant term of the spherical harmonics, by which the PLY format scales colors.


def rows_of(p, n, rgb, floor, spacing):
    """Splats in the 17 columns every tool of this repository reads. The figure stands on height 0, 100 pixels are 1 unit."""
    out = np.zeros((len(p),17),"<f4")
    out[:,:3] = np.c_[p[:,0],-p[:,2],floor-p[:,1]]/100; out[:,3:6] = np.c_[n[:,0],-n[:,2],-n[:,1]]
    out[:,6:9] = (rgb/255-.5)/SH; out[:,9] = 4.; out[:,10:13] = np.log(spacing*.8/100); out[:,13] = 1
    return out


def spans(p):
    """Height, left, right, back and front of a part, from its top to its end. The skeleton of the character reads them."""
    y = p[:,1]; at = np.searchsorted(np.linspace(y.min(),y.max(),24+1)[1:-1],y,side="right") # Stretches of equal height, so no two are the same.
    return [[float(q[:,1].mean()),float(q[:,0].min()),float(q[:,0].max()),float(q[:,2].min()),float(q[:,2].max())] for q in (p[at==i] for i in np.unique(at))]


def build(work, out, step):
    import wardrobe
    import measured_design as md
    from shared.ply_io import splat_ply_bytes
    work,out = Path(work),Path(out); cfg = json.loads((work/"placed/placement.json").read_text(encoding="utf8")); floor = cfg["floor"]; frame = [0,floor,100]
    write = lambda p,v: p.write_text(json.dumps(v),encoding="utf8")
    with np.load(work/"surface/surfaces.npz") as z: face = {n:dict({k:z[f"{n}/{k}"].astype(float) for k in ("p","n","rgb")},f=z[f"{n}/f"].astype(int)) for n in cfg["parts"]}
    out.mkdir(parents=True); units = {}
    for n,q in cfg["parts"].items(): units.setdefault(q["unit"],[]).append(n)
    body = units.pop("body"); worn = dict(sorted(units.items(),key=lambda u:min(cfg["parts"][n]["layer"] for n in u[1]))); units = dict(body=body,**worn); step = step or 0.
    hexed = lambda c: "#"+"".join(f"{int(v):02x}" for v in np.clip(np.median(c,axis=0),0,255)); rows = {n:spans(q["p"]) for n,q in face.items()}
    write(out/"design.json",dict(frame=frame,step=max(step,min(q["spacing"] for q in cfg["parts"].values())),parts=[dict(id=n,bone=cfg["parts"][n]["bone"],layer=dict(body="base").get(u,u),color=hexed(face[n]["rgb"]),rows=rows[n]) for u,ns in units.items() for n in ns]))
    plan = {u:dict(slots=[u],order=i+1,parts=ns,covers={n:cfg["parts"][n]["around"] for n in ns}) for i,(u,ns) in enumerate(worn.items(),1)}
    write(out/"plan.json",plan); sha = md.digest(out/"design.json")
    write(out/"measurement.json",dict(design_sha256=sha,wardrobe=plan,sources={},units=units,parts={n:dict(origin=cfg["parts"][n].get("origin","measured")) for n in face},version=1))
    count = {}
    for u,ns in units.items():
        d = out/"units"/u; d.mkdir(parents=True); at = 0; info,blocks,files = {},[],{}
        for i,n in enumerate(ns):
            s = max(step,cfg["parts"][n]["spacing"]); data = rows_of(*mesh.lay(face[n],s),floor,s)
            info[n] = dict(index=i,start=at,stop=at+len(data),bone=cfg["parts"][n]["bone"],hash=hashlib.sha256(data.tobytes()).hexdigest(),rows=rows[n]); at += len(data); blocks.append(data); files[n] = f"{i}.npz"
            np.savez(d/files[n],data=data,mask=np.zeros(len(data),bool),meta=json.dumps(dict(id=n,part=info[n],frame=frame,host=None,textures={},deviations=[])))
        (d/"static.ply").write_bytes(splat_ply_bytes(np.vstack(blocks))); write(d/"parts.json",dict(frame=frame,parts=info,layers={})); count[u] = at
        write(d/"unit.json",dict(design=sha,files=files,signature=wardrobe.unit_signature(out,u),ply=md.digest(d/"static.ply"),parts=md.digest(d/"parts.json"),hashes={n:md.digest(d/f) for n,f in files.items()}))
    wardrobe.assemble_units(out)
    return count
