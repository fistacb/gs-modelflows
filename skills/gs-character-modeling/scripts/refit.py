"""Refit a static outfit with measured ease, coordinated warps and joint-relative sections."""
from pathlib import Path
import argparse, hashlib, json, shutil
import numpy as np
from scipy.interpolate import PchipInterpolator
from tailor import load, xyz, character_audit, splat_ply_bytes


def rings(item, origin, scale, step, sign):
    # section = axial position, transverse offset, depth center, two radii
    rows = np.array(item["rows"], float)*scale
    if step <= 0 or np.min(rows[:,3:]) <= 0:
        raise ValueError("invalid radius or step")
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rows,axis=0),axis=1))]
    n = int(np.ceil(2*np.pi*np.max(rows[:,3:])/step))
    h = np.linspace(0,arc[-1],int(np.ceil(arc[-1]/step))+1)
    a,b,d,r,w = PchipInterpolator(arc,rows)(h).T
    t = np.tile(np.arange(n)*2*np.pi/n,len(h))
    a,b,d,r,w = [np.repeat(q,n) for q in (a,b,d,r,w)]
    pos = a/scale
    count,depth,wave = item.get("folds",[0,0,0])
    phase = count*t+.5*np.sin(pos*.12)
    lift = np.cos(phase)
    radial = 1+depth*lift
    b += r*np.cos(t)*radial
    d += w*np.sin(t)*radial
    a += wave*scale*lift
    if "toe" in item:
        # Lift the forward edge and toe spring.
        start, span, height = item["toe"]
        a -= scale*height*np.clip((d/scale-start)/span,0,1)**2
    x,y = (a,b) if item.get("axis")=="x" else (b,a)
    points = np.c_[sign*x,y,d]+origin
    palette = np.array([list(bytes.fromhex(c)) for c in item["colors"]])
    index = np.searchsorted(item.get("bands",[]), pos)
    for lo,hi,i in item.get("straps",[]):
        index[(pos>=lo)&(pos<=hi)&(np.sin(t)>.25)] = i
    for lo,hi,angle,halfwidth,i in item.get("panels",[]):
        offset = np.arctan2(np.sin(t-angle),np.cos(t-angle))
        index[(pos>=lo)&(pos<=hi)&(abs(offset)<halfwidth)] = i
    gain = .88+.09*np.sin(t)+.06*np.cos(t)+min(depth*2,.11)*lift
    color = palette[index]*gain[:,None]
    return points,color


def warp_parts(meta, blocks, rules, report):
    """Adjust garment coordinates only, preserving the painted Gaussian attributes."""
    frame = meta["frame"]
    cx,floor,unit = frame
    wardrobe = meta["wardrobe"]
    parts = meta["parts"]
    base = set(wardrobe["base"])
    changed = set()
    for rule in rules:
        rows = np.array(rule["stations"],float)
        if rows.ndim != 2 or rows.shape[1] != 4 or len(rows)<2 or not np.isfinite(rows).all():
            raise ValueError("Expected [height,width scale,depth scale,drop] stations")
        # reference y, horizontal scale, depth scale, vertical displacement
        if np.any(rows[:,1:3]<=0) or np.any(np.diff(rows[:,0]+rows[:,3])<=0):
            raise ValueError("folded pattern")
        if "waist" in rule:
            y,ease,old = rule["waist"]
            body = np.array(parts[wardrobe["anchors"]["chest"]]["rows"])
            if old <= 0 or ease < 0:
                raise ValueError("Invalid waist reference")
            width = np.interp(y,body[:,0],body[:,2]-body[:,1])
            rows[:,1] *= (width+2*ease)/old/np.interp(y,rows[:,0],rows[:,1])
            report["waist"] = [width,width+2*ease]
        for name in rule["parts"]:
            if name in base or name in changed:
                raise ValueError(name)
            changed.add(name)
            block = blocks[name].copy()
            x,y,z = xyz(block,frame).T
            sx,sz,dy = PchipInterpolator(rows[:,0],rows[:,1:])(y.clip(rows[0,0],rows[-1,0])).T
            block[:,:3] = np.c_[(x-cx)*sx,-z*sz,floor-y-dy]/unit
            blocks[name] = block
    for name in changed:
        x,y,z = xyz(blocks[name],frame).T
        parts[name]["rows"] = [[float(y[i].mean()),float(x[i].min()),float(x[i].max()),
                                float(z[i].min()),float(z[i].max())]
                               for i in np.array_split(y.argsort(),min(15,len(y)))]
    return changed


def refit(src, pattern, out):
    meta, blocks = load(src)
    frame = meta["frame"]
    cx,floor,unit = frame
    wardrobe = meta["wardrobe"]
    parts = meta["parts"]
    base = set(wardrobe["base"])
    step = pattern["step"]
    report = {}
    changed = warp_parts(meta,blocks,pattern["warp"],report)
    for rule in pattern.get("sleeve_openings", []):
        for side,sign in (("L",1),("R",-1)):
            name = rule["part"]+side
            if name in base:
                raise ValueError(name)
            origin = np.array(meta["rig"]["bones"]["upper_arm_"+side]["head"])
            b = blocks[name].copy()
            along,vertical,depth = (xyz(b,frame)-origin).T
            along *= sign
            # Pull the top seam away from the shoulder, keep the elbow fixed.
            slope, top, bottom, seam, elbow = rule["guide"]
            t = np.clip((vertical-slope*along-top)/(bottom-top),0,1)
            cut = rule["opening"]*(1-t*t*(3-2*t))
            moved = cut*np.clip(1-(along-seam)/(elbow-seam),0,1)
            b[:,0] += moved*sign/unit
            b[:,2] -= moved*slope/unit
            blocks[name] = b
            changed.add(name)
    for item in pattern["sections"]:
        for side,sign in (("L",1),("R",-1)):
            bone = item["bone"]+"_"+side
            joint = meta["rig"]["bones"][bone]
            origin = np.asarray(joint["head"])
            scale = np.linalg.norm(np.subtract(joint["tail"],origin))/item["length"]
            name = item["id"]+"_"+side
            if name in parts or not scale>0:
                raise ValueError(name)
            points,color = rings(item,origin,scale,step,sign)
            data = np.zeros((len(points),17),"<f4")
            data[:,:3] = (points[:,[0,2,1]]-[cx,0,floor])*[1,-1,-1]/unit
            data[:,6:9] = (color.clip(0,255)/255-.5)/.28209479
            data[:,9] = np.log(49)
            data[:,10:13] = np.log(.76*step/unit)
            data[:,13] = 1
            blocks[name] = data
            parts[name] = dict(index=len(parts),bone=bone)
            meta["layers"]["outer"].append(parts[name]["index"])
            wardrobe["garments"].append(name)
            changed.add(name)
    for mount in pattern.get("mounts", []):
        from scipy.spatial import cKDTree
        surface = xyz(blocks[mount["host"]],frame)
        front = surface[surface[:,2]>np.median(surface[:,2])]
        tree = cKDTree(front[:,:2])
        for name,lift in mount["lifts"].items():
            if name in base or lift < 0:
                raise ValueError(name)
            b = blocks[name].copy()
            q = xyz(b,frame)
            dist,ix = tree.query(q[:,:2], k=4)
            if dist.max() > step*4:
                raise ValueError("mount outside host: "+name)
            z = front[ix,2].mean(axis=1)+lift
            b[:,1] = -z/unit
            blocks[name] = b
            changed.add(name)
    cursor = 0
    for name,p in parts.items():
        b = blocks[name]
        p.update(start=cursor,stop=cursor+len(b))
        cursor += len(b)
        if name in changed:
            x,y,z = xyz(b,frame).T
            p["rows"] = [[float(y[i].mean()),float(x[i].min()),float(x[i].max()),
                          float(z[i].min()),float(z[i].max())] for i in np.array_split(y.argsort(),15)]
            p["hash"] = hashlib.sha256(b.tobytes()).hexdigest()
    out.mkdir(parents=True,exist_ok=False)
    if (src/"face_keys.npz").exists():
        shutil.copyfile(src/"face_keys.npz",out/"face_keys.npz")
    (out/"parts.json").write_text(json.dumps(meta),encoding="utf8")
    (out/"static.ply").write_bytes(splat_ply_bytes(np.vstack([blocks[k] for k in parts])))
    _,check = load(out)
    for name in base:
        if not np.array_equal(check[name],blocks[name]):
            raise ValueError(name)
    report["changed"] = sorted(changed)
    (out/"fit.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["source","pattern","output"]:
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    refit(args.source,json.loads(args.pattern.read_text(encoding="utf-8-sig")),args.output)
