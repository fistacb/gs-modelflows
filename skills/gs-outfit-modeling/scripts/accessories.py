"""Attach DC Gaussian accessories after fitting. Never resample source attributes."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from shared.ply_io import read_ply
from tailor import load, xyz


def read_source(spec, folder):
    path = folder/spec["source"]
    if path.is_dir() and (path/"prop.ply").exists():
        path = path/"prop.ply"
    if path.is_dir():
        meta, blocks = load(path)
        names = spec.get("parts",list(blocks))
        if not names or len(set(names))!=len(names) or set(names)-blocks.keys():
            raise ValueError("Missing or duplicate source component")
        return [(n,blocks[n],meta["parts"][n].get("material")) for n in names]
    data,_ = read_ply(path)
    fields = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
    if set(data.dtype.names)!=set(fields):
        raise ValueError("Expected DC-only 17-field PLY; refusing attribute loss")
    array = np.column_stack([data[k] for k in fields]).astype("<f4")
    meta = path.with_name("meta.json")
    if path.name=="prop.ply" and meta.is_file():
        manifest = json.loads(meta.read_text(encoding="utf8"))
        if manifest.get("mode")=="static_prop":
            pieces = {}
            cursor = 0
            for part in manifest["parts"]:
                key,end = part["id"],part["stop"]
                if key in pieces or part["start"]!=cursor or not cursor<end<=len(array):
                    raise ValueError("Invalid prop component ranges")
                pieces[key] = (key,array[cursor:end],part.get("material"))
                cursor = end
            names = spec.get("parts",list(pieces))
            if cursor!=len(array) or not names or len(set(names))!=len(names) or set(names)-pieces.keys():
                raise ValueError("Incomplete prop manifest")
            return [pieces[k] for k in names]
    if "parts" in spec:
        raise ValueError("Selecting components requires a manifest")
    return [(path.stem,array,None)]


def anchor(item, host, surfaces, blocks, frame):
    spec = item["asset"]
    if "at" in spec:
        u,v = spec["at"]
        if host not in surfaces or not (0<=u<=1 and 0<=v<=1):
            raise ValueError("Need an authored parent surface and valid UV")
        point = surfaces[host](np.array([u]),np.array([v]))[0]
    else:
        point = np.asarray(spec["point"],float)
    if point.shape!=(3,) or not np.isfinite(point).all():
        raise ValueError("Invalid attachment point")
    data = blocks[host]
    visible = np.flatnonzero(data[:,9]>-15)
    if not len(visible):
        raise ValueError("Invisible parent")
    return int(visible[np.argmin(np.linalg.norm(xyz(data[visible],frame)-point,axis=1))])


def attach(pending, folder, frame, waist, blocks, parts, groups, layers, records):
    checks = {}
    for item,name,host,index in pending:
        spec = item["asset"]
        if blocks[host][index,9]<=-15:
            raise ValueError("Attachment covered after fitting: "+name)
        pieces = read_source(spec,folder)
        cloud = np.vstack([p for _,p,_ in pieces])
        if not len(cloud) or not np.isfinite(cloud).all():
            raise ValueError("Invalid asset")
        low,high = cloud[:,:3].min(0),cloud[:,:3].max(0)
        pivot = np.asarray(spec.get("pivot",[.5,1,.5]),float)
        offset = np.asarray(spec.get("offset",[0,0,0]),float)
        angles = np.asarray(spec.get("rotate",[0,0,0]),float)
        if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (pivot,offset,angles)):
            raise ValueError("Expected finite XYZ vectors")
        if "scale" in spec and "width" in spec:
            raise ValueError("Specify scale or width")
        scale = float(spec.get("scale",1))
        if "width" in spec:
            if high[0]<=low[0]:
                raise ValueError("Zero width")
            scale = float(spec["width"]*waist/frame[2]/(high[0]-low[0]))
        if not np.isfinite(scale) or scale<=0:
            raise ValueError("Invalid uniform scale")
        origin = low+pivot*(high-low)
        target = blocks[host][index,:3]+offset[[0,2,1]]*[1,-1,-1]*waist/frame[2]
        rot = Rotation.from_euler("xyz",angles,degrees=True)
        lift = 0.
        if spec.get("contact",True):
            # In accessory coordinates -Y is outward. Query the final parent
            # across the footprint, not just at its attachment point.
            from scipy.spatial import cKDTree
            parent = blocks[host]
            parent = parent[parent[:,9]>-15]
            local = rot.inv().apply(parent[:,:3]-target)
            asset = (cloud[:,:3]-origin)*scale
            step = float(np.median(np.exp(parent[:,10])))
            valid = np.all((local[:,[0,2]]>=asset[:,[0,2]].min(0)-3*step)&
                           (local[:,[0,2]]<=asset[:,[0,2]].max(0)+3*step),axis=1)
            local = local[valid]
            if not len(local):
                raise ValueError("No overlap with parent; verify pivot or set contact=false")
            dist,ix = cKDTree(local[:,[0,2]]).query(asset[:,[0,2]],k=[1,2,3,4])
            hit = dist<=2.5*step
            if not hit.any():
                raise ValueError("No nearby surface in attachment footprint")
            gap = np.broadcast_to(asset[:,1,None],dist.shape)[hit]-local[ix[hit],1]
            from fit_rules import contact_shift
            # Asset coordinates are normalized by frame height, unlike sheet pixels.
            policy = dict(spec)
            if "compression" in policy:
                policy["compression"] *= waist/frame[2]
            lift = max(0.,contact_shift(gap,policy,"rigid")+step)
            target += rot.apply([0,-lift,0])
        for key,src,mat in pieces:
            n = name if len(pieces)==1 else name+"__"+key
            if n in parts or not len(src) or np.any(np.linalg.norm(src[:,13:],axis=1)<1e-9):
                raise ValueError("Invalid or duplicate component "+n)
            b = src.copy()
            b[:,:3] = rot.apply(src[:,:3]-origin)*scale+target
            b[:,10:13] += np.log(scale)
            if angles.any():
                b[:,3:6] = rot.apply(src[:,3:6])
                quats = Rotation.from_quat(src[:,[14,15,16,13]])
                b[:,13:] = (rot*quats).as_quat()[:,[3,0,1,2]]
            if not np.isfinite(b).all():
                raise ValueError("Invalid transformed splats")
            q = xyz(b,frame)
            rows = []
            for ids in np.array_split(q[:,1].argsort(),min(len(q),15)):
                x,y,z = q[ids].T
                rows.append(list(map(float,(y.mean(),x.min(),x.max(),z.min(),z.max()))))
            layers.setdefault("outer",[]).append(len(parts))
            parts[n] = dict(bone=item.get("bone",parts[host]["bone"]),material=mat or item.get("material","asset"),
                            rows=rows,asset_component=key)
            blocks[n] = b
            groups[item["id"]].append(n)
            records[n] = dict(points=len(q),bounds=[q.min(0).tolist(),q.max(0).tolist()])
            checks[n] = (src,rot,origin,target,scale,host,index,key,lift)
    return checks


def verify(checks, blocks):
    report = {}
    for name,(src,rot,origin,target,scale,host,index,key,lift) in checks.items():
        b = blocks[name]
        if len(b)!=len(src) or not np.array_equal(src[:,6:10],b[:,6:10]):
            raise ValueError("Component count, color or opacity changed: "+name)
        expected = rot.apply(src[:,:3]-origin)*scale+target
        error = np.max(np.linalg.norm(b[:,:3]-expected,axis=1))
        orientation = rot.inv()*Rotation.from_quat(b[:,[14,15,16,13]])
        drift = (orientation*Rotation.from_quat(src[:,[14,15,16,13]]).inv()).magnitude().max()
        if (error>2e-6 or drift>2e-6 or
                not np.allclose(b[:,10:13],src[:,10:13]+np.log(scale),rtol=0,atol=2e-6) or
                not np.allclose(b[:,3:6],rot.apply(src[:,3:6]),atol=2e-6)):
            raise ValueError("Shape or orientation changed: "+name)
        report[name] = dict(component=key,host=host,parent_index=index,points=len(src),
            contact_lift=lift,source_sha256=hashlib.sha256(src.tobytes()).hexdigest(),scale=scale,
            color_opacity_identical=True,max_position_error=float(error),max_angle_error=float(drift))
    return report


def coverage(points, blockers, view):
    """Fraction of visible source samples behind a named blocker, orthographic."""
    from scipy.spatial import cKDTree
    sign = {"front":-1, "back":1}[view]
    pts = points[points[:,9]>-15,:3]
    if not len(pts):
        raise ValueError("Invisible accessory")
    hidden = np.zeros(len(pts),bool)
    for block in blockers:
        b = block[block[:,9]>-15]
        if not len(b):
            continue
        radius = np.exp(b[:,10:13].max(1))*1.5
        near = (b[:,1]*sign>min(pts[:,1]*sign))
        for axis in (0,2):
            near &= (b[:,axis]+radius>=pts[:,axis].min()) & (b[:,axis]-radius<=pts[:,axis].max())
        b,r = b[near],radius[near]
        if not len(b):
            continue
        dist,ix = cKDTree(b[:,[0,2]]).query(pts[:,[0,2]],k=min(len(b),8))
        ix,dist = ix.reshape(len(pts),-1),dist.reshape(len(pts),-1)
        hidden |= ((dist<=r[ix]) & ((b[ix,1]-pts[:,1,None])*sign>0)).any(1)
    return float(hidden.mean())


def choose(pending, folder, frame, waist, blocks, parts, surfaces):
    selected, reports = [],{}
    for item,name,host,index in pending:
        rule = item["asset"].get("visibility")
        if not rule:
            selected.append((item,name,host,index))
            continue
        blockers = [blocks[k] for k in rule["blockers"]]
        limit = float(rule["max_hidden"])
        if not blockers or not 0<=limit<=1:
            raise ValueError("Specify blockers and max_hidden in [0,1]")
        trials = []
        suffix = name[len(item["id"]):]
        for option in [{}]+rule.get("alternatives",[]):
            if set(option)-{"host","at","rotate","offset"}:
                raise ValueError("Only rigid placement may change")
            parent = option.get("host",item["host"])+suffix
            spec = dict(item["asset"], **{k:v for k,v in option.items() if k!="host"})
            candidate = dict(item,host=option.get("host",item["host"]),asset=spec)
            entry = (candidate,name,parent,anchor(candidate,parent,surfaces,blocks,frame) if option else index)
            tmp = blocks.copy()
            ids = []
            attach([entry],folder,frame,waist,tmp,parts.copy(),{item["id"]:ids},{},{})
            points = np.vstack([tmp[k] for k in ids])
            hidden = coverage(points,blockers,rule["view"])
            trials.append(dict(host=parent,at=spec.get("at"),hidden=hidden))
            if "focus_mask" in rule:
                focus = np.load(folder/rule["focus_mask"],allow_pickle=False)
                if focus.dtype!=bool or focus.shape!=(len(points),) or not focus.any():
                    raise ValueError("Invalid focus mask")
                trials[-1]["focus_hidden"] = coverage(points[focus],blockers,rule["view"])
                hidden = max(hidden,trials[-1]["focus_hidden"])
            if hidden<=limit:
                selected.append(entry)
                reports.update({k:dict(view=rule["view"],trials=trials) for k in ids})
                break
        else:
            raise ValueError(f"{name} occluded in all permitted placements: {trials}")
    return selected,reports
