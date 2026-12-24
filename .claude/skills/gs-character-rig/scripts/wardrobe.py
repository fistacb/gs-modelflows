"""Split a design into a body and wearable items, dress the body, and check that nothing pokes through."""
import argparse
import copy
import fnmatch
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import rig
from shared import character_shapes
from shared.character_projection import normals, ownership
from shared.ply_io import read_ply

ITEM_KEYS = {"id","slots","order","parts","covers","hides","provides","ignore","look","looks","rig"}
BASE_KEYS = {"frame","step","seed","look","looks","parts","rig","provides","white_threshold","reference","contact","approved","guides"}
# Joint angles for the pose check. Bones the body lacks are skipped.
POSES = {
    "arms_down": {"upper_arm_R":[0,-52,0],"upper_arm_L":[0,52,0]},
    "arms_up": {"upper_arm_R":[0,50,0],"upper_arm_L":[0,-50,0]},
    "elbows": {"forearm_R":[0,0,-60],"forearm_L":[0,0,60]},
    "step": {"thigh_R":[-28,0,0],"thigh_L":[24,0,0],"shin_L":[25,0,0]},
    "squat": {"thigh_R":[-50,0,0],"thigh_L":[-50,0,0],"shin_R":[70,0,0],"shin_L":[70,0,0],"chest":[12,0,0]},
    "twist": {"chest":[0,0,18],"head":[0,0,25]},
}


def names(patterns, ids, what, strict=True):
    found = []
    for pattern in patterns:
        hit = [i for i in ids if fnmatch.fnmatchcase(i,pattern)]
        if not hit and strict:
            raise ValueError(f"{what}: nothing matches {pattern}")
        found += [i for i in hit if i not in found]
    return found


def relocate(part, src, dst):
    """Image paths are relative to the file that names them. Rewrite them for the composed design."""
    def move(value):
        return Path(os.path.relpath((src/value).resolve(),dst.resolve())).as_posix()
    for key in ("front","back","baked"):
        if isinstance(part.get(key),str):
            part[key] = move(part[key])
        elif isinstance(part.get(key),dict) and "image" in part[key]:
            part[key] = dict(part[key],image=move(part[key]["image"]))
    if isinstance(part.get("gradient"),dict):
        part["gradient"]["image"] = move(part["gradient"]["image"])
    quarter = part["face"].get("quarter",{}) if isinstance(part.get("face"),dict) else {}
    if "image" in quarter:
        part["face"] = dict(part["face"],quarter=dict(quarter,image=move(quarter["image"])))
    if "masks" in part:
        part["masks"] = [move(v) for v in part["masks"]]
    if isinstance(part.get("paint"),dict) and "only" in part["paint"]:
        part["paint"] = dict(part["paint"],only={v:move(f) for v,f in part["paint"]["only"].items()})
    if isinstance(part.get("cut"),dict):
        relocated = {}
        for v,rule in part["cut"].items():
            if isinstance(rule,dict) and "mask" in rule:
                relocated[v] = dict(rule,mask=move(rule["mask"]))
            elif isinstance(rule,list) and rule and isinstance(rule[0],dict):
                relocated[v] = [dict(r,mask=move(r["mask"])) if "mask" in r else r for r in rule]
            else:
                relocated[v] = rule
        part["cut"] = relocated
    surface = part.get("surface")
    if isinstance(surface,dict) and surface.get("type")=="texture":
        for key in ("tint","color","height"):
            if key in surface:
                surface[key] = move(surface[key])


def load_item(path):
    item = rig.read(path)
    if set(item)-ITEM_KEYS or not {"id","slots","order","parts","covers"}<=set(item):
        raise ValueError(f"{path.name}: an item needs id, slots, order, parts and covers. Optional: hides, provides, ignore, look, looks, rig")
    if not isinstance(item["slots"],list) or not item["slots"] or not item["parts"] or not isinstance(item["covers"],dict):
        raise ValueError(f"{path.name}: slots is a list, parts is not empty, covers maps a garment part to the parts under it")
    own = [p["id"] for p in item["parts"]]
    full = {}
    for g,under in item["covers"].items():
        for part in names([g],own,f"{item['id']} covers"):
            if part in full:
                raise ValueError(f"{path.name}: covers names {part} twice. Write one list for it")
            full[part] = copy.deepcopy(under)
    item["covers"] = full
    names((item.get("provides") or {}).values(),own,f"{item['id']} provides")
    return item


def compose(outfit_path, out):
    """Merge the body and the items into one ordinary design."""
    outfit = rig.read(outfit_path)
    if set(outfit)-{"base","items"} or not isinstance(outfit.get("items"),list) or "base" not in outfit:
        raise ValueError("An outfit has base and items")
    base_path = outfit_path.parent/outfit["base"]
    base = rig.read(base_path)
    if set(base)-BASE_KEYS:
        raise ValueError(f"Unsupported body settings: {sorted(set(base)-BASE_KEYS)}")
    base = copy.deepcopy(base)
    provides = dict(base.pop("provides",{}))
    parts = base["parts"]
    body = [p["id"] for p in parts]
    names(provides.values(),body,"body provides")
    for p in parts:
        relocate(p,base_path.parent,out)
    # Size against the drawing is a check of the whole design, not of a changed outfit.
    base.pop("reference",None)
    looks = dict(base.get("looks",{}))
    settings = copy.deepcopy(base.get("rig",{}))
    items = []
    for name in outfit["items"]:
        path = outfit_path.parent/name
        items.append((path,load_item(path)))
    items.sort(key=lambda v:v[1]["order"])
    worn,covers,hidden = {},[],[]
    for path,item in items:
        for slot in item["slots"]:
            if slot in worn:
                raise ValueError(f"{item['id']} and {worn[slot]} both use slot {slot}")
            worn[slot] = item["id"]
        for name,style in item.get("looks",{}).items():
            style = copy.deepcopy(style)
            relocate(style,path.parent,out)
            if looks.setdefault(name,style)!=style:
                raise ValueError(f"Look {name} has two meanings")
        for p in copy.deepcopy(item["parts"]):
            relocate(p,path.parent,out)
            if "look" in item and not {"look","surface"}&set(p) and p.get("kind")!="decal":
                p["look"] = item["look"]
            parts.append(p)
        # A later, outer garment becomes the surface that belts and straps follow.
        provides.update(item.get("provides",{}))
        covers += [(item["id"],g,under) for g,under in item["covers"].items()]
        hidden += [(item["id"],h) for h in item.get("hides",[])]
        extra = item.get("rig",{})
        if set(extra)-{"bindings","physics"}:
            raise ValueError(f"{item['id']}: items may set bindings and physics only. Bones belong to the body")
        settings.setdefault("bindings",{}).update(extra.get("bindings",{}))
        motion = extra.get("physics",{})
        if motion:
            target = settings.setdefault("physics",{})
            target.setdefault("groups",{}).update(motion.get("groups",{}))
            if "colliders" in motion:
                target["colliders"] = target.get("colliders",[])+motion["colliders"]
    ids = [p["id"] for p in parts]
    twice = sorted({i for i in ids if ids.count(i)>1})
    if twice:
        raise ValueError(f"Part IDs used twice: {twice}")
    drop = set()
    for owner,pattern in hidden:
        drop |= set(names([pattern],ids,f"{owner} hides"))
    lost = {p["bone"] for p in parts if p["id"] in body}-{p["bone"] for p in parts if p["id"] in body and p["id"] not in drop}
    if lost:
        raise ValueError(f"Hiding every body part of a bone moves the skeleton: {sorted(lost)}")
    parts = [p for p in parts if p["id"] not in drop]
    ids = [p["id"] for p in parts]
    have = {p["bone"] for p in parts if p["id"] in body}
    for p in parts:
        if p["bone"] not in have:
            raise ValueError(f"{p['id']}: the body has no part on bone {p['bone']}, so clothes would move the skeleton")
        attach(p,provides)
        for place in [p,p.get("around",{}),p.get("braid",{}),p.get("braid",{}).get("around",{})]+[q.get("around",{}) for q in p.get("locks",[])]+list(p.get("locks",[])):
            host = place.get("host")
            for one in host if isinstance(host,list) else [host]:
                if one is not None and one not in ids and one not in {g["id"] for g in base.get("guides",[])}:
                    raise ValueError(f"{p['id']}: host {one} is not worn. Use @surface to follow whatever is worn")
    settings["bindings"] = {k:v for k,v in settings.get("bindings",{}).items() if k in ids}
    base["parts"] = parts
    # The drawing was compared before the clothes were split.
    base["approved"] = {**base.get("approved",{}),"reference":"compared before splitting"}
    if looks:
        base["looks"] = looks
    base["rig"] = settings
    skip = {}
    for _,item in items:
        for g,given in item.get("ignore",{}).items():
            for one in names([g],[p["id"] for p in item["parts"]],f"{item['id']} ignore"):
                skip.setdefault(one,[]).extend(names(given,ids,"",strict=False))
    pairs = []
    for owner,garment,under in covers:
        if garment in drop:
            continue
        spec = under if isinstance(under,dict) else dict(parts=under)
        if set(spec)-{"parts","y"} or not isinstance(spec.get("parts"),list) or not spec["parts"]:
            raise ValueError(f"{owner}: covers lists part IDs, or parts with a y range")
        below = [i for i in names(spec["parts"],ids,"",strict=False) if i!=garment]
        pairs.append(dict(item=owner,garment=garment,under=below,y=spec.get("y"),ignore=skip.get(garment,[]),
                          missing=[u for u in spec["parts"] if not names([u],ids,"",strict=False)]))
    # A garment that bends with a bone has to be checked against the body on that bone.
    checked = {}
    for pair in pairs:
        checked.setdefault(pair["garment"],set()).update(pair["under"],pair["ignore"])
    for pair in pairs:
        bones = settings["bindings"].get(pair["garment"],{}).get("bones",[])
        pair["unchecked"] = [p["id"] for p in parts if p["id"] in body and p["bone"] in bones and p.get("kind")!="decal"
                             and p["id"] not in checked[pair["garment"]]]
    owners = {p["id"]:item["id"] for _,item in items for p in item["parts"] if p["id"] not in drop}
    return base,dict(slots=worn,hidden=sorted(drop),body=[b for b in body if b not in drop],pairs=pairs,owners=owners)


def outward(points, axis):
    """Surface normals pointing away from the local center line. One center for a whole leg fails near its ends."""
    result = normals(points)
    t = points@axis
    cell = np.clip(((t-t.min())/max(np.ptp(t),1e-9)*40).astype(int),0,39)
    count = np.maximum(np.bincount(cell,minlength=40),1)
    center = np.stack([np.bincount(cell,points[:,k],40)/count for k in range(3)],1)
    radial = points-center[cell]
    radial -= np.outer(radial@axis,axis)
    side = np.einsum("ij,ij->i",result,radial)
    flip = (side<0)&(abs(result@axis)<.7)
    result[flip] *= -1
    return result


def bone_axis(runtime, part):
    if part.get("kind","profile") in character_shapes.SECTIONS:
        return np.array([0,0,1.])
    bone = runtime.bones[part["bone"]]
    axis = np.subtract(bone["tail"],bone["head"])
    return axis/np.linalg.norm(axis)


def coverage(rest, normal, runtime, pairs, step):
    """List the garment's walls and the points they should hide, both taken from the rest pose."""
    info = runtime.rig
    parts = info["parts"]
    _,floor,unit = info["frame"]
    work = []
    for pair in pairs:
        p = parts[pair["garment"]]
        ids = np.arange(p["start"],p["stop"])
        shape = p.get("kind","profile")
        axis = bone_axis(runtime,p)
        # Limbs leave through cuffs, collars and hems, so end faces are not walls.
        wall = abs(normal[ids]@axis)<.7
        if shape in ("shell","cloth"):
            # Neither are the edges of an open front.
            radial = rest[ids]-rest[ids].mean(0)
            radial -= np.outer(radial@axis,axis)
            radial /= np.maximum(np.linalg.norm(radial,axis=1,keepdims=True),1e-9)
            wall &= abs(np.einsum("ij,ij->i",normal[ids],radial))>.5
        ids = ids[wall]
        if len(ids)<6:
            continue
        along = rest[ids]@axis
        for name in pair["under"]:
            under = np.arange(parts[name]["start"],parts[name]["stop"])
            t = rest[under]@axis
            # Leave out the rims, but never the whole of a narrow belt.
            rim = min(step,np.ptp(along)/4)
            keep = (t>along.min()+rim)&(t<along.max()-rim)
            if pair["y"]:
                y = floor-rest[under,2]*unit
                keep &= (y>=pair["y"][0])&(y<=pair["y"][1])
            if keep.any():
                work.append((pair["garment"],name,ids,under[keep],under))
    return work


def poke(xyz, normal, work, step, hems=(), keep=None):
    """Share of the covered points that lie outside the garment above them."""
    rows,trees = [],{}
    for garment,name,wall,under,whole in work:
        surface,out = xyz[wall],normal[wall]
        if garment not in trees:
            trees[garment] = cKDTree(surface)
        p = xyz[under]
        # Requiring all neighbors to agree avoids calling the inner face of a lining the outside.
        dist,near = trees[garment].query(p,k=6,workers=4)
        height = np.einsum("ijk,ijk->ij",p[:,None]-surface[near],out[near])
        beside = np.sqrt(np.maximum(dist**2-height**2,0)).min(1)<1.6*step
        outside = beside&(height.min(1)>step)
        sunk = 0
        if (garment,name) in hems:
            # The other way round: a knee that starts below the hem can still swallow the cloth when it bends.
            dist,near = cKDTree(xyz[whole]).query(surface,k=6,workers=4)
            inward = np.einsum("ijk,ijk->ij",surface[:,None]-xyz[whole][near],normal[whole][near])
            close = np.sqrt(np.maximum(dist**2-inward**2,0)).min(1)<1.6*step
            sunk = int((close&(inward.max(1)<-step)).sum())
        marks = under[outside] if keep is None else keep[under[outside]]
        rows.append(dict(garment=garment,under=name,points=marks,tested=int(beside.sum()),
                         sunk=sunk,
                         outside=float(outside.sum()/max(beside.sum(),1)),
                         depth=float(height.min(1)[outside].max()/step) if outside.any() else 0.))
    return rows


def seen(xyz, marked, step):
    """Which marked points an onlooker can really see, from 24 directions, level and from above."""
    marked = np.flatnonzero(marked)
    found = np.zeros(len(marked),bool)
    if not len(marked):
        return marked
    cell = 1.5*step
    label = np.arange(len(xyz))
    for lift in (0.,.5):
        for turn in np.radians(np.arange(0,360,30)):
            c,s = np.cos(turn),np.sin(turn)
            across,away = xyz[:,0]*c+xyz[:,1]*s,xyz[:,1]*c-xyz[:,0]*s
            down = -xyz[:,2]*np.cos(lift)-away*np.sin(lift)
            depth = -away*np.cos(lift)+xyz[:,2]*np.sin(lift)
            u,v = (across-across.min())/cell+1,(down-down.min())/cell+1
            w,h = int(u.max())+3,int(v.max())+3
            x,y,_,_,front = ownership(u,v,depth,label,w,h)
            found |= depth[marked]>front[y[marked],x[marked]]-1.5*step
    return marked[found]


def bends(weights):
    """Cloth is held by several bones in shares that change along it. A stiff part has one share everywhere."""
    return (weights>.05).sum(1).max()>1 and np.ptp(weights,axis=0).max()>.02


def resting(rest, normal, runtime, worn, step, below=(), owners=None):
    """Worn parts that lie on cloth which bends differently: (cloth, part, cloth points, visible part points)."""
    parts,weights = runtime.rig["parts"],runtime.weights
    span = {n:slice(parts[n]["start"],parts[n]["stop"]) for n in worn}
    bones = {n:weights[span[n]].max(0)>.05 for n in worn}
    cloth = [n for n in worn if bends(weights[span[n]])]
    found = []
    for c in cloth:
        own = np.arange(span[c].start,span[c].stop)
        tree = cKDTree(rest[own])
        for n in worn:
            # A sword or sleeve that swings past a skirt is held by other bones. It does not lie on the skirt.
            # What the cloth covers lies under it, and covers already checks that pair.
            if n==c or (c,n) in below or not (bones[n]&bones[c]).any():
                continue
            # Independently removable items and multi-bone bending garments are layers, not trim riding on cloth.
            if owners is not None and owners.get(c)!=owners.get(n):
                continue
            if bends(weights[span[n]]):
                continue
            # A few thousand evenly spread points give the share as well as all of them.
            stride = max(1,(span[n].stop-span[n].start)//4000)
            ids = np.arange(span[n].start,span[n].stop,stride)
            enough = max(20,60//stride)
            near = tree.query(rest[ids],k=6,workers=4)[1]
            # Moving with the cloth below is what a rider should do.
            if abs(weights[ids]-weights[own[near[:,0]]]).max()<.02:
                continue
            height = np.einsum("ijk,ijk->ij",rest[ids][:,None]-rest[own][near],normal[own][near])
            gap = np.linalg.norm(rest[ids]-rest[own][near[:,0]],axis=1)
            beside = np.sqrt(np.maximum(gap**2-height[:,0]**2,0))<1.6*step
            on = beside&(height.min(1)>0)
            # Trousers that bulge out below a sweater are still under it: a rider has most of itself outside.
            if on.sum()>=enough and on.sum()>(beside&(height.max(1)<0)).sum():
                found.append((c,n,own,ids[on],enough))
    if not found:
        return found
    mark = np.zeros(len(rest),bool)
    for f in found:
        mark[f[3]] = True
    shown = np.zeros(len(rest),bool)
    shown[seen(rest,mark,step)] = True
    return [(c,n,own,ids[shown[ids]]) for c,n,own,ids,enough in found if shown[ids].sum()>=enough]


def swallowed(xyz, normal, riders, step):
    """Share of the visible points of each part that have sunk below the cloth they lay on."""
    rows = []
    for c,n,own,ids in riders:
        near = cKDTree(xyz[own]).query(xyz[ids],k=6,workers=4)[1]
        way = xyz[ids][:,None]-xyz[own][near]
        height = np.einsum("ijk,ijk->ij",way,normal[own][near])
        beside = np.sqrt(np.maximum((way**2).sum(2)-height**2,0)).min(1)<1.6*step
        rows.append(dict(cloth=c,part=n,tested=len(ids),share=float((beside&(height.max(1)<-step)).mean())))
    return rows


def threads(rest, runtime, worn):
    """Neighbors on cloth that several bones bend: (part, points, their neighbors, distance at which a gap opens)."""
    found = []
    for n in worn:
        p = runtime.rig["parts"][n]
        own = np.arange(p["start"],p["stop"])
        if len(own)<200 or not bends(runtime.weights[own]):
            continue
        # A few thousand evenly spread points give the share as well as all of them.
        some = own[::max(1,len(own)//6000)]
        gap,near = cKDTree(rest[own]).query(rest[some],k=7,workers=4)
        # Splats three spreads apart no longer meet. The size is the real one, so closely set splats may move further.
        reach = 3*np.exp(runtime.base[some,10:13].max(1))
        found.append((n,some,own[near[:,1:]],reach))
    return found


def opened(xyz, cloth):
    """Share of points beside a gap: halfway to a neighbor there is no splat near enough to cover the cloth."""
    result = {}
    for n,some,near,reach in cloth:
        p,q = xyz[some][:,None],xyz[near]
        halfway = (p+q)/2
        around = np.concatenate([p,q],1)
        clear = np.linalg.norm(halfway[:,:,None]-around[:,None],axis=3).min(2)
        result[n] = float((clear.max(1)>reach/2).mean())
    return result


def forgotten(xyz, normal, runtime, pairs, body, step):
    """Body parts that pass through a garment although no covers mention them."""
    known = {u for p in pairs for u in p["under"]}
    guess = [dict(garment=p["garment"],under=[b for b in body if b not in known and b not in p["ignore"]],y=None) for p in pairs]
    rows = poke(xyz,normal,coverage(xyz,normal,runtime,guess,step),step)
    return [r for r in rows if r["tested"]>=60 and .03<r["outside"]<.9 and r["depth"]>1.5]


def inspect(v1, pairs, step, body=(), limits=(.002,.06), worn=(), owners=None):
    """Check the rest pose and simple movements. A pair that measures nothing is a failure, not a pass."""
    runtime = rig.Runtime(v1)
    step = step/runtime.rig["frame"][2]
    rest = runtime.base
    normal = np.zeros((len(rest),3))
    for name in {n for p in pairs for n in [p["garment"],*p["under"]]}|set(body)|set(worn):
        p = runtime.rig["parts"][name]
        normal[p["start"]:p["stop"]] = outward(rest[p["start"]:p["stop"],:3].astype(float),bone_axis(runtime,p))
    work = coverage(rest[:,:3].astype(float),normal,runtime,pairs,step)
    missed = forgotten(rest[:,:3].astype(float),normal,runtime,pairs,body,step)
    trunk = ("root","pelvis","spine_lower","chest")
    hems = {(w[0],w[1]) for w in work if runtime.rig["parts"][w[0]]["bone"] in trunk
            and runtime.rig["parts"][w[1]]["bone"] not in trunk}
    # Only the points under test have to move.
    riders = resting(rest[:,:3].astype(float),normal,runtime,list(worn),step,
                     {(p["garment"],u) for p in pairs for u in [*p["under"],*p["ignore"]]},owners=owners)
    cloth = threads(rest[:,:3].astype(float),runtime,worn)
    used = [np.r_[w[2],w[4]] for w in work]+[np.r_[r[2],r[3]] for r in riders]+[np.r_[c[1],c[2].ravel()] for c in cloth]
    used = np.unique(np.concatenate(used)) if used else np.arange(0)
    cloth = [(n,np.searchsorted(used,a),np.searchsorted(used,b),gap) for n,a,b,gap in cloth]
    riders = [(c,n,np.searchsorted(used,a),np.searchsorted(used,b)) for c,n,a,b in riders]
    work = [(g,n,np.searchsorted(used,a),np.searchsorted(used,b),np.searchsorted(used,c)) for g,n,a,b,c in work]
    whole = rest,runtime.weights
    part_weights = runtime.weights[used]
    rest,runtime.weights = rest[used],part_weights
    lifted = rest.copy()
    lifted[:,:3] += normal[used]*1e-3
    runtime.base = rest
    report,attached,torn = {},{},{}
    problems = [f"unlisted: {r['under']} passes through {r['garment']} ({r['outside']:.1%}). Add it to covers, or to ignore after looking"
                for r in missed]
    problems += sorted({f"unlisted: {p['garment']} bends with {u}, but nothing checks it. Add it to covers, or to ignore after looking"
                        for p in pairs for u in p.get("unchecked",[])})
    for pose,rotation in [("rest",{})]+list(POSES.items()):
        rotation = {b:v for b,v in rotation.items() if b in runtime.bones}
        if pose!="rest" and not rotation:
            continue
        xyz = runtime.pose(rotation)[:,:3].astype(float)
        runtime.base = lifted
        out = runtime.pose(rotation)[:,:3]-xyz
        runtime.base = rest
        out /= np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12)
        report[pose] = poke(xyz,out,work,step,hems,used)
        # Cloth that crosses out of sight does no harm, so only what can be seen counts as a failure.
        doubt = [r for r in report[pose] if r["outside"]>limits[pose!="rest"]]
        if doubt:
            runtime.base,runtime.weights = whole
            full = runtime.pose(rotation)[:,:3].astype(float)
            runtime.base,runtime.weights = rest,part_weights
        for r in report[pose]:
            r["visible"] = 0.
            if any(r is d for d in doubt):
                marked = np.zeros(len(whole[0]),bool)
                marked[r["points"]] = True
                r["visible"] = len(seen(full,marked,step))/max(r["tested"],1)
        for r in report[pose]:
            del r["points"]
        problems += [f"{pose}: {r['under']} shows through {r['garment']} ({r['visible']:.1%})"
                     for r in report[pose] if r["visible"]>limits[pose!="rest"]]
        problems += [f"{pose}: {r['garment']} sinks into {r['under']} ({r['sunk']} points)"
                     for r in report[pose] if r["sunk"]>5]
        if pose!="rest":
            sunk = swallowed(xyz,out,riders,step)
            attached[pose] = sunk
            torn[pose] = opened(xyz,cloth)
            problems += [f"{pose}: {n} is pulled apart ({v:.1%}). Raise its blend, or set dense there" for n,v in torn[pose].items() if v>.02]
            problems += [f"{pose}: {r['part']} disappears under {r['cloth']} ({r['share']:.0%}). Bind it on the cloth"
                         for r in sunk if r["share"]>limits[1]]
    tested = {(r["garment"],r["under"]):r["tested"] for r in report["rest"]}
    for pair in pairs:
        empty = [u for u in pair["under"] if not tested.get((pair["garment"],u))]
        if empty or not pair["under"]:
            problems.append(f"unmeasured: {pair['garment']} covers {empty or pair['missing'] or 'nothing'}")
    if riders:
        report["riders"] = attached
    if cloth:
        report["pulled_apart"] = torn
    return report,problems


def dress(outfit, out, compare=None):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    design,plan = compose(outfit,out)
    owners = plan.pop("owners",None)
    rig.write(out/"design.json",design)
    rig.build(out/"design.json",out/"rig")
    v1 = out/"rig/v1"
    info = rig.read(v1/"expressions.json")
    # The same body must come out whatever is worn over it.
    bones = rig.read(v1/"rig_skeleton.json")
    body = {k:info["parts"][k]["hash"] for k in plan["body"]}
    if "contact" in design:
        # Clothes cast shadows on the body, so compare its shape without color.
        table,_ = read_ply(v1/"master.ply")
        cloud = np.stack([table[n] for n in table.dtype.names if not n.startswith("f_dc_")],1)
        body = {k:hashlib.sha256(cloud[info["parts"][k]["start"]:info["parts"][k]["stop"]].tobytes()).hexdigest() for k in body}
    result = dict(plan,body=body,skeleton=hashlib.sha256(json.dumps(bones,sort_keys=True).encode()).hexdigest())
    result["check"],problems = inspect(v1,plan["pairs"],design["step"],plan["body"],
                                       worn=[n for n in info["parts"] if n not in plan["body"]],owners=owners)
    if compare:
        other = rig.read(compare/"wardrobe.json")
        if other["skeleton"]!=result["skeleton"]:
            problems.append("the skeleton differs from the compared outfit")
        changed = [k for k in body if other["body"].get(k,body[k])!=body[k]]
        if changed:
            problems.append(f"body parts differ from the compared outfit: {changed}")
    result.update(status="failed" if problems else "passed",problems=problems)
    rig.write(out/"wardrobe.json",result)
    return result


def bake(design, source, plan, out):
    """Keep a drawing projected over the dressed model as fixed colors on each part."""
    worn = dict(design.get("provides",{}))
    for spec in sorted(plan.values(),key=lambda v:v["order"]):
        worn.update(spec.get("provides",{}))
    solid = copy.deepcopy(design)
    solid.pop("provides",None)
    solid.pop("reference",None)
    follows = {p["id"] for p in solid["parts"] if attach(p,worn)}
    # Clothes shade what they cover. dress works that out again for the outfit in hand, so it is not baked in.
    contact = solid.pop("contact",None) or {}
    reach = float(contact.get("reach",.07*solid["frame"][2]))
    clothes = [k for spec in plan.values() for k in names(spec["parts"],[p["id"] for p in solid["parts"]],"plan")]
    for p in solid["parts"]:
        # Skin near a hem is drawn in shadow. Without the garment that shadow must not cover the whole limb.
        if p["id"] not in clothes and "color" in p and p.get("paint",{}).get("views")!=[]:
            p["paint"] = {"fade":reach,**p.get("paint",{})}
    with tempfile.TemporaryDirectory(dir=source.parent) as folder:
        flat = Path(folder)/"design.json"
        for p in solid["parts"]:
            relocate(p,source.parent,flat.parent)
        drawn = solid["projection"]
        for owner,key in [(drawn,"sheet")]+[(v,"image") for v in drawn.values() if isinstance(v,dict) and "image" in v]:
            owner[key] = Path(os.path.relpath((source.parent/owner[key]).resolve(),flat.parent.resolve())).as_posix()
        rig.write(flat,solid)
        rig.character_layers.build(flat,Path(folder)/"static")
        parts = rig.read(Path(folder)/"static/parts.json")["parts"]
        blob = (Path(folder)/"static/static.ply").read_bytes().split(b"end_header\n",1)[1]
        colors = np.frombuffer(blob,"<f4").reshape(-1,17)[:,6:9]
        (out/"colors").mkdir()
        design = copy.deepcopy(design)
        del design["projection"]
        for p in design["parts"]:
            # Parts that follow @surface change shape with the outfit and keep their plain color.
            if p["id"] in follows or p.get("paint",{}).get("views")==[]:
                continue
            span = parts[p["id"]]
            np.save(out/"colors"/f"{p['id']}.npy",colors[span["start"]:span["stop"]])
            p["baked"] = Path(os.path.relpath((out/"colors"/f"{p['id']}.npy").resolve(),source.parent.resolve())).as_posix()
    return design


def attach(part, provides):
    """Replace @surface hosts with the part that provides the surface. True if there was one."""
    found = False
    for place in [part,part.get("around",{}),part.get("braid",{}),part.get("braid",{}).get("around",{})]+[q.get("around",{}) for q in part.get("locks",[])]+list(part.get("locks",[])):
        host = place.get("host")
        worn = []
        for one in host if isinstance(host,list) else [host]:
            if isinstance(one,str) and one.startswith("@"):
                if one[1:] not in provides:
                    raise ValueError(f"{part['id']}: nothing worn provides {one}")
                one = provides[one[1:]]
                found = True
            worn.append(one)
        if host is not None:
            place["host"] = worn if isinstance(host,list) else worn[0]
    return found


def split(source, plan_path, out):
    """Sort the parts of a finished design into a body and items. The plan maps items to part IDs."""
    if out.exists():
        raise FileExistsError(out)
    # The clothes are still here to hang the hair behind. The body alone could not tell.
    design = character_shapes.tuck(rig.read(source))
    plan = rig.read(plan_path)
    ids = [p["id"] for p in design["parts"]]
    owner = {}
    for name,spec in plan.items():
        if not re.fullmatch(r"[\w-]+",name) or set(spec)-(ITEM_KEYS-{"id"}):
            raise ValueError(f"Bad item: {name}")
        for part in names(spec["parts"],ids,name):
            if part in owner:
                raise ValueError(f"{part} belongs to {owner[part]} and {name}")
            owner[part] = name
    (out/"items").mkdir(parents=True)
    if "projection" in design:
        design = bake(design,source,plan,out)
    table = {p["id"]:p for p in design["parts"]}
    def take(keep, folder):
        chosen = [copy.deepcopy(table[i]) for i in ids if keep(i)]
        for p in chosen:
            relocate(p,source.parent,folder)
        return chosen
    settings = design.get("rig",{})
    for name,spec in plan.items():
        item = dict(id=name,slots=spec.get("slots",[name]),order=spec["order"],covers=spec["covers"],
                    **{k:spec[k] for k in ("hides","provides","ignore","look","looks","rig") if k in spec},
                    parts=take(lambda i:owner.get(i)==name,out/"items"))
        rig.write(out/"items"/f"{name}.json",item)
    base = {k:v for k,v in design.items() if k in BASE_KEYS-{"parts","reference"}}
    base["rig"] = dict(settings,bindings={k:v for k,v in settings.get("bindings",{}).items() if k not in owner})
    base["parts"] = take(lambda i:i not in owner,out)
    rig.write(out/"base.json",base)
    rig.write(out/"outfit.json",dict(base="base.json",items=[f"items/{n}.json" for n in plan]))
    return dict(body=[p["id"] for p in base["parts"]],items={n:[p for p in ids if owner.get(p)==n] for n in plan})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="op",required=True)
    p = subs.add_parser("split")
    p.add_argument("design",type=Path)
    p.add_argument("plan",type=Path)
    p.add_argument("out",type=Path)
    p = subs.add_parser("dress")
    p.add_argument("outfit",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--compare",type=Path,help="Earlier dress output. The body and skeleton must match it")
    args = cli.parse_args()
    if args.op=="split":
        print(json.dumps(split(args.design,args.plan,args.out),ensure_ascii=False))
        return
    result = dress(args.outfit,args.out,args.compare)
    print(json.dumps({k:result[k] for k in ("status","problems","slots","hidden")},ensure_ascii=False,indent=1))
    if result["problems"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
