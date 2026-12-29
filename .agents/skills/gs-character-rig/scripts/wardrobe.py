"""Split a design into a body and wearable items, dress the body, and check that nothing pokes through."""
import argparse
import copy
import fnmatch
import hashlib
import json
import os
import shutil
import re
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

import rig
from shared import character_shapes, fit as fitting
from shared.character_projection import effective_views, normals, ownership
from shared.ply_io import read_ply
from shared.repeat import pairs, whole

ITEM_KEYS = {"id","slots","order","parts","covers","hides","provides","ignore","look","looks","rig"}
BASE_KEYS = {"frame","step","seed","look","looks","parts","rig","provides","white_threshold","reference","contact","approved","guides"}
# Joint angles for the check of the rig (move). Changing clothes is judged in the standing pose alone. Bones the body lacks are skipped.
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


def relative(path, folder):
    """The path as seen from folder, or in full if it lies on another drive."""
    path,folder = Path(path).resolve(),Path(folder).resolve()
    return Path(os.path.relpath(path,folder)).as_posix() if path.anchor==folder.anchor else path.as_posix()


def relocate(part, src, dst):
    """Image paths are relative to the file that names them. Rewrite them for the composed design."""
    def move(value):
        return relative(src/value,dst)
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
    surface = part.get("surface")
    if isinstance(surface,dict) and surface.get("type")=="texture":
        for key in ("tint","color","height"):
            if key in surface:
                surface[key] = move(surface[key])


def load_item(path, axis=0.):
    """axis: the middle of the figure, for parts that write one side of a pair."""
    item = rig.read(path)
    if set(item)-ITEM_KEYS or not {"id","slots","order","parts","covers"}<=set(item):
        raise ValueError(f"{path.name}: an item needs id, slots, order, parts and covers. Optional: hides, provides, ignore, look, looks, rig")
    if not isinstance(item["slots"],list) or not item["slots"] or not item["parts"] or not isinstance(item["covers"],dict):
        raise ValueError(f"{path.name}: slots is a list, parts is not empty, covers maps a garment part to the parts under it")
    item["parts"] = pairs(item["parts"],axis)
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
    base = whole(rig.read(base_path))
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
        items.append((path,load_item(path,base["frame"][0])))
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
        if set(spec)-{"parts","y"} or not isinstance(spec.get("parts"),list) or not spec["parts"] or not all(isinstance(u,str) for u in spec["parts"]):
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


def hidden_only(work, bare):
    """What the drawing shows in front of a garment does not break through it."""
    if bare is None:
        return work
    left = [(g,n,wall,under[~bare[under]],whole) for g,n,wall,under,whole in work]
    return [w for w in left if len(w[3])]


def inside_profile(points,part,frame):
    """Test rest coordinates against the same continuous surface as the generator."""
    from shared.geometry import Profile
    cx,floor,unit=frame
    x=cx+unit*points[:,0]
    y=floor-unit*points[:,2]
    z=-unit*points[:,1]
    if part.get("kind")=="bones":
        from shared.bones import melt
        return melt(part["bones"]["own"],np.c_[x,y,z],part["bones"]["blend"])<0
    profile=Profile(dict(part,sections=[[h,(l+r)/2,(r-l)/2,f,b] for h,l,r,b,f in part["rows"]]))
    center,radius,_,_=profile.fn(y).T
    valid=abs(x-center)<radius
    valid[valid]=(z[valid]<profile.front(x[valid],y[valid],False)) & (z[valid]>-profile.reach("back",x[valid],y[valid]))
    return valid


def poke(xyz, normal, work, step, hems=(), keep=None, rest_design=None):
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
            candidates = close & (inward.max(1)<-step)
            if rest_design and candidates.any():
                part = next((p for p in rest_design["parts"] if p["id"]==name),None)
                if (part and part.get("kind","profile")=="profile" and part.get("rows")
                        and not any(part.get(k) for k in ("rotate","dome","planes","creases","folds"))):
                    candidates[candidates] = inside_profile(surface[candidates],part,rest_design["frame"])
            sunk = int(candidates.sum())
        marks = under[outside] if keep is None else keep[under[outside]]
        rows.append(dict(garment=garment,under=name,points=marks,tested=int(beside.sum()),
                         sunk=sunk,
                         outside=float(outside.sum()/max(beside.sum(),1)),
                         depth=float(height.min(1)[outside].max()/step) if outside.any() else 0.))
    return rows


def onlookers(xyz, step):
    """What lies in front, seen from 24 directions, level and from above. One set serves every question about one pose."""
    cell = 1.5*step
    label = np.arange(len(xyz))
    views = []
    for lift in (0.,.5):
        for turn in np.radians(np.arange(0,360,30)):
            c,s = np.cos(turn),np.sin(turn)
            across,away = xyz[:,0]*c+xyz[:,1]*s,xyz[:,1]*c-xyz[:,0]*s
            down = -xyz[:,2]*np.cos(lift)-away*np.sin(lift)
            depth = -away*np.cos(lift)+xyz[:,2]*np.sin(lift)
            u,v = (across-across.min())/cell+1,(down-down.min())/cell+1
            w,h = int(u.max())+3,int(v.max())+3
            x,y,_,_,front = ownership(u,v,depth,label,w,h)
            views.append(depth>front[y,x]-1.5*step)
    return np.array(views).any(0)


def seen(xyz, marked, step, shown=None):
    """Which marked points an onlooker can really see. shown: the answer of onlookers for the same points."""
    marked = np.flatnonzero(marked)
    if not len(marked):
        return marked
    return marked[(onlookers(xyz,step) if shown is None else shown)[marked]]


def bends(weights):
    """Cloth is held by several bones in shares that change along it. A stiff part has one share everywhere."""
    return (weights>.05).sum(1).max()>1 and np.ptp(weights,axis=0).max()>.02


def resting(rest, normal, runtime, worn, step, below=(), owners=None):
    """Worn parts that lie on cloth which bends differently: (cloth, part, cloth points, visible part points)."""
    parts,weights = runtime.rig["parts"],runtime.weights
    span = {n:slice(parts[n]["start"],parts[n]["stop"]) for n in worn}
    bones = {n:weights[span[n]].max(0)>.05 for n in worn}
    cloth = [n for n in worn if bends(weights[span[n]])]
    cloth_set = set(cloth)
    found = []
    for c in cloth:
        own = np.arange(span[c].start,span[c].stop)
        tree = cKDTree(rest[own])
        for n in worn:
            # A sword or sleeve that swings past a skirt is held by other bones. It does not lie on the skirt.
            # What the cloth covers lies under it, and covers already checks that pair.
            # Separate wardrobe items or two bending garments are layered clothes, not rigid trim on one cloth.
            if n==c or (c,n) in below or not (bones[n]&bones[c]).any() or n in cloth_set:
                continue
            if owners is not None and owners.get(c)!=owners.get(n):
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


def drawn_bare(design, info, step=1.):
    """The points of the body that a drawing shows, such as the face in front of the hair or the fingers of an open glove."""
    from PIL import ImageDraw
    from scipy.ndimage import binary_dilation, binary_fill_holes
    from shared.drawn import ACROSS, BOX, FINE, unpack
    cx,floor,unit = info["frame"]
    pad = max(2,int(round(step*FINE)))
    bare = np.zeros(max(p["stop"] for p in info["parts"].values()),bool)
    def mark(xyz, normal=None):
        q = np.column_stack([cx+xyz[:,0]*unit,floor-xyz[:,2]*unit,-xyz[:,1]*unit])
        for p in design["parts"]:
            if p["layer"]!="base" or p["id"] not in info["parts"]:
                continue
            at = slice(info["parts"][p["id"]]["start"],info["parts"][p["id"]]["stop"])
            # Only explicitly visible, front-facing base points are exempt.
            # The old drawn polygons remain available to legacy designs.
            runs=p.get("paint",{}).get("observed_runs",{}).get("front",[])
            if runs and normal is not None:
                xy=np.floor(q[at,:2]).astype(int)
                marked=np.zeros(len(xy),bool)
                order=np.argsort(xy[:,1])
                ys=xy[order,1]
                for row,l,r in runs:
                    idx=order[np.searchsorted(ys,row):np.searchsorted(ys,row+1)]
                    marked[idx]|=(xy[idx,0]>=l)&(xy[idx,0]<r)
                bare[at]|=marked & (normal[at,1]<0)
            for view in p.get("drawn",[]):
                if not view["areas"]:
                    continue
                shapes = [unpack(line) for _,line in view["areas"]]
                corner = np.min([s.min(0) for s in shapes],0)-pad-2
                w,h = np.ceil((np.max([s.max(0) for s in shapes],0)+pad+2-corner)*FINE).astype(int)
                pic = Image.new("1",(int(w),int(h)),0)
                pen = ImageDraw.Draw(pic)
                for s in shapes:
                    pen.polygon([tuple(v) for v in (s-corner)*FINE-.5],fill=1)
                mask = binary_dilation(binary_fill_holes(np.array(pic,bool)),BOX,pad)
                spots = q[at][:,[ACROSS[view["side"]],1]]
                x,y = np.floor((spots-corner)*FINE).astype(int).T
                ok = (x>=0)&(y>=0)&(x<w)&(y<h)
                hit = np.zeros(len(spots),bool)
                hit[ok] = mask[y[ok],x[ok]]
                bare[at] |= hit
        return bare
    return mark


def forgotten(xyz, normal, runtime, pairs, body, step, bare=None):
    """Body parts that pass through a garment although no covers mention them."""
    known = {u for p in pairs for u in p["under"]}
    guess = [dict(garment=p["garment"],under=[b for b in body if b not in known and b not in p["ignore"]],y=None) for p in pairs]
    rows = poke(xyz,normal,hidden_only(coverage(xyz,normal,runtime,guess,step),bare),step)
    return [r for r in rows if r["tested"]>=60 and .03<r["outside"]<.9 and r["depth"]>1.5]


def inspect(v1, pairs, step, body=(), limits=(.002,.06), worn=(), owners=None, poses=None, design=None):
    """Check the rest pose, and the poses if given. A pair that measures nothing is a failure, not a pass."""
    runtime = rig.Runtime(v1)
    step = step/runtime.rig["frame"][2]
    rest = runtime.base
    normal = np.zeros((len(rest),3))
    for name in {n for p in pairs for n in [p["garment"],*p["under"]]}|set(body)|set(worn):
        p = runtime.rig["parts"][name]
        normal[p["start"]:p["stop"]] = outward(rest[p["start"]:p["stop"],:3].astype(float),bone_axis(runtime,p))
    bare = drawn_bare(design,runtime.rig,step*runtime.rig["frame"][2])(rest[:,:3].astype(float),normal) if design else None
    work = hidden_only(coverage(rest[:,:3].astype(float),normal,runtime,pairs,step),bare)
    missed = forgotten(rest[:,:3].astype(float),normal,runtime,pairs,body,step,bare)
    trunk = ("root","pelvis","spine_lower","chest")
    hems = {(w[0],w[1]) for w in work if runtime.rig["parts"][w[0]]["bone"] in trunk
            and runtime.rig["parts"][w[1]]["bone"] not in trunk}
    # Only the points under test have to move.
    riders = [] if not poses else resting(rest[:,:3].astype(float),normal,runtime,list(worn),step,
                     {(p["garment"],u) for p in pairs for u in [*p["under"],*p["ignore"]]},owners=owners)
    cloth = threads(rest[:,:3].astype(float),runtime,worn) if poses else []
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
    for pose,rotation in [("rest",{})]+list((poses or {}).items()):
        rotation = {b:v for b,v in rotation.items() if b in runtime.bones}
        if pose!="rest" and not rotation:
            continue
        xyz = runtime.pose(rotation)[:,:3].astype(float)
        runtime.base = lifted
        out = runtime.pose(rotation)[:,:3]-xyz
        runtime.base = rest
        out /= np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12)
        report[pose] = poke(xyz,out,work,step,hems,used,design if pose=="rest" else None)
        # Cloth that crosses out of sight does no harm, so only what can be seen counts as a failure.
        doubt = [r for r in report[pose] if r["outside"]>limits[pose!="rest"]]
        if doubt:
            runtime.base,runtime.weights = whole
            full = runtime.pose(rotation)[:,:3].astype(float)
            runtime.base,runtime.weights = rest,part_weights
            shown = onlookers(full,step)
        for r in report[pose]:
            r["visible"] = 0.
            if any(r is d for d in doubt):
                marked = np.zeros(len(whole[0]),bool)
                marked[r["points"]] = True
                r["visible"] = len(seen(full,marked,step,shown))/max(r["tested"],1)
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


def unit_plan(folder):
    import measured_design as md
    trace = rig.read(folder/"measurement.json")
    if md.digest(folder/"design.json")!=trace["design_sha256"] or rig.read(folder/"plan.json")!=trace["wardrobe"]:
        raise ValueError("Changed design or wardrobe; resolve the measured intent again")
    for proof in trace["sources"].values():
        for path,checksum in proof.get("inputs",{}).items():
            if md.digest(Path(path))!=checksum:
                raise ValueError("Drawing or marks changed; remeasure")
    return trace


def prepare_units(config, project, correction=None):
    import measured_design as md
    if "base_design" in rig.read(config):
        raise ValueError("Independent generation starts from measurements; use the update workflow for an existing assembly")
    design,trace,folder = md.prepare(config,project,correction)
    groups = {k:v["parts"] for k,v in trace["wardrobe"].items()}
    for key in groups:
        if not re.fullmatch(r"[\w-]+",key) or key.casefold()=="body":
            raise ValueError("Use distinct wearable IDs and reserve body for the base")
    if len({k.casefold() for k in groups})!=len(groups):
        raise ValueError("Ambiguous unit names")
    owned = {p for group in groups.values() for p in group}
    body = [p["id"] for p in design["parts"] if p["id"] not in owned]
    trace["units"] = dict(body=body,**groups)
    folder.mkdir(parents=True)
    md.save(design,trace,config,folder)
    return folder


def unit_signature(folder,unit):
    import measured_design as md
    design = rig.read(folder/"design.json")
    trace = unit_plan(folder)
    ids = set(trace["units"][unit])
    # Include the geometry of referenced hosts and the resolved settings of
    # this unit. Never reuse geometry after a reference or attachment changes.
    parts = design.pop("parts")
    for _ in range(len(parts)):
        before = len(ids)
        for part in parts:
            if part["id"] in ids and part.get("host"):
                ids.add(part["host"])
        if len(ids)==before:
            break
    relevant = [p for p in parts if p["id"] in ids or
                (p.get("kind")=="decal" and p.get("host") in ids)]
    files = {}
    def visit(value):
        if isinstance(value,list):
            for item in value: visit(item)
        elif isinstance(value,dict):
            for item in value.values(): visit(item)
        elif isinstance(value,str) and Path(value).is_absolute() and Path(value).is_file():
            files[value] = md.digest(Path(value))
    design.pop("projection",None)
    design.pop("reference",None)
    visit(relevant)
    payload = [design,relevant,files,trace["units"][unit]]
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def make_unit(folder, unit, reuse=None):
    import measured_design as md
    trace = unit_plan(folder)
    if unit not in trace["units"]:
        raise ValueError(f"Unknown unit: {unit}")
    parts = trace["units"][unit]
    dest = folder/"units"/unit
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        target = Path(tmp)/"unit"
        if reuse is None:
            rig.character_layers.build(folder/"design.json",target,select=parts)
        else:
            old = reuse/"units"/unit
            files = unit_files(reuse,[unit])
            if rig.read(old/"unit.json")["signature"]!=unit_signature(folder,unit):
                raise ValueError(f"{unit}: changed inputs or supports; regenerate")
            target.mkdir()
            for file in [*files.values(),old/"static.ply",old/"parts.json"]:
                shutil.copyfile(file,target/file.name)
        index = rig.read(target/"parts.json")["parts"]
        files = {k:str(v["index"])+".npz" for k,v in index.items()}
        rig.write(target/"unit.json",dict(design=trace["design_sha256"],files=files,signature=unit_signature(folder,unit),
                  ply=md.digest(target/"static.ply"),parts=md.digest(target/"parts.json"),
                  hashes={k:md.digest(target/v) for k,v in files.items()}))
        target.rename(dest)
    return dest


def unit_files(folder, keys):
    import measured_design as md
    trace = unit_plan(folder)
    result = {}
    for key in keys:
        base = folder/"units"/key
        info = rig.read(base/"unit.json")
        if md.digest(base/"static.ply")!=info["ply"] or md.digest(base/"parts.json")!=info["parts"]:
            raise ValueError(f"{key}: changed unit output")
        if info["design"]!=trace["design_sha256"] or set(info["files"])!=set(trace["units"][key]):
            raise ValueError(f"{key}: stale unit")
        for name,file in info["files"].items():
            if not re.fullmatch(r"[0-9]+\.npz",file) or md.digest(base/file)!=info["hashes"][name]:
                raise ValueError(f"{name}: changed unit geometry")
            result[name] = base/file
    return result


def assemble_units(folder):
    import measured_design as md
    trace = unit_plan(folder)
    cache = unit_files(folder,trace["units"])
    dest = folder/"full"
    if dest.exists() or (folder/"set").exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        rig.character_layers.build(folder/"design.json",Path(tmp)/"full",reuse=cache)
        (Path(tmp)/"full").rename(dest)
    report = rig.read(dest/"audit.json")
    report["measurement"] = trace
    report["quality"] = "review_required" if rig.read(folder/"design.json").get("reference",{}).get("sheet") else "no_design_drawing"
    rig.write(folder/"audit.json",report)
    out = folder/"set"
    split(folder/"design.json",folder/"plan.json",out,reuse=cache)
    (out/".independent").write_text("1")
    # Bind each wardrobe descriptor to the independently generated geometry.
    for key in trace["units"]:
        path = out/"base.json" if key=="body" else out/"items"/(key+".json")
        rig.write(path.with_suffix(".unit.json"),dict(key=key,source=relative(folder,path.parent),
                  descriptor=md.digest(path),body=md.digest(folder/"units/body/static.ply")))
    return dest


def worn_units(outfit):
    import measured_design as md
    request = rig.read(outfit)
    paths = [outfit.parent/f for f in [request["base"],*request["items"]]]
    sidecars = [p.with_suffix(".unit.json") for p in paths]
    if not any(p.exists() for p in sidecars):
        if (paths[0].parent/".independent").exists():
            raise ValueError("Missing independent unit descriptors")
        return None
    cache = {}
    body = None
    for p,link in zip(paths,sidecars):
        if not link.exists():
            raise ValueError("Do not mix separately generated units with legacy designs")
        meta = rig.read(link)
        if meta["descriptor"]!=md.digest(p):
            raise ValueError(f"{p.name}: changed descriptor; return to the measurements")
        if body is None:
            body = meta["body"]
        if meta["body"]!=body:
            raise ValueError("Incompatible body; resolve against the wearer first")
        folder = (p.parent/meta["source"]).resolve()
        cache.update(unit_files(folder,[meta["key"]]))
    return cache


def dress(outfit, out, compare=None):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    design,plan = compose(outfit,out)
    rig.write(out/"design.json",design)
    cache = worn_units(outfit)
    if cache is None:
        rig.build(out/"design.json",out/"rig")
    else:
        rig.character_layers.build(out/"design.json",out/"assembled",reuse=cache)
        rig.build(out/"assembled",out/"rig")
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
                                       worn=[n for n in info["parts"] if n not in plan["body"]],owners=plan["owners"],design=design)
    if compare:
        other = rig.read(compare/"wardrobe.json")
        if other["skeleton"]!=result["skeleton"]:
            problems.append("the skeleton differs from the compared outfit")
        changed = [k for k in body if other["body"].get(k,body[k])!=body[k]]
        if changed:
            problems.append(f"body parts differ from the compared outfit: {changed}")
    result.update(status="failed" if problems else "passed",problems=problems)
    rig.write(out/"wardrobe.json",result)
    shutil.copyfile(out/"rig/preview.png",out/"preview.png")
    return result


def move(out):
    """Bend a dressed model into the poses. This belongs to rigging, after the clothes fit in the standing pose."""
    worn,design = rig.read(out/"wardrobe.json"),rig.read(out/"design.json")
    v1 = out/"rig/v1"
    parts = rig.read(v1/"expressions.json")["parts"]
    report,problems = inspect(v1,worn["pairs"],design["step"],worn["body"],worn=[n for n in parts if n not in worn["body"]],
                              owners=worn["owners"],poses=POSES,design=design)
    # rig.build runs joint stress tests during dress.
    if not (out/"rig/stress.json").is_file():
        raise ValueError("Missing joint stress report. Run dress first.")
    result = dict(status="failed" if problems else "passed",problems=problems,check=report)
    rig.write(out/"movement.json",result)
    return result


def bake(design, source, plan, out, reuse=None):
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
    solid.pop("reference",None)
    reach = float(contact.get("reach",.07*solid["frame"][2]))
    all_ids = [p["id"] for p in solid["parts"]]
    clothes = [k for spec in plan.values() for k in names(spec["parts"],all_ids,"plan")]
    covered = set(all_ids)-set(clothes)
    for spec in plan.values():
        owned = names(spec["parts"],all_ids,"",strict=False)
        for g,under in (spec.get("covers") or {}).items():
            garments = set(names([g],owned,"",strict=False))
            under_spec = under["parts"] if isinstance(under,dict) else under
            if isinstance(under_spec,list) and all(isinstance(u,str) for u in under_spec):
                for target in names(under_spec,all_ids,"",strict=False):
                    if target not in garments or len(garments)>1:
                        covered.add(target)
    drawn = solid["projection"]
    solid_by_id = {p["id"]:p for p in solid["parts"]}
    for p in solid["parts"]:
        # Covered body parts and inner garments must return to their own color beyond the drawn edge.
        if p["id"] in covered and "color" in p and effective_views(p,drawn,solid_by_id):
            p["paint"] = {"fade":reach,**p.get("paint",{})}
    with tempfile.TemporaryDirectory(dir=source.parent) as folder:
        flat = Path(folder)/"design.json"
        for p in solid["parts"]:
            relocate(p,source.parent,flat.parent)
        for owner,key in [(drawn,"sheet")]+[(v,"image") for v in drawn.values() if isinstance(v,dict) and "image" in v]:
            owner[key] = relative(source.parent/owner[key],flat.parent)
        rig.write(flat,solid)
        rig.character_layers.build(flat,Path(folder)/"static",reuse=reuse)
        parts = rig.read(Path(folder)/"static/parts.json")["parts"]
        blob = (Path(folder)/"static/static.ply").read_bytes().split(b"end_header\n",1)[1]
        colors = np.frombuffer(blob,"<f4").reshape(-1,17)[:,6:9]
        (out/"colors").mkdir()
        design = copy.deepcopy(design)
        del design["projection"]
        design_by_id = {p["id"]:p for p in design["parts"]}
        for p in design["parts"]:
            # Parts that follow @surface change shape with the outfit and keep their plain color.
            if p["id"] in follows or not effective_views(p,drawn,design_by_id):
                continue
            span = parts[p["id"]]
            np.save(out/"colors"/f"{p['id']}.npy",colors[span["start"]:span["stop"]])
            p["baked"] = relative(out/"colors"/f"{p['id']}.npy",source.parent)
    return design


def places(part):
    """Everything in a part that can name a host."""
    return [part,part.get("around",{}),part.get("braid",{}),part.get("braid",{}).get("around",{})]+[q.get("around",{}) for q in part.get("locks",[])]+list(part.get("locks",[]))


def attach(part, provides):
    """Replace @surface hosts with the part that provides the surface. True if there was one."""
    found = False
    for place in places(part):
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


def split(source, plan_path, out, reuse=None):
    """Sort the parts of a finished design into a body and items. The plan maps items to part IDs."""
    if out.exists():
        raise FileExistsError(out)
    design = whole(rig.read(source))
    plan = rig.read(plan_path)
    proof = source.with_name("measurement.json")
    if proof.is_file() and source.name=="design.json":
        trace = rig.read(proof)
        if plan!=trace["wardrobe"] or hashlib.sha256(source.read_bytes()).hexdigest()!=trace["design_sha256"]:
            raise ValueError("Design or wardrobe differs from the measured generation. Correct the intent and rebuild")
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
        design = bake(design,source,plan,out,reuse=reuse)
    table = {p["id"]:p for p in design["parts"]}
    def take(keep, folder):
        chosen = [copy.deepcopy(table[i]) for i in ids if keep(i)]
        for p in chosen:
            relocate(p,source.parent,folder)
        return chosen
    # What lies on another item, like goggles on hair, follows whatever is worn there instead of that one part.
    outer = {}
    for name,spec in sorted(plan.items(),key=lambda v:v[1]["order"]):
        outer.update({surface:part for surface,part in spec.get("provides",{}).items()})
    named = {part:f"@{surface}" for surface,part in outer.items()}
    for p in design["parts"]:
        for place in places(p):
            if owner.get(p["id"]) and isinstance(place.get("host"),str) and place["host"] in named and owner.get(place["host"])!=owner[p["id"]]:
                place["host"] = named[place["host"]]
    settings = design.get("rig",{})
    src_bindings = settings.get("bindings",{})
    for name,spec in plan.items():
        owned = [i for i in ids if owner.get(i)==name]
        inherited = {k:copy.deepcopy(src_bindings[k]) for k in owned if k in src_bindings}
        item_rig = copy.deepcopy(spec["rig"]) if "rig" in spec else {}
        if inherited:
            item_rig["bindings"] = {**inherited,**item_rig.get("bindings",{})}
        item = dict(id=name,slots=spec.get("slots",[name]),order=spec["order"],covers=spec["covers"],
                    **{k:spec[k] for k in ("hides","provides","ignore","look","looks") if k in spec},
                    **({"rig":item_rig} if item_rig else {}),
                    parts=take(lambda i:owner.get(i)==name,out/"items"))
        rig.write(out/"items"/f"{name}.json",item)
    base = {k:v for k,v in design.items() if k in BASE_KEYS-{"parts","reference"}}
    base["rig"] = dict(settings,bindings={k:v for k,v in settings.get("bindings",{}).items() if k not in owner})
    base["parts"] = take(lambda i:i not in owner,out)
    rig.write(out/"base.json",base)
    rig.write(out/"body_only.json",dict(base="base.json",items=[]))
    rig.write(out/"outfit.json",dict(base="base.json",items=[f"items/{n}.json" for n in plan]))
    return dict(body=[p["id"] for p in base["parts"]],items={n:[p for p in ids if owner.get(p)==n] for n in plan})


def bare(base_path, folder):
    """Build a body without clothes and read its outline."""
    outfit = folder/"outfit.json"
    rig.write(outfit,dict(base=relative(base_path,folder),items=[]))
    design,_ = compose(outfit,folder)
    rig.write(folder/"design.json",design)
    rig.character_layers.build(folder/"design.json",folder/"static")
    info = rig.read(folder/"static/parts.json")
    table,_ = read_ply(folder/"static/static.ply")
    return fitting.Body(np.stack([table[k] for k in "xyz"],1),info["frame"],info["parts"])


def fit(clothes, wearer, out):
    """Put the items of one outfit on the body of another. What the wearer's outfit lists, such as hair, stays on."""
    if out.exists():
        raise FileExistsError(out)
    given,kept = rig.read(clothes),rig.read(wearer)
    owner_base,base = clothes.parent/given["base"],wearer.parent/kept["base"]
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        move = fitting.Fit(bare(owner_base,Path(a)),bare(base,Path(b)))
    axis,floor,_ = rig.read(owner_base)["frame"]
    middle = rig.read(base)["frame"][0]
    ids = {b:n for b,n in move.dst.names.items()}
    items = {}
    worn = {p["id"] for n in given["items"] for p in load_item(clothes.parent/n,axis)["parts"]}
    for name in given["items"]:
        path = clothes.parent/name
        item = load_item(path,axis)
        for p in item["parts"]:
            relocate(p,path.parent,out/"items")
        body = {n:b for b,names_ in move.src.names.items() for n in names_}
        def under(patterns):
            """Body parts are named after the bone they share. Other items keep their names."""
            found = []
            for pattern in patterns:
                hit = [n for n in body if fnmatch.fnmatchcase(n,pattern)]
                found += [n for h in hit for n in ids.get(body[h],[])]
                if not hit or "*" in pattern:
                    found.append(pattern)
            return list(dict.fromkeys(found))
        for p in item["parts"]:
            stays = {h for place in places(p) for h in np.atleast_1d(place.get("host") or []).tolist()}-worn-set(body)
            stays = {h for h in stays if not h.startswith("@")}
            if stays:
                raise ValueError(f"{p['id']} lies on {sorted(stays)}, which stays with the owner. Give that item provides in plan.json and split again")
        moved = fitting.item(move,item)
        for old,new in zip(item["parts"],moved["parts"]):
            for key in {"front","back"}&set(new):
                if not isinstance(old[key],str):
                    raise ValueError(f"{old['id']}: the picture of a pattern with match cannot be moved to another body. Give the picture at the size of the design")
                y = np.arange(0,int(2*floor))
                with Image.open((out/"items"/old[key]).resolve()) as im:
                    moved_picture = fitting.picture(old,new,im.convert("RGBA"),axis,middle,key=="back",(y,move.tall(move.chain(old["bone"]),y)))
                (out/"tex").mkdir(parents=True,exist_ok=True)
                Image.fromarray(moved_picture).save(out/"tex"/f"{new['id']}_{key}.png")
                new[key] = f"../tex/{new['id']}_{key}.png"
        bones = {p["id"]:p["bone"] for p in item["parts"]}
        moved["covers"] = {g:(dict(v,parts=under(v["parts"]),**({"y":move.tall(move.chain(bones[g]),v["y"]).tolist()} if v.get("y") else {}))
                              if isinstance(v,dict) else under(v)) for g,v in item["covers"].items()}
        for key in ("ignore",):
            if key in item:
                moved[key] = {g:under(v) for g,v in item[key].items()}
        if "hides" in item:
            moved["hides"] = under(item["hides"])
        items[item["id"]] = moved
    (out/"items").mkdir(parents=True)
    for name,item in items.items():
        rig.write(out/"items"/f"{name}.json",item)
    rig.write(out/"outfit.json",dict(base=relative(base,out),items=[relative(wearer.parent/n,out) for n in kept["items"]]+[f"items/{n}.json" for n in items]))
    return dict(items=list(items),body=round(move.body,3),joints={k:[round(move.src.marks[k],1),round(move.dst.marks[k],1)] for k in move.src.marks if k in move.dst.marks})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="op",required=True)
    p = subs.add_parser("prepare",help="Resolve measurements and placement without sampling")
    p.add_argument("intent",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("--correction")
    p = subs.add_parser("make",help="Generate just the body or one wearable")
    p.add_argument("folder",type=Path)
    p.add_argument("unit")
    p.add_argument("--reuse",type=Path,help="Copy this unchanged unit from an earlier measured run")
    p = subs.add_parser("assemble",help="Use generated units without resampling")
    p.add_argument("folder",type=Path)
    p = subs.add_parser("split")
    p.add_argument("design",type=Path)
    p.add_argument("plan",type=Path)
    p.add_argument("out",type=Path)
    p = subs.add_parser("dress")
    p.add_argument("outfit",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--compare",type=Path,help="Earlier dress output. The body and skeleton must match it")
    p = subs.add_parser("fit",help="Move clothes from the body they were drawn on to another body")
    p.add_argument("clothes",type=Path,help="Outfit of the owner that lists the clothes to take")
    p.add_argument("wearer",type=Path,help="Outfit of the other character that lists what stays on, such as hair")
    p.add_argument("out",type=Path)
    p = subs.add_parser("move",help="Check a dressed model in the poses of the rig")
    p.add_argument("out",type=Path,help="Output of dress")
    args = cli.parse_args()
    if args.op=="prepare":
        print(prepare_units(args.intent,args.project,args.correction))
        return
    if args.op=="make":
        print(make_unit(args.folder,args.unit,args.reuse))
        return
    if args.op=="assemble":
        print(assemble_units(args.folder))
        return
    if args.op=="split":
        print(json.dumps(split(args.design,args.plan,args.out),ensure_ascii=False))
        return
    if args.op=="fit":
        print(json.dumps(fit(args.clothes,args.wearer,args.out),ensure_ascii=False))
        return
    result = move(args.out) if args.op=="move" else dress(args.outfit,args.out,args.compare)
    print(json.dumps({k:result[k] for k in ("status","problems","slots","hidden") if k in result},ensure_ascii=False,indent=1))
    if result["problems"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
