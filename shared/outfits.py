"""Compose an outfit in source coordinates before sampling, theming and rigging."""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator


def fitted(rows, bands, flare=None):
    """Relative height and diameter multipliers, continuing the end section at hems."""
    a = np.asarray(rows,float)
    b = np.asarray(bands,float)
    if (b.ndim!=2 or b.shape[1]!=3 or len(b)<3 or not np.isfinite(b).all()
            or (np.diff(b[:,0])<=0).any() or (b[:,1:]<=0).any()):
        raise ValueError("Expected increasing [height, width factor, depth factor] bands")
    span = a[-1,0]-a[0,0]
    if span<=0:
        raise ValueError("Invalid fitting host")
    t = (a[:,0]-a[0,0])/span
    # Retain intermediate body measurements even on a sparsely specified garment.
    h = np.unique(np.round(np.r_[b[:,0],t[(t>b[0,0])&(t<b[-1,0])]],12))
    l,r,back,front = PchipInterpolator(t,a[:,1:])(h.clip(0,1)).T
    x,z = (l+r)/2,(back+front)/2
    if flare is not None:
        if type(flare) not in (int,float) or not 0 <= flare <= min(1,b[-1,0]):
            raise ValueError("flare must be a torso fraction at or above the hem")
        # Freeze the reference diameter before the hip profile closes.
        l,r,back,front = PchipInterpolator(t,a[:,1:])(np.minimum(h,flare).clip(0,1)).T
    w = (r-l)*np.interp(h,b[:,0],b[:,1])/2
    d = (front-back)*np.interp(h,b[:,0],b[:,2])/2
    return np.c_[a[0,0]+span*h,x-w,x+w,z-d,z+d].tolist()


def dress(cfg, path, measure, wardrobe=None):
    path = Path(path)
    outfit = json.loads(path.read_text(encoding="utf-8-sig"))
    if set(outfit)-{"remove","parts"} or not isinstance(outfit.get("parts"),list):
        raise ValueError("Outfit requires parts and optional remove")
    old = {p["id"]:p for p in cfg["parts"]}
    if not isinstance(outfit.get("remove",[]),list) or len(old)!=len(cfg["parts"]):
        raise ValueError("Expected a removal list and unique design IDs")
    remove = set(outfit.get("remove",[]))
    if wardrobe and remove:
        raise ValueError("Wardrobe outfits cannot remove base parts. Choose a different outfit instead.")
    if remove-old.keys():
        raise ValueError(f"Unknown outfit removals: {remove-old.keys()}")
    rig = cfg.setdefault("rig",{})
    bindings = rig.setdefault("bindings",{})
    for name in remove:
        bindings.pop(name,None)
    if any(remove.intersection(targets) for targets in rig.get("expressions",{}).values()):
        raise ValueError("Cannot remove expression targets")
    motion = rig.get("physics",{})
    if motion is not False:
        for group,spec in list(motion.get("groups",{}).items()):
            spec["parts"] = [p for p in spec["parts"] if p not in remove]
            if not spec["parts"]:
                del motion["groups"][group]
        if "colliders" in motion:
            motion["colliders"] = [p for p in motion["colliders"] if p not in remove]
    cfg["parts"] = [p for p in cfg["parts"] if p["id"] not in remove]
    base = {p["id"]:p for p in cfg["parts"]}
    names = set(base)
    cover,profiles = {},{}
    for p in outfit["parts"]:
        name = p["id"]
        if name in names:
            raise ValueError("Remove before replacing: "+name)
        names.add(name)
        fit = p.pop("fit",None)
        if wardrobe:
            for spec in (p,fit):
                if spec is None:
                    continue
                for field in ("host","neck"):
                    ref = spec.get(field,"")
                    if ref.startswith("@"):
                        if ref[1:] not in wardrobe["anchors"]:
                            raise ValueError("Unknown body anchor "+ref)
                        spec[field] = wardrobe["anchors"][ref[1:]]
        role = p.get("fabric")
        if role is not None:
            style = cfg.get("outfit_surfaces",{}).get(role,{})
            if not isinstance(style,dict) or set(style)-{"surface","step","material"}:
                raise ValueError("Expected surface, step or material for fabric "+str(role))
            for field,value in style.items():
                p.setdefault(field,value)
        p.setdefault("layer","outer")
        p.setdefault("paint",{"views":[],"fill":0})
        for key in ("front","back"):
            if key in p:
                p[key] = str((path.parent/p[key]).resolve())
        if "masks" in p:
            p["masks"] = [str((path.parent/f).resolve()) for f in p["masks"]]
        if fit is not None:
            if (p.get("kind","profile") not in ("profile","shell") or "masks" in p or "rows" in p
                    or set(fit)-{"host","bands","hide","flare"}):
                raise ValueError("Use fit instead of rows on profiles or shells")
            if type(fit.get("hide",False)) is not bool:
                raise ValueError("hide must be true or false")
            key = fit["host"]
            if key not in base or base[key].get("kind","profile")!="profile":
                raise ValueError("Need retained profile host: "+key)
            host = base[key]
            p["rows"] = fitted(measure(host),fit["bands"],fit.get("flare"))
            p.setdefault("bone",host["bone"])
            if key in bindings and host["bone"]==p["bone"]:
                bindings[name] = bindings[key].copy()
            if fit.get("hide"):
                cover.setdefault(key,[]).append(p)
        if "binding" in p:
            bindings[name] = p.pop("binding")
        if "physics" in p:
            profiles[name] = p.pop("physics")
            if not isinstance(profiles[name],str) or not profiles[name]:
                raise ValueError("Choose a physics profile or fixed")
        cfg["parts"].append(p)
    return cover,profiles


def covered(points, garments, hosts, margin):
    """Mask only the interior, retaining the neckline, hem and shell opening."""
    from .character_shapes import inpoly
    x,y,z = points.T
    hidden = np.zeros(len(x),bool)
    for part in garments:
        surface = hosts[part["id"]]
        cx,r,f,b = surface.fn(y.clip(surface.lo,surface.hi)).T
        power = 2/surface.power
        inside = (y>surface.lo+margin)&(y<surface.hi-margin)
        inside &= (abs(x-cx)/np.maximum(r,1e-8))**power + (
            abs(z-(f+b)/2)/np.maximum((f-b)/2,1e-8))**power < 1
        if "cut" in part:
            inside &= ~((z>(f+b)/2)&inpoly(part["cut"],x,y))
        hidden |= inside
    return hidden


def sleeve_clearance(skirt, sleeve, margin, correct=False):
    """Z-up skirt envelope by height and angle. Return maximum penetration in model units."""
    from scipy.ndimage import maximum_filter
    lo,hi = skirt[:,2].min(),skirt[:,2].max()
    if hi <= lo or margin < 0:
        raise ValueError("Invalid skirt envelope")
    center = (skirt[:,:2].max(0)+skirt[:,:2].min(0))/2
    def polar(p):
        x,y = (p[:,:2]-center).T
        h = np.clip(((p[:,2]-lo)*64/(hi-lo)).astype(int),0,63)
        t = (np.arctan2(y,x)*128/(2*np.pi)).astype(int)%128
        return h,t,np.hypot(x,y)
    h,t,r = polar(skirt)
    grid = np.zeros((64,128))
    np.maximum.at(grid,(h,t),r)
    grid = maximum_filter(grid,(3,3),mode=("nearest","wrap"))
    h,t,r = polar(sleeve)
    inside = (sleeve[:,2]>=lo)&(sleeve[:,2]<=hi)
    depth = np.where(inside,np.maximum(0,grid[h,t]+margin-r),0)
    if correct:
        # Only compress the inner side of a sleeve; never move the arm or skeleton.
        delta = (sleeve[:,:2]-center)/np.maximum(r[:,None],1e-8)
        sleeve[:,:2] += delta*depth[:,None]
    return float(depth.max(initial=0))
