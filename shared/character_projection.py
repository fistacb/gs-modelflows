"""Visibility-tested four-view color projection in source pixels."""
from fnmatch import fnmatchcase

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from .character_shapes import inpoly
from .closeup import fit
from .hue import report, strays
from .texture_sampling import rgb


def normals(q):
    result = np.zeros_like(q)
    tree = cKDTree(q)
    for i in range(0,len(q),16000):
        p = q[tree.query(q[i:i+16000], k=min(16,len(q)))[1]]
        p -= p.mean(1,keepdims=True)
        result[i:i+len(p)] = np.linalg.eigh(p.transpose(0,2,1) @ p)[1][:,:,0]
    result[np.einsum("ij,ij->i",result,q-q.mean(0))<0] *= -1
    return result


def ownership(u,v,depth,labels,w,h):
    x,y = np.rint(u).astype(int),np.rint(v).astype(int)
    valid = (x>=0)&(x<w)&(y>=0)&(y<h)
    x,y = x.clip(0,w-1), y.clip(0,h-1)
    best = np.full((h,w),-np.inf)
    owner = np.full((h,w),-1,int)
    # Scatter nearest centers, then expand their footprint one pixel.
    np.maximum.at(best,(y[valid],x[valid]),depth[valid])
    win = valid & (depth==best[y,x])
    owner[y[win],x[win]] = labels[win]
    z = nd.maximum_filter(best,3)
    out = owner.copy()
    padded = np.pad(best,1,constant_values=-np.inf)
    tags = np.pad(owner,1,constant_values=-1)
    for dy,dx in np.ndindex(3,3):
        ys,xs = slice(dy,dy+h),slice(dx,dx+w)
        hit = padded[ys,xs]==z
        out[hit] = tags[ys,xs][hit]
    return x,y,valid,out,z


def effective_views(item, available=("front","back","right","left"), parts_by_id=None):
    """Views allowed to project onto a part when paint.views is omitted."""
    opt = item.get("paint",{})
    if "views" in opt:
        return tuple(v for v in opt["views"] if v in available)
    if "face" in item:
        return ()
    if item.get("kind")=="decal":
        host = parts_by_id.get(item.get("host")) if parts_by_id is not None else None
        if item.get("bone")=="head" or (isinstance(host,dict) and "face" in host):
            return ()
    return tuple(v for v in available if v not in ("front","back") or v not in item)


def project(cloud, cfg, parts, paint, load, known=None):
    spec = cfg["projection"]
    if not any(k in spec for k in ("front","back","right","left")):
        raise ValueError("projection requires one or more views")
    img = load(spec["sheet"],"RGBA")
    h,w = img.shape[:2]
    def figure(picture, source):
        inside = picture[:,:,3]>127
        if source.get("background"):
            inside &= np.abs(picture[:,:,:3].astype(float)-rgb(source["background"])).sum(2)>source.get("threshold",40)
        return inside
    raw = figure(img,spec)
    cx,floor,unit = cfg["frame"]
    q = cloud[:,:3].astype(float)*unit
    q = np.column_stack((q[:,0]+cx,floor-q[:,2],-q[:,1]))
    x,y,z = q.T
    labels = np.empty(len(q),int)
    n = np.zeros_like(q)
    options = []
    for item in cfg["parts"]:
        part = parts[item["id"]]
        sl = slice(part["start"],part["stop"])
        labels[sl] = part["index"]
        if item.get("kind")=="decal":
            n[sl,2] = 1
        elif known and item["id"] in known:
            # Bent strands and fingers defeat the outward-from-center rule below.
            n[sl] = known[item["id"]]
        elif part["stop"]-part["start"]>=3:
            n[sl] = normals(q[sl])
        opt = item.get("paint",{})
        if set(opt.get("views",[]))-{"front","back","right","left"} or opt.get("fill",0)<0 or not opt.get("fade",1)>0:
            raise ValueError("Invalid paint views or fill for "+item["id"])
        hue = opt.get("hue","any")
        listed = isinstance(hue,list) and hue and all(isinstance(c,str) and len(c)==6 and not set(c.lower())-set("0123456789abcdef") for c in hue)
        if not (listed or hue in ("any","own")) or (hue!="any" and "color" not in item):
            raise ValueError(f"{item['id']}: hue is own, any or a list of pattern colors, and needs the part's color unless it is any")
        for color,reach in opt.get("avoid",[]):
            apart = float(np.abs(rgb(color).astype(float)-rgb(item["color"]).astype(float)).sum()) if "color" in item else np.inf
            if apart<=reach:
                raise ValueError(f"{item['id']}: avoid {color} reaches the part's own color. Use less than {apart:.0f}")
        options.append(opt)
    refused = {}
    base = (cloud[:,6:9]*.28209479+.5)*255
    # Optional material sample for unobserved surfaces. Never copy another
    # part or widen the normal-aware fill radius to cover a large gap.
    for part,opt in zip(parts.values(),options):
        if "swatch" not in opt:
            continue
        l,t,r,b = opt["swatch"]
        if not (0<=l<r<=w and 0<=t<b<=h) or not raw[t:b,l:r].all():
            raise ValueError("Swatch must lie entirely inside the material")
        ids = np.arange(part["start"],part["stop"])
        ids = ids[paint[ids]]
        # Mirror tile boundaries and use a second axis on side-facing surfaces.
        def tile(values,length):
            return length-1-np.abs(np.floor(values).astype(int)%(2*length-2)-(length-1))
        if min(r-l,b-t)<2:
            raise ValueError("Use a swatch at least 2 pixels wide and high")
        sx = tile(x[ids]+z[ids]*.67,r-l)
        sy = tile(y[ids],b-t)
        base[ids] = img[t+sy,l+sx,:3]
    total = np.zeros(len(q))
    colors = np.zeros_like(base)
    core = np.zeros(len(q),bool)
    mirror = np.array([o.get("repeat",False) for o in options],bool)[labels]
    fallback = np.zeros(len(q),bool)
    stats = {}
    axes = dict(front=(x-cx,z,n[:,2]),back=(cx-x,-z,-n[:,2]),
                right=(-z,x,n[:,0]),left=(z,-x,-n[:,0]))
    parts_by_id = {p["id"]:p for p in cfg["parts"]}
    for view in ("front","back","right","left"):
        if view not in spec: continue
        plan = spec[view]
        dx,dep,face = axes[view]
        if plan.get("flip"):
            # One drawn side serves both: read it mirrored.
            dx = -dx
        if "image" in plan:
            # A larger drawing of this side. Parts hide each other on the design's own grid, because on the larger
            # one the gaps between splats would let the parts behind show through.
            view_img = load(plan["image"],"RGBA")
            bg_spec = dict(plan)
            if "background" not in bg_spec and spec.get("background") and (view_img[...,3]>250).all():
                bg_spec["background"] = spec["background"]
                if "threshold" not in bg_spec and "threshold" in spec:
                    bg_spec["threshold"] = spec["threshold"]
            view_raw = figure(view_img,bg_spec)
            # Points are given as in the design: x and y from the front or back, depth and y from a side.
            side = {"front":(1,-cx),"back":(-1,cx),"right":(-1,0),"left":(1,0)}[view]
            turn = -1 if plan.get("flip") else 1
            k,move,off = fit([[[turn*(side[0]*a[0]+side[1]),a[1]],b] for a,b in plan["match"]])
            if off.max()>3:
                raise ValueError(f"{view}: match points disagree by {off.max():.1f} px")
            u,v = dx*k+move[0],y*k+move[1]
            gx,gy,valid,owner,best = ownership(dx-dx.min(),y-y.min(),dep,labels,int(np.ptp(dx))+2,int(np.ptp(y))+2)
            vh,vw = view_raw.shape
            valid &= (u>=0)&(u<=vw-1)&(v>=0)&(v<=vh-1)
            ix,iy = np.rint(u).astype(int).clip(0,vw-1),np.rint(v).astype(int).clip(0,vh-1)
        else:
            view_img = img
            if "background" in plan or "threshold" in plan:
                bg_spec = {**{k:spec[k] for k in ("background","threshold") if k in spec},**plan}
                view_raw = figure(img,bg_spec)
            else:
                view_raw = raw
            scale = plan.get("scale",1)
            if scale<=0 or plan.get("scale_y",1)<=0: raise ValueError("Invalid projection scale")
            u = plan["origin"]+dx*scale
            v = y*plan.get("scale_y",1)+plan.get("offset_y",0)
            ix,iy,valid,owner,best = ownership(u,v,dep,labels,w,h)
            gx,gy = ix,iy
        if "crop" in plan:
            l,t,r,b = plan["crop"]
            valid &= (u>=l)&(u<r)&(v>=t)&(v<b)
        for area in plan.get("exclude",[]):
            keep = area.get("keep",[]) if isinstance(area,dict) else []
            spared = np.array([any(fnmatchcase(p["id"],k) for k in keep) for p in cfg["parts"]],bool)[labels]
            valid &= spared | ~inpoly(area["poly"] if isinstance(area,dict) else area,u,v)
        allowed = np.array([view in effective_views(item,axes,parts_by_id) for item in cfg["parts"]])
        valid &= view_raw[iy,ix] & (owner[gy,gx]==labels) & paint & allowed[labels]
        if view=="front":
            for patch in cfg["parts"]:
                if patch.get("kind")!="decal": continue
                px,py = patch["center"]
                rx,ry = patch["radii"]
                pad = patch.get("mask_pad",1)
                host = labels==parts[patch["host"]]["index"]
                valid &= ~(host & (((x-px)/(rx+pad))**2+((y-py)/(ry+pad))**2<=1))
        # A projected point must belong to this part in the source drawing,
        # not just be the closest generated point to the virtual camera.
        if "image" not in plan and any("observed_runs" in opt for opt in options):
            source_view = "side" if view in ("left","right") else view
            mask = np.zeros((h,w),bool)
            for i,opt in enumerate(options):
                if "observed_runs" not in opt:
                    continue
                own = np.flatnonzero(valid & (labels==i))
                if not len(own):
                    continue
                mask.fill(False)
                for row,start,end in opt["observed_runs"].get(source_view,[]):
                    if 0<=row<h:
                        mask[row,max(0,start):min(w,end)] = True
                valid[own] &= mask[iy[own],ix[own]]
        margin = int(spec.get("margin",4))
        if margin<0: raise ValueError("Negative margin")
        # The rim of the drawn figure is mixed with the background: skip it, and never spread it to hidden sides.
        rim = nd.distance_transform_edt(view_raw)[iy,ix]
        pixel = k if "image" in plan else plan.get("scale",1)
        valid &= rim>min(margin,2)*pixel
        size = 2*margin+1
        inner = (nd.minimum_filter(owner,size)[gy,gx]==labels)&(nd.maximum_filter(owner,size)[gy,gx]==labels)
        if view in ("front","back"):
            copy = valid & inner & mirror & ~fallback
            base[copy] = view_img[iy[copy],ix[copy],:3]
            fallback |= copy
        else:
            valid &= ~mirror | inner
        valid &= (face>.3)&(n[:,1]<=.8)&(dep>=best[gy,gx]-spec.get("tolerance",2.5))
        for i,opt in enumerate(options):
            # Colors that belong to a neighbor, such as skin beside a lock of hair.
            for color,reach in opt.get("avoid",[]):
                own = np.flatnonzero(valid&(labels==i))
                near = np.abs(view_img[iy[own],ix[own],:3].astype(float)-rgb(color)).sum(1)<reach
                valid[own[near]] = False
            hue = opt.get("hue","any")
            if hue!="any":
                own = np.flatnonzero(valid&(labels==i))
                also = [rgb(c) for c in hue] if isinstance(hue,list) else ()
                tones = view_img[iy[own],ix[own],:3]
                gone = strays(tones,rgb(cfg["parts"][i]["color"]),also)
                valid[own[gone]] = False
                refused.setdefault(i,[]).append((tones[gone],len(own)))
        if not valid.any():
            raise ValueError(f"projection {view} colors nothing: check origin, crop, exclude or match")
        weight = face[valid]**3
        colors[valid] += weight[:,None]*view_img[iy[valid],ix[valid],:3]
        total[valid] += weight
        core |= valid & inner & (face>.6) & (rim>margin*pixel)
        stats[view] = int(valid.sum())
    direct = total>0
    base[direct] = colors[direct]/total[direct,None]
    filled = 0
    for item,part,opts in zip(cfg["parts"],parts.values(),options):
        ids = np.arange(part["start"],part["stop"])
        src = ids[core[ids]]
        if "fade" in opts and "color" in item:
            # Less than half as bright as the part's own color is the shadow of a garment. It stays where it is drawn.
            src = src[base[src].sum(1)>.5*rgb(item["color"]).astype(float).sum()]
        dst = ids[~direct[ids]&~fallback[ids]&paint[ids]]
        limit = opts.get("fill",np.inf)
        if not len(src) or not len(dst) or limit==0: continue
        tree = cKDTree(q[src])
        for i in range(0,len(dst),8192):
            target = dst[i:i+8192]
            dist,nb = tree.query(q[target],k=list(range(1,min(len(src),24)+1)))
            dots = np.einsum("ijk,ik->ij",n[src[nb]],n[target])
            weights = (.03+np.maximum(0,dots)**2)/np.maximum(.5,dist)
            weights[dist>limit] = 0
            ok = weights.sum(1)>0
            spread = np.einsum("ij,ijk->ik",weights[ok],base[src[nb[ok]]])/weights[ok].sum(1)[:,None]
            if "fade" in opts:
                # The shadow at the edge of a garment ends within this distance. Beyond it the part has its own color.
                near = np.exp(-(dist[ok,0]/opts["fade"])**2)[:,None]
                spread = spread*near+base[target[ok]]*(1-near)
            base[target[ok]] = spread
            filled += int(ok.sum())
    cloud[:,6:9] = (np.clip(base,0,255)/255-.5)/.28209479
    own = [rgb(p["color"]).astype(float) if "color" in p else None for p in cfg["parts"]]
    seen = [i for i,(item,o) in enumerate(zip(cfg["parts"],options)) if own[i] is not None and "hue" not in o and effective_views(item,axes,parts_by_id) and direct[labels==i].any()]
    bleed = report(q,base,labels,[p["id"] for p in cfg["parts"]],own,seen)
    lost = {}
    for i,found in refused.items():
        tones,count = np.concatenate([f[0] for f in found]),sum(f[1] for f in found)
        if len(tones)>.5*max(count,1):
            # Either a neighbor covers the part, or the color in the design was never measured.
            lost[cfg["parts"][i]["id"]] = dict(share=round(len(tones)/count,3),drawn="".join(f"{int(v):02x}" for v in np.median(tones,axis=0)))
    return dict(bleed=bleed, lost=lost, direct=stats, repeated=int((fallback&~direct).sum()), filled=filled)
