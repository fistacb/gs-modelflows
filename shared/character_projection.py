"""Visibility-tested four-view color projection in source pixels."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from .character_shapes import inpoly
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


def project(cloud, cfg, parts, paint, load, known=None):
    spec = cfg["projection"]
    if not any(k in spec for k in ("front","back","right","left")):
        raise ValueError("projection requires one or more views")
    img = load(spec["sheet"],"RGBA")
    h,w = img.shape[:2]
    raw = img[:,:,3]>127
    if "background" in spec:
        raw &= np.abs(img[:,:,:3].astype(float)-rgb(spec["background"])).sum(2)>spec.get("threshold",40)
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
        if set(opt.get("views",[]))-{"front","back","right","left"} or opt.get("fill",0)<0:
            raise ValueError("Invalid paint views or fill for "+item["id"])
        options.append(opt)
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
    for view in ("front","back","right","left"):
        if view not in spec: continue
        plan = spec[view]
        dx,dep,face = axes[view]
        scale = plan.get("scale",1)
        if scale<=0 or plan.get("scale_y",1)<=0: raise ValueError("Invalid projection scale")
        u = plan["origin"]+dx*scale
        v = y*plan.get("scale_y",1)+plan.get("offset_y",0)
        ix,iy,valid,owner,best = ownership(u,v,dep,labels,w,h)
        if "crop" in plan:
            l,t,r,b = plan["crop"]
            valid &= (u>=l)&(u<r)&(v>=t)&(v<b)
        for poly in plan.get("exclude",[]):
            valid &= ~inpoly(poly,u,v)
        allowed = np.array([view in o.get("views",axes) for o in options])
        valid &= raw[iy,ix] & (owner[iy,ix]==labels) & paint & allowed[labels]
        if view=="front":
            for patch in cfg["parts"]:
                if patch.get("kind")!="decal": continue
                px,py = patch["center"]
                rx,ry = patch["radii"]
                pad = patch.get("mask_pad",1)
                host = labels==parts[patch["host"]]["index"]
                valid &= ~(host & (((x-px)/(rx+pad))**2+((y-py)/(ry+pad))**2<=1))
        margin = int(spec.get("margin",4))
        if margin<0: raise ValueError("Negative margin")
        size = 2*margin+1
        inner = (nd.minimum_filter(owner,size)[iy,ix]==labels)&(nd.maximum_filter(owner,size)[iy,ix]==labels)
        if view in ("front","back"):
            copy = valid & inner & mirror & ~fallback
            base[copy] = img[iy[copy],ix[copy],:3]
            fallback |= copy
        else:
            valid &= ~mirror | inner
        valid &= (face>.3)&(n[:,1]<=.8)&(dep>=best[iy,ix]-spec.get("tolerance",2.5))
        weight = face[valid]**3
        colors[valid] += weight[:,None]*img[iy[valid],ix[valid],:3]
        total[valid] += weight
        core |= valid & inner & (face>.6)
        stats[view] = int(valid.sum())
    direct = total>0
    base[direct] = colors[direct]/total[direct,None]
    filled = 0
    for part,opts in zip(parts.values(),options):
        ids = np.arange(part["start"],part["stop"])
        src = ids[core[ids]]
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
            base[target[ok]] = np.einsum("ij,ijk->ik",weights[ok],base[src[nb[ok]]])/weights[ok].sum(1)[:,None]
            filled += int(ok.sum())
    cloud[:,6:9] = (np.clip(base,0,255)/255-.5)/.28209479
    return dict(direct=stats, repeated=int((fallback&~direct).sum()), filled=filled)
