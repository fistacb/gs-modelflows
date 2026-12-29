"""How the parts of a design lie in each other: clothes around the body, and the pieces of the body on one another.

around() widens the corners of a garment until the body under it fits. loose() names what was estimated wrong."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

SOLID = ("profile","shell","cloth")
ROUND = 2.   # exponent of an ellipse
BOX = 8.     # from here on a section is a box for the eye
TURN = np.radians(np.arange(0,360,7.5))


def section(part, y):
    """Center and half size across and in depth at each height."""
    v = np.array(part["rows"],float)
    l,r,b,f = PchipInterpolator(v[:,0],v[:,1:])(y).T
    return (l+r)/2,(r-l)/2,(b+f)/2,(f-b)/2


def solid(part):
    return part.get("kind","profile") in SOLID and "rows" in part


def heights(*parts):
    lo,hi = max(p["rows"][0][0] for p in parts),min(p["rows"][-1][0] for p in parts)
    return np.linspace(lo,hi,max(2,int(hi-lo)//2)) if hi>lo else np.empty(0)


def surface(part, y):
    """[height, turn, (x, depth)] of its outline."""
    x,a,z,b = section(part,y)
    e = 2/part.get("exponent",ROUND)
    s,c = [np.sign(v)*abs(v)**e for v in (np.sin(TURN),np.cos(TURN))]
    return np.stack([x[:,None]+a[:,None]*s,z[:,None]+b[:,None]*c],2)


def within(garment, y, q):
    """Place of each point in the garment as a share of its half width and half depth. The valleys of its folds are its inside."""
    x,a,z,b = section(garment,y)
    fold = garment.get("flutes",{})
    if fold:
        lo,hi = garment["rows"][0][0],garment["rows"][-1][0]
        start = fold.get("start",0)
        sink = fold.get("depth",0)*np.clip(((y-lo)/(hi-lo)-start)/(1-start),0,1)**fold.get("power",1)
        a,b = np.maximum(a-sink,1e-6),np.maximum(b-sink,1e-6)
    return abs(q[...,0]-x[:,None])/np.maximum(a,1e-6)[:,None],abs(q[...,1]-z[:,None])/np.maximum(b,1e-6)[:,None]


def around(parts):
    """Between the measured width and the measured depth no drawing gives the section. Make it as full as the body under it needs."""
    body = [p for p in parts if p.get("layer")=="base" and solid(p)]
    for g in parts:
        if g.get("layer")=="base" or not solid(g) or "exponent" in g or "opening" in g:
            continue
        need = ROUND
        for p in body:
            y = heights(g,p)
            if not len(y):
                continue
            u,w = within(g,y,surface(p,y))
            # A point beyond the measured width or depth is no question of the corners.
            on = (u<1)&(w<1)&(u**ROUND+w**ROUND>1)
            if not on.any():
                continue
            lo,hi = np.full(on.sum(),ROUND),np.full(on.sum(),BOX)
            for _ in range(20):
                mid = (lo+hi)/2
                out = u[on]**mid+w[on]**mid>1
                lo,hi = np.where(out,mid,lo),np.where(out,hi,mid)
            need = max(need,float(hi.max()))
        if need>ROUND:
            g["exponent"] = round(need,2)


def cloud(part):
    """Some points on the surface of a part of the body."""
    if solid(part):
        y = np.linspace(part["rows"][0][0],part["rows"][-1][0],40)
        q = surface(part,y)
        return np.c_[q[...,0].ravel(),np.repeat(y,len(TURN)),q[...,1].ravel()]
    if part.get("kind")=="hand":
        return np.array([part["wrist"]],float) if "wrist" in part else None
    found = []
    locks = part.get("locks") or ([part] if "path" in part else [])
    for lock in locks:
        if not isinstance(lock,dict) or np.shape(lock.get("path"))[-1:]!=(3,):
            return None
        c = np.array(lock["path"],float)
        w = np.broadcast_to(lock["width"],len(c))/2
        d = np.broadcast_to(lock.get("thickness",part.get("thickness",w*.9)),len(c))/2
        t,s = np.arange(len(c)),np.linspace(0,len(c)-1,30)
        c,w,d = np.stack([np.interp(s,t,v) for v in c.T],1),np.interp(s,t,w),np.interp(s,t,d)
        way = np.gradient(c[:,:2],axis=0); way /= np.maximum(np.linalg.norm(way,axis=1),1e-9)[:,None]
        off = np.c_[-way[:,1],way[:,0]]
        found.append(c)
        for a in TURN:
            found.append(np.c_[c[:,:2]+off*(w*np.cos(a))[:,None],c[:,2]+d*np.sin(a)])
    return np.concatenate(found) if found else None


def fit_unseen(parts, unseen, reach):
    """Trim estimated whole body parts so they sit inside the measured garments that enclose them."""
    base_solids = [p for p in parts if p["layer"]=="base" and solid(p)]
    margin = max(1.,reach/2)
    for p in parts:
        if p["id"] not in unseen or p["layer"]!="base" or not solid(p):
            continue
        others = [b for b in base_solids if b["id"]!=p["id"]]
        rows = np.array(p["rows"],float)
        y = rows[:,0]
        changed = False
        for g in parts:
            if g["layer"]=="base" or not solid(g) or "opening" in g:
                continue
            glo,ghi = g["rows"][0][0],g["rows"][-1][0]
            on = (y>=glo)&(y<=ghi)
            if not on.any():
                continue
            x,a,z,b = section(g,y[on])
            px = (rows[on,1]+rows[on,2])/2
            pz = (rows[on,3]+rows[on,4])/2
            if (((px-x)/np.maximum(a,1e-6))**2+((pz-z)/np.maximum(b,1e-6))**2>.25).any():
                continue
            ga = np.gradient(a,y[on]) if len(y[on])>1 else np.zeros_like(a)
            gb = np.gradient(b,y[on]) if len(y[on])>1 else np.zeros_like(b)
            open_ = np.maximum(abs(ga),abs(gb))>1
            idx = np.flatnonzero(on)
            for j,r_i in enumerate(idx):
                if open_[j]:
                    continue
                lim = [x[j]-a[j]+margin,x[j]+a[j]-margin,z[j]-b[j]+margin,z[j]+b[j]-margin]
                if lim[0]>=lim[1] or lim[2]>=lim[3]:
                    continue
                # Skip a side that lies inside another body part (e.g. skull front inside face).
                ext = [(rows[r_i,1],pz[j]),(rows[r_i,2],pz[j]),(px[j],rows[r_i,3]),(px[j],rows[r_i,4])]
                in_other = [False]*4
                for o in others:
                    if o["rows"][0][0]<=y[r_i]<=o["rows"][-1][0]:
                        for k in range(4):
                            u,w = within(o,np.array([y[r_i]]),np.array([[[ext[k][0],ext[k][1]]]]))
                            if u[0,0]<=1 and w[0,0]<=1:
                                in_other[k] = True
                if not in_other[0] and rows[r_i,1]<lim[0]:
                    rows[r_i,1] = round(lim[0],1); changed = True
                if not in_other[1] and rows[r_i,2]>lim[1]:
                    rows[r_i,2] = round(lim[1],1); changed = True
                if not in_other[2] and rows[r_i,3]<lim[2]:
                    rows[r_i,3] = round(lim[2],1); changed = True
                if not in_other[3] and rows[r_i,4]>lim[3]:
                    rows[r_i,4] = round(lim[3],1); changed = True
        if changed:
            p["rows"] = rows.tolist()


def loose(parts, unseen, reach):
    """{part: mistake}: parts of the body that no drawing shows, but that reach out of the clothes over them, and parts that touch no other.

    unseen: the parts that were estimated as a whole. reach: how far a point read in the drawing may be off."""
    wrong = {}
    base_solids = [p for p in parts if p["layer"]=="base" and solid(p)]
    for p in parts:
        if p["id"] not in unseen or p["layer"]!="base" or not solid(p):
            continue
        others = [b for b in base_solids if b["id"]!=p["id"]]
        for g in parts:
            if g["layer"]=="base" or not solid(g) or "opening" in g:
                continue
            y = heights(g,p)
            if not len(y):
                continue
            x,a,z,b = section(g,y)
            px,_,pz,_ = section(p,y)
            # A trouser leg lies beside the middle of the hips. It does not go around them.
            if (((px-x)/np.maximum(a,1e-6))**2+((pz-z)/np.maximum(b,1e-6))**2>.25).any():
                continue
            # The body leaves a garment through the neck and the hem, where the outline closes.
            open_ = np.maximum(abs(np.gradient(a,y)),abs(np.gradient(b,y)))>1
            _,pa,_,pb = section(p,y)
            over = np.stack([(x-a)-(px-pa),(px+pa)-(x+a),(z-b)-(pz-pb),(pz+pb)-(z+b)])
            over[:,open_] = 0
            # A side of an unseen body part that sits inside another body part (e.g. skull inside face) is not poking out.
            extremes = np.stack([np.c_[px-pa,pz],np.c_[px+pa,pz],np.c_[px,pz-pb],np.c_[px,pz+pb]])
            for o in others:
                lo,hi = o["rows"][0][0],o["rows"][-1][0]
                on = (y>=lo)&(y<=hi)
                if not on.any():
                    continue
                for k in range(4):
                    u,w = within(o,y[on],extremes[k,on,None,:])
                    over[k,on] = np.where((u[:,0]<=1)&(w[:,0]<=1),0,over[k,on])
            for k,column in enumerate(("left","right","back","front")):
                if over[k].max()>reach/2:
                    at = int(over[k].argmax())
                    limit = (x-a,x+a,z-b,z+b)[k][at]
                    wrong.setdefault(p["id"],[]).append(f"{column} reaches {over[k][at]:.0f} out of {g['id']} at y {y[at]:.0f}, whose {column} is {limit:.0f} there")
    body = {p["id"]:q for p in parts if p["layer"]=="base" and p.get("kind")!="decal" and (q := cloud(p)) is not None}
    solids = {p["id"]:p for p in parts if p["id"] in body and solid(p)}
    for name,q in body.items():
        gap = np.inf
        for other,r in body.items():
            if other==name:
                continue
            gap = min(gap,cKDTree(r).query(q)[0].min())
            if other in solids:
                rows = solids[other]["rows"]
                on = q[(q[:,1]>=rows[0][0])&(q[:,1]<=rows[-1][0])]
                if len(on):
                    u,w = within(solids[other],on[:,1],on[:,None,[0,2]])
                    if ((u<=1)&(w<=1)).any():
                        gap = 0
        # Samples of a round surface stand apart, so a gap below their pitch says nothing.
        if np.isfinite(gap) and gap>2*reach:
            wrong.setdefault(name,[]).append(f"it ends {gap:.0f} away from the rest of the body. Extend its points to where it is joined, under what hides that place")
    return {n:"; ".join(v) for n,v in wrong.items()}
