"""Body parts as splats placed directly around bones. No mesh is involved.

A limb is a bone from a to b with oval sections along it: t (0 at a, 1 at b), half sizes w and d,
the offsets cu and cv of the section centre from the bone, and optionally cap, how far the two rounded ends reach. Neighbouring limbs melt into each other.
"""
import numpy as np


def axes(limb):
    a,b = np.asarray(limb["a"],float),np.asarray(limb["b"],float)
    size = np.linalg.norm(b-a)
    if not np.isfinite(size) or size<1e-6: raise ValueError("bone without length")
    e = (b-a)/size
    # Depth is the second axis of a section. A bone along the depth, such as a foot, uses height instead.
    k = np.clip((abs(e[2])-.6)/.35,0,1); k = k*k*(3-2*k)
    v = np.array([0,-k,1-k]); v -= (v@e)*e; v /= np.linalg.norm(v)
    return a,size,e,np.cross(e,v),v


def ends(limb):
    if "cap" in limb: return [max(float(c),1e-3) for c in limb["cap"]]
    return [min(limb["w"][i],limb["d"][i]) for i in (0,-1)]


def field(limb, p, facing=False):
    """Approximate distance to the limb surface, negative inside."""
    a,size,e,u,v = axes(limb)
    q = np.asarray(p,float)-a
    s = q@e/size
    t = np.clip(s,limb["t"][0],limb["t"][-1])
    w,d,cu,cv = (np.interp(t,limb["t"],limb[k]) for k in ("w","d","cu","cv"))
    first,last = ends(limb)
    c = np.where(s<t,first,last)
    x,y,z = (q@u-cu)/w,(q@v-cv)/d,(s-t)*size/c
    r = np.sqrt(x*x+y*y+z*z)
    f = r*(r-1)/np.maximum(np.sqrt((x/w)**2+(y/d)**2+(z/c)**2),1e-9)
    if not facing: return f
    n = np.outer(x/w,u)+np.outer(y/d,v)+np.outer(z/c,e)
    return f,n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)


def melt(limbs, p, blend):
    """Union with a fillet where surfaces meet at an angle. Surfaces that continue each other do not swell."""
    f,n = (np.array(v) for v in zip(*(field(l,p,True) for l in limbs)))
    first = f.argmin(0); each = np.arange(f.shape[1])
    low = f[first,each]
    share = np.clip(2-2*(n*n[first,each]).sum(2),0,1)
    return low-blend*np.log(1+(share*np.exp(-(f-low)/blend)).sum(0))


def rings(limb, step, caps=True):
    a,size,e,u,v = axes(limb)
    t0,t1 = limb["t"][0],limb["t"][-1]
    s = np.linspace(t0,t1,max(3,int(np.ceil((t1-t0)*size/step))+1))
    rows = [(k,1.,0.) for k in s]
    if caps:
        for end,sign,c in ((t0,-1,ends(limb)[0]),(t1,1,ends(limb)[1])):
            # A flat end still needs rings across its whole width.
            across = max(c,*(np.interp(end,limb["t"],limb[k]) for k in ("w","d")))
            turn = np.linspace(0,np.pi/2,max(3,int(np.ceil(across*np.pi/2/step))+1))[1:]
            rows += [(end,np.cos(h),sign*c*np.sin(h)) for h in turn]
    out = []
    for i,(k,shrink,over) in enumerate(rows):
        w,d,cu,cv = (float(np.interp(k,limb["t"],limb[n])) for n in ("w","d","cu","cv"))
        n = max(8,int(np.ceil(2*np.pi*max(w,d)*shrink/step)))
        h = (np.arange(n)+.5*(i%2))*2*np.pi/n
        out.append(a+(k*size+over)*e+np.outer(cu+w*shrink*np.cos(h),u)+np.outer(cv+d*shrink*np.sin(h),v))
    return np.vstack(out)


def surface(shape, step):
    """Points and outward normals of the part's own share of the melted body."""
    own,near,blend = shape["own"],shape.get("near",[]),float(shape["blend"])
    if not own or not blend>0: raise ValueError("bones need limbs and a positive blend")
    everyone = own+near
    q = np.vstack([rings(l,step*.85) for l in own])
    def slope(p):
        h = 1e-2
        return np.stack([(melt(everyone,p+h*i,blend)-melt(everyone,p-h*i,blend))/(2*h) for i in np.eye(3)],1)
    # Points well inside the joined body belong to no surface.
    q = q[melt(everyone,q,blend)>-3*blend-step]
    for _ in range(4):
        g = slope(q)
        q = q-g*(melt(everyone,q,blend)/np.maximum((g*g).sum(1),.05))[:,None]
    mine = np.min([field(l,q) for l in own],0)
    keep = abs(melt(everyone,q,blend))<step*.5
    if near: keep &= mine<=np.min([field(l,q) for l in near],0)+step
    q = q[keep]
    # Points that slid together near a joint would shine through as a dense seam.
    q = q[np.unique(np.floor(q/(step*.7)).astype(int),axis=0,return_index=True)[1]]
    if len(q)<10: raise ValueError("a part vanished inside its neighbours")
    g = slope(q)
    if "clip" in shape:
        # Cloth cut level, such as a neckline or a waist.
        inside = (q[:,1]>=shape["clip"][0])&(q[:,1]<=shape["clip"][1])
        q,g = q[inside],g[inside]
        if len(q)<10: raise ValueError("a part vanished outside its ends")
    if "floor" in shape: q[:,1] = np.minimum(q[:,1],shape["floor"])
    return q,g/np.maximum(np.linalg.norm(g,axis=1,keepdims=True),1e-9)


def extent(limbs, step=1.):
    """Left, right, back and front of the limbs at every pixel row."""
    q = np.vstack([rings(l,step*.7) for l in limbs])
    y = np.rint(q[:,1]).astype(int)
    out = {}
    order = np.argsort(y); q,y = q[order],y[order]
    for part in np.split(np.arange(len(y)),np.flatnonzero(np.diff(y))+1):
        x,z = q[part,0],q[part,2]
        if np.ptp(x)>1 and np.ptp(z)>1: out[int(y[part[0]])] = [float(x.min()),float(x.max()),float(z.min()),float(z.max())]
    return out


def refit(q, before, after):
    """Follow the sections that the layout trimmed to the clothes."""
    b,a = np.asarray(before,float),np.asarray(after,float)
    q = q.copy()
    for i,(l,r) in ((0,(1,2)),(2,(3,4))):
        l0,r0,l1,r1 = (np.interp(q[:,1],m[:,0],m[:,k]) for m in (b,a) for k in (l,r))
        # Points beyond the sections, in a fillet, keep their distance.
        share = np.clip((q[:,i]-l0)/np.maximum(r0-l0,1e-6),0,1)
        q[:,i] += l1-l0+share*((r1-l1)-(r0-l0))
    return q


def splats(item, rows, step):
    q,normal = surface(item["bones"],step)
    if item.get("kind")!="bones": q = refit(q,item["bone_rows"],rows)
    along = q[:,1]-q[:,1].min()
    c = q-q.mean(0)
    radius = np.hypot(c[:,0],c[:,2])
    level,start = np.unique(np.round(along/step).astype(int),return_inverse=True)
    mean = np.maximum(np.bincount(start,radius)/np.bincount(start),1e-3)
    return q,dict(along=along,angle=np.arctan2(c[:,0],c[:,2]),radius=mean[start],normal=normal,active=np.ones(len(q),bool),
                  radius_at=lambda v:np.interp(v,level*step,mean))
