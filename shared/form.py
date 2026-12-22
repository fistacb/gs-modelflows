"""Planes, creases and contact shadows: what keeps a rounded shape from looking like a balloon."""
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9)


def features(item, sections):
    """Bumps that break the outline of a drawn face at an angle: eye sockets, cheeks and the hollow beside the mouth.

    The drawing gives where the eyes, mouth and chin are. How far each area rises is drawing knowledge.
    """
    spec = item["features"]
    if not isinstance(spec,dict) or set(spec)-{"eyes","mouth","chin","strength"} or not {"eyes","mouth","chin"}<=set(spec) or len(spec["eyes"])!=3:
        raise ValueError(f"{item['id']}: features takes eyes [left x, right x, y], mouth y, chin y and optional strength")
    l,r,eye = map(float,spec["eyes"])
    mouth,chin,k = float(spec["mouth"]),float(spec["chin"]),float(spec.get("strength",1))
    if not l<r or not eye<mouth<chin or not 0<=k<=2:
        raise ValueError(f"{item['id']}: features needs left < right, eyes above mouth above chin, strength 0..2")
    ys = [s[0] for s in sections]
    half = float(np.interp(eye,ys,[s[2] for s in sections]))
    c,gap,tall = (l+r)/2,(r-l)/2,chin-eye
    if not .15*half<gap<half:
        raise ValueError(f"{item['id']}: the eyes do not fit on this head")
    # The profile line comes from the rows, which were measured in the side view. Only the sides move,
    # or the mouth and chin would swell past the drawing.
    out = []
    for s in (-1,1):
        out += [[c+s*1.28*gap,eye-.02*tall,.36*half,.24*tall,-.125*half],[c+s*1.42*gap,eye+.5*tall,.3*half,.24*tall,.10*half],
                [c+s*1.2*gap,mouth+.16*tall,.26*half,.18*tall,-.09*half]]
    return [[x,y,rx,ry,a*k] for x,y,rx,ry,a in out]


def planes(item, q, frame):
    """Turn a round section into soft facets. Corners stay on the measured outline, faces sink behind it."""
    spec = item["planes"]
    if not isinstance(spec,dict) or set(spec)-{"corners","strength"} or "corners" not in spec:
        raise ValueError("planes takes corners in degrees (0 front, 90 image right) and strength 0..1")
    corners = np.sort(np.radians(np.asarray(spec["corners"],float))%(2*np.pi))
    k = float(spec.get("strength",.6))
    gaps = np.diff(np.r_[corners,corners[:1]+2*np.pi]) if len(corners)>2 else np.array([9.])
    if not 0<=k<=1 or gaps.max()>np.radians(130) or gaps.min()<np.radians(10):
        raise ValueError("planes: strength 0..1 and corners 10 to 130 degrees apart all the way around")
    on = frame["active"]
    a = np.mod(frame["angle"][on],2*np.pi)
    i = (np.searchsorted(corners,a,side="right")-1)%len(corners)
    half = gaps[i]/2
    d = np.mod(a-corners[i],2*np.pi)-half
    q[on] -= frame["normal"][on]*(k*frame["radius"][on]*(1-np.cos(half)/np.cos(d)))[:,None]
    # Turn the normal most of the way toward the middle of its facet. The corner itself stays a little round.
    turn = -k*d*(1-(abs(d)/half)**6)
    n = frame["normal"][on]
    c,s = np.cos(turn),np.sin(turn)
    frame["normal"][on] = np.c_[n[:,0]*c+n[:,2]*s,n[:,1],n[:,2]*c-n[:,0]*s]


def creases(item, q, colors, frame):
    """Press the fold lines of the drawing into the surface: steep on one side, fading out on the other."""
    on = frame["active"]
    for spec in item["creases"]:
        if not isinstance(spec,dict) or set(spec)-{"path","side","depth","width","ink","flip"} or not {"path","depth","width"}<=set(spec):
            raise ValueError("a crease takes path, depth, width and optional side, ink, flip")
        side = spec.get("side","front")
        path = np.asarray(spec["path"],float)
        depth,width,ink = float(spec["depth"]),float(spec["width"]),float(spec.get("ink",.35))
        if side not in ("front","back","left","right") or path.ndim!=2 or path.shape[1]!=2 or len(path)<2 or not np.isfinite(path).all():
            raise ValueError("crease: side front, back, left or right, and a path of at least two points")
        if depth<0 or width<=0 or not 0<=ink<=1:
            raise ValueError("crease: depth not negative, width positive, ink 0..1")
        # Front and back paths are [x, y] in front coordinates. Left and right are [depth, y].
        axis,face = (0,2) if side in ("front","back") else (2,0)
        sign = 1 if side in ("front","right") else -1
        n = frame["normal"]
        pick = np.flatnonzero(on&(n[:,face]*sign>.05))
        uv = q[pick][:,[axis,1]]
        lo,hi = path.min(0)-3*width,path.max(0)+3*width
        near = ((uv>lo)&(uv<hi)).all(1)
        pick,uv = pick[near],uv[near]
        if not len(pick):
            raise ValueError(f"crease does not touch the {side} of the part")
        seg = np.diff(path,axis=0)
        long = np.linalg.norm(seg,axis=1)
        if long.min()<=0:
            raise ValueError("crease path repeats a point")
        start = np.r_[0,np.cumsum(long)]
        best = np.full(len(uv),np.inf)
        d,t,g = np.zeros(len(uv)),np.zeros(len(uv)),np.zeros((len(uv),2))
        for p,v,l,s in zip(path,seg/long[:,None],long,start):
            u = ((uv-p)@v).clip(0,l)
            off = uv-p-u[:,None]*v
            r = np.linalg.norm(off,axis=1)
            win = r<best
            across = np.array([-v[1],v[0]])*(-1 if spec.get("flip") else 1)
            best[win],d[win],t[win],g[win] = r[win],(r*np.sign(off@across))[win],(s+u[win])/start[-1],across
        w = np.where(d<0,.3*width,width)
        shape = np.exp(-(d/w)**2)*np.sin(np.pi*(.06+.88*t))**.6
        slope = -2*d/w**2*shape
        q[pick] -= n[pick]*(depth*shape)[:,None]
        tilt = np.zeros((len(pick),3))
        tilt[:,axis],tilt[:,1] = g.T
        frame["normal"][pick] = unit(n[pick]+tilt*(depth*slope).clip(-1.2,1.2)[:,None])
        colors[pick] *= (1-ink*np.exp(-(d/(.3*width))**2)*np.sin(np.pi*(.06+.88*t))**.6)[:,None]
    return colors


def contact(q, groups, step, reach, normals, bundle=None):
    """0 in the open, 1 where nearby surfaces cover a point from every side it faces.

    Points with the same bundle number (0 or more) never shade each other. Locks of hair touch everywhere,
    and measuring that contact leaves rows of light dots.
    """
    bundle = np.full(len(q),-1) if bundle is None else np.asarray(bundle)
    # A sparse copy is enough for a soft shadow.
    cell = max(2.2*step,(np.ptp(q,axis=0).prod()/4e7)**(1/3))
    key = np.c_[groups,np.floor(q/cell)].astype(np.int64)
    _,sparse,inverse = np.unique(key,axis=0,return_index=True,return_inverse=True)
    p = q[sparse]
    n = normals[sparse]
    k = np.arange(40)+.5
    y = 1-2*k/len(k)
    a = np.pi*(1+5**.5)*k
    views = np.c_[np.sqrt(1-y*y)*np.cos(a),y,np.sqrt(1-y*y)*np.sin(a)]
    grid = 1.4*step
    covered,total = np.zeros(len(p)),np.zeros(len(p))
    for view in views:
        across = unit(np.cross(view,[0,1,0] if abs(view[1])<.9 else [1,0,0])[None])[0]
        up = np.cross(view,across)
        basis = np.c_[across,up,view]
        full = q@basis
        lo = full[:,:2].min(0)
        ij = np.floor((full[:,:2]-lo)/grid).astype(int)+1
        w,h = ij.max(0)+2
        front = np.full(w*h,-np.inf)
        cell_of = ij[:,0]*h+ij[:,1]
        np.maximum.at(front,cell_of,full[:,2])
        front = maximum_filter(front.reshape(w,h),3)
        facing = (n@view).clip(0)
        facing[facing<.15] = 0
        gap = front[ij[sparse,0],ij[sparse,1]]-full[sparse,2]
        for b in np.unique(bundle[bundle>=0]):
            others = np.full(w*h,-np.inf)
            np.maximum.at(others,cell_of[bundle!=b],full[bundle!=b,2])
            own = np.flatnonzero(bundle[sparse]==b)
            at = ij[sparse[own]]
            gap[own] = maximum_filter(others.reshape(w,h),3)[at[:,0],at[:,1]]-full[sparse[own],2]
        covered += facing*((gap>3.5*step)&(gap<reach))
        total += facing
    value = covered/np.maximum(total,1e-9)
    # Smooth inside each part only, so the shadow stops at the edge of the part that receives it.
    result = np.zeros(len(p))
    for g in np.unique(groups[sparse]):
        own = np.flatnonzero(groups[sparse]==g)
        d,j = cKDTree(p[own]).query(p[own],k=min(48,len(own)))
        d,j = d.reshape(len(own),-1),j.reshape(len(own),-1)
        # Points that face away belong to the other side of a sheet, and fully covered ones are buried inside.
        w = np.exp(-(d/(3.5*cell))**2)*((n[own][j]*n[own][:,None]).sum(2)>.3)*(value[own][j]<.95)+1e-9
        result[own] = (value[own][j]*w).sum(1)/w.sum(1)
    return result[inverse.ravel()]
