"""Procedural surface finishes in source-image units, before rig binding."""
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation


def gemstone(points, part, spec, profile):
    """Intersect radial samples with a triangular cut in unit sphere space."""
    from scipy.spatial import ConvexHull
    count = spec.get("cuts",82)
    if type(count)!=int or not 16<=count<=512:
        raise ValueError("gem cuts must be an integer from 16 to 512")
    i = np.arange(count)
    y = 1-2*(i+.5)/count
    r = np.sqrt(1-y*y)
    phase = int.from_bytes(hashlib.sha256(part["id"].encode()).digest()[:2],"big")/65536
    t = i*2.39996323+phase*2*np.pi
    hull = ConvexHull(np.c_[r*np.sin(t),y,r*np.cos(t)])
    planes = hull.equations[:,:3]/-hull.equations[:,3:]
    if profile is None:
        rot = Rotation.from_euler("xyz",part.get("rotate",[0,0,0]),degrees=True)
        center = np.array(part["center"])
        local = rot.inv().apply(points-center)/part["radii"]
        normals = rot.apply(planes/part["radii"])
    else:
        x,y,z = points.T
        cx,rx,f,b = profile.fn(y).T
        u = (y-profile.lo)/(profile.hi-profile.lo)*2-1
        theta = np.arctan2((x-cx)/np.maximum(rx,1e-6),(z-(f+b)/2)/np.maximum((f-b)/2,1e-6))
        r = np.sqrt(np.maximum(0,1-u*u))
        local = np.c_[r*np.sin(theta),u,r*np.cos(theta)]
        center = np.c_[cx,y,(f+b)/2]
        normals = planes.copy()
    local /= np.maximum(np.linalg.norm(local,axis=1,keepdims=True),1e-8)
    idx = np.empty(len(points),int)
    edge = np.empty(len(points))
    for start in range(0,len(points),4096):
        sl = slice(start,start+4096)
        dots = np.einsum("ij,kj->ik",local[sl],planes)
        idx[sl] = dots.argmax(1)
        top = np.partition(dots,-2,axis=1)[:,-2:]
        edge[sl] = np.exp(-np.diff(top,axis=1).ravel()*count*2)
    scale = 1/np.maximum((local*planes[idx]).sum(1),1)
    points[:] = center+(points-center)*scale[:,None]
    normals /= np.linalg.norm(normals,axis=1,keepdims=True)
    light = normals@[-.46,-.72,.52]
    rng = np.random.default_rng(int(phase*65536))
    # Facet tint and edge glints are baked; moving highlights come from gs-render.
    gain = .38+.46*(light+1)/2+rng.uniform(-.35,.50,len(light))
    tint = np.column_stack([gain**2,gain,.32+.75*gain])
    return tint[idx]+edge[:,None]*[.68,.22,.17]


def pleat(points, profile, spec):
    """Periodic cloth folds, anchored at the top, in normalized profile coordinates."""
    count = spec.get("count")
    depth = spec.get("depth",.045)
    wave = spec.get("wave",0.)
    if (set(spec)-{"count","depth","wave"} or type(count)!=int or not 3<=count<=96
            or not 0<=depth<=.15 or not 0<=wave<=.2):
        raise ValueError("pleats: count 3..96, depth 0..0.15, wave 0..0.2")
    x,y,z = points.T
    cx,r,f,b = profile.fn(y).T
    u = (y-profile.lo)/(profile.hi-profile.lo)
    theta = np.arctan2((x-cx)/np.maximum(r,1e-6),(z-(f+b)/2)/np.maximum((f-b)/2,1e-6))
    phase = theta*count
    fold = np.cos(phase)
    x += (x-cx)*depth*u*fold
    z += (z-(f+b)/2)*depth*u*fold
    y += wave*(profile.hi-profile.lo)*u**2*fold
    return 1+u*(.12*np.sin(phase)+.08*fold-.06)


def finish(cfg, part, points, step, profile=None):
    spec = part.get("surface", cfg.get("surface","plain"))
    if isinstance(spec,str):
        spec = {"type":spec}
    if not isinstance(spec,dict):
        raise ValueError("surface must be a preset or object")
    kind = spec.get("type")
    allowed = {"plain":set(), "gem":{"cuts"}, "anime":{"shade"}, "yarn":{"pitch","relief","fuzz"}}
    if kind not in allowed or set(spec)-allowed[kind]-{"type"}:
        raise ValueError(f"Invalid surface {spec}")
    if kind=="plain":
        return None
    shade = float(spec.get("shade",0))
    if not 0<=shade<=1:
        raise ValueError("shade must be in 0..1")
    if kind=="anime" and not shade:
        return None
    if profile is None and "radii" not in part:
        raise ValueError("Use a profile or oval for "+kind)
    if kind=="gem":
        return gemstone(points,part,spec,profile)
    # Measure meridian distance so rows also wrap over the crown.
    if profile is not None:
        grid = np.linspace(profile.lo,profile.hi,1025)
        cx,r,f,b = profile.fn(grid).T
        depth = (f-b)/2
        mid = (f+b)/2
        x,y,z = points.T
        rot = None
    else:
        rot = Rotation.from_euler('xyz',part.get('rotate',[0,0,0]),degrees=True)
        x,y,z = rot.inv().apply(points-part["center"]).T
        rx,ry,rz = part["radii"]
        u = np.linspace(-1,1,1025)
        grid = u*ry
        scale = np.sqrt(1-u*u)*(1+part.get("taper",0)*u)
        r,depth = rx*scale,rz*scale
        mid = cx = np.zeros_like(grid)
    def at(v):
        return np.interp(y,grid,v)
    radius = (r+depth)/2
    arc = np.cumsum(np.r_[0,np.hypot(np.diff(grid),np.diff(radius))])
    dx = (x-at(cx))/np.maximum(at(r),1e-6)
    dz = (z-at(mid))/np.maximum(at(depth),1e-6)
    nx,nz = dx/np.maximum(at(r),1e-6),dz/np.maximum(at(depth),1e-6)
    ny = -nx*at(np.gradient(cx,grid))-nz*at(np.gradient(mid,grid))
    ny -= nx*dx*at(np.gradient(r,grid))+nz*dz*at(np.gradient(depth,grid))
    normal = np.c_[nx,ny,nz]
    normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-9)
    if rot is not None:
        normal = rot.apply(normal)
    light = normal@np.array([-.42,-.68,.6])
    if kind=="anime":
        return 1+shade*np.select([light<-.12,light<.32,light>.86],[-.32,-.16,.055],0.)
    pitch = float(spec.get("pitch",12*cfg["step"]))
    relief = float(spec.get("relief",.105))
    fuzz = float(spec.get("fuzz",.18))
    if not np.isfinite(pitch) or pitch<7*step or not 0<=relief<=.3 or not 0<=fuzz<=1:
        raise ValueError(f"{part['id']}: pitch >= 7*step, relief 0..0.3, fuzz 0..1")
    v = at(arc)/(.8*pitch)
    row = np.floor(v)
    # Integer stitch counts per course keep the back seam closed.
    counts = np.maximum(3,np.rint(2*np.pi*np.interp((row+.5)*.8*pitch,arc,radius)/pitch))
    u = np.arctan2(dx,dz)*counts/(2*np.pi)+row*.5
    a = abs((u+.5)%1-.5)
    t = v-row
    # Two rounded strands form a V. Recess the joins between courses.
    d = (a-.40+.32*t)/.205
    strand = np.sqrt(np.maximum(0,1-d*d))*np.sin(np.pi*t)**.32
    twist = np.sin(2*np.pi*(3*t+1.5*d))
    taper = np.minimum(1,at(radius)/pitch)
    seed = cfg.get("seed",0)
    if not isinstance(seed,int) or seed<0:
        seed = int.from_bytes(hashlib.sha256(str(seed).encode()).digest()[:8],"big")
    noise = np.random.default_rng(seed).standard_normal(len(x)).clip(-2,2)
    height = (strand*1.45-.67+.08*twist*strand+.35*fuzz*noise)*taper
    points += normal*(pitch*relief*height)[:,None]
    return np.clip((.88+.19*light)*(
        1+taper*(.54*(strand-.45)+.08*twist*strand+.28*fuzz*noise)),.35,1.42)
