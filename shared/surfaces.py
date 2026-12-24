"""Procedural surface finishes in source-image units, before rig binding."""
import hashlib
import numpy as np
from .texture_sampling import rgb
from scipy.spatial.transform import Rotation


def gem_tint(gain, spec):
    """cool=0 keeps the hue of the part. cool=1 is the blue-shifted ice look."""
    cool = spec.get("cool",0)
    if isinstance(cool,bool) or not isinstance(cool,(int,float)) or not 0<=cool<=1:
        raise ValueError("gem cool must be in 0..1")
    ice = np.column_stack([gain**2,gain,.32+.75*gain])
    return (1-cool)*gain[:,None]+cool*ice


def gem_glint(spec):
    cool = spec.get("cool",0)
    return (1-cool)*.36+cool*np.array([.68,.22,.17])


def cut_count(spec, area, height):
    """"auto" keeps facets about 6% of the model height, so small parts get fewer, readable faces."""
    count = spec.get("cuts",82)
    if count=="auto":
        return int(np.clip(round(area/(.06*height)**2*.75),16,240))
    if type(count)!=int or not 16<=count<=512:
        raise ValueError('gem cuts must be "auto" or an integer from 16 to 512')
    return count


def gemstone(points, part, spec, profile, height):
    """Intersect radial samples with a triangular cut in unit sphere space."""
    from scipy.spatial import ConvexHull
    a,b,c = np.ptp(points,axis=0)/2
    count = cut_count(spec,4*np.pi*(((a*b)**1.6+(a*c)**1.6+(b*c)**1.6)/3)**(1/1.6),height)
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
    return gem_tint(gain,spec)[idx]+edge[:,None]*gem_glint(spec)


def wrap(points, part, profile=None):
    """Surface coordinates for a profile or oval: distance along, angle around, radius, normal."""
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
    return dict(along=at(arc),angle=np.arctan2(dx,dz),radius=at(radius),normal=normal,
                radius_at=lambda v: np.interp(v,arc,radius))


def girth_of(frame):
    return 2*np.pi*float(np.median(frame["radius"]))*2


def facets(frame, part, spec, height):
    """Cut gem faces into tubes, rings and open cloth, where no single convex stone fits."""
    girth = 2*np.pi*frame["radius_at"](np.median(frame["along"]))
    if spec.get("cuts")=="auto":
        around = int(np.clip(round(girth/(.06*height)),5,48))
    else:
        around = int(np.clip(round(np.sqrt(cut_count(spec,0,height))*.75),5,24))
    size = girth/around
    row = np.floor(frame["along"]/size)
    v = frame["along"]/size-row
    u = (frame["angle"]/(2*np.pi)*around+row*.5)%around
    col = np.floor(u)
    u -= col
    upper = u+v>1
    seed = int.from_bytes(hashlib.sha256(part["id"].encode()).digest()[:2],"big")
    ids = np.unique(np.c_[row,col,upper],axis=0,return_inverse=True)[1].ravel()
    count = np.bincount(ids)
    normal = np.stack([np.bincount(ids,frame["normal"][:,k])/count for k in range(3)],1)
    normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-9)
    light = normal@[-.46,-.72,.52]
    gain = .38+.46*(light+1)/2+np.random.default_rng(seed).uniform(-.35,.50,len(light))
    border = np.minimum.reduce([np.where(upper,1-u,u),np.where(upper,1-v,v),abs(u+v-1)/np.sqrt(2)])
    return gain[ids],np.exp(-border*16)


# Reflection bands of polished metal, from the unlit side to the highlight.
METAL = np.array([[-1,.78],[-.6,.5],[-.25,.3],[.1,.55],[.4,.95],[.62,.7],[.8,1.35],[1,1.95]])


def tile_lookup(image, u, v):
    from .texture_sampling import sample
    h,w = image.shape[:2]
    pad = np.pad(image,((0,1),(0,1),(0,0)),mode="wrap").astype(float)
    return sample(pad,(u%1)*w,(v%1)*h)


def texture(spec, points, step, frame, colors, load):
    size = spec.get("size")
    size = [size,size] if isinstance(size,(int,float)) else size
    if not isinstance(size,list) or len(size)!=2 or not min(size)>=6*step:
        raise ValueError("texture size: tile width and height in design units, at least 6*step")
    relief = float(spec.get("relief",.06))
    if not 0<=relief<=.3 or not ({"tint","color","height"}&set(spec)):
        raise ValueError("texture needs tint, color or height, with relief in 0..0.3")
    if load is None:
        raise ValueError("No folder for texture files")
    # One whole number of tiles around the part keeps the back seam closed.
    girth = 2*np.pi*frame["radius"]
    repeat = max(1,round(np.percentile(girth,75)/size[0]))
    u,v = frame["angle"]/(2*np.pi)*repeat,frame["along"]/size[1]
    # Tiles are squeezed near a closed tip. Fade them there instead of showing noise.
    fade = np.clip(girth/repeat/size[0]*2-.3,0,1)[:,None]
    gain = np.ones((len(points),3))
    if "color" in spec:
        if colors is None:
            raise ValueError("texture color is unavailable here, use tint")
        colors += (tile_lookup(load(spec["color"],"RGB"),u,v)-colors)*fade
    if "tint" in spec:
        image = load(spec["tint"],"RGB")
        # The light areas of the tile show the part color, so pale parts do not clip to white.
        light = np.maximum(np.percentile(image.reshape(-1,3),90,axis=0),1)
        gain += (tile_lookup(image,u,v)/light-1)*fade
    if "height" in spec:
        image = load(spec["height"],"L")[:,:,None]
        height = tile_lookup(image,u,v)[:,0]/255-.5
        points += frame["normal"]*(height*fade[:,0]*relief*min(size))[:,None]
    return gain.clip(.2,1.8)


def finish(cfg, part, points, step, profile=None, frame=None, colors=None, load=None):
    """Apply a finish in place. Returns color gains, or None. `frame` describes non-profile shapes."""
    spec = part.get("surface", cfg.get("surface","plain"))
    if isinstance(spec,str):
        spec = {"type":spec}
    if not isinstance(spec,dict):
        raise ValueError("surface must be a preset or object")
    kind = spec.get("type")
    allowed = {"plain":set(), "gem":{"cuts","cool"}, "metal":{"polish"}, "anime":{"shade"},
               "yarn":{"pitch","relief","fuzz"}, "texture":{"tint","color","height","size","relief"}}
    if kind not in allowed or set(spec)-allowed[kind]-{"type"}:
        raise ValueError(f"Invalid surface {spec}")
    if kind=="plain":
        return None
    shade = float(spec.get("shade",0))
    if not 0<=shade<=1:
        raise ValueError("shade must be in 0..1")
    if kind=="anime" and not shade:
        return None
    if profile is None and frame is None and "radii" not in part:
        raise ValueError("This shape has no surface frame for "+kind)
    if frame is not None:
        # Linings, rims and end caps keep their own color.
        on = frame["active"]
        moved = points[on]
        shown = None if colors is None else colors[on]
        sub = {k:v if callable(v) else v[on] for k,v in frame.items()}
        part_gain = apply(kind,cfg,part,spec,moved,step,None,sub,shown,load)
        points[on] = moved
        if shown is not None:
            colors[on] = shown
        gain = np.ones((len(points),3))
        gain[on] = part_gain.reshape(len(moved),-1)
        return gain
    if kind=="gem":
        return gemstone(points,part,spec,profile,cfg["frame"][2] if "frame" in cfg else np.ptp(points[:,1])*4)
    return apply(kind,cfg,part,spec,points,step,profile,wrap(points,part,profile),colors,load)


# Distance between two tints (color divided by its brightest channel): same paint below, another paint above.
SAME_TINT = .12,.3


def shade_ratio(part, colors=None):
    """Shadow color over base color. A drawn pattern of another tint only gets darker: a green part's shadow turns white marks blue."""
    base = np.maximum(np.asarray(rgb(part["color"]),float),1)
    ratio = np.asarray(rgb(part["shade_color"]),float)/base
    if colors is None:
        return ratio
    shown = np.asarray(colors,float)[:,:3]
    gap = np.linalg.norm(shown/np.maximum(shown.max(1,keepdims=True),1e-6)-base/base.max(),axis=1)
    other = ((gap-SAME_TINT[0])/(SAME_TINT[1]-SAME_TINT[0])).clip(0,1)[:,None]
    weight = np.array([.299,.587,.114])
    return ratio*(1-other)+other*(ratio*base@weight)/(base@weight)


# A drawn cheek stays within this many of 255 levels of the skin color. More than that reads as a stain.
SKIN_LEVELS = 6


def dull_faces(cfg, parts, cloud):
    """Faces whose front skin came out darker than the color given for it: [(part, given, shown, share of the skin)]."""
    found = []
    for item in cfg["parts"]:
        painted = "projection" in cfg and item.get("paint",{}).get("views",True)
        # On a strand, face is a direction.
        if item.get("kind","profile")!="profile" or not item.get("face") or painted or "zones" in item or "gradient" in item:
            continue
        part = parts[item["id"]]
        own = cloud[part["start"]:part["stop"]]
        # The front quarter, from above the chin up to the eyes. Hair covers the rest.
        depth,height = own[:,1],own[:,2]
        front = own[(depth<np.percentile(depth,25))&(height>np.percentile(height,15))&(height<np.percentile(height,70))]
        ink = (front[:,6:9]*.28209479+.5).clip(0,1)*255
        given = np.asarray(rgb(item["color"]),float)
        low = (given-ink).max(1)
        if len(low) and np.median(low)>SKIN_LEVELS:
            found.append((item["id"],item["color"],"".join(f"{int(round(v)):02x}" for v in np.median(ink,0)),float((low>SKIN_LEVELS).mean())))
    return found


METAL_POLISH = .8


def reflections(normal, polish):
    """Reflection bands as seen from the front, right, back and left, blended by where the surface faces.

    A reflection moves with the viewer. Baked for the front only, every side and back would be dark.
    """
    x,y,z = normal.T
    total = np.zeros(len(normal))
    weight = np.zeros(len(normal))
    for right,toward in ((x,z),(-z,x),(-x,-z),(z,-x)):
        light = -.45*right-.7*y+.555*toward
        # A small floor lets level surfaces average all four views.
        w = np.maximum(toward,0)**2+1e-6
        total += w*(.85+.35*light*(1-polish)+(np.interp(light,*METAL.T)-.85)*polish)
        weight += w
    return total/weight


def daylight(normal):
    """Light from above on the viewer's side. A design sheet lights its back view like its front, so the rear is no shadow."""
    return normal@np.array([-.42,-.68,0])+.6*np.abs(normal[...,2])


def apply(kind, cfg, part, spec, points, step, profile, frame, colors, load):
    normal = frame["normal"]
    if kind=="gem":
        gain,edge = facets(frame,part,spec,cfg["frame"][2] if "frame" in cfg else girth_of(frame))
        return gem_tint(gain,spec)+edge[:,None]*gem_glint(spec)
    if kind=="texture":
        return texture(spec,points,step,frame,colors,load)
    if kind=="metal":
        polish = float(spec.get("polish",METAL_POLISH))
        if not 0<=polish<=1:
            raise ValueError("metal polish must be in 0..1")
        return reflections(normal,polish)
    light = daylight(frame.get("light",normal))
    if kind=="anime":
        if "shade_color" in part:
            # Painted shadows have their own hue. Skin turns pink there, not grey.
            depth = np.select([light<-.12,light<.32],[1,.5],0.)*min(1,1.4*float(spec["shade"]))
            ratio = shade_ratio(part,colors)
            return 1+depth[:,None]*(ratio-1)+.03*(light>.86)[:,None]
        return 1+float(spec["shade"])*np.select([light<-.12,light<.32,light>.86],[-.32,-.16,.055],0.)
    pitch = float(spec.get("pitch",12*cfg["step"]))
    relief = float(spec.get("relief",.105))
    fuzz = float(spec.get("fuzz",.18))
    if not np.isfinite(pitch) or pitch<7*step or not 0<=relief<=.3 or not 0<=fuzz<=1:
        raise ValueError(f"{part['id']}: pitch >= 7*step, relief 0..0.3, fuzz 0..1")
    v = frame["along"]/(.8*pitch)
    row = np.floor(v)
    # Integer stitch counts per course keep the back seam closed.
    counts = np.maximum(3,np.rint(2*np.pi*frame["radius_at"]((row+.5)*.8*pitch)/pitch))
    u = frame["angle"]*counts/(2*np.pi)+row*.5
    a = abs((u+.5)%1-.5)
    t = v-row
    # Two rounded strands form a V. Recess the joins between courses.
    d = (a-.40+.32*t)/.205
    strand = np.sqrt(np.maximum(0,1-d*d))*np.sin(np.pi*t)**.32
    twist = np.sin(2*np.pi*(3*t+1.5*d))
    taper = np.minimum(1,frame["radius"]/pitch)
    seed = cfg.get("seed",0)
    if not isinstance(seed,int) or seed<0:
        seed = int.from_bytes(hashlib.sha256(str(seed).encode()).digest()[:8],"big")
    noise = np.random.default_rng(seed).standard_normal(len(points)).clip(-2,2)
    height = (strand*1.45-.67+.08*twist*strand+.35*fuzz*noise)*taper
    points += normal*(pitch*relief*height)[:,None]
    return np.clip((.88+.19*light)*(
        1+taper*(.54*(strand-.45)+.08*twist*strand+.28*fuzz*noise)),.35,1.42)
