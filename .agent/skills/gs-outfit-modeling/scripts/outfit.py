"""Measured, mesh-free wardrobe construction. All coordinates are in design space."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

sys.path.append(str(Path(__file__).resolve().parents[2]/"gs-character-modeling"/"scripts"))
from tailor import load, measure, xyz, splat_ply_bytes
from shared.materials import pigment


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-10)


def frame_for(host, m, anchors, blocks, frame):
    raw = xyz(blocks[anchors[host]], frame)
    if host in m["limbs"]:
        limb = m["limbs"][host]
        a, b = np.asarray(limb["start"]), np.asarray(limb["end"])
        axis = unit(b-a)
        lateral = np.array([axis[1], -axis[0]])
        center = np.r_[a, np.median(raw[:,2])]
        basis = np.array([np.r_[lateral,0], np.r_[axis,0], [0,0,1]])
        length = limb["length"]
    else:
        basis = np.eye(3)
        top = raw[:,1].min()
        length = np.ptp(raw[:,1])
        center = (raw.max(0)+raw.min(0))/2
        if host == "chest":
            top = m["top"]
            length = m["waist"]["y"]-top
            center[0] = m["waist"]["center"]
        center[1] = top
    local = (raw-center)@basis.T
    if length <= 0:
        raise ValueError("Zero host length: "+host)
    return center, basis, length, local


def sample_profile(item, body, length, step, waist):
    # Estimate cross-sections in the bone frame. Expand each ellipse to contain
    # the measured section, including asymmetric limbs and the toe box.
    x,y,z = body.T
    rows = np.asarray(item["profile"],float)
    h, width, depth = rows.T
    if len(h)<2 or np.any(np.diff(h)<=0) or np.any(rows[:,1:]<=0):
        raise ValueError("Expected ascending [position,width,depth] bands")
    shape = PchipInterpolator(h, rows[:,1:])
    guide = np.unique(np.r_[h, np.linspace(h[0],h[-1],45)])
    pad = item.get("ease",.02)*waist
    if pad < 0:
        raise ValueError("Negative ease")
    measured = []
    mode = item.get("fit","follow")
    if mode not in ("follow","flare","rigid"):
        raise ValueError(mode)
    for t in guide:
        mask = abs(y-np.clip(t*length,y.min(),y.max())) <= max(length*.027,step*2)
        if not mask.any():
            raise ValueError("Missing host samples")
        pts = np.c_[x[mask],z[mask]]
        mid = (pts.max(0)+pts.min(0))*.5
        if mode=="flare":
            mid = np.zeros(2)
        radius = np.maximum(abs(pts-mid).max(0),step)
        if mode=="follow":
            radius *= max(1,norm((pts-mid)/radius).max())
        if mode=="rigid":
            mid = (body.max(0)+body.min(0))[[0,2]]*.5
            radius = np.ptp(body[:,[0,2]],axis=0)*.5
        elif mode=="flare":
            radius = np.array([waist,waist])*.5
        radii = radius*shape(t)+pad
        if "body_depth" in item:
            spec = item["body_depth"]
            front = float(spec.get("front",item.get("ease",.02)))
            back = float(spec.get("back",item.get("ease",.02)))
            thickness = float(spec.get("thickness",.01))
            if not all(np.isfinite(v) and v>=0 for v in (front,back,thickness)):
                raise ValueError("Depth allowances must be nonnegative")
            # All Z measurements are in the local bone frame, including toes.
            lower = pts[:,1].min()-(back+thickness)*waist
            upper = pts[:,1].max()+(front+thickness)*waist
            if spec.get("volume"):
                # Union the two intervals: preserve a designed toe box or puff
                # even when the measured slice is off the section's axis.
                lower = min(lower,mid[1]-radii[1])
                upper = max(upper,mid[1]+radii[1])
            mid[1] = (lower+upper)*.5
            radii[1] = (upper-lower)*.5
        measured.append(np.r_[mid,radii])
    return PchipInterpolator(guide, measured), h


def clear_profile(profile, heights, obstacles, item, waist, step):
    from scipy.ndimage import maximum_filter1d
    lo,hi = heights[[0,-1]]
    t = np.linspace(lo,hi,121)
    rows = profile(t)
    x,y,z = obstacles.T
    sel = (y>=lo)&(y<=hi)
    if not sel.any():
        raise ValueError("No collider overlaps panel")
    pos = y[sel]
    ix = np.rint((pos-lo)*120/(hi-lo)).astype(int)
    pad = step+item.get("clearance",.008)*waist
    limit = 1-abs(item.get("folds",[0,0,0])[1])
    def ratio(f):
        mx,mz,rx,rz = f(pos).T
        return np.hypot((abs(x[sel]-mx)+pad)/rx,(abs(z[sel]-mz)+pad)/rz)/limit
    before = ratio(profile)
    fitted = profile
    for _ in range(4):
        gains = np.ones(len(rows))
        np.maximum.at(gains,ix,ratio(fitted))
        if gains.max()<=1.0001:
            break
        # Spread local clearance over neighbouring bands without reducing the peak.
        gains = maximum_filter1d(gains,5)
        for j in range(1,len(gains)):
            gains[j] = max(gains[j],gains[j-1]-.005)
        for j in reversed(range(len(gains)-1)):
            gains[j] = max(gains[j],gains[j+1]-.005)
        rows[:,2:] *= gains[:,None]
        fitted = PchipInterpolator(t,rows)
    after = ratio(fitted)
    return fitted,dict(samples=len(pos),before=int((before>1.001).sum()),
                       after=int((after>1.001).sum()),peak=float(before.max()))


def surface(item, frame, step, waist, obstacles, report):
    origin, basis, length, body = frame
    profile, heights = sample_profile(item,body,length,step,waist)
    if "body_depth" in item:
        samples = np.linspace(heights[0],heights[-1],17)
        _,z,_,rz = profile(samples).T
        report["depth_before_clearance"] = np.column_stack((samples,z-rz,z+rz)).tolist()
    pleats = item.get("pleats")
    if pleats is not None:
        count = pleats.get("count")
        depth,wave = pleats.get("depth",.045),pleats.get("wave",0.)
        if (set(pleats)-{"count","depth","wave"} or type(count)!=int or not 3<=count<=96
                or not 0<=depth<=.15 or not 0<=wave<=.2 or any(k in item for k in ("folds","gather","twist"))):
            raise ValueError("Use anchored pleats or folds, not both")
        item = dict(item,folds=[count,depth,wave])
    if obstacles is not None:
        local = (obstacles-origin)@basis.T
        local[:,1] /= length
        profile,report["clearance"] = clear_profile(profile,heights,local,item,waist,step)
    lo,hi = heights[[0,-1]]
    start,end = np.deg2rad(item.get("arc",[-180,180]))
    if not 0 < end-start <= 2*np.pi:
        raise ValueError("Invalid panel arc")
    edges = None
    if "arc_rows" in item:
        rows = np.array(item["arc_rows"],float)
        pos,left,right = rows.T
        if (pos[0]!=0 or pos[-1]!=1 or not np.isfinite(rows).all()
                or np.any(right<=left) or np.any(right-left>360)):
            raise ValueError("Expected [0..1,start degrees,end degrees] bands")
        edges = lambda v: tuple(np.deg2rad(np.interp(v,pos,y)) for y in (left,right))
    count,amp,wave = item.get("folds",[0,0,0])
    if not 0 <= amp < 1 or count < 0:
        raise ValueError("Invalid folds")
    def point(u,v):
        a0,a1 = edges(v) if edges else (start,end)
        angle = a0+u*(a1-a0)
        t = lo+(hi-lo)*v
        if "hem_lift" in item:
            chord,lift = np.asarray(item["hem_lift"],float).T
            t = t-v**3*np.interp(abs(np.sin(angle)),chord,lift)
        mx,mz,rx,rz = profile(t).T
        phase = angle*count+item.get("twist",0)*v
        fold = np.cos(phase)
        if "gather" in item:
            positions, weights = np.asarray(item["gather"],float).T
            if (positions[0]!=0 or positions[-1]!=1 or np.any(np.diff(positions)<=0)
                    or not np.all((weights>=0)&(weights<=1))):
                raise ValueError("Expected ordered gather weights from 0 to 1")
            fold = fold*np.interp(v,positions,weights)
        if pleats is not None:
            gain = 1+amp*v*fold
            a = t*length+wave*(hi-lo)*length*v**2*fold
        else:
            gain = 1+amp*fold
            a = t*length+wave*waist*fold
        dx,dz = np.sin(angle),np.cos(angle)
        if "section_power" in item:
            power = float(item["section_power"])
            if not .25<=power<=1:
                raise ValueError("Expected section_power in [.25,1]")
            gain = gain/(abs(dx)**(2/power)+abs(dz)**(2/power))**(power/2)
        if "depth_shift" in item:
            pos,delta = np.asarray(item["depth_shift"],float).T
            if pos[0]!=0 or pos[-1]!=1 or np.any(np.diff(pos)<=0):
                raise ValueError("Ordered shift samples from 0 to 1 required")
            mz += np.interp(v,pos,delta)*waist
        if "rocker" in item:
            toe,heel,arch = item["rocker"]
            a -= waist*(toe*np.maximum(dz,0)**6+heel*np.maximum(-dz,0)**6+
                         arch*np.exp(-((dz+.22)/.23)**2))
        return np.stack([mx+rx*dx*gain,a,mz+rz*dz*gain],axis=-1)@basis+origin
    point.edges = edges
    return point


def fit_sections(cfg):
    """Share the measured transverse fit and longitudinal curvature across layers."""
    if not cfg.get("section_groups"):
        return cfg
    import copy
    result = copy.deepcopy(cfg)
    items = {x["id"]:x for x in result["parts"]}
    seen = set()
    for rule in result["section_groups"]:
        ratio = float(rule["width_ratio"])
        rocker = np.asarray(rule["rocker"],float)
        if not 0<ratio<np.inf or rocker.shape!=(3,) or not np.isfinite(rocker).all():
            raise ValueError("Invalid width or rocker")
        for key in rule["parts"]:
            part = items[key]
            if key in seen or "profile" not in part:
                raise ValueError("Expected distinct profiled layers")
            seen.add(key)
            for row in part["profile"]:
                row[1] *= ratio
            part.update(section_power=rule["section_power"],rocker=rocker.tolist())
    return result


def mounted(spec, host, waist):
    """Rounded accessory in wearer coordinates, attached at a parent UV."""
    u,v = spec["at"]
    size = np.asarray(spec["size"],float)
    power = spec.get("roundness",.75)
    if not (0<=u<=1 and 0<=v<=1 and size.shape==(3,) and np.all(size>0)
            and .2<=power<=1):
        raise ValueError("Invalid accessory dimensions or anchor")
    origin = host(np.array([u]),np.array([v]))[0]+waist*np.array(spec.get("offset",[0,0,0]))
    turn = Rotation.from_euler("xyz",spec.get("rotate",[0,0,0]),degrees=True).as_matrix()
    def point(u,v):
        a = (u-.5)*2*np.pi
        h = (v-.5)*np.pi
        q = np.stack([np.sin(a)*np.cos(h),np.sin(h),np.cos(a)*np.cos(h)],axis=1)
        # Radial superellipsoid mapping avoids pole spikes at sharp exponents.
        q /= np.linalg.norm(q,ord=2/power,axis=1)[:,None]
        q[:,1] *= 1+spec.get("taper",0)*q[:,0]
        return origin+(q*size*waist*.5)@turn.T
    return point


def tube(item, host, waist):
    path = np.array(item["path"],float)
    if path.shape[1]!=3 or np.any(path[:,:2]<0) or np.any(path[:,:2]>1):
        raise ValueError("path requires [u,v,lift]")
    curve = PchipInterpolator(np.linspace(0,1,len(path)),path)
    def center(v):
        u,h,lift = curve(v).T
        a = host(u,h)
        n = unit(np.cross(host(u+1e-5,h)-a,host(u,h+1e-5)-a))
        return a+n*lift[...,None]*waist,n
    def point(u,v):
        a,n = center(v)
        tangent = unit(center(v+1e-5)[0]-center(v-1e-5)[0])
        cross = unit(np.cross(tangent,n))
        angle = u[:,None]*2*np.pi
        return a+waist*(item["radius"]*cross*np.cos(angle)+item.get("height",item["radius"])*n*np.sin(angle))
    return point


def panel_strip(color, u, v, patch, folder):
    """Sample a ruled strip from a design image directly onto panel splats."""
    from scipy.ndimage import map_coordinates
    x0,y0,x1,y1 = patch["rect"]
    if not 0<=x0<x1<=1 or not 0<=y0<y1<=1:
        raise ValueError("Invalid strip bounds")
    rows = np.asarray(patch["rows"],float)
    h,left,right,y = rows.T
    if (len(h)<2 or h[0]!=0 or h[-1]!=1 or np.any(np.diff(h)<=0)
            or not np.isfinite(rows).all()):
        raise ValueError("Expected sorted [v,sourceLeft,sourceRight,sourceY]")
    zone = (u>=x0)&(u<=x1)&(v>=y0)&(v<=y1)
    if not zone.any():
        raise ValueError("Reference strip missed surface")
    a,b = (u[zone]-x0)/(x1-x0),(v[zone]-y0)/(y1-y0)
    with Image.open(folder/patch["image"]) as im:
        tile = np.asarray(im.convert("RGBA"),dtype="f")/255
    if min(y)<0 or max(y)>=len(tile) or min(left.min(),right.min())<0 or max(left.max(),right.max())>=tile.shape[1]:
        raise ValueError("Strip outside reference")
    x = np.interp(b,h,left)*(1-a)+np.interp(b,h,right)*a
    coords = [np.interp(b,h,y),x]
    pixels = np.stack([map_coordinates(c,coords,order=1) for c in tile.transpose(2,0,1)],axis=1)
    if not 0<=patch.get("strength",1.)<=1 or not 0<patch.get("feather",.05)<=.5:
        raise ValueError("Invalid strip strength or feather")
    alpha = pixels[:,3]*patch.get("strength",1.)
    if "feather" in patch:
        alpha *= np.clip(np.minimum(a,1-a)/patch["feather"],0,1)
    color[zone] += (pixels[:,:3]-color[zone])*alpha[:,None]


def sample(point, item, step, waist, mat, folder):
    # Arc lengths measured directly on the analytic surface; no triangle topology.
    grid = np.linspace(0,1,129)
    u,v = np.meshgrid(grid,grid)
    probe = point(u.ravel(),v.ravel()).reshape(len(grid),len(grid),3)
    def params(axis):
        delta = norm(np.diff(probe,axis=axis)).max(axis=1-axis)
        dist = np.r_[0, np.cumsum(delta)]
        if dist[-1] <= 0:
            raise ValueError("Degenerate surface")
        return dist, max(4,int(np.ceil(dist[-1]/step)))
    a,nu = params(1)
    b,nv = params(0)
    if nu*nv > 3000000:
        raise ValueError("Part exceeds three million samples; inspect dimensions")
    u,v = np.meshgrid(np.interp((np.arange(nu)+.5)*a[-1]/nu,a,grid),
                      np.interp((np.arange(nv)+.5)*b[-1]/nv,b,grid))
    u,v = u.ravel(),v.ravel()
    keep = np.ones(len(u),bool)
    for x,y,w,h in item.get("holes",[]):
        if min(w,h)<=0:
            raise ValueError("Invalid opening")
        keep &= ((u-x)/w)**2+((v-y)/h)**2>1
    u,v = u[keep],v[keep]
    if len(u)<20:
        raise ValueError("Empty panel")
    p = point(u,v)
    du = point(u+1e-5,v)-point(u-1e-5,v)
    dv = point(u,v+1e-5)-point(u,v-1e-5)
    cross = np.cross(du,dv)
    normal = unit(cross)
    if item.get("_stack_frame"):
        normal = cross/np.maximum(norm(cross)[...,None],1e-18)
    tangent = unit(du)
    if np.any(norm(normal)<.99):
        raise ValueError("Degenerate tangent frame")
    pitch = mat.get("pitch",.04)*waist
    if pitch <= 0:
        raise ValueError("Invalid material pitch")
    s = u*a[-1]/pitch
    t = v*b[-1]/pitch
    kind = mat.get("kind","plain")
    tone = np.ones(len(p))
    if kind=="denim":
        tone += .065*np.sin(2*np.pi*(s+t))+.025*np.sin(4*np.pi*s)
    elif kind=="knit":
        rib = np.cos(2*np.pi*(s+.18*np.cos(t*6.28)))
        p += normal*(rib*step*.32)[:,None]
        tone += .12*rib
    elif kind=="lace":
        tone -= .16*np.cos(6.28*s)*np.cos(6.28*t)
    elif kind not in ("plain","leather","metal","rubber","cotton"):
        raise ValueError("Unsupported material "+kind)
    rng = np.random.default_rng(0)
    tone += rng.normal(0,dict(cotton=.025,leather=.035,rubber=.008).get(kind,0),len(p))
    folds = item.get("folds")
    if "pleats" in item:
        left,right = np.deg2rad(item.get("arc",[-180,180]))
        if getattr(point,"edges",None):
            left,right = point.edges(v)
        phase = (left+u*(right-left))*item["pleats"]["count"]
        tone *= 1+v*(.12*np.sin(phase)+.08*np.cos(phase)-.06)
    if folds:
        left,right = np.deg2rad(item.get("arc",[-180,180]))
        if getattr(point,"edges",None):
            left,right = point.edges(v)
        tone *= .94+.08*np.cos((left+u*(right-left))*folds[0]+v*item.get("twist",0))
    tone *= .84+.15*(normal@unit(np.array([-.35,-.45,.9])))
    if kind in ("metal","leather"):
        tone += (.5 if kind=="metal" else .11)*np.clip(normal@unit(np.array([.35,-.25,1.])),0,1)**18
    color = pigment(p/waist,dict(color=mat["color"],kind="metal" if kind=="metal" else "solid"),rng)
    if "drawing_color" in item:
        from measure_drawing import paint
        paint(color,u,v,item["drawing_color"])
    for patch in item.get("strips",[]):
        panel_strip(color,u,v,patch,folder)
    if "print" in item:
        # A local graphic is sampled on the analytic panel, without a mesh atlas.
        patch = item["print"]
        x0,y0,x1,y1 = patch["rect"]
        if not 0<=x0<x1<=1 or not 0<=y0<y1<=1:
            raise ValueError("Invalid print rectangle")
        tile = np.asarray(Image.open(folder/patch["image"]).convert("RGBA"),float)/255
        chosen = (u>=x0)&(u<x1)&(v>=y0)&(v<y1)
        if not chosen.any():
            raise ValueError("Print missed panel")
        pixels = tile[((v[chosen]-y0)/(y1-y0)*len(tile)).astype(int),
                      ((u[chosen]-x0)/(x1-x0)*tile.shape[1]).astype(int)]
        color[chosen] += (pixels[:,:3]-color[chosen])*pixels[:,3:]
    if "fabric_finish" in mat:
        from craft import fabric
        fabric(color,tone,p,normal,waist,mat["fabric_finish"])
    data = np.zeros((len(p),17),"<f4")
    data[:,6:9] = (np.clip(color*tone[:,None],0,1)-.5)/.28209479
    opacity = mat.get("opacity",.98)
    if not 0<opacity<1:
        raise ValueError("Opacity must be in (0,1)")
    alpha = opacity*np.where((np.cos(6.28*s)+np.cos(6.28*t)>1.1)&(kind=="lace"),.12,1.)
    data[:,9] = np.log(alpha/(1-alpha))
    # Design (right, down, front) -> GS (right, back, up), right-handed basis.
    convert = lambda x: x[:,[0,2,1]]*[1,-1,-1]
    x,z = convert(tangent),convert(normal)
    matrix = np.stack([x,unit(np.cross(z,x)),z],axis=2)
    data[:,13:] = Rotation.from_matrix(matrix).as_quat()[:,[3,0,1,2]]
    return p,data


def compare_mask(path, points, box, step, dest, side=False):
    ref = np.asarray(Image.open(path).convert("L"))>127
    h,w = ref.shape
    x,y,r,b = box
    if r<=x or b<=y or not ref.any():
        raise ValueError("Invalid registration or blank reference")
    u = (points[:,2 if side else 0]-x)*w/(r-x)
    v = (points[:,1]-y)*h/(b-y)
    mask = np.zeros_like(ref)
    inside = (u>=0)&(u<w)&(v>=0)&(v<h)
    mask[v[inside].astype(int),u[inside].astype(int)] = True
    from scipy.ndimage import maximum_filter
    mask = maximum_filter(mask,size=(max(1,round(1.5*step*h/(b-y))),max(1,round(1.5*step*w/(r-x)))))
    if not mask.any():
        raise ValueError("Registration misses garment")
    def bounds(m):
        j,i = np.nonzero(m)
        return np.array([np.ptp(i)+1,np.ptp(j)+1]),np.array([i.min()+i.max(),j.min()+j.max()])*.5
    size,center = bounds(ref)
    actual,mid = bounds(mask)
    Image.fromarray(np.stack([ref,mask,mask],axis=2).astype("uint8")*255).save(dest)
    return dict(size_error=float(max(abs(actual/size-1))),offset=float(max(abs(center-mid)/size)),
                iou=float((ref&mask).sum()/(ref|mask).sum()),outside=float(1-inside.mean()))


def inspect_body(meta, blocks):
    required = ["chest","neck","head"]+[bone+"_"+side for side in "LR"
        for bone in ("upper_arm","forearm","hand","thigh","shin","foot")]
    anchors = meta.get("wardrobe",{}).get("anchors",{})
    missing = [k for k in required if anchors.get(k) not in blocks]
    if missing or not meta.get("wardrobe",{}).get("base"):
        raise ValueError("Rebuild wardrobe.base and wardrobe.anchors before fitting. Missing: "+", ".join(missing))
    return measure(meta,blocks)


def build(src, design, out):
    cfg = read(design)
    meta,blocks = load(src)
    measurements = inspect_body(meta,blocks)
    wardrobe = meta["wardrobe"]
    anchors = wardrobe["anchors"]
    base = wardrobe["base"]
    parts = meta["parts"]
    restored = {}
    replace = cfg.get("replace_only")
    if replace is not None:
        if not isinstance(replace,list) or not replace or len(set(replace))!=len(replace):
            raise ValueError("List explicit garment names to replace")
        if any(cfg.get(k) for k in ("keep","keep_bones","refit_keep")):
            raise ValueError("Partial replacement protects all other parts")
        if not set(replace)<=set(parts)-set(base):
            raise ValueError("Only existing garments may be replaced")
    for k in (base if replace is None else []):
        hidden = blocks[k][:,9] == -20
        if hidden.any():
            blocks[k] = blocks[k].copy()
            blocks[k][hidden,9] = np.log(49)
            restored[k] = int(hidden.sum())
    if restored:
        neutral = np.vstack([blocks[k] for k in base])
        if hashlib.sha256(neutral.tobytes()).hexdigest()!=wardrobe.get("base_sha256"):
            raise ValueError("Cannot certify previous opacity mask; regenerate neutral body")
    if list(parts)[:len(base)] != base:
        raise ValueError("Require contiguous base first for facial keys")
    waist = measurements["waist"]["width"]
    step = waist*cfg.get("spacing",.013)
    if not .001*waist<=step<=.08*waist:
        raise ValueError("Check spacing relative to waist")
    cx,floor,scale = meta["frame"]
    keep = set(base)|set(cfg.get("keep",[]))
    keep.update(k for k,p in parts.items() if p["bone"] in cfg.get("keep_bones",[]))
    if not keep<=set(parts):
        raise ValueError("Unknown retained part")
    if replace is not None:
        keep = set(parts)-set(replace)
    adjusted = {}
    if cfg.get("refit_keep"):
        from refit import warp_parts
        names = warp_parts(meta,blocks,cfg["refit_keep"],adjusted)
        if not names <= keep:
            raise ValueError("refit_keep targets must be retained garments")
        adjusted["changed"] = sorted(names)
    rig = meta["rig"]
    rig["bindings"] = {k:v for k,v in rig.get("bindings",{}).items() if k in keep}
    for expr,targets in rig.get("expressions",{}).items():
        if set(targets)-keep:
            raise ValueError("Expression targets removed; explicitly keep parts of "+expr)
    motion = rig.get("physics")
    if motion:
        if "groups" in motion:
            motion["groups"] = {k:g for k,g in motion["groups"].items() if set(g["parts"])<=keep}
        if "colliders" in motion:
            motion["colliders"] = [k for k in motion["colliders"] if k in keep]
    if replace is not None:
        meta_order = list(parts)
        original_layers = {k:list(v) for k,v in meta["layers"].items()}
    meta["parts"] = parts = {k:v for k,v in parts.items() if k in keep}
    layers = meta["layers"]
    for key,ids in layers.items():
        layers[key] = [i for i,p in enumerate(parts.values()) if p["index"] in ids]
    surfaces,records,groups = {},{},{}
    cfg = fit_sections(cfg)
    pending = []
    expected = cfg["inventory"]
    if not expected or len(set(expected))!=len(expected):
        raise ValueError("List each required feature once")
    for item in cfg["parts"]:
        group = item["id"]
        if not group.isidentifier() or group in groups:
            raise ValueError("Duplicate or invalid feature "+group)
        groups[group] = []
        for suffix in (["_L","_R"] if item.get("pair") else [""]):
            name = group+suffix
            if name in parts:
                raise ValueError("Part collision: "+name)
            record = {}
            if "asset" in item:
                from accessories import anchor
                if any(k in item for k in ("mount","path","profile","trace")):
                    raise ValueError("Asset cannot be regenerated")
                host = item["host"]+suffix
                if host not in parts:
                    raise ValueError("Missing parent "+host)
                pending.append((item,name,host,anchor(item,host,surfaces,blocks,meta["frame"])))
                continue
            if "mount" in item:
                host = item["host"]+suffix
                point = mounted(item["mount"],surfaces[host],waist)
                bone = parts[host]["bone"]
            elif "path" in item:
                if min(item["radius"],item.get("height",1))<=0:
                    raise ValueError("Invalid trim radius")
                host = item["host"]+suffix
                point = tube(item,surfaces[host],waist)
                bone = parts[host]["bone"]
            else:
                host = item["host"]+suffix
                local = frame_for(host,measurements,anchors,blocks,meta["frame"])
                colliders = [anchors.get(k,k) for k in item.get("clear",[])]
                if not set(colliders)<=set(parts):
                    raise ValueError("Unknown clearance target")
                obstacles = np.vstack([xyz(blocks[k],meta["frame"]) for k in colliders]) if colliders else None
                point = surface(item,local,step,waist,obstacles,record)
                bone = parts[anchors[host]]["bone"]
            surfaces[name] = point
            material = cfg["materials"][item["material"]]
            pitch = step*item.get("density_step",1)
            if not step*.1<=pitch<=step*4:
                raise ValueError("Invalid sampling multiplier")
            q,data = sample(point,dict(item,_stack_frame=True) if cfg.get("stacks") else item,pitch,waist,material,design.parent)
            data[:,:3] = (q[:,[0,2,1]]-[cx,0,floor])*[1,-1,-1]/scale
            data[:,10:13] = np.log(np.array([.74,.74,.32 if cfg.get("anisotropic") else .74])*pitch/scale)
            if not np.isfinite(data).all():
                raise ValueError(name)
            x,y,z = q.T
            rows = [[float(y[i].mean()),float(x[i].min()),float(x[i].max()),
                     float(z[i].min()),float(z[i].max())] for i in np.array_split(y.argsort(),15)]
            layers.setdefault("outer",[]).append(len(parts))
            parts[name] = dict(bone=item.get("bone",bone),rows=rows,material=item["material"])
            if "physics" in item:
                parts[name]["outfit_physics"] = item["physics"]
            blocks[name] = data
            groups[group].append(name)
            records[name] = dict(**record,points=len(q),bounds=[q.min(0).tolist(),q.max(0).tolist()])
    missing = sorted(set(expected)-groups.keys())
    if missing:
        raise ValueError("Missing inventory: "+", ".join(missing))
    if cfg.get("stacks"):
        from stack_fit import fit
        for n in records:
            records[n]["surface_material"] = parts[n]["material"]
        changed,stack_report = fit(cfg,blocks,groups,records,meta["frame"],waist,anchors,
            lambda host: frame_for(host,measurements,anchors,blocks,meta["frame"]))
        for n in changed:
            q = xyz(blocks[n],meta["frame"])
            records[n]["bounds"] = [q.min(0).tolist(),q.max(0).tolist()]
            x,y,z = q.T
            parts[n]["rows"] = [[float(y[i].mean()),float(x[i].min()),float(x[i].max()),
                float(z[i].min()),float(z[i].max())] for i in np.array_split(y.argsort(),15)]
    if pending:
        from accessories import attach, verify, choose
        pending, visibility = choose(pending,design.parent,meta["frame"],waist,blocks,parts,surfaces)
        checks = attach(pending,design.parent,meta["frame"],waist,blocks,parts,groups,layers,records)
    for item in cfg["parts"]:
        if "link" not in item:
            continue
        from craft import link
        rule = item["link"]
        if "path" not in item or rule["to"] not in records:
            raise ValueError("Link needs a generated trim and target component")
        for name in groups[item["id"]]:
            children = [child["id"]+name[len(item["id"]):] for child in cfg["parts"]
                        if "path" in child and child.get("host")==item["id"]]
            records[name]["connection"] = link(blocks[name],blocks[rule["to"]],rule,
                meta["frame"],[blocks[k] for k in children])
            records[name]["connection"]["followers"] = children
        for name in groups[item["id"]]+[k for parent in groups[item["id"]]
                                      for k in records[parent]["connection"]["followers"]]:
            q = xyz(blocks[name],meta["frame"])
            records[name]["bounds"] = [q.min(0).tolist(),q.max(0).tolist()]
            x,y,z = q.T
            parts[name]["rows"] = [[float(y[i].mean()),float(x[i].min()),float(x[i].max()),
                float(z[i].min()),float(z[i].max())] for i in np.array_split(y.argsort(),15)]
    if replace is not None:
        if set(records)!=set(replace):
            raise ValueError("Replacement must regenerate exactly the requested parts")
        # Preserve the original index order and layer membership.
        parts = meta["parts"] = {k:parts[k] for k in meta_order}
        layers = meta["layers"] = original_layers
    start = 0
    for i,(name,p) in enumerate(parts.items()):
        block = blocks[name]
        p.update(index=i,start=start,stop=start+len(block),hash=hashlib.sha256(block.tobytes()).hexdigest())
        start += len(block)
    wardrobe.update(selected=cfg["name"],garments=list(parts)[len(base):])
    out.mkdir(parents=True,exist_ok=False)
    if (src/"face_keys.npz").exists():
        shutil.copyfile(src/"face_keys.npz",out/"face_keys.npz")
    if cfg.get("stacks"):
        write(out/"stack.json",stack_report)
    write(out/"parts.json",meta)
    (out/"static.ply").write_bytes(splat_ply_bytes(np.vstack([blocks[k] for k in parts])))
    _,check = load(out)
    if pending:
        report = verify(checks,check)
        for key,trial in visibility.items():
            report[key]["visibility"] = trial
        write(out/"accessories.json",report)
    if any(not np.array_equal(check[k],blocks[k]) for k in keep):
        raise ValueError("Protected part changed")
    scores = []
    for i,test in enumerate(cfg.get("references",[])):
        q = np.vstack([xyz(check[k],meta["frame"]) for k in test["parts"]])
        result = compare_mask(design.parent/test["mask"],q,test["box"],step,
                              out/f"compare-{i}.png",test.get("view")=="side")
        result["parts"] = test["parts"]
        result["within_limits"] = bool(result["size_error"]<=.05 and result["offset"]<=.03
            and result["outside"]==0 and result["iou"]>=test.get("min_iou",.9))
        scores.append(result)
    write(out/"measurements.json",measurements)
    write(out/"review.json",dict(status="correction_required" if any(not s["within_limits"] for s in scores) or any(r.get("clearance",{}).get("after") for r in records.values())
              else "visual_review_required",features=groups,restored_visibility=restored,refit_keep=adjusted,parts=records,protected=sorted(keep),
              missing=missing,references=scores,unmeasured=sorted(set(records)-{k for s in scores for k in s["parts"]})))
    print(cfg["name"],len(records),"parts",start,"splats",out)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("body",type=Path)
    cli.add_argument("design",type=Path,nargs="?")
    cli.add_argument("destination",type=Path,nargs="?")
    args = cli.parse_args()
    if args.design and args.destination:
        build(args.body,args.design,args.destination)
    elif args.design or args.destination:
        cli.error("provide both design and destination")
    else:
        print(json.dumps(inspect_body(*load(args.body)),indent=2))
