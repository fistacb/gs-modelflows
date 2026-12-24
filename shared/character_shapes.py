"""Character surface primitives in image x, y and forward depth."""
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import Profile
from .cloth import cloth
from .form import creases, planes
from .hair import scalp
from .ornaments import braid, rose
from .surfaces import wrap
from .strands import as_mass, hand, shine, SPREAD, stitches, strands
from .texture_sampling import rgb


# Kinds whose outline is a stack of measured sections.
SECTIONS = ("profile","shell","cloth")


def positive(x):
    if not np.isfinite(x) or x<=0:
        raise ValueError("Expected a finite positive dimension")
    return x


def shrink(rows, t):
    """Lining rows: inset by t; rows too small to inset (a closed top) keep a sliver at their centre."""
    out = []
    for y, l, r, b, f in rows:
        cx, cz = (l + r) / 2, (b + f) / 2
        hl, hz = min((r-l)/2, max((r-l)/2-t, 0.75)), min((f-b)/2, max((f-b)/2-t, 0.75))
        out.append([y, cx - hl, cx + hl, cz - hz, cz + hz])
    return out


def inpoly(poly, x, y):
    points = np.asarray(poly, float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points)<3 or not np.isfinite(points).all():
        raise ValueError("Expected a finite polygon of at least three xy pairs")
    mask = np.zeros(len(x), bool)
    for (u,v),(a,b) in zip(points,np.roll(points,1,axis=0)):
        if v != b:
            mask ^= ((v>y)!=(b>y)) & (x < (a-u)*(y-v)/(b-v)+u)
    return mask


def shell(it, step, rng, sections):
    """Profile rings with a front opening (angle range cut), lining and rim."""
    outer = Profile(dict(it, sections=sections(it["rows"])))
    inner = Profile(dict(it, sections=sections(shrink(it["rows"], it["thickness"]))))
    pts, cols, front = [], [], []
    for prof, col, is_outer in ((outer, it["color"], True), (inner, it["inner_color"], False)):
        q, fr = prof.rings(step, rng)
        keep = ~(fr & inpoly(it["cut"], q[:, 0], q[:, 1])) if "cut" in it else np.ones(len(q), bool)
        pts.append(q[keep]); front.append(fr[keep] if is_outer else np.zeros(keep.sum(), bool))
        cols.append(np.tile(rgb(col), (keep.sum(), 1)))

    # rim along the opening edge: walk the cut polygon, fill between outer and inner surface
    if "cut" in it:
        poly = np.asarray(it["cut"], float)
        rim = []
        lo, hi = outer.lo, outer.hi
        for a, b in zip(poly, np.roll(poly,-1,axis=0)):
            if np.array_equal(a,b): continue
            n = max(2, int(np.hypot(*(b - a)) / (step * 0.7)))
            for t in np.linspace(0, 1, n, endpoint=False):
                x, y = a + (b - a) * t
                if not lo <= y <= hi:
                    continue
                cx, r, f, bk = outer.fn(np.array([y]))[0]
                if abs(x - cx) >= r * 0.995:
                    continue
                zo = outer.front(np.array([x]), np.array([y]), strict=False)[0]
                ci, ri, fi, bi = inner.fn(np.array([y]))[0]
                zi = inner.front(np.array([x]), np.array([y]), strict=False)[0] if abs(x - ci) < ri else zo - it["thickness"]
                for z in np.arange(min(zi, zo), max(zi, zo) + 1e-6, step * 0.7):
                    rim.append((x, y, z))
        rim = np.asarray(rim, float).reshape(-1, 3)
        pts.append(rim); front.append(np.ones(len(rim), bool))
        cols.append(np.tile(rgb(it["rim_color"]), (len(rim), 1)))
    return np.vstack(pts), np.vstack(cols), np.concatenate(front), np.r_[
        np.ones(len(pts[0]),bool), np.zeros(sum(map(len,pts[1:])),bool)]


def frame_from(normal):
    normal = normal / np.linalg.norm(normal)
    up = np.array([0, 1.0, 0]) if abs(normal[1]) < .9 else np.array([1.0, 0, 0])
    a = np.cross(normal, up); a /= np.linalg.norm(a)
    return a, np.cross(normal, a)


def tube(center_pts, radius, step, rng):
    """Rings of `radius` around a closed or open polyline; returns points and a surface frame."""
    c = np.asarray(center_pts, float)
    if (c.ndim != 2 or c.shape[1]!=3 or len(c)<2 or not np.isfinite(c).all()
            or np.any(np.linalg.norm(np.diff(c,axis=0),axis=1)<1e-8)):
        raise ValueError("Need distinct consecutive xyz path points")
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    s = np.arange(0, seg[-1], step)
    if len(s)<2:
        raise ValueError("Decrease step for a short tube")
    pc = np.stack([np.interp(s, seg, c[:, k]) for k in range(3)], 1)
    tg = np.gradient(pc, axis=0)
    lengths = np.linalg.norm(tg,axis=1,keepdims=True)
    if (lengths<1e-8).any():
        raise ValueError("Split a reversing path into separate tubes")
    tg /= lengths
    n = max(6, int(np.ceil(2 * np.pi * radius / step)))
    pts, nrm, turn = [], [], []
    ref = frame_from(tg[0])[0]
    for p, t in zip(pc, tg):
        a, b = frame_from(t)
        # Carry one reference direction along the path so patterns do not twist.
        ref = ref - (ref @ t) * t
        ref /= np.linalg.norm(ref)
        th = (np.arange(n) + rng.random()) * 2 * np.pi / n
        d = np.outer(np.cos(th), a) + np.outer(np.sin(th), b)
        pts.append(p + radius * d); nrm.append(d)
        turn.append(np.arctan2(d @ np.cross(t, ref), d @ ref))
    pts, nrm = np.vstack(pts), np.vstack(nrm)
    return pts, dict(along=np.repeat(s, n), angle=np.concatenate(turn), radius=np.full(len(pts), float(radius)),
                     normal=nrm, active=np.ones(len(pts), bool), radius_at=lambda v: np.full(np.shape(v), float(radius)))


def torus(it, step, rng):
    (x0, y0, z0), R, r, th = it["center"], it["R"], it["r"], np.radians(it["theta"])
    d = np.array([-np.cos(th), 0, np.sin(th)])      # in-plane horizontal: image-left & forward
    up = np.array([0, -1.0, 0])                      # image y grows downward
    phi = np.linspace(0, 2 * np.pi, 400)
    cl = np.array([x0, y0, z0]) + R * (np.outer(np.cos(phi), d) + np.outer(np.sin(phi), up))
    q, fr = tube(cl, r, step, rng)
    return q, np.tile(rgb(it["color"]), (len(q), 1)), fr["normal"][:, 2] > 0, fr


def tube_x(it, step, rng):
    x0, x1 = it["x"]; y, z, r = it["y"], it["z"], it["r"]
    q, fr = tube([[x0, y, z], [x1, y, z]], r, step, rng)
    nrm = fr["normal"]
    cols = np.tile(rgb(it["color"]), (len(q), 1))
    caps = []
    ends = it.get("ends", ["spiral" if "spiral_color" in it else "flat"]*2)
    if len(ends)!=2 or any(e not in ("open","flat","spiral") for e in ends):
        raise ValueError("ends: [open/flat/spiral, open/flat/spiral]")
    for xe,style in zip((x0,x1),ends):
        if style=="open": continue
        g = np.arange(-r, r + step, step * .8)
        yy, zz = np.meshgrid(g, g); m = yy**2 + zz**2 <= r * r
        yy, zz = yy[m], zz[m]
        rad = np.hypot(yy, zz); ang = np.arctan2(zz, yy)
        spiral = np.sin(2 * np.pi * rad / positive(it.get("pitch",8)) - ang) > 0.55   # rolled-blanket spiral
        c = np.where(spiral[:, None], rgb(it["spiral_color"] if style=="spiral" else it["color"]), rgb(it["color"]))
        caps.append((np.c_[np.full(len(yy), xe), y + yy, z + zz], c))
    q = np.vstack([q] + [c[0] for c in caps]); cols = np.vstack([cols] + [c[1] for c in caps])
    front = np.r_[nrm[:, 2] > 0, np.zeros(len(q) - len(nrm), bool)]
    return q, cols, front, len(nrm), fr


def facing_out(host, x, y, g):
    """Direction the host's front faces at x, y, from its slope over g."""
    side = lambda dx, dy: (host.front(x + dx, y + dy, False) - host.front(x - dx, y - dy, False)) / 2 / (dx + dy)
    out = np.c_[-side(g / 2, 0), -side(0, g / 2), np.ones(len(x))]
    return out / np.linalg.norm(out, axis=1)[:, None]


def cover(it, x, y, clear):
    """1 where a decal hides what lies below it, falling to 0 at its rim over twice the clearance."""
    (cx, cy), (rx, ry) = it["center"], it["radii"]
    k = ((1 - np.hypot((x - cx) / rx, (y - cy) / ry)) * min(rx, ry) / (2 * clear)).clip(0, 1)
    return k * k * (3 - 2 * k)


def lower(q, name, host, above, clear):
    """Lower a surface under the decals that lie flush in it, so that they hide it without standing out.

    above lists (decal, its own clearance) from bottom to top. clear is the clearance this surface needs."""
    def depth(x, y, below, need):
        d = np.zeros(len(x))
        for i, (it, own) in enumerate(above[below:], below):
            w = cover(it, x, y, need)
            if (w > 0).any():
                d = np.maximum(d, w * (need + depth(x, y, i + 1, own)))
        return d
    ids = [it["id"] for it, _ in above]
    x, y = q[:, 0], q[:, 1]
    d = depth(x, y, ids.index(name) + 1 if name in ids else 0, clear)
    k = d > 0
    if k.any():
        q = q.copy()
        q[k] -= d[k, None] * facing_out(host, x[k], y[k], clear)
    return q


def decal(it, step, rng, hosts):
    if it["host"] not in hosts:
        raise ValueError("A decal needs a profile or shell host")
    host = hosts[it["host"]]
    (cx, cy), (rx, ry) = it["center"], it["radii"]
    g = step * 0.6
    xs, ys = np.meshgrid(np.arange(cx - rx, cx + rx + g, g), np.arange(cy - ry, cy + ry + g, g))
    m = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2 <= 1
    x, y = xs[m] + rng.random(m.sum()) * g * .3, ys[m]
    # The grid is even as seen from the front. Where the host turns away, fill the stretched gaps between its points.
    side = lambda dx, dy: (host.front(x + dx, y + dy, False) - host.front(x - dx, y - dy, False)) / 2 / (dx + dy)
    nx, ny = (np.rint(np.hypot(1, side(*d))).astype(int) for d in ((g / 2, 0), (0, g / 2)))
    more = []
    for i, j in {(int(i), int(j)) for i, j in zip(nx, ny)} - {(1, 1)}:
        k = (nx == i) & (ny == j)
        more += [np.c_[x[k] + g * u / i, y[k] + g * v / j] for u in range(i) for v in range(j) if u or v]
    if more:
        more = np.concatenate(more)
        more = more[((more[:, 0] - cx) / rx) ** 2 + ((more[:, 1] - cy) / ry) ** 2 <= 1]
        x, y = np.r_[x, more[:, 0]], np.r_[y, more[:, 1]]
    # Lift follows the direction the skin faces. Moving points only toward the viewer makes a bump where the host turns away.
    q = np.c_[x, y, host.front(x, y)] + it["lift"] * facing_out(host, x, y, g)
    return q, np.tile(rgb(it["color"]), (len(q), 1)), np.ones(len(q), bool)



def domed(item, rows):
    """Extend [y,left,right,back,front] rows past an end with a rounded cap of the given height."""
    dome = item.get("dome",{})
    if not isinstance(dome,dict) or set(dome)-{"top","bottom"}:
        raise ValueError('dome: {"top": height, "bottom": height}')
    if dome and item.get("kind")=="shell":
        raise ValueError("A shell cannot have a dome")
    rows = [list(map(float,r)) for r in rows]
    for end,height in dome.items():
        (y,l,r,b,f),near = (rows[0],rows[1]) if end=="top" else (rows[-1],rows[-2])
        height = positive(height)
        # Start the arc where its slope matches the section, so a tapering crown stays smooth.
        slope = max(0.,((near[2]-near[1])-(r-l))/2/abs(near[0]-y))
        q = min(.45,slope*height/max((r-l)/2,1e-6))
        first = np.arcsin(q/(1-q))
        extra = []
        for a in first+(np.pi/2-first)*np.array([.2,.4,.6,.78,.91,1]):
            k = max(0.,float(np.cos(a)/np.cos(first)))
            rise = float((np.sin(a)-np.sin(first))/(1-np.sin(first)))
            cx,cz,w,d = (l+r)/2,(b+f)/2,(r-l)/2*k,(f-b)/2*k
            extra.append([y+(-1 if end=="top" else 1)*height*rise,cx-w,cx+w,cz-d,cz+d])
        rows = extra[::-1]+rows if end=="top" else rows+extra
    return rows


def copied_locks(cfg):
    """Bundles of locks that take their colors from the drawing. Each entry names what shades them a second time.

    Drawn strokes never run exactly along the modeled locks, so lines and skin land in the middle of a lock as blots."""
    if "projection" not in cfg:
        return []
    found = []
    for p in cfg["parts"]:
        if p.get("kind")!="strand" or len(p.get("locks",[]))<4 and "scalp" not in p or not p.get("paint",{}).get("views",True):
            continue
        surface = p.get("surface","plain")
        kind = surface.get("type") if isinstance(surface,dict) else surface
        twice = [k for k in ("edge","grooves") if p.get(k)]+([kind] if kind in ("anime","metal","yarn") else [])
        found.append(dict(part=p["id"],twice=twice))
    return found


def grey_shadows(items):
    """Parts without the shadow color that others of the same layer and color have. Side by side, only theirs turn grey."""
    tinted = {(p.get("layer"),p["color"].lower()):p["id"] for p in items if "shade_color" in p}
    return [dict(part=p["id"],like=tinted[key]) for p in items
            if "shade_color" not in p and p.get("kind")!="decal" and (key:=(p.get("layer"),p["color"].lower())) in tinted]


def flat_lids(items, measured, hosts, ground=np.inf):
    """Ends closed flat although the outline is still curving in. A rounded head or shoulder needs a dome.

    Soles end flat on the ground."""
    found = []
    for item in items:
        rows = measured.get(item["id"],([],))[0]
        for end in item.get("close",[]):
            if len(rows)<3 or end in item.get("dome",{}):
                continue
            last,near = (rows[0],rows[1]) if end=="top" else (rows[-1],rows[-2])
            y,l,r,b,f = map(float,last)
            if end=="bottom" and y>=ground:
                continue
            height = abs(y-near[0])
            # Past 45 degrees in both views the outline is closer to a dome than to a wall.
            if min((near[2]-near[1])-(r-l),(near[4]-near[3])-(f-b))/2<=height or min(r-l,f-b)<=0:
                continue
            x,z = (l+r)/2,(b+f)/2
            inside = False
            for name,host in hosts.items():
                if name!=item["id"] and host.lo<y<host.hi:
                    cx,half,near_z,far_z = host.fn(y)
                    inside |= abs(x-cx)<half and far_z<z<near_z
            if not inside:
                found.append((item["id"],end))
    return found


def caps(item, rows, step):
    ends = item.get("close", [])
    if not isinstance(ends,list) or set(ends)-{"top","bottom"}:
        raise ValueError("close must list top and/or bottom")
    for end, row in (("top",rows[0]),("bottom",rows[-1])):
        if end not in ends or end in item.get("dome",{}):
            continue
        y,l,r,b,f = row
        a,c = (r-l)/2,(f-b)/2
        if min(a,c)<=0:
            continue
        u,v = np.meshgrid(np.arange(-a,a+step,step*.8),np.arange(-c,c+step,step*.8))
        power = positive(item.get("exponent",2))
        mask = (abs(u/a)**power+abs(v/c)**power<=1)
        x,z = (l+r)/2+u[mask],(b+f)/2+v[mask]
        keep = np.ones(len(x),bool)
        if "cut" in item and isinstance(item["cut"],list):
            keep &= ~((v[mask]>0) & inpoly(item["cut"],x,np.full_like(x,y)))
        yield np.c_[x[keep],np.full(keep.sum(),y),z[keep]]


def cut_mask(q, fr, host, spec, load=None, cx=0.):
    """Boolean mask of profile points kept after applying a polygon or view-mask cutout.

    spec may be a front [[x, y], ...] polygon (same as shell) or a dict keyed by
    front, back, right, left where each value is a mask rule dict or a design-space polygon.
    """
    if isinstance(spec,list):
        return ~(fr & inpoly(spec,q[:,0],q[:,1]))
    if not isinstance(spec,dict) or not spec or set(spec)-{"front","back","right","left"}:
        raise ValueError("cut: a front polygon or a dict of front/back/right/left mask rules or polygons")
    allowed = {"mask","origin","facing","scale","scale_y","offset_y","crop","invert","through","y","flip"}
    x,y,z = q.T
    mx = host.fn(np.clip(y,host.lo,host.hi))[:,0] if {"right","left"}&set(spec) else None
    keep = np.ones(len(q),bool)
    for view,entry in spec.items():
        gate = {"front":fr,"back":~fr,"right":x>mx if mx is not None else None,"left":x<mx if mx is not None else None}[view]
        rules = entry if isinstance(entry,list) and entry and isinstance(entry[0],dict) else [entry]
        for rule in rules:
            if isinstance(rule,dict):
                if set(rule)-allowed or not {"mask","origin"}<=set(rule):
                    raise ValueError(f"cut.{view}: requires mask and origin; allowed {sorted(allowed)}")
                if load is None:
                    raise ValueError(f"cut.{view}: mask cutout requires an image loader")
                m = load(rule["mask"],"L")>127
                if rule.get("invert"):
                    m = ~m
                if view=="front":
                    dx = x-cx
                elif view=="back":
                    dx = cx-x
                elif view=="right":
                    dx = rule.get("facing",-1)*z
                else:
                    dx = rule.get("facing",1)*z
                if rule.get("flip"):
                    dx = -dx
                u = rule["origin"]+dx*rule.get("scale",1)
                v = y*rule.get("scale_y",1)+rule.get("offset_y",0)
                on = np.ones(len(q),bool) if rule.get("through") else gate.copy()
                if "y" in rule:
                    lo,hi = rule["y"]
                    on &= (y>=lo)&(y<=hi)
                if "crop" in rule:
                    cl,ct,cr,cb = rule["crop"]
                    on &= (u>=cl)&(u<cr)&(v>=ct)&(v<cb)
                ix,iy = np.rint(u).astype(int),np.rint(v).astype(int)
                inside = on&(ix>=0)&(ix<m.shape[1])&(iy>=0)&(iy<m.shape[0])
                hit = np.zeros(len(q),bool)
                hit[inside] = m[iy[inside],ix[inside]]
                keep &= ~hit
            elif isinstance(rule,list):
                across = x if view in ("front","back") else z
                keep &= ~(gate & inpoly(rule,across,y))
            else:
                raise ValueError(f"cut.{view}: expected a mask rule dict or a polygon")
    if not keep.any():
        raise ValueError("cut removed every point")
    return keep


def extend(frame, count):
    """Cover later points, such as caps and linings, that keep a plain finish."""
    extra = count-len(frame["active"])
    out = {k:v if callable(v) else np.concatenate((v,np.zeros((extra,)+v.shape[1:],v.dtype)))
           for k,v in frame.items()}
    return out


def zones(item, q, c, allowed, host):
    """Recolor areas by height, by a drawn outline or by angle. Later zones win."""
    # Keep the shading already baked into grooves and folds. Read it once: a zone painted earlier is not a shadow.
    light = c.sum(1)/max(rgb(item["color"]).sum(),1)
    for zone in item["zones"]:
        if not isinstance(zone,dict) or set(zone)-{"color","y","poly","side","angles"} or "color" not in zone \
           or not {"y","poly","angles"}&set(zone):
            raise ValueError("zones: color with y, poly or angles")
        hit = allowed.copy()
        x,y,z = q.T
        if "y" in zone:
            a,b = zone["y"]
            hit &= (y>=a)&(y<b)
        if "poly" in zone:
            hit &= inpoly(zone["poly"],x,y)
        side = zone.get("side","front" if "poly" in zone else "both")
        if side not in ("front","back","both"):
            raise ValueError("zone side: front, back or both")
        if side!="both" or "angles" in zone:
            if host is None:
                mid = (z.min()+z.max())/2
                t = np.arctan2(x-(x.min()+x.max())/2,z-mid)
            else:
                t = host.angle(x,y,z)
            if side!="both":
                hit &= (np.cos(t)>0)==(side=="front")
            if "angles" in zone:
                a,b = np.radians(zone["angles"])
                hit &= (t-a)%(2*np.pi)<=b-a
        c[hit] = rgb(zone["color"])*light[hit,None]
    return c


def gradient(item, q, c, allowed, frame, rows):
    """Color along a part from [[position, color], ...]. 0 is the top or root and 1 the hem or tip."""
    stops = item["gradient"]
    if not isinstance(stops,list) or len(stops)<2 or any(len(s)!=2 for s in stops):
        raise ValueError(f"{item['id']}: gradient needs at least two [position, color] stops")
    at = np.array([s[0] for s in stops],float)
    if not np.isfinite(at).all() or at.min()<0 or at.max()>1 or (np.diff(at)<=0).any():
        raise ValueError(f"{item['id']}: gradient positions increase from 0 to 1")
    if frame is not None and "level" in frame:
        t = frame["level"]
    elif len(rows):
        t = (q[:,1]-rows[0][0])/(rows[-1][0]-rows[0][0])
    else:
        t = frame["along"]/max(frame["along"].max(),1e-6)
    base = np.asarray(rgb(item["color"]),float)
    ink = np.stack([np.interp(t,at,[rgb(s[1])[k] for s in stops]) for k in range(3)],1)
    # Trim and other painted bands keep their color. Baked shading carries over.
    shade = c@base/(base@base) if base.any() else np.ones(len(c))
    plain = allowed&(abs(c-base*shade[:,None]).max(1)<3)
    c[plain] = ink[plain]*shade[plain,None]
    return c


def turned(item, items):
    """The rotation of a part, or of the surface it is attached to."""
    spec,seen = item,set()
    while "rotate" not in spec:
        place = spec.get("host") or spec.get("around",{}).get("host") or spec.get("scalp",{}).get("host") or spec.get("braid",{}).get("host") or spec.get("braid",{}).get("around",{}).get("host")
        if isinstance(place,list):
            # A strand over several surfaces turns with the first one.
            place = place[0] if place else None
        if place not in items or place in seen:
            return None
        seen.add(place)
        spec = items[place]
    r = spec["rotate"]
    if not isinstance(r,dict) or set(r)!={"pivot","degrees"} or np.shape(r["pivot"])!=(3,) or np.shape(r["degrees"])!=(3,):
        raise ValueError(f"{spec['id']}: rotate takes pivot [x, y, depth] and degrees [x, y, z]")
    # The rotate of a round part inside a mascot design is a plain list and never reaches this point.
    return Rotation.from_euler("xyz",r["degrees"],degrees=True),np.asarray(r["pivot"],float)


def tuck(cfg):
    """Keep a hanging mass behind what it hangs behind.

    "behind" is [part IDs], or {"parts": [part IDs], "from": y} to leave rows above y untouched.
    The room left between them is one splat radius of each, so neither shows through the other."""
    parts = {p["id"]:p for p in cfg["parts"]}
    for item in [*cfg["parts"],*cfg.get("guides",[])]:
        spec = item.pop("behind",None)
        if spec is None:
            continue
        name = item["id"]
        if isinstance(spec,dict):
            if set(spec)-{"parts","from"} or "parts" not in spec:
                raise ValueError(f"{name}: behind dict takes parts and optional from")
            others = spec["parts"]
            y_from = float(spec.get("from",-np.inf))
        else:
            others = spec
            y_from = -np.inf
        if not isinstance(others,list) or not others or name in others or set(others)-set(parts):
            raise ValueError(f"{name}: behind lists the IDs of other parts")
        if "rows" not in item or any("rows" not in parts[o] for o in others):
            raise ValueError(f"{name}: behind needs parts made of rows")
        rows = np.array([r[:5] for r in item["rows"]],float)
        backs = {o:np.array([r[:5] for r in parts[o]["rows"]],float) for o in others}
        bevels = {}
        extra_ys = []
        if np.isfinite(y_from):
            f_start = float(np.interp(y_from,rows[:,0],rows[:,4]))
            for o,b in backs.items():
                if b[0,0]<y_from<b[-1,0]:
                    room = SPREAD*(item.get("step",cfg["step"])+parts[o].get("step",cfg["step"]))
                    f_target = float(np.interp(y_from,b[:,0],b[:,3]))-room
                    drop = max(0.,f_start-f_target)
                    y_to = min(float(b[-1,0]),y_from+drop)
                    bevels[o] = (f_start,drop,y_to)
                    extra_ys += [y_from,y_to]
        ys = np.unique(np.concatenate([rows[:,0],*(b[:,0] for b in backs.values()),extra_ys]))
        ys = ys[(ys>=rows[0,0])&(ys<=rows[-1,0])]
        table = np.column_stack([ys,*(np.interp(ys,rows[:,0],rows[:,k]) for k in range(1,5))])
        for o,b in backs.items():
            on = (ys>=b[0,0])&(ys<=b[-1,0])&(ys>=y_from)
            room = SPREAD*(item.get("step",cfg["step"])+parts[o].get("step",cfg["step"]))
            target = np.interp(ys[on],b[:,0],b[:,3])-room
            if o in bevels:
                f_start,drop,y_to = bevels[o]
                if drop>0 and y_to>y_from:
                    k = np.clip((ys[on]-y_from)/(y_to-y_from),0.,1.)
                    limit = f_start*(1.-k)+target*k
                    table[on,4] = np.minimum(table[on,4],limit)
                    continue
            table[on,4] = np.minimum(table[on,4],target)
        thin = table[:,4]<=table[:,3]
        if thin.any():
            raise ValueError(f"{name}: no room behind {', '.join(others)} at y {ys[thin][0]:.0f}. Measure its rear edge again")
        item["rows"] = table.tolist()
    return cfg


def generate(item, rows, step, rng, hosts, sections, load=None, cx=0.):
    result = shape(item,rows,step,rng,hosts,sections,load=load,cx=cx)
    q,c,fr,paint,frame = result
    if "gradient" in item:
        c = gradient(item,q,np.asarray(c,float),paint,frame,rows)
    host = hosts.get(item["id"]) if item.get("kind","profile") in SECTIONS else None
    if host is not None and host.folds:
        t = host.angle(*q[paint].T)
        c[paint] *= 1-.3*host.wave(t,q[paint][:,1])[:,None]**1.5
    if "zones" in item:
        c = zones(item,q,c,paint,host)
    if "shine" in item:
        if frame is None or "mass" not in frame:
            raise ValueError(item["id"]+": shine is for strands")
        c = shine(item["shine"],q,np.asarray(c,float),frame)
    if frame is not None and "line_color" in item:
        # Drawn lines have a color of their own, whatever the hair color around them. Gray lines look heavy on light hair.
        c = c+(np.asarray(rgb(item["line_color"]),float)-c)*frame["line"][:,None]
    if "planes" in item or "creases" in item:
        if frame is None:
            if host is None:
                raise ValueError("planes and creases need a solid part, not a decal")
            frame = wrap(q,item,host)
            frame["active"] = np.asarray(paint,bool).copy()
        # Shading and projection must follow the new surface.
        frame["exact"] = np.ones(len(q),bool)
        c = np.asarray(c,float)
        if "planes" in item:
            planes(item,q,frame)
        if "creases" in item:
            c = creases(item,q,c,frame)
    return q,c,fr,paint,frame


def shape(item, rows, step, rng, hosts, sections, load=None, cx=0.):
    """Points, colors, front side, paintable points and the surface frame (None for profile and decal)."""
    kind = item.get("kind","profile")
    paint = frame = None
    if kind in ("profile","shell"):
        if kind=="shell":
            positive(item["thickness"])
            q,c,fr,paint = shell(dict(item,rows=rows),step,rng,sections)
            frame = wrap(q[paint],item,hosts[item["id"]])
            frame["active"] = np.ones(len(frame["along"]),bool)
        else:
            q,fr = hosts[item["id"]].rings(step,rng)
            if "cut" in item:
                keep = cut_mask(q,fr,hosts[item["id"]],item["cut"],load,cx)
                q,fr = q[keep],fr[keep]
            c = np.tile(rgb(item["color"]),(len(q),1))
            paint = np.ones(len(q),bool)
        for cap in caps(item,rows,step):
            q = np.vstack((q,cap))
            c = np.vstack((c,np.tile(rgb(item.get("cap_color",item["color"])),(len(cap),1))))
            fr = np.r_[fr,np.zeros(len(cap),bool)]
            paint = np.r_[paint,np.zeros(len(cap),bool)]
    elif kind=="cloth":
        q,c,fr,paint,frame,level = cloth(item,hosts[item["id"]],step)
        frame["level"] = level
    elif kind=="decal":
        for r in item["radii"]: positive(r)
        if item.get("mask_pad",0)<0: raise ValueError("Negative mask_pad")
        if item.get("lift",0)<0: raise ValueError("Negative decal lift")
        q,c,fr = decal(item if "lift" in item else dict(item,lift=.8),step,rng,hosts)
    elif kind in ("strand","hand","stitches"):
        spec = item
        if "scalp" in item:
            spec = {k:v for k,v in item.items() if k not in ("scalp","width")}
            spec["locks"] = scalp(item,hosts)
        elif "rose" in item or "braid" in item:
            spec = {k:v for k,v in item.items() if k not in ("rose","braid","width")}
            spec["locks"] = rose(item) if "rose" in item else braid(item,hosts)
        elif kind!="strand":
            spec = {k:v for k,v in item.items() if k in ("id","color")}
            spec["locks"] = hand(item) if kind=="hand" else stitches(item,hosts)
        q,crease,frame = strands(spec,step,rng,hosts)
        base = np.asarray(rgb(item["color"]),float)
        if "line_color" in item:
            c = np.tile(base,(len(q),1))
        else:
            c = base*(.72+.28*crease[:,None])
        if item.get("mass"):
            frame["light"] = as_mass(frame,item["mass"])
        fr = frame["normal"][:,2]>0
        frame["exact"] = frame["active"]
    else:
        r = positive(item["r"])
        if kind=="torus":
            if not item["R"]>r: raise ValueError("Torus needs R > r")
            q,c,fr,frame = torus(dict({"theta":0},**item),step,rng)
        elif kind=="tube":
            q,frame = tube(item["path"],r,step,rng)
            fr = frame["normal"][:,2]>0
            c = np.tile(rgb(item["color"]),(len(q),1))
        elif kind=="tube_x":
            q,c,fr,count,frame = tube_x(item,step,rng)
            paint = (np.arange(len(q))<count) | bool(item.get("paint_ends",False))
        else:
            raise ValueError("Unknown shape "+kind)
    if frame is not None:
        frame = extend(frame,len(q))
    return q,c,fr,paint if paint is not None else np.ones(len(q),bool),frame
