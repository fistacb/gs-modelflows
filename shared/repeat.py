"""Write a thing once: rings, square frames and buttons as locks of one strand part, and the other side of a pair."""
import copy
import numpy as np
from .ornaments import frame_of

TURN = {"left":"right","right":"left"}


def mark(spec):
    """Turn a ring, frame or dot into an ordinary lock.

    center: [x, y] with a host, whose surface gives the depth, or [x, y, depth] with face. radii: half width and height,
    to the middle of the wire for a ring or frame and to the rim for a dot."""
    kinds = [k for k in ("ring","frame","dot") if k in spec]
    if not kinds:
        return spec
    kind = kinds[0]
    shape = spec[kind]
    if len(kinds)>1 or {"path","around"}&set(spec) or not isinstance(shape,dict) or set(shape)!={"center","radii"}:
        raise ValueError(f"{kind}: center and radii, without path or around")
    c,r = np.asarray(shape["center"],float),np.asarray(shape["radii"],float)
    flat = spec.get("host") is not None
    if c.shape!=((2,) if flat else (3,)) or r.shape!=(2,) or not np.isfinite(c).all() or not np.isfinite(r).all() or r.min()<=0:
        raise ValueError(f"{kind}: center [x, y] with a host or [x, y, depth] without one, and two radii above 0")
    out = {k:v for k,v in spec.items() if k!=kind}
    if kind=="dot":
        long = int(r[1]>r[0])
        uv = np.zeros((3,2))
        uv[:,long] = np.array([-1,0,1])*r[long]
        out["width"] = 2*float(r[1-long])
        out.setdefault("ends",["round","round"])
    else:
        a = np.linspace(0,2*np.pi,721)
        # A superellipse: 2 is round. A frame is close to a rectangle with small round corners.
        power = 1. if kind=="ring" else .25
        bend = lambda v: np.sign(v)*abs(v)**power
        uv = np.c_[bend(np.sin(a)),-bend(np.cos(a))]*r
        s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(uv,axis=0),axis=1))]
        uv = np.stack([np.interp(np.linspace(0,s[-1],49),s,uv[:,k]) for k in range(2)],1)
        out["ends"] = ["flat","flat"]
        # Round wire that lies on the surface, not half inside it.
        out.setdefault("thickness",out.get("width"))
        if flat and out["thickness"] is not None:
            out.setdefault("lift",out["thickness"]/2)
    if flat:
        out["path"] = (c+uv).tolist()
    else:
        n,right,down = frame_of(spec.get("face",[0,0,1]),kind)
        out["path"] = (c+uv[:,:1]*right+uv[:,1:]*down).tolist()
        out["face"] = n.tolist()
    return out


# Fields that mean the same on both sides.
SAME = set("""kind fabric layer color shade_color inner_color rim_color cap_color line_color spiral_color exponent close dome gradient
surface look material unit step overlap contact paint lift feather mask_pad thickness radii R r y z width pitch taper grooves groove_depth
edge section cup line_width outline mass shine length curl spread mark count size opening trim roll dense folds paint_ends
depth_ratio ends white_threshold""".split())


def other_side(item, names, axis):
    """The same part, reflected at x = axis."""
    flip = lambda p: [2*axis-p[0],*p[1:]]
    turn = lambda v: [-v[0],*v[1:]]
    each = lambda f,v: [f(p) for p in v] if isinstance(v[0],(list,tuple)) else f(v)

    def host(v):
        return [names.get(h,h) for h in v] if isinstance(v,list) else names.get(v,v)

    def around(v):
        v = dict(v,host=host(v["host"]))
        if "angles" in v:
            v["angles"] = [-v["angles"][1],-v["angles"][0]]
        return v

    def place(p, side):
        """Paths on the left and right hold depth instead of x, so only the side changes."""
        across = p.get("side",side) in TURN
        new = dict(p)
        for key,v in p.items():
            if key=="path" and not across:
                new[key] = [flip(q) for q in v]
            elif key in ("ring","frame","dot") and not across:
                new[key] = dict(v,center=flip(v["center"]))
            elif key=="side":
                new[key] = TURN.get(v,v)
            elif key=="face":
                new[key] = each(turn,v)
            elif key=="host":
                new[key] = host(v)
            elif key=="around":
                new[key] = around(v)
        return new

    side = item.get("side","front")
    out = {}
    for key,v in item.items():
        if key in ("id","bone","mirror","path","ring","frame","dot","side","host","around") or key in SAME:
            out[key] = v
        elif key=="face" and not isinstance(v,dict):
            out[key] = v
        elif key=="rows":
            out[key] = [[r[0],2*axis-r[2],2*axis-r[1],*r[3:]] for r in v]
        elif key=="locks":
            out[key] = [place(p,side) for p in v]
        elif key=="creases":
            out[key] = [dict(place(p,"front"),flip=not p.get("flip",False)) if p.get("side","front") not in TURN else place(p,"front") for p in v]
        elif key=="zones":
            out[key] = [{**z,**({"poly":[flip(p) for p in z["poly"]]} if "poly" in z else {}),
                         **({"angles":[-z["angles"][1],-z["angles"][0]]} if "angles" in z else {})} for z in v]
        elif key=="lines":
            out[key] = [place(p,"front") for p in v]
        elif key=="braid":
            out[key] = place(v,"front")
        elif key=="rose":
            out[key] = {**v,"center":flip(v["center"]),"face":turn(v.get("face",[0,0,1])),"turn":-v.get("turn",0)}
        elif key in ("center","wrist"):
            out[key] = flip(v)
        elif key in ("direction","up","thumb"):
            out[key] = turn(v)
        elif key=="flutes":
            out[key] = {**v,**{k:[flip(p) for p in v[k]] for k in ("front","back") if v.get(k)}}
            for k in TURN:
                if k in v:
                    out[key].pop(k,None)
            out[key].update({TURN[k]:v[k] for k in TURN if k in v})
            if "over" in v:
                out[key]["over"] = -v["over"]
        elif key=="cut":
            out[key] = [flip(p) for p in v]
        elif key=="x":
            out[key] = [2*axis-v[1],2*axis-v[0]]
        elif key in ("theta","facing"):
            out[key] = -v
        elif key=="hem":
            uneven = isinstance(v,list) and min(p[0] for p in v)<0
            out[key] = [[-a,d] for a,d in v[::-1]] if uneven else v
        elif key=="rotate":
            out[key] = dict(pivot=flip(v["pivot"]),degrees=[v["degrees"][0],-v["degrees"][1],-v["degrees"][2]])
        else:
            raise ValueError(f"{item['id']}: mirror cannot turn {key} around. Write the other side as its own part")
    out = place(out,side)
    if item.get("kind")=="tube_x" and "ends" in item:
        out["ends"] = item["ends"][::-1]
    return out


def pairs(parts, axis):
    """Add the other side of every part with mirror: {"id": ..., "bone": ..., "x": ...}. x is the axis, the figure's middle if left out."""
    names = {}
    for p in parts:
        m = p.get("mirror")
        if m is None:
            continue
        if not isinstance(m,dict) or set(m)-{"id","bone","x"} or not m.get("id"):
            raise ValueError(f"{p.get('id')}: mirror takes id and optional bone and x")
        names[p["id"]] = m["id"]
    out = []
    for p in parts:
        m = p.get("mirror")
        one = {k:v for k,v in p.items() if k!="mirror"}
        out.append(one)
        if m is not None:
            out.append({**other_side(copy.deepcopy(one),names,float(m.get("x",axis))),"id":m["id"],"bone":m.get("bone",p.get("bone"))})
    return out


def bands(parts):
    """Let parts sit on a band: {band: (the surface under it, how far its outside stands off that surface)}."""
    found = {}
    for p in parts:
        if p.get("kind")!="strand":
            continue
        locks = [{**p,**k} for k in p["locks"]] if isinstance(p.get("locks"),list) and p["locks"] else [p]
        under = {k["around"].get("host") if isinstance(k.get("around"),dict) else None for k in locks}
        if len(under)==1 and None not in under and "width" in locks[0]:
            # The middle of a strand lies on the surface, so half of its thickness stands out.
            out = max(float(k.get("lift",0))+float(np.max(k.get("thickness",np.max(k.get("width",0))*.45)))/2 for k in locks)
            found[p["id"]] = (under.pop(),out)
    return found


def on_bands(parts):
    """A part whose host is a band lies on the outside of the band."""
    known = bands(parts)
    def move(spec, lift):
        name,own = spec.get("host"),spec.get("lift",lift)
        if isinstance(name,list) or name not in known:
            return spec
        under,out = known[name]
        return dict(spec,host=under,lift=(np.asarray(own,float)+out).tolist())
    result = []
    for p in parts:
        rest = {"strand":0,"stitches":0,"decal":.8}.get(p.get("kind"))
        if rest is None:
            result.append(p)
            continue
        q = dict(p)
        if isinstance(p.get("locks"),list):
            # A lock may carry a surface or a lift of its own.
            own = [{**{k:p[k] for k in ("host","lift") if k in p},**lock} for lock in p["locks"]]
            q["locks"] = [move(o,rest) if isinstance(o.get("host"),str) and o["host"] in known and "around" not in o else lock for o,lock in zip(own,p["locks"])]
        result.append(move(q,rest))
    return result


def whole(design):
    """The design with both sides of every pair written out."""
    if any("mirror" in p for p in design["parts"]):
        design = dict(design,parts=pairs(design["parts"],design["frame"][0]))
    return design
