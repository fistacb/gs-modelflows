"""Forms that many characters wear and that repeat by a rule: a rolled rose and a plaited braid, both made of strands."""
import numpy as np
from .strands import around_path, surface_path, unit


def frame_of(face, name):
    """Outward direction, and the directions that look right and down when seen from there."""
    n = np.asarray(face,float)
    if n.shape!=(3,) or not np.isfinite(n).all() or np.linalg.norm(n)<1e-8:
        raise ValueError(name+": face is one outward direction")
    n = unit(n)
    down = np.array([0,1.,0]) if abs(n[1])<.95 else np.array([0,0,1.])
    down = unit(down-(down@n)*n)
    return n,np.cross(down,n),down


def rose(item):
    """Rings of cupped petals that stand up more toward the middle, closed by a rolled bud.

    center, radius: measured in the drawing. petals: count in each ring from the outside in. height: depth over radius.
    turn: degrees, so that two roses side by side are not copies."""
    spec = item["rose"]
    keys = {"center","radius","face","petals","height","turn"}
    if not isinstance(spec,dict) or set(spec)-keys or not {"center","radius"}<=set(spec):
        raise ValueError(f"rose: center, radius and optional {sorted(keys-{'center','radius'})}")
    c,size = np.asarray(spec["center"],float),float(spec["radius"])
    rings = spec.get("petals",[7,6,5,4])
    height,turn = float(spec.get("height",.8)),np.radians(float(spec.get("turn",0)))
    if c.shape!=(3,) or not np.isfinite(c).all() or not size>0 or not 0<height<=2 or not rings or any(type(k)!=int or not 3<=k<=12 for k in rings):
        raise ValueError("rose: center [x, y, depth], radius above 0, 3..12 petals in a ring, height 0..2")
    n,right,down = frame_of(spec.get("face",[0,0,1]),"rose")
    locks = []
    bud = .24
    for i,count in enumerate(rings):
        # 0 for the outermost ring, close to 1 next to the bud.
        inner = i/len(rings)
        far = size*(1-(1-bud)*inner)
        base = height*size*(.05+.55*inner)
        top = base+height*size*(.3+.25*inner)
        for j in range(count):
            a = turn+2*np.pi*(j+.5*(i%2))/count+i*.35
            way = right*np.sin(a)+down*np.cos(a)
            # Petals of one ring differ a little in length, always in the same way.
            reach = far*(1+.05*np.sin(j*2.4+i))
            # Out of the middle, up, and over: the rim curls outward.
            path = [c+way*reach*r+n*z for r,z in ((.12,base),(.55,base+(top-base)*.55),(.86,top),(1,top-(top-base)*.3*(1-inner)))]
            normal = [unit(n*(1-.4*inner)+way*k) for k in (-.5,-.45,-.1,.35)]
            locks.append(dict(path=np.array(path).tolist(),face=np.array(normal).tolist(),width=2*reach*np.sin(np.pi/count)*(1.02+.3*inner),
                              thickness=size*.07,outline=[[0,.5],[.35,.85],[.68,1],[.9,.8],[1,.5]],cup=.22+.2*inner,ends=["round","round"]))
    # The bud is a rolled sheet: seen from outside, its edge draws the spiral.
    a = np.linspace(0,2*np.pi*1.8,26)
    r = size*bud*(1-.8*a/a[-1])
    out = right*np.sin(a+turn)[:,None]+down*np.cos(a+turn)[:,None]
    z = height*size*(.72+.2*a/a[-1])
    locks.append(dict(path=(c+out*r[:,None]+n*z[:,None]).tolist(),face=out.tolist(),width=height*size*.5,thickness=size*.075,ends=["round","round"]))
    return locks


def braid(item, hosts):
    """A plait of three locks: plump leaves that come from both sides in turn and cross in the middle.

    path as on any strand (host, face or around), width: measured across the braid. pitch: distance between two leaves of one side."""
    spec = item["braid"]
    keys = {"path","host","side","lift","around","face","pitch","taper"}
    if not isinstance(spec,dict) or set(spec)-keys or ("path" in spec)==("around" in spec):
        raise ValueError(f"braid: path or around, and optional {sorted(keys-{'path','around'})}")
    width = float(item["width"])
    pitch,taper = float(spec.get("pitch",width*.6)),float(spec.get("taper",1))
    if not width>0 or not pitch>0 or not 0<taper<=1:
        raise ValueError("braid: width and pitch above 0, taper 0..1")
    lift = float(spec.get("lift",0))
    if "around" in spec:
        c,n,t,_ = around_path(spec["around"],hosts,lift)
    elif "host" in spec:
        if spec["host"] not in hosts:
            raise ValueError("A braid host must be a profile or shell")
        c,n,t,_ = surface_path(spec["path"],[hosts[spec["host"]]],lift,spec.get("side","front"))
    else:
        c = np.asarray(spec["path"],float)
        if c.ndim!=2 or c.shape[1]!=3 or len(c)<2:
            raise ValueError("braid needs [x, y, depth] points, a host or around")
        t = np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
        t = t/t[-1]
        n = np.broadcast_to(np.asarray(spec.get("face",[0,0,1]),float),c.shape)
    length = np.linalg.norm(np.diff(c,axis=0),axis=1).sum()
    at = lambda v,u: np.stack([np.interp(u,t,v[:,k]) for k in range(3)],-1)
    count = max(2,int(round(2*length/pitch)))
    step = length/count
    locks = []
    for i in range(count):
        side = 1 if i%2 else -1
        # Start at the outer edge and slide forward to just past the middle, where the next leaf covers the end.
        along = (i*step+np.array([-.15,.35,.95,1.5])*pitch)
        u = (along/length).clip(0,1)
        w = width*(1-(1-taper)*u)
        p,normal = at(c,u),unit(at(n,u))
        ahead = at(c,(u+.01).clip(0,1))-at(c,(u-.01).clip(0,1))
        ahead = unit(ahead-np.sum(ahead*normal,1)[:,None]*normal)
        across = np.cross(normal,ahead)
        # Beyond the ends of the path the leaf goes straight on.
        p = p+ahead*(along-u*length)[:,None]
        p = p+across*(side*w*np.array([.3,.34,.12,-.12]))[:,None]+normal*(w*np.array([-.08,.12,.16,-.06]))[:,None]
        locks.append(dict(path=p.tolist(),face=normal.tolist(),width=(pitch*np.array([.4,.84,.84,.35])*w/width).tolist(),
                          thickness=(w*np.array([.2,.42,.4,.16])).tolist(),ends=["round","round"]))
    return locks
