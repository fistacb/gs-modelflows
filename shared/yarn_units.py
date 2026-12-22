"""Build a surface out of its material: knitted stitches, cords or single combed hairs.

The outside of the yarn stays on the measured outline, so a yarn doll does not grow by the yarn's thickness.
"""
import numpy as np
from scipy.spatial import cKDTree

LIGHT = np.array([-.45,-.62,.64])/np.linalg.norm([-.45,-.62,.64])


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)


def spin(path, normal, radius, color, rng, turns):
    """Three-ply yarn along each path. Only the visible side is filled."""
    m,k,_ = path.shape
    tangent = unit(np.gradient(path,axis=1))
    side = unit(np.cross(tangent,normal))
    up = np.cross(side,tangent)
    d = .66*np.median(radius)
    length = np.median(np.linalg.norm(np.diff(path,axis=1),axis=2).sum(1))
    ns = int(np.clip(np.ceil(length/d),4,400))
    na = max(6,int(np.ceil(np.radians(230)*np.median(radius)/d)))
    s = np.linspace(0,k-1,ns)
    i = np.minimum(s.astype(int),k-2)
    f = (s-i)[None,:,None]
    at = lambda v: v[:,i]*(1-f)+v[:,i+1]*f
    p,side,up,rad = at(path),unit(at(side)),unit(at(up)),at(radius[:,:,None])[:,:,0]
    a = np.radians(np.linspace(-25,205,na))
    phase = turns*2*np.pi*np.linspace(0,1,ns)[None,:,None]+rng.random((m,1,1))*.4
    ply = (.5+.5*np.cos(3*(a[None,None,:]-phase)))**.6
    n = side[:,:,None]*np.cos(a)[None,None,:,None]+up[:,:,None]*np.sin(a)[None,None,:,None]
    x = p[:,:,None]+n*(rad[:,:,None]*(.80+.20*ply))[...,None]
    shade = (.84+.24*(n@LIGHT))*(.72+.28*np.clip(np.sin(a)+.25,0,1))[None,None,:]*(.84+.16*ply)
    tone = color[:,None,None]*shade[...,None]*(1+rng.normal(0,.025,(m,1,1,1)))
    return x.reshape(-1,3),tone.reshape(-1,3),np.full(x.size//3,d*.62)


class Chart:
    """Look up position and normal from the distance along a surface and the angle around it."""

    def __init__(self, q, frame):
        on = frame["active"]
        self.q,self.n,self.s = q[on],frame["normal"][on],frame["along"][on]
        self.a = np.mod(frame["angle"][on],2*np.pi)
        self.r = float(np.percentile(frame["radius"][on],75))
        self.tree = cKDTree(np.concatenate([np.c_[self.s,(self.a+o)*self.r] for o in (-2*np.pi,0,2*np.pi)]))
        self.lo,self.hi = float(self.s.min()),float(self.s.max())
        self.girth = frame["radius_at"]

    def __call__(self, s, a):
        d,i = self.tree.query(np.stack([s,np.mod(a,2*np.pi)*self.r],-1),k=6)
        i %= len(self.q)
        w = 1/(d+.35)**2
        w /= w.sum(-1,keepdims=True)
        return (self.q[i]*w[...,None]).sum(-2),unit((self.n[i]*w[...,None]).sum(-2))


def knit(chart, width, colors, tree, reach):
    """Stockinette: columns of V stitches whose legs tuck under the next course."""
    h = width*.8
    rows = np.arange(chart.lo+h*.5,chart.hi,h)
    if not len(rows):
        raise ValueError("This part is too small for the yarn width")
    girth = 2*np.pi*np.maximum(chart.girth(rows),1e-6)
    base = np.percentile(girth,80)/width
    cells = []
    for s,g in zip(rows,girth):
        n = max(4,int(round(base)))
        while n>6 and g/n<.62*width:
            n = int(np.ceil(n/2))
        cells.append(np.c_[np.full(n,s),(np.arange(n)+.5)*2*np.pi/n,np.full(n,2*np.pi/n),np.full(n,g/n)])
    cells = np.concatenate(cells)
    middle,_ = chart(cells[:,0],cells[:,1])
    d,j = tree.query(middle)
    keep = d<reach
    cells,j = cells[keep],j[keep]
    u = np.linspace(-1,1,7)
    strands = []
    for sign in (-1,1):
        s = cells[:,:1]-u[None]*h*.98
        a = cells[:,1:2]+sign*(.06+.2*(1+u))[None]*cells[:,2:3]
        p,n = chart(np.clip(s,chart.lo,chart.hi),a)
        radius = width*.235*(1-.12*abs(u))[None]*np.clip(cells[:,3]/width,.5,1.25)[:,None]
        lift = width*(.30*(.55+.42*np.cos(u*np.pi/2*.95))-.5)
        strands.append((p+n*lift[None,:,None],n,radius,colors[j]))
    return [np.concatenate(v) for v in zip(*strands)]


def cords(chart, width, colors, tree):
    """Yarns laid side by side along a lock, band or tie."""
    s = np.linspace(chart.lo,chart.hi,max(8,int((chart.hi-chart.lo)/(width*.6))))
    g = np.maximum(chart.girth(s),1e-6)
    n = max(3,int(round(2*np.pi*g.max()/width)))
    a = (np.arange(n)+.5)*2*np.pi/n
    shape = (n,len(s))
    p,normal = chart(np.broadcast_to(s,shape),np.broadcast_to(a[:,None],shape))
    radius = np.broadcast_to(np.clip(np.pi*g/n*1.08,.12*width,.62*width),shape).copy()
    _,j = tree.query(p[:,len(s)//2])
    return p-normal*radius[...,None]*.95,normal,radius,colors[j]


def fur(chart, width, length, q, colors, frame, rng):
    """Combed hairs. Each one starts under the outline, follows the surface and ends in a thin tip on it."""
    on = np.flatnonzero(frame["active"])
    # Even spacing: keep one random point per cell of the hair width.
    order = rng.permutation(on)
    _,first = np.unique(np.floor(q[order]/(width*.8)).astype(int),axis=0,return_index=True)
    root = order[first]
    root = root[frame["along"][root]<chart.hi-.5*width]
    m,k = len(root),7
    t = np.linspace(0,1,k)
    # Hairs near the end of a part stay short instead of standing out sideways from its cap.
    size = np.minimum(length*rng.uniform(.7,1.15,m),chart.hi-frame["along"][root]+2*width)
    s = frame["along"][root][:,None]+size[:,None]*t
    a = frame["angle"][root][:,None]+(rng.normal(0,.22,m)*size/np.maximum(frame["radius"][root],width))[:,None]*t
    over = np.maximum(s-chart.hi,0)
    p,n = chart(np.minimum(s,chart.hi),a)
    # Hairs that pass the end of the part keep going straight instead of piling up there.
    p[:,1:] += unit(p[:,1:]-p[:,:1])*over[:,1:,None]
    p += n*(width*(-.75+.7*t**.8+rng.uniform(-.2,.05,(m,1))))[...,None]
    radius = np.broadcast_to(width*(.40*(1-t)**.7+.08),(m,k))
    shade = (.80+.24*t)[None]*(.90+.16*np.clip(n@LIGHT,-.6,1))*(1+rng.normal(0,.05,(m,1)))
    return p.reshape(-1,3),(colors[root][:,None]*shade[...,None]).reshape(-1,3),radius.ravel()


def yarn(item, q, colors, frame, step, rng):
    """Replace a smooth surface by yarn over a darker core. Returns points, colors and splat sizes."""
    spec = item["unit"]
    if not isinstance(spec,dict) or set(spec)-{"type","width","length"} or spec.get("type") not in ("knit","cord","fur") or "width" not in spec or ("length" in spec)!=(spec["type"]=="fur"):
        raise ValueError(f"{item['id']}: unit takes type knit, cord or fur and the width measured in the drawing. Fur also takes a length")
    width = float(spec["width"])
    if not np.isfinite(width) or width<2*step:
        raise ValueError(f"{item['id']}: the unit width must be at least twice the step")
    tree = cKDTree(q)
    chart = Chart(q,frame)
    if spec["type"]=="fur":
        length = float(spec["length"])
        if not width<length<=30*width:
            raise ValueError(f"{item['id']}: fur length must be 1 to 30 times its width")
        x,tone,size = fur(chart,width,length,q,colors,frame,rng)
        return np.vstack([x,q-frame["normal"]*.7*width]),np.vstack([tone.clip(0,255),colors*.9]),np.r_[size,np.full(len(q),.77*step)]
    if spec["type"]=="knit":
        p,n,r,c = knit(chart,width,colors,tree,step*2.2)
        turns,sink,dark = .8,.55*width,.5
    else:
        p,n,r,c = cords(chart,width,colors,tree)
        turns = np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1).mean()/(width*2)
        sink,dark = np.minimum(.4*width,.55*frame["radius"])[:,None],.72
    x,tone,size = spin(p,n,r,c,rng,turns)
    # Closed ends carry no stitches, so they keep the full size and color.
    rest = ~frame["active"][:,None]
    core = q-frame["normal"]*np.where(rest,.12*width,sink)
    return np.vstack([x,core]),np.vstack([tone.clip(0,255),colors*np.where(rest,.9,dark)]),np.r_[size,np.full(len(q),.77*step)]
