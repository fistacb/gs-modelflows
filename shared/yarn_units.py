"""Build a surface out of its material: knitted stitches, cords or single combed hairs.

The outside of the yarn stays on the measured outline, so a yarn doll does not grow by the yarn's thickness.
"""
import numpy as np
from scipy.spatial import cKDTree

LIGHT = np.array([-.45,-.62,.64])/np.linalg.norm([-.45,-.62,.64])


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)


def spin(path, normal, radius, color, rng, turns, tuck=0):
    """Three-ply yarn along each path. Only the visible side is filled. tuck darkens both ends, where a stitch dives under the next."""
    m,k,_ = path.shape
    tangent = unit(np.gradient(path,axis=1))
    side = unit(np.cross(tangent,normal))
    up = np.cross(side,tangent)
    # Splats must stay well below the yarn's thickness or the stitches melt together.
    d = .5*np.median(radius)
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
    # Yarn shades its own roundness only, as if every spot faced the viewer. The surface finish lights the body
    # as a whole. Lighting it here as well would leave the back twice as dark as the front.
    right = unit(np.cross([0.,1.,0.],up))
    here = right*LIGHT[0]+np.cross(up,right)*LIGHT[1]+up*LIGHT[2]
    light = (n*here[:,:,None]).sum(-1)
    shade = (.84+.24*light)*(.72+.28*np.clip(np.sin(a)+.25,0,1))[None,None,:]*(.84+.16*ply)
    shade = shade*np.clip(.84+.26*light,.72,1.1)/.98
    if np.any(tuck):
        t = np.linspace(-1,1,ns)[None,:,None]
        shade = shade*(1-np.reshape(tuck,(-1,1,1))*np.where(t<0,.45,1)*abs(t)**2.5)
    # Light passes through pale yarn, so white hair keeps shallow shadows and does not turn grey.
    pale = (color.mean(1)/255)[:,None,None]**2
    shade = 1-(1-shade)*(1-.6*pale)
    tone = color[:,None,None]*shade[...,None]*(1+rng.normal(0,.025,(m,1,1,1)))
    return x.reshape(-1,3),tone.reshape(-1,3),np.full(x.size//3,d*.66)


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
    # A tapering tip keeps ever smaller stitches on its surface instead of burying full-size ones in the core.
    fit = lambda v: np.clip(chart.girth(np.atleast_1d(v))/(.75*width),.3,1)
    rows = [chart.lo+.4*width*fit(chart.lo)[0]]
    while rows[-1]<chart.hi:
        rows.append(rows[-1]+.8*width*fit(rows[-1])[0])
    rows = np.array(rows[:-1])
    if not len(rows):
        raise ValueError("This part is too small for the yarn width")
    girth = 2*np.pi*np.maximum(chart.girth(rows),1e-6)
    scale = fit(rows)
    base = np.percentile(girth,80)/width
    cells = []
    for s,g,k in zip(rows,girth,scale):
        n = max(4,int(round(base)))
        while n>6 and g/n<.62*width*k:
            n = int(np.ceil(n/2))
        cells.append(np.c_[np.full(n,s),(np.arange(n)+.5)*2*np.pi/n,np.full(n,2*np.pi/n),np.full(n,g/n),np.full(n,k)])
    cells = np.concatenate(cells)
    middle,_ = chart(cells[:,0],cells[:,1])
    d,j = tree.query(middle)
    keep = d<reach
    cells,j = cells[keep],j[keep]
    u = np.linspace(-1,1,7)
    strands = []
    for sign in (-1,1):
        s = cells[:,:1]-u[None]*.78*width*cells[:,4:5]
        a = cells[:,1:2]+sign*(.06+.2*(1+u))[None]*cells[:,2:3]
        p,n = chart(np.clip(s,chart.lo,chart.hi),a)
        radius = width*.26*(1-.2*abs(u))[None]*np.minimum(np.clip(cells[:,3]/width,.3,1.25),.25+.75*cells[:,4])[:,None]
        lift = width*(.36*np.cos(u*np.pi/2*.95)-.62)
        strands.append((p+n*(lift[None]*cells[:,4:5])[...,None],n,radius,colors[j],cells[:,4]))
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


def fur(chart, width, length, q, colors, frame, rng, lift=0, tuft=0):
    """Combed hairs. Each one starts under the outline, follows the surface and ends in a thin tip on it."""
    on = np.flatnonzero(frame["active"])
    # Even spacing: keep one random point per cell of the hair width.
    order = rng.permutation(on)
    _,first = np.unique(np.floor(q[order]/(width*.8)).astype(int),axis=0,return_index=True)
    root = order[first]
    root = root[frame["along"][root]<chart.hi-.5*width]
    # Standing hairs are seen against the background, where gaps between splats would show as beads.
    m,k = len(root),max(7,int(np.ceil(2.6*length/width))) if lift else 7
    t = np.linspace(0,1,k)
    # Hairs near the end of a part stay short instead of standing out sideways from its cap.
    size = np.minimum(length*rng.uniform(.7,1.15,m),chart.hi-frame["along"][root]+2*width)
    s = frame["along"][root][:,None]+size[:,None]*t
    a = frame["angle"][root][:,None]+(rng.normal(0,.22,m)*size/np.maximum(frame["radius"][root],width))[:,None]*t
    over = np.maximum(s-chart.hi,0)
    p,n = chart(np.minimum(s,chart.hi),a)
    # Hairs that pass the end of the part keep going straight instead of piling up there.
    p[:,1:] += unit(p[:,1:]-p[:,:1])*over[:,1:,None]
    if lift:
        # Fur gathers in small tufts. Hairs lean toward the leader of their tuft and leave the surface with it.
        _,lead = np.unique(np.floor(q[root]/tuft).astype(int),axis=0,return_index=True)
        own = lead[cKDTree(q[root][lead]).query(q[root])[1]]
        rise = rng.uniform(.35,1,m)[own]*rng.uniform(.8,1,m)
        p += (p[own]-p)*(.5*t**1.5)[None,:,None]
        p += n[own]*(lift*t**1.6*rise[:,None])[...,None]
    p += n*(width*(-.75+.7*t**.8+rng.uniform(-.2,.05,(m,1))))[...,None]
    radius = np.broadcast_to(width*(.40*(1-t)**.7+(.13 if lift else .08)),(m,k))
    shade = (.80+.24*t)[None]*(.90+.16*LIGHT[2])*(1+rng.normal(0,.05,(m,1)))
    return p.reshape(-1,3),(colors[root][:,None]*shade[...,None]).reshape(-1,3),radius.ravel()


def lock_frame(frame, own):
    """One strand of several, with its own girth from root to tip."""
    one = {k:(v[own] if isinstance(v,np.ndarray) and len(v)==len(own) else v) for k,v in frame.items() if k!="lock"}
    order = np.argsort(one["along"])
    s,r = one["along"][order],one["radius"][order]
    one["radius_at"] = lambda v: np.interp(v,s,r)
    return one


def yarn(item, q, colors, frame, step, rng):
    """Replace a smooth surface by yarn over a darker core. Returns points, colors and splat sizes."""
    if "lock" in frame:
        # Distance and angle repeat from strand to strand. Mixing them would put the yarn between two locks.
        found = [yarn(item,q[own],colors[own],lock_frame(frame,own),step,rng) for own in (frame["lock"]==k for k in np.unique(frame["lock"]))]
        return tuple(np.concatenate(v) for v in zip(*found))
    spec = item["unit"]
    if not isinstance(spec,dict) or set(spec)-{"type","width","length","lift","tuft"} or spec.get("type") not in ("knit","cord","fur") or "width" not in spec or ("length" in spec)!=(spec["type"]=="fur"):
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
        lift = float(spec.get("lift",0))
        if not 0<=lift<=length:
            raise ValueError(f"{item['id']}: fur lift must be 0 to its length")
        tuft = float(spec.get("tuft",4.5*width))
        if not width<=tuft<=2*length:
            raise ValueError(f"{item['id']}: a tuft is at least one hair wide and at most twice their length")
        x,tone,size = fur(chart,width,length,q,colors,frame,rng,lift,tuft)
        return np.vstack([x,q-frame["normal"]*.7*width]),np.vstack([tone.clip(0,255),colors*.9]),np.r_[size,np.full(len(q),.77*step)]
    if spec["type"]=="knit":
        p,n,r,c,full = knit(chart,width,colors,tree,step*2.2)
        turns,tuck = .8,.5*((full-.3)/.7)
        sink = np.minimum(.6*width,.6*frame["radius"])[:,None]
        # The gaps are dark, but a tip too thin for full stitches shows more core and must not turn grey.
        # Pale yarn has lighter gaps as well.
        dark = .85+.1*(colors.mean(1,keepdims=True)/255)**2-.42*np.clip(frame["radius"]/(.75*width)-.3,0,.7)[:,None]/.7
    else:
        p,n,r,c = cords(chart,width,colors,tree)
        turns = np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1).mean()/(width*2)
        tuck = 0
        sink,dark = np.minimum(.4*width,.55*frame["radius"])[:,None],.72
    x,tone,size = spin(p,n,r,c,rng,turns,tuck)
    # Closed ends carry no stitches, so they keep the full size and color.
    rest = ~frame["active"][:,None]
    core = q-frame["normal"]*np.where(rest,.12*width,sink)
    return np.vstack([x,core]),np.vstack([tone.clip(0,255),colors*np.where(rest,.9,dark)]),np.r_[size,np.where(rest[:,0],.77,.55)*step]
