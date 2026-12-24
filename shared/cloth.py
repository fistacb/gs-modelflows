"""Hanging cloth with a front opening, flutes, a shaped hem, a turned-out edge, trim and a real lining."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from .texture_sampling import rgb

KEYS = {"facing","dense","opening","flutes","hem","roll","trim","thickness","inner_color","rim_color"}


def curve(value, name, lo, hi):
    """One number, or increasing [position, value] pairs."""
    v = np.asarray(value,float)
    if v.ndim==0 and np.isfinite(v):
        return lambda t: np.full(np.shape(t),float(v))
    if v.ndim!=2 or v.shape[1]!=2 or len(v)<2 or not np.isfinite(v).all() or (np.diff(v[:,0])<=0).any():
        raise ValueError(f"{name}: a number or increasing [position, value] pairs")
    if v[:,0].min()<lo-1e-6 or v[:,0].max()>hi+1e-6:
        raise ValueError(f"{name}: positions must lie in {lo:g}..{hi:g}")
    f = PchipInterpolator(*v.T)
    return lambda t: f(np.clip(t,v[0,0],v[-1,0]))


def smooth(t):
    t = np.clip(t,0,1)
    return t*t*(3-2*t)


def settings(item, name, needed, optional):
    spec = item.get(name)
    if spec is None:
        return None
    if not isinstance(spec,dict) or not needed<=set(spec) or set(spec)-needed-set(optional):
        raise ValueError(f"{item['id']}: {name} takes {sorted(needed)} and optional {sorted(optional)}")
    return {**optional,**spec}


class Sheet:
    """The cloth as a grid. v runs from the top to the hem and angle from one front edge around the back."""

    def __init__(self, item, profile):
        self.p = profile
        self.lo,self.hi = profile.lo,profile.hi
        # Which way the opening and the start of the hem look: 0 front, 90 the model's +x side, -90 the other.
        self.facing = float(item.get("facing",0))
        if not -180<=self.facing<=180:
            raise ValueError("facing: degrees, -180..180")
        self.gap = curve(item.get("opening",0),"opening",self.lo,self.hi)
        gaps = self.gap(np.linspace(self.lo,self.hi,65))
        if gaps.min()<0 or gaps.max()>=175:
            raise ValueError("opening: half angle in degrees, 0..175")
        self.closed = gaps.max()==0
        # Where two legs pull the cloth apart, rows of splats stand closer together: [[angle, times], ...].
        self.dense = curve(item.get("dense",1),"dense",0,180)
        if self.dense(np.linspace(0,180,181)).min()<1:
            raise ValueError("dense: 1 or more")
        # Angles 0..180 give both sides the same hem. With angles below 0 the model's -x side has its own.
        hem = np.asarray(item.get("hem",0),float)
        self.uneven = hem.ndim==2 and hem.shape[1]==2 and hem[:,0].min()<0
        self.drop = curve(item.get("hem",0),"hem",-180 if self.uneven else 0,180)
        if self.uneven and abs(self.drop(-180.)-self.drop(180.))>1e-6:
            raise ValueError("hem: -180 and 180 are the same place at the back and need the same value")
        self.flutes = settings(item,"flutes",{"count","depth"},dict(start=0.,vary=.15,power=1.5,sharp=1.))
        self.roll = settings(item,"roll",{"radius"},dict(width=.2,start=.8,turn=145))
        if self.flutes and (type(self.flutes["count"])!=int or not 2<=self.flutes["count"]<=60 or self.flutes["depth"]<0
                            or not 0<=self.flutes["start"]<1 or not 1<=self.flutes["sharp"]<=12):
            raise ValueError("flutes: count 2..60, depth not negative, start 0..1, sharp 1..12")
        if self.roll and (self.closed or self.roll["radius"]<=0 or not 0<self.roll["width"]<=1 or not 0<=self.roll["start"]<1):
            raise ValueError("roll needs an opening, a positive radius, width 0..1 and start 0..1")

    def at(self, m, n):
        v = np.linspace(0,1,m)[:,None]
        section = np.broadcast_to(self.lo+v*(self.hi-self.lo),(m,n))
        gap = np.radians(self.gap(section))
        s = (np.arange(n)+.5)/n if self.closed else np.linspace(0,1,n)
        whole = np.linspace(0,1,2001)
        many = self.dense(np.degrees(np.pi-abs(2*np.pi*whole-np.pi)))
        total = np.r_[0,np.cumsum((many[1:]+many[:-1])/2)]
        s = np.interp(s*total[-1],total,whole)
        t = gap+(2*np.pi-2*gap)*s
        q = self.p.place((t+np.radians(self.facing)).ravel(),section.ravel()).reshape(m,n,3)
        turn = np.degrees(np.pi-abs(t-np.pi))
        # The sections give the width. The hem line then moves each strip of cloth up or down.
        q[...,1] = self.lo+v*(self.hi+self.drop(np.where(t>np.pi,-turn,turn) if self.uneven else turn)-self.lo)
        valley = np.zeros((m,n))
        if self.flutes:
            f = self.flutes
            k = np.clip((v-f["start"])/(1-f["start"]),0,1)**f["power"]
            b = t-np.pi
            wave = .5-.5*np.cos(f["count"]*(b+f["vary"]*np.sin(2*b)))
            # A higher sharp narrows the valleys to pleat lines and leaves flat cloth between them.
            valley = wave**f["sharp"]*k
            # Ridges stay on the measured outline and valleys sink inward.
            q = q-self.outward(q)*(f["depth"]*valley)[...,None]
        if self.roll:
            r = self.roll
            edge = 2*np.minimum(s,1-s)
            a = smooth(1-edge/r["width"])*smooth((v-r["start"])/(1-r["start"]))*np.radians(r["turn"])
            q = q+self.outward(q)*(r["radius"]*(1-np.cos(a)))[...,None]
            q[...,1] -= r["radius"]*(a-np.sin(a))
        return q,valley,t,np.broadcast_to(v,(m,n))

    def outward(self, q):
        if self.closed:
            wide = np.concatenate([q[:,-1:],q,q[:,:1]],1)
            across = np.gradient(wide,axis=1)[:,1:-1]
        else:
            across = np.gradient(q,axis=1)
        n = np.cross(across,np.gradient(q,axis=0))
        n /= np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-9)
        away = q-q.mean(1,keepdims=True)
        return n*(1 if (n*away).sum()>=0 else -1)


def cloth(item, profile, step):
    """Points, colors, front side, paintable points, surface frame and distance down the cloth."""
    sheet = Sheet(item,profile)
    thick = float(item.get("thickness",2*step))
    if thick<=0:
        raise ValueError("thickness must be positive")
    rough = sheet.at(65,241)[0]
    loop = np.concatenate([rough,rough[:,:1]],1) if sheet.closed else rough
    m = max(8,int(np.ceil(np.linalg.norm(np.diff(rough,axis=0),axis=2).sum(0).max()/step))+1)
    n = max(12,int(np.ceil(np.linalg.norm(np.diff(loop,axis=1),axis=2).sum(1).max()/step))+1)
    n = int(np.ceil(n*sheet.dense(np.linspace(0,180,361)).mean()))
    if m*n>4_000_000:
        raise ValueError(f"{item['id']}: step is too small for this cloth")
    q,valley,t,v = sheet.at(m,n)
    normal = sheet.outward(q)
    down = np.r_[np.zeros((1,n)),np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=2),0)]
    width = np.linalg.norm(np.diff(q,axis=1),axis=2)
    side = np.c_[np.zeros(m),np.cumsum(width,1)]
    from_edge = np.minimum(side,side[:,-1:]-side)
    color = np.tile(rgb(item["color"]),(m,n,1)).astype(float)
    trim = np.full((m,n),-1)
    for i,band in enumerate(item.get("trim",[])):
        if not isinstance(band,dict) or not {"color","width"}<=set(band) or set(band)-{"color","width","inset","edges"}:
            raise ValueError("trim: color, width and optional inset, edges")
        a,b = band.get("inset",0),band.get("inset",0)+band["width"]
        edges = band.get("edges",["hem","opening"])
        if set(edges)-{"hem","opening","top"} or band["width"]<=0 or a<0:
            raise ValueError("trim edges: hem, opening, top. Width positive, inset not negative")
        near = np.full((m,n),np.inf)
        for name,d in (("hem",down[-1]-down),("opening",from_edge),("top",down)):
            if name in edges and not (name=="opening" and sheet.closed):
                near = np.minimum(near,d)
        trim[(near>=a)&(near<=b)] = i
        color[trim==i] = rgb(band["color"])
    color *= (1-.3*valley)[...,None]
    back = q-normal*thick
    inner = np.tile(rgb(item.get("inner_color",item["color"])),(m,n,1))*(.86+.14*valley)[...,None]
    pts,cols = [q.reshape(-1,3),back.reshape(-1,3)],[color.reshape(-1,3),inner.reshape(-1,3)]
    cuts = [np.s_[-1],np.s_[0]]+([] if sheet.closed else [np.s_[:,0],np.s_[:,-1]])
    for d in np.arange(step*.7,thick,step*.7):
        for cut in cuts:
            pts.append((q-normal*d)[cut])
            cols.append(np.tile(rgb(item["rim_color"]),(len(q[cut]),1)) if "rim_color" in item else color[cut])
    count = m*n
    points = np.vstack(pts)
    paint = np.zeros(len(points),bool)
    paint[:count] = True
    normals = np.zeros_like(points)
    normals[:count] = normal.reshape(-1,3)
    normals[count:2*count] = -normals[:count]
    normals[2*count:] = np.concatenate([normal[c] for _ in np.arange(step*.7,thick,step*.7) for c in cuts]) if len(pts)>2 else 0
    along = np.zeros(len(points)); along[:count] = down.ravel()
    angle = np.zeros(len(points)); angle[:count] = (t-np.pi).ravel()
    girth = np.maximum(side[:,-1],step)/(2*np.pi)
    radius = np.full(len(points),girth.max()); radius[:count] = np.repeat(girth,n)
    reach = down.mean(1)
    frame = dict(along=along,angle=angle,radius=radius,normal=normals,active=paint.copy(),exact=paint.copy(),
                 radius_at=lambda s: np.interp(s,reach,girth))
    level = np.ones(len(points)); level[:count] = v.ravel(); level[count:2*count] = v.ravel()
    return points,np.vstack(cols),paint&(normals[:,2]>0),paint,frame,level
