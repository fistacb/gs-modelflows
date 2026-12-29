"""Hanging cloth with a front opening, flutes, a shaped hem, a turned-out edge, trim and a real lining."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from .texture_sampling import rgb

# What a fabric decides. thick: thickness in steps, the finest the splats can show. bend: inner radius of a fold, in thicknesses.
# The place, width and height of the folds and the shadow color come from the drawing.
FABRICS = dict(thin=dict(thick=2,bend=.5),thick=dict(thick=3,bend=1),leather=dict(thick=3,bend=2))

KEYS = {"supports","fabric","facing","dense","opening","flutes","hem","roll","trim","thickness","inner_color","rim_color"}


# How a drawing shows a ridge: the axis across it, the axis toward the viewer and its sign.
VIEWS = dict(front=(0,2,1),back=(0,2,-1),left=(2,0,-1),right=(2,0,1))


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


def fabric(item, step):
    """Thickness, and the radius on the outside of a fold when the fabric is named."""
    name = item.get("fabric")
    if name is None:
        return float(item.get("thickness",2*step)),None
    if name not in FABRICS:
        raise ValueError(f"fabric: {', '.join(FABRICS)}")
    if "shade_color" not in item:
        raise ValueError("fabric needs shade_color, the drawn color of the deepest fold shadow")
    thick = float(item.get("thickness",FABRICS[name]["thick"]*step))
    return thick,thick*(FABRICS[name]["bend"]+1)


def covered(q, out, reach, share=None):
    """The shadow of the folds: 0 where no cloth stands higher beside the point, 1 in the deepest valley that can be seen.

    The shadow color is read in the drawing at that valley, so the shape decides where the shadow lies and the drawing how dark it is.
    share: how much of the cloth is in shadow in the drawing. The same share of the points ends up in the darker half.
    """
    m,n = q.shape[:2]
    tangent = np.cross(np.array([0.,1,0]),out)
    tangent /= np.maximum(np.linalg.norm(tangent,axis=2,keepdims=True),1e-9)
    along = np.gradient(q,axis=1)
    tangent *= np.sign((along*tangent).sum(2).mean() or 1)
    loop = np.linalg.norm(q[:,0]-q[:,-1],axis=1).mean()<3*np.linalg.norm(along,axis=2).mean()
    hops = np.unique(np.rint(np.geomspace(1,max(2,reach),28)).astype(int))
    light = np.zeros((m,n))
    hidden = np.zeros((m,n),bool)
    for way in (1,-1):
        rise = np.zeros((m,n))
        for hop in hops:
            to = np.arange(n)+way*hop
            use = np.ones(n,bool) if loop else (to>=0)&(to<n)
            gap = q[:,to%n]-q
            angle = np.arctan2((gap*out).sum(2),way*(gap*tangent).sum(2))
            # Only cloth that stands higher hides the light. Past 90 degrees it lies over the point.
            rise = np.maximum(rise,np.where(use&(angle>0)&((gap*out).sum(2)>1e-6),angle,0))
        light += np.cos(rise)/2
        hidden |= rise>np.pi/2
    lost = 1-light.clip(0,1)
    deepest = np.percentile(lost[~hidden],99.5) if (~hidden).any() else 1
    if deepest<=1e-3:
        return np.zeros((m,n))
    lost = (lost/deepest).clip(0,1)
    if share is not None:
        lost = lost**(np.log(.5)/np.log(np.clip(np.quantile(lost[~hidden],1-share),.01,.99)))
    return lost


class Sheet:
    """The cloth as a grid. v runs from the top to the hem and angle from one front edge around the back."""

    def __init__(self, item, profile, turn=None):
        self.p = profile
        self.supports = item.get("supports",[])
        self.turn = turn
        self.lo,self.hi = profile.lo,profile.hi
        # Which way the opening and the start of the hem look: 0 front, 90 the model's +x side, -90 the other.
        self.facing = float(item.get("facing",0))
        if not -180<=self.facing<=180:
            raise ValueError("facing: degrees, -180..180")
        opening = np.asarray(item.get("opening",0),float)
        if opening.ndim==2 and opening.shape[1]==3:
            # Per-height angles for the -x and +x edges of an asymmetric opening.
            self.end_gap = curve(opening[:,[0,1]],"opening",self.lo,self.hi)
            self.gap = curve(opening[:,[0,2]],"opening",self.lo,self.hi)
        else:
            self.end_gap = self.gap = curve(opening,"opening",self.lo,self.hi)
        heights = np.linspace(self.lo,self.hi,65)
        gaps = np.stack([self.gap(heights),self.end_gap(heights)])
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
        self.flutes = settings(item,"flutes",{"depth"},dict(count=None,start=0.,vary=.15,power=1.,sharp=None,hem=0.,over=0.,
                                                            front=None,back=None,left=None,right=None))
        self.ridges = None
        if self.flutes and any(self.flutes[k] is not None for k in VIEWS):
            if self.flutes["count"] is not None or "hem" in item:
                raise ValueError("flutes: measured ridges (front, back, left, right) replace count and the hem of the part")
            self.ridges = self.measured()
        if self.flutes and self.ridges is None and type(self.flutes["count"])!=int:
            raise ValueError("flutes: count, or the ridges measured at the hem as front, back, left, right")
        self.roll = settings(item,"roll",{"radius"},dict(width=.2,start=.8,turn=145))
        if self.flutes and (self.ridges is None and not 2<=self.flutes["count"]<=60 or not -1<=self.flutes["over"]<=1 or self.flutes["depth"]<0
                            or not 0<=self.flutes["start"]<1 or not 1<=(self.flutes["sharp"] or 1)<=12
                            or not 0<=self.flutes["hem"]<self.hi-self.lo):
            raise ValueError("flutes: count 2..60, depth not negative, start 0..1, sharp 1..12, over -1..1, hem not negative and shorter than the cloth")
        if self.roll and (self.closed or self.roll["radius"]<=0 or not 0<self.roll["width"]<=1 or not 0<=self.roll["start"]<1):
            raise ValueError("roll needs an opening, a positive radius, width 0..1 and start 0..1")

    def measured(self):
        """The angle and the hem height of each ridge, from its place in the drawings."""
        t = np.linspace(0,2*np.pi,3601)[:-1]
        found = []
        for view,(axis,look,sign) in VIEWS.items():
            for spot in self.flutes[view] or []:
                if len(spot)!=2 or not np.isfinite(spot).all():
                    raise ValueError(f"flutes {view}: [place across, hem height] of each ridge")
                # The cloth is as wide as its sections say at the height where this ridge ends.
                edge = self.p.place(t+np.radians(self.facing),np.full(len(t),np.clip(spot[1],self.lo,self.hi)))
                out = edge-edge.mean(0)
                seen = np.where(sign*out[:,look]>=0)[0]
                near = seen[np.argmin(abs(edge[seen,axis]-spot[0]))]
                # A box-like section (high exponent) moves fast near the axes, so refine the angle by bisection.
                y_at = np.clip(spot[1],self.lo,self.hi)
                val = edge[near,axis]
                angle = t[near]
                if abs(val-spot[0])>1e-3:
                    step_t = 2*np.pi/len(t)
                    for nb in (angle-step_t,angle+step_t):
                        v_nb = self.p.place(np.array([nb+np.radians(self.facing)]),np.array([y_at]))[0,axis]
                        if (val-spot[0])*(v_nb-spot[0])<=0:
                            a0,a1,v0 = angle,nb,val
                            for _ in range(20):
                                mid = (a0+a1)/2
                                vm = self.p.place(np.array([mid+np.radians(self.facing)]),np.array([y_at]))[0,axis]
                                if (v0-spot[0])*(vm-spot[0])<=0:
                                    a1 = mid
                                else:
                                    a0,v0 = mid,vm
                            angle,val = (a0+a1)/2,self.p.place(np.array([(a0+a1)/2+np.radians(self.facing)]),np.array([y_at]))[0,axis]
                            break
                if abs(val-spot[0])>max(2.,.03*np.ptp(edge[:,axis])):
                    raise ValueError(f"flutes {view}: {spot[0]:g} lies outside the hem, {edge[:,axis].min():.0f}..{edge[:,axis].max():.0f}")
                pt = self.p.place(np.array([angle+np.radians(self.facing)]),np.array([y_at]))[0]-edge.mean(0)
                phi = float(np.arctan2(pt[0],pt[2]))
                found.append((angle%(2*np.pi),spot[1],view,spot,phi))
        found.sort(key=lambda r:r[0])
        # A ridge at a corner shows in two drawings. It is one ridge, and the front or back drawing places it.
        apart = lambda r,o: abs((r[4]-o[4]+np.pi)%(2*np.pi)-np.pi)
        found = [r for r in found if r[2] in ("front","back") or not any(o[2] in ("front","back") and apart(r,o)<np.radians(3) for o in found)]
        if len(found)<3:
            raise ValueError("flutes: at least 3 measured ridges")
        a = np.array([r[0] for r in found])
        gap = np.radians(float(self.gap(self.hi)))
        end_gap = np.radians(float(self.end_gap(self.hi)))
        if not self.closed and (a[0]<gap-.05 or a[-1]>2*np.pi-end_gap+.05):
            bad = found[0] if a[0]<gap-.05 else found[-1]
            ends = self.p.place(np.array([gap,2*np.pi-end_gap])+np.radians(self.facing),np.full(2,self.hi))
            raise ValueError(f"flutes {bad[2]}: {bad[3]} lies in the opening, whose edges are at x={ends[0,0]:.0f} and x={ends[1,0]:.0f}. Measure the opening again")
        close = [i for i in range(len(found)) if apart(found[i],found[(i+1)%len(found)])<np.radians(3)]
        if len(close):
            twice = [f"{found[i][2]} {found[i][3]} and {found[j][2]} {found[j][3]}" for i,j in ((i,(i+1)%len(a)) for i in close)]
            raise ValueError("flutes: the same ridge is written twice, write it once: "+"; ".join(twice))
        return a,np.array([r[1] for r in found],float)

    def folds(self, t):
        """At each angle: the count of ridges passed, the angle to the next ridge, and the drop of the hem."""
        if self.ridges is None:
            f = self.flutes; b = t-np.pi
            return f["count"]*(b+f["vary"]*np.sin(2*b))/(2*np.pi),2*np.pi/f["count"],None
        a,y = self.ridges
        if self.closed:
            k = np.arange(-2,len(a)+2); turn = k//len(a)
            x = a[k%len(a)]+2*np.pi*turn; h = y[k%len(a)]
        else:
            x = np.r_[2*a[0]-a[1],a,2*a[-1]-a[-2]]; h = np.r_[y[0],y,y[-1]]; k = np.arange(-1,len(a)+1)
            t = np.clip(t,x[0],x[-1])
        phase = PchipInterpolator(x,k)(t)
        return phase,1/np.maximum(PchipInterpolator(x,k).derivative()(t),1e-6),PchipInterpolator(x,h)(t)-self.hi

    def at(self, m, n):
        v = np.linspace(0,1,m)[:,None]
        section = np.broadcast_to(self.lo+v*(self.hi-self.lo),(m,n))
        gap = np.radians(self.gap(section))
        s = (np.arange(n)+.5)/n if self.closed else np.linspace(0,1,n)
        whole = np.linspace(0,1,2001)
        many = self.dense(np.degrees(np.pi-abs(2*np.pi*whole-np.pi)))
        if self.closed and self.p.power>2:
            # On a boxy section equal angles leave wide gaps on the flat faces. Equal lengths of cloth do not.
            edge = self.p.place(2*np.pi*whole+np.radians(self.facing),np.full(len(whole),self.hi))
            many = many*np.maximum(np.linalg.norm(np.gradient(edge,axis=0),axis=1),1e-9)
        total = np.r_[0,np.cumsum((many[1:]+many[:-1])/2)]
        s = np.interp(s*total[-1],total,whole)
        end_gap = gap if self.end_gap is self.gap else np.radians(self.end_gap(section))
        t = gap+(2*np.pi-(gap+end_gap))*s
        phase = wave = None
        if self.flutes:
            f = self.flutes
            phase,room,drop = self.folds(t)
            c = np.cos(2*np.pi*phase)
            # A second, finer wave narrows the turn at the ridge.
            wave = np.clip((1.3-c-.3*(2*c*c-1))/2,0,1)
            if f["over"]:
                # Broad faces that lie over the next one: the ridge stays and the valley moves back under it.
                wave = .5-.5*c
                grow = np.clip((v-f["start"])/(1-f["start"]),0,1)
                fade = 1 if self.closed else smooth(np.minimum(t-gap,2*np.pi-end_gap-t)/room)
                t = t-f["over"]*room*wave*grow*fade
        turn = np.degrees(np.pi-abs(t-np.pi))
        if self.ridges is None:
            drop = self.drop(np.where(t>np.pi,-turn,turn) if self.uneven else turn)
        # A strip that ends higher is a shorter strip, not a squeezed one: at every height the sections give the width.
        height = self.lo+v*(self.hi+drop-self.lo)
        section = np.clip(height,self.lo,self.hi)
        q = self.p.place((t+np.radians(self.facing)).ravel(),section.ravel()).reshape(m,n,3)
        q[...,1] = height
        valley = np.zeros((m,n))
        if self.flutes:
            f = self.flutes
            k = np.clip((v-f["start"])/(1-f["start"]),0,1)**f["power"]
            # A higher sharp narrows the valleys to pleat lines and leaves flat cloth between them.
            sharp = f["sharp"] or 1
            if f["sharp"] is None and self.turn and not f["over"]:
                # The fabric turns with its own radius, so a valley between broad faces is two turns wide. Its walls stay below about 60 degrees.
                across = np.linalg.norm(q-q.mean(1,keepdims=True),axis=2)*room
                share = np.clip(max(2*self.turn,f["depth"])/np.maximum(across,1e-6),.05,.5)
                sharp = np.log(.5)/np.log(np.cos(np.pi*share/2)**2)
            valley = wave**sharp*k
            # Ridges stay on the measured outline and valleys sink inward.
            q = q-self.away(t,section)*(f["depth"]*valley)[...,None]
            # The hem rises in the valleys. The lift fades out quickly above the hem.
            q[...,1] -= f["hem"]*valley*v**4
        if self.roll:
            r = self.roll
            edge = 2*np.minimum(s,1-s)
            a = smooth(1-edge/r["width"])*smooth((v-r["start"])/(1-r["start"]))*np.radians(r["turn"])
            q = q+self.outward(q)*(r["radius"]*(1-np.cos(a)))[...,None]
            q[...,1] -= r["radius"]*(a-np.sin(a))
        return q,valley,t,np.broadcast_to(v,(m,n))

    def away(self, t, section):
        """The outward direction of the measured outline, before any fold."""
        a = t+np.radians(self.facing); d = .01
        shape = (*t.shape,3)
        place = lambda a,y: self.p.place(a.ravel(),np.clip(y,self.lo,self.hi).ravel()).reshape(shape)
        n = np.cross(place(a+d,section)-place(a-d,section),place(a,section+.5)-place(a,section-.5))
        n /= np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-9)
        out = place(a,section); out = out-out.mean(1,keepdims=True)
        return n*(1 if (n*out).sum()>=0 else -1)

    def drape(self,q,thickness):
        """Translate cloth and lining together along depth, preserving projected edges."""
        normal = self.outward(q)
        if not self.supports:
            return q,normal
        from scipy.interpolate import PchipInterpolator
        offset = np.zeros(q.shape[:2])
        mid = self.p.fn(np.clip(q[...,1],self.lo,self.hi))
        side = np.where(q[...,2]>=(mid[...,2]+mid[...,3])/2,1.,-1.)
        for support in self.supports:
            y,l,r,b,f = np.asarray(support["rows"]).T
            shape = PchipInterpolator(y,np.c_[(l+r)/2,(r-l)/2,f,b],extrapolate=False)
            lo,hi = support["range"]
            gap,power = support["gap"],support["power"]
            for distance in np.linspace(0,thickness,max(2,int(np.ceil(thickness))+1)):
                x,h,z = np.moveaxis(q-normal*distance,-1,0)
                mask = (h>=lo)&(h<=hi)
                cx,radius,front,back = shape(h[mask]).T
                u = abs(x[mask]-cx)/np.maximum(radius+gap,np.finfo(float).eps)
                extent = ((front-back)/2+gap)*np.maximum(0,1-u**power)**(1/power)
                required = extent+side[mask]*((front+back)/2-z[mask])
                offset[mask] = np.maximum(offset[mask],np.where(u<1,required,0))
        q[...,2] += side*offset
        return q,normal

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
    thick,radius = fabric(item,step)
    if thick<=0:
        raise ValueError("thickness must be positive")
    sheet = Sheet(item,profile,radius)
    rough = sheet.at(65,241)[0]
    loop = np.concatenate([rough,rough[:,:1]],1) if sheet.closed else rough
    m = max(8,int(np.ceil(np.linalg.norm(np.diff(rough,axis=0),axis=2).sum(0).max()/step))+1)
    n = max(12,int(np.ceil(np.linalg.norm(np.diff(loop,axis=1),axis=2).sum(1).max()/step))+1)
    n = int(np.ceil(n*sheet.dense(np.linspace(0,180,361)).mean()))
    if m*n>4_000_000:
        raise ValueError(f"{item['id']}: step is too small for this cloth")
    q,valley,t,v = sheet.at(m,n)
    q,normal = sheet.drape(q,thick)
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
    # A thin dark line in the depth of each fold, with only a little shade around it.
    line = valley*np.exp(-((1-valley/np.maximum(valley.max(1,keepdims=True),1e-9))/.11)**2)
    shadow = None
    if radius is None:
        color *= (1-.1*valley-.2*line)[...,None]
    elif sheet.flutes:
        # The folds shade themselves by their shape. The caller blends toward the shadow color.
        ridges = sheet.flutes["count"] if sheet.ridges is None else len(sheet.ridges[0])
        shadow = covered(q,sheet.away(t,sheet.lo+v*(sheet.hi-sheet.lo)),n/ridges,item.get("shade_share"))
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
    # A drawing shows whole pleats, so the cloth without them tells which drawing a place faces.
    smooth = sheet.away(t,sheet.lo+v*(sheet.hi-sheet.lo)).reshape(-1,3)
    frame["facing"] = normals.copy(); frame["facing"][:count] = smooth; frame["facing"][count:2*count] = -smooth
    if shadow is not None:
        frame["shadow"] = np.zeros(len(points)); frame["shadow"][:count] = shadow.ravel()
    level = np.ones(len(points)); level[:count] = v.ravel(); level[count:2*count] = v.ravel()
    return points,np.vstack(cols),paint&(normals[:,2]>0),paint,frame,level
