"""Tapered flat strands: hair locks, fringe, straps, laces and fingers. Image x, y and forward depth."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from .texture_sampling import rgb

ENDS = ("round","point","flat")
SPREAD = .77  # radius (one standard deviation) of a splat, in sampling steps


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)


def spread(value, count, name):
    v = np.asarray(value,float)
    v = np.full(count,float(v)) if v.ndim==0 else v
    if v.shape!=(count,) or not np.isfinite(v).all() or (v<0).any() or v.max()<=0:
        raise ValueError(f"{name}: one number or one per path point, not negative")
    return v


def drape(s, z, normal):
    """Hair does not dip into a hollow: bridge it like a taut thread. Returns depths and directions."""
    top = []
    for i in range(len(s)):
        while len(top)>1 and (z[top[-1]]-z[top[-2]])*(s[i]-s[top[-2]])<=(z[i]-z[top[-2]])*(s[top[-1]]-s[top[-2]]):
            top.pop()
        top.append(i)
    return np.interp(s,s[top],z[top]),unit(np.stack([np.interp(s,s[top],normal[top,k]) for k in range(3)],1))


# Outward direction of each side, and whether its drawing shows x or depth across.
SIDES = {"front":(2,1),"back":(2,-1),"right":(0,1),"left":(0,-1)}


def surface_path(path, host, lift, side, thick=0., wide=0.):
    """Lay points drawn in one view on a profile. Returns dense 3D points and the outward direction.

    path: [x, y] for front and back, [depth, y] for right and left (image right and left of the front view).
    host: one profile, or several. Over several, the strand lies on whichever is outermost and bridges the hollows between them.
    A guide is the outside of the hair, so a strand lies inside it by its thickness.
    lift: one height over the surface, or one per path point.
    wide: width of the strand. On a guide it does not bend more tightly than that."""
    p = np.asarray(path,float)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<2 or not np.isfinite(p).all():
        raise ValueError("A strand on a host needs [x, y] path points")
    if side not in SIDES:
        raise ValueError("side must be front, back, right or left")
    axis,sign = SIDES[side]
    seg = np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    if (np.diff(seg)<1e-8).any():
        raise ValueError("Repeated strand point")
    s = np.unique(np.r_[seg,np.linspace(0,seg[-1],25)])
    hosts = list(host) if isinstance(host,(list,tuple)) else [host]
    several = len(hosts)>1 or getattr(hosts[0],"guide",False)
    lift = np.asarray(lift,float)
    if lift.shape not in ((),(len(p),)) or not np.isfinite(lift).all():
        raise ValueError("lift: one number or one per path point")
    lift = np.interp(s,seg,np.broadcast_to(lift,len(p)))[:,None]
    x,y = np.interp(s,seg,p[:,0]),np.interp(s,seg,p[:,1])
    if several and len(p)>2:
        # A lock is drawn as one curve through its points, without corners.
        x,y = PchipInterpolator(seg,p)(s).T
    guided = [getattr(h,"guide",False) for h in hosts]
    def beside(h, x, y):
        a,b = h.span(side,y)
        return (x<a)|(x>b)
    def stand(h, x, y):
        """A guide turns away from the viewer past 45 degrees. A lock seen there still belongs to this side."""
        a,b = h.span(side,y)
        half = (b-a)/2*np.sqrt(.5)
        return h.reach(side,np.clip(x,(a+b)/2-half,(a+b)/2+half),y)-thick
    def depth(x,y):
        if several:
            # A host counts only where it exists. Between hosts, the nearest one goes on.
            z = np.array([stand(h,x,y) if g else h.reach(side,x,y) for h,g in zip(hosts,guided)])
            off = np.array([np.maximum(np.maximum(h.lo-y,y-h.hi),0) for h in hosts])
            if any(guided):
                # Beside the face there is no face. Only the guide goes on there, also above and below its own ends.
                off = np.where([~g&beside(h,x,y) for h,g in zip(hosts,np.array(guided))],np.inf,off)
            return np.where(off<=off.min(0)+1e-9,z,-np.inf).max(0)
        return hosts[0].reach(side,x,y)
    d = .5
    def away(x,y):
        return unit(np.c_[-(depth(x+d,y)-depth(x-d,y))/(2*d),-(depth(x,y+d)-depth(x,y-d))/(2*d),np.ones(len(x))])
    def solid(u,y,z):
        """From the view (across, down, outward) to x, y and depth."""
        return np.c_[u,y,sign*z] if axis==2 else np.c_[sign*z,y,u]
    if several:
        # Lifting off a slope also moves sideways. Start beside the drawn point, so that the lock ends up on it.
        u,v = x,y
        for _ in range(8):
            n = away(u,v)
            u,v = (u+x-n[:,0]*lift[:,0])/2,(v+y-n[:,1]*lift[:,0])/2
        z,normal = drape(s,depth(u,v)+n[:,2]*lift[:,0],n)
        if any(guided) and wide>0:
            even = np.linspace(0,seg[-1],201)
            bend = wide/2/(even[1]-even[0])
            soft = gaussian_filter1d(np.interp(even,s,z),bend,mode="nearest")
            normal = unit(np.stack([np.interp(s,even,gaussian_filter1d(np.interp(even,s,k),bend,mode="nearest")) for k in normal.T],1))
            # Rounding a step must not push the lock into the head.
            floor = [h.reach(side,x,y)+thick/2-np.where((y<h.lo)|(y>h.hi)|beside(h,x,y),np.inf,0) for h,g in zip(hosts,guided) if not g]
            z = np.max([np.interp(s,even,soft)]+floor,axis=0)
        # On a steep step of the surface the strand runs along the normal. There it faces the viewer of the drawing.
        way = unit(np.gradient(np.c_[x,y,z],axis=0))
        flat = lambda v: v-(v*way).sum(1)[:,None]*way
        own,view = flat(normal),flat(np.tile([0.,0.,1.],(len(x),1)))
        steep = 1-np.linalg.norm(own,axis=1)
        normal = np.where((steep>.3)[:,None],unit(own*(1-steep)[:,None]+view*steep[:,None]),normal)
        return solid(x,y,z),solid(*normal.T),s/seg[-1],seg/seg[-1]
    normal = away(x,y)
    c = np.c_[x,y,depth(x,y)]+normal*lift
    return solid(*c.T),solid(*normal.T),s/seg[-1],seg/seg[-1]


def seen_twice(path, guide, below=(), thick=0.):
    """A lock measured in two views has its own depth. The guide only tells where its flat side faces.

    below: the head and what else the lock lies on. Two drawings never agree fully, and it must not sink in."""
    p = np.asarray(path,float)
    if len(p)<2 or not np.isfinite(p).all():
        raise ValueError("A strand needs at least two [x, y, depth] points")
    seg = np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    if (np.diff(seg)<1e-8).any():
        raise ValueError("Repeated strand point")
    s = np.unique(np.r_[seg,np.linspace(0,seg[-1],25)])
    c = PchipInterpolator(seg,p)(s) if len(p)>2 else p[0]+(p[1]-p[0])*(s/seg[-1])[:,None]
    given = c[:,2].copy()
    for h in below:
        a,b = h.span("front",c[:,1])
        over = (c[:,0]>a)&(c[:,0]<b)&(c[:,1]>=h.lo)&(c[:,1]<=h.hi)
        front = h.reach("front",c[:,0],c[:,1])+thick/2
        rear = -h.reach("back",c[:,0],c[:,1])-thick/2
        # Out of the head on the side where the lock is: before the ear to the front, behind it to the rear.
        c[:,2] = np.where(over&(c[:,2]>rear)&(c[:,2]<front),np.where(c[:,2]>(front+rear)/2,front,rear),c[:,2])
    if (c[:,2]!=given).any():
        c[:,2] = gaussian_filter1d(c[:,2],1.,mode="nearest")
    y = np.clip(c[:,1],guide.lo,guide.hi)
    facing = guide.outward(guide.angle(c[:,0],y,c[:,2]),y)
    # Only the direction around the head counts. Where the outside steps in or out, the lock does not tip over.
    way = unit(np.gradient(c,axis=0))
    facing = facing*[1,0,1]
    facing = unit(facing-(facing*way).sum(1)[:,None]*way)
    return c,facing,s/seg[-1],seg/seg[-1]


def around_path(spec, hosts, lift):
    """A band around a profile. y is one height, or [front, back] for a tilted band."""
    if not isinstance(spec,dict) or set(spec)-{"host","y","angles"} or spec.get("host") not in hosts:
        raise ValueError("around: host profile, y and optional angles")
    host = hosts[spec["host"]]
    a,b = spec.get("angles",[-180,180])
    if not 0<b-a<=360:
        raise ValueError("around angles: increasing degrees. 0 is the front and 90 is image right")
    y = np.asarray(spec["y"],float)
    if y.shape not in ((),(2,)) or not np.isfinite(y).all():
        raise ValueError("around y: one height or [front, back]")
    n = max(13,int((b-a)/360*(12*host.folds["count"] if host.folds else 72)))
    # The default band starts and ends at the back, where the joint is hidden.
    t = np.radians(np.linspace(a,b,n))
    h = y+0*t if y.ndim==0 else y[0]+(y[1]-y[0])*(1-np.cos(t))/2
    if (h<host.lo-.5).any() or (h>host.hi+.5).any():
        raise ValueError("around y lies outside the host")
    h = np.clip(h,host.lo,host.hi)
    normal = host.outward(t,h)
    c = host.place(t,h)+normal*lift
    s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
    return c,normal,s/s[-1],np.array([0.,1.])


def lock(spec, step, rng, hosts):
    """One strand. Returns points, normals, distance along, angle and local radius."""
    unknown = set(spec)-{"path","width","thickness","face","ends","grooves","groove_depth","edge","section","host","lift","side","around","outline","cup","line_width"}
    if unknown:
        raise ValueError(f"Unknown strand fields: {sorted(unknown)}")
    if "around" in spec:
        if "path" in spec or "host" in spec:
            raise ValueError("around replaces path and host")
        c,facing,t,knots = around_path(spec["around"],hosts,float(spec.get("lift",0)))
    elif spec.get("host") is not None:
        names = [spec["host"]] if isinstance(spec["host"],str) else list(spec["host"])
        if not names or any(n not in hosts for n in names):
            raise ValueError("A strand host must be a profile, a shell or a guide")
        guide = next((hosts[n] for n in names if getattr(hosts[n],"guide",False)),None)
        # Hair laid over several surfaces rests on them with its underside, unless the design lifts it.
        thick = float(np.max(spec.get("thickness",np.max(spec["width"])*.45)))
        rest = thick/2 if len(names)>1 or getattr(hosts[names[0]],"guide",False) else 0
        if guide is not None and np.ndim(spec["path"])==2 and np.shape(spec["path"])[1]==3:
            c,facing,t,knots = seen_twice(spec["path"],guide,[hosts[n] for n in names if not getattr(hosts[n],"guide",False)],thick)
        else:
            c,facing,t,knots = surface_path(spec["path"],[hosts[n] for n in names],spec.get("lift",rest),spec.get("side","front"),thick,float(np.max(spec["width"])))
    else:
        c = np.asarray(spec["path"],float)
        if c.ndim!=2 or c.shape[1]!=3 or len(c)<2 or not np.isfinite(c).all():
            raise ValueError("A strand needs at least two [x, y, depth] points")
        seg = np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
        if (np.diff(seg)<1e-8).any():
            raise ValueError("Repeated strand point")
        t = knots = seg/seg[-1]
        face = np.asarray(spec.get("face",[0,0,1]),float)
        if face.shape not in ((3,),c.shape) or not np.isfinite(face).all() or (np.linalg.norm(face,axis=-1)<1e-8).any():
            raise ValueError("face: one outward direction, or one per path point")
        facing = np.broadcast_to(face,c.shape)
    n = len(knots)
    outline = spec.get("outline")
    if outline is not None:
        # The shape of a leaf, petal or ear is drawn apart from its center line: [how far along 0..1, share of the width].
        outline = np.asarray(outline,float)
        if (outline.ndim!=2 or outline.shape[1]!=2 or len(outline)<3 or not np.isfinite(outline).all() or outline[0,0]!=0 or outline[-1,0]!=1
                or (np.diff(outline[:,0])<=0).any() or outline[:,1].min()<0 or outline[:,1].max()!=1):
            raise ValueError("outline: three or more [along, share] from 0 to 1 in order. The widest share is 1")
        if np.ndim(spec["width"]) or np.ndim(spec.get("thickness",0)):
            raise ValueError("With an outline, width and thickness are one number each: the largest")
    width = spread(spec["width"],n,"width")
    thick = spread(spec["thickness"],n,"thickness") if "thickness" in spec else width*.45
    ends = spec.get("ends",["round","round"])
    if not isinstance(ends,list) or len(ends)!=2 or set(ends)-set(ENDS):
        raise ValueError("ends: two of round, point, flat")
    # Dense evaluation, then rings spaced along the outer surface so blunt tips stay covered.
    u = np.linspace(0,1,801)
    line = PchipInterpolator(t,c,axis=0)(u) if len(c)>2 else c[0]+(c[1]-c[0])*u[:,None]
    out = np.stack([np.interp(u,t,facing[:,k]) for k in range(3)],1)
    curve = lambda v: PchipInterpolator(knots,v)(u) if n>2 else np.interp(u,knots,v)
    s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
    a,b = curve(width)/2,curve(thick)/2
    if outline is not None:
        # Measured along the length, not by path points.
        share = PchipInterpolator(outline[:,0],outline[:,1])(s/s[-1])
        a,b = a*share,b*np.sqrt(share)
    size = max(a.max(),b.max())
    for end,dist in zip(ends,(s,s[-1]-s)):
        if end=="flat":
            continue
        reach = min((1 if end=="round" else 3)*size,s[-1]*.48)
        k = np.clip(dist/reach,0,1)
        k = np.sqrt(1-(1-k)**2) if end=="round" else k**.8
        a,b = a*k,b*k
    # Splats as wide as elsewhere would end a fine tip in a blob, so they shrink to half of the local half width.
    fine = np.clip(a/(2*SPREAD),step/4,step)
    # Splats reach past the points they sit on. Move the sides in, so the visible width is the given one.
    a = np.maximum(a-SPREAD*fine,a/2)
    skin = np.r_[0,np.cumsum(np.hypot(np.diff(s),np.maximum(abs(np.diff(a)),abs(np.diff(b))))/((fine[1:]+fine[:-1])/2))]
    count = max(3,int(np.ceil(skin[-1]))+1)
    pick = np.interp(np.linspace(0,skin[-1],count),skin,np.arange(len(u)))
    at = lambda v: np.stack([np.interp(pick,np.arange(len(u)),k) for k in np.atleast_2d(v.T)],-1).squeeze()
    tangent = unit(np.gradient(line,axis=0))
    across = np.cross(tangent,out)
    if (np.linalg.norm(across,axis=1)<.05).any():
        raise ValueError("face points along the strand. Give a direction that leaves the surface")
    across = unit(across)
    up = np.cross(across,tangent)
    da,db = np.gradient(a,np.maximum(s,0)),np.gradient(b,s)
    pos,tan,wid,nor,a,b,da,db,s,fine = map(at,(line,tangent,across,up,a,b,da,db,s,fine))
    wid,nor,tan = unit(wid),unit(nor),unit(tan)
    grooves = spec.get("grooves",0)
    depth = float(spec.get("groove_depth",.18))
    if type(grooves)!=int or not 0<=grooves<=12 or not 0<=depth<=.5:
        raise ValueError("grooves: 0..12, groove_depth: 0..0.5")
    edge = float(spec.get("edge",0))
    if not 0<=edge<=1:
        raise ValueError("edge: 0..1, how dark the line along both sides of a strand is")
    line_width = spec.get("line_width")
    if line_width is not None and not float(line_width)>0:
        raise ValueError("line_width: width of the drawn line along each side, in design units")
    section = spec.get("section","round")
    if section not in ("round","ridge"):
        raise ValueError("section: round, or ridge for a flat lock with a crest along its middle")
    if "around" in spec and "section" not in spec:
        # A band is as thick at its edges as in its middle, or the body comes through there.
        section = "band"
    cup = float(spec.get("cup",0))
    if not -1<=cup<=1:
        raise ValueError("cup: -1..1, how far both sides rise toward face as a share of the half width")
    dense = np.linspace(0,2*np.pi,181)
    pts,nrm,along,angle,radius,crease,pitch,mass,lines,side,half = [],[],[],[],[],[],[],[],[],[],[]

    def across_at(co, si, i):
        """Height of the section over its flat middle, and its outward direction, both for a unit of half width."""
        if section=="round":
            return b[i]*si,np.stack([co*max(b[i],1e-6),si*max(a[i],1e-6)],1)
        if section=="band":
            # A flat band keeps full thickness to its edges; a cord narrower than it is thick stays round.
            p = 2.+2.*np.clip(a[i]/max(b[i],1e-6)-1.,0.,1.)
            high = (1-abs(co)**p)**(1/p)
            return b[i]*np.sign(si)*high,np.stack([np.sign(co)*abs(co)**(p-1)*max(b[i],1e-6),np.sign(si)*high**(p-1)*max(a[i],1e-6)],1)
        # The crest is slightly rounded, so that light does not jump there.
        soft = np.sqrt(co**2+.03)
        top = np.sqrt(1.03)
        return b[i]*np.sign(si)*(top-soft)/(top-.03**.5),np.stack([co/soft/(top-.03**.5)*max(b[i],1e-6),np.sign(si)*max(a[i],1e-6)],1)

    for i in range(count):
        ring = np.r_[0,np.cumsum(np.hypot(np.diff(a[i]*np.cos(dense)),np.diff(b[i]*np.sin(dense))))]
        m = max(4,int(np.ceil(ring[-1]/fine[i])))
        if edge:
            # Every ring gets a splat exactly on both edges, or the dark line breaks into dots.
            m += m%2
        shift = 0 if edge else rng.random()
        th = np.interp((np.arange(m)+shift)/m*ring[-1],ring,dense)
        co,si = np.cos(th),np.sin(th)
        # Dark lines can be narrower than a splat. Average them over its share of the ring, or they break into dots.
        part = np.interp(((np.arange(m)+shift)[:,None]+np.linspace(-.5,.5,7))/m*ring[-1]%ring[-1],ring,dense) if m>4 else th[:,None]
        co_,si_ = np.cos(part),np.sin(part)
        cut = .5-.5*np.cos(grooves*np.pi*(co_+1)) if grooves else np.ones(co_.shape)
        # Grooves run lengthwise and fade out at the edges, where the strand is thin.
        cut = (1-(1-cut)*abs(si_) if grooves else cut).mean(1)
        # A drawn line is equally wide on wide and narrow locks. On a tip it leaves the middle free.
        rim = .18 if line_width is None else min(float(line_width)/max(a[i],1e-6),.5)
        line_at = ((abs(co_)-1+rim)/(rim*.13/.18)).clip(0,1)
        line_at = (line_at**2*(3-2*line_at)).mean(1)
        high,way = across_at(co,si,i)
        off = np.outer(a[i]*co,wid[i])+np.outer(high*(1-depth*(1-cut))+cup*a[i]*co**2,nor[i])
        way = np.stack([way[:,0]-2*cup*co*way[:,1],way[:,1]],1)
        g = np.outer(way[:,0],wid[i])+np.outer(way[:,1],nor[i])
        slope = da[i]*co**2+db[i]*si**2
        pts.append(pos[i]+off)
        nrm.append(unit(unit(g)-slope[:,None]*tan[i]))
        along.append(np.full(m,s[i])); angle.append(th); radius.append(np.full(m,ring[-1]/(2*np.pi))); crease.append(cut-1.7*edge*line_at); pitch.append(np.full(m,fine[i])); mass.append(np.tile(nor[i],(m,1))); lines.append(edge*line_at); side.append(a[i]*co); half.append(np.full(m,a[i]))
    for end,i,sign in ((ends[0],0,-1),(ends[1],-1,1)):
        if end=="flat" and min(a[i],b[i])>0:
            x,y = np.meshgrid(np.arange(-a[i],a[i]+step,step*.8),np.arange(-b[i],b[i]+step,step*.8))
            keep = (x/a[i])**2+(y/b[i])**2<=1
            m = int(keep.sum())
            pts.append(pos[i]+np.outer(x[keep],wid[i])+np.outer(y[keep],nor[i]))
            nrm.append(np.tile(sign*tan[i],(m,1)))
            along.append(np.full(m,s[i])); angle.append(np.arctan2(y[keep],x[keep]))
            radius.append(np.full(m,(a[i]+b[i])/2)); crease.append(np.ones(m)); pitch.append(np.full(m,step)); mass.append(np.tile(nor[i],(m,1))); lines.append(np.zeros(m)); side.append(x[keep]); half.append(np.full(m,a[i]))
    return [np.concatenate(v) for v in (pts,nrm,along,angle,radius,crease,pitch,mass,lines,side,half)]


def as_mass(frame, share):
    """Directions for light when many locks are painted as one surface: they follow the surface below, not each lock.

    share: 0 lights every lock as a round form, 1 lights them all as one. Undersides keep their own direction."""
    share = float(share)
    if not 0<=share<=1:
        raise ValueError("mass: 0..1, how far the locks are lit as one surface")
    way = frame["mass"]
    outer = ((np.sum(frame["normal"]*way,1)+.2)/.4).clip(0,1)*share
    return unit(frame["normal"]*(1-outer[:,None])+way*outer[:,None])


def shine(spec, q, c, frame):
    """The band of light that a drawing puts around the hair. Every lock carries its own piece with jagged ends.

    y: [top, bottom] of the band at the front, tooth: width of one tooth, both measured in the drawing.
    drop: how much lower the band lies at the sides of the head. depth: share of the band that the teeth cut away."""
    if not isinstance(spec,dict) or set(spec)-{"y","tooth","color","depth","drop"} or not {"y","tooth","color"}<=set(spec):
        raise ValueError("shine: y [top, bottom], tooth, color and optional depth and drop")
    y0,y1 = map(float,spec["y"])
    tooth,depth,drop = float(spec["tooth"]),float(spec.get("depth",.6)),float(spec.get("drop",0))
    if not y1>y0 or not tooth>0 or not 0<=depth<=1 or not np.isfinite(drop):
        raise ValueError("shine: y from top to bottom, tooth above 0, depth 0..1")
    way = frame["mass"]
    flat = np.maximum(np.hypot(way[:,0],way[:,2]),1e-6)
    high = (q[:,1]-y0-drop*(1-(way[:,2]/flat).clip(0,1)))/(y1-y0)
    # Neighboring locks start their teeth at different places, always the same ones for the same design.
    u = frame["across"]/tooth+frame["lock"]*.618
    k = np.floor(u).astype(int)
    peak = 1-abs(2*(u-k)-1)
    # The piece on a lock is widest along its middle and closes toward both sides, so the band breaks at every lock.
    room = np.sqrt(np.maximum(1-(frame["across"]/np.maximum(frame["half"],1e-6))**2,0))
    def reach(seed):
        # Teeth differ in length, or the band looks like a saw.
        return .5*room*(1-depth*(1-peak*(.35+.65*np.sin((k+frame["lock"]*3)*seed+1)**2)))
    shift = .5+.12*np.sin(frame["lock"]*2.4)
    hit = (np.sum(frame["normal"]*way,1)>0)&(high>shift-reach(2.4))&(high<shift+reach(1.7))
    c[hit] = np.asarray(rgb(spec["color"]),float)
    return c


def strands(item, step, rng, hosts):
    """Several locks in one part share a color, a bone and a layer."""
    keys = ("width","thickness","face","ends","grooves","groove_depth","edge","section","host","lift","side","outline","cup","line_width")
    common = {k:item[k] for k in keys if k in item}
    from .repeat import mark
    given = [k for k in ("path","locks","around","ring","frame","dot") if k in item]
    if len(given)!=1:
        raise ValueError("strand: give one of path, locks, around, ring, frame or dot")
    specs = item["locks"] if "locks" in item else [{given[0]:item[given[0]]}]
    if not specs:
        raise ValueError("strand: empty locks")
    parts = [lock(mark({**common,**spec}),step,rng,hosts) for spec in specs]
    q,n,along,angle,radius,crease,pitch,mass,line,side,half = [np.concatenate(v) for v in zip(*parts)]
    typical = float(np.percentile(radius,75))
    frame = dict(mass=mass,line=line,across=side,half=half,pitch=pitch,along=along,angle=angle,radius=radius,normal=n,active=np.ones(len(q),bool),
                 lock=np.repeat(np.arange(len(parts)),[len(v[0]) for v in parts]),
                 radius_at=lambda v: np.full(np.shape(v),typical))
    return q,crease,frame


def stitches(item, hosts):
    """Repeat a small cross, dash or bar along a path or around a profile: embroidery, laces, seams."""
    count,mark = item.get("count",1),item.get("mark","x")
    size = item["size"]
    size = np.asarray([size,size] if np.ndim(size)==0 else size,float)
    if type(count)!=int or not 1<=count<=400 or mark not in ("x","dash","bar") or size.shape!=(2,) or not size.min()>0:
        raise ValueError("stitches: count 1..400, mark x/dash/bar, size [along, across]")
    lift,thick = float(item.get("lift",0)),float(item.get("thickness",item["width"]*.7))
    host = None
    if "around" in item:
        c,n,t,_ = around_path(item["around"],hosts,0)
        host = hosts[item["around"]["host"]]
    elif "host" in item:
        if item["host"] not in hosts:
            raise ValueError("A stitch host must be a profile or shell")
        c,n,t,_ = surface_path(item["path"],hosts[item["host"]],0,item.get("side","front"))
        host = hosts[item["host"]]
    else:
        c = np.asarray(item["path"],float)
        if c.ndim!=2 or c.shape[1]!=3 or len(c)<2:
            raise ValueError("stitches need [x, y, depth] points, a host or around")
        seg = np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
        n = np.broadcast_to(np.asarray(item.get("face",[0,0,1]),float),c.shape)
        t = seg/seg[-1]
    where = (np.arange(count)+.5)/count
    mid = lambda v,u: np.stack([np.interp(u,t,v[:,k]) for k in range(3)],-1)
    p,normal = mid(c,where),unit(mid(n,where))
    ahead = mid(c,np.minimum(where+.01,1))-mid(c,np.maximum(where-.01,0))
    ahead = unit(ahead-np.sum(ahead*normal,1)[:,None]*normal)
    across = np.cross(normal,ahead)
    lines = dict(x=[((-1,-1),(1,1)),((-1,1),(1,-1))],dash=[((-1,0),(1,0))],bar=[((0,-1),(0,1))])[mark]
    locks = []
    for o,f,a,b in zip(p,normal,ahead,across):
        for order,(e0,e1) in enumerate(lines):
            u = np.linspace(0,1,5)[:,None]
            e = (1-u)*np.array(e0)+u*np.array(e1)
            q = o+e[:,:1]*size[0]/2*a+e[:,1:]*size[1]/2*b
            face = np.tile(f,(5,1))
            if host is not None:
                # Drop every point back onto the surface so long threads follow its curve.
                y = np.clip(q[:,1],host.lo,host.hi)
                turn = host.angle(q[:,0],y,q[:,2])
                q,face = host.place(turn,y),host.outward(turn,y)
            # The second thread crosses over the first.
            over = lift+(thick*.75*np.sin(np.pi*u) if order else 0)
            locks.append(dict(path=(q+face*over).tolist(),face=face.tolist(),width=float(item["width"]),
                              thickness=thick,ends=item.get("ends",["round","round"])))
    return locks


# Finger roots across the palm, relative length and width. Index first.
FINGERS = [(-.36,.92,.23),(-.12,1.,.24),(.12,.94,.23),(.35,.76,.20)]


def hand(item):
    """Palm, four fingers and a thumb as strands. Sizes follow the measured hand length and width."""
    wrist = np.asarray(item["wrist"],float)
    ahead = np.asarray(item["direction"],float)
    back = np.asarray(item["up"],float)
    thumb = np.asarray(item["thumb"],float)
    length,width = float(item["length"]),float(item["width"])
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (wrist,ahead,back,thumb)) or min(length,width)<=0:
        raise ValueError("hand: wrist, direction, up and thumb are xyz; length and width positive")
    ahead = unit(ahead)
    back = unit(back-(back@ahead)*ahead)
    side = thumb-(thumb@ahead)*ahead-(thumb@back)*back
    if np.linalg.norm(back)<.5 or np.linalg.norm(side)<.05*np.linalg.norm(thumb):
        raise ValueError("hand: direction, up (back of the hand) and thumb must point different ways")
    side = -unit(side)     # away from the thumb
    curl = spread(item.get("curl",.15),5,"curl") if np.any(item.get("curl",.15)) else np.zeros(5)
    if curl.max()>1:
        raise ValueError("curl: 0 straight to 1 fist, one number or index, middle, ring, little, thumb")
    fan = float(item.get("spread",.12))
    palm = length*.5
    thick = float(item.get("thickness",width*.42))
    locks = [dict(path=[(wrist+ahead*palm*t).tolist() for t in (0,.45,1.04)],width=[width*.72,width*.98,width*.94],
                  thickness=[thick*.9,thick,thick*.72],face=back.tolist(),ends=["flat","round"])]
    def digit(root,heading,size,fat,bend,axis):
        # Three bones of decreasing length. Each joint turns toward the palm.
        p,d,points = root,heading,[root-heading*fat*.35]
        points.append(root)
        faces = [axis,axis]
        for part,turn in ((.45,75),(.31,95),(.24,60)):
            angle = np.radians(turn*bend)
            d,axis = d*np.cos(angle)-axis*np.sin(angle),axis*np.cos(angle)+d*np.sin(angle)
            p = p+d*size*part
            points.append(p)
            faces.append(axis)
        return dict(path=np.array(points).tolist(),width=(fat*np.array([.95,1,1,.95,.86])).tolist(),
                    thickness=(fat*np.array([.85,.92,.92,.86,.75])).tolist(),face=np.array(faces).tolist(),ends=["round","round"])
    for (across,reach,fat),bend in zip(FINGERS,curl[:4]):
        locks.append(digit(wrist+ahead*palm*.96+side*width*across,unit(ahead+side*across*fan*4),
                           length*.5*reach,width*fat*1.08,bend,back))
    heading = unit(ahead*.75-side*.75-back*.15)
    locks.append(digit(wrist+ahead*palm*.3-side*width*.36,heading,length*.42,width*.27,curl[4]*.5,back))
    return locks
