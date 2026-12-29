"""Turn placed parts into splats. Every shape is first a volume, so it has no gaps, and its surface is read off after.

Coordinates are sheet pixels: X to the viewer's right from the middle of the front view, Y down the sheet,
Z toward the viewer. All views share Y, so a row of one view is the same height in every other.

- layered: one oval per row. Its sides come from the front and back view, its front and back from the side view.
           It always holds the parts inside it with some air, and each view cuts away what it shows to be open.
- inflate: an outline of one view, as thick everywhere as it is wide there.
- brim:    a sheet between the foot of a hat and its outer edge, a closed curve in the front view.
"""
import numpy as np
from scipy import ndimage as nd

VIEWS = ("front","side","back")


class Sheet:
    """The drawing with an owner for every pixel and the axes that place its views in space."""
    def __init__(self, image, owner, names, axes, hides, alien=None):
        self.alien,self.skin = alien or {},[]
        self.image,self.owner,self.names = {v:np.asarray(q,float) for v,q in image.items()},owner,list(names)
        self.axes,self.hides = axes,hides  # hides[a,b]: part a is drawn over part b
        self.id = {n:i+1 for i,n in enumerate(self.names)}
        self.facing = axes["side"]["facing"] if "side" in axes else -1
        self.fields,self.inks,self.hems,self.spread,self.slack = {},{},{},None,2.
        # Signed distance to the outline of the whole figure. Nothing at all can lie on the background.
        self.solid = {v:nd.distance_transform_edt(np.pad(o>0,1))[1:-1,1:-1]-nd.distance_transform_edt(np.pad(o==0,1,constant_values=True))[1:-1,1:-1] for v,o in owner.items()}

    def views(self): return [v for v in VIEWS if v in self.owner]

    def place(self, view, p):
        """Column and row of points in a view, in pixel edges."""
        o = self.axes[view]["origin"]
        x = p[...,0]+o if view=="front" else o-p[...,0] if view=="back" else o+self.facing*p[...,2]
        return x,p[...,1]

    def across(self, view, col):
        """The coordinate a column of a view stands for: X in front and back, Z at the side."""
        o = self.axes[view]["origin"]
        return col-o if view=="front" else o-col if view=="back" else self.facing*(col-o)

    def pixels(self, view, name):
        """Centres of the pixels a part owns, as (X or Z, Y)."""
        y,x = np.nonzero(self.owner[view]==self.id[name])
        return np.c_[self.across(view,x+.5),y+.5]

    def seen(self, view, name): return view in self.owner and (self.owner[view]==self.id[name]).any()

    def allowed(self, view, name, inner=()):
        """Pixels where the part may lie: its own, and those of parts drawn over it. Everything else proves a gap."""
        own = self.id[name]-1
        ok = np.array([False]+[n==name or (self.hides[i,own] and n not in inner) for i,n in enumerate(self.names)])
        return ok[self.owner[view]]

    def stray(self):
        """How far front and back usually disagree about the same edge, in pixels, over all parts that both show."""
        if self.spread is None:
            d = []
            for n in self.names:
                if "back" not in self.owner or not self.seen("front",n) or not self.seen("back",n): continue
                ys = range(self.owner["front"].shape[0]); q = np.concatenate([abs(edge(self,("front",),n,ys,k)-edge(self,("back",),n,ys,k)) for k in (0,1)])
                if np.isfinite(q).sum()>5: d.append(np.nanmedian(q))
            self.spread = float(np.median(d)) if d else 0.
        return self.spread

    def field(self, view, name, inner=()):
        """Signed distance in pixels to where the part may lie, positive inside."""
        key = view,name,tuple(sorted(inner))
        if key not in self.fields:
            ok = self.allowed(view,name,inner)
            y,x = np.nonzero(self.owner[view]==self.id[name])
            d = nd.distance_transform_edt(np.pad(ok,1))[1:-1,1:-1]-nd.distance_transform_edt(~np.pad(ok,1))[1:-1,1:-1]
            self.fields[key] = np.where(d>0,d-.5,d+.5)
        return self.fields[key]

    def look(self, table, view, p, order=1):
        x,y = self.place(view,p)
        return nd.map_coordinates(table,[y-.5,x-.5],order=order,mode="nearest")

    def ink(self, view, name, line):
        """The part's own colors in one view, continued over what hides it. The dark line around it belongs to the
        drawing and not to the surface, so the colors next to an edge come from just inside of it."""
        key = view,name
        if key not in self.inks:
            own = self.owner[view]==self.id[name]
            if not own.any(): self.inks[key] = None; return None
            y,x = np.nonzero(own); pad = 4
            box = slice(max(0,y.min()-pad),y.max()+pad+1),slice(max(0,x.min()-pad),x.max()+pad+1)
            m = own[box]; deep = nd.distance_transform_edt(np.pad(m,1))[1:-1,1:-1]
            # Against another part the drawn line may lie on either side of the border, so more of it is left out there.
            over = np.r_[False,self.hides[:,self.id[name]-1]][self.owner[view][box]]
            if name not in self.skin: over = over|np.isin(self.owner[view][box],[self.id[n] for n in self.skin]) # Skin shines through at the tips of hair.
            if view in self.alien: over = over|(self.alien[view][box]&m)
            cover = nd.distance_transform_edt(np.pad(~over,1,constant_values=True))[1:-1,1:-1]
            core = (deep>line+1)&(cover>2*(line+1)+1)
            if core.sum()<.2*m.sum(): core = deep>=min(line,np.quantile(deep[m],.6))
            pic = self.image[view][box]
            _,(j,i) = nd.distance_transform_edt(~core,return_indices=True)
            full = pic[j,i]
            # Copied colors run in streaks away from the edge. They are smoothed the further they are carried.
            far = nd.distance_transform_edt(~core)
            soft = np.stack([nd.gaussian_filter(np.where(core,pic[...,c],0),6)/np.maximum(nd.gaussian_filter(core.astype(float),6),1e-6) for c in range(3)],-1)
            typical = np.median(pic[core],axis=0)
            reach = nd.gaussian_filter(core.astype(float),6)
            soft = np.where(reach[...,None]>1e-3,soft,typical)
            if name in self.skin: soft = np.broadcast_to(typical,soft.shape) # What is drawn on skin, such as an eye, ends where it ends.
            k = np.clip((far-1)/3,0,1)[...,None]
            k2 = np.clip((far-6)/12,0,1)[...,None] # Far from what is drawn only the usual color is left.
            full = (full*(1-k)+soft*k)*(1-k2)+typical*k2
            self.inks[key] = (box,full,own)
        return self.inks[key]


def unit(v): return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


class Volume:
    """How full space is, on a grid of cells h pixels wide. The surface lies where it is one half."""
    def __init__(self, low, high, h):
        self.low,self.h = np.asarray(low,float),float(h)
        n = np.ceil((np.asarray(high,float)-self.low)/h).astype(int)+1
        self.v = np.zeros((n[1],n[2],n[0]),np.float32) # Y, Z, X

    def line(self, k): return self.low[k]+self.h*np.arange(self.v.shape[(2,0,1)[k]])

    def at(self, p):
        q = (np.asarray(p,float)-self.low)/self.h
        return nd.map_coordinates(self.v,[q[...,1],q[...,2],q[...,0]],order=1,mode="constant")

    def fill(self, inside):
        """Add a shape given by its signed distance in pixels, positive inside."""
        np.maximum(self.v,np.clip(.5+inside/(2*self.h),0,1),out=self.v)

    def add(self, other, grow):
        """Hold another volume with this much air around it."""
        i = [np.clip(np.floor((other.low[k]-grow-2*self.h-self.low[k])/self.h),0,None).astype(int) for k in range(3)]
        far = [other.low[k]+other.h*(other.v.shape[(2,0,1)[k]]-1)+grow+2*self.h for k in range(3)]
        j = [int(min(np.ceil((far[k]-self.low[k])/self.h)+1,self.v.shape[(2,0,1)[k]])) for k in range(3)]
        if min(b-a for a,b in zip(i,j))<=1: return
        y,z,x = np.meshgrid(*(self.line(k)[i[k]:j[k]] for k in (1,2,0)),indexing="ij")
        q = [(y-other.low[1])/other.h,(z-other.low[2])/other.h,(x-other.low[0])/other.h]
        full = nd.map_coordinates(other.v,q,order=1,mode="constant")
        away = (nd.distance_transform_edt(full<.5)-.5)*self.h # To the border of a cell, not to its middle.
        box = np.s_[i[1]:j[1],i[2]:j[2],i[0]:j[0]]
        np.maximum(self.v[box],np.clip(.5+(grow-away)/(2*self.h),0,1),out=self.v[box])

    def surface(self, step, soft=1., where=None):
        """Points where the volume passes one half, with outward normals. where(points) tells the stretch of the
        surface that belongs to the part, such as that between its two ends. Points are laid there only."""
        v = nd.gaussian_filter(np.pad(self.v,3),soft) if soft else np.pad(self.v,3)
        out = []
        for k in range(3):
            a = np.moveaxis(v,k,0); lo,hi = a[:-1],a[1:]
            i = np.nonzero((lo>=.5)!=(hi>=.5))
            t = (.5-lo[i])/(hi[i]-lo[i])
            q = list(i); q[0] = q[0]+t; q.insert(k,q.pop(0))
            out.append(np.stack(q,-1))
        q = np.vstack(out)
        if where is not None: q = q[where((q[:,[2,0,1]]-3)*self.h+self.low)]
        if not len(q): raise ValueError("a part came out empty")
        slope = [np.gradient(v,axis=k) for k in range(3)]
        look = lambda q: np.stack([nd.map_coordinates(g,q.T,order=1) for g in slope],-1)
        n = look(q); m = int(np.ceil(1.5*self.h/step))
        if m>1:
            # A coarse grid crosses the surface too seldom. More points are laid beside each and moved onto the surface.
            e = unit(n); a = unit(np.cross(e,np.eye(3)[abs(e).argmin(1)])); c = np.cross(e,a); d = (np.arange(m)+.5)/m-.5
            q = (q[:,None]+(d.repeat(m)[None,:,None]*a[:,None]+np.tile(d,m)[None,:,None]*c[:,None])).reshape(-1,3)
            for _ in range(2):
                n = look(q); q = q-n*((nd.map_coordinates(v,q.T,order=1)-.5)/np.maximum((n*n).sum(1),1e-3))[:,None].clip(-1,1)
            n = look(q); ok = abs(nd.map_coordinates(v,q.T,order=1)-.5)<.1; q,n = q[ok],n[ok]
        q = (q-3)*self.h
        p = np.stack([q[:,2],q[:,0],q[:,1]],-1)+self.low; n = -unit(np.stack([n[:,2],n[:,0],n[:,1]],-1))
        return thin(p,n,step)


def thin(p, n, step):
    """One point per cell of the surface, at the middle of those that fell into it."""
    key = np.floor(p/step).astype(np.int64)
    # Two sides of a thin sheet stay apart.
    side = (n*[1,1.01,1.02]).sum(1)>0
    key -= key.min(0); size = key.max(0)+1
    key = ((key[:,0]*size[1]+key[:,1])*size[2]+key[:,2])*2+side # One number per cell is much faster to sort than a row.
    _,i,c = np.unique(key,return_inverse=True,return_counts=True); i = i.ravel()
    mean = lambda q: np.stack([np.bincount(i,q[:,k]) for k in range(3)],-1)/c[:,None]
    return mean(p),unit(mean(n))


def fill_gaps(t, value, known, ends=(None,None)):
    """Known values joined smoothly. Past the last known one the curve runs to the given end, or stays level."""
    x,y = list(t[known]),list(value[known])
    if not x: return None
    if ends[0] is not None and x[0]>t[0]: x.insert(0,t[0]); y.insert(0,ends[0])
    if ends[1] is not None and x[-1]<t[-1]: x.append(t[-1]); y.append(ends[1])
    if len(x)<3: return np.interp(t,x,y)
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(x,y)(np.clip(t,x[0],x[-1]))


def smooth(x, k): return nd.gaussian_filter1d(nd.median_filter(x,4*int(k)+1,mode="nearest"),k,mode="nearest")


def runs(sheet, view, name, y):
    """Pieces of a row that background separates, in space, with whether each end is a real edge."""
    o = sheet.owner[view]
    if not 0<=y<o.shape[0]: return []
    # Several names are read as one thing, such as a hat with the band around it.
    ids = [sheet.id[n] for n in ([name] if isinstance(name,str) else name)]
    row = o[y]; own = np.flatnonzero(np.isin(row,ids))
    if not len(own): return []
    over = np.r_[False,sheet.hides[:,np.array(ids)-1].all(1)]; over[ids] = False
    out = []
    # A piece one pixel wide is a crumb of the border, not a shape.
    for q in np.split(own,np.flatnonzero(np.diff(own)>1)+1):
        if out and not (row[out[-1][1]:q[0]]==0).any(): out[-1][1] = q[-1]+1
        else: out.append([q[0],q[-1]+1])
    done = []
    for a,b in out:
        if b-a<2: continue
        seen = [not (0<=x<len(row)) or not over[row[x]] for x in (a-1,b)]
        c = sheet.across(view,np.array([a,b],float))
        done.append((c[0],c[1],*seen) if c[0]<c[1] else (c[1],c[0],*seen[::-1]))
    return sorted(done)


def edge(sheet, views, name, ys, k, least=False):
    """One end of the part in every row, from the first of the views that really shows it.
    least: also how far the part is seen to reach at any rate, where something may hide the rest."""
    value,seen = np.full(len(ys),np.nan),np.full(len(ys),np.nan)
    for v in views:
        if v not in sheet.owner: continue
        for i,y in enumerate(ys):
            if np.isfinite(value[i]) and not least: continue
            r = runs(sheet,v,name,int(y))
            if not r: continue
            e = r[0] if k==0 else r[-1]
            if e[2+k] and np.isnan(value[i]): value[i] = e[k]
            seen[i] = e[k] if np.isnan(seen[i]) else (min if k==0 else max)(seen[i],e[k])
    return (value,seen) if least else value


def oval(volume, ys, x0, x1, z0, z1, power=2.):
    """Fill one oval per row."""
    X,Z = volume.line(0),volume.line(2)
    for i,y in enumerate(volume.line(1)):
        if y<ys[0] or y>ys[-1]: continue
        a,b,c,d = (float(np.interp(y,ys,q)) for q in (x0,x1,z0,z1))
        if b-a<.5 or d-c<.5: continue
        w,h = (b-a)/2,(d-c)/2
        r = (abs((X-(a+b)/2)/w)**power+abs((Z[:,None]-(c+d)/2)/h)**power)**(1/power)
        volume.v[i] = np.maximum(volume.v[i],np.clip(.5+(1-r)*min(w,h)/(2*volume.h),0,1))


def radius(mask):
    """The radius of the largest disc inside the outline that covers each pixel, and the distance to the edge."""
    d = nd.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
    top = np.argwhere((d>=nd.maximum_filter(d,3)-1e-6)&mask)
    out = np.zeros(mask.shape)
    for y,x in top:
        r = d[y,x]; k = int(np.ceil(r))
        a,b,c,e = max(0,y-k),min(mask.shape[0],y+k+1),max(0,x-k),min(mask.shape[1],x+k+1)
        yy,xx = np.ogrid[a:b,c:e]
        m = (yy-y)**2+(xx-x)**2<r*r+1
        q = out[a:b,c:e]; q[m] = np.maximum(q[m],r)
    return np.where(mask,np.maximum(nd.gaussian_filter(out,1.5),d),0),d


def swell(mask):
    """Half the depth of a round body behind an outline. A strip becomes a tube, a disc a slightly flat ball,
    and the depth changes smoothly wherever the width does. This is the height of a skin blown up inside the outline."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    out = np.zeros(mask.shape); lab,n = nd.label(mask)
    ids = -np.ones(mask.shape,int); ids[mask] = np.arange(mask.sum()); m = int(mask.sum())
    big = np.pad(ids,1,constant_values=-1); own = big[1:-1,1:-1][mask]
    a,b = [own],[own]; v = [np.full(m,4.)]
    for q in (big[:-2,1:-1],big[2:,1:-1],big[1:-1,:-2],big[1:-1,2:]):
        q = q[mask]; k = q>=0; a.append(own[k]); b.append(q[k]); v.append(np.full(k.sum(),-1.))
    A = coo_matrix((np.concatenate(v),(np.concatenate(a),np.concatenate(b))),shape=(m,m)).tocsc()
    out[mask] = np.sqrt(np.clip(spsolve(A,np.full(m,2.)),0,None))
    return out


def inflate(sheet, view, mask, middle, step, thick=None, flat=1., fine=2):
    """A round body behind an outline. middle is the depth of its centre at every pixel, thick a limit on its half depth."""
    y,x = np.nonzero(mask); pad = 3
    box = np.s_[max(0,y.min()-pad):y.max()+pad+1,max(0,x.min()-pad):x.max()+pad+1]
    m = nd.zoom(np.pad(mask[box],0).astype(float),fine,order=1,mode="grid-constant",grid_mode=True)
    m = nd.gaussian_filter(m,fine*.6)>.5
    if not m.any(): raise ValueError("a part is too small to shape")
    half = swell(m)/fine*flat
    if thick is not None: half = thick*np.tanh(half/thick)
    rows,cols = np.indices(m.shape)
    px,py = box[1].start+(cols+.5)/fine,box[0].start+(rows+.5)/fine
    c = np.full(m.shape,float(middle)) if np.isscalar(middle) else nd.map_coordinates(middle,[py-.5,px-.5],order=1,mode="nearest")
    across = sheet.across(view,px)
    out = []
    dy,dx = (np.gradient(half,1/fine,axis=k) for k in (0,1))
    my,mx = (np.gradient(c,1/fine,axis=k) for k in (0,1))
    way = 1 if view=="front" else -1 if view=="back" else sheet.facing
    for s in (1,-1):
        n = np.stack([-(s*dx+mx)*s*way,-(s*dy+my)*s,np.full(half.shape,float(s))],-1)[m]
        depth = (c+s*half)[m]
        p = np.stack([across[m],py[m],depth],-1)
        if view=="side": p,n = p[:,[2,1,0]],n[:,[2,1,0]]
        out.append(thin(p,unit(n),step))
    return np.vstack([q for q,_ in out]),np.vstack([q for _,q in out])


def paint(sheet, name, p, n, line, only=None, side=None):
    """Colors from every view that shows the part, the one looking straight at a point first."""
    near = -sheet.facing
    total = np.zeros((len(p),3)); weight = np.zeros(len(p))
    for view in sheet.views():
        if only and view not in only: continue
        got = sheet.ink(view,side if view=="side" and side else name,line)
        if got is None: continue
        box,full,own = got
        face = n[:,2] if view=="front" else -n[:,2] if view=="back" else abs(n[:,0])
        x,y = sheet.place(view,p)
        if name in sheet.hems: y = sheet.hems[name](view,x,y)
        at = [np.clip(y-.5-box[0].start,0,full.shape[0]-1),np.clip(x-.5-box[1].start,0,full.shape[1]-1)]
        color = np.stack([nd.map_coordinates(full[...,k],at,order=1) for k in range(3)],-1)
        shown = nd.map_coordinates(own.astype(float),[y-.5,x-.5],order=1,mode="constant")
        w = np.clip(face,1e-3,1)**6*(.05+shown)
        if view=="side": w = w*np.where(p[:,0]*near>=0,1.,.7)
        total += w[:,None]*color; weight += w
    if not weight.any(): raise ValueError(f"{name}: no view shows its color")
    return total/weight[:,None]


def depth_map(points, shape, sheet, view, sign):
    """The outermost point of a surface at every pixel of a view. sign 1 is the side toward the viewer."""
    x,y = sheet.place(view,points); k = 0 if view=="side" else 2
    out = np.full(shape,-np.inf)
    c,r = np.floor(x).astype(int),np.floor(y).astype(int)
    ok = (c>=0)&(r>=0)&(c<shape[1])&(r<shape[0])
    np.maximum.at(out,(r[ok],c[ok]),sign*points[ok,k])
    return nd.grey_dilation(out,size=(3,3))
