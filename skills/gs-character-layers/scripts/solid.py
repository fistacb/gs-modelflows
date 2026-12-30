"""The drawing as a table of pixels with an owner each, and shapes as volumes on a grid. No splat is laid here.

Coordinates are sheet pixels: X to the viewer's right from the middle of the front view, Y down the sheet,
Z toward the viewer. All views share Y, so a row of one view is the same height in every other.
"""
import numpy as np
from scipy import ndimage as nd

VIEWS = ("front","side","back")


class Views:
    """Where the views lie in space, which parts they show, and the colors and edges that were measured in them. It has neither the picture nor the regions, so whoever gets only this cannot read the drawing."""
    def __init__(self, axes, names, hides, shown, line, inks, borders, skin=()):
        self.axes,self.names,self.hides,self.shown,self.line,self.inks,self.borders,self.skin = axes,list(names),hides,shown,line,inks,borders,list(skin); self.flares,self.skull,self.grown = [],{},{}
        self.id = {n:i+1 for i,n in enumerate(self.names)}; self.facing = axes["side"]["facing"] if "side" in axes else -1

    def views(self): return [v for v in VIEWS if v in self.axes and v in self.shown]

    def place(self, view, p):
        """Column and row of points in a view, in pixel edges."""
        o = self.axes[view]["origin"]
        x = p[...,0]+o if view=="front" else o-p[...,0] if view=="back" else o+self.facing*p[...,2]
        return x,p[...,1]

    def across(self, view, col):
        """The coordinate a column of a view stands for: X in front and back, Z at the side."""
        o = self.axes[view]["origin"]
        return col-o if view=="front" else o-col if view=="back" else self.facing*(col-o)

    def seen(self, view, name): return name in self.shown.get(view,())

    def look(self, table, view, p, order=1):
        x,y = self.place(view,p)
        return nd.map_coordinates(table,[y-.5,x-.5],order=order,mode="nearest")

    def ink(self, view, name, line): return self.inks.get((view,name))


class Sheet(Views):
    """The drawing with an owner for every pixel and the axes that place its views in space."""
    def __init__(self, image, owner, names, axes, hides, alien=None):
        self.alien,self.skin,self.flares,self.skull,self.grown = alien or {},[],[],{},{}; self.borders = {}
        self.image,self.owner,self.names = {v:np.asarray(q,float) for v,q in image.items()},owner,list(names)
        self.axes = axes; self.hides = hides if isinstance(hides,dict) else {v:hides for v in owner}  # hides[view][a,b]: part a is drawn over part b in that view
        self.id = {n:i+1 for i,n in enumerate(self.names)}
        self.facing = axes["side"]["facing"] if "side" in axes else -1
        self.fields,self.inks,self.spread = {},{},None; self.line = 1. # How wide the drawn line is. Whoever measured it writes it here.
        # Signed distance to the outline of the whole figure. Nothing at all can lie on the background.
        self.solid = {v:nd.distance_transform_edt(np.pad(o>0,1))[1:-1,1:-1]-nd.distance_transform_edt(np.pad(o==0,1,constant_values=True))[1:-1,1:-1] for v,o in owner.items()}

    def views(self): return [v for v in VIEWS if v in self.owner]

    def pixels(self, view, name):
        """Centres of the pixels a part owns, as (X or Z, Y)."""
        y,x = np.nonzero(self.owner[view]==self.id[name])
        return np.c_[self.across(view,x+.5),y+.5]

    def seen(self, view, name): return view in self.owner and bool((self.owner[view]==self.id[name]).any())

    def allowed(self, view, name, inner=()):
        """Pixels where the part may lie: its own, and those of parts that are not known to lie behind it. The paper, and what lies behind it, prove a gap."""
        own = self.id[name]-1
        # What grows out of it, as a brim out of its crown, shares a real edge with it and still covers the rest of it.
        ok = np.array([False]+[n==name or n in self.grown.get(name,()) or (not self.hides[view][own,i] and n not in inner) for i,n in enumerate(self.names)])
        return ok[self.owner[view]]&~self.behind(view,name)

    def behind(self, view, name):
        """Pixels of a brim that show left and right of a part in the same row. A brim runs all around, so that is its far side."""
        o = self.owner[view]; own = o==self.id[name]; out = np.zeros(o.shape,bool); x = np.arange(o.shape[1])[None]; there = own.any(1)
        lo,hi = np.where(own,x,o.shape[1]).min(1),np.where(own,x,-1).max(1)
        if view=="side":
            # From the side a brim covers what hangs below its near half. In a column where nothing of the part comes out below, its far half is seen past the part.
            below = np.logical_or.accumulate(own[::-1],0)[::-1]
            for n in self.flares:
                if n==name or n not in self.id or n in self.grown.get(name,()): continue
                # Its near half hides all that it hangs over. Where hair or face shows above a pixel of the brim, that pixel is its far half as well.
                under = np.r_[False,[bool(self.hides[view][self.id[n]-1,i]) or k==name for i,k in enumerate(self.names)]]; above = np.logical_or.accumulate(under[o],0)
                out |= (o==self.id[n])&(~below|above)&there[:,None]
            return out
        for n in self.flares:
            if n==name or n not in self.id: continue
            q = o==self.id[n]; both = there&(q&(x<lo[:,None])).any(1)&(q&(x>hi[:,None])).any(1); out |= q&both[:,None]
        return out&~self.skull[view] if view in self.skull else out # Over the head it is the near half: the hair goes on below it.

    def stray(self):
        """How far front and back usually disagree about the same edge, in pixels, over all parts that both show."""
        if self.spread is None:
            d = []
            for n in self.names:
                if "back" not in self.owner or not self.seen("front",n) or not self.seen("back",n): continue
                ys = range(self.owner["front"].shape[0]); q = np.concatenate([abs(edge(self,("front",),n,ys,k)-edge(self,("back",),n,ys,k)) for k in (0,1)])
                if np.isfinite(q).any(): d.append(np.nanmedian(q))
            self.spread = float(np.median(d)) if d else 0.
        return self.spread

    def field(self, view, name, inner=()):
        """Signed distance in pixels to where the part may lie, positive inside."""
        key = view,name,tuple(sorted(inner))
        if key not in self.fields:
            ok = self.allowed(view,name,inner)
            y,x = np.nonzero(self.owner[view]==self.id[name])
            self.fields[key] = evened(ok,self.line)
        return self.fields[key]

    def ink(self, view, name, line):
        """The part's own colors in one view, continued over what hides it. The dark line around it belongs to the
        drawing and not to the surface, so the colors next to an edge come from just inside of it."""
        key = view,name
        if key not in self.inks:
            own = self.owner[view]==self.id[name]; self.inks[key] = tint(self,view,name,line) if own.any() else None
        return self.inks[key]


def spread(value, weight, scales):
    """Known colors carried on to where there are none. The closest ones count first, the wider scales fill in what is left."""
    out = (value*weight[...,None]).sum((0,1))/max(float(weight.sum()),1e-9); out = np.broadcast_to(out,value.shape).copy()
    for s in sorted(scales,reverse=True):
        g = nd.gaussian_filter(weight,s); mean = np.stack([nd.gaussian_filter(value[...,c]*weight,s) for c in range(3)],-1)/np.maximum(g,1e-9)[...,None]; k = (g/(g+1e-3))[...,None]; out = out*(1-k)+mean*k
    return out


def tint(sheet, view, name, line):
    """The colors of the surface of a part in one view: (box, colors, own pixels). A pixel at the edge is a mixture of the surface, the drawn line and the paper.
    How much of it is line or paper follows from its color, and that share is replaced by the surface beside it. No pixel is taken or dropped as a whole."""
    own = sheet.owner[view]==sheet.id[name]; y,x = np.nonzero(own); pad = int(np.ceil(4*(line+1)))
    box = slice(max(0,y.min()-pad),y.max()+pad+1),slice(max(0,x.min()-pad),x.max()+pad+1); m = own[box]; pic = sheet.image[view][box].astype(float); blank = sheet.owner[view]==0
    deep = nd.distance_transform_edt(np.pad(m,1))[1:-1,1:-1]; edge_ = np.exp(-(np.maximum(deep-1,0)/(line+1))**2); known = m.astype(float)
    if view in sheet.alien: known = known*~sheet.alien[view][box]
    if not known.any(): known = m.astype(float)
    rim = m&(deep<=line); ink = np.median(pic[rim],axis=0); paper = np.median(sheet.image[view][blank],axis=0) if blank.any() else np.full(3,255.)
    beside = np.exp(-np.maximum(nd.distance_transform_edt(~blank)[box]-1,0)**2) if blank.any() else np.zeros(m.shape)
    scales = [(line+1)*2**k for k in range(5)]; clean = known*(1-edge_+1e-3)
    def share(under, other, near):
        """How much of another color is mixed in. Only a color that lies on the way from the surface to that one is a mixture. A trim has a hue of its own."""
        way,off = other-under,pic-under; k = np.clip((way*off).sum(-1)/np.maximum((way**2).sum(-1),1.),0,1)
        return k*np.exp(-(np.linalg.norm(off-k[...,None]*way,axis=-1)/uneven)**2)*near
    for _ in range(4): # The surface tells what is mixed in, and that tells the surface.
        under = spread(pic,clean,scales); uneven = max(float(np.sum(np.linalg.norm(pic-under,axis=-1)*clean)/clean.sum()),1.); mixed = 1-(1-share(under,ink,edge_))*(1-share(under,paper,beside)); clean = known*np.maximum(1-mixed,1e-3)**4
    under = spread(pic,clean,scales)
    if name in sheet.skin: under = np.where(m[...,None],under,np.median(pic[m],axis=0)) # What is drawn on skin, such as an eye, ends where it ends.
    k = (known*(1-mixed))[...,None]; return box,pic*k+under*(1-k),own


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

def fill_gaps(t, value, known, ends=(None,None)):
    """Known values joined smoothly. Past the last known one the curve runs to the given end, or stays level."""
    x,y = list(t[known]),list(value[known])
    if not x: return None
    if ends[0] is not None and x[0]>t[0]: x.insert(0,t[0]); y.insert(0,ends[0])
    if ends[1] is not None and x[-1]<t[-1]: x.append(t[-1]); y.append(ends[1])
    if len(x)<2: return np.full(len(t),float(y[0]))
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
    over = np.r_[False,sheet.hides[view][:,np.array(ids)-1].all(1)]
    # The border to a brim is the slanted foot of a crown. It is no left or right end of it.
    over[[sheet.id[k] for n in ([name] if isinstance(name,str) else name) for k in sheet.grown.get(n,())]] = True; over[ids] = False
    far = np.zeros(len(row),bool)
    if view=="side":
        for n in ([name] if isinstance(name,str) else name): far |= sheet.behind(view,n)[y]
    else:
        for n in sheet.flares:
            k = sheet.id[n]
            if k not in ids and (row[:own[0]]==k).any() and (row[own[-1]+1:]==k).any(): far |= row==k # As behind() does.
        if view in sheet.skull: far &= ~sheet.skull[view][y]
    out = []
    # A piece one pixel wide is a crumb of the border, not a shape.
    for q in np.split(own,np.flatnonzero(np.diff(own)>1)+1):
        if out and not (row[out[-1][1]:q[0]]==0).any(): out[-1][1] = q[-1]+1
        else: out.append([q[0],q[-1]+1])
    done = []
    for a,b in out:
        if b-a<2: continue
        seen = [not (0<=x<len(row)) or not over[row[x]] or far[x] for x in (a-1,b)]
        c = sheet.across(view,np.array([a,b],float))
        done.append((c[0],c[1],*seen) if c[0]<c[1] else (c[1],c[0],*seen[::-1]))
    return sorted(done)


def evened(mask, line):
    """Distance to the border of a mask, positive inside, without the steps that pixels make along a slanting edge.
    The edge lies somewhere within the drawn line, so it moves by half of the width of that at most. A thin tip loses no more than that either."""
    d = signed(mask); wide = max(line,1.); block = np.ones((int(np.ceil(wide))+1,)*2,bool)
    # What is thinner than the line, a tip or a gap, stays whole. Otherwise a strand would fall to pieces.
    pad = len(block); thin,gap = (q&~nd.binary_opening(np.pad(q,pad,mode="edge"),block)[pad:-pad,pad:-pad] for q in (d>0,d<0)); return d+np.clip(nd.gaussian_filter(d,wide)-d,np.where(thin,0,-wide/2),np.where(gap,0,wide/2))


def signed(mask):
    """Distance to the border of a mask in pixels, positive inside."""
    d = nd.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]-nd.distance_transform_edt(~mask); return np.where(d>0,d-.5,d+.5)


def borders(sheet, view, name):
    """What the picture shows of both ends of a part, row by row, [row, end, (where it lies in space, what lies beyond it as a number of the
    regions, the column of that pixel, whether that is the far half of a brim)]. Whether something hides the rest there is not said here."""
    o = sheet.owner[view]; me = sheet.id[name]; out = np.full((len(o),2,4),np.nan); far = np.zeros(o.shape,bool); own = o==me
    if view=="side": far = sheet.behind(view,name)
    else:
        for n in sheet.flares:
            for y in np.flatnonzero(own.any(1)):
                x = np.flatnonzero(own[y]); k = sheet.id[n]
                if k!=me and (o[y,:x[0]]==k).any() and (o[y,x[-1]+1:]==k).any(): far[y] |= o[y]==k # As behind() does.
    for y in np.flatnonzero(own.any(1)):
        x = np.flatnonzero(own[y]); gaps = [q for q in np.flatnonzero(np.diff(x)>1) if (o[y,x[q]+1:x[q+1]]==0).any()]
        # A piece one pixel wide is a crumb of the border, not a shape.
        pieces = [(a,b) for a,b in zip(x[[0]+[q+1 for q in gaps]],x[gaps+[len(x)-1]]+1) if b-a>=2]
        if not pieces: continue
        ends = [(pieces[0][0],pieces[0][0]-1),(pieces[-1][1],pieces[-1][1])]; at = [float(sheet.across(view,float(q[0]))) for q in ends]
        for k,i in enumerate((0,1) if at[0]<at[1] else (1,0)):
            c = ends[i][1]; inside = 0<=c<o.shape[1]; out[y,k] = at[i],o[y,c] if inside else 0,c,inside and far[y,c]
    return out


def edge(sheet, views, name, ys, k, least=False):
    """One end of the part in every row, from the first of the views that really shows it: what lies beyond it is not drawn over the part.
    least: also how far the part is seen to reach at any rate, where something may hide the rest."""
    value,seen = np.full(len(ys),np.nan),np.full(len(ys),np.nan); ys = np.asarray(ys,int)
    for v in views:
        if v not in sheet.views() or not sheet.seen(v,name): continue
        if (v,name) not in sheet.borders: sheet.borders[v,name] = borders(sheet,v,name)
        q = sheet.borders[v,name]; i = np.flatnonzero((ys>=0)&(ys<len(q))); i = i[np.isfinite(q[ys[i],k,0])]
        if not len(i): continue
        at,met,col,far = q[ys[i],k].T; over = np.r_[False,sheet.hides[v][:,sheet.id[name]-1]]
        # The border to a brim is the slanted foot of a crown. It is no left or right end of it.
        over[[sheet.id[n] for n in sheet.grown.get(name,())]] = True; over[sheet.id[name]] = False; far = far>0
        if v in sheet.skull: far &= ~sheet.skull[v][ys[i],np.clip(col.astype(int),0,sheet.skull[v].shape[1]-1)]
        real = ~over[met.astype(int)]|far; new = real&np.isnan(value[i]); value[i[new]] = at[new]
        seen[i] = (np.fmin if k==0 else np.fmax)(seen[i],at)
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


def opened(mask, width):
    """The part of a mask that a disc of this width reaches without leaving the mask. What is thinner is left out."""
    d = nd.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]; core = 2*d>=width; return mask&(nd.distance_transform_edt(~core)<width/2) if core.any() else np.zeros_like(mask)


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


def over(own, held, most):
    """The one rule for all layers, from the inside out: a part has its own size, and where that is less than what it holds and its gap, it goes around that.
    most: the measured outline, which holds for both, or no limit. All of them are distances outward, or all of them say how full space is."""
    return np.maximum(np.minimum(own,most),np.minimum(held,most))


def paint(sheet, name, p, n, line, only=None, side=None, row=None):
    """The color of every place, from the one view that looks at it most directly. Colors of two views are never mixed: they draw the same thing at slightly different places.
    Front and back come before the side. They give way where one of their pixels would be spread over more than the width of a drawn line."""
    least = 1/max(line,2**.5); behind = least/(1-least**2)**.5; out = np.zeros((len(p),3)); best = np.full(len(p),-np.inf)
    for view in sheet.views():
        if only and view not in only: continue
        got = sheet.ink(view,side if view=="side" and side else name,line)
        if got is None: continue
        box,full,_ = got; look = n[:,2] if view=="front" else -n[:,2] if view=="back" else abs(n[:,0])*behind
        x,y = sheet.place(view,p)
        if row: y = row(view,p)
        at = [np.clip(y-.5-box[0].start,0,full.shape[0]-1),np.clip(x-.5-box[1].start,0,full.shape[1]-1)]
        color = np.stack([nd.map_coordinates(full[...,k],at,order=1) for k in range(3)],-1); m = look>best; out[m] = color[m]; best[m] = look[m]
    if not np.isfinite(best).all(): raise ValueError(f"{name}: no view shows its color")
    return out


def depth_map(points, shape, sheet, view, sign):
    """The outermost point of a surface at every pixel of a view. sign 1 is the side toward the viewer."""
    x,y = sheet.place(view,points); k = 0 if view=="side" else 2
    out = np.full(shape,-np.inf)
    c,r = np.floor(x).astype(int),np.floor(y).astype(int)
    ok = (c>=0)&(r>=0)&(c<shape[1])&(r<shape[0])
    np.maximum.at(out,(r[ok],c[ok]),sign*points[ok,k])
    return nd.grey_dilation(out,size=(3,3))
