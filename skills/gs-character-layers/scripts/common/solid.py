"""Where the views lie in space, and what they show of a part there. No splat is laid here.

Coordinates are sheet pixels: X to the viewer's right from the middle of the front view, Y down the sheet,
Z toward the viewer. All views share Y, so a row of one view is the same height in every other.
"""
import numpy as np
from scipy import ndimage as nd

from common.names import side_of,twin

VIEWS = ("front","side","back")
# Of every view: the coordinate that runs across it and the one that runs into it, the half of a body it shows (1: toward the front, -1: toward the back, 0: one side, which stands for both), and from where one meets a surface there.
ALONG,INTO,HALF,SEEN = dict(front=0,back=0,side=2),dict(front=2,back=2,side=0),dict(front=1,back=-1,side=0),dict(front=(1,),back=(-1,),side=(1,-1))


def faces(n):
    """How directly every view looks at places with these directions."""
    return dict(front=n[:,2],back=-n[:,2],side=abs(n[:,0]))


class Views:
    """Where the views lie in space, which parts they show, and the colors and edges that were measured in them. It has neither the picture nor the regions, so whoever gets only this cannot read the drawing."""
    def __init__(self, axes, names, hides, shown, line, inks, borders, skin=()):
        self.axes,self.names,self.hides,self.shown,self.line,self.inks,self.borders,self.skin = axes,list(names),hides,shown,line,inks,borders,list(skin); self.flares,self.skull,self.grown = [],{},{}
        self.id = {n:i+1 for i,n in enumerate(self.names)}; self.facing = axes.get("side",{}).get("facing",-1)

    def views(self): return sorted({*self.axes}&{*self.shown},key=VIEWS.index)

    def turn(self, view):
        """Whether the columns of a view run with the coordinate across it, or against it."""
        return dict(front=1,back=-1,side=self.facing)[view]

    def place(self, view, p):
        """Column and row of points in a view, in pixel edges."""
        return self.axes[view]["origin"]+self.turn(view)*p[...,ALONG[view]],p[...,1]

    def across(self, view, col):
        """The coordinate a column of a view stands for: X in front and back, Z at the side."""
        return self.turn(view)*(col-self.axes[view]["origin"])

    def seen(self, view, name): return name in self.shown.get(view,())

    def look(self, table, view, p, order=1):
        x,y = self.place(view,p)
        return nd.map_coordinates(table,[y-.5,x-.5],order=order,mode="nearest")

    def ink(self, view, name, line): return self.inks[view,name]

    def border(self, view, name): return self.borders.get((view,name),np.full((1,2,4),np.nan))


def views_from(q):
    """The views from their tables: axes, names, hides, shown, line and skin as in Views, and by view and part the measured colors (tint), how surely the part is drawn there (sure), the row and column where both begin (corner), and its edges (border)."""
    inks = {(v,n):(tuple(slice(a,a+k) for a,k in zip(q["corner"][v][n],c.shape)),c.astype(float),q["sure"][v][n].astype(float)) for v,row in q["tint"].items() for n,c in row.items()}
    sheet = Views(q["axes"],q["names"],q["hides"],{v:{*k} for v,k in q["shown"].items()},q["line"],inks,{(v,n):c for v,row in q["border"].items() for n,c in row.items()},q["skin"])
    sheet.edges = q.get("edges")
    return sheet


def sideways(sheet, n):
    """Whose picture in the side view stands for this part. The near arm or leg stands for both."""
    near = {-1:"_L",1:"_R"}[sheet.facing]; return next((k for k in sorted([n,twin(n)],key=lambda k:side_of(k)!=near) if sheet.seen("side",k)),None)


def views_of(sheet, name):
    """The views that show a part, with the name it has there."""
    return [(v,k) for v in sheet.views() for k in [sideways(sheet,name) if v=="side" else name if sheet.seen(v,name) else None] if k]


def unit(v): return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def fill_gaps(t, value, known, ends=()):
    """Known values joined smoothly. ends: more places and their values, which hold where nothing is known. Past the last one the curve stays level."""
    q = sorted({**dict(ends),**dict(zip(t[known],value[known]))}.items()); x,y = np.array([(q[0][0]-1,q[0][1]),*q,(q[-1][0]+1,q[-1][1])],float).T
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(x,y)(np.clip(t,x[0],x[-1]))


def smooth(x, k): return nd.gaussian_filter1d(nd.median_filter(x,4*int(k)+1,mode="nearest"),k,mode="nearest")


def covering(sheet, view, name):
    """For every number of the regions of a view: whether it is drawn over the part. The border to a brim is the slanted foot of a crown. It is no left or right end of it."""
    out = np.r_[False,np.asarray(sheet.hides[view],bool)[:,sheet.id[name]-1]]; out[[sheet.id[n] for n in sheet.grown.get(name,())]] = True; out[sheet.id[name]] = False; return out


def carried(allowed, figure, line):
    """Signed distance to where a view shows that a part is not there. Only what is drawn there can show that. The paper beside the figure says nothing but how wide the figure is drawn, so it counts as the nearest drawn place."""
    _,(j,i) = nd.distance_transform_edt(~figure,return_indices=True); return evened(allowed[j,i],line)


def evened(mask, line):
    """Distance to the border of a mask, positive inside, without the steps that pixels make along a slanting edge.
    The edge lies somewhere within the drawn line, so it moves by half of the width of that at most, and by half of the way to the middle of a tip or a gap that is thinner."""
    d = signed(mask); wide = 2*int(np.ceil(line))+1; inner,outer = (np.minimum(line,np.maximum(nd.maximum_filter(q,wide),0))/2 for q in (d,-d)); return d+np.clip(nd.gaussian_filter(d,line)-d,-inner,outer)


def away(mask):
    """How far every pixel is from a mask."""
    return nd.distance_transform_edt(~mask)


def signed(mask):
    """Distance to the border of a mask in pixels, positive inside."""
    d = nd.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]-nd.distance_transform_edt(~mask); return d-np.sign(d)/2


def reaches(sheet, views, name, ys, k):
    """One end of the part in every row, from the first of the views that really shows it: what lies beyond it is not drawn over the part. And how far the part is seen to reach at any rate, where something may hide the rest."""
    ys = np.asarray(ys,int); got = []
    for v in sorted({*views}&{*sheet.views()},key=views.index):
        at,met,col,far = np.pad(sheet.border(v,name)[:,k],((1,1),(0,0)),constant_values=np.nan)[np.clip(ys+1,0,len(sheet.border(v,name))+1)].T; met,col = np.nan_to_num(met).astype(int),np.nan_to_num(col).astype(int); skull = np.asarray(sheet.skull.get(v,np.zeros((1,1),bool)))
        hidden = covering(sheet,v,name)[met]&~((far>0)&~skull[np.clip(ys,0,skull.shape[0]-1),np.clip(col,0,skull.shape[1]-1)]); real = at.copy(); real[hidden] = np.nan; got.append((real,at))
    real,at = np.array(got).reshape(-1,2,len(ys)).transpose(1,0,2); real,at = (np.r_[q,np.full((1,len(ys)),np.nan)] for q in (real,at))
    return real[np.isfinite(real).argmax(0),np.arange(len(ys))],(np.fmin,np.fmax)[k].reduce(at)


def edge(sheet, views, name, ys, k): return reaches(sheet,views,name,ys,k)[0]


def opened(mask, width):
    """The part of a mask that a disc of this width reaches without leaving the mask. What is thinner is left out."""
    more = int(np.ceil(width))+1; core = np.pad(2*nd.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]>=width,more); core[0,0] = True; return mask&(nd.distance_transform_edt(~core)<width/2)[more:-more,more:-more] # The corner is further away than any place counts.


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
    return np.maximum(nd.gaussian_filter(out,1.5),d)*mask,d


def swell(mask):
    """Half the depth of a round body behind an outline. A strip becomes a tube, a disc a slightly flat ball,
    and the depth changes smoothly wherever the width does. This is the height of a skin blown up inside the outline."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    m = int(mask.sum()); ids = np.full(np.add(mask.shape,2),m); ids[1:-1,1:-1][mask] = np.arange(m); own = np.arange(m); out = np.zeros(mask.shape)
    b = [q[mask] for q in (ids[:-2,1:-1],ids[2:,1:-1],ids[1:-1,:-2],ids[1:-1,2:])]; A = coo_matrix((np.r_[np.full(m,4.),np.full(4*m,-1.)],(np.tile(own,5),np.concatenate([own,*b]))),shape=(m,m+1)).tocsc()[:,:m]
    out[mask] = np.sqrt(np.clip(spsolve(A,np.full(m,2.)),0,None)); return out


def over(own, held, most):
    """The one rule for all layers, from the inside out: a part has its own size, and where that is less than what it holds and its gap, it goes around that, always.
    most: the measured outline of the part itself, or no limit. What lies inside was given its room before. If that was wrong, the part gets wider than it is drawn, and nothing comes through it.
    All of them are distances outward, or all of them say how full space is."""
    return np.maximum(np.minimum(own,most),held)


def looks(sheet, name, p, n, line, views=VIEWS, own={}, row=lambda view,p: p[:,1]):
    """What every view shows of the parts at every place, one candidate for each view and part: [how well the view shows the place, how surely the part is drawn there (0 to 1), red, green, blue]. Without any candidate it is empty.
    A view shows a place the better the more directly it looks at it, and where it draws the part there. Front and back come before the side. They give way where one of their pixels would be spread over more than the width of a drawn line, and where they show another part or nothing instead. A line drawn on the part is no reason to change the view.
    name: one part, or several that are one surface. own: for a view, the part whose picture stands for it there. row: the row of a view that shows a place."""
    least = 1/max(line,2**.5); share = dict(front=1.,back=1.,side=least/(1-least**2)**.5); facing = faces(n); got = []
    for view in sorted({*views}&{*sheet.views()},key=VIEWS.index):
        for part in sorted({*np.atleast_1d(own.get(view,name))}&{*sheet.shown[view]}):
            box,full,sure = sheet.ink(view,part,line); at = [np.clip(row(view,p)-.5-box[0].start,0,full.shape[0]-1),np.clip(sheet.place(view,p)[0]-.5-box[1].start,0,full.shape[1]-1)]; sure = nd.map_coordinates(sure,at,order=1)
            got.append(np.c_[facing[view]*share[view]*(sure+1e-3),sure,np.stack([nd.map_coordinates(full[...,k],at,order=1) for k in range(3)],-1)])
    return np.array(got).reshape(len(got),len(p),5)


def paint(sheet, name, p, n, line, views=VIEWS, **more):
    """The color of every place, from the one view that shows it best. Colors of two views are never mixed: they draw the same thing at slightly different places.
    A place that no view draws gets the continued color of the view that looks at it most directly. For the rest see looks."""
    got = looks(sheet,name,p,n,line,views,**more); return got[got[...,0].argmax(0),np.arange(len(p)),2:]


def depth_map(points, shape, sheet, view, sign):
    """The outermost point of a surface at every pixel of a view. sign 1 is the side toward the viewer."""
    x,y = sheet.place(view,points); out = np.full(np.add(shape,2),-np.inf); np.maximum.at(out,tuple(np.clip(np.floor(q).astype(int)+1,0,k+1) for q,k in ((y,shape[0]),(x,shape[1]))),sign*points[:,INTO[view]]); return nd.grey_dilation(out[1:-1,1:-1],size=(3,3))
