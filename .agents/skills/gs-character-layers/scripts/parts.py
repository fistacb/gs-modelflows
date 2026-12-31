"""What the estimated body and all that lies over it have in common: what was measured of a part, how its values are kept, and where its surface lies.

It reads tables and values. No drawing is opened here, and no surface is made.
"""
import numpy as np
import form
import shape
import solid
from names import base,brims,gaps
from shapes import CHAIN,HOME,NARROW
from solid import VIEWS

ALONG,ACROSS = dict(front=0,back=0,side=2),dict(front=2,back=2,side=0) # The axis that runs across a view, and the one that runs into it.
SECTION = dict(front=(3,"w","cu"),side=(4,"d","cv")) # Which of the axes of a bone a view shows across a limb, and what a section calls half its width and the place of its middle there.
WORD = dict(_R="_right",_L="_left") # How the joints of both sides end.


def sampled(m, r, c):
    """A mask at these rows and columns. Beside the picture there is nothing."""
    return np.pad(m,1)[tuple(np.clip(q+1,0,k+1) for q,k in ((r,m.shape[0]),(c,m.shape[1])))]


def known_or(measured, estimated):
    """The one rule for what is not seen: a measured value where there is one, and the estimated value where there is none (nan)."""
    return np.where(np.isnan(measured),estimated,measured)


def joined(at, x, y):
    """Measured values y at the places x, joined by straight lines and level beyond the last ones. Nothing (nan) if there are none."""
    return np.interp(at,[*x,np.inf],[*y,[*y[-1:],np.nan][0]])


def at_view(view, along, ys):
    """The points at these heights that lie at these places across a view, in the plane through the middle."""
    p = np.zeros((len(ys),3)); p[:,1] = ys; p[:,ALONG[view]] = along; return p


def paint(name, views=solid.VIEWS, own={}, row=dict(by="same")):
    """The color of what these views show of a part, as values. name, views, own: see solid.paint. row: which row of a view shows a place, see color.py."""
    return dict(by="paint",name=name,views=views,own=own,row=row)


def by_view(got, kind, views):
    """The tables of one kind, {view: {part: table}}. got: what schema.stored returns."""
    return {v:{n:q for (k,n),q in got[kind].items() if k==v} for v in views}


def figure(num, told, got):
    """What the views of the figure show, as solid.views_from takes it. num, told, got: measurements.json, described.json and figure.npz."""
    views = [v for v in VIEWS if v in told["shown"]]; row = lambda n: told["table"][base(n)]
    return dict(axes={v:num["axes"][v] for v in views},names=told["names"],hides={v:np.array(told["hides"][v],bool) for v in views},shown={v:told["shown"][v] for v in views},line=num["line"],skin=[n for n in told["names"] if row(n).get("skin") or n=="face"],**{k:by_view(got,k,views) for k in ("corner","tint","sure","border")})


def plane_at(f, x, z):
    """The height of the plane in which a closed shape ends, at these places. f: from foot_plane."""
    return f[0]*x+f[1]*z+f[2]*z*z+f[3]


def kept_wide(ends, ys, rows, wrap):
    """The ends of a part at these rows, outward counted positive. An open garment does not turn inward below its widest place: its hem is drawn round there, and that is its edge and not its width.
    Only the lower half of its own rows counts: above that the widest place can be the shoulders. ends: nan where nothing was measured. In that half such a row has the widest end above it. rows: its first and last row. wrap: whether it is such a garment."""
    top,low = rows; lower = wrap&(ys>=top+(low-top+1)//2); out = np.where(lower,np.maximum.accumulate(np.where(lower&np.isfinite(ends),ends,-np.inf),-1),ends); return np.where(np.isfinite(out),out,np.nan)


class Parts:
    """The values of parts, from the inside out. The values of a part already keep it clear of what lies inside of it and inside of what lies over it, see shape.py.
    So nothing has to be pushed, cut or left out once its surface is made of them."""
    def __init__(self, sheet, roles, shapes, step, line, gap, tables, most):
        """sheet: where the views lie, see solid.Views. shapes: the bones of the body with their sections. gap: how far cloth keeps from what it covers. tables: see gauge.tables. most: the view that a part is made from, see gauge.faces."""
        self.sheet,self.shapes,self.step,self.line,self.gap,self.tables,self.most = sheet,shapes,step,line,gap,tables,most
        self.roles = {**{"body_"+base(n):dict(shape="skin",layer=0,limbs=[],on={**HOME,**CHAIN}.get(base(n),"torso"),unit="body") for n in [*shapes,"ear"]},**roles} # The estimated body stands in the same table as what is drawn.
        self.values,self.places,self.colors,self.sizes,self.deep,self.notes = {},{},{},{},{},{}; self.clear = gaps([*sheet.names,*roles],roles,gap); brims(sheet,roles)

    def own(self, view, name):
        """The outline of a part in a view. It is empty where the view does not show the part."""
        return self.told("shape",view,name)
    def told(self, kind, view, name="all"):
        """What was measured of a part in a view."""
        return self.tables[f"{view}/{kind}/{name}"]
    def toward(self, view):
        """Which way along the axis that runs into a view its viewer stands."""
        return dict(front=1,back=-1,side=-self.sheet.facing)[view]
    def stray(self):
        """How far two views usually disagree about the same edge."""
        return float(self.told("stray","all"))
    def role(self, n): return self.roles[base(n)]
    def names(self, shape): return sorted([n for n in self.sheet.names if self.role(n)["shape"]==shape and self.shown(n)],key=lambda n:self.role(n)["layer"])
    def shown(self, n): return any(self.sheet.seen(v,n) for v in self.sheet.views())

    def gap_of(self, n):
        """How far this part keeps from what it covers: as usual in this drawing, or not at all, see names.gaps. A hem that stands out tells nothing about the cloth above it."""
        return min(self.clear.get(n,self.gap),self.gap)

    def put(self, name, q, color, fine=None, **note):
        """The one place where the values of a part are kept: by them every later part knows where it lies. color: its values, see color.py. The surface comes later, see surface.py.
        Its corners are as close as the pixels, so no drawn color is lost. A splat is round and reaches out over the surface by about two spacings. Shapes with narrow ends and gaps get half the spacing, or that would fill them."""
        self.values[name] = q = shape.known(q,self.step); self.places[name] = q["places"]; self.colors[name] = color; self.sizes[name] = self.step*(fine or 1-.5*(self.role(name)["shape"] in NARROW)); self.notes.setdefault(name,{}).update(note)
        if not len(self.places[name]): raise ValueError(name+": nothing is left between its measured ends")

    def kept(self, drawn, move):
        """What the surface of every part is made of: its values, its color and how close its corners are. drawn: the name of the tables that hold its picture. move: how far it goes from there to its place."""
        return {n:dict(value=shape.plain(q),color=self.colors[n],size=self.sizes[n],drawn=drawn,move=move) for n,q in self.values.items()}

    def whole(self, n):
        """All of a part, as others go around it or lie on it."""
        return shape.held(self.values[n])

    def depth(self, name, view, sign):
        """How far toward one side a part comes at the middle of every pixel of a view. -inf where there is none of it. sign: from which side one looks along the axis that runs into the view."""
        if (name,view,sign) not in self.deep:
            p = self.places[name]; x,y = self.sheet.place(view,p); self.deep[name,view,sign] = shape.above(self.told("figure",view).shape,y-.5,x-.5,sign*p[:,ACROSS[view]],shape.air(0,self.step))
        return self.deep[name,view,sign]

    def drawn_as(self, view, n):
        """Under which name a view shows a part. None if it does not."""
        return self.sideways(n) if view=="side" else n if self.sheet.seen(view,n) else None

    def views_of(self, name, views=None):
        """The views that show a part, with the name it has there."""
        return [(v,k) for v in views or self.sheet.views() for k in [self.drawn_as(v,name)] if k]

    def loose(self, view):
        """How exactly a view tells where an edge is. The front is what counts, and the others are off from it as they usually are."""
        return dict(front=0.).get(view,self.stray())

    def sideways(self, n):
        """Whose picture in the side view stands for this part. The near arm or leg stands for both."""
        return solid.sideways(self.sheet,n)

    def paint(self, name, **more):
        """The color of a part as all views show it. The near one of a pair stands for both at the side."""
        return paint(name,own=dict(side=self.sideways(name) or name),**more)

    def one_view(self, name, centre, most=lambda v: 1e6, **note):
        """What a single view shows: the outline of the view that shows most of it, round across, and no thicker than most. centre: how deep its middle lies in that view."""
        v,own = self.most[name]; m,half,t = self.told("shape",v,own),self.told("round",v,own),most(v)
        self.put(name,shape.outlined(v,m,np.full(m.shape,centre(v,m)),t*np.tanh(half/t),self.sheet,self.line),paint(own,(v,)),**note)

    def mirror_color(self, name, across):
        """The color of a part, for its mirror image: what lay at x lies at across-x there."""
        return dict(by="mirror",of=self.colors[name],across=across)

    def turns(self, sides):
        """How many directions around the axis it takes for places as close as two splats."""
        x0,x1,z0,z1 = sides; return int(np.ceil(np.pi*max((x1-x0).max(),(z1-z0).max())/self.step))

    def shut(self, strip, ys, line, radius=None):
        """The values of one strip of a closed shape: an oval for every row, or this radius, closed above, and closed below where no plane ends it. line: the plane the trunk ends in, or none."""
        y,x0,x1,z0,z1 = form.rows_of(ys,strip); y = y.astype(float); own = shape.oval_radius(y,x0,x1,z0,z1,self.turns((x0,x1,z0,z1))) if radius is None else radius; low = 1-len(line); ends_ = lambda q: np.pad(q,(1,low),mode="edge"); tiny = 1e-6
        y = np.r_[y[0]-tiny,y,[y[-1]+tiny]*low]; cx,cz = ends_((x0+x1)/2),ends_((z0+z1)/2); r = np.pad(own,((1,low),(0,0))); start,way = shape.rays(y,cx,cz,r.shape[1]); p = start+way*r[...,None]
        return shape.sheet(y,cx,cz,r,0.,np.min([np.full(r.shape,np.inf),*(plane_at(f,p[...,0],p[...,2])-p[...,1] for f in line)],0))

    def unit_of(self, n):
        """With what a part comes off. A small piece does with what it lies on, unless that is the body, or the agent saw that it does not."""
        host = [self.unit_of(q["host"]) for q in [self.given.get(n,{})] if q.get("host") and not self.role(n).get("said_unit")]; return [*(u for u in host if u!="body"),self.role(n)["unit"]][0]
