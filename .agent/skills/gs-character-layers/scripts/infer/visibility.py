"""Resolve visibility and layering before any geometry exists."""
import numpy as np
import common.solid as solid
from common.names import base,brims
from contracts.shapes import BODY,PIECES,FIXED
from contracts.schema import read,stored
from contracts.stages import Inferred


from common.strips import Strips


class Visibility(Strips):
    def toward(self,view):
        return {"front":1,"back":-1,"side":-self.sheet.facing}[view]

    def told(self,kind,view,name):
        return self.tables[f"{view}/{kind}/{name}"]

    def rows(self,name):
        rows = [self.told("rows",v,k) for v,k in self.views_of(name)]
        return int(min(r[0] for r in rows)),int(max(r[1] for r in rows)),None

    def opening_plan(self, name):
        """Extract 1D per-row front opening spans (y, xl, xr) in world X coordinates during inference."""
        if not self.role(name).get("open") or not self.sheet.seen("front",name): return None
        opening = self.told("opening","front",name)
        top,low,_ = self.rows(name); ys = np.arange(max(top,0),min(low+1,len(opening)),dtype=int)
        spans = []
        for y in ys:
            edges = np.flatnonzero(np.diff(np.pad((opening[y]>0).astype(np.int8),1)))
            for a,b in edges.reshape(-1,2):
                bounds = self.sheet.across("front",np.array([a,b],float))
                spans.append((float(y),float(bounds[0]),float(bounds[1])))
        return dict(spans=np.array(spans,float)) if spans else None

    def sweep_plan(self, name):
        """Extract non-branching 1D strand curves (ys, c_along, r_along) for cord/sweep parts via branch.strips."""
        _,low,_ = self.rows(name); ys = np.arange(low+1)
        view = self.most[name][0] if name in self.most else "front"
        if not self.sheet.seen(view,name): return []
        along = solid.ALONG[view]; depth = solid.INTO[view]; sign = self.toward(view)
        strands = []
        for first,last,l,r in self.strips(view,name,ys):
            if last==first: continue
            yk = ys[first:last+1].astype(float)
            c_al = (l[first:last+1]+r[first:last+1])/2
            r_al = np.maximum((r[first:last+1]-l[first:last+1])/2,self.step/2)
            strands.append(dict(ys=yk,c_along=c_al,r_along=r_al,view=view,along=along,depth=depth,sign=sign))
        return strands

    @staticmethod
    def curves(source,order):
        openings,sweeps = {},{}
        for n in order:
            kind = source.role(n)["shape"]
            if kind in ("wrap","strand"):
                spans = Visibility.opening_plan(source,n)
                if spans is not None:
                    openings[n] = spans
            if kind in ("cord","sweep"):
                curves = Visibility.sweep_plan(source,n)
                if curves:
                    sweeps[n] = curves
        return openings,sweeps

    def __init__(self, sheet, told):
        self.sheet = sheet
        self.roles = told["table"]
        self.given = {}
        self.ends = {(v,n,k):(y,met) for v,n,k,y,met in told["ends"]}

    def role(self,n): return self.roles[base(n)]
    def shown(self,n): return any(self.sheet.seen(v,n) for v in self.sheet.views())

    def drawn_as(self, view, n):
        """Under which name a view shows a part. None if it does not."""
        return self.sideways(n) if view=="side" else n if self.sheet.seen(view,n) else None

    def views_of(self, name, views=None):
        """The views that show a part, with the name it has there."""
        return [(v,k) for v in views or self.sheet.views() for k in [self.drawn_as(v,name)] if k]

    def sideways(self, n):
        """Whose picture in the side view stands for this part. The near arm or leg stands for both."""
        return solid.sideways(self.sheet,n)

    def unit_of(self, n):
        """With what a part comes off. A small piece does with what it lies on, unless that is the body, or the agent saw that it does not."""
        host = [self.unit_of(q["host"]) for q in [self.given.get(n,{})] if q.get("host") and not self.role(n).get("said_unit")]; return [*(u for u in host if u!="body"),self.role(n)["unit"]][0]


    def order(self):
        # What is worn from the inside out, each after what it is fixed to, and last what the hands hold. Of a pair the near one comes first: the far one has the mirror image of what only the side view shows.
        shape = lambda n: self.role(n)["shape"]
        return sorted([n for n in self.sheet.names if (self.shown(n) or shape(n) in PIECES and self.views_of(n)) and shape(n) not in BODY],key=lambda n:(shape(n)=="separate",self.role(n)["layer"],shape(n) in FIXED,not self.sheet.seen("side",n)))

    def covered(self, name, end, row):
        """Whether the part goes on under another one that can be taken off, in the views where it ends at this row. Columns that show their own end keep it: each has its measured line."""
        got = [(abs(self.ends[v,n,key][0]-row),v,n,self.ends[v,n,key][1]) for key in [("top","bottom")[end]] for v,n in self.views_of(name) if (v,n,key) in self.ends]
        least = min(q[0] for q in got); hid = lambda v,n,q: q and self.sheet.hides[v][self.sheet.id[q]-1,self.sheet.id[n]-1] and self.unit_of(q)!=self.unit_of(n)
        return any(hid(v,n,q) for d,v,n,met in got if d==least for q in met)


def prepare(src):
    num = read(src/"measurements.json")
    told = read(src/"described.json")
    got = stored(src/"figure.npz")
    views = [v for v in solid.VIEWS if v in told["shown"]]
    sheet = solid.Views(num["axes"],told["names"],
        {v:np.asarray(told["hides"][v],bool) for v in views},
        {v:told["shown"][v] for v in views},num["line"],{},got["border"])
    brims(sheet,told["table"])
    rules = Visibility(sheet,told)
    coverage = {}
    with np.load(src/"tables.npz") as tables:
        for n in sheet.names:
            rows = [tables[f"{v}/rows/{k}"] for v,k in rules.views_of(n)]
            if rows:
                coverage[n] = [bool(rules.covered(n,0,min(r[0] for r in rows))),
                               bool(rules.covered(n,1,max(r[1] for r in rows)))]
        rules.tables,rules.step,rules.gap,rules.most = tables,1.,told["gap"],told["most"]
        order = rules.order()
        openings,sweeps = rules.curves(rules,order)
    edges = edge_rules(sheet)
    columns = column_rules(sheet,got["columns"])
    plan = Inferred(order,told["hosts"],coverage,edges,openings,sweeps,columns)
    plan.save(src)


def edge_rules(sheet):
    edges = {}
    for v,n in ((v,n) for v in sheet.views() for n in sheet.names if sheet.seen(v,n)):
        border = sheet.border(v,n)
        # A far contour depends on the intersection with the future skull.
        at,met,col,far = np.moveaxis(border,-1,0)
        hidden = solid.covering(sheet,v,n)[np.nan_to_num(met).astype(int)]
        edges.setdefault(v,{})[n] = np.stack((at,np.where(hidden,np.nan,at),
            np.where(hidden & (far>0),col,np.nan)),axis=-1)
    return edges


def column_rules(sheet,columns):
    """Select the visible foot, upper rim and lower rim of each profile."""
    result = {}
    for (v,key),q in columns.items():
        names = key.split("+")
        ids = [sheet.id[n] for n in names]
        over = np.r_[False,sheet.hides[v][:,np.array(ids)-1].all(1)]
        over[ids] = False
        over[0] = bool(sheet.grown.get(names[0]))
        met = q[:,5].astype(int)
        foot = (met>=0)&~over[met]
        free = np.r_[True,sheet.hides[v][ids[0]-1],False]
        result.setdefault(v,{})[key] = np.column_stack((
            q,foot,free[q[:,2].astype(int)],free[met]))
    return result
