"""Logical placement: from the settled body and the measured outlines to the values of every part that is worn or held.

Nothing is read from the drawing here, no value of the body is changed, and no surface is built.
"""
import numpy as np
from scipy import ndimage as nd
import form
import shape
import solid
from names import base,together
from parts import ACROSS,ALONG,Parts,SECTION,WORD,at_view,plane_at,known_or,paint,sampled
from shapes import CHAIN,CLOTH
from solid import fill_gaps,reaches,smooth


def filled(ys, rows, estimated):
    """Every row of values joined smoothly over those that are not known (nan). Where the first or the last value is not known, the estimated one holds there. A row in which nothing is known is the estimated one."""
    out = np.full(np.shape(rows),np.nan)
    for i in np.flatnonzero(np.isfinite(rows).any(1)): q,e = rows[i],estimated[i]; out[i] = fill_gaps(ys,q,np.isfinite(q),[(float(ys[j]),float(e[j])) for j in (0,-1) if np.isfinite(e[j])])
    return known_or(out,estimated)


def kept_wide(ends, ys, rows, wrap):
    """The ends of a part at these rows, outward counted positive. An open garment does not turn inward below its widest place: its hem is drawn round there, and that is its edge and not its width.
    Only the lower half of its own rows counts: above that the widest place can be the shoulders. ends: nan where nothing was measured. In that half such a row has the widest end above it. rows: its first and last row. wrap: whether it is such a garment."""
    top,low = rows; lower = wrap&(ys>=top+(low-top+1)//2); out = np.where(lower,np.maximum.accumulate(np.where(lower&np.isfinite(ends),ends,-np.inf),-1),ends); return np.where(np.isfinite(out),out,np.nan)


class Placer(Parts):
    """Settles the values of every part that is worn or held, from the inside out, over a body that is there already."""
    def __init__(self, sheet, roles, body, given, step, line, gap, tables, most, holds, plans, lines):
        """body: what body.json tells, its bones, joints and notes. given: the values of its parts, see kept. holds: what every part goes around. plans: the choices and dimensions saved by inference.
        lines: the lines every part begins and ends at."""
        super().__init__(sheet,roles,body["shapes"],step,line,gap,tables,most); self.holds,self.plans,self.lines = holds,plans,lines
        self.given,self.forms,self.grows,self.hats = {},{},{},{}; self.notes.update(body["notes"]); self.middle = float(self.shapes["torso"]["own"][0]["a"][2]) # How deep the axis of the figure lies.
        for v in {"front","back"}&{*sheet.views()}: sheet.skull[v] = self.told("skull",v)
        for n,q in given.items(): self.put(n,q["value"],q["color"],q["size"]/step)

    def is_wrap(self, n):
        """Whether it is a garment that hangs open below: see kept_wide."""
        return self.role(n)["shape"]=="wrap"

    # ---- where the parts lie

    def bones_of(self, name):
        """The bones that the places of a part can lie over. A piece of the estimated body lies over its own one, and an ear over that of the head. Everything else lies over those that it covers, on its own side."""
        return {**{"body_"+n:[n] for n in self.shapes},**{"body_ear"+s:["head"] for s in WORD}}.get(name) or [b for b in self.role(name)["covers_bones"] if together(b,name)]

    def bone_under(self, name, p):
        """The name of the bone over which every one of these places of a part lies: of those that the part can lie over, the nearest."""
        bones = {n:self.shapes[n]["own"][0] for n in self.bones_of(name) if n in self.shapes}
        if len(bones)==1: return np.full(len(p),next(iter(bones)))
        a,b = (np.array([l[k] for l in bones.values()],float) for k in "ab"); d = b-a; q = p[:,None]-a; t = np.clip((q*d).sum(-1)/(d*d).sum(-1),0,1); return np.array([*bones])[np.linalg.norm(q-t[...,None]*d,axis=-1).argmin(1)]

    def edges(self, name, ys, wrap):
        """Left, right, back and front of a part in every row, nothing (nan) where a row does not show it: as they are measured, the same for the part as wide as it hangs, see kept_wide, and as far as it is seen to reach at any rate."""
        views = (("front","back"),name),(("side",),self.sideways(name) or name); q = np.array([[reaches(self.sheet,v,n,ys,k) for k in (0,1)] for v,n in views]).reshape(4,2,len(ys)); sign = np.array([-1,1,-1,1])[:,None]
        return q[:,0],sign*kept_wide(sign*q[:,0],ys,self.rows(name)[:2],wrap),q[:,1]

    def within(self, name):
        """What this part goes around, as the measurement settled it, see relate.holds: of the parts that are there already, every place that lies over a bone this part covers, in its rows and a little beyond. Outside of these rows there is no room for anything.
        Where its own outline is measured, that is as far as it goes. What lies beyond it shows beside the part in the drawing too, and the part does not go around it. What lies inside has as much air around it as there is room up to the outline, and the full gap where something hides the outline."""
        top,low,_ = self.rows(name); more = 2*(self.step+1+self.gap_of(name)); ys = np.arange(int(np.floor(top-more)),int(np.ceil(low+more))+1); sign = np.array([-1,1,-1,1])[:,None]; ends = np.pad(sign*self.edges(name,ys,self.is_wrap(name))[1],((0,0),(1,1)),constant_values=-np.inf); covers = self.bones_of(name); out = {}
        for n in [n for n in self.holds.get(name,()) if n in self.values]:
            p = self.places[n]; i = np.clip(np.floor(p[:,1]).astype(int)-ys[0]+1,0,len(ys)+1); room = np.nan_to_num(ends[:,i]-sign*p[:,[0,0,2,2]].T,nan=shape.FAR,neginf=-np.inf).min(0)
            keep = room>=0
            if not keep.all() and n in self.sheet.id and hasattr(self,"tables"):
                shows = np.zeros(len(p),bool)
                for v,k in [q for v,_ in self.views_of(name) for q in self.views_of(n,[v])]:
                    t = self.tables.get(f"{v}/seen/{k}")
                    if t is not None: x,y = self.sheet.place(v,p); near = self.toward(v)*(p[:,ACROSS[v]]-self.middle*(ACROSS[v]==2))>0; shows |= near&sampled(t,np.floor(y).astype(int),np.floor(x).astype(int))
                keep |= np.isfinite(room)&~shows
            else: keep |= np.isfinite(room)
            out[n] = shape.held(self.values[n],keep&np.isin(self.bone_under(n,p),covers),np.maximum(room,0.))
        return {n:v for n,v in out.items() if len(v["places"])}

    def rows(self, name):
        """First and last rows and first visible row, including the inferred continuation."""
        return self.plans["rows"][name]

    def host(self, name):
        """The one attachment resolved by inference."""
        return self.plans["hosts"][name]

    def plan(self):
        """What is settled before anything is built: what each part goes around, its rows, and whether it may be open.
        A part that is not open is a closed shell. Views that disagree about it then change its size, never make a hole."""
        return {n:dict(around=sorted(self.within(n)),rows=[*self.rows(n)[:2]],open=bool(self.role(n).get("open")),unit=self.unit_of(n)) for n in self.sheet.names if self.shown(n)}

    def sections(self, name, ys, hold, flare):
        """Left, right, back and front of a part at every height: its measured edges, joined where something hides them, and at least around what it holds there."""
        pad = self.gap_of(name); sign = np.array([-1,1,-1,1])[:,None]; e,seen,least = self.edges(name,ys,flare); self.notes.setdefault(name,{})["edges_seen"] = dict(zip(("left","right","back","front"),np.isfinite(e).mean(1).round(2).tolist()))
        none = np.full((4,len(ys)),np.nan); need = filled(ys,sign*np.fmax.reduce([none,*(sign*np.array(self.lying_on(v["places"],ys)) for v in hold.values())])+sign*pad,none)
        # Estimated: around what it holds, with the air between. What holds nothing has no more than that air around the axis of the figure.
        around = known_or(need,np.array([0.,0.,self.middle,self.middle])[:,None]+sign*pad); out = sign*filled(ys,seen,around); out = np.where(np.isfinite(seen),out,np.fmax(out,sign*least))
        out = sign*np.where(np.isfinite(e),out,np.fmax(out,sign*need)) # Where something hides its outline, it goes at least around what it holds.
        out = np.array([smooth(q,np.clip(len(ys)/40,1,4)) for q in out]); m,h = (out[::2]+out[1::2])/2,np.maximum((out[1::2]-out[::2])/2,self.step); return [q for a,b in zip(m-h,m+h) for q in (a,b)]

    def foot_at(self, x, z, crown):
        """The height at which this crown ends."""
        return plane_at(self.hats[crown]["foot"],x,z)

    # ---- the room of a part, and where its surface ends

    def ends_of(self, name):
        """Per view where a part ends, as signed distance, and how far the views disagree."""
        return [(v,self.told("reach",v,s),self.loose(v)) for v,s in self.views_of(name)]

    def lying_on(self, p, ys):
        """The sides of a part at every height, from its places: left, right, back and front. The heights are one pixel apart. Nothing (nan) in rows that have nothing of it."""
        i = np.clip(np.floor(p[:,1]-ys[0]+.5).astype(int)+1,0,len(ys)+1); out = []
        for k in (0,2):
            for way,none in ((np.minimum,np.inf),(np.maximum,-np.inf)): q = np.full(len(ys)+2,none); way.at(q,i,p[:,k]); out.append(np.where(np.isfinite(q),q,np.nan)[1:-1])
        return out

    def free(self, name, ys, cx, cz):
        """How far from its axis a part can be at most, to the left, right, back and front: as far as the views show it or something that lies over it, less the thickness of that.
        Where a row shows nothing of it, it stays inside of everything further out that goes around the axis there. The room is given from the outside in. At a round hem the limit stays as wide as above."""
        mine = {self.role(name)["on"],*self.role(name)["limbs"]}
        over = sorted([n for n in self.sheet.names if self.role(n)["shape"] in CLOTH and self.role(n)["layer"]>self.role(name)["layer"] and ({self.role(n)["on"],*self.role(n)["limbs"]}&mine)],key=lambda n:-self.role(n)["layer"]); wide = {}; row = np.arange(len(ys)); i = ys.astype(int)
        for n in [*over,name]:
            out = np.full((4,len(ys)),np.inf); out_ = [q-self.gap_of(k) for k,q in wide.items()]; least = np.min([np.where((q>0).all(0),q,np.inf) for q in out_]+[out],0)
            for view,s in self.views_of(n,SECTION):
                j = ALONG[view]; c = (cx,None,cz)[j]
                # In every row the stretch its own pixels lie in. The same distances to the outlines hold for the body and for all layers.
                room = self.told("room",view,s); lab = nd.label(room>0,[[0,0,0],[1,1,1],[0,0,0]])[0][i]; mine = np.where(self.own(view,s)[i],lab,0); hid = ~(mine>0).any(1)
                at = np.clip(np.floor(self.sheet.place(view,at_view(view,c,ys))[0]).astype(int),0,lab.shape[1]-1); mine[hid,at[hid]] = lab[hid,at[hid]] # Hidden, it lies in the stretch around the axis in which the view leaves it room.
                m = (lab>0)&np.stack([np.isin(q,k[k>0]) for q,k in zip(lab,mine)]); some = m.any(1); first,last = m.argmax(1),m.shape[1]-1-m[:,::-1].argmax(1); deep = np.pad(room,((0,0),(1,1)),constant_values=-1.)[i]
                part = lambda at,step: deep[row,at+1]/(deep[row,at+1]-np.minimum(deep[row,at+1+step],0)) # How far from the middle of that pixel to the next the outline runs.
                a,b = np.sort([self.sheet.across(view,first+.5-part(first,-1)),self.sheet.across(view,last+.5+part(last,1))],0); ends = kept_wide(np.where(some,(-a,b),np.nan),ys,self.rows(n)[:2],self.is_wrap(n)); out[j:j+2] = np.minimum(out[j:j+2],np.where(some,ends+(c,-c),np.inf)); out[j:j+2] = np.minimum(out[j:j+2],np.where(hid,least[j:j+2],np.inf))
            wide[n] = np.maximum(out,0)
        return [*wide[name]]

    def around_axis(self, name):
        """Cloth that goes around the middle between its own sides: its width and depth are measured, and in front it is no wider than its outline. Where something hides that, it goes around what it holds. See form.py."""
        top,low,_ = self.rows(name); ys = np.arange(top,low+1.); hold = self.within(name); sides = x0,x1,z0,z1 = self.sections(name,ys.astype(int),hold,self.is_wrap(name))
        cx,cz = (x0+x1)/2,(z0+z1)/2; count = self.turns(sides); left_,right_,back_,front_ = self.free(name,ys,cx,cz)
        own = np.minimum(shape.quarters(cx-x0,x1-cx,cz-z0,z1-cz,count),form.frame(left_,right_,back_,front_,count)); self.wound(name,ys,sides,(cx,cz),own,hold,lambda r: {})

    def stands_out(self, name, core, ys):
        """How far a band comes out of what it is wound around, to the left, right, back and front, and no less than the gap.
        Where a band runs aslant, many rows show only a piece of it, which ends before the outline of what lies inside. So of all rows that tell both, the one counts that has a quarter of them above it."""
        at = np.array(self.lying_on(core,ys+.5)); off = np.array([-1,1,-1,1])[:,None]*(self.edges(name,ys.astype(int),False)[0]-at) # The middle of a row of pixels lies half a pixel below its number.
        return np.array([max([self.gap_of(name),*(float(np.quantile(k,.75)) for k in [q[np.isfinite(q)]] if len(k))]) for q in off])

    def band(self, name):
        """Cloth around the axis of the one thing it is wound around: in every row it has the section of that, and stands out from it as far as it is seen to. It ends before a plate that grows from there."""
        host = self.host(name); grown = [n for n in self.names("flare") if n in self.values and self.role(n).get("host")==base(host)]; hats = getattr(self,"hats",{}); base_p = hats.get(host,{}).get("trunk",self.places[host])
        top,low,_ = self.rows(name); ys = np.arange(top,low+1.); at = np.array(self.lying_on(base_p,ys)); out = self.stands_out(name,base_p,ys); self.notes.setdefault(name,{}).update(ends_before=grown,stands_out=dict(zip(("left","right","back","front"),out.round(2).tolist())))
        x0,x1,z0,z1 = at = filled(ys,at,np.full(at.shape,np.nan)); f = self.forms.get(host,dict(ys=ys,cx=(x0+x1)/2,cz=(z0+z1)/2)); cx,cz = (np.interp(ys,f["ys"],f[k]) for k in ("cx","cz")); sides = at+np.array([-1,1,-1,1])[:,None]*out[:,None]; count = self.turns(sides)
        def within(r):
            got = []
            for n in grown:
                q = self.places[n]; q = q[np.hypot(q[:,0]-np.interp(q[:,1],ys,cx),q[:,2]-np.interp(q[:,1],ys,cz))<=r.max(0)[form.toward(q,ys,cx,cz,count)]+self.step]; got.append(form.extent(q,ys,cx,cz,count))
            first,last = np.array(got).reshape(-1,2,count).transpose(1,0,2); below = np.median(first+last,1)>top+low; return dict(within=(np.max([np.full(count,top-1),*last[~below]],0),np.min([np.full(count,low+1),*first[below]],0))) # What grows above it ends before it begins, and what grows below it begins after it ends.
        hold = self.within(name)
        if host in hold and "trunk" in hats.get(host,{}): hold[host] = dict(places=base_p,room=np.broadcast_to(shape.FAR,len(base_p)))
        self.wound(name,ys,sides,(cx,cz),shape.section(base_p,ys,cx,cz,count,self.step)+shape.quarters(*out[:,None],count),hold,within)

    def wound(self, name, ys, sides, centre, own, hold, more):
        """The values of cloth around an axis: around what it holds by the one rule for all layers, and between the measured lines it begins and ends at.
        own: its own radius for every height and direction, hold: {name: what is held of it}, more: further values that the finished radius settles."""
        (cx,cz),(x0,x1,z0,z1) = centre,sides; hx,hz = (x1-x0)/2,(z1-z0)/2; top,low = ys[0],ys[-1]; pad = self.gap_of(name); count = own.shape[1]; own = nd.gaussian_filter(own,(self.line,self.line/(own.mean()*2*np.pi/count)),mode=("nearest","wrap"))
        r = shape.around(own,shape.needed([*hold.values()],pad,ys,cx,cz,count,self.step),self.line,pad)
        drawn = {v:{k:(np.array(q["x"]),form.settled(*np.clip(q[k],top-1,low+1),self.line,j)) for j,k in enumerate(("begin","end"))} for v,q in self.lines[name].items()}
        shown = next(drawn[v] for v in ("front","back","side") if v in drawn); line = {v:drawn.get(v,shown) for v in ALONG}; both = {k:{v:line[v][k] for v in ("front","back")} for k in ("begin","end")}
        f = self.forms[name] = dict(ys=ys,cx=cx,cz=cz,radius=r,half=hx,blur=2*self.line+1,**both,**more(r))
        look = dict(by="hem",form={k:q for k,q in f.items() if k not in ("radius","begin")},ends={v:q["end"] for v,q in line.items()},deep=hz)
        start,way = shape.rays(ys,cx,cz,count); p = (start+way*r[...,None]).reshape(-1,3); keep = np.minimum(p[:,1]-form.line_at(f,"begin",p),form.line_at(f,"end",p)-p[:,1]).reshape(r.shape)
        self.put(name,shape.sheet(ys,cx,cz,r,0.,keep),self.paint(name,row=look))

    def held(self, name):
        """A separate thing in the hand that its role names. It lies as deep as that hand, and is as thick as it is wide."""
        hand = self.role(name)["hand"]; p = self.places.get(hand,self.places.get("body_"+hand)); self.one_view(name,lambda v,m: float(np.median(p[:,ACROSS[v]])),hand=hand+": agent"); self.given[name] = dict(bone=hand)

    # ---- closed shapes and the plates that grow from them

    def closed(self, name):
        """A closed round shape as it is planned, and around what it holds."""
        plan = self.plans["closed"][name]; trunk,line = plan["trunk"],plan["foot"]; hold = self.within(name); pad = self.gap_of(name); ys,x0,x1,z0,z1 = form.rows_of(plan["ys"].astype(float),trunk); cx,cz = (x0+x1)/2,(z0+z1)/2
        own = plan["value"]["parts"][0]["radius"][1:]; need = shape.needed([*hold.values()],pad,ys,cx,cz,own.shape[1],self.step); made = self.shut(trunk,plan["ys"],[line],shape.around(own,need,self.line,pad))
        self.forms[name] = dict(ys=ys,cx=cx,cz=cz) # What is wound around the shape has the same axis.
        self.put(name,dict(plan["value"],parts=[made,*plan["value"]["parts"][1:]]),self.paint(name))
        ring,mid = shape.foot_ring(made); self.hats[name] = dict(foot=line,ring=ring,mid=mid,trunk=shape.known(made,self.step)["places"]) # Where the finished shape itself, without its tip, ends there, a plate starts.

    def root_of(self, name):
        """The line a flaring plate grows from: the foot of the closed shape, or else the section of what it lies on at the plate's upper end."""
        host = self.host(name)
        return host if host in self.plans["closed"] else self.cut_through(name,host)

    def cut_through(self, name, host):
        """The section of a part at the upper end of the plate that grows from it, kept as the root of that plate."""
        p = self.places[host]; y = float(p[abs(p[:,1]-self.rows(name)[0]).argmin(),1]); x0,x1,z0,z1 = (q[0] for q in self.lying_on(p,np.array([y]))); mid = np.array([(x0+x1)/2,0,(z0+z1)/2]); h = np.linspace(-np.pi,np.pi,self.turns((x0,x1,z0,z1))+1)[:-1]
        way = solid.unit(np.stack([(x1-x0)*np.cos(h),0*h,(z1-z0)*np.sin(h)],-1)); go = shape.reached(p,mid+[0,y,0],way,self.step)
        self.hats[name] = dict(foot=np.array([0.,0.,0.,y]),ring=mid+[0,y,0]+way*go[:,None],mid=mid); self.notes.setdefault(name,{})["root"] = "estimated from the section of "+host
        return name

    def under_plate(self, name, mid):
        """What a plate lies over: what it goes around, see within. mid: the middle of the root it grows from. In a view that shows the plate, a place that comes to a pixel where its own part shows, and not the plate, lies before the plate or beside it, and not below it, if it is nearer to the viewer than mid. What lies further back at the same pixel stays."""
        out = {}
        for n,h in self.within(name).items():
            p = h["places"]; shows = np.zeros(len(p),bool)
            for v,k in [q for v,_ in self.views_of(name) for q in self.views_of(n,[v])]: x,y = self.sheet.place(v,p); near = self.toward(v)*(p[:,ACROSS[v]]-mid[ACROSS[v]])>0; shows |= near&sampled(self.told("seen",v,k),np.floor(y).astype(int),np.floor(x).astype(int))
            out[n] = shape.held(h,~shows,h["room"])
        return out

    def flare(self, name):
        """A plate with the planned rim, from the foot of the finished shape and over what it holds."""
        root = self.grows[name] = self.root_of(name); foot = self.hats[root]
        edge = form.plate_edge(self.plans["plates"][name],foot["mid"])
        self.put(name,shape.plate(**edge,root=foot["ring"],mid=foot["mid"],cloth=self.gap_of(name),line=self.line,step=self.step,pad=self.gap_of(name),hold=[*self.under_plate(name,foot["mid"]).values()]),self.paint(name)) # Its edge was measured in the views, so nothing goes on past it.

    # ---- strands

    def strand(self, name):
        """Strands that go around the head: the sections through their measured edges, what they lie on, and in every view the outline of what is drawn of them."""
        top,low,_ = self.rows(name); ys = np.arange(top,low+1); hold = self.within(name); sides = self.sections(name,ys,hold,False); shown = {view:solid.evened(self.own(view,s),self.line) for view,s in self.views_of(name)}
        self.put(name,shape.hair(sides,ys,[v for n,v in hold.items() if n!="face"],self.values["face"],self.gap_of(name),self.line,self.step,self.turns(sides),self.sheet,shown,self.ends_of(name)),self.paint(name))

    # ---- what lies on others

    def outermost(self, view, chosen=lambda n: True):
        """How deep the nearest of the chosen parts lies at every pixel of a view, and which of them it is: 0 for none, or else its place in the list of names, from 1 on."""
        names = [n for n in self.values if chosen(n)]; sign = self.toward(view); cache = getattr(self,"_depths",None)
        if cache is None: cache = self._depths = {}
        def get(n):
            k = (n,view,sign)
            if k not in cache: cache[k] = self.depth(n,view,sign)
            return cache[k]
        deep = np.stack([np.full(self.told("figure",view).shape,-np.inf),*(get(n) for n in names)])
        return deep.max(0)*sign,deep.argmax(0),names

    def lies_under(self, name, view):
        """Whether a built part can lie under this one: along its host chain and matching body chains, not drawn over it, holding nothing in the hand, and not flaring out beside it."""
        r = self.role(name); me = self.sheet.id[name]-1; hosts = getattr(self,"plans",{}).get("hosts",{}); anc = set(); cur = hosts.get(name)
        while cur and cur not in anc: anc.add(cur); cur = hosts.get(cur)
        chains = {r["on"],*r["limbs"],*(c for h in anc if base(h) in self.roles for c in (self.role(h)["on"],*self.role(h)["limbs"]))}
        def under(k):
            if k in anc: return True
            if k not in self.sheet.id: return CHAIN.get(base(k.removeprefix("body_")),"torso") in chains
            q = self.role(k); return k!=name and ({q["on"],*q["limbs"]}&chains) and q["shape"]!="separate" and (q["shape"]!="flare" or r.get("host")==base(k)) and not self.sheet.hides[view][self.sheet.id[k]-1,me]
        return under

    def attached(self, name):
        """What lies on another part, and strands that do not go around the head, such as cords. All that a view shows of it is one thing. It is made once, from the view chosen in inference."""
        view,own = self.most[name]
        if own==name: self.piece(name,view)
        else: self.make_mirrored(name,own,view)

    def piece(self, name, v):
        """A part as this view shows it, on what it is fixed to."""
        round_ = self.role(name)["shape"]=="cord"; sign = self.toward(v); m = self.own(v,name); under = self.lies_under(name,v); deep,who,names = self.outermost(v,under); there = np.isfinite(deep); host = self.host(name)
        _,(j_,i_) = nd.distance_transform_edt(~there,return_indices=True); deep,who = deep[j_,i_],np.array(["",*names])[who[j_,i_]] # Where nothing lies right under it, it has the depth of the nearest thing.
        q = self.plans["pieces"][name]; z,half = q["profile"],q["half"]
        on = m&(who==host); mid = sign*(self.seat(m,on,on&there,m,sign*deep,half,[[(k,sign*q) for k,q in strips] for strips,_ in z],round_)+half); hold = [k for k in self.values if under(k)]; self.given[name] = dict(host=host)
        self.put(name,self.on_top(shape.outlined(v,m,mid,half,self.sheet,self.line),hold,self.gap_of(name),sign),self.paint(name),host=host,view=v,depth_measured=bool(z))

    def make_mirrored(self, name, near, view):
        """The far one of a pair of which only the side view shows the near one: its mirror image, halfway between what the two are fixed to, and outside of all that lies under it there."""
        host = self.host(name); v = self.values[near]["view"]; across = float(sum(np.median(self.places[k][:,0]) for k in (self.given[near]["host"],host))); under = self.lies_under(near,v); self.given[name] = dict(host=host)
        self.put(name,self.on_top(shape.mirrored(self.values[near],across),[k for k in self.values if under(k)],self.gap_of(name),self.toward(v)),self.mirror_color(near,across),host=host,shape="the mirror image of "+near)


    def on_top(self, q, hold, pad, sign):
        """A part as one view shows it, outside of the parts of these names."""
        return shape.laid(q,[self.values[k] for k in hold],pad,sign,self.line,self.step)

    def seat(self, m, on, touch, ok, bed, half, measured, hangs):
        """How far toward the viewer the back of a part lies, for every pixel. It follows what it lies on as closely as its own
        width lets it bend, passes outside of everything below it, and goes on level where nothing is under it. measured: the strips from profile, counted toward the viewer. touch: where what it is fixed to really lies behind it. hangs: only one end is fixed, the one that is fewer rows away from there, and the upper one if both are as near."""
        on = [q for q in (on,ok) if q.any()][0]; y,x = np.nonzero(on); w = np.ones(len(y)); A = np.c_[y,x,np.ones(len(y))]; d = bed[on]
        for _ in range(20): c,*_ = np.linalg.lstsq(A*w[:,None],d*w,rcond=None); w = 1/np.sqrt(np.maximum(abs(A@c-d),self.step)) # Each step trusts the places that lie far off less.
        rows,cols = np.indices(m.shape); flat = c[0]*rows+c[1]*cols+c[2]; s = max(float(solid.radius(m)[0].max()),1.); k = nd.gaussian_filter(on.astype(float),s)
        soft = nd.gaussian_filter(np.where(on,bed-flat,0),s); full = flat+np.divide(soft,k,out=np.zeros_like(k),where=on) # Read on the places that it lies on only. The rest goes on from there.
        _,(j,i) = nd.distance_transform_edt(~on,return_indices=True); full = full[j,i]
        for strips in measured:
            # The fixed end lies on what it is fixed to. From there the front of every strip goes over to where the other view shows it.
            for k,q in strips:
                have = (k&m).any(1); rows_ = np.flatnonzero(touch.any(1)); fixed = min((have.argmax(),len(m)-1-have[::-1].argmax()),key=lambda e: min(abs(rows_-e),default=0)); front = np.where(k&m,full+2*half,-np.inf).max(1); down = np.clip(abs(np.arange(len(m))-fixed)/max(have.sum()/4,1),0,1)**hangs
                full = full+k*(np.where(have,q-front,0)*down)[:,None]
            return np.maximum(np.maximum(full,nd.gaussian_filter(np.where(ok,np.maximum(bed,full),full),self.line)),np.where(ok,bed,-np.inf)) # Smoothing does not take it below what it lies on.
        return full+max(float((bed-full)[on].max()),0.)

    def run(self):
        """The values of every part, after those of all that it lies on or goes around."""
        ways = dict(wrap=self.around_axis,tube=self.around_axis,band=self.band,strand=self.strand,closed=self.closed,flare=self.flare,cord=self.attached,attached=self.attached,separate=self.held)
        for n in self.plans["order"]: ways[self.role(n)["shape"]](n)


def item(tables, inks, view, shown, names, step, line):
    """Something drawn once, on its own. It is as thick as it is wide, everywhere. inks: the measured colors, {kind: {view: {part: table}}}. Returns the placer that holds its values, and the tables of its picture, see solid.views_from."""
    drawn = dict(axes={"front":dict(origin=float(tables[f"{view}/origin/all"]))},names=names,hides={"front":np.zeros((len(names),)*2,bool)},shown={"front":shown},line=line,border={},skin=[],**{k:{"front":q[view]} for k,q in inks.items()}); sheet = solid.views_from(drawn)
    b = Placer.__new__(Placer); b.sheet,b.step,b.line = sheet,step,line; b.values,b.places,b.colors,b.sizes,b.notes = {},{},{},{},{}
    for n in shown: m = tables[f"{view}/shape/{n}"]; b.put(n,shape.outlined("front",m,np.zeros(m.shape),tables[f"{view}/round/{n}"],sheet,line),paint(n),fine=.5)
    return b,drawn
