"""Logical placement: from the settled body and the measured outlines to the values of every part that is worn or held.

Nothing is read from the drawing here, no value of the body is changed, and no surface is built.
"""
import numpy as np
from scipy import ndimage as nd
import geometry.form as form
import geometry.shape as shape
import common.solid as solid
from common.names import base,together
from place.parts import ACROSS,ALONG,Parts,WORD,plane_at,known_or,paint
from contracts.shapes import CHAIN
from common.solid import fill_gaps
from place.sections import reaches


def filled(ys, rows, estimated):
    """Every row of values joined smoothly over those that are not known (nan). Where the first or the last value is not known, the estimated one holds there. A row in which nothing is known is the estimated one."""
    out = np.full(np.shape(rows),np.nan)
    for i in np.flatnonzero(np.isfinite(rows).any(1)): q,e = rows[i],estimated[i]; out[i] = fill_gaps(ys,q,np.isfinite(q),[(float(ys[j]),float(e[j])) for j in (0,-1) if np.isfinite(e[j])])
    return known_or(out,estimated)


class Placer(Parts):
    """Settles the values of every part that is worn or held, from the inside out, over a body that is there already."""
    def __init__(self, sheet, roles, body, given, step, line, gap, tables, most, holds, plans, lines):
        """body: what body.json tells, its bones, joints and notes. given: the values of its parts, see kept. holds: what every part goes around. plans: the choices and dimensions saved by inference.
        lines: the lines every part begins and ends at."""
        super().__init__(sheet,roles,body["shapes"],step,line,gap,tables,most); self.holds,self.plans,self.lines = holds,plans,lines
        self.given,self.forms,self.grows,self.hats = {},{},{},{}; self.notes.update(body["notes"]); self.middle = float(self.shapes["torso"]["own"][0]["a"][2]) # How deep the axis of the figure lies.
        for v in {"front","back"}&{*sheet.views()}: sheet.skull[v] = self.told("skull",v)
        for n,q in given.items(): self.put(n,q["value"],q["color"],q["size"]/step)

    # ---- where the parts lie

    def bones_of(self, name):
        """The bones that the places of a part can lie over. A piece of the estimated body lies over its own one, and an ear over that of the head. Everything else lies over those that it covers, on its own side."""
        return {**{"body_"+n:[n] for n in self.shapes},**{"body_ear"+s:["head"] for s in WORD}}.get(name) or [b for b in self.role(name)["covers_bones"] if together(b,name)]

    def bone_under(self, name, p):
        """The name of the bone over which every one of these places of a part lies: of those that the part can lie over, the nearest."""
        cache = getattr(self,"_bone_under",None)
        if cache is None: cache = self._bone_under = {}
        if name in cache and len(cache[name])==len(p): return cache[name]
        bones = {n:self.shapes[n]["own"][0] for n in self.bones_of(name) if n in self.shapes}
        if len(bones)==1: out = np.full(len(p),next(iter(bones)))
        else:
            a,b = (np.array([l[k] for l in bones.values()],float) for k in "ab"); d = b-a; q = p[:,None]-a; t = np.clip((q*d).sum(-1)/(d*d).sum(-1),0,1); out = np.array([*bones])[np.linalg.norm(q-t[...,None]*d,axis=-1).argmin(1)]
        cache[name] = out; return out

    def edges(self, name, ys):
        """Measured and minimum extents. Missing rows remain unknown."""
        views = (("front","back"),name),(("side",),self.sideways(name) or name)
        q = np.array([[reaches(self.sheet,v,n,ys,k) for k in (0,1)] for v,n in views]).reshape(4,2,len(ys))
        return q[:,0],q[:,1]

    def within(self, name):
        """Contact candidates follow the inferred bones and height interval.
        A projected outline is not a clipping volume for another part."""
        if not hasattr(self,"_within"): self._within = {}
        key = (name,tuple(n for n in self.holds.get(name,()) if n in self.values))
        if key not in self._within:
            top,low,_ = self.rows(name)
            reach = self.step+self.gap_of(name)
            covers = self.bones_of(name)
            out = {}
            for n in key[1]:
                p = self.places[n]
                on = (p[:,1]>=top-reach)&(p[:,1]<=low+reach)&np.isin(self.bone_under(n,p),covers)
                if on.any(): out[n] = shape.held(self.values[n],on)
            self._within[key] = out
        return self._within[key]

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

    def sections(self, name, ys, hold):
        """Left, right, back and front of a part at every height: its measured edges, joined where something hides them, and at least around what it holds there."""
        pad = self.gap_of(name); sign = np.array([-1,1,-1,1])[:,None]; e,least = self.edges(name,ys); self.notes.setdefault(name,{})["edges_seen"] = dict(zip(("left","right","back","front"),np.isfinite(e).mean(1).round(2).tolist()))
        if self.role(name)["shape"]=="wrap":
            # Only where a measured hem turns across the view is its span
            # a chord, rather than the diameter of the cloth.
            for axis,views in ((0,("front","back")),(2,("side",))):
                for view in views:
                    if view not in getattr(self,"lines",{}).get(name,{}): continue
                    ends = np.asarray(self.lines[name][view]["end"],float)
                    if not ends.size: continue
                    edge = ends[1]
                    mid = len(edge)//2
                    if mid and edge[0]<edge[mid] and edge[-1]<edge[mid]:
                        start = max(edge[0],edge[-1])
                        rows = np.flatnonzero(ys<start)
                        if rows.size and np.isfinite(e[axis:axis+2,rows[-1]]).all():
                            e[axis:axis+2,ys>=start] = e[axis:axis+2,rows[-1],None]
                        break
        none = np.full((4,len(ys)),np.nan); need = filled(ys,sign*np.fmax.reduce([none,*(sign*np.array(self.lying_on(v["places"],ys)) for v in hold.values())])+sign*pad,none)
        # Estimated: around what it holds, with the air between. What holds nothing has no more than that air around the axis of the figure.
        around = known_or(need,np.array([0.,0.,self.middle,self.middle])[:,None]+sign*pad); out = sign*filled(ys,e,around); out = np.where(np.isfinite(e),out,np.fmax(out,sign*least))
        out = sign*np.fmax(out,sign*need) # A garment always wraps outside what it holds.
        m,h = (out[::2]+out[1::2])/2,np.maximum((out[1::2]-out[::2])/2,self.step); return [q for a,b in zip(m-h,m+h) for q in (a,b)]

    def foot_at(self, x, z, crown):
        """The height at which this crown ends."""
        return plane_at(self.hats[crown]["foot"],x,z)

    def lying_on(self, p, ys):
        """The sides of a part at every height, from its places: left, right, back and front. The heights are one pixel apart. Nothing (nan) in rows that have nothing of it."""
        i = np.clip(np.floor(p[:,1]-ys[0]+.5).astype(int)+1,0,len(ys)+1); out = []
        for k in (0,2):
            for way,none in ((np.minimum,np.inf),(np.maximum,-np.inf)): q = np.full(len(ys)+2,none); way.at(q,i,p[:,k]); out.append(np.where(np.isfinite(q),q,np.nan)[1:-1])
        return out

    def bone_axis(self, name, ys):
        """(cx, cz, y_lo, y_hi) along the vertical limb bones that a tube covers, interpolated to rows ys, or None if none are present."""
        bones = [self.shapes[b]["own"][0] for b in self.bones_of(name) if b in self.shapes and base(b)!="foot"]
        if not bones: return None
        pts = np.vstack([[l["a"],l["b"]] for l in bones]).astype(float)
        ord_ = np.argsort(pts[:,1]); return np.interp(ys,pts[ord_,1],pts[ord_,0]),np.interp(ys,pts[ord_,1],pts[ord_,2]),float(pts[ord_[0],1]),float(pts[ord_[-1],1])

    def around_axis(self, name):
        """Cloth that goes around an axis: built inside-out from its measured edges and what it holds. Limb tubes anchor to their bone axis where the bone is present and center naturally on hanging cloth below it."""
        top,low,_ = self.rows(name); ys = np.arange(top,low+1.); hold = self.within(name); sides = x0,x1,z0,z1 = self.sections(name,ys.astype(int),hold)
        cx,cz = (x0+x1)/2,(z0+z1)/2
        if self.role(name)["shape"]=="tube":
            ax = self.bone_axis(name,ys)
            if ax is not None:
                w = np.clip(1.-np.maximum(ax[2]-ys,ys-ax[3])/max(self.line,1.),0.,1.)
                cx,cz = np.clip(w*ax[0]+(1.-w)*cx,x0+self.step,x1-self.step),np.clip(w*ax[1]+(1.-w)*cz,z0+self.step,z1-self.step)
        count = self.turns(sides)
        own = shape.quarters(cx-x0,x1-cx,cz-z0,z1-cz,count); self.wound(name,ys,sides,(cx,cz),own,hold)

    def stands_out(self, name, core, ys):
        """How far a band comes out of what it is wound around, to the left, right, back and front, and no less than the gap.
        Where a band runs aslant, many rows show only a piece of it, which ends before the outline of what lies inside. So of all rows that tell both, the one counts that has a quarter of them above it."""
        at = np.array(self.lying_on(core,ys+.5)); off = np.array([-1,1,-1,1])[:,None]*(self.edges(name,ys.astype(int))[0]-at) # The middle of a row of pixels lies half a pixel below its number.
        return np.array([max([self.gap_of(name),*(float(np.quantile(k,.75)) for k in [q[np.isfinite(q)]] if len(k))]) for q in off])

    def band(self, name):
        """Cloth around the axis of the one thing it is wound around: in every row it has the uncut section of that, and stands out from it as far as it is seen to."""
        host = self.host(name); hats = getattr(self,"hats",{}); base_p = hats.get(host,{}).get("trunk",self.places[host])
        top,low,_ = self.rows(name); ys = np.arange(top,low+1.); f = self.forms.get(host)
        if f is not None and "radius" in f:
            f_ys,f_r = f["ys"],f["radius"]; cx,cz = (np.interp(ys,f_ys,f[k]) for k in ("cx","cz"))
            if self.role(host)["shape"]=="tube":
                ax = self.bone_axis(host,ys); ax_f = self.bone_axis(host,np.clip(ys,f_ys[0],f_ys[-1]))
                if ax is not None and ax_f is not None: cx,cz = cx+(ax[0]-ax_f[0]),cz+(ax[1]-ax_f[1])
            count_f = f_r.shape[1]; ry = np.stack([np.interp(ys,f_ys,f_r[:,j]) for j in range(count_f)],1); s0,c0 = shape.directions(count_f)
            at = np.array([cx+(ry*s0).min(1),cx+(ry*s0).max(1),cz+(ry*c0).min(1),cz+(ry*c0).max(1)])
            lo_i,hi_i = int(np.searchsorted(ys,f_ys[0],"left")),int(np.searchsorted(ys,f_ys[-1],"right"))
            off = np.array([-1,1,-1,1])[:,None]*(self.edges(name,ys.astype(int))[0]-at)
            off_use = off[:,lo_i:hi_i] if hi_i!=lo_i else off
            out = np.array([max([self.gap_of(name),*(float(np.quantile(k,.75)) for k in [q[np.isfinite(q)]] if len(k))]) for q in off_use])
            sides = at+np.array([-1,1,-1,1])[:,None]*out[:,None]; count = self.turns(sides)
            ang = np.arange(count)*count_f/count; base_r = np.stack([np.interp(ang,np.arange(count_f),row,period=count_f) for row in ry])
        else:
            at = np.array(self.lying_on(base_p,ys)); out = self.stands_out(name,base_p,ys)
            x0,x1,z0,z1 = at = filled(ys,at,np.full(at.shape,np.nan)); f = f or dict(ys=ys,cx=(x0+x1)/2,cz=(z0+z1)/2); cx,cz = (np.interp(ys,f["ys"],f[k]) for k in ("cx","cz"))
            sides = at+np.array([-1,1,-1,1])[:,None]*out[:,None]; count = self.turns(sides)
            base_r = shape.section(base_p,ys,cx,cz,count,self.step)
        self.notes.setdefault(name,{}).update(stands_out=dict(zip(("left","right","back","front"),out.round(2).tolist())))
        hold = self.within(name)
        if host in hold and "trunk" in hats.get(host,{}): hold[host] = dict(places=base_p,room=np.broadcast_to(shape.FAR,len(base_p)))
        self.wound(name,ys,sides,(cx,cz),base_r+shape.quarters(*out[:,None],count),hold)

    def open_angles(self, name, ys, cx, r):
        """Map inferred 1D front opening spans (y, xl, xr) into per-row angular intervals (idx, t0, t1)."""
        op = self.plans.get("openings",{}).get(name) if getattr(self,"plans",None) else None
        if op is None: return []
        row_map = {int(round(y)):i for i,y in enumerate(ys)}; count = r.shape[1]
        j = np.arange(count//4+1); ang = j*2*np.pi/count; a_grid = np.r_[-ang[:0:-1],ang]
        out = []
        for y,xl,xr in op["spans"]:
            idx = row_map.get(int(round(y)))
            if idx is None: continue
            sr = np.maximum.accumulate(np.sin(ang)*r[idx,j]); sl = np.maximum.accumulate(np.sin(ang)*r[idx,(-j)%count])
            t0,t1 = np.interp([xl-cx[idx],xr-cx[idx]],np.r_[-sl[:0:-1],sr],a_grid)
            out.append((idx,float(t0),float(t1)))
        return out

    def open_keep(self, name, ys, cx, r):
        """Signed distance to front openings on a sheet: negative inside any opening span, positive outside."""
        spans = self.open_angles(name,ys,cx,r)
        if not spans: return None
        t = np.arange(r.shape[1])*2*np.pi/r.shape[1]; keep = np.full(r.shape,shape.FAR)
        for idx,t0,t1 in spans:
            mid,half = (t0+t1)/2,(t1-t0)/2
            keep[idx] = np.minimum(keep[idx],(np.abs(np.angle(np.exp(1j*(t-mid))))-half)*r[idx])
        return keep

    def open_arc(self, name, ys, cx, r, always=False):
        """Return (a0, a1) angular bounds around the front opening for single-gap callers and tests."""
        spans = self.open_angles(name,ys,cx,r)
        if not spans: return None
        a0 = np.zeros(len(ys)); a1 = np.full(len(ys),2*np.pi)
        for idx,t0,t1 in spans:
            a0[idx] = max(a0[idx],t1); a1[idx] = min(a1[idx],2*np.pi+t0)
        return (a0,a1) if a0.any() or (a1!=2*np.pi).any() else None

    def wound(self, name, ys, sides, centre, own, hold):
        """The values of cloth around an axis: around what it holds by the one rule for all layers, and between the measured lines it begins and ends at.
        own: its own radius for every height and direction, hold: {name: what is held of it}."""
        (cx,cz),(x0,x1,z0,z1) = centre,sides; hx,hz = (x1-x0)/2,(z1-z0)/2; pad = self.gap_of(name); count = own.shape[1]
        r = shape.around(own,shape.needed([*hold.values()],pad,ys,cx,cz,count,self.step),self.line,pad)
        drawn = {v:{k:(np.array(q["x"]),form.settled(*q[k],self.line,j)) for j,k in enumerate(("begin","end"))} for v,q in self.lines[name].items()}
        shown = next(drawn[v] for v in ("front","back","side") if v in drawn); line = {v:drawn.get(v,shown) for v in ALONG}; both = {k:{v:line[v][k] for v in ("front","back")} for k in ("begin","end")}
        f = self.forms[name] = dict(ys=ys,cx=cx,cz=cz,radius=r,half=hx,blur=self.line,**both)
        look = dict(by="hem",form={k:q for k,q in f.items() if k not in ("radius","begin")},ends={v:q["end"] for v,q in line.items()},deep=hz)
        start,way = shape.rays(ys,cx,cz,count); p = (start+way*r[...,None]).reshape(-1,3); keep = np.minimum(p[:,1]-form.line_at(f,"begin",p),form.line_at(f,"end",p)-p[:,1]).reshape(r.shape)
        ok = self.open_keep(name,ys,cx,r)
        if ok is not None: keep = np.minimum(keep,ok)
        self.put(name,shape.sheet(ys,cx,cz,r,0.,keep),self.paint(name,row=look))

    def sweep(self, name):
        """Build one or more 3D swept tubes from inferred 1D strand curves (branch.strips), anchored to the host surface."""
        top,low,_ = self.rows(name); ys = np.arange(top,low+1.); host = self.host(name); hp = self.places[host]
        e,_ = self.edges(name,ys.astype(int)); hx0,hx1,hz0,hz1 = filled(ys,np.array(self.lying_on(hp,ys)),np.array([np.full(len(ys),hp[:,0].min()),np.full(len(ys),hp[:,0].max()),np.full(len(ys),hp[:,2].min()),np.full(len(ys),hp[:,2].max())]))
        view = self.most[name][0] if name in self.most else "front"
        sign = self.toward(view) if name in self.most else 1
        self.given[name] = dict(host=host)
        def attach(centers, rx, rz, v_name, v_sign):
            if self.role(name)["shape"]!="cord": return centers,rx,rz
            depth = solid.INTO[v_name]; plane = [solid.ALONG[v_name],1]; ends = centers[[0,-1]]
            distance = np.linalg.norm(hp[:,None,plane]-ends[None,:,plane],axis=-1); end = int(distance.min(0).argmin())
            near = hp[distance[:,end]<=distance[:,end].min()+self.step]; anchor = near[np.argmax(v_sign*near[:,depth])]; i = -end
            if np.linalg.norm(centers[i]-anchor)>max(rx[i],rz[i]):
                centers = np.vstack((centers,anchor) if end else (anchor,centers)); rx,rz = (np.pad(r,(1-end,end),mode="edge") for r in (rx,rz))
            return centers,rx,rz
        strands = self.plans.get("sweeps",{}).get(name,[]) if getattr(self,"plans",None) else []
        if strands:
            parts_ = []
            for st in strands:
                yk,c_al,r_al = st["ys"],st["c_along"],st["r_along"]; along,depth,s_sign = int(st["along"]),int(st["depth"]),int(st["sign"])
                h_depth = (hz0,hz1) if depth==2 else (hx0,hx1)
                d_lo = np.interp(yk,ys,h_depth[0]); d_hi = np.interp(yk,ys,h_depth[1])
                c_dp = (d_hi+d_lo)/2+s_sign*((d_hi-d_lo)/2+r_al+self.gap_of(name))
                centers = np.zeros((len(yk),3)); centers[:,1] = yk; centers[:,along] = c_al; centers[:,depth] = c_dp
                centers,rx_k,rz_k = attach(centers,r_al,r_al,st["view"],s_sign)
                parts_.append(shape.sweep(centers,rx_k,rz_k))
            val = parts_[0] if len(parts_)==1 else dict(kind="several",parts=parts_,within=[])
            self.put(name,val,self.paint(name),host=host); return
        has_x,has_z = np.isfinite(e[:2]).any(),np.isfinite(e[2:]).any()
        rx = np.maximum(filled(ys,(e[1]-e[0])[None]/2,np.full((1,len(ys)),self.step/2))[0],self.step/2) if has_x else None
        rz = np.maximum(filled(ys,(e[3]-e[2])[None]/2,np.full((1,len(ys)),self.step/2))[0],self.step/2) if has_z else None
        rx = rz if rx is None else rx; rz = rx if rz is None else rz
        est_x = (hx0+hx1)/2 if has_x else (hx0+hx1)/2+sign*((hx1-hx0)/2+rx+self.gap_of(name))
        est_z = (hz0+hz1)/2 if has_z else (hz0+hz1)/2+sign*((hz1-hz0)/2+rz+self.gap_of(name))
        cx = filled(ys,((e[0]+e[1])/2)[None],est_x[None])[0]; cz = filled(ys,((e[2]+e[3])/2)[None],est_z[None])[0]
        centers,rx,rz = attach(np.c_[cx,ys,cz],rx,rz,view,sign)
        self.put(name,shape.sweep(centers,rx,rz),self.paint(name),host=host)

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
        ring,mid = shape.foot_ring(made); self.hats[name] = dict(foot=line,ring=ring,mid=mid,trunk=shape.known(dict(made,keep=np.full_like(made["keep"],shape.FAR)),self.step)["places"]) # Where the finished shape itself, without its tip, ends there, a plate starts.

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

    def flare(self, name):
        """A plate with the planned rim, from the foot of the finished shape and over what it holds."""
        root = self.grows[name] = self.root_of(name); foot = self.hats[root]
        edge = form.plate_edge(self.plans["plates"][name],foot["mid"])
        self.put(name,shape.plate(**edge,root=foot["ring"],mid=foot["mid"],cloth=self.gap_of(name),line=self.line,step=self.step,pad=self.gap_of(name),hold=[*self.within(name).values()]),self.paint(name)) # Its edge was measured in the views, so nothing goes on past it.

    # ---- strands

    def strand(self, name):
        """Strands that go around the head: anchored to the head axis, with quadrant radii, 3D open-front arc for the face opening, and hem lines, with zero 2D mask carving."""
        top,low,_ = self.rows(name); ys = np.arange(top,low+1.); hold = self.within(name); sides = x0,x1,z0,z1 = self.sections(name,ys.astype(int),hold)
        head = getattr(self,"shapes",{}).get("head",{}).get("own",[None])[0]
        cx,cz = (np.clip(np.full(len(ys),float(head["a"][0])),x0+self.step,x1-self.step),np.clip(np.full(len(ys),float(head["a"][2])),z0+self.step,z1-self.step)) if head is not None else ((x0+x1)/2,(z0+z1)/2)
        held = [v for n,v in hold.items() if n!="face"]
        count = self.turns(sides); own = shape.quarters(np.maximum(cx-x0,0.),np.maximum(x1-cx,0.),np.maximum(cz-z0,0.),np.maximum(z1-cz,0.),count)
        need = shape.needed([*held,self.values["face"]],self.gap_of(name),ys,cx,cz,count,self.step); R = shape.around(own,need,self.line,self.gap_of(name))
        seen = np.isfinite(self.edges(name,ys.astype(int))[0]).any(0)
        R = shape.hair_radius(ys,R,need,seen)
        start,way = shape.rays(ys,cx,cz,count); p = (start+way*R[...,None]).reshape(-1,3); keep = None
        if getattr(self,"lines",None) and name in self.lines and self.lines[name]:
            drawn = {v:{k:(np.array(q["x"]),form.settled(*q[k],self.line,j)) for j,k in enumerate(("begin","end"))} for v,q in self.lines[name].items()}
            shown = next(drawn[v] for v in ("front","back","side") if v in drawn); line = {v:drawn.get(v,shown) for v in ALONG}; both = {k:{v:line[v][k] for v in ("front","back")} for k in ("begin","end")}
            f = dict(ys=ys,cx=cx,cz=cz,half=(x1-x0)/2,blur=self.line,**both)
            keep = np.minimum(p[:,1]-form.line_at(f,"begin",p),form.line_at(f,"end",p)-p[:,1]).reshape(R.shape)
        ok = self.open_keep(name,ys,cx,R)
        if ok is not None: keep = ok if keep is None else np.minimum(keep,ok)
        self.put(name,shape.hair_shell(ys,cx,cz,R,need,self.gap_of(name),None,keep),self.paint(name))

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
        """Whether a built part can lie under this one: along its host chain and matching body chains, not drawn over it, holding nothing in the hand, and on the same chain."""
        r = self.role(name); me = self.sheet.id[name]-1; hosts = getattr(self,"plans",{}).get("hosts",{}); anc = set(); cur = hosts.get(name)
        while cur and cur not in anc: anc.add(cur); cur = hosts.get(cur)
        chains = {r["on"],*r["limbs"],*(c for h in anc if base(h) in self.roles for c in (self.role(h)["on"],*self.role(h)["limbs"]))}
        def under(k):
            if k in anc: return True
            if k not in self.sheet.id: return CHAIN.get(base(k.removeprefix("body_")),"torso") in chains
            q = self.role(k); return k!=name and ({q["on"],*q["limbs"]}&chains) and q["shape"]!="separate" and not self.sheet.hides[view][self.sheet.id[k]-1,me]
        return under

    def attached(self, name):
        """What lies on another part, and strands that do not go around the head, such as cords. All that a view shows of it is one thing. It is made once, from the view chosen in inference."""
        view,own = self.most[name]
        if own==name: self.piece(name,view)
        else: self.make_mirrored(name,own,view)

    def piece(self, name, v):
        """A part as this view shows it, on what it is fixed to, using inferred contour SDF and thickness."""
        round_ = self.role(name)["shape"]=="cord"; sign = self.toward(v); q = self.plans["pieces"][name]; z,half,edge = q["profile"],q["half"],q["edge"]; m = edge>0
        under = self.lies_under(name,v); deep,who,names = self.outermost(v,under); there = np.isfinite(deep); host = self.host(name)
        _,(j_,i_) = nd.distance_transform_edt(~there,return_indices=True); deep,who = deep[j_,i_],np.array(["",*names])[who[j_,i_]]
        on = m&(who==host); mid = sign*(self.seat(m,on,on&there,m,sign*deep,half,[[(k,sign*q) for k,q in strips] for strips,_ in z],round_)+half); hold = [k for k in self.values if under(k)]; self.given[name] = dict(host=host)
        self.put(name,self.on_top(shape.viewed(v,edge,shape.nearest(mid,m),np.minimum(shape.nearest(half,m),4*np.maximum(edge,0)),self.sheet),hold,self.gap_of(name),sign),self.paint(name),host=host,view=v,depth_measured=bool(z))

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
        ways = dict(wrap=self.around_axis,tube=self.around_axis,band=self.band,strand=self.strand,sweep=self.sweep,closed=self.closed,flare=self.flare,cord=self.sweep,attached=self.attached,separate=self.held)
        for n in self.plans["order"]: ways[self.role(n)["shape"]](n)


def item(tables, inks, view, shown, names, step, line):
    """Something drawn once, on its own. It is as thick as it is wide, everywhere. inks: the measured colors, {kind: {view: {part: table}}}. Returns the placer that holds its values, and the tables of its picture, see solid.views_from."""
    drawn = dict(axes={"front":dict(origin=float(tables[f"{view}/origin/all"]))},names=names,hides={"front":np.zeros((len(names),)*2,bool)},shown={"front":shown},line=line,border={},skin=[],**{k:{"front":q[view]} for k,q in inks.items()}); sheet = solid.views_from(drawn)
    b = Placer.__new__(Placer); b.sheet,b.step,b.line = sheet,step,line; b.values,b.places,b.colors,b.sizes,b.notes = {},{},{},{},{}
    for n in shown: r = tables[f"{view}/round/{n}"]; m = r>0; b.put(n,shape.outlined("front",m,np.zeros(m.shape),r,sheet,line),paint(n),fine=.5)
    return b,drawn
