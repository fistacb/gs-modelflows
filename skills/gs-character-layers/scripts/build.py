"""Build every placed part from the inside out: body, clothes, hair, hat, ornaments, items."""
import numpy as np
from scipy import ndimage as nd
import solid
from solid import Volume,oval,edge,runs,fill_gaps,smooth,unit,thin
from place import base,inside
from shared.bones import field,surface,extent

CELLS = 6e6 # About the largest grid that one part gets, so that a part takes seconds.


def twin(n): return n[:-2]+("_L" if n.endswith("_R") else "_R") if n[-2:] in ("_R","_L") else n


class Builder:
    def __init__(self, sheet, roles, shapes, joints, marks, step, line):
        self.sheet,self.roles,self.shapes,self.joints,self.marks,self.step,self.line = sheet,roles,shapes,joints,marks,step,line
        self.solids,self.parts,self.notes,self.spans,self.places,self.crusts = {},{},{},{},{},{}
        sheet.skin = [n for n in sheet.names if roles[base(n)].get("skin") or n=="face"]
        self.shown_at = None
        self.gap = 2*step # One step of cloth on one step of air.
        self.chain = dict(torso=["torso","hips","neck"],head=["cranium"])
        self.body()

    def role(self, n): return self.roles[base(n.split(".")[0])]
    def names(self, shape): return sorted([n for n in self.sheet.names if self.role(n)["shape"]==shape and self.shown(n)],key=lambda n:self.role(n)["layer"])
    def shown(self, n): return any(self.sheet.seen(v,n) for v in self.sheet.views())
    def sideways(self, n):
        """Whose picture in the side view stands for this part. The near arm or leg stands for both."""
        near = "_L" if self.sheet.facing<0 else "_R"
        q = [n,twin(n)] if n.endswith(near) or twin(n)==n else [twin(n),n]
        return next((k for k in q if k in self.sheet.id and self.sheet.seen("side",k)),None)

    def put(self, name, p, n, rgb, **note):
        self.parts[name] = dict(p=p,n=n,rgb=np.clip(rgb,0,255)); self.notes.setdefault(name,{}).update(note,splats=len(p))

    # ---- the body

    def body(self):
        # The face is lit from the front. Its most usual color is that of the skin.
        box,full,own = self.sheet.ink("front","face",self.line); skin = np.median(full[own[box]],axis=0)
        self.skin = skin
        for n,shape in self.shapes.items():
            if n in ("head","cranium") or n.startswith("hand"): continue
            q,m = surface(shape,self.step)
            self.put("body_"+n,self.in_front("body_"+n,q),m,np.tile(skin,(len(q),1)))
        for n,shape in self.shapes.items():
            if n=="cranium": continue
            lo = np.min([np.minimum(l["a"],l["b"]) for l in shape["own"]],0); hi = np.max([np.maximum(l["a"],l["b"]) for l in shape["own"]],0)
            wide = max(max(np.max(l["w"])+np.max(np.abs(l["cu"])),np.max(l["d"])+np.max(np.abs(l["cv"]))) for l in shape["own"])
            v = Volume(lo-wide-4,hi+wide+4,2.)
            y,z,x = np.meshgrid(*(v.line(k) for k in (1,2,0)),indexing="ij"); q = np.stack([x,y,z],-1).reshape(-1,3)
            v.fill(-np.min([field(l,q) for l in shape["own"]],0).reshape(v.v.shape))
            self.solids["body_"+n] = v

    def within(self, name):
        """Solids this part goes around."""
        r = self.role(name); s = name[-2:] if name[-2:] in ("_R","_L") else ""
        limbs = dict(arm=["upper_arm","forearm"],leg=["thigh","shin","foot"],torso=["torso","hips","neck"],head=[])
        own = []
        for c in r["covers"]:
            for k in limbs[c]: own += ["body_"+k+e for e in ([s] if s else ["_R","_L"])] if c in ("arm","leg") else ["body_"+k]
        own += inside(name,self.sheet.names,self.roles)
        return {n:self.solids[n] for n in own if n in self.solids}

    def host(self, name):
        """The part a band is wound around: the one its role names, or else the outermost it goes around."""
        h = self.role(name).get("host","").lstrip("@").split("|"); inner = self.within(name)
        q = [n for k in h for n in inner if base(n)==k]
        return q[0] if q else max(inner,key=lambda n:-1 if n.startswith("body_") else self.role(n)["layer"])

    def plan(self):
        """What is settled before anything is built: what each part goes around, its rows, and whether it may be open.
        A part that is not open is a closed shell. Views that disagree about it then change its size, never make a hole."""
        out = {}
        for n in self.sheet.names:
            r = self.role(n)
            if not self.shown(n) or r["shape"] in ("mark","ornament","body"): continue
            top,low,_ = self.rows(n); out[n] = dict(around=sorted(self.within(n)),rows=[top,low],open=bool(r.get("open")),unit=self.unit_of(n))
        return out

    # ---- hollow and closed shapes, one oval per row

    def rows(self, name):
        """The rows a part covers, continued under what hides it."""
        o = self.sheet.owner; y = [np.flatnonzero((o[v]==self.sheet.id[n]).any(1)) for v in self.sheet.views() for n in {name,self.sideways(name)} if n and (v=="side")==(n!=name or self.sideways(name)==name and v=="side")]
        y = np.concatenate([q for q in y if len(q)]); lo,hi = int(y.min()),int(y.max())
        if self.sheet.seen("front",name):
            # The front decides where a part ends: at the background, or on something the part is drawn over. The other
            # views count for an end that something hides there. What may be open, like hair, can also go on behind.
            o_ = o["front"]; m = o_==self.sheet.id[name]; q = np.flatnonzero(m.any(1)); me = self.sheet.id[name]-1
            ends_ = np.r_[True,self.sheet.hides[me]&(not self.role(name).get("open"))]
            if q[0]==0 or ends_[o_[q[0]-1][m[q[0]]]].mean()>.5: lo = int(q[0])
            if q[-1]+1==len(o_) or ends_[o_[q[-1]+1][m[q[-1]]]].mean()>.5: hi = int(q[-1])
        r = self.role(name); s = dict(R="_right",L="_left").get(name[-1],"") if name[-2:] in ("_R","_L") else ""
        at = lambda k: self.joints[k+s][1] if k+s in self.joints else np.mean([self.joints[k+e][1] for e in ("_right","_left")]) if k+"_right" in self.joints else self.joints.get(k,[0,None])[1]
        top,low = lo,hi; hold = self.within(name)
        if r.get("from") and self.covered(name,0,lo) and at(r["from"]) is not None:
            # A sleeve begins at the top of the shoulder and not at its joint.
            top = at(r["from"]); first = [v for n,v in hold.items() if n.startswith("body_upper_arm")] if r["from"]=="shoulder" else []
            if first: top = min(v.line(1)[np.flatnonzero((v.v>.5).any((1,2)))[0]] for v in first)
        if r["shape"]=="hair" and hold and self.covered(name,0,lo):
            top = min(v.line(1)[np.flatnonzero((v.v>.5).any((1,2)))[0]] for v in hold.values())-self.gap
        if r.get("to") and self.covered(name,1,hi) and at(r["to"]) is not None: low = at(r["to"])
        return min(lo,int(top)),max(hi,int(low)),lo

    def covered(self, name, end, row):
        """Whether an end lies under another part that can be taken off. Only then may there be more of it than is drawn."""
        sheet = self.sheet; votes = []
        for v in sheet.views():
            n = self.sideways(name) if v=="side" else name
            if n is None or not sheet.seen(v,n): continue
            o = sheet.owner[v]; m = o==sheet.id[n]; unit_ = self.unit_of(n)
            # What an ornament hides says nothing: it is not yet known what the ornament sits on.
            loose = np.array([False]+[self.role(k)["unit"]=="@host" for k in sheet.names])
            over = np.array([False]+[bool(h) and not l and self.unit_of(k)!=unit_ for h,k,l in zip(sheet.hides[:,sheet.id[n]-1],sheet.names,loose[1:])])
            r = np.flatnonzero(m.any(1)); near = max(3,len(r)//10)
            if abs((r[0] if end==0 else r[-1])-row)>near: continue # In this view something else ends the part.
            for c in np.flatnonzero((m[r[0]:r[0]+near] if end==0 else m[r[-1]+1-near:r[-1]+1]).any(0)):
                q = np.flatnonzero(m[:,c]); y = q[0]-1 if end==0 else q[-1]+1
                if 0<=y<len(o) and not loose[o[y,c]]: votes.append(over[o[y,c]])
        return bool(votes) and np.mean(votes)>.5

    def sections(self, name, ys, hold, flare):
        side = self.sideways(name)
        sheet = self.sheet; pad = self.gap
        none = np.full(len(ys),np.nan)
        both = [edge(sheet,("front","back"),name,ys,k,True) for k in (0,1)]+[edge(sheet,("side",),side,ys,k,True) if side else (none,none) for k in (0,1)]
        e,least = [q[0] for q in both],[q[1] for q in both]
        got = []
        for v in hold.values():
            full = v.v>.5
            Y,Z,X = v.line(1),v.line(2),v.line(0)
            for i in np.flatnonzero(full.any((1,2))):
                a = np.flatnonzero(full[i].any(0)); b = np.flatnonzero(full[i].any(1)); got.append((Y[i],X[a[0]],X[a[-1]],Z[b[0]],Z[b[-1]]))
        need = None
        if got:
            got = np.array(got); need = []
            for k,f,start in ((1,np.minimum,np.inf),(2,np.maximum,-np.inf),(3,np.minimum,np.inf),(4,np.maximum,-np.inf)):
                q = np.full(len(ys),start); i = np.clip(np.rint(got[:,0]-ys[0]).astype(int),0,len(ys)-1)
                ok = (got[:,0]>=ys[0]-1)&(got[:,0]<=ys[-1]+1); f.at(q,i[ok],got[ok,k])
                have = np.isfinite(q); need.append(np.interp(ys,ys[have],q[have]) if have.any() else None)
            if any(q is None for q in need): need = None
        out = []
        for k,q in enumerate(e):
            sign = 1 if k%2 else -1; known = np.isfinite(q)
            if flare and known.any():
                # Below its widest place an open garment does not turn inward. Its hem is cut there, by the views.
                # Only its lower half counts: above that the widest place can be the shoulders.
                i = len(q)//2+np.nanargmax(sign*q[len(q)//2:]) if np.isfinite(q[len(q)//2:]).any() else np.nanargmax(sign*q); q = q.copy(); q[i:] = q[i]; known[i:] = True
            ends = [None,None]
            if need is not None: ends = [need[k][0]+sign*pad,need[k][-1]+sign*pad]
            full = fill_gaps(ys.astype(float),np.nan_to_num(q),known,ends) if known.any() else None
            m = np.isfinite(least[k])&~known
            if full is not None: full[m] = (np.maximum if sign>0 else np.minimum)(full[m],least[k][m])
            out.append(full)
            self.notes.setdefault(name,{}).setdefault("edges_seen",{})[("left","right","back","front")[k]] = round(float(known.mean()),2)
        for a,b in ((0,1),(2,3)):
            other = (2,3) if a==0 else (0,1)
            for k,sign in ((a,-1),(b,1)):
                if out[k] is not None: continue
                if need is not None: out[k] = need[k]+sign*pad
                elif out[other[0]] is not None and out[other[1]] is not None:
                    c = 0. if a==0 else self.middle; out[k] = c+sign*(out[other[1]]-out[other[0]])/2
                else: raise ValueError(f"{name}: no view shows its width")
        if need is not None and self.role(name)["shape"]=="hair":
            # Where a hat hides the outline of the hair, there is at least the head with hair on it.
            out = [np.where(np.isfinite(e[k]),q,(np.minimum if k%2==0 else np.maximum)(q,need[k]+(pad if k%2 else -pad))) for k,q in enumerate(out)]
        out = [smooth(q,np.clip(len(ys)/40,1,4)) for q in out]
        for a,b in ((0,1),(2,3)):
            m = (out[a]+out[b])/2; h = np.maximum((out[b]-out[a])/2,self.step); out[a],out[b] = m-h,m+h
        return out

    def grid(self, low, high):
        low,high = np.asarray(low,float),np.asarray(high,float)
        h = max(1.,(np.prod(high-low)/CELLS)**(1/3))
        return Volume(low,high,h)

    def planes(self, names, p, which=(0,1)):
        """The height of the upper and lower edge of a ring, fitted through these edges in all views, each at its depth.
        Both lean and bend alike: y = a*x+b*z+d*z*z+c, returned as (a, b, d, c of each). None if too little is seen."""
        sheet = self.sheet; ids = [sheet.id[n] for n in names]; ends = [[],[]]; ahead = [[],[]]
        for v in sheet.views():
            o = sheet.owner[v]; m = np.isin(o,ids); over = np.r_[False,sheet.hides[:,np.array(ids)-1].all(1)]; over[ids] = False
            if not m.any(): continue
            sign = dict(front=1,back=-1,side=-sheet.facing)[v]; deep = solid.depth_map(p,o.shape,sheet,v,sign)
            for c in np.flatnonzero(m.any(0)):
                r = np.flatnonzero(m[:,c]); a = sheet.across(v,c+.5)
                for j,(y,q,i) in enumerate(((r[0],r[0]-1,r[0]),(r[-1]+1,r[-1]+1,r[-1]))):
                    if j not in which or not 0<=q<len(o) or over[o[q,c]] or not np.isfinite(deep[i,c]): continue
                    if j==1 and o[q,c]==0 and self.names("brim") and which==(1,): continue # A hanging tip, not the foot.
                    z = sign*deep[i,c]; ends[j].append((z,a,y) if v=="side" else (a,z,y)); ahead[j].append(v=="front")
        if min(len(ends[j]) for j in which)<12: return None
        q = np.array(sum((ends[j] for j in which),[]),float); g = np.repeat(np.arange(len(which)),[len(ends[j]) for j in which])
        A = np.c_[q[:,:2],q[:,1]**2,np.eye(len(which))[g]]; w = np.ones(len(q))
        for _ in range(20): # Each step trusts the points that lie far off less.
            f,*_ = np.linalg.lstsq(A*w[:,None],q[:,2]*w,rcond=None); w = 1/np.sqrt(np.maximum(abs(A@f-q[:,2]),.5))
        # The height of the ring and its lean across are those of the front. The other views tell how it runs in depth.
        k = np.concatenate([ahead[j] for j in which]).astype(bool)
        if min((g[k]==i).sum() for i in range(len(which)))>=12:
            B = np.c_[A[k,0],A[k,3:]]; y = q[k,2]-A[k,1:3]@f[1:3]; w = np.ones(len(y))
            for _ in range(20):
                t,*_ = np.linalg.lstsq(B*w[:,None],y*w,rcond=None); w = 1/np.sqrt(np.maximum(abs(B@t-y),.5))
            f = np.r_[t[0],f[1:3],t[1:]]
        return f

    def foot_at(self, x, z): return self.foot[0]*x+self.foot[1]*z+self.foot[2]*z*z+self.foot[3]

    def level(self, name, p):
        """The two slanted edges of a band, as the stretch of surface between them."""
        f = self.planes([name],p)
        if f is None: return None
        def between(p):
            lean = p[:,0]*f[0]+p[:,2]*f[1]+p[:,2]**2*f[2]; ok = (p[:,1]>=lean+f[3])&(p[:,1]<=lean+f[4])
            if self.role(self.host(name))["shape"]=="crown": ok &= p[:,1]<=self.foot_at(p[:,0],p[:,2])-2 # The hat ends there.
            return ok
        return between

    def settle(self, name, v, ends, past=True):
        """The place of a part is decided. Its points are laid once the places of all parts are."""
        self.places[name] = v,ends,past

    def lay(self, name, v, ends, past=True):
        """Every drawn pixel of the part becomes a point where it is drawn, with the color it has there. Only the one
        coordinate its view cannot show is taken from the placed shape. What no view draws is laid on that shape."""
        sheet = self.sheet; P,N,C = [],[],[]; q,m = v.surface(self.step,where=ends) if isinstance(v,solid.Volume) else v; drawn,shown = np.zeros((2,len(q)),bool)
        for view in sheet.views():
            s = self.sideways(name) if view=="side" else name
            if s is None or not sheet.seen(view,s): continue
            own = sheet.owner[view]==sheet.id[s]; side = view=="side"; k = 0 if side else 2; rim = (view=="front")&(sheet.solid[view]<=2*self.step) # The outline of the figure is laid from its own pixels.
            for sign in ((1,-1) if side and not name.endswith(("_R","_L")) else (dict(R=-1,L=1)[name[-1]],) if side else (1 if view=="front" else -1,)):
                deep = solid.depth_map(q,own.shape,sheet,view,sign); have = np.isfinite(deep)
                if not (have&own).any(): continue
                # A strand or a hem that reaches past the placed shape goes on at the depth of the nearest place on it.
                _,(j,i) = nd.distance_transform_edt(~have,return_indices=True); full = np.where(have,deep,0)[j,i]; full = nd.gaussian_filter(full,1.)
                # What covers something lies outside of it.
                bed = self.beneath(name,own.shape,view,sign); full = np.where(np.isfinite(bed),np.maximum(full,bed+self.gap),full)
                dy,dx = np.gradient(full); flat = np.hypot(dy,dx)<=1 # Steeper than this another view sees it better.
                r,c = np.arange(self.step/2,own.shape[0],self.step),np.arange(self.step/2,own.shape[1],self.step)
                y,x = (g.ravel() for g in np.meshgrid(r,c,indexing="ij")); a,b = np.floor(y).astype(int),np.floor(x).astype(int)
                on = own[a,b]&np.where(have[a,b],flat[a,b]|rim[a,b],past); y,x = y[on],x[on]; get = lambda t: nd.map_coordinates(t,[y-.5,x-.5],order=1,mode="nearest")
                d = sign*get(full); u = sheet.across(view,x); way = 1 if view=="front" else -1 if view=="back" else sheet.facing
                p = np.stack([d,y,u] if side else [u,y,d],-1); gx,gy = get(dx)*way,get(dy)
                n = np.stack([np.full(len(y),float(sign)),-gy,-gx] if side else [-gx,-gy,np.full(len(y),float(sign))],-1)
                if side and sheet.seen("front",name):
                    ahead = unit(n)[:,2]; turn = np.clip((1-ahead)/.5,0,1); wrong = (ahead>0)&(sheet.look(sheet.field("front",name),"front",p)<-(sheet.stray()+self.gap)*turn-.5)
                    p[wrong,0] = self.across_front(name,p[wrong,0],p[wrong,1],sign)
                P.append(p); N.append(unit(n)); C.append(solid.paint(sheet,name,p,unit(n),self.line,(view,),s))
                xx,yy = sheet.place(view,q); a,b = np.clip(np.floor(yy).astype(int),0,own.shape[0]-1),np.clip(np.floor(xx).astype(int),0,own.shape[1]-1)
                here = own[a,b]&(sign*q[:,k]>deep[a,b]-self.gap); shown |= here&(rim[a,b]|(sign*m[:,k]>.5)); drawn |= here&flat[a,b]
        rest = ~drawn if ends is None else ~drawn&(shown|self.unseen(name,q,m)) # Without ends the shape is already just the part.
        if rest.any(): P.append(q[rest]); N.append(m[rest]); C.append(self.paint(name,q[rest],m[rest]))
        P = self.in_front(name,np.vstack(P),True)
        self.put(name,P,np.vstack(N),np.vstack(C),drawn=round(1-float(rest.mean()),2))

    def in_front(self, name, p, placed=False):
        """Nothing lies where the front view shows the background, and what is covered there stays a gap inside of the
        outline. Such a place, taken from another view, moves to the nearest one the part can have in front, so the
        outline of the figure is the one drawn in front."""
        sheet = self.sheet; o = sheet.owner["front"]; room = sheet.solid["front"]
        skin = np.isin(o,[sheet.id[n] for n in sheet.skin])
        bare = name.startswith("body_"); own = skin if bare else o==sheet.id[name]
        inside_ = own|((o>0)&(room>self.gap*(2 if bare else 1))); may = inside_ if bare or not sheet.seen("front",name) else inside_&sheet.allowed("front",name)
        if not may.any(): return p
        x,y = sheet.place("front",p); r,c = np.floor(y).astype(int),np.floor(x).astype(int); h,w = o.shape
        out = (r<0)|(c<0)|(r>=h)|(c>=w); r,c = r.clip(0,h-1),c.clip(0,w-1); out |= ~inside_[r,c]
        # Where the front view shows another part, this one may lie behind it but not before it.
        if placed and sheet.seen("front",name): # Only once every part has its place.
            free = sheet.allowed("front",name); out |= ~free[r,c]&(p[:,2]>self.showing()[r,c]-self.gap)
        if not out.any(): return p
        _,(j,i) = nd.distance_transform_edt(~may,return_indices=True); p = p.copy(); r,c = r[out],c[out]
        # Height and depth are what the side view measured, so the place moves sideways. Only where the part has no
        # place in that row does it move to the nearest one at all.
        col = np.arange(w)[None]; left = np.maximum.accumulate(np.where(may,col,-9*w),1)[r,c]; right = np.minimum.accumulate(np.where(may,col,9*w)[:,::-1],1)[:,::-1][r,c]
        near = np.where(c-left<=right-c,left,right); row = may.any(1)[r]
        p[out,0] = sheet.across("front",np.where(row,near,i[r,c])+.5); p[out,1] = np.where(row,p[out,1],j[r,c]+.5)
        return p

    def showing(self):
        """How far forward the part that the front view shows lies, at every pixel. Endless where it has no place yet."""
        if self.shown_at is None:
            o = self.sheet.owner["front"]; self.shown_at = np.full(o.shape,np.inf)
            for n in self.sheet.names:
                k = n if n in self.solids else "body_"+n; m = o==self.sheet.id[n]
                if not m.any() or k not in self.solids: continue
                if k not in self.crusts: self.crusts[k] = self.solids[k].surface(self.step,where=self.spans.get(k))[0]
                d = solid.depth_map(self.crusts[k],o.shape,self.sheet,"front",1); ok = m&np.isfinite(d); self.shown_at[ok] = d[ok]
        return self.shown_at

    def across_front(self, name, x, y, sign):
        """The side view does not show how far to the left or right a place is. Where the front view shows that the part
        is not there, the place moves to the nearest one in the same row where the part can be."""
        may = self.sheet.field("front",name)>0; x = x.copy(); row = np.clip(np.floor(y).astype(int),0,len(may)-1); at = self.sheet.across("front",np.arange(may.shape[1])+.5)
        for i in np.unique(row):
            k = np.flatnonzero(row==i); there = at[may[i]&(sign*at>=0)]
            if len(there): x[k] = there[abs(there[None]-x[k][:,None]).argmin(1)]
        return x

    def beneath(self, name, shape, view, sign):
        """How far the placed things that this part covers reach toward a view, at every pixel."""
        out = np.full(shape,-np.inf); inner = dict(self.within(name))
        if self.role(name)["on"]=="head" and "face" in self.solids: inner["face"] = self.solids["face"]
        for n,v in inner.items():
            if n not in self.crusts: self.crusts[n] = v.surface(self.step,where=self.spans.get(n))[0]
            out = np.maximum(out,solid.depth_map(self.crusts[n],shape,self.sheet,view,sign))
        return out

    def unseen(self, name, p, n):
        """Where a part goes on without being drawn: another part lies over it, or it lies behind the part itself.
        What faces a view, or is nearest to it, must be drawn there. If it is not, the part has ended."""
        sheet = self.sheet; out = np.ones(len(p),bool); edge_ = sheet.stray()+self.gap
        n = unit(n*[1,0,1]) # All views look level, so a place that faces up or down is judged by the way it leans.
        for view in sheet.views():
            s = self.sideways(name) if view=="side" else name
            if s is None or not sheet.seen(view,s): continue
            k = 0 if view=="side" else 2; shape = sheet.owner[view].shape; x,y = sheet.place(view,p)
            r,c = np.clip(np.floor(y).astype(int),0,shape[0]-1),np.clip(np.floor(x).astype(int),0,shape[1]-1)
            # Straight on the view is exact. The more a place turns away, the more the views may differ about it.
            room = sheet.look(sheet.field(view,s),view,p)
            for sign in ((1,-1) if view=="side" else (1 if view=="front" else -1,)):
                near = sign*p[:,k]>solid.depth_map(p,shape,sheet,view,sign)[r,c]-self.gap
                out &= ~(near|(sign*n[:,k]>0))|(room>-edge_*np.clip((1-sign*n[:,k])/.5,0,1)-.5)
        return out

    def openings(self, name):
        """Per view, where a part that may be open shows what lies inside it. Signed distance in pixels, positive in the opening."""
        sheet = self.sheet; out = {}; inner = [n for n in sheet.names if n in self.within(name) or self.role(n).get("skin") or n=="face"]
        for v in sheet.views():
            s = self.sideways(name) if v=="side" else name
            if s is None or not sheet.seen(v,s): continue
            own = sheet.owner[v]==sheet.id[s]; seen = np.isin(sheet.owner[v],[sheet.id[n] for n in inner if self.role(n)["layer"]<self.role(name)["layer"] or self.role(n).get("skin")])
            r = np.flatnonzero(own.any(1)); seen[:r[0]] = False; seen[r[-1]+1:] = False
            # A drawn line lies between two parts. What is thinner than that is no opening.
            seen = nd.binary_opening(seen,iterations=max(1,round(self.line/2)))
            if seen.any(): out[v] = nd.gaussian_filter(nd.distance_transform_edt(seen)-nd.distance_transform_edt(~seen),1.)
        return out

    def part_open(self, name, v):
        """The sections of a part that may be open are not closed ovals: they end where the views show the opening."""
        X,Y,Z = v.line(0),v.line(1),v.line(2)
        for view,far in self.openings(name).items():
            side = view=="side"; q = Z if side else X; y,a = np.meshgrid(Y,q,indexing="ij"); p = np.stack([0*a,y,a] if side else [a,y,0*a],-1)
            hole = np.clip(.5+self.sheet.look(far,view,p)/(2*v.h),0,1).astype(np.float32);
            if side: v.v *= 1-hole[:,:,None]; continue
            # Front and back only open the half that faces them.
            full = v.v>.5; mid = np.array([np.mean(Z[np.flatnonzero(m.any(1))[[0,-1]]]) if m.any() else self.middle for m in full])
            turn = np.clip(.5+(1 if view=="front" else -1)*(Z[None]-mid[:,None])/(2*v.h),0,1)
            v.v *= 1-hole[:,None,:]*turn[:,:,None]

    def layered(self, name, flare=False, grow=None, plain=False, open_ends=False):
        top,low,seen = self.rows(name); ys = np.arange(top,low+1)
        hold = self.within(name); pad = self.gap if grow is None else grow
        if plain:
            # A band lies on the one thing it is wound around, not on what is below that.
            host = self.host(name); hold = {host:self.solids[host]}
        x0,x1,z0,z1 = self.sections(name,ys,hold,flare) if not plain else (None,)*4
        m = 6+pad
        if plain:
            q = [(v.low,v.low+v.h*(np.array(v.v.shape)[[2,0,1]]-1)) for v in hold.values()]
            lo = np.min([a for a,_ in q],0); hi = np.max([b for _,b in q],0); lo[1],hi[1] = top,low
        else: lo,hi = np.array([x0.min(),top,z0.min()]),np.array([x1.max(),low,z1.max()])
        beyond = 4 if open_ends else 0
        v = self.grid(lo-m,hi+m)
        if not plain: oval(v,np.r_[ys[0]-beyond,ys,ys[-1]+beyond],*(np.r_[q[0],q,q[-1]] for q in (x0,x1,z0,z1)))
        shut = not self.role(name).get("open"); half = len(ys)//2
        shut = not self.role(name).get("open")
        box = np.zeros_like(v.v); keep = v.v; v.v = box
        for s in hold.values(): v.add(s,pad)
        if not plain and "torso" in self.role(name)["covers"]:
            # The ends of the shoulders lie under the cloth of the trunk, also where the arm itself does not.
            for n in ("body_upper_arm_R","body_upper_arm_L"):
                if n in self.solids and n not in hold: v.add(self.solids[n],pad)
        Y = v.line(1); v.v[(Y<top-beyond)|(Y>low+beyond)] = 0
        # What is held may only push the shape out where it already is, not sprout from it as a limb of its own.
        if not plain:
            near = nd.distance_transform_edt(keep<.5)*v.h if keep.any() else np.inf
            v.v = np.where(near<4*pad,v.v,0)
        v.v = np.maximum(v.v,keep)
        self.spans[name] = lambda p: (p[:,1]>top+pad)&(p[:,1]<low-pad)
        self.solids[name] = v
        if not shut: self.part_open(name,v)
        if flare: self.hem(name,seen,low)
        ends = lambda p: (p[:,1]>top-.5)&(p[:,1]<low+1.5)
        if plain: ends = self.level(name,v.surface(self.step)[0]) or ends
        return v,ends

    def hem(self, name, top, low):
        """An open hem drawn a little from above hangs lower in the middle of every view than at both ends. It is one
        level hem. The colors, such as a stripe along it, are then read at the same share of the way down."""
        sheet = self.sheet; curve = {}
        for v in sheet.views():
            if not sheet.seen(v,name): continue
            m = sheet.owner[v]==sheet.id[name]; m = m&(np.arange(len(m))[:,None]>(top+low)/2); c = np.flatnonzero(m.any(0))
            y = len(m)-1-m[::-1][:,c].argmax(0)+1.
            c,y = c[nd.minimum_filter1d(y,5)>low-(low-top)/4],y[nd.minimum_filter1d(y,5)>low-(low-top)/4]
            if len(c)<8: return
            y = nd.gaussian_filter1d(y,len(c)/40,mode="nearest"); k = len(c)//8
            if np.median(y[len(c)//2-k:len(c)//2+k])-max(y[:k].mean(),y[-k:].mean())<=sheet.slack: return
            curve[v] = c+.5,y
        sheet.hems[name] = lambda v,x,y: top+(y-top)*(np.interp(x,*curve[v])-top)/(low+1-top) if v in curve else y

    def paint(self, name, p, n, only=None):
        return solid.paint(self.sheet,name,p,n,self.line,only,self.sideways(name))

    def clothes(self, name):
        shape = self.role(name)["shape"]
        self.settle(name,*self.layered(name,flare=shape=="wrap",open_ends=shape in ("wrap","band"),plain=shape=="band"))

    # ---- the head

    def head(self):
        sheet = self.sheet; limb = self.shapes["head"]["own"][0]
        a,b = np.asarray(limb["a"],float),np.asarray(limb["b"],float)
        t = np.asarray(limb["t"]); Y = a[1]+t*(b[1]-a[1])
        cx,cz = a[0]+np.asarray(limb["cu"]),a[2]+np.asarray(limb["cv"])
        w,d = np.asarray(limb["w"]),np.asarray(limb["d"])
        top = Y[0]-limb["cap"][0] if "cap" in limb else Y[0]
        chin = self.joints["chin"][1]
        ys = np.arange(int(np.floor(top)),int(round(chin))+1)
        full = lambda q: np.interp(ys,Y,q)
        dome = np.sqrt(np.clip(1-np.clip((Y[0]-ys)/max(Y[0]-top,1),0,1)**2,0,1))
        W,D,X,Z = full(w)*dome,full(d)*dome,full(cx),full(cz)
        # Where the drawing shows the outline of the face it replaces the usual one.
        def blend(seen, usual):
            k = np.isfinite(seen)
            if k.sum()<3: return usual
            off = np.interp(ys,ys[k],nd.gaussian_filter1d((seen-usual)[k],2,mode="nearest")); fade = np.where(ys<ys[k][0],np.exp(-((ys[k][0]-ys)/(.25*len(ys)))**2),1)
            return usual+off*fade
        # A face has two like halves. Where hair hides one edge, the other tells how wide it is there, and the skin
        # that still shows on the hidden side is the least it can be.
        (l,l_least),(g_,g_least) = (edge(sheet,("front",),"face",ys,k,True) for k in (0,1))
        left,right = X-l,g_-X; left,right = np.where(np.isfinite(left),left,right),np.where(np.isfinite(right),right,left)
        x0,x1 = blend(X-left,X-W),blend(X+right,X+W)
        x0,x1 = np.fmin(x0,np.where(np.isfinite(l),np.nan,l_least)),np.fmax(x1,np.where(np.isfinite(g_),np.nan,g_least))
        half = np.maximum((x1-x0)/2,.5); X = (x0+x1)/2
        seen,least = edge(sheet,("side",),"face",ys,1,True)
        # Hair hides the forehead, but the skin that shows beside it is a lower bound for how far it comes forward.
        front = np.fmax(blend(seen,Z+D),np.where(np.isfinite(seen),np.nan,least))
        # The nose is narrow. The face without it is the smooth line under the profile.
        plain = np.minimum(front,nd.gaussian_filter1d(nd.grey_opening(front,max(3,len(ys)//6)),len(ys)/24,mode="nearest"))
        bump = front-plain; wide = max((bump>bump.max()/2).sum()/2,2.)
        back = Z-D
        neckline = self.joints["skull"][1]
        # Behind the jaw there is no head, only the neck.
        k = np.clip((ys-neckline)/max(chin-neckline,1),0,1); back = back+(plain-back)*.6*k**2
        power = self.roundness(ys,X,half,plain,(plain+back)/2)
        v = self.grid([x0.min()-6,ys[0]-4,back.min()-6],[x1.max()+6,ys[-1]+4,front.max()+8])
        gx,gz = v.line(0),v.line(2)
        for i,y in enumerate(v.line(1)):
            if y<ys[0] or y>ys[-1]: continue
            g = lambda q: float(np.interp(y,ys,q))
            u = (gx-g(X))/g(half); c = (g(plain)+g(back))/2; h = max((g(plain)-g(back))/2,.5)
            s = ((gz-c)/h)[:,None]; pw = np.where(s>0,power,2.)
            ahead = g(bump)*np.exp(-((gx-g(X))/wide)**2) # The nose, which stands out in the middle only.
            s = np.where(s>0,(gz[:,None]-c)/(h+ahead)[None],s)
            r = (abs(u)[None]**pw+abs(s)**pw)**(1/pw)
            v.v[i] = np.clip(.5+(1-r)*min(g(half),h)/(2*v.h),0,1)
        self.solids["face"] = v
        # The eyes and the mouth are the smallest things on the figure, so the face has points twice as close.
        fine = self.step/2; p,n = v.surface(fine,1.5)
        # Eyes, brows and mouth are drawn for the front view. The side view may only color what the front cannot see.
        ink = sheet.ink("front","face",self.line); rgb = solid.paint(sheet,"face",p,n,self.line,("front",))
        box,full_,own = ink; x,y = sheet.place("front",p)
        # Under the hair the face has the color of skin. The drawn colors end where the face does, with its shades fading out.
        shows = nd.map_coordinates(nd.gaussian_filter(own.astype(float),2*self.line),[y-.5,x-.5],order=1)
        t = np.clip(n[:,2:]/.3,0,1)*np.clip((shows-.25)/.5,0,1)[:,None]; rgb = rgb*t+self.skin*(1-t)
        at = [y-.5,x-.5]; soft = nd.gaussian_filter(own.astype(float),1.)
        k = nd.map_coordinates(soft,at,order=1)*np.clip((n[:,2]-.3)/.3,0,1)
        pic = np.stack([nd.map_coordinates(sheet.image["front"][...,c],at,order=1,mode="nearest") for c in range(3)],-1)
        near = nd.distance_transform_edt(own); k *= np.clip((nd.map_coordinates(near,at,order=1)-self.line-1)/1.5,0,1) # The line around the face is no color of its skin.
        rgb = rgb*(1-k[:,None])+pic*k[:,None]
        self.put("face",p,n,rgb,power=round(float(power),2)); self.parts["face"]["step"] = fine
        self.face = dict(ys=ys,X=X,half=half,front=plain,back=back)

    def roundness(self, ys, X, half, front, mid):
        """How flat the face is: the iris is seen in both views, and only one curve runs through that place."""
        a,b = (self.marks.get(v,{}).get("eye") for v in ("front","side"))
        if not a or not b: return 2.
        q = []
        for x,y in a:
            z = max(b,key=lambda e:e[0])[0]
            g = lambda t: float(np.interp(y,ys,t))
            u = abs(x-g(X))/g(half); s = (z-g(mid))/(g(front)-g(mid))
            if not (0<u<1 and 0<s<1): continue
            f = lambda p: u**p+s**p-1
            lo,hi = 1.2,8.
            if f(lo)*f(hi)>0: q.append(lo if abs(f(lo))<abs(f(hi)) else hi); continue
            for _ in range(40):
                m = (lo+hi)/2; lo,hi = (m,hi) if f(m)>0 else (lo,m)
            q.append(lo)
        return float(np.clip(np.mean(q),2.,8.)) if q else 2.

    def ear(self, name):
        s = self.sideways(name)
        if s is None: return
        mask = self.sheet.owner["side"]==self.sheet.id[s]
        lab,k = nd.label(mask); mask = lab==1+np.argmax(np.bincount(lab.ravel())[1:])
        y,x = np.nonzero(mask); z = self.sheet.across("side",x+.5)
        sign = -1 if name.endswith("_R") else 1
        p,n = solid.inflate(self.sheet,"side",mask,0.,self.step,flat=.5); thick = float(abs(p[:,0]).max())
        # Its front edge sits on the placed face. How far its back edge stands out is seen from the front.
        face = sign*solid.depth_map(self.solids["face"].surface(self.step)[0],mask.shape,self.sheet,"side",sign); bed = face[mask&np.isfinite(face)]
        if not len(bed): raise ValueError(f"{name}: it does not lie on the face")
        root = sign*float(np.median(bed[abs(bed)>=np.median(abs(bed))])); tip = root
        if self.sheet.seen("front",name):
            col = self.sheet.across("front",np.nonzero(self.sheet.owner["front"]==self.sheet.id[name])[1]+.5)
            tip = max(root,float((sign*col).max())-thick)
        k = np.clip((z.max()-p[:,2])/max(np.ptp(z),1),0,1); p[:,0] = sign*(root+(tip-root)*k+p[:,0]); n[:,0] *= sign
        self.put(name,self.in_front(name,p),n,solid.paint(self.sheet,s,p,n,self.line,("side",)))

    def hand(self, name):
        """The side view shows the back of the hand with its fingers, the front view its thickness and the thumb."""
        sheet = self.sheet; s = self.sideways(name)
        if not sheet.seen("front",name) or s is None: raise ValueError(f"{name}: needs the front and the side view")
        big = lambda m: (lambda lab:lab==1+np.argmax(np.bincount(lab.ravel())[1:]))(nd.label(m)[0])
        flat = big(sheet.owner["side"]==sheet.id[s]); edgewise = big(sheet.owner["front"]==sheet.id[name])
        fy = np.flatnonzero(edgewise.any(1)); sy = np.flatnonzero(flat.any(1))
        r,_ = solid.radius(edgewise)
        thumb_side = 1 if name.endswith("_R") else -1
        mid,thick = [],[]
        for y in fy:
            e = np.flatnonzero(edgewise[y]); q = np.split(e,np.flatnonzero(np.diff(e)>1)+1)
            # The thumb points toward the body, the fingers hang on the outside.
            q = q[0] if thumb_side>0 else q[-1]
            c = sheet.across("front",np.array([q[0],q[-1]+1.])); mid.append(c.mean()); thick.append(abs(c[1]-c[0])/2)
        mid,thick = np.array(mid),np.array(thick)
        # The wrist tells how thick the hand is where the thumb makes the row wider.
        cap = np.median(thick[-len(thick)//2:]); extra = np.maximum(thick-cap,0)
        outer = mid-thumb_side*thick; thick = np.minimum(thick,cap); mid = outer+thumb_side*thick
        ys = np.arange(flat.shape[0])+.5
        scale = lambda y: fy[0]+(y-sy[0])/(sy[-1]-sy[0])*(fy[-1]-fy[0])
        centre = np.tile(np.interp(scale(ys),fy,nd.gaussian_filter1d(mid,3,mode="nearest"))[:,None],(1,flat.shape[1]))
        p,n = solid.inflate(sheet,"side",flat,0.,self.step,thick=float(np.median(thick)))
        sign = -1 if name.endswith("_R") else 1
        look = p.copy(); p[:,1] = scale(p[:,1])
        m = np.interp(p[:,1],fy,nd.gaussian_filter1d(mid,3,mode="nearest")); slope = np.gradient(nd.gaussian_filter1d(mid,3,mode="nearest"))
        # The drawing shows the near hand from outside, so the other one is its mirror image.
        p[:,0] = m+(p[:,0] if sign>0 else -p[:,0]); n[:,0] *= sign; n = n.copy(); n[:,1] -= n[:,0]*np.interp(p[:,1],fy,slope); n = unit(n)
        rgb = solid.paint(sheet,s,look,n*[sign,1,1],self.line,("side",))
        t = np.clip((abs(n[:,:1])-.3)/.4,0,1); rgb = rgb*t+self.skin*(1-t) # The lines between the fingers are drawn on their back only.
        x0 = np.array([np.interp(y+.5,fy,mid) for y in range(edgewise.shape[0])])
        cols = sheet.across("front",np.arange(edgewise.shape[1])+.5)[None]
        rest = edgewise&((cols-x0[:,None])*thumb_side>np.median(thick)*.5)
        rest &= nd.binary_opening(rest,iterations=1) if rest.any() else rest
        if rest.sum()>=16:
            rest = big(rest); q = nd.binary_dilation(rest,iterations=2)&edgewise
            zs = sheet.across("side",np.nonzero(flat)[1]+.5); palm = p[p[:,1]<np.quantile(p[:,1],.5)]
            t,tn = solid.inflate(sheet,"front",q,float(np.quantile(palm[:,2],.8)),self.step)
            tc = solid.paint(sheet,name,t,tn,self.line,("front",))
            p,n,rgb = np.vstack([p,t]),np.vstack([n,tn]),np.vstack([rgb,tc])
        self.put(name,self.in_front(name,p),n,rgb)

    # ---- the hat

    def crown(self, name):
        """Rows of a hat above its brim. A tip that hangs beside it is a piece of its own in both views."""
        sheet = self.sheet; hold = self.within(name)
        top,low,_ = self.rows(name); bands = [n for n in self.names("band") if self.role(n).get("host")==base(name)]
        for n in bands: low = max(low,self.rows(n)[1])
        ys = np.arange(top,low+1); main = {k:np.full(len(ys),np.nan) for k in range(4)}; tips = {}
        wide = lambda r: r[1]-r[0]; hat = [name,*bands]
        for i,y in enumerate(ys):
            got = {}
            for v in sheet.views():
                got[v] = sorted(runs(sheet,v,hat,int(y)),key=wide,reverse=True)
            band = {v:[e for n in bands for e in runs(sheet,v,n,int(y))] for v in got}
            for v in got:
                for k in (0,1):
                    j = k+2*(v=="side")
                    if not got[v] or not got[v][0][2+k] or np.isfinite(main[j][i]): continue
                    e = got[v][0][k]
                    # Under a band the hat ends just below the surface of the band.
                    main[j][i] = e+self.gap*(1 if k==0 else -1) if any(abs(q[k]-e)<=1 for q in band[v]) else e
            for v in ("front","back"):
                if len(got.get(v,[]))>1 and len(got.get("side",[]))>1: tips.setdefault(v,[]).append((y,*got[v][1][:2],*got["side"][1][:2]))
        # Above the row where a tip parts from the hat both are one piece. Going up, each grows until it is the whole.
        tip = None; tips = max(tips.values(),key=len) if tips else []
        if len(tips)>=3:
            t = np.array(tips,float); split = int(t[0,0]); n = split-ys[0]
            box = [q[:n].copy() for q in main.values()]
            if n>2 and min(np.isfinite(q).sum() for q in box)>2:
                box = [np.interp(np.arange(n),np.flatnonzero(np.isfinite(q)),q[np.isfinite(q)]) for q in box]
                for k in range(4): main[k][:n] = box[k]
                tip = [np.r_[np.zeros(n),smooth(np.interp(np.arange(split,t[-1,0]+1),t[:,0],t[:,k]),1.)] for k in (1,2,3,4)]
                up = (split-ys[:n])/n
                for a,b in ((0,1),(2,3)):
                    far = 1 if tip[a][n]+tip[b][n]>np.nanmedian(main[a][n:n+3])+np.nanmedian(main[b][n:n+3]) else 0
                    size = box[b]-box[a]; whole_ = size[-1]
                    big = np.nanmedian((main[b]-main[a])[n:n+3])/whole_; small = (tip[b][n]-tip[a][n])/whole_
                    m,q = (size*(r+(1-r)*up) for r in (min(big,1),min(small,1)))
                    if far: main[b][:n] = box[a]+m; tip[a][:n],tip[b][:n] = box[b]-q,box[b]
                    else: main[a][:n] = box[b]-m; tip[a][:n],tip[b][:n] = box[a],box[a]+q
        out = []
        for k in range(4):
            sign = 1 if k%2 else -1; q = main[k]; known = np.isfinite(q)
            if not known.any(): raise ValueError(f"{name}: an edge is never seen")
            i = np.flatnonzero(known)[-1]; tail = known.copy(); tail[:i-len(ys)//4] = False
            j = np.flatnonzero(tail)[np.argmax(sign*q[tail])]; q = q.copy(); q[j:] = q[j]; known[j:] = True
            out.append(smooth(fill_gaps(ys.astype(float),np.nan_to_num(q),known),1.))
        every = out+(tip or [])
        lo = [min(q.min() for q in every[0::4]),top,min(q.min() for q in every[2::4])]; hi = [max(q.max() for q in every[1::4]),low,max(q.max() for q in every[3::4])]
        v = self.grid(np.array(lo)-8,np.array(hi)+8); oval(v,ys,*out)
        if tip:
            rows = ys[0]+np.arange(len(tip[0])); oval(v,rows,*tip)
            for t in np.linspace(0,1,13)[1:-1]: oval(v,ys[:n],*(a[:n]*(1-t)+b[:n]*t for a,b in zip(out,tip)))
        # The foot of the hat is slanted: measured along the lower edge of the hat and its band.
        line = self.planes(hat,v.surface(self.step)[0],(1,))
        if line is None: raise ValueError(f"{name}: its lower edge is not seen")
        self.foot = line
        Yg,Zg,Xg = v.line(1)[:,None,None],v.line(2)[None,:,None],v.line(0)[None,None]
        shell = v.v; v.v = np.zeros_like(shell)
        for s in hold.values(): v.add(s,self.gap)
        near = nd.distance_transform_edt(shell<.5)*v.h; v.v = np.maximum(shell,np.where(near<4*self.gap,v.v,0))
        # Where the hat itself, without its tip, ends there, the brim starts.
        cut = ((v.v>.5)&(abs(self.foot_at(Xg,Zg)-Yg)<=2*v.h)).any(0); lab,k = nd.label(cut)
        if not k: raise ValueError(f"{name}: it does not reach its lower edge")
        zz,xx = np.nonzero(lab==1+np.argmax(np.bincount(lab.ravel())[1:])); xx,zz = v.line(0)[xx],v.line(2)[zz]
        cx,cz = (xx.min()+xx.max())/2,(zz.min()+zz.max())/2; wx,wz = max(np.ptp(xx)/2,1),max(np.ptp(zz)/2,1)
        h = np.linspace(-np.pi,np.pi,721)[:-1]; turn = np.arctan2((zz-cz)/wz,(xx-cx)/wx); far = np.hypot((zz-cz)/wz,(xx-cx)/wx)
        reach = np.zeros(72); np.maximum.at(reach,np.clip(((turn+np.pi)/(2*np.pi)*72).astype(int),0,71),far)
        reach = np.interp(h,-np.pi+(np.arange(72)+.5)*2*np.pi/72,nd.gaussian_filter1d(reach,1,mode="wrap"),period=2*np.pi)
        self.ring = np.stack([cx+wx*reach*np.cos(h),0*h,cz+wz*reach*np.sin(h)],-1); self.ring_mid = np.array([cx,0,cz])
        self.solids[name] = v
        self.spans[name] = lambda p: p[:,1]<self.foot_at(p[:,0],p[:,2])-self.gap
        self.settle(name,v,lambda p: p[:,1]<=self.foot_at(p[:,0],p[:,2]))

    def brim(self, name):
        sheet = self.sheet
        X = {}
        for v in ("back","front"):
            if not sheet.seen(v,name): continue
            o = sheet.owner[v]; lab,_ = nd.label(o==sheet.id[name]); size = np.bincount(lab.ravel())[1:]
            m = np.isin(lab,1+np.flatnonzero(size>.02*size.sum())); over = np.r_[False,sheet.hides[:,sheet.id[name]-1]]
            for c in np.flatnonzero(m.any(0)):
                r = np.flatnonzero(m[:,c]); x = float(sheet.across(v,c+.5)); k = round(x)
                a,b = X.setdefault(k,[np.nan,np.nan])
                for j,(y,q) in enumerate(((r[0],r[0]-1),(r[-1]+1,r[-1]+1))):
                    if 0<=q<o.shape[0] and o[q,c]==0:
                        X[k][j] = y # The front comes last and decides. The back fills in what the front hides.
            # The near edge in front runs before the crown, so what lies above it is hat and not background.
            if v=="front":
                for c in np.flatnonzero(m.any(0)):
                    y = np.flatnonzero(m[:,c])[0]; k = round(float(sheet.across(v,c+.5)))
                    if o[y-1,c]>0 and self.role(sheet.names[o[y-1,c]-1])["shape"] in ("crown","band"): X[k][0] = y
        k = np.array(sorted(X)); e = np.array([X[i] for i in k])
        for j in (0,1):
            ok = np.isfinite(e[:,j])
            if ok.sum()<3: raise ValueError(f"{name}: its edge is not seen")
            e[:,j] = smooth(np.interp(k,k[ok],e[ok,j]),max(1,len(k)/100))
        t,b = e.T
        loop = np.r_[np.c_[k,t],np.c_[k,b][::-1]].astype(float)
        yy,xx = np.nonzero(sheet.owner["side"]==sheet.id[name]); zz = sheet.across("side",xx+.5)
        zf,zb = zz.max(),zz.min(); yf,yb = np.median(yy[zz>zf-4]),np.median(yy[zz<zb+4])
        flip = yf>yb
        lo,hi = loop[:,1].min(),loop[:,1].max()
        z = np.interp(loop[:,1],[lo,hi],[zb,zf] if flip else [zf,zb]); y = loop[:,1]
        outer = np.c_[loop[:,0],y,z]
        h = np.linspace(-np.pi,np.pi,721)[:-1]
        mid = self.ring_mid; ring = self.ring.copy(); ring[:,1] = self.foot_at(ring[:,0],ring[:,2])
        ang = np.arctan2((outer[:,2]-mid[2])/(zf-zb),(outer[:,0]-mid[0])/(k[-1]-k[0])); o = np.argsort(ang)
        edge_ = np.stack([nd.gaussian_filter1d(np.interp(h,ang[o],outer[o,i],period=2*np.pi),4,mode="wrap") for i in range(3)],-1)
        wide = np.linalg.norm(edge_-ring,axis=1).max(); s = np.linspace(-.03,1,int(wide*1.5))[:,None,None]
        g = ring+(edge_-ring)*s
        du,dv = np.gradient(g,axis=0),(np.roll(g,-1,1)-np.roll(g,1,1))/2
        n = unit(np.cross(du,dv)); n = np.where(n[...,1:2]>0,-n,n)
        thick = self.step*np.sqrt(np.clip(1-np.clip((s*wide-wide+3)/3,0,1)**2,0,1))
        out = []
        for side in (1,-1): out.append(thin((g+n*side*thick).reshape(-1,3),(n*side).reshape(-1,3),self.step))
        p,n = np.vstack([q for q,_ in out]),np.vstack([q for _,q in out])
        self.settle(name,(p,n),None,past=False) # Its edge was measured in the views, so nothing goes on past it.

    # ---- hair

    def hair(self, name):
        self.settle(name,*self.layered(name,open_ends=True))

    # ---- small things on others

    def outermost(self, view, chosen=None):
        """The nearest point of all built parts at every pixel of a view, and which part it belongs to."""
        o = self.sheet.owner[view]; k = 0 if view=="side" else 2; sign = dict(front=1,back=-1,side=-self.sheet.facing)[view]
        deep,who = np.full(o.shape,-np.inf),np.zeros(o.shape,int)
        names = list(self.parts); size = max(1,int(np.ceil(self.step)))
        for i,n in enumerate(names):
            if chosen and not chosen(n): continue
            d = solid.depth_map(self.parts[n]["p"],o.shape,self.sheet,view,sign); m = d>deep; deep[m] = d[m]; who[m] = i+1
        return deep*sign,who,names

    def ornaments(self):
        """Each drawn piece is made once, from the view that shows most of it."""
        sheet = self.sheet; found = []
        for n in self.names("ornament"):
            for v in sheet.views():
                lab,k = nd.label(sheet.owner[v]==sheet.id[n],np.ones((3,3)))
                for j in range(1,k+1):
                    m = lab==j; y = np.flatnonzero(m.any(1))
                    if m.sum()>=12: found.append((int(m.sum()),n,v,m,y[0],y[-1]+1))
        used = []
        for s,n,v,m,a,b in sorted(found,key=lambda q:-q[0]):
            # The same piece appears at the same height in another view. Front and back cannot show the same one.
            # Whatever it was called there: a piece already built that lies where this one is drawn is the same thing.
            yy,xx = np.nonzero(m); cx,size = xx.mean()+.5,max(np.ptp(xx),b-a); same = False
            for key,view in used:
                if view==v or {v,view}=={"front","back"}: continue
                q = self.parts[key]["p"]; px,py = sheet.place(v,q)
                if min(b,py.max())-max(a,py.min())>.5*min(b-a,np.ptp(py)) and abs(np.median(px)-cx)<size: same = True
            if same: continue
            deep,who,names = self.outermost(v,lambda k: self.role(k)["on"]!="prop" and (v!="side" or self.role(k)["on"]!="arm") if not k.startswith("body_") else True)
            ok = m&np.isfinite(deep)
            if not ok.any(): raise ValueError(f"{n}: nothing lies under it")
            ids = np.bincount(who[ok]); host = names[np.argmax(ids[1:])] if ids[1:].any() else None
            if host: ok &= who==names.index(host)+1
            if host in self.solids:
                # It rests on the placed shape, not on single points, which may go on past that shape at an edge.
                bed = solid.depth_map(self.solids[host].surface(self.step,where=self.spans.get(host))[0],m.shape,sheet,v,1 if v=="front" else -1 if v=="back" else -sheet.facing)*(1 if v=="front" else -1 if v=="back" else -sheet.facing)
                if (m&np.isfinite(bed)).sum()>=12: deep = bed; ok = m&np.isfinite(bed)
            measured = None; y,x = np.nonzero(ok); A = np.c_[y,x,np.ones(len(y))]; c,*_ = np.linalg.lstsq(A,deep[ok],rcond=None)
            # The side view shows how a piece on the front leans. That is measured, the slope below it is a guess.
            if v!="side" and "side" in sheet.owner and sheet.seen("side",n):
                lab,k_ = nd.label(sheet.owner["side"]==sheet.id[n],np.ones((3,3)))
                for i in range(1,k_+1):
                    yy,xx = np.nonzero(lab==i); z = sheet.across("side",xx+.5); g = np.median(deep[ok])
                    if min(yy.max(),b)-max(yy.min(),a)<.5*(b-a) or abs(np.median(z)-g)>b-a: continue
                    rows_ = np.unique(yy); mid = np.array([z[yy==t].mean() for t in rows_]); lean = np.polyfit(rows_,mid,1)[0]
                    c = np.array([lean,c[1],0.]); on = np.median(deep[ok]-c[0]*y-c[1]*x)
                    c[2] = on; seat = np.median(z)-c[0]*np.median(yy)-c[1]*np.median(x); measured = seat-on
            yy,xx = np.indices(m.shape); flat = c[0]*yy+c[1]*xx+c[2]; sign = dict(front=1,back=-1,side=-sheet.facing)[v]
            # It lies on its host everywhere, so the plane under it is moved out to the highest place.
            out = float(np.quantile(sign*(deep-flat)[ok],.95)); r = float(solid.radius(m)[0].max())
            p,q = solid.inflate(sheet,v,m,flat+sign*(max(out,0)+.35*r if measured is None else max(sign*measured,.35*r)),self.step,flat=.6)
            rgb = solid.paint(sheet,n,p,q,self.line,(v,))
            key = f"{n}.{len(used)+1}"; used.append((key,v))
            self.parts[key] = dict(p=p,n=q,rgb=rgb,host=host); self.notes[key] = dict(host=host,view=v,splats=len(p))
            if v=="side" and self.role(n)["on"] in ("leg","arm"):
                # The far limb carries the same one, mirrored.
                other = twin(host) if host else None
                if other in self.parts:
                    near = -sheet.facing; mirror = p*[-1,1,1]
                    shift = [np.median(self.parts[k]["p"][:,0]) for k in (host,other)]; mirror[:,0] = shift[1]-(p[:,0]-shift[0])
                    self.parts[key+"m"] = dict(p=mirror,n=q*[-1,1,1],rgb=rgb,host=other)

    def unit_of(self, n):
        if n.startswith("body_"): return "body"
        r = self.role(n.split(".")[0]); u = r["unit"]
        if u=="@host": return self.unit_of(self.parts[n]["host"])
        if u.startswith("@"):
            for k in u[1:].split("|"):
                if k in {base(q) for q in self.sheet.names}: return self.roles[k]["unit"]
        return u

    def run(self):
        steps = [(self.role(n)["layer"],n) for n in self.sheet.names if self.shown(n)]
        self.middle = float(self.shapes["torso"]["own"][0]["a"][2])
        self.head()
        for _,n in sorted(steps):
            s = self.role(n)["shape"]
            if s in ("wrap","limb","shoe"): self.clothes(n)
            elif s=="ear": self.ear(n)
            elif s=="hand": self.hand(n)
            elif s=="hair": self.hair(n)
        for n in self.names("crown"): self.crown(n)
        for n in self.names("brim"): self.brim(n)
        for n in self.names("band"): self.clothes(n)
        for n,place in self.places.items(): self.lay(n,*place)
        self.ornaments()
        return self.parts


def item(owner, image, names, step, line):
    """Something drawn once, on its own. It is as thick as it is wide, everywhere."""
    sheet = solid.Sheet({"front":image},{"front":owner},names,{"front":dict(origin=float(np.nonzero(owner)[1].mean()))},np.zeros((len(names),)*2,bool))
    out = {}
    for i,n in enumerate(names):
        m = owner==i+1
        if m.sum()<12: continue
        p,q = solid.inflate(sheet,"front",m,0.,step); out[n] = dict(p=p,n=q,rgb=solid.paint(sheet,n,p,q,line))
    return out
