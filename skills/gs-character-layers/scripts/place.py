"""Logical placement: from owned pixels and joints to parts with a side, an axis, inner parts and a body.

Nothing is read from the drawing here that the measurement did not already decide, and nothing is built.
"""
import numpy as np
from scipy import ndimage as nd
import solid
import form
import branch
import rim
from solid import edge,fill_gaps,smooth,unit
from relate import base,twin,inside,bands_of,brims,NARROW,SIDES
from shared.bones import axes as bone_axes,ends as bone_ends





def body_config(names, roles, table, points, frame, step, build):
    """Which measured part tells what about the hidden body. Follows from the chains the parts belong to."""
    from skeleton import outline
    shown = lambda n,v:n in table and v in table[n]["visible"]
    cover = lambda chain,s=None:[n for n in names if chain in roles[base(n)]["covers"] and shown(n,"front")
                                 and (s is None or n[-2:] not in ("_R","_L") or n.endswith(s))]
    cfg = dict(build=build,step=step,frame=frame,head="face",inside={},girth={},depth={},feet={})
    # The slope of the shoulders ends at the bare neck, above the collar.
    cfg["inside"]["torso"] = cover("torso")+[n for n in ("neck",) if cover("torso") and shown(n,"front")]; cfg["inside"]["hips"] = cover("torso")
    for s in SIDES:
        # The shoulder can lie under the cloth of the trunk, where the seam of the sleeve sits lower.
        arm = cover("arm","_"+s); leg = cover("leg","_"+s)
        if arm: cfg["inside"]["upper_arm_"+s] = arm+[n for n in cover("torso") if n not in arm]; cfg["inside"]["forearm_"+s] = arm+[n for n in ("hand_"+s,) if shown(n,"front")]
        if leg: cfg["inside"]["thigh_"+s] = leg; cfg["inside"]["shin_"+s] = leg
        shoe = [n for n in names if roles[base(n)].get("foot") and n.endswith("_"+s) and shown(n,"front")]
        if shoe: cfg["feet"]["foot_"+s] = shoe
        # Tights lie on the skin. They tell how thick the shin is, where both edges show. Trousers do not.
        tight = [n for n in names if roles[base(n)]["shape"]=="tube" and not roles[base(n)].get("foot") and roles[base(n)]["on"]=="leg" and tapers(table[n],points,n[-2:]) and n.endswith("_"+s) and shown(n,"front")]
        if tight:
            n = min(tight,key=lambda n:roles[base(n)]["layer"]); ys = [r[0] for r in table[n]["visible"]["front"]]
            knee,ankle = points["knee_"+dict(R="right",L="left")[s]][1],points["ankle_"+dict(R="right",L="left")[s]][1]
            y = [max(min(ys),knee),min(max(ys),ankle)]
            cfg["girth"]["shin_"+s] = dict(id=n,layers=[n],y=[float(q) for q in y])
        for joint,chain in (("wrist","arm"),("knee","leg")):
            at = points[joint+"_"+dict(R="right",L="left")[s]][1]; best = None
            for n in names:
                if roles[base(n)]["on"]!=chain or not shown(n,"side"): continue
                ys = np.array([r[0] for r in table[n]["visible"]["side"]]); far = max(ys.min()-at,at-ys.max(),0)
                if best is None or (far,ys.max()-ys.min())<best[:2]: best = far,ys.max()-ys.min(),n
            # Both arms and both legs hang alike in a design drawing, and the side view shows only the near one.
            if best: cfg["depth"][joint+"_"+dict(R="right",L="left")[s]] = best[2]
    if shown("neck","front"): cfg["girth"]["neck"] = dict(id="neck",y=neck_rows(table,"front"))
    # A width counts only where both of its edges are seen. skeleton.py needs three of them.
    from skeleton import outline
    whole = lambda g: sum(np.isfinite(e).all() and ("y" not in g or g["y"][0]<=y<=g["y"][1]) for y,e in outline(table,[g["id"]],"front",g.get("y")).items())
    cfg["girth"] = {k:g for k,g in cfg["girth"].items() if whole(g)>=3}
    return cfg


def tapers(row, points, side):
    """Cloth that lies on the leg follows the calf: it is narrower at the ankle than between knee and ankle. Loose cloth
    hangs straight or gets wider."""
    s = dict(_R="right",_L="left")[side]; knee,ankle = points["knee_"+s][1],points["ankle_"+s][1]
    q = {y:b-a for y,a,b in row["visible"].get("front",[]) if knee<=y<=ankle}
    if len(q)<2: return False # One width has no slope.
    y = np.array(sorted(q)); w = np.array([q[i] for i in y],float); return bool(np.polyfit(y,w,1)[0]<0)


def fit_body(table, names, roles, points, axes, frame, step, build, unit=None):
    """table: from table_of. unit: the raster of the pose model. The joints were evened out and measured since, so it can no longer be read off them."""
    import skeleton
    from skeleton import outline
    cfg = body_config(names,roles,table,points,frame,step,build)
    shows = sum(np.isfinite(q[1]) for q in outline(table,["face"],"side").values()) if "side" in table["face"]["visible"] else 0
    if shows<3:
        # Hair or a hat covers the profile. The outermost skin that shows, or else half the width of the face, tells how far it comes forward.
        d = table["face"]; d["hidden"]["side"] = []
        if "side" not in d["visible"]:
            c,way = d["side_axis"] or (0.,1); d["side_axis"] = [c,way]; d["visible"]["side"] = [[y,c-(b-a)/2,c+(b-a)/2] for y,a,b in d["visible"]["front"]]
    read_ = skeleton.grid
    try:
        if unit: skeleton.grid = lambda points: unit
        rows,shapes,report,problems = skeleton.fit(cfg,table,points)
    finally: skeleton.grid = read_
    drawn_neck(shapes,table); neck_shows(shapes,table); far_limbs(shapes,axes,report)
    return cfg,shapes,report,problems


def far_limbs(shapes, axes, report):
    """The side view shows one arm and one leg. The far ones lie as deep as these, joint by joint."""
    if "side" not in axes: return
    near,far = ("_L","_R") if axes["side"].get("facing",-1)<0 else ("_R","_L"); swap = []
    for n in ("upper_arm","forearm","hand","thigh","shin","foot"):
        if n+near not in shapes or n+far not in shapes: continue
        for k,l in zip(shapes[n+near]["own"],shapes[n+far]["own"]):
            if len(shapes[n+near]["own"])!=len(shapes[n+far]["own"]): break
            swap.append((l,dict(l,a=[*l["a"][:2],k["a"][2]],b=[*l["b"][:2],k["b"][2]])))
    new = lambda l: next((q for o,q in swap if np.array_equal(o["a"],l["a"]) and np.array_equal(o["b"],l["b"])),l)
    for s in shapes.values(): s["own"] = [new(l) for l in s["own"]]; s["near"] = [new(l) for l in s.get("near",[])]
    side = dict(_L="_left",_R="_right")
    for n,q in report["joints"].items():
        if n.endswith(side[far]) and n.replace(side[far],side[near]) in report["joints"]: q["final"] = [*q["final"][:2],report["joints"][n.replace(side[far],side[near])]["final"][2]]


def neck_rows(table, view):
    """[first, last] row of the neck alone. Where its outline bends most, away from the neck, the shoulders begin."""
    q = {}
    for y,a,b in table["neck"]["visible"][view]: q[y] = (min(a,q[y][0]),max(b,q[y][1])) if y in q else (a,b)
    y = np.array(sorted(q)); w = nd.gaussian_filter1d(np.array([np.ptp(q[k]) for k in y],float),1.,mode="nearest"); i = int(w.argmin()); w = w[i:]
    return [int(y[0]),int(y[len(y)-1-int(np.argmax((np.linspace(w[0],w[-1],len(w))-w)[::-1]))])]


def drawn_neck(shapes, table):
    """A bare neck needs no guess: where both of its edges show, its place and thickness are those of the drawing."""
    from skeleton import outline
    if "neck" not in table: return
    limb = shapes["neck"]["own"][0]; a,b = np.asarray(limb["a"],float),np.asarray(limb["b"],float); t = np.asarray(limb["t"],float); y = a[1]+t*(b[1]-a[1])
    for view,axis,c,w in (("front",0,"cu","w"),("side",2,"cv","d")):
        if view not in table["neck"]["visible"]: continue
        last = neck_rows(table,"front" if "front" in table["neck"]["visible"] else view)[1]; e = {k:q for k,q in outline(table,["neck"],view).items() if np.isfinite(q).all() and q[1]>q[0] and k<=last}
        if not e: continue
        k = np.array(sorted(e)); q = np.array([e[i] for i in k],float); mid,half = q.mean(1),np.ptp(q,axis=1)/2
        bone = a[axis]+(y-a[1])/(b[1]-a[1])*(b[axis]-a[axis])
        limb[c] = (np.interp(y,k,nd.gaussian_filter1d(mid,2,mode="nearest"))-bone).round(3).tolist(); limb[w] = np.interp(y,k,nd.gaussian_filter1d(half,2,mode="nearest")).round(3).tolist()
    for s in shapes.values():
        # The neighbours melt into the neck as it is now.
        s["near"] = [limb if l["a"]==limb["a"] and l["b"]==limb["b"] else l for l in s["near"]]


def neck_shows(shapes, table):
    """Down to where the neck is as wide as it is drawn: the last row that shows both of its edges, or two thirds of its length."""
    from skeleton import outline
    limb = shapes["neck"]["own"][0]; top,low = limb["a"][1],limb["b"][1]
    both = [k for k,q in outline(table,["neck"],"front").items() if np.isfinite(q).all()] if "front" in table.get("neck",{}).get("visible",{}) else []
    shapes["neck"]["shows"] = float(max(both) if both else top+(low-top)*2/3)


def root_of_neck(shapes):
    """The neck grows wider into the shoulders: its sections go over evenly into the first one of the trunk, as that is under the clothes.
    A round end of the trunk would stand around the neck like a ring."""
    limb,trunk = shapes["neck"]["own"][0],shapes["torso"]["own"][0]; old = np.asarray(limb["t"],float); t = np.linspace(old[0],old[-1],max(len(old),int(abs(limb["b"][1]-limb["a"][1]))+1)); y = limb["a"][1]+t*(limb["b"][1]-limb["a"][1])
    # A shoulder rises to the neck no steeper than it comes in, so the way down is at least as long as the step is wide.
    slope = max(trunk[q][0]-np.interp(shapes["neck"]["shows"],y,np.interp(t,old,limb[q])) for q in ("w","d")); start = min(shapes["neck"]["shows"],y[-1]-max(slope,1.))
    # It arrives there as steep as the trunk goes on. If it came in level, there would be a ledge around the root of the neck.
    way = max(y[-1]-start,1.); k = np.clip((y-start)/way,0,1); fall = np.asarray(trunk["a"])[1]+np.asarray(trunk["t"],float)*(trunk["b"][1]-trunk["a"][1]); new = {}
    for q in ("w","d","cu","cv"):
        on = np.interp(np.minimum(y,start),y,np.interp(t,old,limb[q])); goes = (np.interp(fall[0]+way,fall,trunk[q])-trunk[q][0]); most = 3*abs(trunk[q][0]-on[-1]); goes = np.clip(goes,-most,most) # Steeper than that a cubic curve would swing past its ends.
        new[q] = on+(trunk[q][0]-on)*k*k*(3-2*k)+goes*k*k*(k-1)
    was = [dict(limb),dict(trunk)]; limb.update(t=t.tolist(),**{q:v.tolist() for q,v in new.items()})
    # The trunk goes on upward with the very same sections, so that the two lie in one another and neither ends on the skin.
    up = (y>=start)&(y<y[-1]-.5); A,B,C,D = (np.asarray(q,float) for q in (trunk["a"],trunk["b"],limb["a"],limb["b"])); far = bone_ends(trunk)[1]; h = (y[up]-A[1])/(B[1]-A[1]); rows = dict(w=new["w"][up],d=new["d"][up])
    for q,i in (("cu",0),("cv",2)): rows[q] = C[i]+t[up]*(D[i]-C[i])+new[q][up]-(A[i]+h*(B[i]-A[i]))
    trunk.update({q:[*v.tolist(),*trunk[q]] for q,v in rows.items()},t=[*h.tolist(),*trunk["t"]],cap=[float(min(rows["w"][0],rows["d"][0])) if up.any() else 1.,float(far)])
    for s in shapes.values(): s["near"] = [next((n for n,q in zip((limb,trunk),was) if np.array_equal(l["a"],q["a"]) and np.array_equal(l["b"],q["b"])),l) for l in s.get("near",[])]


def slope_of_shoulders(shapes, room=None):
    """The trapezius runs from the side of the neck down to the tip of the shoulder. Without it the trunk goes straight up beside the neck and
    stands on the shoulders like a step. Between these two places the outline is the straight line, or where the clothes leave less room than that,
    the widest line inside of them that only bends outward. room: half the width the clothes leave, for every pixel row."""
    trunk = shapes["torso"]["own"][0]; arms = [shapes[n]["own"][0] for n in ("upper_arm_R","upper_arm_L") if n in shapes]
    if not arms: return
    old = np.asarray(trunk["t"],float); a,b = np.asarray(trunk["a"],float),np.asarray(trunk["b"],float); t = np.linspace(old[0],old[-1],max(len(old),int(abs((old[-1]-old[0])*(b[1]-a[1])))+1)); y = a[1]+t*(b[1]-a[1]); row = {k:np.interp(t,old,trunk[k]) for k in ("w","d","cu","cv")}
    out = float(np.mean([abs(l["a"][0]) for l in arms])); top = float(np.mean([l["a"][1]-bone_ends(l)[0] for l in arms])); start = float(shapes["neck"]["shows"]); slim = float(np.interp(start,y,row["w"]))
    was = dict(trunk); q = np.arange(start,max(top,start+1)+.5); line = np.interp(q,[start,max(top,start+1)],[slim,out]); hull = []
    if room is not None: line[1:-1] = np.minimum(line,np.interp(q,np.arange(len(room))+.5,room)-shapes["torso"]["blend"]*np.log(2))[1:-1] # Where the neck and the trunk lie in one another, the skin that flows over both stands out by that much more.
    for e in zip(q,line):
        while len(hull)>1 and (hull[-1][1]-hull[-2][1])*(e[0]-hull[-2][0])>=(e[1]-hull[-2][1])*(hull[-1][0]-hull[-2][0]): hull.pop()
        hull.append(e)
    # Down to the tip of the shoulder that line is the outline, for the trunk and for the root of the neck inside of it. From there to the armpit
    # the arm goes on, and the trunk comes back to its own width evenly. All at once it would leave a ledge across the chest.
    hull = np.array(hull).T; pit = max(l["a"][1]+bone_ends(l)[0] for l in arms); k = np.clip((y-top)/max(pit-top,1.),0,1); k = k*k*(3-2*k)
    row["w"] = np.where(y<start,row["w"],np.where(y<=top,np.interp(y,*hull),np.maximum(row["w"],out+(row["w"]-out)*k)))
    limb = shapes["neck"]["own"][0]; y_ = limb["a"][1]+np.asarray(limb["t"],float)*(limb["b"][1]-limb["a"][1]); before = dict(limb); limb["w"] = np.where(y_<start,limb["w"],np.interp(y_,*hull)).tolist()
    for e in shapes.values(): e["near"] = [limb if np.array_equal(l["a"],before["a"]) and np.array_equal(l["b"],before["b"]) else l for l in e.get("near",[])]
    trunk.update(t=t.tolist(),**{q:v.tolist() for q,v in row.items()})
    for q in shapes.values(): q["near"] = [trunk if np.array_equal(l["a"],was["a"]) and np.array_equal(l["b"],was["b"]) else l for l in q.get("near",[])]


class Placer:
    """Settles the shape of every part, from the inside out, and hands over its surface. No splat is laid here.

    A part is first a volume that already keeps clear of what lies inside of it and stays inside of what lies over it.
    So nothing has to be pushed, cut or left out once its surface has been read off."""
    def __init__(self, sheet, roles, shapes, joints, marks, step, line, slim=None, clear=None, features=None, tables=None):
        self.sheet,self.roles,self.shapes,self.joints,self.marks,self.step,self.line = sheet,roles,shapes,joints,marks,step,line
        self.brows = {}
        self.solids,self.parts,self.notes,self.forms = {},{},{},{}; self.fixed = set(); self.mirrored = {}; self.hats,self.slim,self.strands,self.features = {},slim or {},{},features or {}
        sheet.skin = [n for n in sheet.names if roles[base(n)].get("skin") or n=="face"]
        brims(sheet,roles)
        self.clear = {n:max(float(q),step) for n,q in (clear or {}).items()}
        self.gap = min(self.clear.values(),default=max(line,step)) # Every step in an outline is the cloth and the air under it. The least of them comes closest to the cloth alone. Where the drawing shows no cloth edge over what it covers: the thinnest thing it shows, its line.
        self.ends = {} # Measured: what lies beyond both ends of every part.
        self.columns,self.rims = {},{} # Measured: both ends of every part column by column, and where its foot comes out from under a plate.
        self.tables = {} if tables is None else tables # Measured: see gauge.tables.
        self.may_ = {}; self.lines = {} # Measured: the lines every part begins and ends at.
        self.over_ = {}; self.middle = float(shapes["torso"]["own"][0]["a"][2])
        self.body()

    def own(self, view, name):
        """The outline of a part in a view. It is empty where the view does not show the part."""
        m = self.told("shape",view,name); return np.zeros(self.told("figure",view).shape,bool) if m is None else m
    def told(self, kind, view, name="all"):
        """What was measured of a part in a view. None if that view does not show it."""
        return self.tables.get(f"{view}/{kind}/{name}")
    def allowed(self, view, name):
        """Where a view lets a part lie. Over the head a brim is the near half: the hair goes on below it."""
        far = self.told("brim",view,name); skull = self.sheet.skull.get(view) if view!="side" else None
        return self.told("may",view,name)&~(far if skull is None else far&~skull)
    def may(self, view, name):
        """Signed distance in pixels to that place, positive inside."""
        key = view,name,view in self.sheet.skull
        if key not in self.may_: self.may_[key] = solid.evened(self.allowed(view,name),self.line)
        return self.may_[key]
    def stray(self):
        """How far two views usually disagree about the same edge."""
        return float(self.told("stray","all"))
    def role(self, n): return self.roles[base(n.split(".")[0])]
    def names(self, shape): return sorted([n for n in self.sheet.names if self.role(n)["shape"]==shape and self.shown(n)],key=lambda n:self.role(n)["layer"])
    def shown(self, n): return any(self.sheet.seen(v,n) for v in self.sheet.views())
    def gap_of(self, n):
        """How far this part keeps from what it covers: as measured on it, or else as usual in this drawing. A hem that stands out tells nothing about the cloth above it."""
        return min(self.clear.get(n,self.gap),self.gap)

    def put(self, name, q, color, fine=None, **note):
        """The one place where the values of a part become its solid and its surface, with a color for every corner. The corners are as close as the pixels, so no drawn color is lost.
        A splat is round and reaches out over the surface by about two spacings. Shapes with narrow ends and gaps get half the spacing, or that would fill them."""
        if fine is None: fine = .5 if name.split(".")[0] in self.sheet.names and self.role(name)["shape"] in NARROW else 1.
        fill,worn,skin = form.KINDS[q["kind"]]; have = self.sheet,self.line,self.step; v = fill(q,*have) if fill else None
        if worn: self.solids[name] = v
        m = skin(q,v,*have)
        if not len(m["f"]): raise ValueError(name+": nothing is left between its measured ends")
        m = form.refined(m,self.step*fine); self.parts[name] = dict(m,rgb=np.clip(color(m["p"],m["n"]),0,255),step=self.step*fine); self.notes.setdefault(name,{}).update(note)
        if q.get("faced"): self.parts[name].update(form.faced({k:self.parts[name][k] for k in ("p","n","f")},*q["faced"]))
        if q.get("moved") is not None: self.notes[name]["front_strands_moved_back"] = round(q["moved"],3)

    # ---- the body

    def room_in(self, view):
        """Where a view leaves room for the body: inside of the clothes, and where skin is drawn."""
        return np.any([self.body_room(k,view) for k in self.shapes if k not in ("cranium","head")],axis=0)|self.told("skin",view)

    def half_room(self):
        """Half the width of that room around the middle of the figure in front, for every pixel row. Rows without any clothes set no limit."""
        room = self.room_in("front"); x = self.sheet.across("front",np.arange(room.shape[1])+.5); far = np.where(room,np.inf,abs(x)[None])
        side = [np.where(room.any(1),far[:,k].min(1,initial=np.inf),np.inf) for k in (x<0,x>=0)]; return np.minimum(*side)

    def body(self):
        # The face is lit from the front. Its most usual color is that of the skin.
        self.skin = self.told("usual","front","face")
        self.bare = [n for n in self.sheet.names if self.role(n)["shape"]=="skin" and self.shown(n)]
        self.drawn_limbs(); self.confine(); self.drawn_limbs(); root_of_neck(self.shapes); slope_of_shoulders(self.shapes,self.half_room()) # What makes the hidden part narrower does not change the part that shows.
        inner = {}
        for view in ("front","side"):
            if view not in self.sheet.views(): continue
            room = self.room_in(view)
            head_ = np.arange(len(room))[:,None]<self.joints["chin"][1]; inner[view] = solid.signed(room|head_)+(0. if view=="front" else self.stray())
        limbs = {n:self.limb(n) for n in self.shapes if n!="cranium"}; push = self.narrowed(limbs,inner)
        for n,q in limbs.items():
            if not q["drawn"]: self.put("body_"+n,dict(q,push=push),self.bare_color) # A hand that shows in no view is still there, with the shape the body table gives it.

    def limb(self, n):
        """What the skin of a limb is made of: its own sections, those of its neighbours, and how softly they flow into each other."""
        shape = self.shapes[n]; own = shape["own"]; near,blend = list(shape.get("near",[])),float(shape["blend"]); same = lambda l,k: np.array_equal(l["a"],k["a"]) and np.array_equal(l["b"],k["b"]); skull = self.shapes["head"]["own"]
        # The two legs meet each other below the hips. So the neighbours of a neighbour count as well, and every limb sees the same skin at a joint.
        for k,q in self.shapes.items():
            if k not in (n,"head","cranium") and any(same(l,e) for l in q["own"] for e in shape.get("near",[])): near += [l for l in q.get("near",[]) if not any(same(l,e) for e in [*own,*near,*skull])]
        if n=="neck": near = [l for l in near if not any(same(l,k) for k in skull)] # The neck goes on up into the head. The jaw of that is drawn, and not where the usual one is.
        wide = max(max(np.max(l["w"])+np.max(np.abs(l["cu"])),np.max(l["d"])+np.max(np.abs(l["cv"])),*l.get("cap",[0])) for l in own); drawn = n=="head" or n.startswith("hand") and n in self.sheet.id and self.shown(n)
        return dict(kind="limb",own=own,near=near,blend=blend,low=np.min([np.minimum(l["a"],l["b"]) for l in own],0),high=np.max([np.maximum(l["a"],l["b"]) for l in own],0),wide=wide,drawn=drawn,kept={},**({"floor":shape["floor"]} if "floor" in shape else {}))

    def narrowed(self, limbs, inner):
        """Where limbs flow into each other the skin stands out further than either. Seen in a view it may still not reach out of the clothes.
        What does is taken back together with all that is around it, so that the body keeps its own soft form and gets no print of a collar or a hem. Returns how far, per view."""
        push = {}
        for turn in range(8):
            own = {}; more = False
            for n,q in limbs.items(): self.solids["body_"+n],own[n] = form.limb(q,push,self.sheet) # What the clothes go around is the same form that is drawn.
            if turn+1==8: break
            for view,room in inner.items():
                body_ = np.zeros(room.shape,bool)
                for n,m in own.items():
                    if n.startswith(("head","hand")): continue
                    v = self.solids["body_"+n]; Y,A = np.nonzero(m.any(2 if view=="side" else 1)); q = np.stack([0*Y,v.line(1)[Y],v.line(2)[A]] if view=="side" else [v.line(0)[A],v.line(1)[Y],0*Y],1); x,y = self.sheet.place(view,q); r,c = np.floor(y).astype(int),np.floor(x).astype(int); ok = (r>=0)&(c>=0)&(r<room.shape[0])&(c<room.shape[1]); body_[r[ok],c[ok]] = True
                body_ = nd.binary_closing(body_,np.ones((3,3)),iterations=2); out_ = np.where(body_,np.maximum(-room,0),0); most = float(np.quantile(out_[out_>0],.9)) if (out_>self.step).any() else 0. # Skin that stands out by more than the distance of two splats is seen.
                if most<=self.step: continue
                size = 2*int(np.ceil(most))+1; push[view] = push.get(view,0)+nd.gaussian_filter(nd.maximum_filter(np.minimum(out_,most),size),2*most); more = True; self.notes.setdefault("body",{})["narrowed_"+view] = round(float(push[view].max()),1)
            if not more: break
        return push

    def bare_color(self, p, n):
        """Skin has the color it is drawn with where it shows, and the most usual color of the face elsewhere."""
        rgb = np.tile(self.skin,(len(p),1)).astype(float); sheet = self.sheet
        for v in ("side","back","front"):
            if v not in sheet.views(): continue
            ahead = n[:,2] if v=="front" else -n[:,2] if v=="back" else abs(n[:,0])
            for k in self.bare:
                if not sheet.seen(v,k): continue
                x,y = sheet.place(v,p); o = self.own(v,k); r,c = np.floor(y).astype(int),np.floor(x).astype(int); ok = (r>=0)&(c>=0)&(r<o.shape[0])&(c<o.shape[1])&(ahead>np.sqrt(.5)); ok[ok] = o[r[ok],c[ok]]
                if ok.any(): rgb[ok] = solid.paint(sheet,k,p[ok],n[ok],self.line,(v,))
        return rgb

    def drawn_limbs(self):
        """Arms and legs whose skin shows are as thick as they are drawn, section by section. Cloth gives the body no shape.
        From the last section that shows, the shape goes over into the estimated one toward the next joint."""
        sheet = self.sheet; changed = []; found = {}
        for name,shape in self.shapes.items():
            if name[:-2] not in ("upper_arm","forearm","thigh","shin"): continue
            for l in shape["own"]:
                a,size,e,u,w_ = bone_axes(l); old = np.asarray(l["t"],float); t = np.linspace(old[0],old[-1],max(len(old),int(np.ceil((old[-1]-old[0])*size/2))+1))
                new = dict(l,t=t.tolist(),**{k:np.interp(t,old,l[k]) for k in ("w","cu","d","cv")})
                for view,axis,half,off in (("front",u,"w","cu"),("side",w_,"d","cv")):
                    if view not in sheet.views(): continue
                    if view=="side" and name.endswith("_R" if sheet.facing<0 else "_L"): continue # The near one stands for both, below.
                    got = self.sections_of(view,name[-2:],a,size*e,axis,t,new[half],new[off])
                    if got is not None: found[name[:-2],view,name[-2:]] = got
                changed.append((name,l,new))
        for name,l,new in changed:
            t = np.asarray(new["t"])
            for view,half,off in (("front","w","cu"),("side","d","cv")):
                got = found.get((name[:-2],view,name[-2:])) or (found.get((name[:-2],view,twin(name)[-2:])) if view=="side" else None)
                if got is None: continue
                ok,scale,move = got; at = np.flatnonzero(ok); s = max(1.,self.line/2)
                scale = nd.gaussian_filter1d(np.interp(t,t[ok],scale[ok]),s,mode="nearest"); move = nd.gaussian_filter1d(np.interp(t,t[ok],move[ok]),s,mode="nearest")
                fade = np.interp(np.arange(len(t)),[-1,at[0],at[-1],len(t)],[0,1,1,0]); new[off] = new[off]*1.+move*fade; new[half] = new[half]*(1+(scale-1)*fade)
                self.notes.setdefault("body_"+name,{})[half] = f"measured in the {view} view over {round(float(ok.mean()),2)} of its length, the rest estimated toward the next joint"
            for k in ("w","cu","d","cv"): new[k] = np.asarray(new[k]).tolist()
        def swap(l): return next((n for _,q,n in changed if np.array_equal(q["a"],l["a"]) and np.array_equal(q["b"],l["b"])),l)
        for shape in self.shapes.values(): shape["own"] = [swap(l) for l in shape["own"]]; shape["near"] = [swap(l) for l in shape.get("near",[])]

    def sections_of(self, view, s, a, bone, axis, t, half, off):
        """(which sections show both edges, their width against the usual one, how far their middle is moved)."""
        sheet = self.sheet; skin = [(self.own(view,n),self.told("clear",view,n)) for n in self.bare if sheet.seen(view,n)]; h,w = self.told("figure",view).shape
        ok = np.zeros(len(t),bool); scale,move = np.ones(len(t)),np.zeros(len(t))
        for i,k in enumerate(t):
            far = np.ceil(2*half[i]+abs(off[i]))+2; reach = np.arange(-far,far+1); x,y = sheet.place(view,a+k*bone+reach[:,None]*axis); r,c = np.floor(y).astype(int),np.floor(x).astype(int)
            if (r<0).any() or (c<0).any() or (r>=h).any() or (c>=w).any(): continue
            mid = int(np.argmin(abs(reach-off[i]))); got = next(((o[r,c],q[r,c]) for o,q in skin if o[r[mid],c[mid]]),None)
            if got is None: continue
            line,real = got; j0 = j1 = mid
            while j0>0 and line[j0-1]: j0 -= 1
            while j1<len(line)-1 and line[j1+1]: j1 += 1
            if j0==0 or j1==len(line)-1 or not real[j0-1] or not real[j1+1]: continue
            wide = (reach[j1]-reach[j0]+1)/2
            if wide<=self.step: continue
            ok[i] = True; scale[i] = wide/half[i]; move[i] = (reach[j1]+reach[j0])/2-off[i]
        return (ok,scale,move) if ok.any() else None

    def confine(self):
        """Clothes tell where the body cannot be, never what shape it has. The sections keep the form that anatomy gives them.
        Only one factor for the thickness and one shift per joint are free, and both change evenly from joint to joint. The body
        gets as thick as the clothes leave room for, at most as thick as estimated and at least as the slimmest of the table."""
        from scipy.optimize import linprog
        nodes = dict(torso=("neck","waist"),hips=("waist","seat"),upper_arm=("shoulder","elbow"),forearm=("elbow","wrist"),thigh=("hip","knee"),shin=("knee","ankle"),foot=("ankle","toe"))
        sheet = self.sheet; new = {}
        for view,pick,wide,off in (("front",3,"w","cu"),("side",4,"d","cv")):
            if view not in sheet.views(): continue
            rows,least,ids = [],{},{}; limbs = []
            for name,shape in self.shapes.items():
                s = name[-2:] if name[-2:] in ("_R","_L") else ""; k = nodes.get(name.removesuffix(s) if s else name)
                if k is None: continue
                l = shape["own"][0]; ends_ = [ids.setdefault(q+s,len(ids)) for q in k]; limbs.append((name,l,ends_)); room = self.body_room(name,view)
                for i in ends_: least[i] = max(least.get(i,0.),self.slim.get(name,1.))
                rows += [(*ends_,*q) for q in self.sections_in(room,view,l,pick,wide,off,k[1]=="toe")]
            if not rows: continue
            # Per joint a factor and a shift, per section how far it stands out on either side. What stands out counts on both sides,
            # what the body loses once: a limb gets thinner where most of it has no room, not because of one dent in a hem.
            n,m = len(ids),len(rows); weigh = np.array([q[-1] for q in rows]); A,B = np.zeros((2*m+2*n,3*n+m)),np.zeros(2*m+2*n); cost = np.r_[np.zeros(2*n),2*weigh,np.full(n,1/2)]
            for i,(p,q,t,half,mid,lo,hi,much) in enumerate(rows):
                cost[p] -= much*half*(1-t); cost[q] -= much*half*t
                for j,sign,end in ((2*i,1,hi),(2*i+1,-1,-lo)): A[j,[p,q]] = half*(1-t),half*t; A[j,[n+p,n+q]] = sign*(1-t),sign*t; A[j,2*n+i] = -1; B[j] = end-sign*mid
            # The last columns are the sizes of the shifts, so that the body stays where its joints are if it fits there.
            for i in range(n): A[2*m+2*i,[n+i,2*n+m+i]] = 1,-1; A[2*m+2*i+1,[n+i,2*n+m+i]] = -1,-1
            size = max(r[3] for r in rows); best = linprog(cost,A,B,bounds=[(min(least[i],1.),1.) for i in range(n)]+[(-size,size)]*n+[(0,None)]*(m+n))
            if not best.success: self.notes.setdefault("body",{})["room_"+view] = "not solved: "+best.message; continue
            x = best.x
            for name,l,(p,q) in limbs:
                t = np.clip(np.asarray(l["t"],float),0,1); now = new.setdefault(name,(l,dict(l)))[1]; k = x[p]*(1-t)+x[q]*t
                now[wide] = (np.asarray(l[wide])*k).tolist(); now[off] = (np.asarray(l[off])+x[n+p]*(1-t)+x[n+q]*t).tolist(); self.notes.setdefault("body_"+name,{})["room_"+view] = [round(float(x[p]),2),round(float(x[q]),2)]
                if "cap" in l: now["cap"] = [float(c*k[i]) if view=="front" else now["cap"][i] for i,c in enumerate(l["cap"])]
        for view,pick,wide,off in (("front",3,"w","cu"),("side",4,"d","cv")):
            if view not in sheet.views(): continue
            # One factor for a joint leaves single places, such as the slope from the neck to the shoulder, outside of the clothes. There the
            # section gives way on that side alone, all the way: what is hidden lies inside of what hides it. A limb changes its thickness over
            # a length like its own thickness, so it gives way that evenly, and across a joint as one limb. A dent as short as a hem would be
            # the print of the clothes. The clothes stay a limit: nothing gets thicker by this.
            seen_ = {}
            for name,(l,now) in new.items():
                got = np.array(self.sections_in(self.body_room(name,view),view,now,pick,wide,off,every=True,slack=-.5))
                if len(got): k,half,mid,lo,hi,_ = got.T; seen_[name] = k,half,np.clip([lo-(mid-half),mid+half-hi],0,half*3/4)
            for name,(k,half,out_) in seen_.items():
                l,now = new[name]; s = name[-2:] if name[-2:] in ("_R","_L") else ""; first,last = nodes[name.removesuffix(s) if s else name]
                nearby = lambda want,at: next((seen_[n+s][2] for n,q in nodes.items() if n+s in seen_ and q[at]==want and "toe" not in q),out_[:,:0]) # A foot points another way than the shin.
                before,after = (nearby(first,1),nearby(last,0)) if last!="toe" else (out_[:,:0],out_[:,:0]); even = float(np.median(half))/self.step; whole = np.hstack([before,out_,after])
                low_,high_ = (nd.gaussian_filter1d(nd.maximum_filter1d(q,4*int(np.ceil(even))+1,mode="nearest"),even,mode="nearest")[before.shape[1]:before.shape[1]+len(k)] for q in whole)
                old = np.asarray(now["t"],float); t = np.unique(np.r_[old,k]); more = {q:np.interp(t,old,np.asarray(now[q],float)) for q in ("w","d","cu","cv")}; a_,b_ = np.interp(t,k,low_),np.interp(t,k,high_)
                more[wide] = more[wide]-(a_+b_)/2; more[off] = more[off]+(a_-b_)/2; now.update(t=t.tolist(),**{q:e.tolist() for q,e in more.items()}); self.notes["body_"+name]["cut_"+view] = round(float(max(low_.max(),high_.max())),1)
        for name,(l,now) in new.items():
            if name.startswith("foot") and "side" in sheet.views():
                # No other limb goes on from the toes. The whole foot gets as long as its footwear leaves room for.
                room = self.body_room(name,"side"); ax = bone_axes(now); far = np.arange(0,2*ax[1],self.step); mid = [np.interp(far/ax[1],now["t"],now[k]) for k in ("cu","cv")]
                x,y = sheet.place("side",ax[0]+far[:,None]*ax[2]+mid[0][:,None]*ax[3]+mid[1][:,None]*ax[4]); r,c = (np.clip(np.floor(q).astype(int),0,e-1) for q,e in ((y,room.shape[0]),(x,room.shape[1]))); ok = np.flatnonzero(room[r,c])
                long_ = now["t"][-1]*ax[1]+bone_ends(now)[1]
                if len(ok) and far[ok[-1]]<long_: a = np.asarray(now["a"],float); now["b"] = (a+(np.asarray(now["b"],float)-a)*far[ok[-1]]/long_).tolist()
        swap = lambda l: next((now for old,now in new.values() if old is l or np.array_equal(old["a"],l["a"]) and np.array_equal(old["b"],l["b"])),l)
        for shape in self.shapes.values(): shape["own"] = [swap(l) for l in shape["own"]]; shape["near"] = [swap(l) for l in shape.get("near",[])]

    def sections_in(self, room, view, l, pick, wide, off, free=False, every=False, slack=None):
        """[(t, half, middle, from, to)]: every section of a limb and the stretch of the room it lies in. Near a joint two limbs
        share one outline, so a section counts the less the closer to it it lies, against its own width. free: no other limb goes on from its end. The last value is that weight."""
        sheet = self.sheet; h,w = room.shape; ax = bone_axes(l); a,size,e,u = ax[0],ax[1],ax[2],ax[pick]; t = np.linspace(0,1,max(3,int(np.ceil(size/self.step))+1)); half,mid = (np.interp(t,l["t"],l[k]) for k in (wide,off)); out = []
        for k,q,m in zip(t,half,mid):
            reach = np.arange(np.floor(m-2*q),np.ceil(m+2*q)+1); x,y = sheet.place(view,a+k*size*e+reach[:,None]*u); r,c = np.floor(y).astype(int),np.floor(x).astype(int); ok = (r>=0)&(r<h)&(c>=0)&(c<w); ok[ok] = room[r[ok],c[ok]]
            lab,n = nd.label(ok); share = [((lab==j)&(abs(reach-m)<=q)).sum() for j in range(1,n+1)]
            if n and max(share): z = reach[lab==1+int(np.argmax(share))]; out.append((k,q,m,z[0],z[-1],1. if every else min((k if free else min(k,1-k))*size/q,1.)))
        if not out: return out
        # An outline is as exact as its line is wide. A step in it that is shorter than that is none.
        out = np.array(out,float); size = 2*int(np.ceil(self.line))+1; more = self.line if slack is None else slack; out[:,3] = nd.median_filter(out[:,3],size,mode="nearest")-.5-more; out[:,4] = nd.median_filter(out[:,4],size,mode="nearest")+.5+more; return out.tolist()

    def body_room(self, name, view):
        """Where a limb of the body may lie in a view: inside of what goes around it, less the thickness of all that, or where its skin shows.
        The far arm and leg have the picture of the near ones."""
        sheet = self.sheet; s = name[-2:] if name[-2:] in ("_R","_L") else ""; chain = dict(upper_arm="arm",forearm="arm",thigh="leg",shin="leg",foot="leg").get(name.removesuffix(s) if s else name,"torso")
        far = np.full(self.told("figure",view).shape,-np.inf)
        for n in sheet.names:
            r = self.role(n); e = n[-2:] if n[-2:] in ("_R","_L") else ""
            if s and e and s!=e or not (chain in r["covers"] or r.get("skin") and r["on"]==chain): continue
            k = self.sideways(n) if view=="side" else n
            if k is None or not sheet.seen(view,k): continue
            far = np.maximum(far,self.may(view,k)-(0. if r.get("skin") else self.gap_of(n)+self.layers_over(k,view)))
        return far>0 if np.isfinite(far).any() else solid.signed(self.told("figure",view))>self.gap

    def sideways(self, n):
        """Whose picture in the side view stands for this part. The near arm or leg stands for both."""
        near = "_L" if self.sheet.facing<0 else "_R"
        q = [n,twin(n)] if n.endswith(near) or twin(n)==n else [twin(n),n]
        return next((k for k in q if k in self.sheet.id and self.sheet.seen("side",k)),None)

    def within(self, name):
        """Solids this part goes around."""
        r = self.role(name); s = name[-2:] if name[-2:] in ("_R","_L") else ""
        limbs = dict(arm=["upper_arm","forearm"],leg=["thigh","shin","foot"],torso=["torso","hips","neck"],head=[])
        own = []
        for c in r["covers"]:
            for k in limbs[c]: own += ["body_"+k+e for e in ([s] if s else ["_R","_L"])] if c in ("arm","leg") else ["body_"+k]
        own = [n for n in own if n.removeprefix("body_") not in r.get("beside",[])]+inside(name,self.sheet.names,self.roles)
        return {n:self.solids[n] for n in own if n in self.solids}

    def host(self, name):
        """The part a band is wound around: the one its role names, or else the outermost it goes around."""
        h = self.role(name).get("host"); inner = self.within(name)
        q = [n for n in self.solids if base(n)==h and (n==h or n[-2:]==name[-2:])]
        if q: return q[0]
        return max(inner,key=lambda n:-1 if n.startswith("body_") else self.role(n)["layer"]) if inner else "face"

    def plan(self):
        """What is settled before anything is built: what each part goes around, its rows, and whether it may be open.
        A part that is not open is a closed shell. Views that disagree about it then change its size, never make a hole."""
        out = {}
        for n in self.sheet.names:
            r = self.role(n)
            if not self.shown(n) or r["shape"] in ("eye","attached","neck","skin"): continue
            top,low,_ = self.rows(n); out[n] = dict(around=sorted(self.within(n)),rows=[top,low],open=bool(r.get("open")),unit=self.unit_of(n))
        return out

    def rows(self, name):
        """The rows a part covers, continued under what hides it."""
        q = [self.told("rows",v,self.sideways(name) if v=="side" else name) for v in self.sheet.views()]; q = np.array([k for k in q if k is not None]); lo,hi = int(q[:,0].min()),int(q[:,1].max())
        if self.sheet.seen("front",name):
            # The front decides where a part ends: at the background, or on something the part is drawn over. The other
            # views count for an end that something hides there. What may be open, like hair, can also go on behind.
            for key in ("top","bottom"):
                row,met = self.ends["front",name,key]; hid = sum(c*(1 if q and (not self.sheet.hides["front"][self.sheet.id[name]-1,self.sheet.id[q]-1] or self.role(name).get("open")) else -1) for q,c in met.items())
                if hid<0: lo,hi = (row,hi) if key=="top" else (lo,row)
        r = self.role(name); s = dict(R="_right",L="_left").get(name[-1],"") if name[-2:] in ("_R","_L") else ""
        at = lambda k: self.joints[k+s][1] if k+s in self.joints else np.mean([self.joints[k+e][1] for e in ("_right","_left")]) if k+"_right" in self.joints else self.joints.get(k,[0,None])[1]
        top,low = lo,hi; hold = self.within(name)
        if r.get("from") and self.covered(name,0,lo) and at(r["from"]) is not None:
            # A sleeve begins at the top of the shoulder and not at its joint.
            top = at(r["from"]); first = [v for n,v in hold.items() if n.startswith("body_upper_arm")] if r["from"]=="shoulder" else []
            if first: top = min(v.line(1)[np.flatnonzero((v.v>.5).any((1,2)))[0]] for v in first)
        if r["shape"]=="strand" and hold and self.covered(name,0,lo):
            top = min(v.line(1)[np.flatnonzero((v.v>.5).any((1,2)))[0]] for v in hold.values())-self.gap_of(name)
        if r.get("to") and self.covered(name,1,hi) and at(r["to"]) is not None: low = at(r["to"])
        return min(lo,int(top)),max(hi,int(low)),lo

    def covered(self, name, end, row):
        """Whether more of the columns end under another part that can be taken off than not, in the views where the part ends at this row."""
        got = [(abs(self.ends[v,n,key][0]-row),v,n,self.ends[v,n,key][1]) for key in [("top","bottom")[end]] for v in self.sheet.views() for n in [self.sideways(name) if v=="side" else name] if (v,n,key) in self.ends]
        least = min(q[0] for q in got); hid = lambda v,n,q: q and self.sheet.hides[v][self.sheet.id[q]-1,self.sheet.id[n]-1] and self.unit_of(q)!=self.unit_of(n)
        return sum(c*(1 if hid(v,n,q) else -1) for d,v,n,met in got if d==least for q,c in met.items())>0

    def sections(self, name, ys, hold, flare):
        side = self.sideways(name)
        sheet = self.sheet; pad = self.gap_of(name)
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
                else:
                    # Every edge is covered. The outermost pixels that show are the least it can be.
                    v = "side" if a==2 else next((v for v in ("front","back") if sheet.seen(v,name)),None); s = side if v=="side" else name; c = 0. if a==0 else self.middle
                    at = sheet.across(v,np.nonzero(self.own(v,s))[1]+.5) if s and v in sheet.views() and sheet.seen(v,s) else np.array([c-pad,c+pad])
                    out[k] = np.full(len(ys),float(at.max() if sign>0 else at.min())); self.notes.setdefault(name,{})["width"] = "estimated from its outermost drawn pixels"
        if need is not None and self.role(name)["shape"]=="strand":
            # Where a hat hides the outline of the hair, there is at least the head with hair on it.
            out = [np.where(np.isfinite(e[k]),q,(np.minimum if k%2==0 else np.maximum)(q,need[k]+(pad if k%2 else -pad))) for k,q in enumerate(out)]
        out = [smooth(q,np.clip(len(ys)/40,1,4)) for q in out]
        for a,b in ((0,1),(2,3)):
            m = (out[a]+out[b])/2; h = np.maximum((out[b]-out[a])/2,self.step); out[a],out[b] = m-h,m+h
        return out

    def planes(self, names, p, which=(0,1)):
        """The height of the upper and lower edge of a ring, fitted through these edges in all views, each at its depth.
        Both lean and bend alike: y = a*x+b*z+d*z*z+c, returned as (a, b, d, c of each). None if too little is seen."""
        sheet = self.sheet; ids = [sheet.id[n] for n in names]; ends = [[],[]]; ahead = [[],[]]
        for v in sheet.views():
            q = self.columns.get((v,"+".join(names)))
            if q is None: continue
            over = np.r_[False,sheet.hides[v][:,np.array(ids)-1].all(1)]; over[ids] = False
            sign = dict(front=1,back=-1,side=-sheet.facing)[v]; deep = solid.depth_map(p,self.told("figure",v).shape,sheet,v,sign); c = q[:,0].astype(int); a = sheet.across(v,c+.5)
            for j in which:
                y,met,i = q[:,1+3*j:4+3*j].T.astype(int); z = sign*deep[i,c]; ok = (met>=0)&~over[met]&np.isfinite(z)
                if j==1 and self.names("flare") and which==(1,): ok &= met!=0 # A hanging tip, not the foot.
                ends[j] += [(z_,a_,y_) if v=="side" else (a_,z_,y_) for a_,y_,z_ in zip(a[ok],y[ok],z[ok])]; ahead[j] += [v=="front"]*int(ok.sum())
        if not all(ends[j] for j in which): return None
        q = np.array(sum((ends[j] for j in which),[]),float); g = np.repeat(np.arange(len(which)),[len(ends[j]) for j in which])
        A = np.c_[q[:,:2],q[:,1]**2,np.eye(len(which))[g]]; w = np.ones(len(q))
        for _ in range(20): # Each step trusts the points that lie far off less.
            f,*_ = np.linalg.lstsq(A*w[:,None],q[:,2]*w,rcond=None); w = 1/np.sqrt(np.maximum(abs(A@f-q[:,2]),.5))
        # The height of the ring and its lean across are those of the front. The other views tell how it runs in depth.
        k = np.concatenate([ahead[j] for j in which]).astype(bool)
        B = np.c_[A[:,0],A[:,3:]]*k[:,None]; y = (q[:,2]-A[:,1:3]@f[1:3])*k; w = np.ones(len(y)); t = np.r_[f[0],f[3:]]; y = y-B@t; d = 0*t
        for _ in range(20): d,*_ = np.linalg.lstsq(B*w[:,None],y*w,rcond=None); w = 1/np.sqrt(np.maximum(abs(B@d-y),.5))
        t = t+d; f = np.r_[t[0],f[1:3],t[1:]]
        return f

    def foot_at(self, x, z, crown):
        """The height at which this crown ends."""
        f = self.hats[crown]["foot"]; return f[0]*x+f[1]*z+f[2]*z*z+f[3]

    # ---- the room of a part, and where its surface ends

    def layers_over(self, name, view):
        """For every pixel in which this part is hidden: how much room the parts drawn over it need there."""
        if (name,view) not in self.over_:
            sheet = self.sheet; o = self.told("cover",view,name); need = np.zeros(len(sheet.names)+1); me = sheet.id[name]-1
            for i,n in enumerate(sheet.names):
                if n==name or not sheet.hides[view][i,me]: continue
                inner = set(inside(n,sheet.names,self.roles)); between = {self.role(k)["layer"]:k for k in inner if name in inside(k,sheet.names,self.roles)}
                need[i+1] = self.gap_of(n)+sum(self.gap_of(k) for k in between.values()) if name in inner else 0.
            self.over_[name,view] = need[o]
        return self.over_[name,view]

    def no_slits(self, free):
        """What is no wider than a drawn line, between the part and an opening of it, proves no gap. A gap would go through the whole depth."""
        k = max(1,round(self.line/2)); m = np.pad(free>0,2*k,mode="edge"); return np.maximum(free,solid.signed(nd.binary_closing(m,iterations=k)[2*k:-2*k,2*k:-2*k]))

    def rooms(self, name, views=("front","side")):
        """The room a part has: inside of what the front and the side view show of it, and inside of what lies over it, less
        the thickness of that. The shape is made in that room. An opening is room: the part runs behind it."""
        gaps = self.openings(name) if self.role(name).get("open") or self.role(name)["shape"]=="closed" else {}; out = []
        for view in views:
            s = self.sideways(name) if view=="side" else name
            if s is None or view not in self.sheet.views() or not self.sheet.seen(view,s): continue
            free = self.may(view,s)-self.layers_over(s,view); out.append((view,self.no_slits(np.maximum(free,gaps[view])) if view in gaps else free,self.stray() if view=="side" else 0.))
        return out

    def outline_of(self, name):
        """Per view the outline of a part, half the width of what is drawn there, and whether it is one piece in the middle of the figure."""
        each = [(v,self.sideways(name) if v=="side" else name) for v in ("front","side")]
        return [(v,self.own(v,s),self.told("round",v,s),v=="side" and not name.endswith(("_R","_L"))) for v,s in each if s is not None and self.sheet.seen(v,s)]

    def ends_of(self, name):
        """Per view where a part ends, as signed distance, and how far the views disagree."""
        each = [(v,self.sideways(name) if v=="side" else name) for v in self.sheet.views()]
        return [(v,self.may(v,s),0. if v=="front" else self.stray()) for v,s in each if s is not None and self.sheet.seen(v,s)]

    def openings(self, name):
        """Per view, where a part that may be open shows what lies inside it. Signed distance in pixels, positive in the opening."""
        got = {v:self.told("opening",v,self.sideways(name) if v=="side" else name) for v in self.sheet.views()}; return {v:q for v,q in got.items() if q is not None}

    def paint(self, name, p, n, only=None):
        return solid.paint(self.sheet,name,p,n,self.line,only,self.sideways(name))

    def lying_on(self, solid_, ys):
        """The sides of a solid at every height: left, right, back and front."""
        full = solid_.v>.5; Y,Z,X = solid_.line(1),solid_.line(2),solid_.line(0); some = np.flatnonzero(full.any((1,2))); out = []
        for q,axis in ((X,1),(Z,2)):
            m = full[some].any(axis); out += [np.interp(ys,Y[some],q[m.argmax(1)]),np.interp(ys,Y[some],q[m.shape[1]-1-m[:,::-1].argmax(1)])]
        return out

    def free(self, name, ys, cx, cz):
        """How far from its axis a part can be at most, to the left, right, back and front: as far as the views show it or something that lies over it."""
        out = []
        for view,c in (("front",cx),("side",cz)):
            s = self.sideways(name) if view=="side" else name; lo,hi = np.full(len(ys),np.inf),np.full(len(ys),np.inf)
            if s is not None and view in self.sheet.views() and self.sheet.seen(view,s):
                # In every row the stretch its own pixels lie in. What lies over it needs its own thickness there.
                i = ys.astype(int); lab = nd.label(self.allowed(view,s),[[0,0,0],[1,1,1],[0,0,0]])[0][i]; mine = np.where(self.own(view,s)[i],lab,0)
                # Where something hides all of a row, it is the stretch around the axis: the part stays inside of what lies over it there too.
                at = np.clip(np.floor(self.sheet.place(view,np.stack([0*c,ys,c] if view=="side" else [c,ys,0*c],1))[0]).astype(int),0,lab.shape[1]-1); hid = ~(mine>0).any(1); mine[hid,at[hid]] = lab[hid,at[hid]]; m = (lab>0)&np.stack([np.isin(q,k[k>0]) for q,k in zip(lab,mine)])
                some = m.any(1); first,last = m.argmax(1),m.shape[1]-1-m[:,::-1].argmax(1); need = self.layers_over(s,view)[i]; row = np.arange(len(i)); a,b = self.sheet.across(view,first+need[row,first]),self.sheet.across(view,last+1-need[row,last])
                lo[some],hi[some] = (c-np.minimum(a,b))[some],(np.maximum(a,b)-c)[some]
            out += [np.maximum(q,0) for q in (lo,hi)]
        up = 2*int(np.ceil(self.gap_of(name)))+1; return [nd.maximum_filter1d(q,up,mode="nearest") for q in out]

    def around_axis(self, name):
        """Goes around its axis: what it holds, how wide and deep it is at every height, and the lines it begins and ends at settle it. See form.py."""
        sheet = self.sheet; top,low,_ = self.rows(name); ys = np.arange(top,low+1.); hold = self.within(name); pad = self.gap_of(name); shape = self.role(name)["shape"]
        band = shape=="band"; host = self.host(name) if band else None
        if band: hold = {host:self.solids[host]} # It lies on the one thing it is wound around, as thick as cloth.
        x0,x1,z0,z1 = self.lying_on(hold[host],ys) if band else self.sections(name,ys.astype(int),hold,shape=="wrap"); cx,cz,hx,hz = (x0+x1)/2,(z0+z1)/2,(x1-x0)/2,(z1-z0)/2; count = int(np.ceil(2*np.pi*max(hx.max(),hz.max())/self.step))
        if host in self.forms: cx,cz = (np.interp(ys,self.forms[host]["ys"],self.forms[host][k]) for k in ("cx","cz"))
        if band: r,most,inner_of = np.zeros((len(ys),count)),np.inf,lambda v: form.first_out(v,ys,cx,cz,count) # As wide as what it lies on, and no wider.
        else:
            left_,right_,_,_ = self.free(name,ys,cx,cz); deep_ = np.full(len(ys),np.inf); r = form.section(hx,hz,count)
            most = form.frame(left_,right_,deep_,deep_,count) # It stays inside its outline in front. In depth it always goes around what it holds, also where the side view shows it closer.
            def inner_of(v): i,j,k = np.nonzero(v.v>.5); return form.holding(np.stack([v.line(0)[k],v.line(1)[i],v.line(2)[j]],1),ys,cx,cz,count)
        need = np.zeros_like(r)
        for v in hold.values():
            inner = inner_of(v); w = 2*int(np.ceil(v.h))+1; up = w+2*int(np.ceil(pad)); need = np.maximum(need,np.where(inner>0,inner+pad,0))
            inner = nd.maximum_filter(inner,(up,w),mode=("nearest","wrap")); r = solid.over(r,np.where(inner>0,inner+pad,0),most)
        r = solid.over(nd.gaussian_filter(r,self.line,mode=("nearest","wrap")),need,most) # Smoothing takes it neither into what it holds nor past its outline.
        line = {v:{k:(np.array(q["x"]),form.settled(*np.clip(q[k],top-1,low+1),self.line,j)) for j,k in enumerate(("begin","end"))} for v,q in self.lines[name].items()}
        shown = next(line[v] for v in ("front","back","side") if v in line); both = {k:{v:line.get(v,shown)[k] for v in ("front","back")} for k in ("begin","end")}
        f = self.forms[name] = dict(ys=ys,cx=cx,cz=cz,radius=r,half=hx,blur=2*self.line+1,**both)
        if band:
            # It lies between the ends of what it is wound around, and before a plate that grows from there.
            lo,hi = form.extent(self.parts[host]["p"],ys,cx,cz,count); grown = [n for n in self.names("flare") if n in self.parts and self.role(n).get("host")==base(host)]; self.notes.setdefault(name,{})["between"] = [host,*grown]
            for n in grown:
                q = self.parts[n]["p"]; q = q[np.hypot(q[:,0]-np.interp(q[:,1],ys,cx),q[:,2]-np.interp(q[:,1],ys,cz))<=r.max(0)[form.toward(q,ys,cx,cz,count)]+self.step]; a,b = form.extent(q,ys,cx,cz,count)
                lo,hi = (lo,np.minimum(hi,a)) if np.median(a+b)>top+low else (np.maximum(lo,b),hi)
            f["within"] = lo,hi
        # Every view draws the hem at its own height. A color is read at the same share of the way down to it.
        def look(view, p):
            if view not in line: return p[:,1]
            side = view=="side"; c = np.interp(p[:,1],ys,cz if side else cx); most = np.maximum(np.interp(p[:,1],ys,hz if side else hx)-f["blur"],0); u = c+np.clip((p[:,2] if side else p[:,0])-c,-most,most)
            low_ = form.line_at(f,"end",p); return p[:,1]+np.clip((p[:,1]-top)/np.maximum(low_-top,1.),0,1)*(np.interp(u,*line[view]["end"])-low_) # Shifted, not stretched, so a trim keeps its width.
        self.put(name,dict(kind="around",form=f,low=np.array([x0.min(),top,z0.min()])-6-pad,high=np.array([x1.max(),low,z1.max()])+6+pad),lambda p,n: solid.paint(sheet,name,p,n,self.line,None,self.sideways(name),look))

    # ---- the head

    def figure_row(self, view, ys, at):
        """From where to where the figure reaches in a view, row by row, around the given places."""
        o = self.told("figure",view); lo,hi = np.full(len(ys),np.nan),np.full(len(ys),np.nan)
        x,y = self.sheet.place(view,np.stack([at,ys,0*ys] if view!="side" else [0*ys,ys,at],1)); col,row = np.floor(x).astype(int),np.floor(y).astype(int)
        for i,(r,c) in enumerate(zip(row,col)):
            if not (0<=r<len(o) and 0<=c<o.shape[1]) or not o[r,c]: continue
            off = np.flatnonzero(~o[r]); a = off[off<c].max()+1 if (off<c).any() else 0; b = off[off>c].min() if (off>c).any() else o.shape[1]
            lo[i],hi[i] = sorted(self.sheet.across(view,np.array([a,b],float)))
        return lo,hi

    def centre_line(self, ys, usual):
        """The middle of the face at every height: through the measured eyes, nose, mouth and chin. A turned head has a leaning one."""
        q = []; f = self.features; at = lambda k: f[k]["at"] if f.get(k) else None; o = self.sheet.axes["front"]["origin"]
        if at("eye_right") and at("eye_left"): q.append(np.mean([at("eye_right"),at("eye_left")],0)-[o,0])
        q += [np.array(at(k))-[o,0] for k in ("nose","mouth") if at(k)]
        q.append(np.array(self.chin_tip)-[o,0])
        q = np.array([*q,[usual[0],ys[0]]]); self.notes.setdefault("face",{})["middle"] = "measured at "+str(len(q)-1)+" places, estimated at the top"; return straight(q[:,1],q[:,0],ys)

    def head(self):
        sheet = self.sheet; limb = self.shapes["head"]["own"][0]
        a,b = np.asarray(limb["a"],float),np.asarray(limb["b"],float)
        t = np.asarray(limb["t"]); Y = a[1]+t*(b[1]-a[1])
        cx,cz = a[0]+np.asarray(limb["cu"]),a[2]+np.asarray(limb["cv"])
        w,d = np.asarray(limb["w"]),np.asarray(limb["d"])
        top = Y[0]-limb["cap"][0] if "cap" in limb else Y[0]
        chin = self.joints["chin"][1]; front_ = self.told("figure","front")
        # The skull does not reach out of what is drawn over it.
        col = int(np.clip(sheet.place("front",np.array([cx[0],0,0]))[0],0,front_.shape[1]-1)); above = np.flatnonzero(front_[:,col])
        if len(above): top = max(top,above[0]+(self.gap if not self.own("front","face")[above[0],col] else 0)); top = min(top,chin-2)
        ys = np.arange(int(np.floor(top)),int(round(chin))+1)
        full = lambda q: np.interp(ys,Y,q)
        X,Z = full(cx),full(cz)
        # The vault of a skull is one even curve. The table has it in a few steps. The square of the width of a round top grows evenly
        # from nothing, so that is what is joined and smoothed. Then the top has no edge where the table ends.
        n = max(1,int(len(ys)/16)); keep_ = Y>top
        def vault(q):
            v = np.interp(ys,np.r_[top,Y[keep_]],np.r_[0,q[keep_]**2]); return np.sqrt(np.clip(nd.gaussian_filter1d(np.r_[-v[4*n:0:-1],v,np.full(4*n,v[-1])],n)[4*n:-4*n],0,None))
        W,D = vault(w),vault(d)
        # Where the drawing shows the outline of the face it replaces the usual one.
        def blend(seen, usual, axis, at_edge=False):
            """From the last row that shows, the skull goes on upward in the proportion that is drawn there. It does not go back to the usual one, or the head of this style would get narrow under its hair."""
            k = np.isfinite(seen)
            if not k.any(): return usual
            i = np.flatnonzero(k); off = np.interp(ys,ys[k],nd.gaussian_filter1d((seen-usual)[k],2,mode="nearest")); n = max(3,len(i)//8); top_ = i[:(len(i)+1)//2] # The upper half of what shows, up to its widest place.
            top_ = i[:1] if at_edge else top_ # The profile has the nose in it. There only the last row that shows tells how the forehead goes on.
            scale = float(np.nanmax((seen-axis)[top_]/np.where(abs((usual-axis)[top_])<1,np.nan,(usual-axis)[top_]))); wide = axis+(usual-axis)*(scale if np.isfinite(scale) and scale>0 else 1.)
            join = np.clip((ys-ys[i[0]])/max(n,1),0,1); return wide*(1-join)+(usual+off)*join
        # A face has two like halves. Where hair hides one edge, the other tells how wide it is there, and the skin
        # that still shows on the hidden side is the least it can be.
        (l,l_least),(g_,g_least) = (edge(sheet,("front",),"face",ys,k,True) for k in (0,1)); C = self.centre_line(ys,X)
        # Below the ears the hair can also hang behind the face, and then the border to it is the outline of the cheek and the jaw. Strands
        # in front of the face do not leave the same width on both sides of its middle, an outline does. So a row counts the more the more
        # alike its two sides are, against how exact an outline is.
        eyes = [y for q in self.marks.values() for _,y in q.get("eye",[])]; ears_ = [int(self.told("rows",v,n)[1])+1 for n in sheet.names if base(n)=="ear" for v in ("side","front") if v in sheet.views() and sheet.seen(v,n)][:1]; a_,b_ = C-np.where(np.isfinite(l),l,l_least),np.where(np.isfinite(g_),g_,g_least)-C
        mid_ = float(np.mean(eyes)) if eyes else float(ys[0]+chin)/2; from_ = ears_[0] if ears_ else (mid_+chin)/2; alike = np.nan_to_num(np.exp(-((a_-b_)/(self.line+1))**2))*np.clip((ys-from_)/self.line+2,0,1)
        if alike.any():
            # Hair hides the cheek, but the jaw that shows below it is the lower part of the same curve. That runs on up to the eyes, where a
            # face is widest: one oval through the measured rows, as pointed or as full as they are.
            u_ = np.clip((ys-mid_)/(chin-mid_),0,1); w_ = np.nan_to_num((a_+b_)/2); best = None
            for p_ in np.arange(1,4,1/16):
                f_ = (1-u_**p_)**(1/p_); size_ = float((alike*f_*w_).sum()/max((alike*f_*f_).sum(),1e-9)); miss = float((alike*(f_*size_-w_)**2).sum()); best = min(best,(miss,p_,size_)) if best else (miss,p_,size_)
            _,p_,size_ = best; hid = ys>=mid_; cheek = size_*(1-u_**p_)**(1/p_) # What shows of the skin is the least it can be.
            l,g_ = np.where(hid&~np.isfinite(l),C-np.fmax(cheek,a_),l),np.where(hid&~np.isfinite(g_),C+np.fmax(cheek,b_),g_)
            self.notes.setdefault("face",{})["cheek"] = f"estimated: the measured curve of the jaw goes on to the eyes, {size_:.0f} px on each side there"
        left,right = C-l,g_-C; left,right = np.where(np.isfinite(left),left,right),np.where(np.isfinite(right),right,left)
        x0,x1 = blend(C-left,X-W,X),blend(C+right,X+W,X)
        lo,hi = self.figure_row("front",ys,C); x0 = np.where(np.isfinite(l),x0,np.fmax(x0,np.minimum(lo+self.gap,C))); x1 = np.where(np.isfinite(g_),x1,np.fmin(x1,np.maximum(hi-self.gap,C)))
        x0,x1 = np.fmin(x0,np.where(np.isfinite(l),np.nan,l_least)),np.fmax(x1,np.where(np.isfinite(g_),np.nan,g_least))
        half = np.maximum((x1-x0)/2,.5); X = (x0+x1)/2
        if eyes:
            # From the eyes to the chin the outline is one curve that bends outward only. Where hair hides it, what shows of the skin is the least it can be.
            i = int(np.clip(np.searchsorted(ys,np.mean(eyes)),0,len(ys)-3)); hull = []
            for q in zip(ys[i:].astype(float),half[i:]):
                while len(hull)>1 and (hull[-1][1]-hull[-2][1])*(q[0]-hull[-2][0])<=(q[1]-hull[-2][1])*(hull[-1][0]-hull[-2][0]): hull.pop()
                hull.append(q)
            n = (chin-np.mean(eyes))/16; even = half.copy(); even[i:] = np.interp(ys[i:],*np.array(hull).T); keep = np.clip((ys[-1]-ys)/(4*n),0,1)*np.clip((ys-ys[0])/(4*n),0,1); half = np.maximum(even*(1-keep)+nd.gaussian_filter1d(even,n,mode="nearest")*keep,.5); X = nd.gaussian_filter1d(X,2*n,mode="nearest")
        grown = np.where(W>1,half/np.maximum(W,1),1.)
        seen,least = edge(sheet,("side",),"face",ys,1,True)
        first = np.flatnonzero(np.isfinite(seen)); first = first[0] if len(first) else 0; style = float(np.median(grown[first:first+max(3,len(ys)//8)])) # How much wider than usual this head is where it shows. It is as much deeper behind.
        front,back = blend(seen,Z+D,Z,True),Z-D*style
        if "side" in sheet.views():
            lo,hi = self.figure_row("side",ys,Z); front = np.where(np.isfinite(seen),front,np.fmin(front,np.maximum(hi-self.gap,Z))); back = np.fmax(back,np.minimum(lo+self.gap,Z))
        # Hair hides the forehead, but the skin that shows beside it is a lower bound for how far it comes forward.
        front = np.fmax(front,np.where(np.isfinite(seen),np.nan,least))
        # First the plain face, then the nose on it. The nose is lower than the way from the eyes to the chin, so an opening of that
        # length takes it away, and what is left is one smooth line from the forehead to the chin.
        eye = [y for q in self.marks.values() for _,y in q.get("eye",[])]; high = chin-np.mean(eye) if eye else len(ys)/2
        rough = np.minimum(front,nd.grey_opening(front,max(3,int(high)))); lips = self.features.get("mouth"); lips = float(lips["box"][1]) if lips else chin-high/3
        # What stands out furthest between the eyes and the mouth is the tip of the nose. The nose begins at the deepest place between it and the brows, the bridge,
        # and ends right below its tip. From the bridge to the lips the plain face runs straight. Everywhere else the drawn profile is the face itself.
        between = (ys>chin-high)&(ys<lips); at_ = int(np.argmax(np.where(between,front-rough,-np.inf))); tip_y = float(ys[at_]); foot_ = tip_y+max(lips-tip_y,2.)/3
        brow_ = [y for q in self.brows.values() for _,y in q or []]; up = np.flatnonzero((ys>=(np.mean(brow_) if brow_ else chin-high))&(ys<=tip_y)); root = float(ys[up[np.argmin(front[up])]]) if len(up) else tip_y; line_ = nd.gaussian_filter1d(front,self.line,mode="nearest"); g_ = lambda y: float(np.interp(y,ys,line_))
        low_lip = max(lips,foot_,root+1); nose = (ys>root)&(ys<low_lip); plain = np.where(nose,np.interp(ys,[root,low_lip],[g_(root),g_(low_lip)]),line_); plain = nd.gaussian_filter1d(plain,self.line,mode="nearest"); end = np.clip((ys[-1]-ys)/max(high/8,1),0,1); plain = plain+(front-plain)*(1-end) # The tip of the chin is measured, not smoothed.
        bump = np.where(nose,np.maximum(front-plain,0),0)
        bump[:at_+1] = np.minimum.accumulate(bump[:at_+1][::-1])[::-1] # From its bridge the nose rises to its tip once, without a hump.
        # The line of the profile runs from the tip of the nose down to the lips, but the nose ends right below its tip. Between it and the mouth lies the plain face.
        bump = bump*np.where(ys<=tip_y,1.,np.clip((foot_-ys)/max(foot_-tip_y,1.),0,1)); high_ = bump.max(); bump = nd.gaussian_filter1d(bump,self.line,mode="nearest"); bump = bump*high_/max(float(bump.max()),1e-6) # The tip stays as far out as it was measured.
        wide = np.maximum(bump,self.line) # Low and narrow at the bridge, wider toward its tip: at every height about as wide as it stands out.
        # The line where the face turns into the side of the head: in front of the ear, down to the corner of the jaw, forward to the
        # chin. Every section is widest there. Behind it the jaw ends below the ear, then runs forward along its lower edge.
        ear = [n for n in sheet.names if base(n)=="ear" and sheet.seen("side",n)] if "side" in sheet.views() else []
        if ear: q_ = self.told("span","side",ear[0]); lobe,ear_z,ear_front = float(np.flatnonzero(np.isfinite(q_[0]))[-1]+1),float(np.nansum((q_[1]-q_[0])*q_.mean(0))/np.nansum(q_[1]-q_[0])),float(np.nanmax(q_[1])-.5)
        else: lobe,ear_z,ear_front = float(self.joints["skull"][1]),float(np.interp(self.joints["skull"][1],ys,Z)),float(np.interp(self.joints["skull"][1],ys,Z)); self.notes.setdefault("face",{})["jaw"] = "estimated below the axis of the skull, as no view shows the ear"
        lobe = min(lobe,chin-4); mouth = self.features.get("mouth"); corner = float(np.clip(mouth["at"][1] if mouth else (lobe+chin)/2,lobe+1,chin-2)) # The corner of the jaw lies at the height of the mouth.
        tip = float(plain[-1])-float(np.interp(chin-(chin-corner)/4,ys,half)) # The chin is about as deep as it is wide.
        turn = np.interp(ys,[ys[0],lobe,corner,chin],[ear_front,ear_front,ear_front,(float(plain[-1])+tip)/2]); jaw = np.interp(ys,[lobe,corner,chin],[ear_z,ear_z,tip])
        low_ = ys>lobe; fade = np.clip((ys-(lobe-(chin-lobe)/2))/((chin-lobe)/2),0,1); back = np.where(low_,jaw,back*(1-fade)+np.minimum(ear_z,np.maximum(back,ear_z if low_.any() else back))*fade)
        # What the side view shows of the jaw is not cut away, also where hair hides how far it goes on behind.
        drawn,least_ = edge(sheet,("side",),"face",ys,0,True); back = np.where(low_,np.fmin(back,np.where(np.isfinite(drawn),drawn,least_)),back); back = np.where(low_&np.isfinite(drawn)&(ys>corner),drawn,back)
        back = nd.gaussian_filter1d(back,self.line,mode="nearest"); turn = nd.gaussian_filter1d(turn,(chin-lobe)/4,mode="nearest"); turn = np.clip(turn,back+(plain-back)/4,plain-(plain-back)/4)
        soft = max((chin-corner)/4,1.); under = np.sqrt(np.clip(1-np.clip((ys-(chin-soft))/soft,0,1)**2,0,1)); back = turn+(back-turn)*under # The chin is round from below too. Its front is measured.
        self.notes.setdefault("face",{}).update(jaw_corner=[round(ear_z,1),round(corner,1)],wider_than_usual=round(style,2))
        power = self.roundness(ys,X,half,plain,turn)
        hollow = self.sockets(ys,X,half,plain,turn,power)
        if hollow:
            a_,b_ = hollow[2]; deep_ = np.clip(1-np.maximum(np.maximum(a_-ys,ys-b_),0)/((b_-a_)/2),0,1); deep_ = deep_*deep_*(3-2*deep_) # It runs out over half the height of the eye.
        else: deep_ = 0*ys
        # The last row of skin is not yet the tip: the two sides of the outline still run toward each other there, and they go on as they do until they meet.
        run = max(int(high)//16,2); tipped = min(half[-1]/max(float((-np.diff(half[-1-run:])).max()),.5),self.line+1)
        pic = self.told("picture","front","face")
        def color(p, n):
            """Drawn for the front view. What turns away from it has the usual color of skin."""
            x,y = sheet.place("front",p); f_ = np.clip(n[:,2:]/.3,0,1)
            return np.stack([nd.map_coordinates(pic[...,k],[y-.5,x-.5],order=1,mode="nearest") for k in range(3)],-1)*f_+self.skin*(1-f_)
        # The eyes and the mouth are the smallest things on the figure, so the face has places twice as close.
        self.put("face",dict(kind="head",low=[x0.min()-6,ys[0]-4,back.min()-6],high=[x1.max()+6,ys[-1]+tipped+4,front.max()+8],ys=ys,X=X,half=half,front=plain,back=back,turn=turn,power=power,bump=bump,wide=wide,C=C,hollow=hollow,deep=deep_,tipped=tipped),color,fine=1/2,curve=dict(rows=[int(ys[0]),int(ys[-1])],power=np.round(power,2).tolist()))
        self.face = dict(ys=ys,X=X,half=half,front=plain,back=back,turn=turn)

    def sockets(self, ys, X, half, front, mid, power):
        """The eyes lie in hollows. Both ends of an eye and of its iris are seen from in front and from the side, so they are places of the face.
        Returns the share of the half width at each of them, the share at which a face without hollows is as deep, and the rows of the eyes."""
        a,b = (self.marks.get(v,{}).get("span",[]) for v in ("front","side"))
        if not a or not b: return None
        q = b[0]; y = float(np.mean([e["y"] for e in a])); g = lambda t: float(np.interp(y,ys,t)); p = g(power); got = []
        for k in ("eye","iris"):
            if q[k] is None or any(e[k] is None for e in a): continue
            # Toward the nose is in front, toward the temple is behind.
            near = [sorted(abs(x-g(X)) for x in e[k]) for e in a]; got += [(float(np.mean([n[i] for n in near]))/g(half),(q[k][1-i]-g(mid))/(g(front)-g(mid))) for i in (0,1)]
        got = sorted((u,(1-s**p)**(1/p)) for u,s in got if 0<u<1 and 0<s<1); keep = []
        for u,w in got: # Going outward the face only falls back.
            if not keep or u>keep[-1][0]+1e-3 and w>keep[-1][1]+1e-3: keep.append((u,w))
        if len(keep)<2: return None
        u,w = np.array([(0,0),*keep,(1,1)],float).T; self.notes.setdefault("face",{})["sockets"] = f"measured at {len(keep)} places of the eye"
        return u,w,[float(np.mean([e["rows"][i] for e in a])) for i in (0,1)]

    def roundness(self, ys, X, half, front, mid):
        """How flat the face is, height by height: what both views show, an eye or the corner of the mouth, lies on one curve only."""
        a,b = (self.marks.get(v,{}) for v in ("front","side")); pairs = [(x,y,max(b["eye"],key=lambda e:e[0])[0]) for x,y in a.get("eye",[])] if a.get("eye") and b.get("eye") else []
        mouth = self.features.get("mouth"); o = self.sheet.axes["front"]["origin"]
        if mouth:
            l,t,r,low = mouth["box"]; y = mouth["at"][1]; near = [q for q in b.get("marks",[]) if q["rows"][0]<low and q["rows"][1]>t] # The mark at the height of the mouth.
            if near: q = max(near,key=lambda q:q["z"][1]); pairs += [(x-o,y,q["z"][0]) for x in (l,r)]
        got = {}
        for x,y,z in pairs:
            g = lambda t: float(np.interp(y,ys,t)); u = abs(x-g(X))/g(half); s = (z-g(mid))/(g(front)-g(mid))
            if not (0<u<1 and 0<s<1): continue
            f = lambda p: u**p+s**p-1
            if f(2.)<=0: got.setdefault(round(y),[]).append(2.); continue # Rounder than an oval no head is.
            lo,hi = 2.,2.
            while f(hi)>0 and hi<len(ys): hi *= 2
            for _ in range(40):
                m = (lo+hi)/2; lo,hi = (m,hi) if f(m)>0 else (lo,m)
            got.setdefault(round(y),[]).append(lo)
        if not got: self.notes.setdefault("face",{})["curvature"] = "estimated: an oval"; return np.full(len(ys),2.)
        k = np.array(sorted(got),float); self.notes.setdefault("face",{})["curvature"] = f"measured at {len(k)} heights"
        return np.interp(ys,k,[np.mean(got[int(i)]) for i in k])

    def ear(self, name):
        s = self.sideways(name); sheet = self.sheet
        if s is None: # No view shows how deep it lies, so it sits in the middle of the side of the head.
            f = self.face; return self.one_view(name,lambda v,m: float(np.interp(np.nonzero(m)[0].mean(),f["ys"],(f["front"]+f["back"])/2)),depth="estimated: the middle of the side of the head")
        mask,round_,span = (self.told(k,"side",s) for k in ("shape","round","span")); y = np.flatnonzero(mask.any(1)); z = sheet.across("side",np.arange(mask.shape[1])+.5); own = np.nanmin(span[0])+.5,np.nanmax(span[1])-.5
        sign = -1 if name.endswith("_R") else 1; col = self.told("span","front",name) if sheet.seen("front",name) else None
        thick = max(float(np.nanmax(col[1])-np.nanmin(col[0])) if col is not None else 0,2*self.line)/2; half = thick*np.tanh(round_/thick)
        # Its front edge sits on the placed face. How far its back edge stands out is seen from the front.
        face = solid.depth_map(self.parts["face"]["p"],mask.shape,sheet,"side",sign); bed = face[mask&np.isfinite(face)]
        if not len(bed): bed = np.array([(sign*self.parts["face"]["p"][:,0]).max()]); self.notes.setdefault(name,{})["root"] = "estimated: the widest place of the head"
        # The head gets narrower toward the jaw, and the ear leans with it: one straight line along the side of the head, height by height.
        near = [(i,np.nanmax(np.where(mask[i],face[i],np.nan))) for i in y if np.isfinite(face[i][mask[i]]).any()]; rows_ = np.arange(len(mask))
        root = straight(*np.array(near or [(y.mean(),np.median(bed))],float).T,rows_)
        out_ = max(0.,float(np.nanmedian((sign*col).max(0)-root))-half.max()) if col is not None else 0.
        k = np.clip((own[1]-z)/max(own[1]-own[0],1),0,1); mid = sign*(root[:,None]+out_*k)
        self.put(name,dict(kind="outline",view="side",mask=mask,mid=mid,half=half),lambda p,n: solid.paint(sheet,s,p,n,self.line,("side",)))

    def hidden_ears(self):
        """An ear that no view shows is there too: as anatomy has it, from the height of the eyes to the foot of the nose, on the
        side of the head above the corner of the jaw. The heights are those measured in this drawing."""
        f,g = self.face,self.features; eye = [y for q in self.marks.values() for _,y in q.get("eye",[])]; chin = f["ys"][-1]
        top = float(np.mean(eye)) if eye else float(np.mean(f["ys"])); low = g["nose"]["box"][3] if g.get("nose") else (top+chin)/2
        tall = max((low-top)/2,2*self.step); y = (top+low)/2; at = lambda k: float(np.interp(y,f["ys"],f[k])); z = (at("front")+at("back"))/2; v = self.solids["face"]; x = v.line(0); x = x[v.at(np.c_[x,np.full(len(x),y),np.full(len(x),z)])>=.5]
        for s,sign in (("_R",-1),("_L",1)):
            if any(self.shown(n) for n in self.sheet.names if base(n)=="ear" and n.endswith(s)): continue
            other = next((q for n,q in self.parts.items() if n.split(".")[0]=="ear"+twin("x"+s)[1:]),None)
            if other is not None: # The one that was measured, on the other side.
                self.parts["body_ear"+s] = form.mirrored(other,-other["p"][:,0]); self.notes["body_ear"+s] = dict(shape="estimated: the mirror image of the other ear"); continue
            if not len(x): continue
            side = float((x*sign).max()); size = np.array([self.line,tall,tall/2]); mid = np.array([sign*side,y,z])
            self.put("body_ear"+s,dict(kind="ball",mid=mid,size=size),lambda p,n: np.tile(self.skin,(len(p),1)),shape="estimated from the eyes, the nose and the side of the head")

    # ---- hands

    def hand(self, name):
        """The side view shows the back of the hand with its fingers, the front view its thickness and the thumb."""
        sheet = self.sheet; s = self.sideways(name)
        if not sheet.seen("front",name) or s is None:
            l = self.shapes[name]["own"][0]; axis = lambda v: 0 if v=="side" else 2 # The other direction comes from the hand of the body.
            return self.one_view(name,lambda v,m: float(l["a"][axis(v)]+l["b"][axis(v)])/2,lambda v: float(np.max(l["w" if v=="side" else "d"])),thickness="estimated from the hand of the body")
        shape,(mid,_),half = (self.told(k,"side",name) for k in ("hand_shape","hand_row","hand_half")); thumb = self.told("hand_thumb","front",name); z,wide = self.told("hand_at","all",name); y0,high,y1,high_ = self.told("hand_turn","all",name); turn = lambda y: y1+(y-y0)/max(high,1)*high_ # The rows of the side view at the heights of the front view.
        q = dict(kind="outline",view="side",mask=shape,mid=np.tile(mid[:,None],(1,shape.shape[1])),half=half,margin=2.+wide,more=[("front",thumb>0,np.full(thumb.shape,z),thumb)] if (thumb>0).any() else [],wrist=self.wrist(name))
        def color(p, n):
            look = p.copy(); look[:,1] = turn(p[:,1]-.5)+.5; rgb = solid.paint(sheet,s,look,n,self.line,("side",))
            t = np.clip((abs(n[:,:1])-.3)/.4,0,1); return rgb*t+self.skin*(1-t) # The lines between the fingers are drawn on their back only.
        self.put(name,q,color)

    def wrist(self, name):
        """Under a cuff the hand is no thicker than the wrist it comes from. From the edge of the cuff on it grows to its own thickness. (where the cuff lies in front, the back and the front of the wrist), or None."""
        arm = self.parts.get("body_forearm"+name[-2:]); m = self.told("cuff","front",name)
        if arm is None or m is None or not m.any(): return None
        p = arm["p"]; y,x = np.nonzero(self.own("front",name)); hand = np.array([self.sheet.across("front",x+.5).mean(),y.mean()]); end = p[np.argsort(np.linalg.norm(p[:,:2]-hand,axis=1))[:max(len(p)//8,16)],2]
        return solid.signed(m),float(end.min()),float(end.max())

    def one_view(self, name, centre, most=None, **note):
        """What a single view shows: the outline of the view that shows most of it, round across, and no thicker than most. centre: how deep its middle lies in that view."""
        sheet = self.sheet; whose = lambda v: self.sideways(name) if v=="side" else name; v = max((v for v in sheet.views() if whose(v) and sheet.seen(v,whose(v))),key=lambda v:self.told("shape",v,whose(v)).sum()); own = whose(v)
        m,half = self.told("shape",v,own),self.told("round",v,own)
        if most: half = most(v)*np.tanh(half/most(v))
        self.put(name,dict(kind="outline",view=v,mask=m,mid=np.full(m.shape,centre(v,m)),half=half),lambda p,n: solid.paint(sheet,own,p,n,self.line,(v,)),**note)

    def held(self, name):
        """A separate thing in a hand of the figure. It lies as deep as the hand it is drawn nearest to, and is as thick as it is wide."""
        def depth(v, m):
            y,x = np.nonzero(m); near = {}
            for s in ("_R","_L"): q = self.parts.get("hand"+s,self.parts.get("body_hand"+s))["p"]; px,py = self.sheet.place(v,q); near[s] = (float(np.hypot(x-np.median(px),y-np.median(py)).min()),float(np.median(q[:,0 if v=="side" else 2])))
            depth.hand = min(near,key=lambda k:near[k][0]); return near[depth.hand][1]
        self.one_view(name,depth,hand="the nearest in its view"); self.parts[name]["bone"] = "hand"+depth.hand

    # ---- closed shapes and the plates that grow from them

    def under_of(self, name):
        """The part of the body that a shape sits on: the face on the head, or else the limb or the trunk nearest to its middle row."""
        r = self.role(name)
        if r["on"]=="head": return self.solids["face"]
        top,low,_ = self.rows(name); s = name[-2:] if name[-2:] in ("_R","_L") else ""; stems = dict(arm=("upper_arm","forearm"),leg=("thigh","shin","foot"),torso=("torso","hips","neck")).get(r["on"],("torso",))
        q = [self.solids[n] for n in self.solids if n.startswith("body_") and any(n=="body_"+k+e for k in stems for e in (s,"_R","_L",""))]
        return min(q,key=lambda v:abs(np.mean(v.line(1)[[0,-1]])-(top+low)/2)) if q else self.solids["face"]

    def strips(self, view, name, ys):
        """The strips of a shape and its bands in a view: (first row, last row, one side, other side), the sides given for all rows. An edge that something hides goes on as it was last seen."""
        q = self.told("strips",view,name); out = []
        for i in np.unique(q[:,0]):
            k = q[q[:,0]==i]; both = []
            for at,real,under,sign in ((*k[:,2:5].T,1),(*k[:,5:8].T,-1)):
                known = real>0; known |= not known.any(); e = at+sign*self.gap*(under>0) # Under a band the shape ends just below the surface of the band.
                both.append(smooth(np.interp(ys,k[known,1],self.sheet.across(view,e)[known]),1.))
            both = np.array(both); out.append((int(k[0,1]),int(k[-1,1]),both.min(0),both.max(0)))
        return out

    def closed(self, name):
        """A closed round shape, one section per row. A tip that hangs beside it is a piece of its own in both views."""
        sheet = self.sheet; hold = self.within(name)
        top,low,_ = self.rows(name); bands = bands_of(self.sheet.names,self.roles,name)
        for n in bands: low = max(low,self.rows(n)[1])
        ys = np.arange(top,low+1); whole = [name,*bands]; got = {v:self.strips(v,name,ys) for v in sheet.views() if self.told("strips",v,name) is not None}
        # Across, the front view goes first and then the back view. Without a side view it is as deep as it is wide, and the other way round.
        wide = next((got[v] for v in ("front","back") if v in got),None); deep = got.get("side"); f = self.under_of(name); c = [0.,self.middle] if self.role(name)["on"]=="head" else [float(np.mean(f.line(k)[[0,-1]])) for k in (0,2)]
        as_ = lambda q,c: [(a,b,c-(r-l)/2,c+(r-l)/2) for a,b,l,r in q]
        if wide is None: wide = as_(deep,c[0]); self.notes.setdefault(name,{})["edge"] = "estimated from the other direction"
        if deep is None: deep = as_(wide,c[1]); self.notes.setdefault(name,{})["edge"] = "estimated from the other direction"
        both = [(*wide[a],*deep[b]) for a,b in branch.pairs(wide,deep)]
        lo = [min(q[2].min() for q in both),top,min(q[6].min() for q in both)]; hi = [max(q[3].max() for q in both),low,max(q[7].max() for q in both)]
        both = sorted(both,key=lambda q:-q[1]); q = both[0]; self.forms[name] = dict(ys=ys.astype(float),cx=(q[2]+q[3])/2,cz=(q[6]+q[7])/2) # The one that goes down furthest is the trunk. What is wound around the shape has the same axis.
        v,trunk = form.stack(ys,both,np.array(lo)-8,np.array(hi)+8); crown = self.role(name)["on"]=="head"; q = dict(kind="closed",stack=v,rooms=self.rooms(name),shown=self.outline_of(name),foot=None)
        if not crown:
            # Nothing comes out of it below: it is closed all around, and what lies under it only holds it.
            self.hats[name] = dict(foot=np.array([0.,0.,0.,float(low)]),**self.ring_of((trunk>.5).any(0),v)); self.put(name,q,lambda p,n: self.paint(name,p,n)); return
        # The head comes out of it below. Its foot is slanted: measured along the lower edge of the shape and its band.
        line = self.planes(whole,form.places(v),(1,))
        if line is None: line = np.array([0.,0.,0.,float(low)]); self.notes.setdefault(name,{})["foot"] = "estimated: level, at its last drawn row"
        line = self.behind_rim(name,line,v.line(2)[np.flatnonzero((trunk>.5).any((0,2)))]); self.hats[name] = dict(foot=line)
        # Where the shape itself, without its tip, ends there, a plate starts.
        cut = ((trunk>.5)&(abs(self.foot_at(v.line(0)[None,None],v.line(2)[None,:,None],name)-v.line(1)[:,None,None])<=2*v.h)).any(0)
        if not cut.any(): cut = (trunk>.5).any(0); self.notes.setdefault(name,{})["ring"] = "estimated from its widest place"
        self.hats[name].update(self.ring_of(cut,v)); self.put(name,dict(q,foot=line,hold=[*{**hold,"face":self.solids["face"]}.values()],pad=self.gap_of(name),ends=self.ends_of(name),gap=self.gap),lambda p,n: self.paint(name,p,n))

    def behind_rim(self, name, line, deep):
        """A plate that rises toward the viewer hides the foot it grows from. In front the foot is then at least as low as the plate is seen
        to go on, down to what comes out from under it. The back of the foot keeps its height."""
        ends = self.rims.get(name,[])
        if not ends: return line
        a,b = float(deep[-1]),float(deep[0]); at = lambda z: line[1]*z+line[2]*z*z+line[3]; u_,w_ = np.array(ends).T; short = max(float(np.polyfit(u_,w_,min(2,len(np.unique(u_))-1))[-1])-at(a),0.) # One curve through all these places, read at the middle.
        self.notes.setdefault(name,{})["foot"] = f"measured where the head comes out from under its plate, {short:.0f} px below the foot that shows at the side"
        return np.array([line[0],line[1]+short/(a-b),line[2],line[3]-short*b/(a-b)])

    def ring_of(self, cut, v):
        """The line around a level section of a solid: 720 places, one for every half degree, and its middle."""
        lab,k = nd.label(cut)
        zz,xx = np.nonzero(lab==1+np.argmax(np.bincount(lab.ravel())[1:])); xx,zz = v.line(0)[xx],v.line(2)[zz]
        cx,cz = (xx.min()+xx.max())/2,(zz.min()+zz.max())/2; wx,wz = max(np.ptp(xx)/2,1),max(np.ptp(zz)/2,1)
        h = np.linspace(-np.pi,np.pi,721)[:-1]; turn = np.arctan2((zz-cz)/wz,(xx-cx)/wx); far = np.hypot((zz-cz)/wz,(xx-cx)/wx)
        reach = np.zeros(72); np.maximum.at(reach,np.clip(((turn+np.pi)/(2*np.pi)*72).astype(int),0,71),far)
        reach = np.interp(h,-np.pi+(np.arange(72)+.5)*2*np.pi/72,nd.gaussian_filter1d(reach,1,mode="wrap"),period=2*np.pi)
        return dict(ring=np.stack([cx+wx*reach*np.cos(h),0*h,cz+wz*reach*np.sin(h)],-1),mid=np.array([cx,0,cz]))

    def root_of(self, name):
        """The line a flaring plate grows from: the foot of the closed shape, or else the section of what it lies on at the plate's upper end."""
        host = self.host(name)
        if host in self.hats: return host
        v = self.solids[host]; y = np.clip(self.rows(name)[0],v.line(1)[0],v.line(1)[-1]); i = int(np.argmin(abs(v.line(1)-y))); full = (v.v>=.5).any((1,2))
        if not full[i]: i = int(np.flatnonzero(full)[np.argmin(abs(np.flatnonzero(full)-i))])
        self.hats[name] = dict(foot=np.array([0.,0.,0.,float(v.line(1)[i])]),**self.ring_of(v.v[i]>=.5,v)); self.notes.setdefault(name,{})["root"] = "estimated from the section of "+host
        return name

    def flare(self, name):
        sheet = self.sheet; root = self.root_of(name); foot = self.hats[root]; seen = {}; ends = {}
        joint = [sheet.id[n] for n in sheet.names if base(n)==base(root) or self.role(n).get("host")==base(root) and n!=name]
        for v in sheet.views():
            if not sheet.seen(v,name): continue
            q = self.columns[v,name]; u = sheet.across(v,q[:,0]+.5); first,above,last,below = q[:,1],q[:,2],q[:,6],q[:,5]; ends[v] = (float(u.min())-.5,float(u.max())+.5)
            # A line where it meets what it grows from is no rim.
            other = (below>0)&~np.isin(below,joint); k = np.rint(u-u.min()).astype(int); seen[v] = u.min()+np.arange(k.max()+1),np.array([(a,b,kind) for kind,y,ok in ((rim.UPPER,first,above==0),(rim.LOWER,last+1,below==0),(rim.REACH,last+1,other),(rim.CLEAR,last+1,other)) for a,b in zip(k[ok],y[ok])],float).reshape(-1,3)
        mine = self.columns["side",name] if "side" in ends else None; across = next((ends[v] for v in ("front","back") if v in ends),None)
        if across is None: across = tuple(foot["mid"][0]+np.array([-.5,.5])*np.ptp(ends["side"]))
        zb,zf = ends.get("side",tuple(foot["mid"][2]+np.array([-.5,.5])*np.ptp(across)))
        if mine is None: self.notes.setdefault(name,{})["depth"] = "estimated from its width in front"
        root_ = foot["ring"].copy(); root_[:,1] = self.foot_at(root_[:,0],root_[:,2],root)
        plan,bend = rim.solve(seen,(across[0]+across[1])/2,np.ptp(across)/2,zf,zb,root_,foot["mid"],sheet.facing); turn_ = np.linspace(0,2*np.pi,4*int(np.ceil(np.ptp(across))))[:-1]; x_,z_ = rim.place(turn_,plan); outer = np.c_[x_,rim.waves(turn_)@bend,z_]
        k = np.linspace(*across,len(turn_)); lines_ = outer[:len(turn_)//2],outer[len(turn_)//2:]; t_ = np.minimum(*(np.interp(k,*(q[np.argsort(q[:,0])][:,:2].T)) for q in lines_)) # Its outline in front.
        q = None if mine is None else mine[np.argsort(sheet.across("side",mine[:,0]+.5))]; top = None if q is None else (sheet.across("side",q[:,0]+.5),smooth(q[:,1].astype(float),self.line))
        self.put(name,dict(kind="plate",form=dict(root=root_,mid=foot["mid"],rim=outer,top=top,outline=(k,t_),gap=self.gap,cloth=self.gap_of(name),line=self.line,step=self.step)),lambda p,n:self.paint(name,p,n)) # Its edge was measured in the views, so nothing goes on past it.


    # ---- strands

    def strand(self, name):
        """Strands that go around the head: the sections through their measured edges, what they lie on, and in every view the stretches between two drawn lines."""
        top,low,_ = self.rows(name); ys = np.arange(top,low+1); hold = self.within(name); locks = []; face = self.parts["face"]["p"]
        for view in self.sheet.views():
            s = self.sideways(name) if view=="side" else name
            if s is not None and self.sheet.seen(view,s): locks.append((view,self.own(view,s),self.told("locks",view,s)))
        deep = float(np.median(np.concatenate([h[(h>0)&(h>=nd.maximum_filter(h,3))] for _,_,h in locks]))); bare = [(v,self.told("bare",v)) for v in ("front","side")]
        self.put(name,dict(kind="strands",ys=ys,sides=self.sections(name,ys,hold,False),hold=[*hold.values()],scalp=[*{**hold,"face":self.solids["face"]}.values()],pad=self.gap_of(name),rooms=self.rooms(name),shown=self.outline_of(name),ends=self.ends_of(name),gap=self.gap,deep=deep,locks=locks,
                           bare=[(v,solid.evened(m,self.line),self.stray() if v=="side" else 0.) for v,m in bare if m is not None and m.any()],face=[(face[:,k].min()+face[:,k].max())/2 for k in (0,2)],
                           fringe=(self.own("front",name),self.told("round","front",name)) if self.sheet.seen("front",name) else None),lambda p,n: self.paint(name,p,n),strand=round(2*deep,1))

    # ---- what lies on others

    def outermost(self, view, chosen=None):
        """The nearest point of all built parts at every pixel of a view, and which part it belongs to."""
        o = self.told("figure",view); k = 0 if view=="side" else 2; sign = dict(front=1,back=-1,side=-self.sheet.facing)[view]
        deep,who = np.full(o.shape,-np.inf),np.zeros(o.shape,int)
        names = list(self.parts); size = max(1,int(np.ceil(self.step)))
        for i,n in enumerate(names):
            if chosen and not chosen(n): continue
            d = solid.depth_map(self.parts[n]["p"],o.shape,self.sheet,view,sign); m = d>deep; deep[m] = d[m]; who[m] = i+1
        return deep*sign,who,names

    def attached(self, name):
        """Plates, and strands that do not go around the head, such as cords. Each drawn piece is made once, from the view that shows most of it."""
        if name in self.fixed: return
        self.fixed.add(name); sheet = self.sheet; found = []; round_ = self.role(name)["shape"]=="strand"; other_ = twin(name) if name[-2:] in ("_R","_L") else None
        if other_ in sheet.names and "side" in sheet.views() and sheet.seen("side",other_) and not sheet.seen("side",name): self.attached(other_) # What the side view shows of the near limb comes first. The far one has its mirror image.
        used = [dict(q,views={"side"}) for q in self.mirrored.pop(name,[])]
        for v in sheet.views():
            lab = self.told("piece",v,name)
            for j in range(1,lab.max()+1 if lab is not None else 1): m = lab==j; y = np.flatnonzero(m.any(1)); found.append((int(m.sum()),v,m,y[0],y[-1]+1))
        count = 0
        for _,v,m,a,b in sorted(found,key=lambda q:-q[0]):
            # The same piece appears at the same height in another view: the one that shares most of its height. Every piece is drawn once in a view. Front and back show the same one only if it lies at the side, where the side view shows it too.
            share = [0. if v in q["views"] or q["views"]|{v}=={"front","back"} else (min(b,q["low"])-max(a,q["top"]))/(max(b,q["low"])-min(a,q["top"])) for q in used]
            if share and max(share)>0:
                q = used[int(np.argmax(share))]; q["views"].add(v)
                if "mirror" in q and q["key"] not in self.parts: self.make_mirrored(q,float(sheet.across(v,np.nonzero(m)[1].mean()+.5)))
                continue
            sign = dict(front=1,back=-1,side=-sheet.facing)[v]; under = lambda k: k.startswith("body_") or k.split(".")[0]!=name and self.role(k)["shape"]!="separate" and (self.role(k)["shape"]!="flare" or self.role(name).get("host")==base(k)) and (v!="side" or self.role(name)["on"]=="arm" or self.role(k)["on"]!="arm") and not sheet.hides[v][sheet.id[k.split(".")[0]]-1,sheet.id[name]-1]
            deep,who,names = self.outermost(v,under); ok = m&np.isfinite(deep)
            if not ok.any(): _,(j_,i_) = nd.distance_transform_edt(~np.isfinite(deep),return_indices=True); deep,who = deep[j_,i_],who[j_,i_]; ok = m # Nothing lies right under it, so it keeps the depth of the nearest thing.
            host = names[int(np.bincount(who[ok])[1:].argmax())]; said_ = [k for k in names if k.split(".")[0] in (self.role(name).get("said_host"),str(self.role(name).get("said_host"))+name[-2:])]; host = said_[0] if said_ and host not in said_ else host; half = self.told("locks" if round_ else "round",v,name)*m
            if round_: half = np.maximum(half,self.step/2)*m
            # The side view shows how thick a piece is and how it leans, height by height.
            z,thick = self.profile(name,m,a,b,"front" if v=="side" else "side")
            if v=="side": z = thick = None # Its own view shows no depth. Where the front shows it, it is turned that way below.
            if not round_: t = max((thick if thick else self.gap_of(name))/2,self.step/2); half = t*np.tanh(half/t)
            elif thick: half = half*max(thick,self.step)/max(2*float(half.max()),self.step) # Round across, but as deep as the side view shows it.
            mid = sign*(self.seat(m,ok&(who==names.index(host)+1),ok,sign*deep,half,None if z is None else sign*z,round_)+half)
            near_ = []
            if v=="side" and "front" in sheet.views():
                lab_ = self.told("piece","front",name); near_ = [q for q in (lab_==i for i in range(1,lab_.max()+1)) if min(b,np.nonzero(q)[0].max()+1)>max(a,np.nonzero(q)[0].min())] if lab_ is not None else []
            if near_: mid = np.full(m.shape,float(np.median(mid[m]))) # It gets its place below, as a whole.
            q = dict(kind="outline",view=v,mask=m,mid=mid,half=half)
            if near_:
                # A piece on a round host faces between the two views. How wide it is in each of them tells which way. It lies where the front view shows it.
                shown = max(near_,key=lambda q:min(b,np.nonzero(q)[0].max()+1)-max(a,np.nonzero(q)[0].min())); r_,c_ = np.nonzero(shown)
                front_ = self.outermost("front",lambda k: k==host)[0]; row_ = int(np.median(r_)); there = np.flatnonzero(np.isfinite(front_[row_]))
                if len(there): at_ = there[abs(there-np.median(c_)).argmin()]; q["faced"] = sign,float(np.ptp(c_)+1),float(np.ptp(np.nonzero(m)[1])+1),(float(sheet.across("front",np.median(c_)+.5)),float(front_[row_,at_]))
            count += 1; key = f"{name}.{count}"; used.append(dict(key=key,views={v},top=a,low=b)); self.put(key,q,lambda p,n: solid.paint(sheet,name,p,n,self.line,(v,)),host=host,view=v,depth="measured" if z is not None else "estimated from what lies under it"); self.parts[key]["host"] = host
            if v=="side" and self.role(name)["on"] in ("leg","arm") and twin(host) in self.parts and twin(host)!=host:
                # The far limb carries the same one, mirrored.
                other = twin(host); piece = dict(mirror=key,host=host,other=other,key=key+"m",top=a,low=b,drawn=float(sheet.across("front",np.nonzero(shown)[1].mean()+.5)) if near_ else None)
                if twin(name) in sheet.names and twin(name)!=name: self.mirrored.setdefault(twin(name),[]).append(piece)
                else: self.make_mirrored(piece)
        for q in used:
            if "mirror" in q and q["key"] not in self.parts: self.make_mirrored(q) # Neither the front nor the back shows it.

    def make_mirrored(self, piece, at=None):
        """The far limb carries the same one, mirrored. at: where the front or the back shows it across. Without that it lies on its limb as the near one does on the other."""
        q = self.parts[piece["mirror"]]; mine,far = (np.median(self.parts[k]["p"][:,0]) for k in (piece["host"],piece["other"])); x = far-(q["p"][:,0]-mine)
        if at is not None and piece["drawn"] is not None: x = at-(q["p"][:,0]-piece["drawn"])
        self.parts[piece["key"]] = {**form.mirrored(q,x),"host":piece["other"]}
        self.notes[piece["key"]] = dict(host=piece["other"],shape="the mirror image of "+piece["mirror"],across="estimated" if at is None else "measured")

    def profile(self, name, m, a, b, view="side"):
        """The same piece in the other view: its middle at every row, and how thick it is. None where that view does not show it."""
        sheet = self.sheet; s = self.sideways(name) if view=="side" else name
        q = None if s is None else self.told("course",view,s)
        if q is None: return None,None
        shared = lambda i: min(q[q[:,0]==i,1].max()+1,b)-max(q[q[:,0]==i,1].min(),a); i = max(np.unique(q[:,0]),key=shared) # The piece that shares most of its height.
        if shared(i)<=0: return None,None
        rows,mid,thick = q[q[:,0]==i,1],sheet.across(view,q[q[:,0]==i,2]),float(np.median(q[q[:,0]==i,3]))
        return np.interp(np.arange(len(m)),rows,nd.gaussian_filter1d(mid,self.line,mode="nearest")),thick

    def seat(self, m, on, ok, bed, half, measured, hangs=False):
        """How far toward the viewer the back of a piece lies, for every pixel. It follows what it lies on as closely as its own
        width lets it bend, passes outside of everything below it, and goes on level where nothing is under it."""
        on = on if on.any() else ok; y,x = np.nonzero(on); w = np.ones(len(y)); A = np.c_[y,x,np.ones(len(y))]; d = bed[on]
        for _ in range(20): c,*_ = np.linalg.lstsq(A*w[:,None],d*w,rcond=None); w = 1/np.sqrt(np.maximum(abs(A@c-d),self.step)) # Each step trusts the places that lie far off less.
        rows,cols = np.indices(m.shape); flat = c[0]*rows+c[1]*cols+c[2]; s = max(float(solid.radius(m)[0].max()),1.); k = nd.gaussian_filter(on.astype(float),s)
        soft = nd.gaussian_filter(np.where(on,bed-flat,0),s); full = flat+np.divide(soft,k,out=np.zeros_like(k),where=on) # Read on the places that it lies on only. The rest goes on from there.
        _,(j,i) = nd.distance_transform_edt(~on,return_indices=True); full = np.where(on,full,full[j,i])
        if measured is not None:
            have = m.any(1); mean = np.array([(full+half)[r][m[r]].mean() if have[r] else 0. for r in range(len(m))]); shift = np.where(have,measured-mean,0.)
            if hangs:
                # Its upper end is fixed to what it hangs from. From there it goes over to where the side view shows it.
                r = np.flatnonzero(have); shift = shift*np.clip((np.arange(len(m))-r[0])/max(len(r)/4,1),0,1)
            full = full+shift[:,None]
        return full+max(float((bed-full)[on].max()),0.) if measured is None else np.maximum(np.maximum(full,nd.gaussian_filter(np.where(ok&(bed>full),bed,full),self.line)),np.where(ok,bed,-np.inf)) # Smoothing does not take it below what it lies on.

    def outlines(self):
        """Per view and part: drawn pixels that nothing of the part reaches, and places where the part shows on the background."""
        sheet = self.sheet; out = {}
        for view in sheet.views():
            o = self.told("figure",view)
            for n in sheet.names:
                if not sheet.seen(view,n): continue
                own = self.own(view,n); got = np.zeros(o.shape,bool)
                for k,q in self.parts.items():
                    if k.split(".")[0]!=n and not (view=="side" and self.sideways(k.split(".")[0])==n if k.split(".")[0] in sheet.id else False): continue
                    x,y = sheet.place(view,q["p"]); r,c = np.floor(y).astype(int),np.floor(x).astype(int); ok = (r>=0)&(c>=0)&(r<o.shape[0])&(c<o.shape[1]); got[r[ok],c[ok]] = True
                got = nd.binary_closing(np.pad(got,2),np.ones((3,3)))[2:-2,2:-2]
                far = nd.distance_transform_edt(~o); miss = own&~got; past = got&~o
                out.setdefault(view,{})[n] = dict(drawn=int(own.sum()),missing=int(miss.sum()),outside=int(past.sum()),outside_by=round(float(far[past].max()),1) if past.any() else 0.)
        return out

    def unit_of(self, n):
        if n.startswith("body_"): return "body"
        host = self.parts.get(n,{}).get("host") if "." in n else None
        # A small piece comes off with what it lies on, unless the agent saw that it does not.
        return self.unit_of(host) if host and not host.startswith("body_") and not self.role(n).get("said_unit") else self.role(n)["unit"]

    def covers_scalp(self, name):
        """Whether these strands grow from the scalp. What they are fixed to tells it. Where nobody said that, those do that have the most of the skull to themselves."""
        said = {n:self.role(n).get("with") for n in self.names("strand") if self.role(n)["on"]=="head"}
        if said.get(name): return self.role(said[name])["shape"]=="head"
        open_ = [n for n,k in said.items() if not k]; return name==max(open_,key=self.of_skull) and self.of_skull(name)>0

    def of_skull(self, name):
        """How many pixels of the skull show these strands, in front and behind."""
        return sum(int((self.sheet.skull[v]&(self.own(v,name))).sum()) for v in self.sheet.skull)

    def crossing(self):
        """Where a part comes out of one that goes around it, although no view shows it there. [(inner, outer, share, by how many pixels)]"""
        out = []
        for n in self.parts:
            if n not in self.solids or n.startswith("body_") or n=="face" or self.role(n)["shape"]=="band": continue
            v = self.solids[n]; f = self.forms.get(n); m = self.parts[n]["p"]; far = None
            for k in self.within(n):
                if k not in self.parts: continue
                q,turn = self.parts[k]["p"],self.parts[k]["n"]
                # Only where the outer part is, up to its own ends in that very direction. What lies past a slanted hem has not come through the cloth.
                if f and "radius" in f: d,there = form.out_of(f,q); past = there&(d>self.step)
                else:
                    if far is None: far = nd.distance_transform_edt(v.v<.5)*v.h
                    at = (q-v.low)/v.h; d = nd.map_coordinates(far,[at[:,1],at[:,2],at[:,0]],order=1,mode="nearest"); there = (q[:,1]>m[:,1].min())&(q[:,1]<m[:,1].max())&(form.edge_of(dict(p=q,n=turn),self.ends_of(n),at=self.sheet,most=np.inf,hem=n in self.hats)>0)
                    if n in self.hats: there &= q[:,1]<self.foot_at(q[:,0],q[:,2],n)
                    past = there&(d>self.step+v.h)
                if not past.any(): continue
                for other in self.solids: # Under another garment that goes around it too it does not come out.
                    if past.any() and other!=n and other in self.parts and not other.startswith("body_") and other!="face" and self.role(other)["shape"]!="band" and (k in self.within(other) or k.startswith("body_") and self.role(other)["shape"] in ("wrap","tube")): past &= self.solids[other].at(q)<.5
                # What a view shows of it there is drawn so.
                for view in self.sheet.views():
                    s = self.sideways(k) if view=="side" else k; ids = [self.sheet.id[a] for a in ([s] if s in self.sheet.id else self.sheet.skin if k.startswith("body_") else [])]
                    x,y = self.sheet.place(view,q); o = np.any([np.zeros(self.told("figure",view).shape,bool),*(self.own(view,self.sheet.names[a-1]) for a in ids)],0); r,c = np.clip(y.astype(int),0,o.shape[0]-1),np.clip(x.astype(int),0,o.shape[1]-1); past &= ~o[r,c]
                if past.any(): out.append((k,n,round(float(past.mean()),3),round(float(d[past].max()),1)))
        return out

    def run(self):
        """Every part after all that it lies on or goes around."""
        self.head(); done = set()
        for v in ("front","back"):
            if v in self.sheet.views(): self.sheet.skull[v] = nd.binary_dilation(np.isfinite(solid.depth_map(self.parts["face"]["p"],self.told("figure",v).shape,self.sheet,v,1 if v=="front" else -1)),iterations=int(np.ceil(self.gap)))
        names = sorted([n for n in self.sheet.names if self.shown(n)],key=lambda n:self.role(n)["layer"]); self.failed = {}
        for n in names:
            if self.role(n)["shape"] in ("ear","hand"): getattr(self,self.role(n)["shape"])(n); done.add(n)
        self.hidden_ears(); last = [n for n in names if self.role(n)["shape"]=="separate"]
        def settle(n):
            if n in done or n in last: return
            done.add(n); r = self.role(n); s = r["shape"]
            for k in [*inside(n,self.sheet.names,self.roles),*(k for k in names if s=="band" and self.role(k)["shape"]=="flare" and self.role(k).get("host")==r.get("host")),*(k for k in names if base(k)==r.get("host") and (k==base(k) or k[-2:]==n[-2:] or n[-2:] not in ("_R","_L")))]:
                if k in names: settle(k)
            try: form(n,r,s)
            except ValueError as e: self.failed[n] = str(e) # Reported with the result. The other parts are made all the same.
        def form(n, r, s):
            if s in ("wrap","tube","band"): self.around_axis(n)
            elif s=="strand" and r["on"]=="head" and self.covers_scalp(n): self.strand(n)
            elif s in ("closed","flare"): getattr(self,s)(n)
            elif s in ("strand","attached"): self.attached(n)
        for n in names: settle(n)
        for n in last: self.held(n)
        return self.parts


def straight(x, y, at):
    """The straight line that comes closest to these places. A single place gives a level one."""
    mid = np.mean(x); return np.linalg.lstsq(np.c_[np.ones(len(x)),np.asarray(x)-mid],np.asarray(y),rcond=None)[0]@np.stack([np.ones(len(at)),np.asarray(at)-mid])


def item(tables, inks, view, names, step, line):
    """Something drawn once, on its own. It is as thick as it is wide, everywhere."""
    shown = [n for n in names if f"{view}/shape/{n}" in tables]; sheet = solid.Views({"front":dict(origin=float(tables[f"{view}/origin/all"]))},names,{"front":np.zeros((len(names),)*2,bool)},{"front":shown},line,{("front",n):inks[view,n] for n in shown},{})
    b = Placer.__new__(Placer); b.sheet,b.step,b.line,b.parts,b.notes,b.fixed = sheet,step,line,{},{},set()
    for n in shown: m = tables[f"{view}/shape/{n}"]; b.put(n,dict(kind="outline",view="front",mask=m,mid=np.zeros(m.shape),half=tables[f"{view}/round/{n}"]),lambda p,q,n=n: solid.paint(sheet,n,p,q,line),fine=.5)
    return b.parts
