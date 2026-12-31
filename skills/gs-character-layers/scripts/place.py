"""Logical placement: from owned pixels and joints to parts with a side, an axis, inner parts and a body.

Nothing is read from the drawing here that the measurement did not already decide, and nothing is built.
"""
import functools
import numpy as np
from scipy import ndimage as nd
import solid
import form
import branch
import rim
import shape
from solid import reaches,fill_gaps,smooth
from names import base,twin,inside,bands_of,brims,SIDES
from shapes import BODY,BONES,CHAIN,CLOTH,FALLS,FIXED,HANGS,HOME,NARROW,PIECES,onward
from shared.bones import axes as bone_axes,ends as bone_ends

# The axis that runs across a view, and the one that runs into it.
ALONG,ACROSS = dict(front=0,back=0,side=2),dict(front=2,back=2,side=0); DEEP = dict(front="d",back="d",side="w") # DEEP: which half width of a limb runs into the view.
SECTION = dict(front=(3,"w","cu"),side=(4,"d","cv")) # Which of the axes of a bone a view shows across a limb, and what a section calls half its width and the place of its middle there.
DEPTH = dict(front="side",back="side",side="front") # The view that shows how deep something lies that is built from this one.
WORD = dict(_R="_right",_L="_left") # How the joints of both sides end.
OWN_SIDE = {"":(-np.inf,np.inf),"_R":(-np.inf,0.),"_L":(0.,np.inf)} # From where to where a part lies across the front: one of a pair on its own side.
# Where the clothes of a part of the body come from: the chain it belongs to and those that go on over it, the bare part it runs into, and its sides.
UNDER = dict(torso=(("torso",),"neck",("",)),hips=(("torso",),None,("",)),upper_arm=(("arm","torso"),None,("_R","_L")),forearm=(("arm",),"hand",("_R","_L")),thigh=(("leg",),None,("_R","_L")),shin=(("leg",),None,("_R","_L")))
# The joints a limb runs between, and whether it ends there: no other limb goes on from the toes, and the foot points another way than the shin.
JOINTS = dict(torso=("neck","waist",False),hips=("waist","seat",False),upper_arm=("shoulder","elbow",False),forearm=("elbow","wrist",False),thigh=("hip","knee",False),shin=("knee","ankle",False),foot=("ankle","toe",True))
NEXT = dict(torso="hips",upper_arm="forearm",thigh="shin") # The limb that goes on from the lower joint of another one.
# The part of the body that begins at a joint, for every chain of bones in joints.bones.
BONE_AT = {("head","neck"):"face",("torso","neck"):"body_torso",("torso","waist"):"body_hips",("arm","shoulder"):"body_upper_arm",("arm","elbow"):"body_forearm",("leg","hip"):"body_thigh",("leg","knee"):"body_shin"}


def side_of(n):
    """_R or _L for a part that is one of a pair, or else nothing."""
    return n[-2:] if n[-2:] in WORD else ""


def same(l, k):
    """Whether two limbs have the same bone."""
    return np.array_equal([l["a"],l["b"]],[k["a"],k["b"]])


def round_ends(new, old):
    """How far the round ends of a limb reach with new sections. They keep their form, and change as much as the section they close."""
    return [float(c*min(new["w"][i],new["d"][i])/min(old["w"][i],old["d"][i])) for i,c in zip((0,-1),old["cap"])]


def replaced(shapes, pairs):
    """Puts new limbs in the place of old ones, wherever a shape has them for its own or for a neighbour. pairs: [(old, new)]."""
    new = lambda l: next((n for o,n in pairs if same(o,l)),l)
    for s in shapes.values(): s.update({k:[new(l) for l in s.get(k,[])] for k in ("own","near")})


def together(a, b):
    """Whether two things can belong to one another: they are not on different sides."""
    return {side_of(a),side_of(b)}!={*WORD}


def stretch(on, at):
    """For every row of a mask the first and the last place of the stretch that this place lies in. Where the place itself is off, the first comes after the last."""
    n = on.shape[1]; k = np.arange(n); row = np.arange(len(on)); before = np.maximum.accumulate(np.where(on,-1,k),1); after = np.minimum.accumulate(np.where(on,n,k)[:,::-1],1)[:,::-1]
    return before[row,at]+1,after[row,at]-1


def sampled(m, r, c):
    """A mask at these rows and columns. Beside the picture there is nothing."""
    return np.pad(m,1)[tuple(np.clip(q+1,0,k+1) for q,k in ((r,m.shape[0]),(c,m.shape[1])))]


def known_or(measured, estimated):
    """The one rule for what is not seen: a measured value where there is one, and the estimated value where there is none (nan)."""
    return np.where(np.isnan(measured),estimated,measured)


def joined(at, x, y):
    """Measured values y at the places x, joined by straight lines and level beyond the last ones. Nothing (nan) if there are none."""
    return np.interp(at,[*x,np.inf],[*y,[*y[-1:],np.nan][0]])


def filled(ys, rows, estimated):
    """Every row of values joined smoothly over those that are not known (nan). Where the first or the last value is not known, the estimated one holds there. A row in which nothing is known is the estimated one."""
    out = np.full(np.shape(rows),np.nan)
    for i in np.flatnonzero(np.isfinite(rows).any(1)): q,e = rows[i],estimated[i]; out[i] = fill_gaps(ys,q,np.isfinite(q),[(float(ys[j]),float(e[j])) for j in (0,-1) if np.isfinite(e[j])])
    return known_or(out,estimated)


def kept_wide(ends, ys, rows, wrap):
    """The ends of a part at these rows, outward counted positive. An open garment does not turn inward below its widest place: its hem is drawn round there, and that is its edge and not its width.
    Only the lower half of its own rows counts: above that the widest place can be the shoulders. ends: nan where nothing was measured. In that half such a row has the widest end above it. rows: its first and last row. wrap: whether it is such a garment."""
    top,low = rows; lower = wrap&(ys>=top+(low-top+1)//2); out = np.where(lower,np.maximum.accumulate(np.where(lower&np.isfinite(ends),ends,-np.inf),-1),ends); return np.where(np.isfinite(out),out,np.nan)


def plane_at(f, x, z):
    """The height of the plane in which a closed shape ends, at these places. f: from foot_plane."""
    return f[0]*x+f[1]*z+f[2]*z*z+f[3]


def outward(x, y, sign):
    """The line through these places that bends one way only: the outermost one for sign 1, the innermost one for sign -1."""
    q = []
    for e in zip(x,y):
        while len(q)>1 and sign*((q[-1][1]-q[-2][1])*(e[0]-q[-2][0])-(e[1]-q[-2][1])*(q[-1][0]-q[-2][0]))<=0: q.pop()
        q.append(e)
    return np.array(q).T


def rows_of(m):
    """The first row of a mask, and the one after its last."""
    y = np.flatnonzero(m.any(1)); return y[0],y[-1]+1


def body_config(names, roles, table, points, frame, step, build):
    """Which measured part tells what about the hidden body. Follows from the chains the parts belong to."""
    from skeleton import outline
    of = lambda n:roles[base(n)]; rows_ = lambda n,v:np.array([r[0] for r in table[n]["visible"][v]]); front,side = ([n for n in names if n in table and v in table[n]["visible"]] for v in SECTION)
    cover = lambda chain,s="":[n for n in front if chain in of(n)["limbs"] and together(n,s)]; some = lambda q:{k:v for k,v in q.items() if v}
    # The slope of the shoulders ends at the bare neck, above the collar. The shoulder can lie under the cloth of the trunk, where the seam of the sleeve sits lower.
    own = some({(limb,s):cover(q[0][0],s) for limb,q in UNDER.items() for s in q[2]}); bare = lambda limb,s:{f"{UNDER[limb][1]}{s}"}&{*front}
    cfg = dict(build=build,step=step,frame=frame,head="face",inside={limb+s:list(dict.fromkeys([*q,*(n for c in UNDER[limb][0][1:] for n in cover(c,s)),*bare(limb,s)])) for (limb,s),q in own.items()},girth={},depth={},feet=some({"foot"+s:[n for n in front if of(n).get("foot") and side_of(n)==s] for s in WORD}))
    for s,word in WORD.items():
        for joint,chain in (("wrist","arm"),("knee","leg")):
            # Both arms and both legs hang alike in a design drawing, and the side view shows only the near one. The part that lies nearest to the joint there tells its depth.
            at = points[joint+word][1]; near = {n:(max(ys.min()-at,at-ys.max(),0),np.ptp(ys)) for n in side if of(n)["on"]==chain for ys in [rows_(n,"side")]}
            cfg["depth"].update({joint+word:n for n in sorted(near,key=near.get)[:1]})
    cfg["girth"].update({n:dict(id=n,y=neck_rows(table,"front")) for n in {"neck"}&{*front}})
    # A width counts only where both of its edges are seen. skeleton.py needs three of them.
    whole = lambda g: sum(np.isfinite(e).all() and g["y"][0]<=y<=g["y"][1] for y,e in outline(table,[g["id"]],"front",g["y"]).items())
    cfg["girth"] = {k:g for k,g in cfg["girth"].items() if whole(g)>=3}
    return cfg


def fit_body(table, names, roles, points, axes, frame, step, build, unit):
    """table: from table_of. unit: the raster of the pose model. The joints were evened out and measured since, so it can no longer be read off them."""
    import skeleton
    cfg = body_config(names,roles,table,points,frame,step,build); d = table["face"]
    # Hair or a hat can cover the profile. The outermost skin that shows, or else half the width of the face, tells how far it comes forward.
    c,way = d["side_axis"] = d["side_axis"] or [0.,1]; d["visible"].setdefault("side",[[y,c-(b-a)/2,c+(b-a)/2] for y,a,b in d["visible"]["front"]])
    if sum(np.isfinite(q[1]) for q in skeleton.outline(table,["face"],"side").values())<3: d["hidden"]["side"] = []
    rows,shapes,report,problems = skeleton.fit(cfg,table,points,unit)
    drawn_neck(shapes,table); neck_shows(shapes,table); far_limbs(shapes,axes,report)
    for s in shapes.values():
        for l in [*s["own"],*s.get("near",[])]: l["cap"] = bone_ends(l) # How far both round ends of every limb reach.
    return cfg,shapes,report,problems


def far_limbs(shapes, axes, report):
    """The side view shows one arm and one leg. The far ones lie as deep as these, joint by joint."""
    near,far = {-1:("_L","_R"),1:("_R","_L")}[axes.get("side",{}).get("facing",-1)]
    replaced(shapes,[(l,dict(l,a=[*l["a"][:2],k["a"][2]],b=[*l["b"][:2],k["b"][2]])) for n in (*BONES["arm"],"hand",*BONES["leg"]) if {n+near,n+far}<={*shapes} for k,l in zip(shapes[n+near]["own"],shapes[n+far]["own"])])
    joints = report["joints"]
    for n,q in joints.items(): q["final"] = [*q["final"][:2],joints.get(n.replace(WORD[far],WORD[near]),q)["final"][2]]


def neck_rows(table, view):
    """[first, last] row of the neck alone. Where its outline bends most, away from the neck, the shoulders begin."""
    q = np.array(table["neck"]["visible"][view],float); y,i = np.unique(q[:,0],return_inverse=True); a,b = np.full(len(y),np.inf),np.full(len(y),-np.inf); np.minimum.at(a,i,q[:,1]); np.maximum.at(b,i,q[:,2])
    w = nd.gaussian_filter1d(b-a,1.,mode="nearest"); i = int(w.argmin()); w = w[i:]
    return [int(y[0]),int(y[len(y)-1-int(np.argmax((np.linspace(w[0],w[-1],len(w))-w)[::-1]))])]


def drawn_neck(shapes, table):
    """Where both edges of a bare neck show, its place and thickness are those of the drawing. A view that shows none leaves the estimated ones."""
    from skeleton import outline
    limb = shapes["neck"]["own"][0]; a,b = np.asarray(limb["a"],float),np.asarray(limb["b"],float); t = np.asarray(limb["t"],float); y = a[1]+t*(b[1]-a[1]); even = lambda q: nd.gaussian_filter1d(q,2,mode="nearest")
    views = [v for v in SECTION if v in table.get("neck",{}).get("visible",{})]
    for view in views:
        _,w,c = SECTION[view]; axis = ALONG[view]; last = neck_rows(table,views[0])[1]; e = {k:q for k,q in outline(table,["neck"],view).items() if np.isfinite(q).all() and q[1]>q[0] and k<=last}
        k = sorted(e); q = np.array([e[i] for i in k],float).reshape(-1,2); bone = a[axis]+(y-a[1])/(b[1]-a[1])*(b[axis]-a[axis])
        limb.update(zip((c,w),known_or([joined(y,k,even(q.mean(1)))-bone,joined(y,k,even(np.ptp(q,axis=1)/2))],[limb[c],limb[w]]).round(3).tolist()))
    replaced(shapes,[(limb,limb)]) # The neighbours melt into the neck as it is now.


def neck_shows(shapes, table):
    """Down to where the neck is as wide as it is drawn: the last row that shows both of its edges, or two thirds of its length."""
    from skeleton import outline
    limb = shapes["neck"]["own"][0]; top,low = limb["a"][1],limb["b"][1]
    shapes["neck"]["shows"] = float(max([k for n in {"neck"}&{*table} for k,q in outline(table,[n],"front").items() if np.isfinite(q).all()],default=top+(low-top)*2/3))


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
    limb.update(t=t.tolist(),**{q:v.tolist() for q,v in new.items()})
    # The trunk goes on upward with the very same sections, so that the two lie in one another and neither ends on the skin.
    up = (y>=start)&(y<y[-1]-.5); A,B,C,D = (np.asarray(q,float) for q in (trunk["a"],trunk["b"],limb["a"],limb["b"])); far = bone_ends(trunk)[1]; h = (y[up]-A[1])/(B[1]-A[1]); rows = dict(w=new["w"][up],d=new["d"][up])
    for q,i in (("cu",0),("cv",2)): rows[q] = C[i]+t[up]*(D[i]-C[i])+new[q][up]-(A[i]+h*(B[i]-A[i]))
    trunk.update({q:[*v.tolist(),*trunk[q]] for q,v in rows.items()},t=[*h.tolist(),*trunk["t"]],cap=[float(min([*rows["w"][:1],*rows["d"][:1]],default=1.)),float(far)])
    replaced(shapes,[(limb,limb),(trunk,trunk)])


def slope_of_shoulders(shapes, room):
    """The trapezius runs from the side of the neck down to the tip of the shoulder. Without it the trunk goes straight up beside the neck and
    stands on the shoulders like a step. Between these two places the outline is the straight line, or where the clothes leave less room than that,
    the widest line inside of them that only bends outward. room: half the width the clothes leave, for every pixel row."""
    limb,trunk,*arms = (shapes[n]["own"][0] for n in ("neck","torso","upper_arm_R","upper_arm_L")); start = float(shapes["neck"]["shows"])
    old = np.asarray(trunk["t"],float); a,b = np.asarray(trunk["a"],float),np.asarray(trunk["b"],float); t = np.linspace(old[0],old[-1],max(len(old),int(abs((old[-1]-old[0])*(b[1]-a[1])))+1)); y = a[1]+t*(b[1]-a[1]); row = {k:np.interp(t,old,trunk[k]) for k in ("w","d","cu","cv")}
    out = float(np.mean([abs(l["a"][0]) for l in arms])); top = float(np.mean([l["a"][1]-bone_ends(l)[0] for l in arms])); tip = max(top,start+1)
    q = np.arange(start,tip+.5); line = np.interp(q,[start,tip],[float(np.interp(start,y,row["w"])),out])
    line[1:-1] = np.minimum(line,np.interp(q,np.arange(len(room))+.5,room)-shapes["torso"]["blend"]*np.log(2))[1:-1] # Where the neck and the trunk lie in one another, the skin that flows over both stands out by that much more.
    # Down to the tip of the shoulder that line is the outline, for the trunk and for the root of the neck inside of it. From there to the armpit
    # the arm goes on, and the trunk comes back to its own width evenly. All at once it would leave a ledge across the chest.
    edge_ = outward(q,line,-1); pit = max(l["a"][1]+bone_ends(l)[0] for l in arms); k = np.clip((y-top)/max(pit-top,1.),0,1); k = k*k*(3-2*k)
    row["w"] = np.where(y<start,row["w"],np.where(y<=top,np.interp(y,*edge_),np.maximum(row["w"],out+(row["w"]-out)*k)))
    y_ = limb["a"][1]+np.asarray(limb["t"],float)*(limb["b"][1]-limb["a"][1]); limb["w"] = np.where(y_<start,limb["w"],np.interp(y_,*edge_)).tolist()
    trunk.update(t=t.tolist(),**{q:v.tolist() for q,v in row.items()}); replaced(shapes,[(limb,limb),(trunk,trunk)])


def at_view(view, along, ys):
    """The points at these heights that lie at these places across a view, in the plane through the middle."""
    p = np.zeros((len(ys),3)); p[:,1] = ys; p[:,ALONG[view]] = along; return p


class Placer:
    """Settles the values of every part, from the inside out. No surface is made here, and no splat is laid.

    The values of a part already keep it clear of what lies inside of it and inside of what lies over it, see shape.py.
    So nothing has to be pushed, cut or left out once its surface is made of them."""
    def __init__(self, sheet, roles, shapes, joints, marks, step, line, slim=None, clear=None, features=None, tables=None):
        self.sheet,self.roles,self.shapes,self.joints,self.marks,self.step,self.line = sheet,{**{"body_"+base(n):dict(shape="skin",layer=0,limbs=[],on={**HOME,**CHAIN}.get(base(n),"torso"),unit="body") for n in [*shapes,"ear"]},**roles},shapes,joints,marks,step,line # The estimated body stands in the same table as what is drawn.
        self.brows = {}
        self.values,self.places,self.colors,self.sizes,self.given,self.deep = {},{},{},{},{},{}; self.notes,self.forms = {},{}; self.grows = {}; self.hats,self.slim,self.strands,self.features = {},slim or {},{},features or {}
        sheet.skin = [n for n in sheet.names if roles[base(n)].get("skin") or n=="face"]
        brims(sheet,roles)
        self.middle = float(shapes["torso"]["own"][0]["a"][2]) # How deep the axis of the figure lies.
        self.clear = {n:max(float(q),step) for n,q in (clear or {}).items()}
        self.gap = min(self.clear.values(),default=max(line,step)) # Every step in an outline is the cloth and the air under it. The least of them comes closest to the cloth alone. Where the drawing shows no cloth edge over what it covers: the thinnest thing it shows, its line.
        self.clear.update({n:0. for n in [*sheet.names,*roles] if roles[base(n)].get("skin") or roles[base(n)]["shape"]=="separate"}) # Skin has no cloth on it, and a thing in the hand goes around nothing.
        self.ends = {} # Measured: what lies beyond both ends of every part.
        self.columns = {} # Measured: both ends of every part column by column.
        self.tables = tables or {} # Measured: see gauge.tables.
        self.lines = {} # Measured: the lines every part begins and ends at.
        self.body()

    def own(self, view, name):
        """The outline of a part in a view. It is empty where the view does not show the part."""
        return self.told("shape",view,name)
    def told(self, kind, view, name="all"):
        """What was measured of a part in a view."""
        return self.tables[f"{view}/{kind}/{name}"]
    def allowed(self, view, name):
        """Where a view lets a part lie. Over the head a brim is the near half: the hair goes on below it."""
        return self.told("may",view,name)&~(self.told("brim",view,name)&np.logical_not(self.sheet.skull.get(view,False)))
    @functools.lru_cache(None)
    def may(self, view, name):
        """Signed distance in pixels to that place, positive inside. It depends on where the skull is: see run."""
        return solid.evened(self.allowed(view,name),self.line)
    def toward(self, view):
        """Which way along the axis that runs into a view its viewer stands."""
        return dict(front=1,back=-1,side=-self.sheet.facing)[view]
    def stray(self):
        """How far two views usually disagree about the same edge."""
        return float(self.told("stray","all"))
    def role(self, n): return self.roles[base(n)]
    def names(self, shape): return sorted([n for n in self.sheet.names if self.role(n)["shape"]==shape and self.shown(n)],key=lambda n:self.role(n)["layer"])
    def shown(self, n): return any(self.sheet.seen(v,n) for v in self.sheet.views())
    def is_wrap(self, n):
        """Whether it is a garment that hangs open below: see kept_wide."""
        return self.role(n)["shape"]=="wrap"
    def gap_of(self, n):
        """How far this part keeps from what it covers: as measured on it, or else as usual in this drawing. A hem that stands out tells nothing about the cloth above it."""
        return min(self.clear.get(n,self.gap),self.gap)

    def put(self, name, q, color, fine=None, **note):
        """The one place where the values of a part are kept: by them every later part knows where it lies. color: its values, see color.py. The surface comes later, see surface.py.
        Its corners are as close as the pixels, so no drawn color is lost. A splat is round and reaches out over the surface by about two spacings. Shapes with narrow ends and gaps get half the spacing, or that would fill them."""
        self.values[name] = q = shape.known(q,self.step); self.places[name] = q["places"]; self.colors[name] = color; self.sizes[name] = self.step*(fine or 1-.5*(self.role(name)["shape"] in NARROW)); self.notes.setdefault(name,{}).update(note)
        if not len(self.places[name]): raise ValueError(name+": nothing is left between its measured ends")

    def kept(self, drawn, move):
        """What the surface of every part is made of: its values, its color and how close its corners are. drawn: the name of the tables that hold its picture. move: how far it goes from there to its place."""
        return {n:dict(value=shape.plain(q),color=self.colors[n],size=self.sizes[n],drawn=drawn,move=move) for n,q in self.values.items()}

    # ---- where the parts lie

    def whole(self, n):
        """All of a part, as others go around it or lie on it."""
        return shape.held(self.values[n])

    def among(self, n, v):
        """The places of a part that are held."""
        p = self.places[n]; return p[shape.outside(v,p)<=0]

    def depth(self, name, view, sign):
        """How far toward one side a part comes at the middle of every pixel of a view. -inf where there is none of it. sign: from which side one looks along the axis that runs into the view."""
        if (name,view,sign) not in self.deep:
            p = self.places[name]; x,y = self.sheet.place(view,p); self.deep[name,view,sign] = shape.above(self.told("figure",view).shape,y-.5,x-.5,sign*p[:,ACROSS[view]],shape.air(0,self.step))
        return self.deep[name,view,sign]

    # ---- the body

    def pairs(self):
        """The views that show how wide and how deep the body is, with what a section calls that there: (view, axis of the bone, half width, middle)."""
        return [(v,*q) for v,q in SECTION.items() if v in self.sheet.views()]

    def room_in(self, view):
        """Where a view leaves room for the body: inside of the clothes, and where skin is drawn."""
        return np.any([self.body_room(k,view) for k in self.shapes if k not in ("cranium","head")],axis=0)|self.told("skin",view)

    def half_room(self):
        """Half the width of that room around the middle of the figure in front, for every pixel row. Rows without any clothes set no limit."""
        room = self.room_in("front"); x = self.sheet.across("front",np.arange(room.shape[1])+.5); far = np.where(room|~room.any(1)[:,None],np.inf,abs(x)[None])
        return np.minimum(*(far[:,k].min(1,initial=np.inf) for k in (x<0,x>=0)))

    def body(self):
        # The face is lit from the front. Its most usual color is that of the skin.
        self.skin = self.told("usual","front","face")
        self.bare = [n for n in self.sheet.names if self.role(n)["shape"]=="skin" and self.shown(n)]
        self.drawn_limbs(); self.confine(); self.drawn_limbs(); root_of_neck(self.shapes); slope_of_shoulders(self.shapes,self.half_room()) # What makes the hidden part narrower does not change the part that shows.
        rooms = []
        for view,*_ in self.pairs(): room = self.room_in(view); rooms.append((view,solid.signed(room|(np.arange(len(room))[:,None]<self.joints["chin"][1]))+self.loose(view),self.sheet.axes[view]["origin"],self.sheet.facing))
        drawn = {dict(face="head").get(n,n) for n in [*self.names("head"),*self.names("hand")]}
        for n in [n for n in self.shapes if n not in {"cranium",*drawn}]: self.put("body_"+n,self.limb(n,rooms),self.bare_color(n),shape="estimated from the joints and the table of the body") # A hand that shows in no view is still there, with the shape the body table gives it. Where a hand or the face is drawn, that is built, and no estimated one.

    def limb(self, n, rooms):
        """What the skin of a limb is made of: its own sections, those of all other limbs, and how softly they flow into each other. The skin of the body is one, so every limb has the same sections and flows as softly as the others. rooms: per view where skin can be, see shape.out_limb."""
        shape_ = self.shapes[n]; limbs = {k:q for k,q in self.shapes.items() if k not in ("head","cranium")} # The neck goes on up into the head. The jaw of that is drawn, and not where the usual one is.
        return dict(kind="limb",own=shape_["own"],near=[l for k,q in limbs.items() if k!=n for l in q["own"]],blend=min(float(q["blend"]) for q in limbs.values()),rooms=rooms,floor=shape_.get("floor",np.inf))

    def bare_color(self, name):
        """Skin has the color it is drawn with where it shows, and the most usual color of the face elsewhere. name: the part of the body. Only skin that is drawn on the same limb tells its color."""
        drawn = [k for k in self.sheet.skin if self.role(k)["on"]==self.role("body_"+name)["on"]]; return dict(by="bare",drawn=drawn,skin=self.skin)

    def drawn_limbs(self):
        """Arms and legs whose skin shows are as thick as they are drawn, section by section. Cloth gives the body no shape.
        From the last section that shows, the shape goes over into the estimated one toward the next joint."""
        limbs = [n for n in self.shapes if base(n) in CHAIN]; new,found,pairs = {},{},[]; s = max(1.,self.line/2) # The head and the hands have a way of their own.
        for name in limbs:
            l = self.shapes[name]["own"][0]; size = bone_axes(l)[1]; old = np.asarray(l["t"],float); t = np.linspace(old[0],old[-1],max(len(old),int(np.ceil((old[-1]-old[0])*size/2))+1)); new[name] = dict(l,t=t,**{k:np.interp(t,old,l[k]) for k in ("w","cu","d","cv")})
            for view,*pick in self.pairs(): found[name,view] = t,*self.sections_of(view,new[name],*pick)
        for name in limbs:
            now = new[name]; t = now["t"]; told = [(view,half,off,[q for q in (found[name,view],found[twin(name),view]) if q[1].any()][:1]) for view,_,half,off in self.pairs()] # Where a view does not show it, the other one tells.
            for view,half,off,got in told:
                for t_,ok,scale,move in got:
                    even = lambda q: np.interp(t,t_,nd.gaussian_filter1d(np.interp(t_,t_[ok],q[ok]),s,mode="nearest")); at = np.flatnonzero(ok); fade = np.interp(np.interp(t,t_,np.arange(len(t_))),[-1,at[0],at[-1],len(t_)],[0,1,1,0])
                    now[off] = now[off]+even(move)*fade; now[half] = now[half]*(1+(even(scale)-1)*fade); self.notes.setdefault("body_"+name,{})[half] = f"measured in the {view} view over {round(float(ok.mean()),2)} of its length, the rest estimated toward the next joint"
            pairs += [(self.shapes[name]["own"][0],dict(now,**{k:now[k].tolist() for k in ("t","w","cu","d","cv")},cap=round_ends(now,self.shapes[name]["own"][0])))]*any(q[-1] for q in told)
        replaced(self.shapes,pairs)

    def across_limb(self, view, l, t, pick, wide, off):
        """The pixels of a view that lie across a limb at these sections: half the width and the middle of every section, the distances from the bone, and the rows and columns there."""
        ax = bone_axes(l); half,mid = (np.interp(t,l["t"],l[k]) for k in (wide,off)); most = np.ceil((2*half+abs(mid)).max())+2; reach = np.arange(-most,most+1)
        x,y = self.sheet.place(view,ax[0]+(t*ax[1])[:,None,None]*ax[2]+reach[None,:,None]*ax[pick]); return half,mid,reach,np.floor(y).astype(int),np.floor(x).astype(int)

    def sections_of(self, view, l, pick, wide, off):
        """(which sections show both edges, their width against the usual one, how far their middle is moved)."""
        half,mid,reach,r,c = self.across_limb(view,l,l["t"],pick,wide,off); row = np.arange(len(half)); at = abs(reach-mid[:,None]).argmin(1); none = np.zeros(self.told("figure",view).shape,bool)
        skin = [*((self.own(view,n),self.told("clear",view,n)) for n in self.bare if self.sheet.seen(view,n)),(none,none)]; on,real = (np.stack([sampled(np.asarray(q[k],bool),r,c) for q in skin]) for k in (0,1))
        which = on[:,row,at].argmax(0); on,real = on[which,row],real[which,row]; i,j = stretch(on,at); last = len(reach)-1; a,b = reach[np.clip(i,0,last)],reach[np.clip(j,0,last)]; got = (b-a+1)/2; far = np.ceil(2*half+abs(mid))+2
        ok = on[row,at]&(a>-far)&(b<far)&real[row,np.clip(i-1,0,last)]&real[row,np.clip(j+1,0,last)]&(got>self.step); return ok,np.where(ok,got/half,1),np.where(ok,(a+b)/2-mid,0)

    def confine(self):
        """Clothes tell where the body cannot be, never what shape it has. The sections keep the form that anatomy gives them.
        Only one factor for the thickness and one shift per joint are free, and both change evenly from joint to joint. The body
        gets as thick as the clothes leave room for, at most as thick as estimated and at least as the slimmest of the table."""
        from scipy.optimize import linprog
        new = {n:(q["own"][0],dict(q["own"][0])) for n,q in self.shapes.items() if base(n) in JOINTS}; arr = lambda q: np.asarray(q,float); note = lambda n: self.notes.setdefault("body_"+n,{})
        for view,pick,wide,off in self.pairs():
            rows,least,ids,ends_ = [],{},{},{}
            for name,(l,_) in new.items():
                *k,last = JOINTS[base(name)]; p,q = ends_[name] = [ids.setdefault(j+side_of(name),len(ids)) for j in k]; least.update({i:max(least.get(i,0.),self.slim.get(name,1.)) for i in (p,q)}); size = bone_axes(l)[1]
                rows += [(p,q,t,half,mid,lo,hi,min(min(t,1-t+last)*size/half,1.)) for t,half,mid,lo,hi in self.sections_in(self.body_room(name,view),view,l,pick,wide,off,self.line)] # Near a joint two limbs share one outline, so a section counts the less the closer to it it lies, against its own width.
            # Per joint a factor and a shift, per section how far it stands out on either side. What stands out counts on both sides,
            # what the body loses once: a limb gets thinner where most of it has no room, not because of one dent in a hem.
            n,m = len(ids),len(rows); weigh = np.array([q[-1] for q in rows]); A,B = np.zeros((2*m+2*n,3*n+m)),np.zeros(2*m+2*n); cost = np.r_[np.zeros(2*n),2*weigh,np.full(n,1/2)]
            for i,(p,q,t,half,mid,lo,hi,much) in enumerate(rows):
                cost[p] -= much*half*(1-t); cost[q] -= much*half*t
                for j,sign,end in ((2*i,1,hi),(2*i+1,-1,-lo)): A[j,[p,q]] = half*(1-t),half*t; A[j,[n+p,n+q]] = sign*(1-t),sign*t; A[j,2*n+i] = -1; B[j] = end-sign*mid
            # The last columns are the sizes of the shifts, so that the body stays where its joints are if it fits there.
            for i in range(n): A[2*m+2*i,[n+i,2*n+m+i]] = 1,-1; A[2*m+2*i+1,[n+i,2*n+m+i]] = -1,-1
            size = max(r[3] for r in rows); x = linprog(cost,A,B,bounds=[(min(least[i],1.),1.) for i in range(n)]+[(-size,size)]*n+[(0,None)]*(m+n)).x
            for name,(l,now) in new.items():
                p,q = ends_[name]; t = np.clip(arr(l["t"]),0,1); now[wide] = (arr(l[wide])*(x[p]*(1-t)+x[q]*t)).tolist(); now[off] = (arr(l[off])+x[n+p]*(1-t)+x[n+q]*t).tolist(); note(name)["room_"+view] = [round(float(x[p]),2),round(float(x[q]),2)]
        for view,pick,wide,off in self.pairs():
            # One factor for a joint leaves single places, such as the slope from the neck to the shoulder, outside of the clothes. There the
            # section gives way on that side alone, all the way: what is hidden lies inside of what hides it. A limb changes its thickness over
            # a length like its own thickness, so it gives way that evenly, and across a joint as one limb. A dent as short as a hem would be
            # the print of the clothes. The clothes stay a limit: nothing gets thicker by this.
            seen_ = {}
            for name,(l,now) in new.items():
                k,half,mid,lo,hi = self.sections_in(self.body_room(name,view),view,now,pick,wide,off,-.5).T; seen_[name] = k,half,np.clip([lo-(mid-half),mid+half-hi],0,half*3/4)
            for name,(k,half,out_) in seen_.items():
                now = new[name][1]; before,after = (seen_.get(f"{q.get(base(name))}{side_of(name)}",(0,0,out_[:,:0]))[2] for q in ({b:a for a,b in NEXT.items()},NEXT)); even = float(np.median(half))/self.step; whole = np.hstack([before,out_,after])
                low_,high_ = (nd.gaussian_filter1d(nd.maximum_filter1d(q,4*int(np.ceil(even))+1,mode="nearest"),even,mode="nearest")[before.shape[1]:before.shape[1]+len(k)] for q in whole)
                old = arr(now["t"]); t = np.unique(np.r_[old,k]); more = {q:np.interp(t,old,arr(now[q])) for q in ("w","d","cu","cv")}; a_,b_ = np.interp(t,k,low_),np.interp(t,k,high_)
                more[wide] = more[wide]-(a_+b_)/2; more[off] = more[off]+(a_-b_)/2; now.update(t=t.tolist(),**{q:e.tolist() for q,e in more.items()}); note(name)["cut_"+view] = round(float(max(low_.max(),high_.max())),1)
        for name,(l,now) in new.items():
            now["cap"] = round_ends(now,l)
        for name in [n for n in new if JOINTS[base(n)][2] and "side" in self.sheet.views()]:
            # The whole foot gets as long as its footwear leaves room for.
            now = new[name][1]; room = self.body_room(name,"side"); ax = bone_axes(now); far = np.arange(0,2*ax[1],self.step); u,v = (np.interp(far/ax[1],now["t"],now[k])[:,None] for k in ("cu","cv")); long_ = now["t"][-1]*ax[1]+bone_ends(now)[1]
            x,y = self.sheet.place("side",ax[0]+far[:,None]*ax[2]+u*ax[3]+v*ax[4]); ok = sampled(room,np.floor(y).astype(int),np.floor(x).astype(int)); a = arr(now["a"]); now["b"] = (a+(arr(now["b"])-a)*min([long_,*far[ok]][-1]/long_,1.)).tolist()
        replaced(self.shapes,list(new.values()))

    def sections_in(self, room, view, l, pick, wide, off, slack):
        """[(t, half, middle, from, to)]: every section of a limb that has room, and the stretch of the room it lies in. slack: how much further that stretch reaches."""
        t = np.linspace(0,1,max(3,int(np.ceil(bone_axes(l)[1]/self.step))+1)); half,mid,reach,r,c = self.across_limb(view,l,t,pick,wide,off); away = abs(reach-mid[:,None]); lab = nd.label(sampled(room,r,c)&(away<=2*half[:,None]),[[0,0,0],[1,1,1],[0,0,0]])[0]
        size = np.bincount(lab[away<=half[:,None]],minlength=lab.max()+1)[lab]*(lab>0); i,j = stretch(lab>0,size.argmax(1)); ok = size.max(1)>0
        # An outline is as exact as its line is wide. A step in it that is shorter than that is none.
        even = lambda q: nd.median_filter(q,2*int(np.ceil(self.line))+1,mode="nearest"); last = len(reach)-1; return np.stack([t[ok],half[ok],mid[ok],even(reach[np.clip(i,0,last)][ok])-.5-slack,even(reach[np.clip(j,0,last)][ok])+.5+slack],1)

    def body_room(self, name, view):
        """Where a limb of the body may lie in a view: inside of what goes around it, less the thickness of all that, or where its skin shows.
        The far arm and leg have the picture of the near ones."""
        chain = CHAIN.get(base(name),"torso"); role = self.role; shown = {n:k for n in self.sheet.names for k in [self.drawn_as(view,n)] if k}; rooms = []
        for n in [n for n in shown if together(n,name) and (chain in role(n)["limbs"] or role(n).get("skin") and role(n)["on"]==chain)]:
            # Between this part and the skin lies everything that it goes around here, each with its own thickness.
            under = [q for q in inside(n,self.sheet.names,self.roles) if chain in role(q)["limbs"] and q in shown]; k = shown[n]
            rooms.append(self.may(view,k)-self.layers_over(k,view)-self.gap_of(n)-sum(self.gap_of(q)*(self.may(view,shown[q])>0) for q in under))
        return np.max(rooms,0)>0 if rooms else solid.signed(self.told("figure",view))>self.gap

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
        near = {-1:"_L",1:"_R"}[self.sheet.facing]; return next((k for k in sorted([n,twin(n)],key=lambda k:side_of(k)!=near) if self.sheet.seen("side",k)),None)

    def body_under(self, name):
        """What a part goes around of the body, on its own side: the limbs that it covers, and those that these hang from, as a thigh does from the hips."""
        a,b = OWN_SIDE[side_of(name)]; limbs = onward(self.role(name)["limbs"],HANGS)
        return {n:shape.held(v,left=(a,a),right=(b,b)) for n,v in self.values.items() if self.role(n)["shape"] in BODY and self.role(n)["on"] in limbs and together(n,name)}

    def across_front(self, name, ys):
        """From where to where a part reaches across the front, row by row: its measured ends. Where one is hidden or not drawn, it is estimated: as far out as the part is seen, or as the body under it and the air between, whichever is further. Where neither tells anything there is none (nan). At a round hem it stays as wide as above."""
        rows = self.rows(name)[:2]; wrap = self.is_wrap(name); body = [self.lying_on(self.among(n,v),ys)[:2] for n,v in self.body_under(name).items()]; out = []
        for k,way,sign in ((0,np.fmin,-1),(1,np.fmax,1)):
            measured,seen = reaches(self.sheet,("front","back"),name,ys,k); under = way.reduce([np.full(len(ys),np.nan),*(q[k] for q in body)])+sign*self.gap_of(name); out.append(np.clip(known_or(sign*kept_wide(sign*measured,ys,rows,wrap),way(seen,under)),*OWN_SIDE[side_of(name)]))
        return out

    def within(self, name):
        """What this part goes around: of everything that was built before it and that lies further in, all that lies between its two ends as one sees it from in front, over its rows and a little beyond. What reaches out past them shows beside it in the drawing too, and it does not go around that.
        The body is built before all clothes. Of it only those limbs count that the part covers, and those that they go on to. A hand that is drawn before a coat is not in the coat. A plate that grows out of the part is not in it either: the part ends before that."""
        me = self.role(name); limbs = onward(me["limbs"],HANGS,FALLS); made = [*self.values,name]; top,low,_ = self.rows(name); more = 2*(self.step+1+self.gap_of(name)); out = {}
        ys = np.arange(int(np.floor(top-more)),int(np.ceil(low+more))+1); left,right = self.across_front(name,ys)
        for n in [n for n in sorted({*made[:made.index(name)]}-{*self.sheet.grown.get(name,())},key=made.index) if self.role(n)["layer"]<=me["layer"] and (self.role(n)["shape"] not in BODY or self.role(n)["on"] in limbs)]:
            out[n] = shape.held(self.values[n],ys,left,right)
        return {n:v for n,v in out.items() if len(self.among(n,v))}

    def host(self, name):
        """The part a band is wound around: the one its role names, or else the outermost it goes around, or else the head."""
        return [*self.named(name,self.values),*sorted(self.within(name),key=lambda n:-self.role(n)["layer"]),"face"][0]

    def named(self, name, among):
        """Those of these parts that the role of a part names as the one it is fixed to."""
        h = self.role(name).get("host"); return [n for n in among if base(n)==h and together(n,name)]

    def plan(self):
        """What is settled before anything is built: what each part goes around, its rows, and whether it may be open.
        A part that is not open is a closed shell. Views that disagree about it then change its size, never make a hole."""
        return {n:dict(around=sorted(self.within(n)),rows=[*self.rows(n)[:2]],open=bool(self.role(n).get("open")),unit=self.unit_of(n)) for n in self.sheet.names if self.shown(n)}

    def rows(self, name):
        """The rows a part covers in all views together, continued under what hides it. Where it ends at every place between them is told by its lines: see form.line_at."""
        r = self.role(name); s = side_of(name); q = np.array([self.told("rows",v,k) for v,k in self.views_of(name)]); lo,hi = int(q[:,0].min()),int(q[:,1].max())
        # Its own joint, or else the middle of both sides.
        to = r.get("to",""); at = [np.mean([self.joints[n][1] for n in q]) for q in ([to+WORD.get(s,"")],[to+e for e in WORD.values()],[to]) if {*q}<={*self.joints}]
        # Under what hides its upper end it begins at the top of the bone it begins on, as much further out as it is thick. Both of a pair begin alike.
        bone_ = BONE_AT.get((r["on"],r.get("from")),""); first = [float(self.places[bone_+e][:,1].min()) for e in ("","_R","_L") if bone_+e in self.places]
        usual = [min(first,default=lo+self.gap_of(name))-self.gap_of(name),[*at,hi][0]]; top,low = known_or(np.where([self.covered(name,0,lo),self.covered(name,1,hi)],np.nan,[lo,hi]),usual) # A covered end is not measured.
        return min(lo,int(top)),max(hi,int(low)),lo

    def covered(self, name, end, row):
        """Whether the part goes on under another one that can be taken off, in the views where it ends at this row. Columns that show their own end keep it: each has its measured line."""
        got = [(abs(self.ends[v,n,key][0]-row),v,n,self.ends[v,n,key][1]) for key in [("top","bottom")[end]] for v,n in self.views_of(name) if (v,n,key) in self.ends]
        least = min(q[0] for q in got); hid = lambda v,n,q: q and self.sheet.hides[v][self.sheet.id[q]-1,self.sheet.id[n]-1] and self.unit_of(q)!=self.unit_of(n)
        return any(hid(v,n,q) for d,v,n,met in got if d==least for q in met)

    def sections(self, name, ys, hold, flare):
        """Left, right, back and front of a part at every height: its measured edges, joined where something hides them, and at least around what it holds there."""
        sheet = self.sheet; pad = self.gap_of(name); sign = np.array([-1,1,-1,1])[:,None]; views = (("front","back"),name),(("side",),self.sideways(name) or name)
        edges = np.array([[reaches(sheet,v,n,ys,k) for k in (0,1)] for v,n in views]).reshape(4,2,len(ys)); e,least = edges[:,0],edges[:,1]; self.notes.setdefault(name,{})["edges_seen"] = dict(zip(("left","right","back","front"),np.isfinite(e).mean(1).round(2).tolist()))
        none = np.full((4,len(ys)),np.nan); need = filled(ys,sign*np.fmax.reduce([none,*(sign*np.array(self.lying_on(self.among(n,v),ys)) for n,v in hold.items())])+sign*pad,none)
        seen = sign*kept_wide(sign*e,ys,self.rows(name)[:2],flare)
        # Estimated: around what it holds, as much wider than that as it is the other way. Where nothing of the other way is measured either, that is once. What holds nothing is as wide both ways, around the axis of the figure.
        around = known_or(need,np.array([0.,0.,self.middle,self.middle])[:,None]+sign*pad); half = lambda q: (q[1::2]-q[::2])/2; middle = (around[::2]+around[1::2])/2; wide = half(around)*(half(filled(ys,seen,around))/half(around))[::-1]; usual = np.stack([middle-wide,middle+wide],1).reshape(4,-1)
        out = sign*filled(ys,seen,usual); out = np.where(np.isfinite(seen),out,np.fmax(out,sign*least))
        out = sign*np.where(np.isfinite(e),out,np.fmax(out,sign*need)) # Where something hides its outline, it goes at least around what it holds.
        out = np.array([smooth(q,np.clip(len(ys)/40,1,4)) for q in out]); m,h = (out[::2]+out[1::2])/2,np.maximum((out[1::2]-out[::2])/2,self.step); return [q for a,b in zip(m-h,m+h) for q in (a,b)]

    def foot_plane(self, names, reach):
        """The height of the lower edge of a ring, fitted through that edge in all views, each at its depth: y = a*x+b*z+d*z*z+c, returned as (a, b, d, c).
        Its height c is nan if no view shows that edge. reach: how far the shape reaches toward the viewer at places of a view."""
        sheet = self.sheet; ids = [sheet.id[n] for n in names]; got = []; plated = bool(sheet.grown.get(names[0]))
        for v in [v for v in sheet.views() if any(sheet.seen(v,n) for n in names)]:
            q = self.columns[v,"+".join(names)]; over = np.r_[False,sheet.hides[v][:,np.array(ids)-1].all(1)]; over[ids] = False
            over[0] = plated # A plate runs all around the foot. What ends at the paper there is a hanging tip.
            a = sheet.across(v,q[:,0].astype(int)+.5); y,met,i = q[:,4:7].T.astype(int); z = reach(v,a,i,self.toward(v)); ok = (met>=0)&~over[met]&np.isfinite(z)
            p = np.zeros((ok.sum(),4)); p[:,ALONG[v]],p[:,ACROSS[v]],p[:,1],p[:,3] = a[ok],z[ok],y[ok],v=="front"; got.append(p)
        x,y,z,front = np.vstack([np.zeros((0,4)),*got]).T
        with np.errstate(invalid="ignore"): level = y.sum()/np.float64(len(y)) # Without any place this is nan.
        y = y-level; A = np.c_[x,z,z**2,np.ones(len(y))]; w = np.ones(len(y))
        for _ in range(20): # Each step trusts the points that lie far off less.
            f,*_ = np.linalg.lstsq(A*w[:,None],y*w,rcond=None); w = 1/np.sqrt(np.maximum(abs(A@f-y),.5))
        # The height of the ring and its lean across are those of the front. The other views tell how it runs in depth.
        B = A[:,[0,3]]*front[:,None]; y = (y-A@f)*front; w = np.ones(len(y))
        for _ in range(20): d,*_ = np.linalg.lstsq(B*w[:,None],y*w,rcond=None); w = 1/np.sqrt(np.maximum(abs(B@d-y),.5))
        return f+np.array([d[0],0,0,d[1]+level])

    def foot_at(self, x, z, crown):
        """The height at which this crown ends."""
        return plane_at(self.hats[crown]["foot"],x,z)

    # ---- the room of a part, and where its surface ends

    @functools.cached_property
    def goes_around(self):
        """For every two drawn parts, by their numbers: whether the first goes around the second."""
        names = self.sheet.names; return np.array([np.isin(names,inside(n,names,self.roles)) for n in names])

    @functools.lru_cache(None)
    def layers_over(self, name, view):
        """For every pixel in which this part is hidden: how much room the parts drawn over it need there. That is the thickness of the part over it, and of every layer in between."""
        names = self.sheet.names; me = self.sheet.id[name]-1; holds = self.goes_around; gaps,layer = (np.array([f(n) for n in names]) for f in (self.gap_of,lambda n:self.role(n)["layer"]))
        between = holds&holds[:,me]; more = np.sum([(between*gaps)[:,layer==k].max(1) for k in np.unique(layer)],0); return np.r_[0.,self.sheet.hides[view][:,me]*holds[:,me]*(gaps+more)][self.told("cover",view,name)]

    def no_slits(self, free):
        """What is no wider than a drawn line, between the part and an opening of it, proves no gap. A gap would go through the whole depth."""
        k = max(1,round(self.line/2)); m = np.pad(free>0,2*k,mode="edge"); return np.maximum(free,solid.signed(nd.binary_closing(m,iterations=k)[2*k:-2*k,2*k:-2*k]))

    def rooms(self, name):
        """The room a part has: inside of what the front and the side view show of it, and inside of what lies over it, less
        the thickness of that. The shape is made in that room. An opening is room: the part runs behind it."""
        gaps = self.openings(name); return [(v,self.no_slits(np.maximum(self.may(v,s)-self.layers_over(s,v),gaps[v])),self.loose(v)) for v,s in self.views_of(name,SECTION)]

    def ends_of(self, name):
        """Per view where a part ends, as signed distance, and how far the views disagree."""
        return [(v,solid.carried(self.allowed(v,s),self.told("figure",v),self.line),self.loose(v)) for v,s in self.views_of(name)]

    def openings(self, name):
        """Per view, where a part that may be open shows what lies inside it. Signed distance in pixels, positive in the opening."""
        return {v:self.told("opening",v,s) for v,s in self.views_of(name)}

    def paint(self, name, **more):
        """The color of a part as all views show it. The near one of a pair stands for both at the side."""
        return paint(name,own=dict(side=self.sideways(name) or name),**more)

    def lying_on(self, p, ys):
        """The sides of a part at every height, from its places: left, right, back and front. The heights are one pixel apart. Nothing (nan) in rows that have nothing of it."""
        i = np.clip(np.floor(p[:,1]-ys[0]+.5).astype(int)+1,0,len(ys)+1); out = []
        for k in (0,2):
            for way,none in ((np.minimum,np.inf),(np.maximum,-np.inf)): q = np.full(len(ys)+2,none); way.at(q,i,p[:,k]); out.append(np.where(np.isfinite(q),q,np.nan)[1:-1])
        return out

    def free(self, name, ys, cx, cz):
        """How far from its axis a part can be at most, to the left, right, back and front: as far as the views show it or something that lies over it, less the thickness of that.
        Where a row shows nothing of it, it stays inside of everything further out that goes around the axis there. The room is given from the outside in. At a round hem the limit stays as wide as above."""
        over = sorted([n for n in self.sheet.names if self.role(n)["shape"] in CLOTH and self.role(n)["layer"]>self.role(name)["layer"]],key=lambda n:-self.role(n)["layer"]); wide = {}; row = np.arange(len(ys)); i = ys.astype(int)
        for n in [*over,name]:
            out = np.full((4,len(ys)),np.inf); out_ = [q-self.gap_of(k) for k,q in wide.items()]; least = np.min([np.where((q>0).all(0),q,np.inf) for q in out_]+[out],0)
            for view,s in self.views_of(n,SECTION):
                j = ALONG[view]; c = (cx,None,cz)[j]
                # In every row the stretch its own pixels lie in. The same distances to the outlines hold for the body and for all layers.
                room = self.may(view,s)-self.layers_over(s,view); lab = nd.label(room>0,[[0,0,0],[1,1,1],[0,0,0]])[0][i]; mine = np.where(self.own(view,s)[i],lab,0); hid = ~(mine>0).any(1)
                at = np.clip(np.floor(self.sheet.place(view,at_view(view,c,ys))[0]).astype(int),0,lab.shape[1]-1); mine[hid,at[hid]] = lab[hid,at[hid]] # Hidden, it lies in the stretch around the axis in which the view leaves it room.
                m = (lab>0)&np.stack([np.isin(q,k[k>0]) for q,k in zip(lab,mine)]); some = m.any(1); first,last = m.argmax(1),m.shape[1]-1-m[:,::-1].argmax(1); deep = np.pad(room,((0,0),(1,1)),constant_values=-1.)[i]
                part = lambda at,step: deep[row,at+1]/(deep[row,at+1]-np.minimum(deep[row,at+1+step],0)) # How far from the middle of that pixel to the next the outline runs.
                a,b = np.sort([self.sheet.across(view,first+.5-part(first,-1)),self.sheet.across(view,last+.5+part(last,1))],0); ends = kept_wide(np.where(some,(-a,b),np.nan),ys,self.rows(n)[:2],self.is_wrap(n)); out[j:j+2] = np.where(some,ends+(c,-c),np.inf); out[j:j+2] = np.minimum(out[j:j+2],np.where(hid,least[j:j+2],np.inf))
            wide[n] = np.maximum(out,0)
        return [*wide[name]]

    def around_axis(self, name):
        """Cloth that goes around its axis. Its own width and depth are measured. In front it is no wider than its outline, and it always goes around what it holds. See form.py."""
        top,low,_ = self.rows(name); ys = np.arange(top,low+1.); hold = self.within(name); sides = self.sections(name,ys.astype(int),hold,self.is_wrap(name))
        x0,x1,z0,z1 = sides; cx,cz = (x0+x1)/2,(z0+z1)/2; count = self.turns(sides); left_,right_,_,_ = self.free(name,ys,cx,cz); deep_ = np.full(len(ys),np.inf)
        own = np.minimum(shape.oval_radius(ys,*sides,count),form.frame(left_,right_,deep_,deep_,count)); own = nd.gaussian_filter(own,(self.line,self.line/(own.mean()*2*np.pi/count)),mode=("nearest","wrap")); self.wound(name,ys,sides,(cx,cz),own,hold)

    def band(self, name):
        """It lies on the one thing it is wound around, as thick as cloth, between the ends of that and before a plate that grows from there."""
        top,low,_ = self.rows(name); ys = np.arange(top,low+1.); host = self.host(name); sides = x0,x1,z0,z1 = self.lying_on(self.places[host],ys); sides = x0,x1,z0,z1 = filled(ys,np.array(sides),np.full((4,len(ys)),np.nan)); f = self.forms.get(host,dict(ys=ys,cx=(x0+x1)/2,cz=(z0+z1)/2)); cx,cz = (np.interp(ys,f["ys"],f[k]) for k in ("cx","cz")); count = self.turns(sides)
        def within(r):
            lo,hi = form.extent(self.places[host],ys,cx,cz,count); grown = [n for n in self.names("flare") if n in self.values and self.role(n).get("host")==base(host)]; self.notes.setdefault(name,{})["between"] = [host,*grown]; got = []
            for n in grown:
                q = self.places[n]; q = q[np.hypot(q[:,0]-np.interp(q[:,1],ys,cx),q[:,2]-np.interp(q[:,1],ys,cz))<=r.max(0)[form.toward(q,ys,cx,cz,count)]+self.step]; got.append(form.extent(q,ys,cx,cz,count))
            first,last = np.array(got).reshape(-1,2,count).transpose(1,0,2); below = np.median(first+last,1)>top+low; return dict(within=(np.max([lo,*last[~below]],0),np.min([hi,*first[below]],0))) # What grows above it ends before it begins, and what grows below it begins after it ends.
        self.wound(name,ys,sides,(cx,cz),np.zeros((len(ys),count)),{host:self.whole(host)},within)

    def turns(self, sides):
        """How many directions around the axis it takes for places as close as two splats."""
        x0,x1,z0,z1 = sides; return int(np.ceil(np.pi*max((x1-x0).max(),(z1-z0).max())/self.step))

    def wound(self, name, ys, sides, centre, own, hold, more=lambda r: {}):
        """What wraps, tubes and bands have in common: around what they hold by the one rule for all layers, and between the measured lines they begin and end at.
        own: its own radius for every height and direction, hold: {name: what is held of it}, more: further values that the finished radius settles."""
        (cx,cz),(x0,x1,z0,z1) = centre,sides; hx,hz = (x1-x0)/2,(z1-z0)/2; top,low = ys[0],ys[-1]; pad = self.gap_of(name); count = own.shape[1]
        r = shape.around(own,shape.needed([*hold.values()],pad,ys,cx,cz,count,self.step),self.line,pad)
        drawn = {v:{k:(np.array(q["x"]),form.settled(*np.clip(q[k],top-1,low+1),self.line,j)) for j,k in enumerate(("begin","end"))} for v,q in self.lines[name].items()}
        shown = next(drawn[v] for v in ("front","back","side") if v in drawn); line = {v:drawn.get(v,shown) for v in ALONG}; both = {k:{v:line[v][k] for v in ("front","back")} for k in ("begin","end")}
        f = self.forms[name] = dict(ys=ys,cx=cx,cz=cz,radius=r,half=hx,blur=2*self.line+1,**both,**more(r))
        look = dict(by="hem",form={k:q for k,q in f.items() if k not in ("radius","begin")},ends={v:q["end"] for v,q in line.items()},deep=hz)
        start,way = shape.rays(ys,cx,cz,count); p = (start+way*r[...,None]).reshape(-1,3); keep = np.minimum(p[:,1]-form.line_at(f,"begin",p),form.line_at(f,"end",p)-p[:,1]).reshape(r.shape)
        self.put(name,shape.sheet(ys,cx,cz,r,0.,keep),self.paint(name,row=look))

    # ---- the head

    def figure_row(self, view, ys, at):
        """From where to where the figure reaches in a view, row by row, around the given places. Where the view shows nothing of it there is no limit."""
        out = np.tile([[-np.inf],[np.inf]],(1,len(ys)))
        for v in {view}&{*self.sheet.views()}:
            o = self.told("figure",v); x,y = self.sheet.place(v,at_view(v,at,ys)); on = sampled(o>0,np.floor(y).astype(int)[:,None],np.arange(o.shape[1])[None]); col = np.clip(np.floor(x).astype(int),0,o.shape[1]-1); i,j = stretch(on,col)
            out = known_or(np.where(on[np.arange(len(ys)),col],np.sort(self.sheet.across(v,np.array([i,j+1.])),0),np.nan),out)
        return out

    def centre_line(self, ys, usual):
        """The middle of the face at every height: through the measured eyes, nose, mouth and chin. A turned head has a leaning one."""
        at = {k:[np.array(q["at"],float) for q in [self.features.get(k)] if q] for k in ("eye_right","eye_left","nose","mouth")}; o = self.sheet.axes["front"]["origin"]
        q = np.array([*(np.mean([a,b],0) for a in at["eye_right"] for b in at["eye_left"]),*at["nose"],*at["mouth"],self.chin_tip],float)-[o,0]; self.notes.setdefault("face",{})["middle"] = "measured at "+str(len(q))+" places, estimated at the top"
        return straight([*q[:,1],ys[0]],[*q[:,0],usual[0]],ys)

    def head(self):
        sheet = self.sheet; limb = self.shapes["head"]["own"][0]; note = self.notes.setdefault("face",{}); even = lambda q,s: nd.gaussian_filter1d(q,s,mode="nearest"); first = lambda *q: float([*q][0])
        a,b = np.asarray(limb["a"],float),np.asarray(limb["b"],float); Y = a[1]+np.asarray(limb["t"])*(b[1]-a[1]); cx,cz = a[0]+np.asarray(limb["cu"]),a[2]+np.asarray(limb["cv"]); w,d = np.asarray(limb["w"]),np.asarray(limb["d"])
        chin = self.joints["chin"][1]; front_ = self.told("figure","front")
        # The skull does not reach out of what is drawn over it.
        col = int(np.clip(sheet.place("front",np.array([cx[0],0,0]))[0],0,front_.shape[1]-1)); above = front_[:,col].argmax(); top = min(max(Y[0]-limb["cap"][0],above+self.gap*(not self.own("front","face")[above,col])),chin-2)
        ys = np.arange(int(np.floor(top)),int(round(chin))+1); X,Z = np.interp(ys,Y,cx),np.interp(ys,Y,cz)
        # The vault of a skull is one even curve. The table has it in a few steps. The square of the width of a round top grows evenly
        # from nothing, so that is what is joined and smoothed. Then the top has no edge where the table ends.
        n = max(1,int(len(ys)/16)); keep_ = Y>top
        def vault(q):
            v = np.interp(ys,np.r_[top,Y[keep_]],np.r_[0,q[keep_]**2]); return np.sqrt(np.clip(nd.gaussian_filter1d(np.r_[-v[4*n:0:-1],v,np.full(4*n,v[-1])],n)[4*n:-4*n],0,None))
        W,D = vault(w),vault(d)
        # Where the drawing shows the outline of the face it replaces the usual one.
        def along(seen, usual, axis):
            """Every row of one edge: as it is measured, and between two measured rows in straight lines. Above the first of them the section of the table goes on, in the proportion that is measured there."""
            m = np.flatnonzero(np.isfinite(seen)); out = joined(ys,ys[m],seen[m])
            for i in m[:1]: out[:i] = axis[:i]+(usual-axis)[:i]*(seen-axis)[i]/(usual-axis)[i]
            return known_or(out,usual)
        def evened(q):
            """One edge without the steps of the pixels, over the width of a drawn line. Beyond both ends it goes on turned around them, so the first and the last row stay where they are."""
            n = int(np.ceil(4*self.line)); return even(np.pad(q,n,mode="reflect",reflect_type="odd"),self.line)[n:-n]
        note["above"] = "estimated above the first measured row: the section of the table, in the proportion that is measured there"
        # A face has two like halves. Where hair hides one edge, the other tells how wide it is there, and the skin
        # that still shows on the hidden side is the least it can be.
        (l,l_least),(g_,g_least) = (reaches(sheet,("front",),"face",ys,k) for k in (0,1)); C = self.centre_line(ys,X)
        eyes = [y for q in self.marks.values() for _,y in q.get("eye",[])]; mid_ = float(np.mean(eyes or [(ys[0]+chin)/2])); high = chin-mid_
        left,right = C-l,g_-C; left,right = known_or(left,right),known_or(right,left); x0,x1 = along(C-left,X-W,X),along(C+right,X+W,X)
        lo,hi = self.figure_row("front",ys,C); x0 = known_or(l*0+x0,np.fmin(np.fmax(x0,np.minimum(lo+self.gap,C)),l_least)); x1 = known_or(g_*0+x1,np.fmax(np.fmin(x1,np.maximum(hi-self.gap,C)),g_least)); x0,x1 = evened(x0),evened(x1); half = np.maximum((x1-x0)/2,.5); X = (x0+x1)/2; grown = np.where(W>1,half/np.maximum(W,1),1.)
        seen,least = reaches(sheet,("side",),"face",ys,1); i = int(np.isfinite(seen).argmax()); style = float(np.median(grown[i:i+max(3,len(ys)//8)])) # How much wider than usual this head is where it shows. It is as much deeper behind.
        # Hair hides the forehead, but the skin that shows beside it is a lower bound for how far it comes forward.
        lo,hi = self.figure_row("side",ys,Z); front = along(seen,Z+D,Z); front = evened(known_or(seen*0+front,np.fmax(np.fmin(front,np.maximum(hi-self.gap,Z)),least))); back = np.fmax(Z-D*style,np.minimum(lo+self.gap,Z))
        # First the plain face, then the nose on it. The nose is lower than the way from the eyes to the chin, so an opening of that length takes it away. It lies between the brows and the mouth, and everywhere else the drawn profile is the face itself.
        mouth = [q for q in [self.features.get("mouth")] if q]; lips = first(*(q["box"][1] for q in mouth),chin-high/3); brow = float(np.mean([y for q in self.brows.values() for _,y in q or []] or [chin-high]))
        bump = np.where((ys>=brow)&(ys<lips),np.maximum(front-nd.grey_opening(front,max(3,int(high))),0),0); plain = front-bump
        wide = np.maximum(bump,self.line) # Low and narrow at the bridge, wider toward its tip: at every height about as wide as it stands out.
        # The line where the face turns into the side of the head: in front of the ear, down to the corner of the jaw, forward to the
        # chin. Every section is widest there. Behind it the jaw ends below the ear, then runs forward along its lower edge.
        skull = float(self.joints["skull"][1]); usual = float(np.interp(skull,ys,Z)); ears = [(float(np.flatnonzero(np.isfinite(q[0]))[-1]+1),float(np.nansum((q[1]-q[0])*q.mean(0))/np.nansum(q[1]-q[0])),float(np.nanmax(q[1])-.5)) for n in sheet.names if base(n)=="ear" and sheet.seen("side",n) for q in [self.told("span","side",n)]]
        lobe,ear_z,ear_front = [*ears,(skull,usual,usual)][0]; note.update([("jaw","estimated below the axis of the skull, as no view shows the ear")]*(not ears))
        lobe = min(lobe,chin-4); corner = float(np.clip(first(*(q["at"][1] for q in mouth),(lobe+chin)/2),lobe+1,chin-2)) # The corner of the jaw lies at the height of the mouth.
        tip = float(plain[-1])-float(np.interp(chin-(chin-corner)/4,ys,half)) # The chin is about as deep as it is wide.
        turn = np.interp(ys,[ys[0],lobe,corner,chin],[ear_front,ear_front,ear_front,(float(plain[-1])+tip)/2]); jaw = np.interp(ys,[lobe,corner,chin],[ear_z,ear_z,tip])
        low_ = ys>lobe; fade = np.clip((ys-(lobe-(chin-lobe)/2))/((chin-lobe)/2),0,1); back = np.where(low_,jaw,back*(1-fade)+ear_z*fade)
        # What the side view shows of the jaw is not cut away, also where hair hides how far it goes on behind.
        drawn,least_ = reaches(sheet,("side",),"face",ys,0); back = np.where(low_,np.fmin(back,known_or(drawn,least_)),back); back = np.where(ys>corner,known_or(drawn,back),back)
        back = evened(back); turn = np.clip(even(turn,(chin-lobe)/4),back+(plain-back)/4,plain-(plain-back)/4)
        soft = max((chin-corner)/4,1.); under = np.sqrt(np.clip(1-np.clip((ys-(chin-soft))/soft,0,1)**2,0,1)); back = turn+(back-turn)*under # The chin is round from below too. Its front is measured.
        note.update(jaw_corner=[round(ear_z,1),round(corner,1)],wider_than_usual=round(style,2)); power = self.roundness(ys,X,half,plain,turn); hollow = self.sockets(ys,X,half,plain,turn,power)
        a_,b_ = hollow[2]; deep_ = np.clip(1-np.maximum(np.maximum(a_-ys,ys-b_),0)/((b_-a_)/2),0,1); deep_ = deep_*deep_*(3-2*deep_) # It runs out over half the height of the eye.
        # The last row of skin is not yet the tip: the two sides of the outline still run toward each other there, and they go on as they do until they meet.
        run = max(int(high)//16,2); tipped = min(half[-1]/max(float((-np.diff(half[-1-run:])).max()),.5),self.line+1)
        # The eyes and the mouth are the smallest things on the figure, so the face has places twice as close.
        self.put("face",dict(kind="head",ys=ys,X=X,half=half,front=plain,back=back,turn=turn,power=power,bump=bump,wide=wide,C=C,hollow=hollow,deep=deep_,tipped=tipped),dict(by="face",picture=self.told("picture","front","face"),skin=self.skin),fine=1/2,curve=dict(rows=[int(ys[0]),int(ys[-1])],power=np.round(power,2).tolist()))
        self.face = dict(ys=ys,X=X,half=half,front=plain,back=back,turn=turn)

    def sockets(self, ys, X, half, front, mid, power):
        """The eyes lie in hollows. Both ends of an eye and of its iris are seen from in front and from the side, so they are places of the face.
        Returns the share of the half width at each of them, the share at which a face without hollows is as deep, and the rows of the eyes. Without such places the two shares are the same, and that is no hollow."""
        a,b = (self.marks.get(v,{}).get("span",[]) for v in ("front","side")); g = lambda t: float(np.interp(np.mean([e["y"] for e in a]),ys,t))
        # Toward the nose is in front, toward the temple is behind.
        got = [(np.mean([sorted(abs(x-g(X)) for x in e[k])[i] for e in a])/g(half),(q[k][1-i]-g(mid))/(g(front)-g(mid)),g(power)) for q in b[:1] for k in ("eye","iris") if a and all(e[k] for e in (q,*a)) for i in (0,1)]
        got = np.array([(0,0),(1,1),*((u,(1-s**p)**(1/p)) for u,s,p in got if 0<u<1 and 0<s<1)],float); u,w = got[np.argsort(got[:,0])].T
        w = np.maximum.accumulate(w); self.notes.setdefault("face",{})["sockets"] = f"measured at {len(u)-2} places of the eye"; u,i = np.unique(u,return_index=True) # Going outward the face only falls back. The curve through these places needs each of them once.
        return u,w[i],[float(np.mean([e["rows"][i] for e in a or [dict(rows=ys[[0,-1]])]])) for i in (0,1)]

    def roundness(self, ys, X, half, front, mid):
        """How flat the face is, height by height: what both views show, an eye or the corner of the mouth, lies on one curve only."""
        a,b = (self.marks.get(v,{}) for v in ("front","side")); o = self.sheet.axes["front"]["origin"]; pairs = [(x,y,z) for z in sorted(e[0] for e in b.get("eye",[]))[-1:] for x,y in a.get("eye",[])]
        for q in [q for q in [self.features.get("mouth")] if q]:
            l,t,r,low = q["box"]; near = [e["z"] for e in b.get("marks",[]) if e["rows"][0]<low and e["rows"][1]>t]; pairs += [(x-o,q["at"][1],z[0]) for z in sorted(near,key=lambda z:z[1])[-1:] for x in (l,r)] # The mark at the height of the mouth.
        g = lambda y,t: float(np.interp(y,ys,t)); got = {}; oval = np.full(len(ys),2.); P = np.geomspace(2,max(len(ys),4),400) # Rounder than an oval no head is.
        for y,u,s in [(y,abs(x-g(y,X))/g(y,half),(z-g(y,mid))/(g(y,front)-g(y,mid))) for x,y,z in pairs]:
            if 0<u<1 and 0<s<1: got.setdefault(round(y),[]).append(float(np.interp(0,1-u**P-s**P,P)))
        k = sorted(got); self.notes.setdefault("face",{})["curvature"] = f"measured at {len(got)} heights, the rest estimated: an oval"; return known_or(joined(ys,k,[np.mean(got[i]) for i in k]),oval)

    def ear(self, name):
        s = self.sideways(name); sheet = self.sheet
        if s is None: # No view shows how deep it lies, so it sits in the middle of the side of the head.
            f = self.face; return self.one_view(name,lambda v,m: float(np.interp(np.nonzero(m)[0].mean(),f["ys"],(f["front"]+f["back"])/2)),depth="estimated: the middle of the side of the head")
        mask,round_,span = (self.told(k,"side",s) for k in ("shape","round","span")); y = np.flatnonzero(mask.any(1)); z = sheet.across("side",np.arange(mask.shape[1])+.5); own = np.nanmin(span[0])+.5,np.nanmax(span[1])-.5
        sign = dict(_R=-1).get(side_of(name),1); cols = [self.told("span",w,name) for w in ("front",) if sheet.seen(w,name)]; thick = max([float(np.nanmax(q[1])-np.nanmin(q[0])) for q in cols]+[2*self.line])/2; half = thick*np.tanh(round_/thick)
        # Its front edge sits on the placed face. How far its back edge stands out is seen from the front.
        # The head gets narrower toward the jaw, and the ear leans with it: one straight line along the side of the head, height by height. Where it does not meet the head, it lies at the widest place of that.
        face = np.where(mask,self.depth("face","side",sign),-np.inf).max(1); near = np.flatnonzero(np.isfinite(face)); rows_ = np.arange(len(mask)); root = straight([*near,*[y.mean()]*(not len(near))],[*face[near],*[(sign*self.places["face"][:,0]).max()]*(not len(near))],rows_)
        out_ = max([0.,*(float(np.nanmedian((sign*q).max(0)-root))-half.max() for q in cols)]); k = np.clip((own[1]-z)/max(own[1]-own[0],1),0,1)
        self.put(name,shape.outlined("side",mask,sign*(root[:,None]+out_*k),half,sheet,self.line),paint(s,("side",)))

    def hidden_ears(self):
        """An ear that no view shows is there too: as anatomy has it, from the height of the eyes to the foot of the nose, on the
        side of the head above the corner of the jaw. The heights are those measured in this drawing."""
        f,g = self.face,self.features; eye = [y for q in self.marks.values() for _,y in q.get("eye",[])]; chin = f["ys"][-1]
        nose = [*(q["box"][3] for q in [g.get("nose")] if q),np.nan][0]
        with np.errstate(invalid="ignore"): eyes = np.sum(eye)/np.float64(len(eye)) # Without any eye this is nan.
        top = float(known_or(eyes,np.mean(f["ys"]))); low = float(known_or(nose,(top+chin)/2))
        tall = max((low-top)/2,2*self.step); y = (top+low)/2; at = lambda k: float(np.interp(y,f["ys"],f[k])); z = (at("front")+at("back"))/2; x = at("X"); go = shape.reached(self.places["face"],np.array([x,y,z]),np.array([[-1.,0,0],[1.,0,0]]),self.step)
        for s,sign,out in (("_R",-1,go[0]),("_L",1,go[1])):
            if any(self.shown(n) for n in self.sheet.names if base(n)=="ear" and n.endswith(s)): continue
            other = next((n for n in self.values if n=="ear"+twin("x"+s)[1:]),None)
            if other is not None: # The one that was measured, on the other side.
                self.put("body_ear"+s,shape.mirrored(self.values[other],0.),self.mirror_color(other,0.),shape="estimated: the mirror image of the other ear"); continue
            if not out: continue
            side = float(sign*x+out); size = np.array([self.line,tall,tall/2]); mid = np.array([sign*side,y,z])
            self.put("body_ear"+s,dict(kind="ball",mid=mid,size=size),dict(by="skin",skin=self.skin),shape="estimated from the eyes, the nose and the side of the head")

    # ---- hands

    def hand(self, name):
        """The side view shows the back of the hand with its fingers, the front view its thickness and the thumb."""
        sheet = self.sheet; s = self.sideways(name)
        if not sheet.seen("front",name) or s is None:
            l = self.shapes[name]["own"][0]; # The other direction comes from the hand of the body.
            return self.one_view(name,lambda v,m: float(l["a"][ACROSS[v]]+l["b"][ACROSS[v]])/2,lambda v: float(np.max(l[DEEP[v]])),thickness="estimated from the hand of the body")
        own,(mid,_),half = (self.told(k,"side",name) for k in ("hand_shape","hand_row","hand_half")); thumb = self.told("hand_thumb","front",name); z,_ = self.told("hand_at","all",name)
        q = dict(kind="several",parts=[shape.outlined(v,m,at,k,sheet,self.line) for v,m,at,k in (("side",own,np.tile(mid[:,None],(1,own.shape[1])),half),("front",thumb>0,np.full(thumb.shape,z),thumb)) if m.any()],within=self.wrist(name))
        self.put(name,q,paint(name,own=dict(side=s),row=dict(by="turned",at=self.told("hand_turn","all",name)))) # The rows of the side view at the heights of the front view.

    def wrist(self, name):
        """Under a cuff the hand is no thicker than the wrist it comes from. From the edge of the cuff on it grows to its own thickness. For every cuff the limit it sets, as seen from in front: as thick as the wrist, and as much thicker as a place lies outside of the outline of the cuff."""
        p = self.places["body_forearm"+name[-2:]]; y,x = np.nonzero(self.own("front",name)); hand = np.array([self.sheet.across("front",x+.5).mean(),y.mean()]); end = p[np.argsort(np.linalg.norm(p[:,:2]-hand,axis=1))[:max(len(p)//8,16)],2]
        a,b = float(end.min()),float(end.max())
        return [shape.viewed("front",np.full(m.shape,shape.FAR),np.full(m.shape,(a+b)/2),(b-a)/2+np.maximum(-solid.signed(m),0),self.sheet) for m in [self.told("cuff","front",name)] if m.any()]

    def one_view(self, name, centre, most=lambda v: 1e6, **note):
        """What a single view shows: the outline of the view that shows most of it, round across, and no thicker than most. centre: how deep its middle lies in that view."""
        v,own = max(self.views_of(name),key=lambda q:self.told("shape",*q).sum()); m,half,t = self.told("shape",v,own),self.told("round",v,own),most(v)
        self.put(name,shape.outlined(v,m,np.full(m.shape,centre(v,m)),t*np.tanh(half/t),self.sheet,self.line),paint(own,(v,)),**note)

    def held(self, name):
        """A separate thing in the hand that its role names. It lies as deep as that hand, and is as thick as it is wide."""
        hand = self.role(name)["hand"]; p = self.places.get(hand,self.places.get("body_"+hand)); self.one_view(name,lambda v,m: float(np.median(p[:,ACROSS[v]])),hand=hand+": agent"); self.given[name] = dict(bone=hand)

    # ---- closed shapes and the plates that grow from them

    def under_of(self, name):
        """The name of the part of the body that a shape sits on: the face on the head, or else the limb or the trunk nearest to its middle row."""
        top,low,_ = self.rows(name); stems = {"body_"+k for k in BONES[self.role(name)["on"]]} or {"face"}
        return min([n for n in self.values if base(n) in stems and together(n,name)],key=lambda n:abs((self.places[n][:,1].min()+self.places[n][:,1].max())/2-(top+low)/2))

    def shut(self, strip, ys, line, radius=None):
        """The values of one strip of a closed shape: an oval for every row, or this radius, closed above, and closed below where no plane ends it. line: the plane the trunk ends in, or none."""
        y,x0,x1,z0,z1 = form.rows_of(ys,strip); y = y.astype(float); own = shape.oval_radius(y,x0,x1,z0,z1,self.turns((x0,x1,z0,z1))) if radius is None else radius; low = 1-len(line); ends_ = lambda q: np.pad(q,(1,low),mode="edge"); tiny = 1e-6
        y = np.r_[y[0]-tiny,y,[y[-1]+tiny]*low]; cx,cz = ends_((x0+x1)/2),ends_((z0+z1)/2); r = np.pad(own,((1,low),(0,0))); start,way = shape.rays(y,cx,cz,r.shape[1]); p = start+way*r[...,None]
        return shape.sheet(y,cx,cz,r,0.,np.min([np.full(r.shape,np.inf),*(plane_at(f,p[...,0],p[...,2])-p[...,1] for f in line)],0))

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

    @functools.lru_cache(None)
    def closed_plan(self, name):
        """What the measured values alone settle of a closed round shape: one section per row, the plane it ends in, and the line around it there. A tip that hangs beside it is a piece of its own in both views.
        Nothing that is built later counts here, so what lies inside of it can ask for it first."""
        sheet = self.sheet; bands = bands_of(sheet.names,self.roles,name); whole = [name,*bands]
        top = self.rows(name)[0]; low = max(self.rows(n)[1] for n in whole); ys = np.arange(top,low+1); under = self.places[self.under_of(name)]
        # Its width in front and its depth from the side, one strip per piece. Where no view tells the one, it is as wide as the other, around what it sits on.
        got = {ALONG[v]:self.strips(v,name,ys) for v in sheet.views()[::-1] if any(sheet.seen(v,n) for n in whole)}
        for a,b in [q for q in ((0,2),(2,0)) if q[0] not in got]: c = float((under[:,a].min()+under[:,a].max())/2); got[a] = [(i,j,c-(r-l)/2,c+(r-l)/2) for i,j,l,r in got[b]]; self.notes.setdefault(name,{})["edge"] = "estimated from the other direction"
        both = sorted([(*got[0][a],*got[2][b]) for a,b in branch.pairs(got[0],got[2])],key=lambda q:-q[1]); trunk = both[0] # The one that goes down furthest is the trunk.
        # What it sits on comes out of it below. Its foot is slanted: measured along the lower edge of the shape and its band.
        line = self.foot_plane(whole,lambda v,a,rows,sign: form.across_stack(ys,both,v,a,rows,sign)); self.notes.setdefault(name,{}).update([("foot","estimated: level, at its last drawn row")]*(not np.isfinite(line).all())); line = known_or(line,[0.,0.,0.,float(low)]); plane = functools.partial(plane_at,line)
        # The shape goes on below the lowest place of its foot, as wide and as deep as in its last row, so that it ends at the foot all around. A tip beside it stays as it is drawn.
        ring,_ = shape.foot_ring(self.shut(trunk,ys,[line])); more = np.maximum(int(np.ceil(plane(ring[:,0],ring[:,2]).max()))+2-low,0); down = lambda q: np.pad(q,(0,more),mode="edge")
        a,b,l,r,c,d,back,front = trunk; trunk = (a,b+more,down(l),down(r),c,d+more,down(back),down(front)); both = [trunk,*both[1:]]; ys = np.arange(top,low+more+1); parts = [self.shut(trunk,ys,[line]),*(self.shut(q,ys,[]) for q in both[1:])]
        ring,mid = shape.foot_ring(parts[0]); return dict(ys=ys,trunk=trunk,foot=line,ring=ring,mid=mid,value=dict(kind="several",parts=parts,within=[]))

    def closed(self, name):
        """A closed round shape as it is planned, and around what it holds."""
        plan = self.closed_plan(name); trunk,line = plan["trunk"],plan["foot"]; f = self.under_of(name); hold = {**self.within(name),f:self.whole(f)}; pad = self.gap_of(name); ys,x0,x1,z0,z1 = form.rows_of(plan["ys"].astype(float),trunk); cx,cz = (x0+x1)/2,(z0+z1)/2
        own = plan["value"]["parts"][0]["radius"][1:]; need = shape.needed([*hold.values()],pad,ys,cx,cz,own.shape[1],self.step); made = self.shut(trunk,plan["ys"],[line],shape.around(own,need,self.line,pad))
        self.forms[name] = dict(ys=ys,cx=cx,cz=cz) # What is wound around the shape has the same axis.
        self.put(name,dict(plan["value"],parts=[made,*plan["value"]["parts"][1:]]),self.paint(name))
        ring,mid = shape.foot_ring(made); self.hats[name] = dict(foot=line,ring=ring,mid=mid) # Where the finished shape itself, without its tip, ends there, a plate starts.

    def root_of(self, name):
        """The line a flaring plate grows from: the foot of the closed shape, or else the section of what it lies on at the plate's upper end."""
        host = self.host(name); return dict(closed=lambda: host).get(self.role(host)["shape"],lambda: self.cut_through(name,host))()

    def cut_through(self, name, host):
        """The section of a part at the upper end of the plate that grows from it, kept as the root of that plate."""
        p = self.places[host]; y = float(p[abs(p[:,1]-self.rows(name)[0]).argmin(),1]); x0,x1,z0,z1 = (q[0] for q in self.lying_on(p,np.array([y]))); mid = np.array([(x0+x1)/2,0,(z0+z1)/2]); h = np.linspace(-np.pi,np.pi,self.turns((x0,x1,z0,z1))+1)[:-1]
        way = solid.unit(np.stack([(x1-x0)*np.cos(h),0*h,(z1-z0)*np.sin(h)],-1)); go = shape.reached(p,mid+[0,y,0],way,self.step)
        self.hats[name] = dict(foot=np.array([0.,0.,0.,y]),ring=mid+[0,y,0]+way*go[:,None],mid=mid); self.notes.setdefault(name,{})["root"] = "estimated from the section of "+host
        return name

    @functools.lru_cache(None)
    def flare_plan(self, name, root):
        """What the measured values alone settle of a plate: its rim, and its upper outline from the side and in front. root: from root_of. The plate begins at the planned foot of a closed shape. The section of any other part is known only when that is built."""
        sheet = self.sheet; foot = dict(closed=lambda: self.closed_plan(root)).get(self.role(root)["shape"],lambda: self.hats[root])(); seen = {}; ends = {}
        joint = [sheet.id[n] for n in sheet.names if base(n)==base(root) or self.role(n).get("host")==base(root) and n!=name]
        for v in [v for v in sheet.views() if sheet.seen(v,name)]:
            q = self.columns[v,name]; u = sheet.across(v,q[:,0]+.5); first,above,last,below = q[:,1],q[:,2],q[:,6],q[:,5]; ends[v] = (float(u.min())-.5,float(u.max())+.5)
            # A line where it meets what it grows from is no rim.
            other = (below>0)&~np.isin(below,joint); k = np.rint(u-u.min()).astype(int); seen[v] = u.min()+np.arange(k.max()+1),np.array([(a,b,kind) for kind,y,ok in ((rim.UPPER,first,above==0),(rim.LOWER,last+1,below==0),(rim.REACH,last+1,other),(rim.CLEAR,last+1,other)) for a,b in zip(k[ok],y[ok])],float).reshape(-1,3)
        # Its width and its depth. What no view shows is as wide as the other way, around the middle of what it grows from.
        like = lambda k: [tuple(foot["mid"][k]+np.array([-.5,.5])*np.ptp(q)) for q in ends.values()]; across = [*(ends[v] for v in ("front","back") if v in ends),*like(0)][0]; zb,zf = [*(ends[v] for v in ("side",) if v in ends),*like(2)][0]
        self.notes.setdefault(name,{}).update([("depth","estimated from its width in front")]*("side" not in ends)); root_ = foot["ring"]
        plan,bend = rim.solve(seen,(across[0]+across[1])/2,np.ptp(across)/2,zf,zb,root_,foot["mid"],sheet.facing); turn_ = np.linspace(0,2*np.pi,4*int(np.ceil(np.ptp(across))))[:-1]; x_,z_ = rim.place(turn_,plan); outer = np.c_[x_,rim.waves(turn_)@bend,z_]
        k = np.linspace(*across,len(turn_)); lines_ = outer[:len(turn_)//2],outer[len(turn_)//2:]; t_ = np.minimum(*(np.interp(k,*(q[np.argsort(q[:,0])][:,:2].T)) for q in lines_)) # Its outline in front.
        u,y = np.hstack([np.zeros((2,0)),*([sheet.across(v,self.columns[v,name][:,0]+.5),self.columns[v,name][:,1]] for v in ("side",) if sheet.seen(v,name))]); i = np.argsort(u); z_ = np.arange(zb+.5,zf); top = z_,known_or(joined(z_,u[i],smooth(y[i],self.line)),np.full(len(z_),np.inf)) # Its outline from the side. Where that view does not show it there is no limit.
        return dict(root=root_,mid=foot["mid"],rim=outer,top=top,outline=(k,t_),cloth=self.gap_of(name),line=self.line,step=self.step,pad=self.gap_of(name))

    def flare(self, name):
        """A plate with the planned rim, from the foot of the finished shape and over what it holds."""
        root = self.grows[name] = self.root_of(name); foot = self.hats[root]
        self.put(name,shape.plate(**{**self.flare_plan(name,root),"root":foot["ring"],"mid":foot["mid"]},hold=[*self.within(name).values()]),self.paint(name)) # Its edge was measured in the views, so nothing goes on past it.

    # ---- strands

    def strand(self, name):
        """Strands that go around the head: the sections through their measured edges, what they lie on, and in every view the outline of what is drawn of them."""
        top,low,_ = self.rows(name); ys = np.arange(top,low+1); hold = self.within(name); sides = self.sections(name,ys,hold,False); shown = {view:solid.evened(self.own(view,s),self.line) for view,s in self.views_of(name)}
        self.put(name,shape.hair(sides,ys,[v for n,v in hold.items() if n!="face"],self.values["face"],self.gap_of(name),self.line,self.step,self.turns(sides),self.sheet,shown,self.ends_of(name)),self.paint(name))

    # ---- what lies on others

    def outermost(self, view, chosen=lambda n: True):
        """How deep the nearest of the chosen parts lies at every pixel of a view, and which of them it is: 0 for none, or else its place in the list of names, from 1 on."""
        names = [n for n in self.values if chosen(n)]; deep = np.stack([np.full(self.told("figure",view).shape,-np.inf),*(self.depth(n,view,self.toward(view)) for n in names)])
        return deep.max(0)*self.toward(view),deep.argmax(0),names

    def lies_under(self, name, view):
        """Whether a built part can lie under this one: the body, and what is not drawn over it, holds nothing in the hand, and does not flare out beside it."""
        r = self.role(name); me = self.sheet.id[name]-1
        def under(k):
            q = self.role(k); return k not in self.sheet.id or k!=name and q["shape"]!="separate" and (q["shape"]!="flare" or r.get("host")==base(k)) and not self.sheet.hides[view][self.sheet.id[k]-1,me]
        return under

    def fixed_to(self, name, view):
        """What a part is fixed to: the part that its role names, of its own side. Of a pair, a part without a side is fixed to the one that has more pixels beside its own in this view. What is fixed to bare skin lies on the body there."""
        near = nd.binary_dilation(self.own(view,name)); return max(self.named(name,self.values),key=lambda n:(near&self.own(view,n)).sum(),default=None) or self.under_of(name)

    def attached(self, name):
        """What lies on another part, and strands that do not go around the head, such as cords. All that a view shows of it is one thing. It is made once, from the view that shows most pixels of it, and of views that show as many from the first."""
        view,own = max(self.views_of(name,solid.VIEWS),key=lambda q:self.own(*q).sum())
        if own==name: self.piece(name,view)
        else: self.make_mirrored(name,own,view)

    def piece(self, name, v):
        """A part as this view shows it, on what it is fixed to."""
        round_ = self.role(name)["shape"]=="cord"; sign = self.toward(v); m = self.own(v,name); under = self.lies_under(name,v); deep,who,names = self.outermost(v,under); there = np.isfinite(deep); host = self.fixed_to(name,v)
        _,(j_,i_) = nd.distance_transform_edt(~there,return_indices=True); deep,who = deep[j_,i_],np.array(["",*names])[who[j_,i_]] # Where nothing lies right under it, it has the depth of the nearest thing.
        # The other view shows how thick it is and how it leans, height by height.
        z,thick = self.profile(name,DEPTH[v],len(m)); half = self.told("locks" if round_ else "round",v,name)*m
        deep_ = np.maximum(known_or(thick,(self.gap_of(name),2*float(half.max()))[round_]),self.step); half = np.maximum(half*(deep_/max(2*float(half.max()),self.step))[:,None],self.step/2)*m # In its middle as thick as the other view shows it, and thinner toward its edge.
        on = m&(who==host); mid = sign*(self.seat(m,on,on&there,m,sign*deep,half,[sign*q for q in z],round_)+half); hold = [k for k in self.values if under(k)]; self.given[name] = dict(host=host)
        self.put(name,self.on_top(shape.outlined(v,m,mid,half,self.sheet,self.line),hold,self.gap_of(name),sign),self.paint(name),host=host,view=v,depth_measured=bool(z))

    def make_mirrored(self, name, near, view):
        """The far one of a pair of which only the side view shows the near one: its mirror image, halfway between what the two are fixed to, and outside of all that lies under it there."""
        host = self.fixed_to(name,view); v = self.values[near]["view"]; across = float(sum(np.median(self.places[k][:,0]) for k in (self.given[near]["host"],host))); under = self.lies_under(near,v); self.given[name] = dict(host=host)
        self.put(name,self.on_top(shape.mirrored(self.values[near],across),[k for k in self.values if under(k)],self.gap_of(name),self.toward(v)),self.mirror_color(near,across),host=host,shape="the mirror image of "+near)

    def mirror_color(self, name, across):
        """The color of a part, for its mirror image: what lay at x lies at across-x there."""
        return dict(by="mirror",of=self.colors[name],across=across)

    def on_top(self, q, hold, pad, sign):
        """A part as one view shows it, outside of the parts of these names."""
        return shape.laid(q,[self.values[k] for k in hold],pad,sign,self.line,self.step)

    def profile(self, name, view, rows):
        """A part in the other view: its middle at every row, as a list of one that is empty where that view does not show it, and how thick it is there, nan where that view does not show it. A row that shows nothing of it has the values of the nearest one. Both are smoothed over the width of a drawn line."""
        got = [nd.gaussian_filter1d(q[abs(np.arange(rows)[:,None]-q[:,0]).argmin(1)].astype(float),self.line,axis=0,mode="nearest") for v,k in self.views_of(name,[view]) for q in [self.told("course",v,k)]]
        return [self.sheet.across(view,q[:,1]) for q in got],[*(q[:,2] for q in got),np.full(rows,np.nan)][0]

    def seat(self, m, on, touch, ok, bed, half, measured, hangs):
        """How far toward the viewer the back of a part lies, for every pixel. It follows what it lies on as closely as its own
        width lets it bend, passes outside of everything below it, and goes on level where nothing is under it. measured: its middle at every row, if another view shows that. touch: where what it is fixed to really lies behind it. hangs: only one end is fixed, the one that is fewer rows away from there, and the upper one if both are as near."""
        on = [q for q in (on,ok) if q.any()][0]; y,x = np.nonzero(on); w = np.ones(len(y)); A = np.c_[y,x,np.ones(len(y))]; d = bed[on]
        for _ in range(20): c,*_ = np.linalg.lstsq(A*w[:,None],d*w,rcond=None); w = 1/np.sqrt(np.maximum(abs(A@c-d),self.step)) # Each step trusts the places that lie far off less.
        rows,cols = np.indices(m.shape); flat = c[0]*rows+c[1]*cols+c[2]; s = max(float(solid.radius(m)[0].max()),1.); k = nd.gaussian_filter(on.astype(float),s)
        soft = nd.gaussian_filter(np.where(on,bed-flat,0),s); full = flat+np.divide(soft,k,out=np.zeros_like(k),where=on) # Read on the places that it lies on only. The rest goes on from there.
        _,(j,i) = nd.distance_transform_edt(~on,return_indices=True); full = full[j,i]
        for q in measured:
            # The fixed end lies on what it is fixed to. From there the piece goes over to where the side view shows it.
            have = m.any(1); rows_ = np.flatnonzero(touch.any(1)); fixed = min((have.argmax(),len(m)-1-have[::-1].argmax()),key=lambda e: min(abs(rows_-e),default=0)); mean = ((full+half)*m).sum(1)/np.maximum(m.sum(1),1); down = np.clip(abs(np.arange(len(m))-fixed)/max(have.sum()/4,1),0,1)**hangs
            full = full+(have*(q-mean)*down)[:,None]; return np.maximum(np.maximum(full,nd.gaussian_filter(np.where(ok,np.maximum(bed,full),full),self.line)),np.where(ok,bed,-np.inf)) # Smoothing does not take it below what it lies on.
        return full+max(float((bed-full)[on].max()),0.)

    def outlines(self):
        """Per view and part: drawn pixels that nothing of the part reaches, and places where the part shows on the background."""
        sheet = self.sheet; out = {}
        for view in sheet.views():
            o = self.told("figure",view); far = nd.distance_transform_edt(~o); out[view] = {}
            for n in [n for n in sheet.names if sheet.seen(view,n)]:
                p = np.vstack([np.zeros((0,3)),*(q for k,q in self.places.items() if n in (k,self.drawn_as(view,k)))]); own = self.own(view,n); x,y = sheet.place(view,p); got = np.zeros(np.add(o.shape,2),bool)
                got[tuple(np.clip(np.floor(q).astype(int)+1,0,k+1) for q,k in ((y,o.shape[0]),(x,o.shape[1])))] = True; got = nd.binary_closing(np.pad(got[1:-1,1:-1],2),np.ones((3,3)))[2:-2,2:-2]; past = got&~o
                out[view][n] = dict(drawn=int(own.sum()),missing=int((own&~got).sum()),outside=int(past.sum()),outside_by=round(float(far[past].max(initial=0)),1))
        return out

    def unit_of(self, n):
        """With what a part comes off. A small piece does with what it lies on, unless that is the body, or the agent saw that it does not."""
        host = [self.unit_of(q["host"]) for q in [self.given.get(n,{})] if q.get("host") and not self.role(n).get("said_unit")]; return [*(u for u in host if u!="body"),self.role(n)["unit"]][0]

    def run(self):
        """The values of every part, after those of all that it lies on or goes around."""
        self.head(); self.sheet.skull.update({v:nd.binary_dilation(np.isfinite(self.depth("face",v,self.toward(v))),iterations=int(np.ceil(self.gap))) for v in {"front","back"}&{*self.sheet.views()}}); self.may.cache_clear() # Where a part may lie over the head was not settled before.
        ways = dict(ear=self.ear,hand=self.hand,wrap=self.around_axis,tube=self.around_axis,band=self.band,strand=self.strand,closed=self.closed,flare=self.flare,cord=self.attached,attached=self.attached,separate=self.held) # One way of building for every shape. The head, its eyes and the skin are there already.
        # The body first, then what is worn from the inside out, each after what it is fixed to, and last what the hands hold. Of a pair the near one comes first: the far one has the mirror image of what only the side view shows.
        shape = lambda n: self.role(n)["shape"]; row = sorted([n for n in self.sheet.names if (self.shown(n) or shape(n) in PIECES and self.views_of(n)) and shape(n) in ways],key=lambda n:(shape(n) not in BODY,shape(n)=="separate",self.role(n)["layer"],shape(n) in FIXED,not self.sheet.seen("side",n)))
        def build(names):
            for n in names: ways[shape(n)](n)
        first = sum(shape(n) in BODY for n in row); build(row[:first]); self.hidden_ears(); build(row[first:])


def straight(x, y, at):
    """The straight line that comes closest to these places. A single place gives a level one."""
    mid = np.mean(x); return np.linalg.lstsq(np.c_[np.ones(len(x)),np.asarray(x)-mid],np.asarray(y),rcond=None)[0]@np.stack([np.ones(len(at)),np.asarray(at)-mid])


def paint(name, views=solid.VIEWS, own={}, row=dict(by="same")):
    """The color of what these views show of a part, as values. name, views, own: see solid.paint. row: which row of a view shows a place, see color.py."""
    return dict(by="paint",name=name,views=views,own=own,row=row)


def item(tables, inks, view, shown, names, step, line):
    """Something drawn once, on its own. It is as thick as it is wide, everywhere. inks: the measured colors, {kind: {view: {part: table}}}. Returns the placer that holds its values, and the tables of its picture, see solid.views_from."""
    drawn = dict(axes={"front":dict(origin=float(tables[f"{view}/origin/all"]))},names=names,hides={"front":np.zeros((len(names),)*2,bool)},shown={"front":shown},line=line,border={},skin=[],**{k:{"front":q[view]} for k,q in inks.items()}); sheet = solid.views_from(drawn)
    b = Placer.__new__(Placer); b.sheet,b.step,b.line = sheet,step,line; b.values,b.places,b.colors,b.sizes,b.notes = {},{},{},{},{}
    for n in shown: m = tables[f"{view}/shape/{n}"]; b.put(n,shape.outlined("front",m,np.zeros(m.shape),tables[f"{view}/round/{n}"],sheet,line),paint(n),fine=.5)
    return b,drawn
