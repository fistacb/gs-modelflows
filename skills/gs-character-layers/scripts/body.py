"""The last step of the inference: the whole body, also where nothing shows of it, and the room that the views leave to every part that lies over it.

What is seen of the body is measured. The rest comes from the table of the body, brought to the measured joints. The placement takes these values as they are and lays the clothes over them.
"""
import functools
import numpy as np
from scipy import ndimage as nd
import branch
import form
import rim
import shape
import skeleton
import solid
from names import bands_of,base,inside,side_of,together,twin
from parts import ACROSS,ALONG,Parts,SECTION,WORD,at_view,figure,plane_at,joined,known_or,paint,sampled
from schema import keep,read,save,stop,stored
from shapes import BODY,BONES,CHAIN,CLOTH,FIXED,PIECES
from shared.bones import axes as bone_axes,ends as bone_ends
from skeleton import outline
from solid import reaches,smooth

DEEP = dict(front="d",back="d",side="w") # Which half width of a limb runs into the view.
# Where the clothes of a part of the body come from: the chain it belongs to and those that go on over it, the bare part it runs into, and its sides.
UNDER = dict(torso=(("torso",),"neck",("",)),hips=(("torso",),None,("",)),upper_arm=(("arm","torso"),None,("_R","_L")),forearm=(("arm",),"hand",("_R","_L")),thigh=(("leg",),None,("_R","_L")),shin=(("leg",),None,("_R","_L")))
# The joints a limb runs between, and whether it ends there: no other limb goes on from the toes, and the foot points another way than the shin.
JOINTS = dict(torso=("neck","waist",False),hips=("waist","seat",False),upper_arm=("shoulder","elbow",False),forearm=("elbow","wrist",False),thigh=("hip","knee",False),shin=("knee","ankle",False),foot=("ankle","toe",True))
NEXT = dict(torso="hips",upper_arm="forearm",thigh="shin") # The limb that goes on from the lower joint of another one.
RAW = ("may","brim","over") # The tables that Body.room makes its own of. Nothing after it reads them.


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


def stretch(on, at):
    """For every row of a mask the first and the last place of the stretch that this place lies in. Where the place itself is off, the first comes after the last."""
    n = on.shape[1]; k = np.arange(n); row = np.arange(len(on)); before = np.maximum.accumulate(np.where(on,-1,k),1); after = np.minimum.accumulate(np.where(on,n,k)[:,::-1],1)[:,::-1]
    return before[row,at]+1,after[row,at]-1


def outward(x, y, sign):
    """The line through these places that bends one way only: the outermost one for sign 1, the innermost one for sign -1."""
    q = []
    for e in zip(x,y):
        while len(q)>1 and sign*((q[-1][1]-q[-2][1])*(e[0]-q[-2][0])-(e[1]-q[-2][1])*(q[-1][0]-q[-2][0]))<=0: q.pop()
        q.append(e)
    return np.array(q).T


def body_config(names, roles, table, points, frame, step, build):
    """Which measured part tells what about the hidden body. Follows from the chains the parts belong to."""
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
    d = table["face"]
    middle = lambda k: np.mean([points[k+w][:2] for w in WORD.values()],0); table = plain_neck(table,dict(front=(middle("ear"),middle("shoulder")))); cfg = body_config(names,roles,table,points,frame,step,build) # Before the body is known, its neck runs from the middle of the ears to that of the shoulders.
    # Hair or a hat can cover the profile. The outermost skin that shows, or else half the width of the face, tells how far it comes forward.
    c,way = d["side_axis"] = d["side_axis"] or [0.,1]; d["visible"].setdefault("side",[[y,c-(b-a)/2,c+(b-a)/2] for y,a,b in d["visible"]["front"]])
    if sum(np.isfinite(q[1]) for q in skeleton.outline(table,["face"],"side").values())<3: d["hidden"]["side"] = []
    rows,shapes,report,problems = skeleton.fit(cfg,table,points,unit)
    limb = shapes["neck"]["own"][0]; table = plain_neck(table,{v:[np.array(limb[k],float)[[ALONG[v],1]] for k in "ab"] for v in SECTION}); drawn_neck(shapes,table); neck_shows(shapes,table); far_limbs(shapes,axes,report)
    for s in shapes.values():
        for l in [*s["own"],*s.get("near",[])]: l["cap"] = bone_ends(l) # How far both round ends of every limb reach.
    return cfg,shapes,report,problems


def far_limbs(shapes, axes, report):
    """The side view shows one arm and one leg. The far ones lie as deep as these, joint by joint."""
    near,far = {-1:("_L","_R"),1:("_R","_L")}[axes.get("side",{}).get("facing",-1)]
    replaced(shapes,[(l,dict(l,a=[*l["a"][:2],k["a"][2]],b=[*l["b"][:2],k["b"][2]])) for n in (*BONES["arm"],"hand",*BONES["leg"]) if {n+near,n+far}<={*shapes} for k,l in zip(shapes[n+near]["own"],shapes[n+far]["own"])])
    joints = report["joints"]
    for n,q in joints.items(): q["final"] = [*q["final"][:2],joints.get(n.replace(WORD[far],WORD[near]),q)["final"][2]]


def plain_neck(table, bone):
    """The table with only those rows of the neck that show both of its real edges, with its bone between them. What shows beside hair or a collar is a piece of it and tells neither its width nor its place.
    Where a view has no such row, the widest one that it shows stands for the whole height of the neck, with its middle. There an end that something hides counts as far as it is seen. A view that shows nothing of the neck tells nothing. bone: per view two places (across the view, height) on that bone. The rows of other views stay."""
    out = dict(table)
    for d in [table[n] for n in {"neck"}&{*table}]:
        seen,hidden = dict(d["visible"]),dict(d.get("hidden",{}))
        for v,(a,b) in [q for q in bone.items() if q[0] in seen]:
            ends,real = outline(table,["neck"],v,(-np.inf,np.inf)),outline(table,["neck"],v); on = {y for y,(l,r) in real.items() if np.isfinite([l,r]).all() and l<a[0]+(y-a[1])/(b[1]-a[1])*(b[0]-a[0])<r}; wide = max(ends,key=lambda y: np.ptp(ends[y])); hidden.pop(v,None)
            seen[v] = [k for k in seen[v] if k[0] in on] or [[y,*k[1:]] for y in range(int(np.ceil(a[1])),int(b[1])+1) for k in seen[v] if k[0]==wide]
        out["neck"] = dict(d,visible=seen,hidden=hidden)
    return out


def neck_rows(table, view):
    """[first, last] row of the neck alone. Where its outline bends most, away from the neck, the shoulders begin."""
    q = np.array(table["neck"]["visible"][view],float); y,i = np.unique(q[:,0],return_inverse=True); a,b = np.full(len(y),np.inf),np.full(len(y),-np.inf); np.minimum.at(a,i,q[:,1]); np.maximum.at(b,i,q[:,2])
    w = nd.gaussian_filter1d(b-a,1.,mode="nearest"); i = int(w.argmin()); w = w[i:]
    return [int(y[0]),int(y[len(y)-1-int(np.argmax((np.linspace(w[0],w[-1],len(w))-w)[::-1]))])]


def drawn_neck(shapes, table):
    """The place and the thickness of the neck are those of the rows that plain_neck leaves. A view that shows nothing of it leaves the estimated ones."""
    limb = shapes["neck"]["own"][0]; a,b = np.asarray(limb["a"],float),np.asarray(limb["b"],float); t = np.asarray(limb["t"],float); y = a[1]+t*(b[1]-a[1]); even = lambda q: nd.gaussian_filter1d(q,2,mode="nearest")
    views = [v for v in SECTION if v in table.get("neck",{}).get("visible",{})]
    for view in views:
        _,w,c = SECTION[view]; axis = ALONG[view]; last = neck_rows(table,views[0])[1]; e = {k:q for k,q in outline(table,["neck"],view).items() if k<=last}
        k = sorted(e); q = np.array([e[i] for i in k],float).reshape(-1,2); bone = a[axis]+(y-a[1])/(b[1]-a[1])*(b[axis]-a[axis])
        limb.update(zip((c,w),known_or([joined(y,k,even(q.mean(1)))-bone,joined(y,k,even(np.ptp(q,axis=1)/2))],[limb[c],limb[w]]).round(3).tolist()))
    replaced(shapes,[(limb,limb)]) # The neighbours melt into the neck as it is now.


def neck_shows(shapes, table):
    """Down to where the neck is as wide as it is drawn: the last row that plain_neck leaves, or two thirds of its length."""
    limb = shapes["neck"]["own"][0]; top,low = limb["a"][1],limb["b"][1]
    shapes["neck"]["shows"] = float(max([k for n in {"neck"}&{*table} for k in outline(table,[n],"front")],default=top+(low-top)*2/3))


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


def straight(x, y, at):
    """The straight line that comes closest to these places. A single place gives a level one."""
    mid = np.mean(x); return np.linalg.lstsq(np.c_[np.ones(len(x)),np.asarray(x)-mid],np.asarray(y),rcond=None)[0]@np.stack([np.ones(len(at)),np.asarray(at)-mid])


DEPTH = dict(front="side",back="side",side="front") # The view that shows how deep something lies that is built from this one.
# The part of the body that begins at a joint, for every chain of bones in joints.bones.
BONE_AT = {("head","neck"):"face",("torso","neck"):"body_torso",("torso","waist"):"body_hips",("arm","shoulder"):"body_upper_arm",("arm","elbow"):"body_forearm",("leg","hip"):"body_thigh",("leg","knee"):"body_shin"}


class Plans(Parts):
    """Inference from the finished body, before any clothing has been placed."""

    def order(self):
        # What is worn from the inside out, each after what it is fixed to, and last what the hands hold. Of a pair the near one comes first: the far one has the mirror image of what only the side view shows.
        shape = lambda n: self.role(n)["shape"]
        return sorted([n for n in self.sheet.names if (self.shown(n) or shape(n) in PIECES and self.views_of(n)) and shape(n) not in BODY],key=lambda n:(shape(n)=="separate",self.role(n)["layer"],shape(n) in FIXED,not self.sheet.seen("side",n)))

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

    def under_of(self, name):
        """The name of the part of the body that a shape sits on: the face on the head, or else the limb or the trunk nearest to its middle row."""
        top,low,_ = self.rows(name); stems = {"body_"+k for k in BONES[self.role(name)["on"]]} or {"face"}
        return min([n for n in self.values if base(n) in stems and together(n,name)],default=None,key=lambda n:abs((self.places[n][:,1].min()+self.places[n][:,1].max())/2-(top+low)/2))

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

    def closed_plan(self, name):
        """What the measured values alone settle of a closed round shape: one section per row, the plane it ends in, and the line around it there. A tip that hangs beside it is a piece of its own in both views.
        Nothing that is built later counts here, so what lies inside of it can ask for it first."""
        sheet = self.sheet; bands = bands_of(sheet.names,self.roles,name); whole = [name,*bands]
        top = self.rows(name)[0]; low = max(self.rows(n)[1] for n in whole); ys = np.arange(top,low+1); host = self.under_of(name); under = self.places[host]
        # Its width in front and its depth from the side, one strip per piece. Where no view tells the one, it is as wide as the other, around what it sits on.
        got = {ALONG[v]:self.strips(v,name,ys) for v in sheet.views()[::-1] if any(sheet.seen(v,n) for n in whole)}
        for a,b in [q for q in ((0,2),(2,0)) if q[0] not in got]: c = float((under[:,a].min()+under[:,a].max())/2); got[a] = [(i,j,c-(r-l)/2,c+(r-l)/2) for i,j,l,r in got[b]]; self.notes.setdefault(name,{})["edge"] = "estimated from the other direction"
        both = sorted([(*got[0][a],*got[2][b]) for a,b in branch.pairs(got[0],got[2])],key=lambda q:-q[1]); trunk = both[0] # The one that goes down furthest is the trunk.
        # What it sits on comes out of it below. Its foot is slanted: measured along the lower edge of the shape and its band.
        line = self.foot_plane(whole,lambda v,a,rows,sign: form.across_stack(ys,both,v,a,rows,sign)); self.notes.setdefault(name,{}).update([("foot","estimated: level, at its last drawn row")]*(not np.isfinite(line).all())); line = known_or(line,[0.,0.,0.,float(low)]); plane = functools.partial(plane_at,line)
        # The shape goes on below the lowest place of its foot, as wide and as deep as in its last row, so that it ends at the foot all around. A tip beside it stays as it is drawn.
        ring,_ = shape.foot_ring(self.shut(trunk,ys,[line])); more = np.maximum(int(np.ceil(plane(ring[:,0],ring[:,2]).max()))+2-low,0); down = lambda q: np.pad(q,(0,more),mode="edge")
        a,b,l,r,c,d,back,front = trunk; trunk = (a,b+more,down(l),down(r),c,d+more,down(back),down(front)); both = [trunk,*both[1:]]; ys = np.arange(top,low+more+1); parts = [self.shut(trunk,ys,[line]),*(self.shut(q,ys,[]) for q in both[1:])]
        return dict(host=host,ys=ys,trunk=trunk,foot=line,value=dict(kind="several",parts=parts,within=[]))

    def flare_plan(self, name):
        """Fix the ends, the two halves of the rim and the side limit. Missing coordinates follow the root centre."""
        sheet = self.sheet; seen,ends,tips = {},{},{}
        for v in [v for v in sheet.views() if sheet.seen(v,name)]:
            q = self.columns[v,name]; u = sheet.across(v,q[:,0]+.5); q = q[np.argsort(u)]; u = np.sort(u); ends[v] = (float(u[0])-.5,float(u[-1])+.5); tips[v] = tuple((q[[0,-1],1]+q[[0,-1],4])/2)
            # A line is the edge of the plate where the paper lies beyond it, or a part that the plate hides. Everywhere else something lies over the edge, or the plate grows out of it there.
            free = np.r_[True,np.asarray(sheet.hides[v],bool)[sheet.id[name]-1],False]; seen[v] = u,*(np.where(free[q[:,beyond].astype(int)],q[:,at],np.nan) for at,beyond in ((1,2),(4,5)))
        # Its width and its depth. What no view shows is as wide as the other way, around the middle of what it grows from.
        front = [v for v in ("front","back") if v in ends]; like = np.array([-.5,.5])*np.ptp(next(iter(ends.values())))
        across = [*(ends[v] for v in front),like][0]; zb,zf = ends.get("side",like); low,high = tips.get("side",(np.nan,np.nan))
        self.notes.setdefault(name,{}).update([("depth","estimated from its width in front")]*("side" not in ends))
        count = 4*int(np.ceil(np.ptp(across))); plan = ((across[0]+across[1])/2,np.ptp(across)/2,0.,zf,zb)
        rule = dict(across=across,depth=(zb,zf),follow_x=not front,follow_z="side" not in ends,line=self.line,count=count,tips=(high,low),curve="side",limit="unlimited")
        domed = False
        for v in {"side"}&ends.keys():
            q = self.columns[v,name]; u = sheet.across(v,q[:,0]+.5); i = np.argsort(u); z = np.arange(zb+.5,zf)
            top_y = known_or(joined(z,u[i],smooth(q[i,1],self.line)),np.full(len(z),np.inf))
            rule.update(limit="profile",top=(z,top_y))
            domed = bool(np.isfinite(high) and np.isfinite(low) and float(np.nanmin(top_y))<min(high,low)-self.line) # A downward-curving dome arches above its own rim tips, so front/back upper silhouettes show the dome crest rather than the rim edge.
        for v in front[:1]:
            rim_seen = [(u,np.full_like(u,np.nan),lo) if domed else (u,hi,lo) for u,hi,lo in (seen[k] for k in front)]
            rule.update(curve="profile",heights=rim.heights(plan,rim_seen,tips[v],(high,low),self.line,count))
        return rule

    def profile(self, name, v, size):
        """How deep a part lies, as the other view shows it: a list of one that is empty where that view does not show it. In it stand two things. First the strips of the part in this view v, each with the pixels nearest to it and, at every row, its side toward the viewer of v as the other view shows it, smoothed over the width of a drawn line. Then how wide the strips of the other view are, row by row.
        The strips of both views go together by their heights, as those of a closed shape do. Where one strip here is several there, it lies in the middle of these. size: rows and columns of the view."""
        ys = np.arange(size[0]); a = self.sheet.across(v,np.arange(size[1])+.5); out = []
        for view,k in self.views_of(name,[DEPTH[v]]):
            here,there = self.strips(v,name,ys),self.strips(view,k,ys); pairs = branch.pairs(here,there)
            who = np.argmin([np.maximum(np.maximum(l[:,None]-a,a-r[:,None]),np.maximum(first-ys,ys-last)[:,None]) for first,last,l,r in here],0) # How far a pixel lies outside of every strip, across or down.
            out.append(([(who==i,nd.gaussian_filter1d(np.mean([(l+r+self.toward(v)*(r-l))/2 for n,j in pairs if n==i for _,_,l,r in [there[j]]],0),self.line,mode="nearest")) for i in range(len(here))],np.concatenate([(r-l)[first:last+1] for first,last,l,r in there])))
        return out

    def thickness(self, name, v):
        """The profile and half thickness, independent of the surface the piece sits on."""
        round_ = self.role(name)["shape"]=="cord"; m = self.own(v,name)
        # The other view shows how it leans, height by height, and how thick it is: the lower quartile of its widths there, since it is wider where it is turned or bent.
        z = self.profile(name,v,m.shape); half = self.told("locks" if round_ else "round",v,name)*m
        deep_ = max((max([self.gap_of(name),*(float(np.quantile(q,.25)) for _,q in z)]),2*float(half.max()))[round_],self.step); half = np.maximum(half*(deep_/max(2*float(half.max()),self.step)),self.step/2)*m # A cord is as thick as it is wide here, and a flat thing as the other view shows it, and no less than the gap. Toward its edge it gets thinner.
        return dict(profile=z,half=half)

    def plans(self, hosts):
        """Resolve each attachment before placement. A named skin region belongs to the underlying body."""
        self.given = {}; ready = set(self.values); order = self.order(); pieces,targets,closed,plates,rows = {},{},{},{},{}
        asked = []
        for n in order:
            kind = self.role(n)["shape"]
            rows[n] = self.rows(n)
            if kind in FIXED:
                host = hosts.get(n)
                if host and host not in ready and self.role(host).get("skin"): host = self.under_of(n)
                if host not in ready:
                    asked.append(f"relations.json: write in attached_to of {base(n)} a part available before {n} (got {hosts.get(n)})")
                    continue
                targets[n] = host
            if kind in PIECES:
                v,own = self.most[n]; self.given[n] = dict(host=targets[n])
                if own==n: pieces[n] = self.thickness(n,v)
            if kind=="closed": closed[n] = self.closed_plan(n)
            if kind=="flare": plates[n] = self.flare_plan(n)
            ready.add(n)
        stop(asked)
        rows.update({n:self.rows(n) for n in self.sheet.names if n not in rows and self.shown(n)})
        return dict(order=order,rows=rows,hosts=targets,pieces=pieces,closed=closed,plates=plates)


class Body(Plans):
    """The values of the body: its limbs, the face, the ears and the hands."""
    def __init__(self, sheet, roles, shapes, joints, step, line, gap, tables, most, marks, features, brows, chin_tip, slim):
        """joints: where the bones meet. marks, features, brows, chin_tip: what was read of the face. slim: the least thickness of every limb against the estimated one."""
        super().__init__(sheet,roles,shapes,step,line,gap,tables,most); self.joints,self.marks,self.features,self.brows,self.chin_tip,self.slim = joints,marks,features,brows,chin_tip,slim
        self.skin = self.told("usual","front","face") # The face is lit from the front. Its most usual color is that of the skin.
        self.bare = [n for n in self.sheet.names if self.role(n)["shape"]=="skin" and self.shown(n)]

    def allowed(self, view, name):
        """Where a view lets a part lie. Over the head a brim is the near half: the hair goes on below it."""
        return self.told("may",view,name)&~(self.told("brim",view,name)&np.logical_not(self.sheet.skull.get(view,False)))
    @functools.lru_cache(None)
    def may(self, view, name):
        """Signed distance in pixels to that place, positive inside. It depends on where the skull is: see run."""
        return solid.evened(self.allowed(view,name),self.line)

    # ---- the limbs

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

    def limbs(self):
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
            for view,*pick in self.pairs(): found[name,view] = t,*self.sections_of(name,view,new[name],*pick)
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

    def sections_of(self, name, view, l, pick, wide, off):
        """(which sections show both edges, their width against the usual one, how far their middle is moved)."""
        half,mid,reach,r,c = self.across_limb(view,l,l["t"],pick,wide,off); row = np.arange(len(half)); at = abs(reach-mid[:,None]).argmin(1); none = np.zeros(self.told("figure",view).shape,bool)
        chain = CHAIN.get(base(name),"torso"); skin = [*((self.own(view,n),self.told("clear",view,n)) for n in self.bare if self.sheet.seen(view,n) and self.role(n)["on"]==chain and together(n,name)),(none,none)]; on,real = (np.stack([sampled(np.asarray(q[k],bool),r,c) for q in skin]) for k in (0,1))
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
        chain = CHAIN.get(base(name),"torso"); key = (chain,side_of(name),view); cache = getattr(self,"_body_room",None)
        if cache is None: cache = self._body_room = {}
        if key in cache: return cache[key]
        role = self.role; shown = {n:k for n in self.sheet.names for k in [self.drawn_as(view,n)] if k}; rooms = []
        for n in [n for n in shown if together(n,name) and (chain in role(n)["limbs"] or role(n).get("skin") and role(n)["on"]==chain)]:
            # Between this part and the skin lies everything that it goes around here, each with its own thickness.
            under = [q for q in inside(n,self.sheet.names,self.roles) if chain in role(q)["limbs"] and q in shown]; k = shown[n]
            rooms.append(self.may(view,k)-self.told("over",view,k)-self.gap_of(n)-sum(self.gap_of(q)*(self.may(view,shown[q])>0) for q in under))
        out = np.max(rooms,0)>0 if rooms else solid.signed(self.told("figure",view))>self.gap; cache[key] = out; return out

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
            """Every row of one edge: as it is measured, and between two measured rows in straight lines. Above the first of them the section of the table goes on, in the median proportion measured along the face."""
            m = np.flatnonzero(np.isfinite(seen)); out = joined(ys,ys[m],seen[m])
            with np.errstate(divide="ignore",invalid="ignore"):
                for i in m[:1]: out[:i] = axis[:i]+(usual-axis)[:i]*max(1.,float(np.nanmedian((seen[m]-axis[m])/(usual[m]-axis[m]))))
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

    # ---- all of it

    def run(self):
        """The limbs, the head, and then the ears and the hands, which lie on them. Where a part may lie over the head is settled as soon as that is there."""
        self.limbs(); self.head(); self.sheet.skull.update({v:nd.binary_dilation(np.isfinite(self.depth("face",v,self.toward(v))),iterations=int(np.ceil(self.gap))) for v in {"front","back"}&{*self.sheet.views()}}); self.may.cache_clear()
        ways = dict(ear=self.ear,hand=self.hand); shape = lambda n: self.role(n)["shape"]
        for n in sorted([n for n in self.sheet.names if (self.shown(n) or shape(n) in PIECES and self.views_of(n)) and shape(n) in ways],key=lambda n:(self.role(n)["layer"],shape(n) in FIXED,not self.sheet.seen("side",n))): ways[shape(n)](n)
        self.hidden_ears()

    def room(self):
        """The tables that the placement reads, now that the head is there. skull: where a view shows the head and the air around it. room: how far inside of the place where cloth can lie a pixel is, less what the parts over it need. reach: how far inside of the place where the view does not show that a strand is missing."""
        out = {k:q for k,q in self.tables.items() if k.split("/")[1] not in RAW}; out.update({f"{v}/skull/all":q for v,q in self.sheet.skull.items()})
        for v,n in ((v,n) for v in self.sheet.views() for n in self.sheet.names if self.sheet.seen(v,n)):
            if self.role(n)["shape"] in CLOTH: out[f"{v}/room/{n}"] = self.may(v,n)-self.told("over",v,n)
            if self.role(n)["shape"]=="strand": out[f"{v}/reach/{n}"] = solid.carried(self.allowed(v,n),self.told("figure",v),self.line)
        return out


def estimate(src, tables):
    """Writes the dimensions and attachment rules to plans.npz, the body values to body.npz, and its bones, its joints and how they were found to body.json, and returns the tables that the placement reads. src: the folder inferred/, in which everything else is there. tables: see gauge.tables."""
    num,found,told = (read(src/f) for f in ("measurements.json","joints.json","described.json")); axes,floor,line = num["axes"],num["floor"],num["line"]; got = stored(src/"figure.npz"); ink = figure(num,told,got)
    cfg,limbs,report,problems = fit_body(told["runs"],told["names"],told["table"],found["points"],axes,[0,floor,floor],1.,found["build"],found["raster"])
    at = {k:np.asarray(q["final"]) for k,q in report["joints"].items()}; neck = limbs["neck"]["own"][0]; at.update(chin=[0.,num["face"]["chin"]],neck=neck["b"],skull=neck["a"],waist=limbs["torso"]["own"][0]["b"],hip=(at["hip_right"]+at["hip_left"])/2)
    b = Body(solid.views_from(ink),told["table"],limbs,at,1.,line,told["gap"],{k:np.asarray(q) for k,q in tables.items()},told["most"],told["marks"],num["features"],num["brows"],told["chin_tip"],{n:min(1.,q["start"]*q["slimmest"]/q["final"]) for n,q in report["girth"].items()}); b.run()
    b.ends = {(v,n,key):(y,met) for v,n,key,y,met in told["ends"]}; b.columns = got["columns"]
    out_tables = b.room(); b.tables = out_tables
    keep(src/"plans.npz",b.plans(told["hosts"]))
    keep(src/"body.npz",b.kept("figure",[0.,0.,0.])); save(src/"body.json",dict(shapes=limbs,joints=at,body=cfg,report=report,problems=problems,notes=b.notes)); return out_tables
