"""Place one jointed human skeleton on estimated joints and describe the hidden body around its bones.

Bone lengths, joint positions, waist and girth come from the drawing. assets/body.json holds plain ratios of
human thickness for what nothing in the drawing fixes. Splats are later placed around the bones; there is no mesh.
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
import landmarks
import measured_design as md
from shared.bones import axes,extent,field,rings

ASSET = Path(__file__).resolve().parents[1]/"assets/body.json"
SIDES = dict(R="right",L="left")
LIMBS = dict(upper_arm=("shoulder","elbow"),forearm=("elbow","wrist"),thigh=("hip","knee"),shin=("knee","ankle"))
MAIN = [f"{n}_{s}" for s in SIDES.values() for n in ("shoulder","elbow","wrist","hip","knee","ankle")]
PARENT = dict(elbow="shoulder",wrist="elbow",knee="hip",ankle="knee")
# The usual three standard errors before evidence counts as contradictory.
REACH = 3.
# Chosen, not measured: how far neighbouring limbs melt into each other, as a share of the usual limb radius.
# No drawing shows it. It rounds the crease between two limbs and changes no width, depth or joint.
MELT = .2
CHAIN = [("head","neck"),("neck","torso"),("torso","hips")]+[pair for s in SIDES for pair in (
    ("torso","upper_arm_"+s),("upper_arm_"+s,"forearm_"+s),("forearm_"+s,"hand_"+s),
    ("hips","thigh_"+s),("thigh_"+s,"shin_"+s),("shin_"+s,"foot_"+s))]

def require(ok,why):
    if not ok: raise ValueError(why)

def template(build):
    data = md.read(ASSET)["builds"]
    require(build in data,"build: female, male or neutral")
    t = data[build]
    turn = lambda v:{k:turn(q) for k,q in v.items()} if isinstance(v,dict) else np.asarray(v,float) if isinstance(v,list) else v
    return turn(t)

def grid(points):
    """The detector answers on a coarse grid. Its spacing is the least error any joint has."""
    v = np.array([points[k][:2] for k in MAIN])
    d = np.concatenate([np.diff(np.unique(np.round(v[:,i],3))) for i in (0,1)])
    d = d[d>.5]
    require(len(d),"joints coincide")
    return float(d.min())

def bone(j,part):
    kind,s = part.rsplit("_",1)
    a,b = LIMBS[kind]
    return j[f"{a}_{SIDES[s]}"],j[f"{b}_{SIDES[s]}"]

def joint_model(points,t,depth,trunk,floor):
    """Left and right share bone lengths but not directions. Foreshortening becomes depth."""
    for k in MAIN:
        require(k in points and np.isfinite(points[k]).all() and points[k][2]>0,k+": joint missing")
    unit = grid(points)
    seen = np.array([points[k][:2] for k in MAIN])
    spread = unit/np.minimum([points[k][2] for k in MAIN],1)
    tj = t["joints"]
    length = np.array([np.mean([np.linalg.norm(np.subtract(*bone(tj,f"{k}_{s}"))) for s in SIDES]) for k in LIMBS])
    pairs = [[(MAIN.index(f"{a}_{s}"),MAIN.index(f"{b}_{s}")) for s in SIDES.values()] for a,b in LIMBS.values()]
    flat = np.array([[np.linalg.norm(seen[i]-seen[j]) for i,j in p] for p in pairs])
    scale = float(np.median(flat.max(1)/length))
    # This drawing itself tells how far its proportions stray from the ratio table, down to what the detector resolves.
    stray = max(float(np.std(np.log(flat.max(1)/length))),unit/float(np.median(flat.max(1))))
    foot = np.mean([np.linalg.norm(tj["toe_"+s]-tj["ankle_"+s]) for s in SIDES.values()])*scale
    n = len(MAIN)
    def unpack(v): return v[:3*n].reshape(n,3),v[3*n],v[3*n+1:]
    def error(v):
        p,s,d = unpack(v)
        out = [((p[:,:2]-seen)/spread[:,None]).ravel(),d/stray]
        for k,p2 in enumerate(pairs):
            for i,j in p2: out.append([(np.linalg.norm(p[i]-p[j])-np.exp(s+d[k])*length[k])/unit])
        z = []
        for i,name in enumerate(MAIN):
            kind,side = name.split("_")
            if name in depth: z.append((p[i,2]-depth[name])/unit)
            elif kind=="ankle": z.append((p[i,2]-trunk(name))/foot) # A standing figure has its trunk above its feet.
            elif kind in PARENT:
                up = f"{PARENT[kind]}_{side}"
                own = np.linalg.norm(tj[name]-tj[up])*np.exp(s)
                z.append((p[i,2]-p[MAIN.index(up),2]-(tj[name]-tj[up])[2]*np.exp(s))/own)
            else: z.append((p[i,2]-trunk(name))/unit)
        for side,y in floor.items():
            # The ankle height is a length of the skeleton like any bone.
            own = (t["ground"]-tj["ankle_"+side][1])*scale
            z.append(np.log(max(y-p[MAIN.index("ankle_"+side),1],1)/own)/stray)
        # Shoulders and hips keep the proportion of a human, or clothes would squeeze only one of them.
        gap = [abs(p[MAIN.index(k+"_left"),0]-p[MAIN.index(k+"_right"),0]) for k in ("shoulder","hip")]
        z.append(np.log(max(gap[0],1)/max(gap[1],1)/t["shoulder_to_hip"])/stray)
        for a,b,c,way in (("shoulder","elbow","wrist",1),("hip","knee","ankle",-1)):
            for side in SIDES.values():
                a1,b1,c1 = (p[MAIN.index(f"{k}_{side}")] for k in (a,b,c))
                u = np.clip((b1-a1)[:2]@(c1-a1)[:2]/max((c1-a1)[:2]@(c1-a1)[:2],1e-9),0,1)
                z.append(max(way*(b1[2]-a1[2]-u*(c1-a1)[2]),0)/unit)
        return np.concatenate([np.ravel(a) for a in out+[z]])
    start = np.r_[np.c_[seen,[depth.get(k,trunk(k)) for k in MAIN]].ravel(),np.log(scale),np.zeros(len(LIMBS))]
    return least_squares(error,start,loss="soft_l1").x,error,unpack,seen,spread,unit,stray

def resize(limb,a,b,wide,deep):
    """One limb of the ratio table on a new bone. wide and deep are pixels per unit, one value or one per section."""
    return dict(a=np.asarray(a,float),b=np.asarray(b,float),t=limb["t"],w=limb["w"]*wide,cu=limb["cu"]*wide,d=limb["d"]*deep,cv=limb["cv"]*deep)

def pose(t,j,scale,girth,head,feet,waist=None):
    """All limbs of the body around the placed joints."""
    tj,L = t["joints"],t["limbs"]
    mid = lambda q,k:(q[k+"_right"]+q[k+"_left"])/2
    gap = lambda q,k:abs(q[k+"_left"][0]-q[k+"_right"][0])
    hip,sh,thip,tsh = mid(j,"hip"),mid(j,"shoulder"),mid(tj,"hip"),mid(tj,"shoulder")
    out = {}
    # The spine runs from hips to shoulders. Its bend comes from the ratio table.
    def spine(q):
        k = (q[1]-thip[1])/(tsh[1]-thip[1])
        base = hip+k*(sh-hip); line = thip+k*(tsh-thip)
        return base+[0,0,(q[2]-line[2])*scale]
    neck,mark,low = spine(tj["neck"]),spine(tj["waist"]),hip.copy()
    chest,seat = gap(j,"shoulder")/gap(tj,"shoulder"),gap(j,"hip")/gap(tj,"hip")
    middle = (chest+seat)/2
    if waist:
        n = L["hips"]
        middle = waist["wide"]/np.interp(waist["t"],n["t"],n["w"])
        deep = waist["deep"]/np.interp(waist["t"],n["t"],n["d"]) if waist.get("deep") else scale*girth["torso"]
    else: deep = scale*girth["torso"]
    s = L["torso"]["t"]
    top = (tsh[1]-tj["neck"][1])/(tj["waist"][1]-tj["neck"][1])
    ease = np.clip((s-top)/(1-top),0,1)
    out["torso"] = resize(L["torso"],neck,mark,(chest*(1-ease)+middle*ease)*(1 if waist else girth["torso"]),scale*girth["torso"]*(1-ease)+deep*ease)
    s = L["hips"]["t"]; ease = np.clip(s,0,1)
    out["hips"] = resize(L["hips"],mark,low,(middle*(1-ease)*(1 if waist else girth["torso"])+seat*ease*girth["hips"]),deep*(1-ease)+scale*girth["hips"]*ease)
    hs,chin,tchin = head
    skull = lambda q:chin+(np.asarray(q)-tchin)*hs
    n = L["head"]; tall = np.linalg.norm(n["b"]-n["a"])*hs
    out["head"] = dict(resize(n,skull(n["a"]),skull(n["b"]),hs,hs),cap=np.array([n["t"][0],1-n["t"][-1]])*tall)
    out["neck"] = resize(L["neck"],skull(tj["skull"]),neck,scale*girth["neck"],scale*girth["neck"])
    for s,side in SIDES.items():
        for kind in LIMBS:
            n = f"{kind}_{s}"; out[n] = resize(L[n],*bone(j,n),scale*girth[n],scale*girth[n])
        n = "hand_"+s
        a,b = bone(j,"forearm_"+s)
        size = np.linalg.norm(tj["tip_"+side]-tj["wrist_"+side])*scale
        out[n] = resize(L[n],b,b+(b-a)/np.linalg.norm(b-a)*size,*[scale*girth["forearm_"+s]]*2)
        # Heading, length, width and floor of a foot are fitted to its footwear, apart from the joints.
        n = "foot_"+s; f = L[n]
        yaw,long,wide,floor = feet[n]
        a = j["ankle_"+side]
        tall = (floor-a[1])/(t["ground"]-tj["ankle_"+side][1])
        c,d = f["a"]-tj["ankle_"+side],f["b"]-f["a"]
        ahead = np.hypot(d[0],d[2])*scale*long
        way = np.arctan2(d[0],d[2])+yaw
        start = a+[c[0]*scale,c[1]*tall,c[2]*scale]
        out[n] = resize(f,start,start+[np.sin(way)*ahead,0,np.cos(way)*ahead],scale*wide,tall)
    return connect(out,waist)

def section(limb,t):
    """Centre and half sizes of a limb at one place along its bone."""
    a,size,e,u,v = axes(limb)
    w,d,cu,cv = (float(np.interp(t,limb["t"],limb[k])) for k in ("w","d","cu","cv"))
    return a+t*size*e+cu*u+cv*v,w,d

def meet(a,b):
    """Two bones share one section at their joint. Each limb eases toward it over the thickness of the joint."""
    (ca,wa,da),(cb,wb,db) = section(a,1),section(b,0)
    middle,wide,deep = (ca+cb)/2,np.sqrt(wa*wb),np.sqrt(da*db)
    out = []
    for limb,c,w,d,end in ((a,ca,wa,da,1),(b,cb,wb,db,0)):
        _,size,_,u,v = axes(limb)
        reach = min(2*max(wide,deep)/size,1)
        k = np.clip(1-abs(end-limb["t"])/reach,0,1); k = k*k*(3-2*k)
        out.append(dict(limb,w=limb["w"]*(wide/w)**k,d=limb["d"]*(deep/d)**k,cu=limb["cu"]+k*((middle-c)@u),cv=limb["cv"]+k*((middle-c)@v)))
    return out

def connect(limbs,waist):
    """Close the trunk around the joints that carry the limbs."""
    out = dict(limbs)
    for s in SIDES:
        for a,b in (("upper_arm_","forearm_"),("thigh_","shin_"),("forearm_","hand_")):
            out[a+s],out[b+s] = meet(out[a+s],out[b+s])
    # The pelvis reaches as wide as the thighs it carries.
    h = out["hips"]
    tops = [section(out["thigh_"+s],0) for s in SIDES]
    middle = section(h,1)[0][0]
    wide = max(abs(c[0]-middle)+w for c,w,_ in tops)
    start = waist["t"] if waist else 0.
    t = np.linspace(h["t"][0],1,12)
    h = dict(h,**{k:np.interp(t,h["t"],h[k]) for k in ("w","d","cu","cv")},t=t)
    k = np.clip((t-start)/(1-start),0,1); k = k*k*(3-2*k)
    base = float(np.interp(start,t,h["w"]))
    h["w"] = np.where(t<start,h["w"],base+(wide-base)*k)
    low = float(np.mean([w for _,w,_ in tops]))
    # Thighs leave the pelvis with its depth and taper from there, so the seat has no step.
    end,_,deep = section(h,1)
    for s,(c,_,d) in zip(SIDES,tops):
        n = out["thigh_"+s]
        k = np.clip(1-n["t"]/min(2*deep/axes(n)[1],1),0,1); k = k*k*(3-2*k)
        out["thigh_"+s] = dict(n,d=n["d"]*(deep/d)**k,cv=n["cv"]+k*(end[2]-c[2])/axes(n)[4][2])
    n,h = meet(out["torso"],h)
    out["torso"] = n
    out["hips"] = dict(h,cap=[min(h["w"][0],h["d"][0]),low])
    return out

def collars(limbs):
    """Collar bones carry the shoulders. They are part of the torso."""
    root,w0,d0 = section(limbs["neck"],1)
    out = []
    for s in SIDES:
        tip,w,d = section(limbs["upper_arm_"+s],0)
        r0,r1 = min(w0,d0),min(w,d)
        ease = np.linspace(0,1,5)
        size = r0+(r1-r0)*ease
        out.append(dict(a=root,b=tip,t=ease,w=size,d=size,cu=0*ease,cv=0*ease))
    return out

def cranium(limb,t,hs):
    """The head without its face: below the eyes only the part behind the ears."""
    n = dict(limb); y = n["a"][1]+n["t"]*(n["b"][1]-n["a"][1])
    eye = (t["joints"]["eye"][1]-t["limbs"]["head"]["a"][1])*hs+n["a"][1]
    ease = np.clip((y-eye)/((t["joints"]["skull"][1]-t["joints"]["eye"][1])*hs)+1,0,1)
    front = (n["cv"]+n["d"])*(1-ease)
    back = n["cv"]-n["d"]
    # The skull ends where nothing of it is left behind the axis.
    left = np.flatnonzero(front-back<=0)
    stop = left[0] if len(left) else len(y)
    require(stop>=3,"head: no skull above the chin")
    n = {k:(v[:stop] if k in ("t","w","cu") else v) for k,v in n.items()}
    return dict(n,d=((front-back)/2)[:stop],cv=((front+back)/2)[:stop])

def bounds(table,ids):
    """Limits in the front and side view. A view that does not show every listed piece still shows the whole figure,
    and nothing of the body can lie outside its silhouette."""
    return [outline(table,ids,v) if all(v in table[k].get("visible",{}) for k in ids) else silhouette(table,v) for v in ("front","side")]

def span_of(d,y,view="side"):
    runs = runs_of(d,view).get(y) if view in d.get("visible",{}) else None
    return (min(a for a,b in runs),max(b for a,b in runs)) if runs else None

def silhouette(table,view):
    out = {}
    for d in table.values():
        if view not in d.get("visible",{}): continue
        for y,runs in runs_of(d,view).items():
            l,r = min(a for a,b in runs),max(b for a,b in runs)
            q = out.get(y,(l,r)); out[y] = (min(q[0],l),max(q[1],r))
    return out

def outline(table,ids,view,sure=None):
    """Outer limits of the named clothes. An edge beside another part may be covered, so it is no limit,
    except at heights (sure) where the drawing was read and the edge is the real one."""
    out = {}
    for n in ids:
        d = table[n]
        for y,runs in runs_of(d,view).items():
            l,r = min(a for a,b in runs),max(b for a,b in runs)
            cut = {e["side"] for e in d.get("hidden",{}).get(view,[]) if e["y"][0]<=y<=e["y"][1]}
            if sure and sure[0]<=y<=sure[1]: cut = set()
            if view=="side" and d["side_axis"][1]<0: cut = {dict(left="right",right="left")[c] for c in cut}
            out.setdefault(y,[]).append((l,r,"left" in cut,"right" in cut))
    lim = {}
    for y,q in out.items():
        l,r = min(q),max(q,key=lambda a:a[1])
        lim[y] = (-np.inf if l[2] else l[0],np.inf if r[3] else r[1])
    return lim

def runs_of(d,view):
    from flow import intervals
    return intervals(d,view)

def centre(d,view):
    v = [(a,b) for runs in runs_of(d,view).values() for a,b in runs]
    a,b = np.array(v).T
    return float(np.average((a+b)/2,weights=b-a))

def overflow(p,limits,pad):
    """Pixels by which body points leave the clothes, per part: left, right, back, front."""
    out = {}
    for n,(front,side) in limits.items():
        q = p[n]
        y = np.rint(q[:,1]).astype(int)
        over = np.zeros((len(q),4))
        for lim,axis,c in ((front,0,0),(side,2,2)):
            lo,hi = np.array([lim.get(k,(-np.inf,np.inf)) for k in y]).T
            over[:,c],over[:,c+1] = np.maximum(lo+pad-q[:,axis],0),np.maximum(q[:,axis]-hi+pad,0)
        out[n] = over,y
    return out

def pressure(over,pad):
    """Clothes are read to the pixel, so a breach counts against the gap on the skin, not against the detector grid.
    Both the amount and the worst place count, so a short breach is not averaged away."""
    return np.r_[(over/np.sqrt(len(over))).ravel(),over.max(0)]/pad

def cover(table,ids,step):
    """Clothes are one sampling step thick each, and one step of air lies on the skin."""
    require(ids and all(k in table for k in ids),"layers: name every garment between skin and the measured edge")
    return step*len(ids)

def tight(table,g,step):
    """Width, depth and middle of the trunk where a belt or waistband holds it."""
    pad = cover(table,g["layers"],step)
    d,(y0,y1) = table[g["id"]],g["y"]
    rows = lambda d,view,y:[[f(q[i] for q in r) for f,i in ((min,0),(max,1))] for h,r in runs_of(d,view).items() if y[0]<=h<=y[1]]
    front = np.array(rows(d,"front",(y0,y1)))
    require(len(front)>=3,g["id"]+": no rows at the waist")
    wide = float(np.median(front[:,1]-front[:,0]))
    out = dict(y=(y0+y1)/2,wide=wide/2-pad,x=float(np.median(front.mean(1))))
    s = g["side"]
    e = np.array(rows(table[s["id"]],"side",s["y"]))
    require(len(e)>=3,s["id"]+": no rows at the waist in the side view")
    if s.get("edge")=="front": return dict(out,front=float(np.median(e[:,1]))-pad)
    # The garment may already flare at the height where both edges are seen. Its front width tells by how much.
    f = np.array(rows(table[s["id"]],"front",s["y"]))
    flare = np.median(f[:,1]-f[:,0])/wide if len(f)>=3 else 1.
    return dict(out,deep=float(np.median(e[:,1]-e[:,0]))/2/max(flare,1)-pad,z=float(np.median(e.mean(1))))

def fit(cfg,table,points):
    t = template(cfg["build"])
    tj,L = t["joints"],t["limbs"]
    require("pad" not in cfg and cfg.get("step",0)>0,"give the sampling step of the plan, not a pad")
    pad = float(cfg["step"])
    parts = list(L)
    mid = lambda q,k:(q[k+"_right"]+q[k+"_left"])/2
    t["shoulder_to_hip"] = np.linalg.norm(tj["shoulder_left"]-tj["shoulder_right"])/np.linalg.norm(tj["hip_left"]-tj["hip_right"])
    depth = {k:centre(table[n],"side") for k,n in cfg.get("depth",{}).items()}
    require(set(depth)<=set(MAIN),"depth: joint names")
    require(set(MAIN)<=set(points),"joints missing")
    # Head: chin and face width from the face detector, depth from the face in the side view.
    face = [points[k] for k in ("face0_0","face0_2","face0_4","ear_left","ear_right")]
    hs = abs(face[3][0]-face[4][0])/t["head_width"]
    tchin = t["chin"]
    front = outline(table,[cfg["head"]],"side")
    n = L["head"]
    ys = face[1][1]+(n["a"][1]+n["t"]*(n["b"][1]-n["a"][1])-tchin[1])*hs
    ahead = (n["a"][2]-tchin[2]+n["cv"]+n["d"])*hs
    gaps = [front[y][1]-np.interp(y,ys,ahead) for y in front if ys[0]<=y<=ys[-1] and np.isfinite(front[y][1])]
    require(len(gaps)>=3,cfg["head"]+": no visible front edge in the side view")
    zchin = float(np.median(gaps))
    head = (hs,np.array([face[1][0],face[1][1],zchin]),tchin)
    size = float(np.median([np.linalg.norm(np.subtract(*(points[f"{k}_{s}"][:2] for k in q)))/np.linalg.norm(tj[f"{q[0]}_{s}"]-tj[f"{q[1]}_{s}"])
                            for q in LIMBS.values() for s in SIDES.values()]))
    # The face places the shoulders. The waist places the hips, or the seat would press against the skirt.
    trunk = lambda k:zchin+(tj["skull"]-tchin)[2]*hs+(tj[k]-tj["skull"])[2]*size
    waist = tight(table,cfg["waist"],pad) if "waist" in cfg else None
    if waist:
        hip = L["hips"]
        top,seat = tj["waist"],mid(tj,"hip")
        hy = np.mean([points[k][1] for k in ("hip_right","hip_left")]); sy = np.mean([points[k][1] for k in ("shoulder_right","shoulder_left")])
        k = (hy-waist["y"])/(hy-sy)
        ty = seat[1]+k*(mid(tj,"shoulder")-seat)[1]
        waist["t"] = float(np.clip((ty-top[1])/(seat-top)[1],hip["t"][0],1))
        # Middle of the section at the belt, seen from the hip joints.
        middle = (top+waist["t"]*(seat-top))[2]+np.interp(waist["t"],hip["t"],hip["cv"])-seat[2]
        if "z" not in waist: waist["z"] = waist["front"]-np.interp(waist["t"],hip["t"],hip["d"])*size
        base = waist["z"]-middle*size
        old = trunk
        trunk = lambda k:base+(tj[k]-seat)[2]*size if k.split("_")[0] in ("hip","ankle") else old(k)
    feet = {}
    for n in ("foot_R","foot_L"):
        ids = cfg.get("feet",{}).get(n)
        feet[n] = np.array([0.,1.,1.,max(max(runs_of(table[k],"front")) for k in ids)-pad if ids else cfg["frame"][1]])
    floor = {side:feet["foot_"+s][3] for s,side in SIDES.items()}
    v,error,unpack,seen,spread,unit,stray = joint_model(points,t,depth,trunk,floor)
    def read(v):
        q,s,d = unpack(v)
        return dict(zip(MAIN,q)),float(np.exp(s)),dict(zip(LIMBS,np.exp(d)))
    # Finer than half the detector grid nothing is known about a joint. The plan trims such a rest to the clothes.
    slack = max(pad,unit/2)
    # Bone lengths may change with the clothes. The measure for girth must not, or both would trade against each other.
    j,scale,ratios = read(v)
    girth = {n:1. for n in parts}
    make = lambda:pose(t,j,scale,girth,head,feet,waist)
    # Seen skin and tight clothes fix the girth of their part. Hidden parts take the usual value of those.
    evidence = {}
    def read_girth():
        for n,g in cfg.get("girth",{}).items():
            require(n in parts,n+": unknown part")
            off = cover(table,g["layers"],pad) if "layers" in g else 0
            for _ in range(3):
                rows = extent([make()[n]]); ratio = []
                for y,(l,r) in outline(table,[g["id"]],"front",g.get("y")).items():
                    if y in rows and np.isfinite([l,r]).all() and ("y" not in g or g["y"][0]<=y<=g["y"][1]):
                        ratio.append((r-l-2*off)/(rows[y][1]-rows[y][0]))
                require(len(ratio)>=3,f"{n}: {g['id']} shows no complete width beside the body")
                girth[n] *= float(np.median(ratio))
            evidence[n] = girth[n]
    read_girth()
    twin = lambda n:n[:-1]+dict(R="L",L="R")[n[-1]] if n[-2:] in ("_R","_L") else None
    # Neck and head follow their own convention in a drawing, so they say nothing about the limbs.
    body = [g for n,g in evidence.items() if n not in ("neck","head")]
    usual = float(np.exp(np.mean(np.log(body)))) if body else 1.
    for n in parts:
        if n not in evidence: girth[n] = evidence.get(twin(n),usual)
    first,slim = dict(girth),t["slim"]
    limits = {}
    for n,ids in cfg.get("inside",{}).items():
        require(n in parts and all(k in table for k in ids),n+": unknown part or clothes")
        limits[n] = tuple(bounds(table,ids))
    # One solution for joints, bone lengths, girth and clothes, instead of repairing one after the other.
    free = [n for n in limits if n not in evidence]
    low = np.log([first[n]*slim[n] for n in free])
    def place(q):
        j,_,ratios = read(q[:len(v)])
        girth.update({n:float(np.exp(g)) for n,g in zip(free,q[len(v):])})
        limbs = pose(t,j,scale,girth,head,feet,waist)
        return j,ratios,limbs
    def total(q):
        limbs = place(q)[2]
        p = {n:probe(limbs[n]) for n in limits}
        g = (q[len(v):]-np.log([first[n] for n in free]))/np.maximum(-np.log([slim[n] for n in free]),stray)
        return np.concatenate([error(q[:len(v)]),g,*[pressure(o,pad) for o,_ in overflow(p,limits,pad).values()]])
    for _ in range(2):
        q0 = np.r_[v,np.maximum(np.log([girth[n] for n in free]),low+1e-6)]
        q = least_squares(total,q0,bounds=(np.r_[np.full(len(v),-np.inf),low],np.full(len(q0),np.inf)),
                          x_scale=np.r_[np.full(3*len(MAIN),unit),np.full(1+len(LIMBS)+len(free),.1)],max_nfev=25).x
        v = q[:len(v)]
        j,ratios,_ = place(q)
        read_girth()
    def fit_foot(n):
        """Turn and size one foot inside its footwear. Its ankle stays where the leg ends."""
        lim = {n:limits[n]}
        # Turned further than this, a foot shows its side instead of its width.
        other = done.get(twin(n))
        like = np.log(feet[twin(n)][1:3]) if other else np.zeros(2)
        swing = float(np.arctan2(2*L[n]["w"].max(),np.linalg.norm(L[n]["b"]-L[n]["a"])))
        def miss(q):
            feet[n][:3] = q[0],np.exp(q[1]),np.exp(q[2])
            o = overflow({n:probe(make()[n])},lim,pad)[n][0]
            # Bones say nothing about the size of a foot, only its footwear and the other foot do.
            return np.r_[pressure(o,pad),q[0]/swing,(q[1:]-like)/(stray if other else 1.)]
        miss(least_squares(miss,np.r_[0.,like],x_scale=[.2,.1,.1],max_nfev=30).x)
    for n,ids in cfg.get("feet",{}).items():
        limits[n] = tuple(bounds(table,ids))
    done = {}
    shown = lambda n:all("side" in table[k].get("visible",{}) for k in cfg["feet"][n])
    # The foot whose length the side view shows comes first. The other one follows it.
    for n in sorted(cfg.get("feet",{}),key=lambda n:not shown(n)):
        fit_foot(n)
        done[n] = shown(n)
    limbs = make()
    limbs["cranium"] = cranium(limbs["head"],t,hs)
    extra = collars(limbs)
    rows = {n:extent([l]+(extra if n=="torso" else [])) for n,l in limbs.items()}
    for n in SIDES:
        k = "foot_"+n; rows[k] = {y:q for y,q in rows[k].items() if y<=feet[k][3]}
    left = {}
    for n,(o,y) in overflow({n:rings(limbs[n],2,caps=False) for n in limits},limits,pad).items():
        if o.max()>pad+slack: left[n] = (o.max(0),[int(y[k]) for k in o.argmax(0)])
    # The detector may mark the surface of a limb instead of its axis, so its radius is allowed on top.
    thick = {}
    for part in (f"{k}_{s}" for k in LIMBS for s in SIDES):
        for k in LIMBS[part[:-2]]: thick.setdefault(f"{k}_{SIDES[part[-1]]}",[]).append(float(np.median(limbs[part]["w"])))
    moved = np.array([np.linalg.norm(j[k][:2]-o) for k,o in zip(MAIN,seen)])
    moved = np.maximum(moved-[min(thick[k]) for k in MAIN],0)/spread
    bad = [f"{k} ({m:.1f})" for k,m in zip(MAIN,moved) if m>REACH]
    problems = []
    if bad: problems.append("joints disagree with one skeleton inside the clothes: "+", ".join(bad)+". Check the detected points")
    if left: problems.append("body leaves the clothes: "+"; ".join(
        f"{n} "+", ".join(f"{e} {o:.0f}px at y={y}" for e,o,y in zip(("left","right","back","front"),*w) if o>pad+slack)
        for n,w in left.items())+". Check joints, side alignment or clothing regions")
    try: check(rows,j,limbs,unit,extra) # The collar bones join the arms to the trunk.
    except ValueError as why: problems.append(str(why))
    log = {k:dict(detected=points[k],spreads=float(m),final=j[k].tolist()) for k,m in zip(MAIN,moved)}
    lengths = {k:[float(np.linalg.norm(np.subtract(*bone(j,f"{k}_{s}")))) for s in SIDES] for k in LIMBS}
    report = dict(origin="inferred",build=cfg["build"],pixels_per_unit=scale,length_ratios=ratios,bone_length=lengths,
                  detector_grid=unit,proportion_spread=stray,joints=log,waist=waist,
                  feet={n:dict(zip(("yaw","length","width","floor"),map(float,q))) for n,q in feet.items()},
                  girth={n:dict(start=first[n],final=girth[n],evidence=n in evidence,slimmest=slim[n]) for n in parts},
                  unresolved={n:dict(px=v[0].tolist(),y=v[1]) for n,v in left.items()})
    radius = float(np.median([limbs[f"{k}_{s}"]["w"].mean() for k in LIMBS for s in SIDES]))
    plain = lambda l:{k:np.round(v,3).tolist() for k,v in l.items()}
    shapes = {}
    for n in limbs:
        near = [b if a==n else a for a,b in CHAIN if n in (a,b)] if n!="cranium" else ["neck"]
        whole = lambda k:[plain(limbs[k])]+([plain(l) for l in extra] if k=="torso" else [])
        shapes[n] = dict(own=whole(n),near=[l for k in near for l in whole(k)],blend=MELT*radius)
        if n in feet: shapes[n]["floor"] = float(feet[n][3])
    return rows,shapes,report,problems

def probe(limb):
    """A light, fixed set of surface points for the solver."""
    a,size,e,u,v = axes(limb)
    s = np.linspace(limb["t"][0],limb["t"][-1],9)
    h = np.arange(12)*np.pi/6
    w,d,cu,cv = (np.interp(s,limb["t"],limb[k])[:,None] for k in ("w","d","cu","cv"))
    x,y = cu+w*np.cos(h),cv+d*np.sin(h)
    return (a+(s*size)[:,None,None]*e+x[...,None]*u+y[...,None]*v).reshape(-1,3)

def check(rows,j,limbs,unit,extra=[]):
    """Reject a body that is not one connected human before anything is generated."""
    for kind in LIMBS:
        x,y = (np.linalg.norm(np.subtract(*bone(j,f"{kind}_{s}"))) for s in SIDES)
        require(abs(x-y)<=2*unit,f"{kind}: left and right differ, {x:.0f} and {y:.0f} px")
    for a,b in CHAIN:
        touch = lambda one,other:any((field(l,rings(k,3))<0).any() for k in one for l in other)
        whole = lambda n:[limbs[n]]+(extra if n=="torso" else [])
        require(touch(whole(a),whole(b)),f"{a} and {b} do not touch")
    for n,r in rows.items():
        require(len(r)>=3 and list(r)==list(range(min(r),max(r)+1)) and np.isfinite(list(r.values())).all(),n+": broken section")

def run(path,out):
    from flow import evidence,save
    root = path.parent
    cfg = md.read(path)
    raw,proof = md.verified(root/cfg["measurements"])
    table = evidence(raw)
    points = landmarks.bind(cfg,root,proof,{})
    rows,shapes,report,problems = fit(cfg,table,points)
    marks = md.read(Path(proof["marks"]))
    side,back = marks["side"],marks.get("back",{}).get("origin")
    parts = {}
    for n,r in rows.items():
        view = lambda b,f:sorted((side["origin"]+side["facing"]*b,side["origin"]+side["facing"]*f))
        parts["body_"+n] = dict(side_axis=[side["origin"],side["facing"]],
            visible=dict(front=[[y,a,b] for y,(a,b,_,_) in r.items()],side=[[y,*view(b,f)] for y,(_,_,b,f) in r.items()]),bones=shapes[n])
    out.mkdir(parents=True)
    save(out/"skeleton.json",dict(report,problems=problems))
    preview(Path(proof["image"]),parts,report,marks,out/"body.png")
    require(not problems,"; ".join(problems)+f". See {out/'body.png'}")
    save(out/"parts.json",parts)
    md.record(out/"parts.json",Path(proof["marks"]),Path(proof["image"]))
    source = md.read(out/"parts.source.json")
    for f in (path,root/cfg["landmarks"],root/cfg["measurements"],ASSET): source["inputs"][str(f.resolve())] = md.digest(f)
    (out/"parts.source.json").write_text(json.dumps(source,indent=2),encoding="utf8")
    print(json.dumps(dict(bone_length=report["bone_length"],unresolved=report["unresolved"]),indent=1))

def preview(image,parts,report,marks,file):
    im = Image.open(image).convert("RGB")
    im = Image.blend(im,Image.new("RGB",im.size,"white"),.45)
    d = ImageDraw.Draw(im)
    colors = ["#d02020","#1060d0","#108040","#b06000","#8020a0"]
    for i,(n,p) in enumerate(parts.items()):
        if n=="body_cranium": continue
        for v in ("front","side"):
            q = p["visible"][v]
            edge = [(l,y) for y,l,r in q]+[(r,y) for y,l,r in q[::-1]]
            d.line(edge+edge[:1],fill=colors[i%5],width=2)
    s = marks["side"]
    for k,q in report["joints"].items():
        for (x,y),c in ((q["detected"][:2],"cyan"),(q["final"][:2],"red"),((s["origin"]+s["facing"]*q["final"][2],q["final"][1]),"red")):
            d.ellipse((x-4,y-4,x+4,y+4),fill=c,outline="black")
    im.save(file)
