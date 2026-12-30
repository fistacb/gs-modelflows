"""What the measurement says about the joints and the two sides of the body. The placement reads the result out of measured/ and never the drawing."""
import numpy as np
from scipy import ndimage as nd


def nearest(mask, chains):
    """The limb whose bones run nearest to most of these pixels."""
    y,x = np.nonzero(mask); q = np.c_[x,y]+.5; far = {}
    for c,segs in chains.items():
        for s in segs:
            d = s[3]-s[2]; t = np.clip(((q-s[2])@d)/max(d@d,1e-9),0,1); e = np.linalg.norm(q-s[2]-t[:,None]*d,axis=1); far[c] = np.minimum(far.get(c,np.inf),e)
    keys = list(far); return keys[int(np.bincount(np.argmin([far[c] for c in keys],0),minlength=len(keys)).argmax())]


def left_of(shape, points, origin, turn):
    """{chain: which pixels lie nearer to the left limb than to the right one}, for one view. turn: -1 for the back, where the sides are swapped."""
    chain = bones(points); ears = [np.asarray(points["ear_"+s][:2],float) for s in ("right","left")]; yy,xx = np.indices(shape); q = np.stack([(xx.ravel()+.5-origin)*turn,yy.ravel()+.5],1)
    pairs = dict(head=[[(e,e)] for e in ears],**{k:([s[2:] for s in chain[k][:2]],[s[2:] for s in chain[k][2:]]) for k in ("arm","leg")})
    return {k:nearer(p,q).reshape(shape) for k,p in pairs.items()}


def nearer(limbs, q):
    """Whether these places lie nearer to the left limb than to the right one. limbs: ((from, to), ...) of the right one, and of the left one."""
    far = []
    for segs in limbs:
        d = [np.linalg.norm(q-a-np.clip(((q-a)@(b-a))/max((b-a)@(b-a),1e-9),0,1)[:,None]*(b-a),axis=1) for a,b in segs]; far.append(np.min(d,0))
    return far[1]<far[0]


def bones(points):
    """{chain: [(from, to, start, end)]} in front of the figure. The joints are those the pose model found."""
    p = {k:np.asarray(q[:2],float) for k,q in points.items()}; mid = lambda k: (p[k+"_right"]+p[k+"_left"])/2
    out = dict(head=[("neck","skull",mid("ear"),mid("eye"))],torso=[("neck","waist",mid("shoulder"),(mid("shoulder")+mid("hip"))/2),("waist","hip",(mid("shoulder")+mid("hip"))/2,mid("hip"))],arm=[],leg=[])
    for s in ("right","left"):
        out["arm"] += [("shoulder","elbow",p["shoulder_"+s],p["elbow_"+s]),("elbow","wrist",p["elbow_"+s],p["wrist_"+s])]
        out["leg"] += [("hip","knee",p["hip_"+s],p["knee_"+s]),("knee","ankle",p["knee_"+s],p["ankle_"+s])]
    return out


def complete(points, front, names, middle, build):
    """The joints the pose model did not find, estimated: from the twin on the other side, or else from the usual proportions of
    a body, brought to the size of this figure by the joints that were found, the chin and the floor. Returns their names."""
    from skeleton import MAIN,template
    t = template(build); tj = t["joints"]; good = lambda k: k in points and np.isfinite(points[k]).all() and points[k][2]>0; found = [k for k in MAIN if good(k)]; made = []
    twin_ = lambda k: k.replace("_right","_left") if k.endswith("_right") else k.replace("_left","_right"); trust = min([points[k][2] for k in found],default=1.)/2
    face = np.argwhere(front==names.index("face")+1) if "face" in names else []; rows = np.flatnonzero(front.any(1))
    y = [(tj[k][1],points[k][1]) for k in found]+([(t["chin"][1],float(face[:,0].max()+1))] if len(face) else [])+[(max(max(l["a"][1],l["b"][1]) for n,l in t["limbs"].items() if n.startswith("foot")),float(rows[-1]+1))]
    y = np.array(y); size,shift = np.polyfit(y[:,0],y[:,1],1) if len(y)>1 and np.ptp(y[:,0]) else (len(rows)/np.ptp([q[1] for l in t["limbs"].values() for q in (l["a"],l["b"])]),0.)
    if len(y)==1: shift = y[0,1]-size*y[0,0]
    at = lambda x,h: [float(middle+size*x),float(size*h+shift),trust]
    for k in MAIN:
        if k in found: continue
        points[k] = [2*middle-points[twin_(k)][0],points[twin_(k)][1],trust] if twin_(k) in found else at(tj[k][0],tj[k][1]); made.append(k)
    half,skull = t["head_width"]/2,tj["skull"][1]; chin = float(face[:,0].max()+1) if len(face) else size*t["chin"][1]+shift
    for k,x,h in (("ear_right",-half,skull),("ear_left",half,skull),("eye_right",-half/2,skull),("eye_left",half/2,skull),("face0_0",-half,skull),("face0_4",half,skull),("face0_2",0.,None)):
        if good(k): continue
        points[k] = [2*middle-points[twin_(k)][0],points[twin_(k)][1],trust] if h is not None and twin_(k)!=k and good(twin_(k)) else at(x,h) if h is not None else [float(middle),chin,trust]; made.append(k)
    return made


def raster(points):
    """The pose model answers on a coarse raster. This is its spacing in pixels, from its own answers alone."""
    from skeleton import MAIN
    v = np.array([points[k][:2] for k in MAIN if k in points]); d = np.concatenate([np.diff(np.unique(np.round(v[:,i],3))) for i in (0,1)]) if len(v)>1 else np.zeros(0); d = d[d>.5]; return float(d.min()) if len(d) else 1.


def upright(points, unit):
    """Joints of both sides, brought to the posture that the pose model really saw. x runs from the middle of the figure.
    How far a pair leans or shifts counts only by what goes beyond one step of the raster. The rest is the error of the model:
    a figure drawn upright gets an upright skeleton, and one that raises an arm or shifts its hip keeps doing so. points is changed."""
    from skeleton import MAIN
    beyond = lambda q: float(np.sign(q)*max(abs(q)-unit,0.)); lean = {}
    for r in MAIN:
        if not r.endswith("_right"): continue
        l = r.replace("_right","_left"); a,b = points[r],points[l]; half,mid = (b[0]-a[0])/2,beyond((a[0]+b[0])/2); y,tilt = (a[1]+b[1])/2,beyond((b[1]-a[1])/2); sure = (a[2]+b[2])/2
        points[r],points[l] = [mid-half,y-tilt,sure],[mid+half,y+tilt,sure]
        if mid or tilt: lean[r[:-6]] = [round(mid,1),round(tilt,1)]
    return lean


def drawn_wrists(owner, names, kind, points, origin):
    """The pose model only guesses where the wrist is under a cuff. The drawn hand tells it: the wrist lies on the line that runs
    from the border between hand and sleeve through the middle of the hand. points is changed. Returns how far each one was moved."""
    moved = {}; chains = {c:[(*s[:2],*(np.asarray(q)+[origin,0] for q in s[2:])) for s in segs] for c,segs in bones(points).items()}; left = left_of(owner.shape,points,origin,1)["arm"]
    hand = np.isin(owner,[i+1 for i,n in enumerate(names) if kind[n]=="hand"]); arm = np.isin(owner,[i+1 for i,n in enumerate(names) if kind[n]!="hand" and (owner==i+1).any() and nearest(owner==i+1,chains)=="arm"])
    for s,side in (("_R","_right"),("_L","_left")):
        key = "wrist"+side; here = left if s=="_L" else ~left
        if key not in points or not (hand&here).any(): continue
        lab,_ = nd.label(hand&here,np.ones((3,3))); own = lab==1+np.bincount(lab.ravel())[1:].argmax(); edge_ = own&nd.binary_dilation(arm&here,np.ones((3,3)))
        if not edge_.any(): continue
        at = lambda m: np.array([np.nonzero(m)[1].mean()+.5-origin,np.nonzero(m)[0].mean()+.5]); a,b = at(edge_),at(own); way = b-a
        if not np.linalg.norm(way)>0: continue
        way = way/np.linalg.norm(way); w = np.asarray(points[key][:2],float); new = a+((w-a)@way)*way; moved[key] = round(float(np.linalg.norm(new-w)),1); points[key] = [*new.tolist(),*points[key][2:]]
    return moved


def slide(a, b):
    """How far picture b has to move to the right to cover a best, and how well it then does."""
    F,B = a.sum(0).astype(float),b.sum(0).astype(float); w = b.shape[1]
    # The best shift by columns first, then exactly by pixels.
    k = int(np.argmax(np.correlate(F,B,"full")))-(w-1); best = (-1,0)
    for s in range(k-15,k+16):
        q = np.zeros(a.shape,bool); l,r = max(0,s),min(a.shape[1],s+w)
        if r>l: q[:,l:r] = b[:,l-s:r-s]
        best = max(best,((q&a).sum()/(q|a).sum(),s))
    return best[1],float(best[0])


def origins(silhouette):
    """Where the views have the same place. The middle of the front is where it covers its own mirror image best.
    The back is slid over the mirrored front."""
    f = silhouette["front"]; s,m = slide(f,f[:,::-1])
    o = (f.shape[1]+s)/2; out = dict(front=dict(origin=float(o),match=m))
    if "back" in silhouette:
        b = silhouette["back"]; s,m = slide(f,b[:,::-1])
        # Column x of the back is column w-x+s of the front.
        out["back"] = dict(origin=float(b.shape[1]+s-o),match=m)
    if "side" in silhouette: out["side"] = dict(origin=float(np.median(np.nonzero(silhouette["side"])[1])))
    return out
