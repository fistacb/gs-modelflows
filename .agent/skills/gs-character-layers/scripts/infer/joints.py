"""What the measurement says about the joints and the two sides of the body. The later stages read the result out of inferred/ and never the drawing."""
import numpy as np
from scipy import ndimage as nd

SIDES = ("right","left")
LIMBS = dict(arm=("shoulder","elbow","wrist"),leg=("hip","knee","ankle")) # The joints of the limbs that come in pairs, from the trunk outward.
TWIN = {f"{k}_{a}":f"{k}_{b}" for k in ("ear","eye",*(j for q in LIMBS.values() for j in q)) for a,b in (SIDES,SIDES[::-1])}|{"face0_0":"face0_4","face0_4":"face0_0"}


def told(found):
    """What placement.json says of the joints. found: what joints.json holds."""
    rows = (("joints",found["estimated"],"estimated: "+", ".join(found["estimated"])),("posture",found["lean"],{k:f"{q} px more than the pose model can tell apart" for k,q in found["lean"].items()}),("wrists",found["wrists"],{k:f"moved {q} px onto the line of the drawn hand" for k,q in found["wrists"].items()}))
    return {"posture":"upright: left and right differ by less than the pose model can tell apart",**{k:q for k,some,q in rows if some}}


def far(segs, q):
    """How far these places (x, y) are from the nearest of the lines (from, to)."""
    return np.min([np.linalg.norm(q-a-np.clip(((q-a)@(b-a))/max((b-a)@(b-a),1e-9),0,1)[:,None]*(b-a),axis=1) for a,b in segs],0)


def nearest(mask, chains):
    """The limb whose bones run nearest to most of these pixels."""
    y,x = np.nonzero(mask); keys = list(chains); return keys[int(np.bincount(np.argmin([far([s[2:] for s in chains[c]],np.c_[x,y]+.5) for c in keys],0),minlength=len(keys)).argmax())]


def bones(points):
    """{chain: [(from, to, start, end)]} in front of the figure, the right limb before the left one. The joints are those the pose model found."""
    p = {k:np.asarray(q[:2],float) for k,q in points.items()}; mid = lambda k: (p[k+"_right"]+p[k+"_left"])/2; waist = (mid("shoulder")+mid("hip"))/2
    return dict(head=[("neck","skull",mid("ear"),mid("eye"))],torso=[("neck","waist",mid("shoulder"),waist),("waist","hip",waist,mid("hip"))],
                **{c:[(a,b,p[f"{a}_{s}"],p[f"{b}_{s}"]) for s in SIDES for a,b in zip(q,q[1:])] for c,q in LIMBS.items()})


def nearer(limbs, q):
    """Whether these places lie nearer to the left limb than to the right one. limbs: ((from, to), ...) of the right one, and of the left one."""
    right,left = (far(segs,q) for segs in limbs); return left<right


def left_of(shape, points, origin, turn):
    """{chain: which pixels lie nearer to the left limb than to the right one}, for one view. turn: -1 for the back, where the sides are swapped."""
    ears = [np.asarray(points["ear_"+s][:2],float) for s in SIDES]; yy,xx = np.indices(shape); q = np.stack([(xx.ravel()+.5-origin)*turn,yy.ravel()+.5],1); chain = bones(points)
    pairs = dict(head=[[(e,e)] for e in ears],**{c:([s[2:] for s in chain[c][:2]],[s[2:] for s in chain[c][2:]]) for c in LIMBS}); return {c:nearer(p,q).reshape(shape) for c,p in pairs.items()}


def complete(points, front, names, middle, build):
    """The joints the pose model did not find, estimated: from the twin on the other side, or else from the usual proportions of
    a body, brought to the size of this figure by the joints that were found, the chin and the floor. Returns their names."""
    from common.anatomy import MAIN,template
    t = template(build); half,skull = t["head_width"]/2,t["joints"]["skull"][1]; face = np.nonzero(np.isin(front,[i+1 for i,n in enumerate(names) if n=="face"]))[0]+1.; floor = np.flatnonzero(front.any(1))[-1]+1.
    usual = {**{k:t["joints"][k][:2] for k in MAIN},"ear_right":(-half,skull),"ear_left":(half,skull),"eye_right":(-half/2,skull),"eye_left":(half/2,skull),"face0_0":(-half,skull),"face0_4":(half,skull),"face0_2":(0.,t["chin"][1])}
    found = {k:points[k] for k in usual if k in points and np.isfinite(points[k]).all() and points[k][2]>0}; trust = min([found[k][2] for k in MAIN if k in found],default=1.)/2
    known = [(usual[k][1],found[k][1]) for k in MAIN if k in found]+[(t["chin"][1],y) for y in [*face,][-1:]]+[(max(max(l["a"][1],l["b"][1]) for n,l in t["limbs"].items() if n.startswith("foot")),floor)]; size,shift = np.polyfit(*np.array(known,float).T,1)
    points.update({k:[float(middle+size*x),float(size*y+shift),trust] for k,(x,y) in usual.items()}|{"face0_2":[float(middle),float([size*t["chin"][1]+shift,*face][-1]),trust]}|{TWIN[k]:[2*middle-q[0],q[1],trust] for k,q in found.items() if k in TWIN}|found)
    return [k for k in usual if k not in found]


def raster(points):
    """The pose model answers on a coarse raster. This is its spacing in pixels, from its own answers alone."""
    from common.anatomy import MAIN
    v = np.array([points[k][:2] for k in MAIN if k in points]); return float(min((q for i in (0,1) for q in np.diff(np.unique(np.round(v[:,i],3))) if q>.5),default=1.))


def upright(points, unit):
    """Joints of both sides, brought to the posture that the pose model really saw. x runs from the middle of the figure.
    How far a pair leans or shifts counts only by what goes beyond one step of the raster. The rest is the error of the model:
    a figure drawn upright gets an upright skeleton, and one that raises an arm or shifts its hip keeps doing so. points is changed."""
    beyond = lambda q: float(np.sign(q)*max(abs(q)-unit,0.)); lean = {}
    for k in (k for q in LIMBS.values() for k in q):
        r,l = k+"_right",k+"_left"; a,b = points[r],points[l]; half,mid = (b[0]-a[0])/2,beyond((a[0]+b[0])/2); y,tilt = (a[1]+b[1])/2,beyond((b[1]-a[1])/2); sure = (a[2]+b[2])/2
        points[r],points[l] = [mid-half,y-tilt,sure],[mid+half,y+tilt,sure]; lean[k] = [round(mid,1),round(tilt,1)]
    return {k:q for k,q in lean.items() if any(q)}


def drawn_wrists(owner, names, kind, points, origin):
    """The pose model only guesses where the wrist is under a cuff. The drawn hand tells it: the wrist lies on the line that runs
    from the border between hand and sleeve through the middle of the hand. points is changed. Returns how far each one was moved."""
    moved = {}; chains = {c:[(*s[:2],*(q+[origin,0] for q in s[2:])) for s in segs] for c,segs in bones(points).items()}; left = left_of(owner.shape,points,origin,1)["arm"]
    hand = np.isin(owner,[i+1 for i,n in enumerate(names) if kind[n]=="hand"]); arm = np.isin(owner,[i+1 for i,n in enumerate(names) if kind[n]!="hand" and nearest(owner==i+1,chains)=="arm"])
    at = lambda m: np.array([np.nonzero(m)[1].mean()+.5-origin,np.nonzero(m)[0].mean()+.5])
    for key,here in (("wrist_right",~left),("wrist_left",left)):
        if not (hand&here).any() or not (arm&here).any(): continue # Without a drawn hand and the sleeve that it comes out of, the answer of the pose model stays.
        lab,_ = nd.label(hand&here,np.ones((3,3))); own = lab==1+np.bincount(lab.ravel())[1:].argmax(); d = nd.distance_transform_edt(~(arm&here))
        a,b = at(own&(d<d[own].min()+.5)),at(own); way = (b-a)/np.linalg.norm(b-a); w = np.asarray(points[key][:2],float); new = a+((w-a)@way)*way; moved[key] = round(float(np.linalg.norm(new-w)),1); points[key] = [*new.tolist(),*points[key][2:]]
    return moved


def slide(a, b):
    """How far picture b has to move to the right to cover a best, and how well it then does."""
    w = b.shape[1]; k = int(np.argmax(np.correlate(a.sum(0).astype(float),b.sum(0).astype(float),"full")))-(w-1); wide = np.pad(b,((0,0),(a.shape[1]+w,a.shape[1]+w))); best = []
    for s in range(k-15,k+16): # The best shift by columns first, then exactly by pixels.
        q = wide[:,a.shape[1]+w-s:][:,:a.shape[1]]; best.append((float((q&a).sum()/(q|a).sum()),s))
    m,s = max(best); return s,m


def origins(silhouette):
    """Where the views have the same place. The middle of the front is where it covers its own mirror image best.
    The back is slid over the mirrored front."""
    f = silhouette["front"]; s,m = slide(f,f[:,::-1]); o = (f.shape[1]+s)/2; out = dict(front=dict(origin=float(o),match=m))
    if "back" in silhouette: b = silhouette["back"]; s,m = slide(f,b[:,::-1]); out["back"] = dict(origin=float(b.shape[1]+s-o),match=m) # Column x of the back is column w-x+s of the front.
    if "side" in silhouette: out["side"] = dict(origin=float(np.median(np.nonzero(silhouette["side"])[1])))
    return out
