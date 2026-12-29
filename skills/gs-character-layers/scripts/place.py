"""Logical placement: from owned pixels and joints to parts with a side, an axis, inner parts and a body.

Nothing is read from the drawing here that the measurement did not already decide, and nothing is built.
"""
import numpy as np
from scipy import ndimage as nd
import label

SIDES = ("R","L")


def split(owner, names, table, views, origins, facing, far=None):
    """Arms and legs become a right and a left part. The side view shows the near one, and far marks pixels of the other."""
    out = [n+"_"+s if table[n].get("limb") else n for n in names for s in (SIDES if table[n].get("limb") else ("",))]
    new = {}
    for v,o in owner.items():
        q = np.zeros_like(o); new[v] = q
        for i,n in enumerate(names):
            m = o==i+1
            if not table[n].get("limb"): q[m] = out.index(n)+1; continue
            if v=="side":
                near,other = ("_L","_R") if facing<0 else ("_R","_L")
                q[m] = out.index(n+near)+1
                if far is not None: q[m&far] = out.index(n+other)+1
                continue
            lab,k = nd.label(m)
            for j in range(1,k+1):
                c = lab==j; yy,xx = np.nonzero(c); x = (xx+.5-origins[v])*(-1 if v=="back" else 1); right = x<0
                # Trousers are one piece at the hip. Such a piece is divided in the middle, any other belongs to one side.
                if .25<right.mean()<.75: q[yy,xx] = np.where(right,out.index(n+"_R"),out.index(n+"_L"))+1
                else: q[c] = out.index(n+("_R" if x.mean()<0 else "_L"))+1
    return new,out


def base(n): return n[:-2] if n[-2:] in ("_R","_L") else n


# Which chain of the body is drawn over which, where none covers the other: arms hang in front of the trunk.
RANK = dict(leg=0,torso=1,arm=2,head=3,prop=4)


def hiding(names, roles):
    """hides[a,b]: part a is drawn over part b. A part that goes around another hides it if it lies further out."""
    r = [roles[base(n)] for n in names]
    # A small thing sits on what it was looked for around, whichever chain of the body that hangs on.
    lies = lambda q: {q["on"],*(roles[k]["on"] for k in q.get("near",[]) if k in roles and q["shape"]=="ornament")}
    def over(a, b):
        if b["on"] in a["covers"] or a["on"] in b["covers"] or lies(a)&lies(b): return a["layer"]>b["layer"]
        return RANK[a["on"]]>RANK[b["on"]]
    return np.array([[over(a,b) for b in r] for a in r])


def inside(name, names, roles):
    """Parts that this one goes around."""
    r = roles[base(name)]; s = name[-2:] if name[-2:] in ("_R","_L") else ""
    return [n for n in names if n!=name and roles[base(n)]["on"] in r["covers"] and roles[base(n)]["layer"]<r["layer"]
            and (not s or n[-2:] not in ("_R","_L") or n.endswith(s))]


def table_of(owner, names, roles, axes):
    """Visible runs per row, and at which rows an edge is hidden by a part further out."""
    hides = np.vstack([np.zeros((1,len(names)),bool),hiding(names,roles)])
    out = {}
    for i,n in enumerate(names):
        d = dict(side_axis=[axes["side"]["origin"],axes["side"]["facing"]] if "side" in axes else None,visible={},hidden={})
        if "back" in axes: d["back_axis"] = axes["back"]["origin"]
        for v,o in owner.items():
            m = o==i+1
            # What the near arm or leg leaves of the far one says nothing about its size.
            if not m.any() or v=="side" and n.endswith("_R" if axes[v]["facing"]<0 else "_L") and n[:-2]+("_L" if n.endswith("_R") else "_R") in names: continue
            runs,hid = [],dict(left=[],right=[])
            for y in np.flatnonzero(m.any(1)):
                e = np.flatnonzero(np.diff(np.r_[0,m[y].astype(int),0])).reshape(-1,2)
                runs += [[int(y),int(a),int(b)] for a,b in e]
                for side,x in (("left",e[0,0]-1),("right",e[-1,1])):
                    if 0<=x<o.shape[1] and hides[o[y,x],i]: hid[side].append(int(y))
            # The body is described from the middle of the front view on.
            if v=="front": runs = [[y,a-axes[v]["origin"],b-axes[v]["origin"]] for y,a,b in runs]
            d["visible"][v] = runs
            d["hidden"][v] = [dict(side=s,y=[int(q[0]),int(q[-1])]) for s,ys in hid.items() if ys
                              for q in np.split(np.array(ys),np.flatnonzero(np.diff(ys)>1)+1)]
        out[n] = d
    return out


def girdle(names, roles):
    """The part that holds the waist: the innermost band on the trunk."""
    q = [n for n in names if roles[base(n)]["shape"]=="band" and roles[base(n)]["on"]=="torso"]
    return min(q,key=lambda n:roles[base(n)]["layer"]) if q else None


def body_config(owner, names, roles, table, points, frame, step, build):
    """Which measured part tells what about the hidden body. Follows from the chains the parts belong to."""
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
        shoe = [n for n in names if roles[base(n)]["shape"]=="shoe" and n.endswith("_"+s) and shown(n,"front")]
        if shoe: cfg["feet"]["foot_"+s] = shoe
        # Tights lie on the skin. They tell how thick the shin is, where both edges show. Trousers do not.
        tight = [n for n in names if roles[base(n)]["shape"]=="limb" and roles[base(n)]["on"]=="leg" and set(roles[base(n)]["words"])<=set(roles[base(n)].get("tight",[])) and n.endswith("_"+s) and shown(n,"front")]
        if tight:
            n = min(tight,key=lambda n:roles[base(n)]["layer"]); ys = [r[0] for r in table[n]["visible"]["front"]]
            knee,ankle = points["knee_"+dict(R="right",L="left")[s]][1],points["ankle_"+dict(R="right",L="left")[s]][1]
            y = [max(min(ys),knee),min(max(ys),ankle)]
            if y[1]-y[0]>3: cfg["girth"]["shin_"+s] = dict(id=n,layers=[n],y=[float(q) for q in y])
        for joint,chain in (("wrist","arm"),("knee","leg")):
            at = points[joint+"_"+dict(R="right",L="left")[s]][1]; best = None
            for n in names:
                if roles[base(n)]["on"]!=chain or not shown(n,"side"): continue
                ys = np.array([r[0] for r in table[n]["visible"]["side"]]); far = max(ys.min()-at,at-ys.max(),0)
                if best is None or (far,ys.max()-ys.min())<best[:2]: best = far,ys.max()-ys.min(),n
            # Both arms and both legs hang alike in a design drawing, and the side view shows only the near one.
            if best: cfg["depth"][joint+"_"+dict(R="right",L="left")[s]] = best[2]
    if shown("neck","front"): cfg["girth"]["neck"] = dict(id="neck")
    # A width counts only where both of its edges are seen.
    from skeleton import outline
    whole = lambda g: sum(np.isfinite(e).all() and ("y" not in g or g["y"][0]<=y<=g["y"][1]) for y,e in outline(table,[g["id"]],"front",g.get("y")).items())
    cfg["girth"] = {k:g for k,g in cfg["girth"].items() if whole(g)>=3}
    g = girdle(names,roles)
    if g and shown(g,"front"):
        y = np.array([r[0] for r in table[g]["visible"]["front"]]); y = [int(np.quantile(y,.1)),int(np.quantile(y,.9))]
        host = [n for n in names if "torso" in roles[base(n)]["covers"] and roles[base(n)]["layer"]<=roles[base(g)]["layer"] and shown(n,"front")]
        cfg["waist"] = dict(id=g,y=y,layers=host,side=side_of_waist(table,g,y,host))
        if cfg["waist"]["side"] is None: del cfg["waist"]
    return cfg


def side_of_waist(table, g, y, host):
    """Where the side view tells the depth at the waist: both edges, closest to it, or the front edge of the band."""
    from flow import intervals,depth_edges
    best = None
    for n in host:
        if "side" not in table[n]["visible"]: continue
        rows = sorted(intervals(table[n],"side"))
        both = [h for h in rows if all(depth_edges(table[n],h))]
        for q in np.split(np.array(both),np.flatnonzero(np.diff(both)>1)+1) if both else []:
            if len(q)<3: continue
            q = q[np.argsort(abs(q-np.mean(y)))][:max(3,(y[1]-y[0])//2)]; far = abs(q-np.mean(y)).min()
            if best is None or far<best[0]: best = far,n,[int(q.min()),int(q.max())]
    # Further below than the band is high the skirt has already opened.
    if best and best[0]<=3*(y[1]-y[0]): return dict(id=best[1],y=best[2])
    rows = [h for h in sorted(intervals(table[g],"side")) if depth_edges(table[g],h)[1]] if "side" in table[g]["visible"] else []
    return dict(id=g,y=[int(rows[0]),int(rows[-1])],edge="front") if len(rows)>=3 else None


def fit_body(owner, names, roles, points, axes, frame, step, build):
    import skeleton
    table = table_of(owner,names,roles,axes)
    cfg = body_config(owner,names,roles,table,points,frame,step,build)
    rows,shapes,report,problems = skeleton.fit(cfg,table,points)
    drawn_neck(shapes,table)
    return cfg,shapes,report,problems


def drawn_neck(shapes, table):
    """A bare neck needs no guess: where both of its edges show, its place and thickness are those of the drawing."""
    from skeleton import outline
    if "neck" not in table: return
    limb = shapes["neck"]["own"][0]; a,b = np.asarray(limb["a"],float),np.asarray(limb["b"],float); t = np.asarray(limb["t"],float); y = a[1]+t*(b[1]-a[1])
    for view,axis,c,w in (("front",0,"cu","w"),("side",2,"cv","d")):
        if view not in table["neck"]["visible"]: continue
        e = {k:q for k,q in outline(table,["neck"],view).items() if np.isfinite(q).all()}
        if len(e)<3: continue
        k = np.array(sorted(e)); q = np.array([e[i] for i in k],float); mid,half = q.mean(1),np.ptp(q,axis=1)/2
        if (half<=0).any(): continue
        bone = a[axis]+(y-a[1])/(b[1]-a[1])*(b[axis]-a[axis])
        limb[c] = (np.interp(y,k,nd.gaussian_filter1d(mid,2,mode="nearest"))-bone).round(3).tolist(); limb[w] = np.interp(y,k,nd.gaussian_filter1d(half,2,mode="nearest")).round(3).tolist()
    for s in shapes.values():
        # The neighbours melt into the neck as it is now.
        s["near"] = [limb if l["a"]==limb["a"] and l["b"]==limb["b"] else l for l in s["near"]]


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


def level_arm(owner, image, alien, names, roles, near):
    """An arm held away from the body is shorter in the front view than the same arm at the side. The rows of the near arm
    in the side view are moved to the rows of the front view, part by part. What it uncovers goes to the part beside it."""
    o,f = owner["side"],owner["front"]; s = "_L" if near<0 else "_R"
    arm = sorted([n for n in names if roles[base(n)]["on"]=="arm" and n.endswith(s) and (o==names.index(n)+1).any() and (f==names.index(n)+1).any()],
                 key=lambda n:np.nonzero(f==names.index(n)+1)[0].mean())
    if not arm: return o,image,alien
    row = lambda q,n: np.nonzero(q==names.index(n)+1)[0]
    def knots(q):
        out = [float(row(q,arm[0]).min())]
        for a,b in zip(arm,arm[1:]):
            m = nd.binary_dilation(q==names.index(a)+1,iterations=3)&nd.binary_dilation(q==names.index(b)+1,iterations=3)
            out.append(float(np.nonzero(m)[0].mean()) if m.any() else (row(q,a).max()+row(q,b).min())/2)
        return np.array(out+[float(row(q,arm[-1]).max()+1)])
    a,b = knots(f),knots(o); a[0] = b[0] = min(a[0],b[0])
    if (np.diff(a)<=0).any() or (np.diff(b)<=0).any(): return o,image,alien
    m = np.isin(o,[names.index(n)+1 for n in arm]); y,x = np.indices(o.shape)
    src = np.clip(np.where(y+.5<a[-1],np.interp(y+.5,a,b),y+.5-a[-1]+b[-1])-.5,0,len(o)-1); i = np.rint(src).astype(int); there = m[i,x]&(y>=a[0])
    _,(j,k) = nd.distance_transform_edt(m,return_indices=True)
    out,pic,odd = np.where(m,o[j,k],o),image.astype(float).copy(),alien|m; pic[m] = pic[j,k][m]
    moved = np.stack([nd.map_coordinates(image[...,c].astype(float),[src,x],order=1) for c in range(3)],-1)
    out[there] = o[i,x][there]; pic[there] = moved[there]; odd[there] = alien[i,x][there]
    return out,pic.astype(image.dtype),odd
