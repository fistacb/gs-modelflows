"""Resolve measured sections, semantic attachments and outfit order before sampling."""
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def record(path, marks, image):
    evidence = dict(data=digest(path),image=str(image.resolve()),marks=str(marks.resolve()), inputs={str(p.resolve()):digest(p) for p in (marks,image)})
    path.with_suffix(".source.json").write_text(json.dumps(evidence,indent=2),encoding="utf8")


def verified(path):
    proof = path.with_suffix(".source.json")
    if not proof.exists():
        raise ValueError(f"{path}: remeasure with measure_parts.py or measure_locks.py")
    evidence = read(proof)
    if any(evidence[k] not in evidence["inputs"] for k in ("image","marks") if k in evidence):
        raise ValueError("Unverified input. Remeasure")
    if digest(path)!=evidence["data"] or any(digest(Path(p))!=h for p,h in evidence["inputs"].items()):
        raise ValueError(f"{path}: drawing, marks or measurements changed. Remeasure")
    return read(path),evidence


def explanation(spec):
    reason = spec.get("reason","").strip()
    if not reason:
        raise ValueError(f"{spec['id']}: explain missing measurement")
    return reason


def rows_for(spec, data, audit):
    name = spec["id"]
    rows = np.asarray(data.get("rows",[]),float)
    if rows.size==0 and "hidden_rows" in spec:
        audit["hidden"] = explanation(spec)
        rows = np.asarray(spec["hidden_rows"],float)
    elif "hidden_rows" in spec:
        raise ValueError(f"{name}: hidden_rows cannot replace measured edges")
    if rows.ndim!=2 or len(rows)<3 or rows.shape[1] not in (3,5):
        raise ValueError(f"{name}: need at least three measured sections")
    if rows.shape[1]==3:
        audit["depth"] = explanation(spec)
        ratio = spec.get("depth_ratio",0)
        if not ratio>0:
            raise ValueError(f"{name}: missing side. Measure or give depth_ratio and reason")
        half = (rows[:,2]-rows[:,1])*ratio/2
        center = spec.get("depth_center",0)
        rows = np.column_stack((rows,center-half,center+half))
    elif "depth_ratio" in spec or "depth_center" in spec:
        raise ValueError(f"{name}: depth already measured")
    if (not np.isfinite(rows).all() or np.any(np.diff(rows[:,0])<=0)
            or np.any(rows[:,2]<rows[:,1]) or np.any(rows[:,4]<rows[:,3])):
        raise ValueError(f"{name}: invalid measured sections")
    return rows.tolist()


def profile(part):
    from shared.geometry import Profile
    return Profile(dict(part,sections=[[y,(l+r)/2,(r-l)/2,f,b] for y,l,r,b,f in part["rows"]]))


def panel_runs(data, side, log):
    """Merge only observed intervals. Back evidence stays inside the front silhouette."""
    runs = data.get("visible",{}).get("front",[])
    if side!="back" or "back_axis" not in data or not runs:
        return runs
    by_y = {}
    for y,l,r in runs:
        by_y.setdefault(y,[]).append((l,r))
    axis = data["back_axis"]
    limits = {y:(min(l for l,r in spans),max(r for l,r in spans)) for y,spans in by_y.items()}
    for y,l,r in data["visible"].get("back",[]):
        if y not in limits:
            continue
        left,right = limits[y]
        a,b = max(left,round(axis-r)),min(right,round(axis-l))
        if a<b:
            by_y[y].append((a,b))
    merged = []
    for y,spans in sorted(by_y.items()):
        for l,r in sorted(spans):
            if merged and merged[-1][0]==y and l<=merged[-1][2]:
                merged[-1][2] = max(merged[-1][2],r)
            else:
                merged.append([y,l,r])
    log["back_pixels"] = sum(r-l for y,l,r in merged)-sum(r-l for y,l,r in runs)
    return merged


def place_panel(p, data, below, step, gap, log):
    """Drape disconnected visible strips over the chosen side, without closing gaps."""
    side = p.get("side")
    if side not in ("front","back") or not below:
        raise ValueError(f"{p['id']}: specify panel side and supporting parts")
    runs = panel_runs(data,side,log)
    if not runs:
        raise ValueError(f"{p['id']}: remeasure visible spans")
    sign = 1 if side=="front" else -1
    t = p.setdefault("thickness",step)
    if not np.isfinite([gap,t]).all() or gap<0 or t<=0:
        raise ValueError("Invalid panel thickness or gap")
    # Match exactly the same samples that will be drawn. No points between runs.
    count = np.maximum(1,np.ceil(np.diff(np.asarray(runs)[:,1:],axis=1).ravel()/min(1.,step)).astype(int))
    y,l,r = np.repeat(runs,count,axis=0).T
    x = l+(np.arange(len(l))-np.repeat(np.cumsum(count)-count,count)+.5)*(r-l)/np.repeat(count,count)
    z = np.full(len(x),-np.inf)
    supported = np.zeros(len(x),bool)
    for inner in below:
        if inner.get("rotate"):
            raise ValueError("Panel supports must be aligned")
        if inner.get("kind")=="panel":
            from scipy.spatial import cKDTree
            points = np.asarray(inner["samples"])
            dist,idx = cKDTree(points[:,:2]).query(np.c_[x,y])
            hit = dist<=1
            reach = sign*points[idx,2]+(inner["thickness"] if side!=inner["side"] else 0)
        else:
            host = profile(inner)
            cx,half,_,_ = host.fn(np.clip(y,host.lo,host.hi)).T
            hit = (y>=host.lo)&(y<=host.hi)&(abs(x-cx)<=half)
            reach = host.reach(side,x,y)
        supported |= hit
        z[hit] = np.maximum(z[hit],reach[hit]+gap+t)
    # Side view supplies the depth of free-hanging cloth, not a body diameter.
    edge,near = {},{}
    for h,a,b in data["visible"].get("side",[]):
        origin,facing = data["side_axis"]
        edge[h] = max(edge.get(h,-np.inf),sign*facing*(a-origin),sign*facing*(b-origin))
        near[h] = min(near.get(h,np.inf),sign*facing*(a-origin),sign*facing*(b-origin))
    if edge:
        heights = sorted(edge)
        far = np.interp(y,heights,[edge[h] for h in heights])
        rim = np.interp(y,heights,[near[h] for h in heights])
        # Bend toward the edges of each separate strip. Never connect two petals.
        u = (2*x-l-r)/(r-l)
        guide = far-np.minimum(far-rim,(r-l)/2)*(1-np.sqrt(np.maximum(0,1-u*u)))
    elif supported.any():
        heights = np.unique(y[supported])
        guide = np.interp(y,heights,[np.median(z[(y==h)&supported]) for h in heights])
    else:
        raise ValueError(f"{p['id']}: missing side measurement and no support")
    log.update(side=side,under=[q["id"] for q in below],gap=gap,
               supported=int(supported.sum()),free=int((~supported).sum()),
               shifted=int((z>guide).sum()),depth_source="side" if edge else "support")
    p["samples"] = np.c_[x,y,sign*np.maximum(guide,z)].tolist()


class ClearanceError(ValueError):
    pass


# Share the existing enclosure sampler and permitted shape range with fitting.
SECTION_ANGLES = np.linspace(0,2*np.pi,96,endpoint=False)
MAX_POWER = 8
POWER_STEP = .25
CLEARANCE_TOL = 1e-8


def enclose(outer, inner, gap, span=None):
    """Keep both measured spans. Only increase roundness exponent if needed."""
    a,b = profile(outer),profile(inner)
    lo,hi = max(a.lo,b.lo),min(a.hi,b.hi)
    if span is not None:
        lo,hi = max(lo,span[0]),min(hi,span[1])
    pair = f"{outer['id']} over {inner['id']}"
    if outer.get("rotate")!=inner.get("rotate"):
        raise ValueError(f"{pair}: cannot compare different section axes")
    if hi<=lo:
        raise ValueError(f"{pair}: no shared height")
    if outer.get("kind")=="cloth" and "opening" in outer:
        from shared.cloth import Sheet
        sheet = Sheet(outer,a)
        if not sheet.closed:
            # Check only the material and its lining, not air in the opening.
            q = sheet.at(max(65,int(np.ceil(a.hi-a.lo))+1),361)[0]
            q,normal = sheet.drape(q,outer["thickness"])
            for distance in np.linspace(0,outer["thickness"],max(2,int(np.ceil(outer["thickness"]))+1)):
                points = (q-normal*distance).reshape(-1,3)
                x,y,z = points[(points[:,1]>=lo)&(points[:,1]<=hi)].T
                cx,r,f,rear = b.fn(y).T
                power = inner.get("exponent",2)
                u = abs(x-cx)/np.maximum(r+gap,1e-8)
                v = abs(z-(f+rear)/2)/np.maximum((f-rear)/2+gap,1e-8)
                hit = u**power+v**power<1-1e-8
                if hit.any():
                    raise ClearanceError(f"{pair}: open cloth intersects support at y={y[hit][0]:g}")
            return
    y = np.unique(np.r_[np.linspace(lo,hi,int(np.ceil(hi-lo))+1),a.fn.x,b.fn.x])
    y = y[(y>=lo)&(y<=hi)]
    angle = SECTION_ANGLES
    pts = b.place(np.tile(angle,len(y)),np.repeat(y,len(angle)))
    cx,r,f,rear = a.fn(y).T
    # Reserve both the lining and the air gap, including fold valleys.
    pad = gap+outer.get("thickness",0)
    if a.folds:
        wave = a.wave(np.tile(angle,len(y)),np.repeat(y,len(angle)))
        pad = pad+a.folds["depth"]*wave.reshape(len(y),-1).max(1)
    if (r<=pad).any() or ((f-rear)/2<=pad).any():
        raise ClearanceError(f"{pair}: insufficient clearance for lining")
    u = abs(pts[:,0].reshape(len(y),-1)-cx[:,None])/(r-pad)[:,None]
    v = abs(pts[:,2].reshape(len(y),-1)-(f+rear)[:,None]/2)/((f-rear)/2-pad)[:,None]
    for power in np.arange(outer.get("exponent",2.),np.nextafter(float(MAX_POWER),np.inf),POWER_STEP):
        bad = (u**power+v**power>1+CLEARANCE_TOL).any(axis=1)
        if not bad.any():
            outer["exponent"] = float(power)
            return
    raise ClearanceError(f"{pair}: insufficient clearance at y={y[bad][0]:g}. Check masks, hidden edges and layer order")


def facial_support(part,specs,table,step,log):
    """Recover the substrate hidden by measured facial features."""
    from scipy.spatial import ConvexHull
    points = []
    for spec in specs:
        if spec.get("host")!=part["id"] or spec.get("layer")!="face":
            continue
        runs = table[spec.get("source",spec["id"])]["visible"]["front"]
        y,l,r = np.asarray(runs).T
        points.extend((x,h) for x in (l.min()-step,r.max()+step)
                      for h in (y.min()-step,y.max()+step))
    if not points:
        return
    rows = np.asarray(part["rows"])
    y,l,r,_,_ = rows.T
    hull = ConvexHull(np.vstack((points,np.c_[l,y],np.c_[r,y])))
    left,right = l.copy(),r.copy()
    for sign,out in ((-1,left),(1,right)):
        limits = [-(h*y+b)/x for x,h,b in hull.equations if sign*x>0]
        out[:] = np.min(limits,axis=0) if sign>0 else np.max(limits,axis=0)
    log["feature_support"] = [[a,b,c,d,e] for a,b,c,d,e in zip(y,l,r,left,right) if b>d or c<e]
    rows[:,1] = np.minimum(l,left)
    rows[:,2] = np.maximum(r,right)
    part["rows"] = rows.tolist()


def resolve_face_depth(part,step,log):
    """Use the measured jaw as the widest line even where hair hides the side."""
    face = part["face"]
    turn = np.asarray(face["turn"])
    rows = np.asarray(part["rows"],float)
    y = rows[:,0]
    depth = np.interp(y,*turn.T)
    mask = (y>=turn[0,0]) & (y<=turn[-1,0])
    original = rows[:,3:].copy()
    rows[mask,3] = np.minimum(rows[mask,3],depth[mask]-step)
    rows[mask,4] = np.maximum(rows[mask,4],depth[mask]+step)
    if np.any(original!=rows[:,3:]):
        log["jaw_depth"] = [[h,old.tolist(),new.tolist()] for h,old,new in zip(y,original,rows[:,3:]) if np.any(old!=new)]
        part["rows"] = rows.tolist()
    profile(part)


def front_plan(specs,owner,items,table,step):
    """Resolve visible limits outside-in before fitting surfaces inside-out."""
    plans,limits,links = {},{},{}
    for spec in specs:
        if spec.get("kind","profile") not in ("profile","shell","cloth"):
            continue
        name = spec["id"]
        data = table.get(spec.get("source",name),{})
        log = {}
        rows = rows_for(spec,data,log)
        shape = profile(dict(id=name,rows=rows))
        visible = {}
        for y,l,r in data.get("visible",{}).get("front",[]):
            a,b = visible.get(y,(l,r))
            visible[y] = min(a,l),max(b,r)
        if visible and not data.get("rotate"):
            # Simplification/interpolation must never trim an observed pixel.
            expanded = []
            edits = []
            for y in sorted(set(shape.fn.x)|{v for v in visible if shape.lo<=v<=shape.hi}):
                c,r,f,b = shape.fn(y)
                l,h = visible.get(y,(c-r,c+r))
                left,right = min(c-r,l),max(c+r,h)
                if left<c-r or right>c+r:
                    edits.append([y,c-r,c+r,left,right])
                expanded.append([y,left,right,b,f])
            if edits:
                rows = expanded
                shape = profile(dict(id=name,rows=rows))
                log["visible_limits"] = edits
        plans[name] = (spec,data,shape,visible,rows,log)
        limits[name] = {}
        if name not in owner or spec.get("host"):
            continue
        cover = items[owner[name]]["covers"].get(name,[])
        under = cover["parts"] if isinstance(cover,dict) else cover
        span = cover.get("y") if isinstance(cover,dict) else None
        thickness = spec.get("thickness",0)
        if spec.get("kind")=="cloth":
            from shared.cloth import fabric
            thickness = fabric(spec,step)[0]
        pad = spec.get("gap",step)+thickness+spec.get("folds",{}).get("depth",0)
        for inner in under:
            if inner not in plans:
                raise ValueError(f"{name}: missing inner section {inner} or invalid order")
            links.setdefault(name,[]).append((inner,span,pad))

    def observed(data,visible,y):
        if visible and y not in visible:
            return False,False
        edges = data.get("hidden",{}).get("front",[])
        return tuple(not any(e["side"]==side and e["y"][0]<=y<=e["y"][1]
                             for e in edges) for side in ("left","right"))

    result = {}
    for name in reversed(plans):
        spec,data,shape,visible,rows,log = plans[name]
        bounds = limits[name]
        inferred = "hidden" in log
        if bounds and (inferred or spec.get("infer_edges")):
            changes = []
            resolved = []
            for y in sorted(set(shape.fn.x)|set(bounds)):
                c,r,f,b = shape.fn(y)
                left,right = c-r,c+r
                lo,hi = bounds.get(y,(-np.inf,np.inf))
                if inferred and (left<lo or right>hi):
                    if hi<=lo:
                        raise ValueError(f"{name}: incompatible front constraints at y={y:g}")
                    width = min(2*r,hi-lo)
                    left = min(max(left,lo),hi-width)
                    right = left+width
                elif not inferred and y in visible:
                    fixed_l,fixed_r = observed(data,visible,y)
                    l,r_obs = visible[y]
                    if not fixed_l:
                        left = min(l,max(left,lo))
                    if not fixed_r:
                        right = max(r_obs,min(right,hi))
                if left!=c-r or right!=c+r:
                    changes.append([y,c-r,c+r,left,right])
                resolved.append([y,left,right,b,f])
            if changes:
                log["front_constraints"] = changes
                rows = resolved
        result[name] = rows,log
        for inner,span,pad in links.get(name,[]):
            target = plans[inner][2]
            lo,hi = max(shape.lo,target.lo),min(shape.hi,target.hi)
            if span:
                lo,hi = max(lo,span[0]),min(hi,span[1])
            if hi<=lo:
                raise ValueError(f"{name} over {inner}: no shared height")
            heights = set(shape.fn.x)|set(target.fn.x)|set(bounds)|set(visible)
            heights.update(np.linspace(lo,hi,int(np.ceil(hi-lo))+1))
            for y in heights:
                if not lo<=y<=hi:
                    continue
                left,right = bounds.get(y,(-np.inf,np.inf))
                fixed_l,fixed_r = observed(data,visible,y)
                c,w,_,_ = shape.fn(y)
                l,r = c-w,c+w
                if fixed_l:
                    left = max(left,l)
                if fixed_r:
                    right = min(right,r)
                a,b = limits[inner].get(y,(-np.inf,np.inf))
                limits[inner][y] = max(a,left+pad),min(b,right-pad)
    return result


def measured_opening(p,data,log):
    """Map the observed gap to the angular coordinates of the fitted cloth."""
    if p.get("facing",0) or not np.isscalar(p.get("opening")) or not p.get("opening"):
        return
    spans = {}
    shape = profile(p)
    for y,l,r in data.get("visible",{}).get("front",[]):
        if shape.lo<=y<=shape.hi:
            spans.setdefault(y,[]).append((l,r))
    knots = []
    for y,intervals in sorted(spans.items()):
        c,r,_,_ = shape.fn(y)
        if r<=0:
            continue
        left = [b for a,b in intervals if b<=c]
        right = [a for a,b in intervals if a>=c]
        if any(a<c<b for a,b in intervals):
            knots.append([y,0.,0.])
        elif left and right:
            ratio = np.clip([(c-max(left))/r,(min(right)-c)/r],0,1)
            knots.append([y,*np.degrees(np.arcsin(ratio**(1/shape.power)))])
    if len(knots)>1 and np.any(np.asarray(knots)[:,1:]):
        log["opening_prior"] = p["opening"]
        p["opening"] = knots


def fit_layers(p, supports, data, gap, spec, log, span=None):
    """Keep front observations fixed. Solve depth from the same surfaces for all sources."""
    edges = []
    if spec.get("infer_edges"):
        log["reconstruction"] = explanation(spec)
        edges = data.get("hidden",{}).get("front",[])
    base = profile(p)
    lower = [profile(item) for item in supports]
    margin = gap+p.get("thickness",0)+p.get("folds",{}).get("depth",0)

    def bounds(inner):
        lo,hi = max(inner.lo,base.lo),min(inner.hi,base.hi)
        if span is not None:
            lo,hi = max(lo,span[0]),min(hi,span[1])
        return lo,hi

    def extend(rows):
        for row in rows:
            y = row[0]
            for side,i,sign in (("left",1,-1),("right",2,1)):
                if not ("hidden" in log or any(e["side"]==side and e["y"][0]<=y<=e["y"][1] for e in edges)):
                    continue
                limit = sign*row[i]
                for inner in lower:
                    lo,hi = bounds(inner)
                    if lo<=y<=hi:
                        c,r,_,_ = inner.fn(y)
                        limit = max(limit,sign*c+r+margin)
                if limit>sign*row[i]:
                    target = float(sign*limit)
                    log.setdefault("extensions",[]).append([y,side,row[i],target])
                    row[i] = target

    def verify():
        for item in supports:
            enclose(p,item,gap,span)

    extend(p["rows"])
    try:
        verify()
        return
    except ClearanceError:
        pass

    # A front opening may leave part of a support uncovered. Only the
    # actual cloth and its lining decide whether these parts intersect.
    open_sheet = False
    if p.get("kind")=="cloth" and "opening" in p:
        from shared.cloth import Sheet
        open_sheet = not Sheet(p,profile(p)).closed
    # Include the verifier's heights and each support knot, even between outer knots.
    heights = [base.fn.x]
    for inner in lower:
        lo,hi = bounds(inner)
        if hi<=lo:
            raise ValueError(f"{p['id']}: no shared height")
        knots = inner.fn.x
        heights.extend([knots[(knots>=lo)&(knots<=hi)],np.linspace(lo,hi,int(np.ceil(hi-lo))+1)])
    y = np.unique(np.concatenate(heights))
    c,r,f,b = profile(p).fn(y).T
    rows = np.c_[y,c-r,c+r,b,f].tolist()
    extend(rows)
    _,left,right,back,front = np.asarray(rows).T
    cx = (left+right)/2
    width = (right-left)/2-margin
    support_lo = np.full_like(y,np.inf)
    support_hi = np.full_like(y,-np.inf)
    samples = []
    for inner in lower:
        lo,hi = bounds(inner)
        idx = np.flatnonzero((y>=lo)&(y<=hi))
        angles = SECTION_ANGLES
        pts = inner.place(np.tile(angles,len(idx)),np.repeat(y[idx],len(angles))).reshape(len(idx),-1,3)
        z = pts[:,:,2]
        support_lo[idx] = np.minimum(support_lo[idx],z.min(axis=1)-margin)
        support_hi[idx] = np.maximum(support_hi[idx],z.max(axis=1)+margin)
        samples.append((idx,pts))
    mid = (front+back)/2
    conflict = (support_lo<back)|(support_hi>front)
    for idx,pts in samples:
        tangent = abs(pts[:,:,0]-cx[idx,None]).max(axis=1)>=width[idx]*(1-CLEARANCE_TOL)
        conflict[idx[tangent]] = True
    mid[conflict] = (support_hi[conflict]+support_lo[conflict])/2
    depth = np.maximum(front-mid,mid-back)
    # Invert the same superellipse inequality as enclose at fixed front x.
    # Use the largest allowed exponent for the minimum required depth.
    power = p.get("exponent",2.)
    power += np.floor((MAX_POWER-power)/POWER_STEP)*POWER_STEP
    for item,(idx,pts) in zip(supports,samples):
        dx = abs(pts[:,:,0]-cx[idx,None])
        dz = abs(pts[:,:,2]-mid[idx,None])
        w = width[idx,None]
        bad = (w[:,0]<=0) | (dx.max(axis=1)>w[:,0]*(1+CLEARANCE_TOL)**(1/power))
        if bad.any() and not open_sheet:
            at = y[idx[bad][0]]
            raise ClearanceError(f"{p['id']} over {item['id']}: insufficient clearance in front view at y={at:g}")
        residual = 1-(dx/np.where(w>0,w,np.inf))**power
        portion = np.where(residual>CLEARANCE_TOL,residual,0)**(1/power)
        # At a horizontal tangent depth cannot move the contact point.
        required = np.divide(dz,portion,out=np.zeros_like(dz),where=portion>0)
        depth[idx] = np.maximum(depth[idx],required.max(axis=1)+margin)
    for row,b,f in zip(rows,mid-depth,mid+depth):
        if b<row[3] or f>row[4]:
            updated = [min(float(b),row[3]),max(float(f),row[4])]
            log.setdefault("depth_adjustments",[]).append([row[0],row[3:],updated])
            row[3:] = updated
    p["rows"] = rows
    log["depth_supports"] = log["under"]
    if open_sheet:
        measured_opening(p,data,log)
        p["supports"] = [dict(rows=item["rows"],power=item.get("exponent",2),
                              gap=gap,range=bounds(inner))
                         for item,inner in zip(supports,lower)]
        log["drape"] = log["under"]
    verify()


def mount(part, host, gap, side, log=None):
    """Use measured width, height and thickness. Resolve depth against the host."""
    if side not in ("front","back") or not np.isfinite(gap) or gap<0:
        raise ValueError(f"{part['id']}: mount requires front or back and a nonnegative gap")
    anchors = []
    for y,l,r,b,f in part["rows"]:
        cx,half,_,_ = host.fn(np.clip(y,host.lo,host.hi))
        if not host.lo<=y<=host.hi or r<cx-half or l>cx+half:
            continue
        reach = float(host.reach(side,np.clip(cx,l,r),np.asarray(y)))+gap
        anchors.append((y,reach))
    if not anchors:
        raise ValueError(f"{part['id']}: no supporting surface")
    heights,reaches = zip(*anchors)
    for row in part["rows"]:
        y,l,r,b,f = row
        reach = float(np.interp(y,heights,reaches))
        if log is not None and y not in heights:
            log.setdefault("mount_estimates",[]).append([y,side,reach])
        row[3:] = [reach,reach+f-b] if side=="front" else [-reach-(f-b),-reach]


def fit_existing(p, parts, cover, data, step, log):
    """Keep the original style and visible edges. Reserve space under occlusion only."""
    under = cover["parts"] if isinstance(cover,dict) else cover
    span = cover.get("y") if isinstance(cover,dict) else None
    base = profile(p)
    supports = [profile(parts[k]) for k in under]
    edges = data.get("hidden",{}).get("front",[])
    heights = set(base.fn.x)
    for inner in supports:
        lo,hi = max(inner.lo,base.lo),min(inner.hi,base.hi)
        if span:
            lo,hi = max(lo,span[0]),min(hi,span[1])
        if hi>=lo:
            heights.update(np.linspace(lo,hi,max(2,int(np.ceil((hi-lo)/step))+1)))
    changes = log["extensions"] = []
    rows = []
    for y in sorted(heights):
        cx,r,f,b = base.fn(y)
        row = [float(y),float(cx-r),float(cx+r),float(b),float(f)]
        margin = step
        if base.folds:
            margin += base.folds["depth"]*base.wave(np.linspace(0,2*np.pi,96),y).max()
        for inner in supports:
            if not inner.lo<=y<=inner.hi or (span and not span[0]<=y<=span[1]):
                continue
            center,half,_,_ = inner.fn(y)
            for side,i,direction in (("left",1,-1),("right",2,1)):
                target = float(center+direction*(half+margin))
                if direction*(target-row[i])>0 and any(
                        e["side"]==side and e["y"][0]<=round(y)<=e["y"][1] for e in edges):
                    changes.append([float(y),side,row[i],target])
                    row[i] = target
        if y in base.fn.x or (changes and changes[-1][0]==y):
            rows.append(row)
    if changes:
        p["rows"] = rows
    for k in under:
        enclose(p,parts[k],step/2,span)
    log.update(under=under,exponent=p.get("exponent",2))


def existing_design(cfg, root, table, sources, locks, owner):
    """Refresh measured attributes in an existing assembly without reconstructing its parts."""
    path = (root/cfg["base_design"]).resolve()
    design = read(path)
    sources["base_design"] = dict(path=str(path),data=digest(path))
    sheet = design.get("reference",{}).get("sheet")
    if not sheet or digest(path.parent/sheet) not in sources["parts"]["inputs"].values():
        raise ValueError("Measurement must use the original design's sheet")
    design = assets(design,path.parent)
    parts = {p["id"]:p for p in design["parts"]}
    if len(parts)!=len(design["parts"]) or set(owner)-parts.keys():
        raise ValueError("Duplicate or unknown assembly parts")
    trace = {}
    for name,p in parts.items():
        if (name in owner)==(p["layer"] in ("base","face")):
            raise ValueError(f"{name}: check body and wardrobe ownership")
        trace[name] = dict(source="base_design")
    for item in cfg["wardrobe"].values():
        for n,cover in item["covers"].items():
            under = cover["parts"] if isinstance(cover,dict) else cover
            if n not in item["parts"] or not under or set(under)-parts.keys() or n in under:
                raise ValueError(f"{n}: invalid wardrobe placement")
    updates = cfg["parts"]
    if not updates or len({s["id"] for s in updates})!=len(updates):
        raise ValueError("Specify unique measured updates")
    used_edges = set()
    for spec in updates:
        n = spec["id"]
        if n not in parts or set(spec)-{"id","source","lock_file","lock_group","keep_taper","fit_inside","measure_color","edges"}:
            raise ValueError(f"{n}: specify measurements, not replacement geometry")
        p = parts[n]
        log = trace[n]
        if "lock_file" in spec:
            group = spec.get("lock_group",n)
            values = locks[spec["lock_file"]][group]
            if not values or len(values)!=len(p.get("locks",[])):
                raise ValueError(f"{n}: measured lock count changed")
            if spec.get("keep_taper"):
                # Preserve the authored tip treatment. Only the measured centreline
                # is refreshed, and its control points must still correspond.
                if any(len(old["path"])!=len(new["path"]) for old,new in zip(p["locks"],values)):
                    raise ValueError(f"{n}: changed knot count cannot preserve taper")
                values = [dict(path=v["path"]) for v in values]
                log["taper"] = "base_design"
            p["locks"] = [dict(old,**new) for old,new in zip(p["locks"],values)]
            log["locks"] = [spec["lock_file"],group]
        if spec.get("measure_color") or spec.get("edges") or spec.get("fit_inside"):
            key = spec.get("source",n)
            data = table[key]
            log["measurement"] = key
            if spec.get("measure_color"):
                p["color"] = data["lit"]["front"]
                log["color"] = p["color"]
            if spec.get("edges"):
                # A visible outside edge can constrain a shaped profile. Preserve
                # the inferred curve under occluders, and never flatten the hem.
                if p.get("kind","profile") not in ("profile","cloth") or "rotate" in p:
                    raise ValueError(f"{n}: exposed edges require an aligned profile")
                if key in used_edges:
                    raise ValueError(f"{key}: need independent edge measurements")
                used_edges.add(key)
                if "pair" in data:
                    for label in (n,p["bone"]):
                        if label.endswith(("_R","_L")) and label[-1]!=data["pair"]["side"]:
                            raise ValueError(f"{n}: wrong side for {key}")
                    log.update(pair=data["pair"],views=sorted(data["visible"]))
                if p.get("kind")=="cloth" and "baked" in p:
                    raise ValueError(f"{n}: use original unbaked cloth before remeasurement")
                exposed = data["visible"]["front"]
                edits = log["edges"] = []
                for row in p["rows"]:
                    y = row[0]
                    spans = [(l,r) for h,l,r in exposed if h==y]
                    if len(spans)!=1:
                        continue
                    for i,side in enumerate(("left","right"),1):
                        if any(e["side"]==side and e["y"][0]<=y<=e["y"][1]
                               for e in data.get("hidden",{}).get("front",[])):
                            continue
                        value = spans[0][i-1]
                        if row[i]!=value:
                            edits.append([y,side,row[i],value])
                            row[i] = value
                    if row[1]>=row[2]:
                        raise ValueError(f"{n}: conflicting visible edges at {y}")
            if spec.get("fit_inside"):
                if n not in owner or p.get("kind","profile")!="profile":
                    raise ValueError(f"{n}: fit_inside needs a fitted garment")
                cover = cfg["wardrobe"][owner[n]]["covers"][n]
                fit_existing(p,parts,cover,data,p.get("step",design["step"]),log)
        if len(log)==1:
            raise ValueError(f"{n}: no measurement selected")
    return design,dict(sources=sources,parts=trace,wardrobe=cfg["wardrobe"])


def check_parts(specs, table, owner, items):
    bones = {s["id"]:s["bone"] for s in specs}
    claimed = {}
    locks = set()
    for s in specs:
        n = s["id"]
        key = s.get("source",n)
        kind = s.get("kind","profile")
        pair = table.get(key,{}).get("pair")
        if pair:
            for label in (n,s["bone"]):
                if label.endswith(("_R","_L")) and label[-1]!=pair["side"]:
                    raise ValueError(f"{n}: wrong side for {key}")
        # Locks are measured separately. A hair mass can guide several locks.
        if s.get("role") in ("eye","brow","sleeve") and not pair:
            raise ValueError(f"{n}: declare independent measurements in pairs")
        if kind=="strand" and s.get("role")!="brow":
            lock = (s.get("lock_file"),s.get("lock_group",n))
            if lock in locks:
                raise ValueError(f"{n}: need independent lock measurements")
            locks.add(lock)
        if key in table and (kind!="strand" or pair or s.get("role")=="brow"):
            if key in claimed:
                raise ValueError(f"{key}: {claimed[key]} and {n} need independent measurements")
            claimed[key] = n
        if n not in owner:
            continue
        cover = items[owner[n]]["covers"].get(n,[])
        under = cover["parts"] if isinstance(cover,dict) else cover
        arms = {bones[k][-1] for k in under if bones.get(k,"").startswith(("upper_arm_","forearm_"))}
        if arms and kind=="panel" and (len(arms)>1 or not s["bone"].startswith(("upper_arm_","forearm_"))):
            raise ValueError(f"{n}: measure body and sleeves separately before placing arm panels")
        if len(arms)>1 and not (kind=="cloth" and "opening" in s):
            raise ValueError(f"{n}: measure sleeves independently or identify continuous open cloth")
        if s.get("role")=="sleeve" or "sleeve" in n.split("_"):
            if kind not in ("cloth","shell","profile","tube_x") or not s["bone"].startswith(("upper_arm_","forearm_")):
                raise ValueError(f"{n}: use a measured sleeve on its own arm")
            if arms and arms!={s["bone"][-1]}:
                raise ValueError(f"{n}: sleeve covers wrong arm")
            if not table.get(key,{}).get("visible",{}).get("front") or (kind!="tube_x" and not table[key].get("rows")):
                raise ValueError(f"{n}: missing sleeve measurement")
    for key,data in table.items():
        if "pair" in data and key not in claimed:
            raise ValueError(f"{key}: paired measurement needs its own generated part")


def pixel_runs(table, key, view):
    runs = table.get(key,{}).get("visible",{}).get(view,[])
    if not runs:
        raise ValueError(f"{key}: missing {view} pixels; remeasure")
    return np.asarray(runs,float).T


def centroid(table, key, view):
    y,l,r = pixel_runs(table,key,view)
    return np.average([(l+r-1)/2,y],axis=1,weights=r-l).tolist()


def measured_face(spec, table, root, sources, log):
    """Only semantic correspondences enter here. All landmarks use image pixels."""
    f = spec["face"]
    if not isinstance(f,dict) or set(f)!={"quarter_measurements","pairs","singles","cheek","turn"}:
        raise ValueError("face: use measured landmark IDs, not supplied geometry")
    other,proof = verified(root/f["quarter_measurements"])
    if not proof.get("image") or proof["image"]==sources["parts"].get("image"):
        raise ValueError("face: measure the separate quarter drawing")
    sources["quarter/"+spec["id"]] = proof
    marks = {}
    seen = set()
    for kind in ("pairs","singles"):
        for name,keys in f[kind].items():
            if kind=="singles":
                keys = [keys]
            if (name in marks or not isinstance(keys,list) or len(keys)!=(2 if kind=="pairs" else 1)
                    or not all(isinstance(k,str) for k in keys) or len(set(keys)-seen)!=len(keys)):
                raise ValueError("face: independent landmark IDs required")
            seen.update(keys)
            mark = marks[name] = dict(front=[centroid(table,k,"front") for k in keys],
                                      quarter=[centroid(other,k,"front") for k in keys])
            if kind=="singles":
                key = keys[0]
                x,_ = centroid(table,key,"side")
                origin,sign = table[key]["side_axis"]
                mark["depth"] = (x-origin)*sign
    if len(f["pairs"])<2 or not f["singles"]:
        raise ValueError("face: need at least two pairs and a side landmark")
    key = f["turn"]
    y,l,r = pixel_runs(table,key,"side")
    origin,sign = table[key]["side_axis"]
    turn = [[float(h),float((np.average(((l+r-1)/2)[y==h],weights=(r-l)[y==h])-origin)*sign)]
            for h in np.unique(y)]
    y,l,r = pixel_runs(other,f["cheek"],"front")
    heights = np.unique(y)
    # Keep measured points through the chin without a large quadratic fit.
    pick = np.unique(np.linspace(0,len(heights)-1,min(64,len(heights))).round().astype(int))
    cheek = [[float(l[y==h].min()),float(h)] for h in heights[pick]]
    if len(turn)<2 or len(cheek)<4:
        raise ValueError("face: remeasure jaw and cheek")
    log["face_measurement"] = dict(ids=f,marks=marks,cheek=cheek,turn=turn)
    return dict(quarter=dict(image=proof["image"],marks=marks,cheek=cheek),turn=turn)


def measured_brow(data, name):
    y,l,r = pixel_runs({name:data},name,"front")
    x = np.arange(l.min(),r.max())
    active = (l[:,None]<=x)&(x<r[:,None])
    if len(x)<3 or not active.any(0).all():
        raise ValueError(f"{name}: disconnected brow; measure separate strands")
    top = np.where(active,y[:,None],np.inf).min(0)
    bottom = np.where(active,y[:,None],-np.inf).max(0)
    if np.any(bottom-top+1!=active.sum(0)):
        raise ValueError(f"{name}: overlapping brow strokes")
    take = np.unique(np.linspace(0,len(x)-1,min(12,len(x))).round().astype(int))
    return dict(path=np.c_[x,(top+bottom)/2][take].tolist(),width=(bottom-top+1)[take].tolist())


def origins(trace, existing):
    for name,entry in trace["parts"].items():
        if existing:
            entry["origin"] = "existing+measured" if "measurement" in entry or "locks" in entry else "existing"
        elif "hidden" in entry:
            entry["origin"] = "inferred"
        elif any(k in entry for k in ("depth","depth_adjustments","front_constraints","mount_estimates","extensions","color","inferred","inferred_edges")):
            entry["origin"] = "measured+inferred"
        else:
            entry["origin"] = "measured"
    trace["mode"] = "update" if existing else "new"
    trace["inherited"] = [n for n,x in trace["parts"].items() if x["origin"].startswith("existing")]
    return trace


def resolve(cfg, root):
    table,evidence = verified(root/cfg["measurements"])
    sources = {"parts":evidence}
    locks = {}
    for label,path in cfg.get("lock_files",{}).items():
        locks[label],sources["locks/"+label] = verified(root/path)
    items = cfg["wardrobe"]
    owner,order,slots = {},{},set()
    for key,item in items.items():
        if not item.get("parts") or not item.get("slots") or slots.intersection(item["slots"]):
            raise ValueError(f"{key}: empty item or overlapping slots")
        slots.update(item["slots"])
        for name in item["parts"]:
            if name in owner:
                raise ValueError(f"{name}: two wardrobe owners")
            owner[name],order[name] = key,item["order"]
        if set(item["covers"])-set(item["parts"]):
            raise ValueError(f"{key}: unknown clothing in covers")
    extra = cfg.get("item_measurements",{})
    if extra and "base_design" in cfg:
        raise ValueError("item_measurements is for independent generation")
    inputs = {}
    for unit,file in extra.items():
        if unit not in items:
            raise ValueError(f"Unknown measurement owner: {unit}")
        measured,proof = verified(root/file)
        sources["item/"+unit] = proof
        marks = read(Path(proof["marks"]))
        if marks.get("frame")!=cfg["frame"] or marks.get("front",{}).get("origin")!=cfg["frame"][0]:
            raise ValueError(f"{unit}: align the drawing to the body frame before measurement")
        declared = {s.get("source",s["id"]) for s in cfg["parts"] if owner.get(s["id"])==unit}
        if not measured or set(measured)-declared or set(measured)&set(inputs):
            raise ValueError(f"{unit}: assign independent part IDs to this item")
        for s in cfg["parts"]:
            if owner.get(s["id"])!=unit and s.get("source",s["id"]) in measured:
                raise ValueError(f"{unit}: measurement belongs to another unit")
        table.update(measured)
        inputs.update(dict.fromkeys(measured,unit))
    if "base_design" in cfg:
        design,trace = existing_design(cfg,root,table,sources,locks,owner)
        return design,origins(trace,True)
    if cfg.get("reference",{}).get("sheet"):
        ref = root/cfg["reference"]["sheet"]
        if digest(ref) not in evidence["inputs"].values():
            raise ValueError("reference sheet differs from measured drawing")
    if cfg.get("approved"):
        raise ValueError("new measurements cannot inherit approvals")
    if not np.isfinite(cfg["step"]) or cfg["step"]<=0:
        raise ValueError("Invalid sampling step")
    specs = cfg["parts"]
    names = {s["id"] for s in specs}
    if not names or len(names)!=len(specs) or set(owner)-names:
        raise ValueError("Missing or duplicate parts in wardrobe")
    check_parts(specs,table,owner,items)
    ignore = cfg.get("excluded",{})
    guides = cfg.get("guides",[])
    used = {s.get("source",s["id"]) for s in specs+guides}
    for part in specs:
        face = part.get("face")
        if isinstance(face,dict) and "quarter_measurements" in face:
            used.add(face["turn"])
            used.update(face["singles"].values())
            for pair in face["pairs"].values():
                used.update(pair)
    missing = set(table)-used-set(ignore)
    if missing or set(ignore)&used or any(not v.strip() for v in ignore.values()):
        raise ValueError(f"Unassigned measurements or invalid exclusions: {sorted(missing)}")
    parts,trace,volumes = {},{},{}
    for guide in guides:
        name = guide["id"]
        key = guide.get("source",name)
        if name in names or name in volumes or set(guide)-{"id","source","depth_ratio","depth_center","reason"}:
            raise ValueError(f"{name}: invalid measured guide")
        trace[name] = dict(source=key)
        volumes[name] = dict(id=name,rows=rows_for(guide,table[key],trace[name]))
    allowed = set("id bone layer kind host side close paint surface look front back face folds thickness fabric opening facing hem flutes shade_color".split())
    allowed.update("curl spread thumb up direction ends section grooves edge line_color line_width shine mass dense trim rim_color inner_color relief planes dome contact".split())
    controls = set("source reason hidden_rows depth_ratio depth_center hidden_color lock_file lock_group gap infer_edges role".split())
    ordered = sorted(specs,key=lambda s:(s["id"] in owner,order.get(s["id"],0)))
    planned = front_plan(ordered,owner,items,table,cfg["step"])
    for spec in ordered:
        n = spec["id"]
        key = spec.get("source",n)
        unknown = set(spec)-allowed-controls
        if unknown:
            raise ValueError(f"{n}: unsupported overrides {sorted(unknown)}")
        if (spec["layer"] in ("base","face")) != (n not in owner):
            raise ValueError(f"{n}: only body and face remain outside the wardrobe")
        p = {k:v for k,v in spec.items() if k in allowed}
        data = table.get(key,{})
        log = trace[n] = dict(source=key,hidden_edges=data.get("hidden",{}))
        if key in inputs:
            log["measurement_set"] = "item/"+inputs[key]
            # A replacement must never pick up the previous garment's design.
            if sources[log["measurement_set"]]["image"]!=evidence.get("image"):
                p["paint"] = {"views":[]}
                if data.get("visible",{}).get("front"):
                    p.setdefault("front",sources[log["measurement_set"]]["image"])
        log["views"] = sorted(v for v,runs in data.get("visible",{}).items() if runs)
        if "hidden_rows" in spec and (n in owner or data.get("rows") or log["views"] or spec["layer"]!="base"):
            raise ValueError(f"{n}: hidden_rows only for a fully occluded body part")
        if "pair" in data:
            log.update(pair=data["pair"],views=sorted(data["visible"]))
        if "role" in spec:
            log["role"] = spec["role"]
        if "depth_measured" in data:
            log["depth_measured"] = data["depth_measured"]
            extent = data["depth_measured"]
            if data.get("rows") and (not extent or data["rows"][0][0]<extent[0] or data["rows"][-1][0]>extent[1]):
                log["inferred"] = "Outside the observed side range, depth is extrapolated"
        color = next((d[v] for v in ("front","side","back") for d in
                      (data.get("lit",{}),data.get("color",{})) if v in d),None)
        if not color:
            log["color"] = explanation(spec)
            color = spec["hidden_color"]
        elif "hidden_color" in spec:
            raise ValueError(f"{n}: color already measured")
        p["color"] = color
        if data.get("hidden"):
            log["inferred_edges"] = data["hidden"]
        kind = p.get("kind","profile")
        role = spec.get("role")
        if "face" in p and p["face"] is not False:
            if kind!="profile" or not data.get("visible",{}).get("front") or not data.get("visible",{}).get("side"):
                raise ValueError(f"{n}: face needs front and side measurement")
            p["face"] = measured_face(spec,table,root,sources,log)
            p.setdefault("surface","plain")
            p.setdefault("contact",0)
        if role in ("eye","mouth","nose","brow"):
            if p["layer"]!="face" or not p.get("host"):
                raise ValueError(f"{n}: face feature needs its own face layer and host")
            if role in ("eye","nose") and kind!="decal" or role=="brow" and kind!="strand":
                raise ValueError(f"{n}: incompatible facial feature")
            if kind=="decal":
                if not evidence.get("image"):
                    raise ValueError(f"{n}: remeasure the facial source image")
                p.setdefault("front",evidence["image"])
        if "opening" in p and kind!="cloth":
            raise ValueError(f"{n}: opening requires cloth")
        host = p.get("host")
        if host and host not in parts and host not in volumes:
            raise ValueError(f"{n}: host {host} must be placed first")
        if kind in ("hand","tube_x"):
            # Keep the existing articulated fingers and horizontal tube builders.
            # A hand's silhouette includes air between the fingers; use palm
            # thickness near the wrist instead of the full fingertip spread.
            spans = data.get("visible",{}).get("front",[])
            if not spans:
                raise ValueError(f"{n}: measure the horizontal part on the front")
            y,l,r = np.asarray(spans).T
            left,right = int(l.min()),int(r.max())
            along = np.arange(left,right)
            mask = (l[:,None]<=along)&(along<r[:,None])
            if not mask.any(0).all():
                raise ValueError(f"{n}: separate disconnected shapes before measuring")
            top = np.where(mask,y[:,None],np.inf).min(0)
            bottom = np.where(mask,y[:,None]+1,-np.inf).max(0)
            side = data.get("visible",{}).get("side",[])
            if side:
                origin,sign = data["side_axis"]
                z = float(np.median([(a+b)/2-origin for _,a,b in side])*sign)
            else:
                log["depth"] = explanation(spec)
                z = spec.get("depth_center",0)
            if kind=="hand":
                if p.get("direction") not in ([-1,0,0],[1,0,0]):
                    raise ValueError(f"{n}: specify the measured hand's horizontal direction")
                forward = p["direction"][0]>0
                band = slice(0,max(1,len(along)//3)) if forward else slice(-max(1,len(along)//3),None)
                p.update(wrist=[left if forward else right,float(np.median((top+bottom)[band])/2),z],
                         length=right-left,width=float(np.median((bottom-top)[band])))
            else:
                p.update(x=[left,right],y=float(np.median(top+bottom)/2),z=z,
                         r=float(np.median(bottom-top)/2))
        elif kind=="strand" and role=="brow":
            p.update(locks=[measured_brow(data,n)],contact=0,look="plain",paint={"views":[]},
                     ends=["point","point"],step=min(cfg["step"],.8),thickness=1.)
            log["brow"] = p["locks"]
        elif kind=="strand":
            group = spec.get("lock_group",n)
            log["locks"] = [spec["lock_file"],group]
            proof = sources["locks/"+spec["lock_file"]]
            if "marks" in proof:
                lines = read(Path(proof["marks"])).get("parts",{}).get(group,[])
                if any("depth" in line or "hidden" in line for line in lines):
                    log["inferred"] = explanation(spec)
            p["locks"] = locks[spec["lock_file"]][group]
            if not p["locks"]:
                raise ValueError(f"{n}: empty locks")
            if not host and any(len(q["path"][0])==2 for q in p["locks"]):
                raise ValueError(f"{n}: measured 2D locks need a host")
        elif kind=="decal":
            if p["layer"]=="face":
                y,l,r = pixel_runs(table,key,"front")
                y = np.r_[y,y.max()+1]
                log["bounds"] = [float(l.min()),float(y.min()),float(r.max()),float(y.max())]
            else:
                y,l,r = np.array([row[:3] for row in data["rows"]]).T
            p["center"] = [float((l.min()+r.max())/2),float((y.min()+y.max())/2)]
            p["radii"] = [float((r.max()-l.min())/2),float(np.ptp(y)/2)]
            if host not in parts or "rows" not in parts[host]:
                raise ValueError(f"{n}: decal needs a measured surface")
            if p["layer"]=="face":
                # Stable face decals follow the host. An explicit zero lift
                # bypasses rest() and prevents flush placement.
                p.setdefault("surface","plain")
                p.setdefault("contact",0)
                p.setdefault("paint",{"views":[]})
                p["feather"] = .35
                p["step"] = min(cfg["step"],.65,min(p["radii"])/16)
                if p["step"]<=0:
                    raise ValueError(f"{n}: empty facial measurement")
                if spec.get("gap",0):
                    p["lift"] = spec["gap"]
            else:
                p["lift"] = spec.get("gap",0)
        elif kind=="panel":
            if host or any(k in spec for k in ("infer_edges","hidden_rows","depth_ratio","depth_center")):
                raise ValueError(f"{n}: use visible panel spans and covers only")
            if n not in owner:
                raise ValueError(f"{n}: panel needs a wardrobe item")
            under = items[owner[n]]["covers"].get(n,[])
            if not isinstance(under,list) or any(k not in parts for k in under):
                raise ValueError(f"{n}: list panel supports in placement order")
            place_panel(p,data,[parts[k] for k in under],cfg["step"],spec.get("gap",cfg["step"]),log)
        elif kind in ("profile","shell","cloth"):
            p["rows"],proof = planned[n]
            log.update(proof)
            if p.get("face"):
                facial_support(p,specs,table,cfg["step"],log)
                resolve_face_depth(p,cfg["step"],log)
            if "rotate" in data:
                p["rotate"] = data["rotate"]
            if kind=="cloth":
                from shared.cloth import fabric
                p["thickness"] = fabric(p,cfg["step"])[0]
            if kind=="shell":
                if not p.get("thickness",0)>0:
                    raise ValueError(f"{n}: shell needs positive thickness")
                p["inner_color"] = p.get("shade_color",color)
            if host:
                if host not in parts or "rows" not in parts[host] or "rotate" in parts[host] or "rotate" in p:
                    raise ValueError(f"{n}: mounting requires aligned supporting sections")
                log.update(host=host,side=p.pop("side","front"),gap=spec.get("gap",cfg["step"]))
                mount(p,profile(parts[host]),log["gap"],log["side"],log)
            elif n in owner:
                cover = items[owner[n]]["covers"].get(n,[])
                under = cover["parts"] if isinstance(cover,dict) else cover
                span = cover.get("y") if isinstance(cover,dict) else None
                if not under:
                    raise ValueError(f"{n}: specify covers or use a surface attachment")
                gap = spec.get("gap",cfg["step"])
                if not np.isfinite(gap) or gap<0 or p.get("thickness",0)<0:
                    raise ValueError(f"{n}: invalid gap or thickness")
                log.update(under=under,gap=gap)
                for lower in under:
                    if lower not in parts or "rows" not in parts[lower]:
                        raise ValueError(f"{n}: missing inner section {lower} or invalid order")
                fit_layers(p,[parts[k] for k in under],data,gap,spec,log,span)
                log["exponent"] = p.get("exponent",2)
        else:
            raise ValueError(f"{n}: unsupported measured kind {kind}")
        if "projection" in cfg:
            if "hidden" in log:
                p.setdefault("paint",{})["views"] = []
            elif data.get("visible") and p.get("paint",{}).get("views")!=[]:
                p.setdefault("paint",{})["observed_runs"] = data["visible"]
        if n in owner and kind=="profile" and not host and "rotate" not in p:
            # A wrapping volume must leave the observed surface of the same
            # bone visible, including its separately measured facial features.
            exposed = [run for other in specs if other["id"] not in owner
                       and other["bone"]==spec["bone"]
                       for run in table.get(other.get("source",other["id"]),{}).get("visible",{}).get("front",[])]
            if exposed and data.get("visible",{}).get("front"):
                p["exposed_front"] = exposed
        parts[n] = p
    body_bones = {p["bone"] for n,p in parts.items() if n not in owner}
    for n in owner:
        if parts[n]["bone"] not in body_bones:
            raise ValueError(f"{n}: missing bone on base")
    result = {k:v for k,v in cfg.items() if k not in ("measurements","item_measurements","lock_files","wardrobe","excluded","parts")}
    result["parts"] = list(parts.values())
    if volumes:
        result["guides"] = list(volumes.values())
    return result,origins(dict(sources=sources,parts=trace,excluded=ignore,wardrobe=items),False)


def prepare(config, project, correction):
    """One project owns the initial generation and up to two whole-model revisions."""
    cfg = read(config)
    design,trace = resolve(cfg,config.resolve().parent)
    version = 1
    while (project/f"v{version}"/"audit.json").is_file():
        version += 1
    if version>1:
        prior = project/f"v{version-1}"/"measurement.json"
        if prior.exists() and read(prior).get("mode",trace["mode"])!=trace["mode"]:
            raise ValueError("Cannot switch between new and existing designs during correction")
    if version>3:
        raise ValueError("Two corrections already used. Report remaining discrepancies")
    if (version>1)!=bool(correction and correction.strip()):
        raise ValueError("Use --correction with the review findings only for v2 and v3")
    trace.update(version=version,correction=correction)
    dest = project/f"v{version}"
    if dest.exists():
        raise FileExistsError(dest)
    return design,trace,dest


def assets(obj, root):
    if isinstance(obj,list):
        return [assets(v,root) for v in obj]
    if not isinstance(obj,dict):
        return obj
    return {k:str((root/v).resolve()) if k in ("sheet","image","front","side","back","baked") and isinstance(v,str)
            and (root/v).is_file() else assets(v,root) for k,v in obj.items()}


def save(design, trace, config, dest):
    """Keep file references valid after moving the resolved design into a run."""
    for filename,data in (("design",assets(design,config.resolve().parent)),("plan",trace["wardrobe"]),("measurement",trace)):
        (dest/(filename+".json")).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf8")
        if filename=="design":
            trace["design_sha256"] = digest(dest/"design.json")
