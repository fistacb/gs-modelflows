"""Translate measured drawings into seam-relative profiles before sampling."""
import numpy as np


def draft(panel, guides, body):
    spec = panel.pop("draft")
    if any(k in panel for k in ("views","profile","path","folds","pleats")):
        raise ValueError("Draft supplies profile and pleats")
    guide = guides[spec["guide"]]
    limb = panel["host"]
    waist = body["waist"]
    if limb == "chest":
        start = body["top"]
        length = waist["y"]-start
        span = waist["width"]
        depth = waist["depth"]
        targets = {"top":start,"chest":body["chest"]["y"],"waist":waist["y"],
                   "knee":body["limbs"]["thigh_L"]["end"][1],
                   "ankle":body["limbs"]["shin_L"]["end"][1]}
        if guide["seam"]!="waist":
            raise ValueError("Torso drafts need a waist reference")
    else:
        key = limb+("_L" if panel.get("pair") else "")
        bone = body["limbs"][key]
        start,length = 0,bone["length"]
        span,depth = bone["width"],bone["depth"]
        targets = {"start":0,"end":length}
    for name,values in guide.get("landmarks",{}).items():
        a,b,ratio = values
        if name in targets or not 0<=ratio<=1:
            raise ValueError("Choose a unique landmark between two body anchors")
        targets[name] = targets[a]+ratio*(targets[b]-targets[a])
    anchors = guide["anchors"]
    pairs = sorted((pos,targets[k]) for k,pos in anchors.items())
    source,target = np.array(pairs,float).T
    if len(source)<2 or min(np.diff(source))<=0 or min(np.diff(target))<=0:
        raise ValueError("Ordered drawing and target landmarks required")
    seam = float(anchors[guide["seam"]])
    ref = float(guide["span"])
    rows = np.array(spec["bands"],float)
    if (rows.ndim!=2 or rows.shape[1] not in (3,4) or len(rows)<2
            or not np.isfinite(rows).all() or np.any(np.diff(rows[:,0])<=0)
            or np.any(rows[:,2]<=rows[:,1]) or ref<=0):
        raise ValueError("Expected [axialPixel,left,right,optionalDepth] bands")
    y,left,right = rows[:,:3].T
    index = np.clip(np.searchsorted(source,y)-1,0,len(source)-2)
    height = target[index]+(y-source[index])*(np.diff(target)/np.diff(source))[index]
    # Preserve the drawing's flare angle. A narrow waist must not shrink the
    # entire free hem. Close fitting pieces retain proportional scaling.
    freedom = float(spec.get("freedom",0))
    if not 0<=freedom<=1:
        raise ValueError("freedom must be in [0,1]")
    origin = targets[guide["seam"]]
    axial = np.divide(height-origin,y-seam,out=np.full_like(y,span/ref),where=y!=seam)
    def grade(width, base, source_base):
        if source_base<=0:
            raise ValueError("Invalid seam dimension")
        proportional = base/source_base
        return width*proportional+freedom*np.maximum(0,width-source_base)*(axial-proportional)
    width = grade(right-left,span,ref)
    if rows.shape[1]==4:
        thick = grade(rows[:,3],depth,float(guide["depth"]))
    else:
        thick = width*float(spec.get("depth_ratio",depth/span))
    if np.any(thick<=0):
        raise ValueError("Positive depth required")
    panel["profile"] = np.column_stack(((height-start)/length,width/waist["width"],
                                         thick/waist["width"])).tolist()
    panel["fit"] = "flare"
    panel.setdefault("ease",0)
    if "repeat" in spec:
        # The artist counts ridges on the visible fraction, measures peak to
        # trough in drawing units. Values scale independently of body size.
        r = spec["repeat"]
        fraction = float(r.get("fraction",.5))
        if not 0<fraction<=1 or r["visible"]<=0:
            raise ValueError("Invalid visible arc")
        panel["pleats"] = dict(count=round(r["visible"]/fraction),
            depth=float(r["relief"]/(right[-1]-left[-1])),
            wave=float(r["swing"]/(2*(y[-1]-y[0]))))
    if "strip" in spec:
        strip = spec["strip"]
        v = (height-height[0])/(height[-1]-height[0])
        panel.setdefault("strips",[]).append(dict(image=strip["image"],rect=strip["rect"],
            rows=np.column_stack((v,left,right,y)).tolist()))

def nest(parts, spacing):
    """Constrain hidden seam allowances without changing the exposed hem."""
    by_name = {p["id"]:p for p in parts}
    pending = {p["id"] for p in parts if "sewn_under" in p}
    while pending:
        ready = [k for k in sorted(pending) if by_name[k]["sewn_under"] not in pending]
        if not ready:
            raise ValueError("Cyclic seam dependencies")
        for k in ready:
            child = by_name[k]
            parent = by_name[child.pop("sewn_under")]
            if (parent.get("host")!=child.get("host") or
                any(p.get("fit")!="flare" or p.get("clear") or p.get("folds")
                    or p.get("arc_rows") or p.get("arc") for p in (parent,child))):
                raise ValueError("Nested seams need full, unclamped flare panels on one axis")
            a,b = (np.array(p["profile"],float) for p in (parent,child))
            edge = a[-1,0]
            if not a[0,0]<=b[0,0]<edge<b[-1,0]:
                raise ValueError("Child needs overlap and exposed hem")
            # Keep the allowance inside through the deepest trough of a wavy edge.
            def excursion(item,rows):
                return item.get("pleats",{}).get("wave",0)*np.ptp(rows[:,0])
            guard = min(edge+.45*(b[-1,0]-edge),
                        edge+excursion(parent,a)+excursion(child,b))
            y = np.unique(np.r_[b[:,0],np.linspace(b[0,0],guard,12)])
            dims = np.array([np.interp(y,b[:,0],r) for r in b[:,1:].T]).T
            outer = np.array([np.interp(y,a[:,0],r) for r in a[:,1:].T]).T
            def relief(p,rows):
                f = p.get("pleats")
                return (f.get("depth",.045) if f else 0)*np.clip((y-rows[0,0])/np.ptp(rows[:,0]),0,1)
            safe = ((outer+2*parent.get("ease",.02))*(1-relief(parent,a)[:,None])-2*spacing)
            safe = safe/(1+relief(child,b)[:,None])-2*child.get("ease",.02)
            dims[y<=guard] = np.minimum(dims,safe)[y<=guard]
            if np.any(dims<=0):
                raise ValueError("Insufficient fabric clearance")
            child["profile"] = np.column_stack((y,dims)).tolist()
            pending.remove(k)
