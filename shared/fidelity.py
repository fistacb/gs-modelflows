"""Which parts show the lines and patterns that the drawing has there, and which were left in a plain color.

An outline can match by nine tenths while the clothes inside it are blank. So the model is drawn onto its drawing
at the same scale, and the strength of the lines is compared part by part, in every view.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from .gaussian_preview import _composite
from .size_report import kept, solid, views


def placed(cloud, cfg, name, view):
    """Pixel position in the view, and how far away each splat is."""
    cx,floor,unit = cfg["frame"]
    k = view.get("scale",1)
    side = -1 if view.get("facing",-1)==1 else 1
    across,away = {"front":(cloud[:,0],cloud[:,1]),"back":(-cloud[:,0],-cloud[:,1]),"side":(side*cloud[:,1],-side*cloud[:,0])}[name]
    x = view["origin"]+across.astype(float)*unit*k
    y = (floor-cloud[:,2].astype(float)*unit)*view.get("scale_y",k)+view.get("offset_y",0)
    return x,y,away.astype(float),np.exp(cloud[:,10].astype(float))*unit*k


def drawn(cloud, x, y, away, radius, shape):
    acc,trans = np.zeros((*shape,3),np.float32),np.ones(shape,np.float32)
    color = np.clip((cloud[:,6:9]*.28209479+.5)*255,0,255)
    _composite(acc,trans,np.argsort(away,kind="stable"),x+.5,y+.5,np.sqrt(radius**2+.05),color,1/(1+np.exp(-np.clip(cloud[:,9],-60,60))))
    return acc+trans[...,None]*255,trans<.5


def owner(x, y, away, radius, index, shape):
    """The part in front at every pixel."""
    cell = max(2,int(np.ceil(2.5*np.median(radius))))
    h,w = shape[0]//cell+1,shape[1]//cell+1
    c,r = (x/cell).astype(int),(y/cell).astype(int)
    ok = np.flatnonzero((c>=0)&(r>=0)&(c<w)&(r<h))
    ok = ok[np.argsort(-away[ok],kind="stable")]
    grid = np.full((h,w),-1)
    grid[r[ok],c[ok]] = index[ok]
    return np.kron(grid,np.ones((cell,cell),int))[:shape[0],:shape[1]]


def lines(image, size):
    grey = np.asarray(image,float)@[.299,.587,.114]
    return nd.gaussian_gradient_magnitude(grey,size)


def fidelity(cloud, cfg, parts, load):
    """Per view: the share of the drawn lines that the model shows, and the parts that keep less than half of theirs."""
    spec,used = views(cfg)
    result = {}
    if not used:
        return result
    sheet = load(spec["sheet"],"RGBA")
    index = np.concatenate([np.full(p["stop"]-p["start"],i) for i,p in enumerate(parts.values())])
    data = np.c_[cloud,index]
    data = kept(data,spec,parts)
    cloud,index = data[:,:17],data[:,17].astype(int)
    names = list(parts)
    for name,view in used.items():
        l,t,r,b = view.get("crop",[0,0,sheet.shape[1],sheet.shape[0]])
        mask = solid(spec,view,sheet)[t:b,l:r]
        x,y,away,radius = placed(cloud,cfg,name,view)
        picture,there = drawn(cloud,x-l,y-t,away,radius,mask.shape)
        front = owner(x-l,y-t,away,radius,index,mask.shape)
        tall = np.ptp(np.flatnonzero(mask.any(1)))+1
        # Lines are looked for at the width of a drawn stroke, in proportion to the figure.
        size = max(.8,tall/900)
        a = lines(sheet[t:b,l:r,:3],size)
        m = lines(picture,size)
        both = nd.binary_erosion(mask&there,iterations=max(1,round(3*size)))
        usual = a[both].mean() if both.any() else 0
        found = []
        for i in np.unique(front[both]):
            if i<0:
                continue
            # Away from the border of the part, because its outline alone is not a pattern.
            area = both&nd.binary_erosion(front==i,iterations=max(1,round(2*size)))
            if area.sum()<.001*mask.sum():
                continue
            has,shows = a[area].mean(),m[area].mean()
            # Small parts are left out unless their loss is felt in the whole figure.
            if has>.5*usual and shows<.5*has and area.sum()*(has-shows)>.01*a[both].sum():
                found.append(dict(part=names[i],shows=round(float(shows/has),2),lost=float(area.sum()*(has-shows))))
        found.sort(key=lambda f:-f["lost"])
        total = sum(f["lost"] for f in found) or 1
        result[name] = dict(shows=round(float(m[both].mean()/usual),2) if usual else None,
            blank=[dict(part=f["part"],shows=f["shows"],share=round(f["lost"]/total,2)) for f in found])
    return result


def unfinished(cfg, review):
    """Steps of the procedure that this design left out. approved names them with the reason the user accepted."""
    approved = cfg.get("approved",{})
    if not isinstance(approved,dict) or not all(isinstance(v,str) and v.strip() for v in approved.values()):
        raise ValueError("approved: {part or step: the reason the user accepted}")
    spec,used = views(cfg)
    left = []
    if not used:
        left.append(("reference","there is no drawing to compare with"))
    elif "face" not in spec and any(p.get("kind")=="decal" for p in cfg["parts"]):
        left.append(("reference.face","the face was not compared"))
    left += [(f"reference.{v}","this side was never compared") for v in ("side","back") if used and v not in used]
    left += [(name,"the roundness of the face was guessed, not measured from a three-quarter drawing") for name in review.get("face_guessed",[])]
    if used and "masses" not in spec:
        # Hair is what locks on the head rest on the head for. Ears, brows and flowers have a few, hair has many.
        locks = {p["id"]:len(p["locks"]) for p in cfg["parts"] if p.get("kind")=="strand" and p.get("bone")=="head" and p.get("host") and len(p.get("locks",[]))>=5}
        if locks:
            left.append(("reference.masses",f"the outside of the hair was never measured or compared ({', '.join(locks)})"))
    for name,found in (review.get("masses") or {}).items():
        left += [(f"reference.masses.{name}.{view}",f"overlaps the drawn shape by only {f['overlap']:.0%}. Fix the mass before lines and gloss")
                 for view,f in found.items() if f["overlap"]<.5]
    off = {}
    for view,found in (review.get("outline") or {}).items():
        for f in found["places"]:
            off.setdefault(f["part"] or "figure",[]).append(f"{view} {f['kind']} at {f['at']}")
    left += [(name,"outline: "+", ".join(where[:4])) for name,where in off.items()]
    seen = set()
    for view,found in (review.get("fidelity") or {}).items():
        for f in found["blank"]:
            if f["part"] not in seen:
                seen.add(f["part"])
                left.append((f["part"],f"{view}: shows {f['shows']:.0%} of the drawn lines and patterns"))
    return [dict(step=k,why=w) for k,w in left if k not in approved]
