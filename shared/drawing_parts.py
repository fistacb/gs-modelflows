"""Read parts out of a drawing. A person or an agent marks each part with a short stroke; everything else is measured.

Every pixel goes to the stroke it can be reached from with the least change of color, so borders fall on color edges.
"""
import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


# Strokes under this name mark scenery behind the figure. It becomes background.
SCENERY = "background"


def lab(image):
    c = np.asarray(image,float)[...,:3]/255
    c = np.where(c>.04045,((c+.055)/1.055)**2.4,c/12.92)
    xyz = c@np.array([[.4124,.3576,.1805],[.2126,.7152,.0722],[.0193,.1192,.9505]]).T/[.9505,1,1.089]
    f = np.where(xyz>.008856,np.cbrt(xyz),7.787*xyz+16/116)
    return np.stack([116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])],-1)


def draw(points, shape):
    """Pixels under a stroke."""
    p = np.atleast_2d(np.asarray(points,float))
    if p.shape[1]!=2 or not np.isfinite(p).all():
        raise ValueError("A stroke is a list of [x, y]")
    line = [p[:1]]+[np.linspace(a,b,int(np.ceil(np.abs(b-a).max()))+1) for a,b in zip(p,p[1:])]
    x,y = np.rint(np.concatenate(line)).astype(int).T
    if x.min()<0 or y.min()<0 or x.max()>=shape[1] or y.max()>=shape[0]:
        raise ValueError("A stroke leaves the image")
    return y,x


def divide(image, solid, strokes):
    """Label map: 0 outside the figure, then 1.. in the order of strokes."""
    color = nd.median_filter(lab(image),size=(3,3,1))
    h,w = solid.shape
    ids = np.arange(h*w).reshape(h,w)
    a,b,cost = [],[],[]
    for p,q in ((np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1],np.s_[1:])):
        both = solid[p]&solid[q]
        a.append(ids[p][both]); b.append(ids[q][both])
        cost.append(np.linalg.norm(color[p]-color[q],axis=-1)[both])
    a,b,cost = map(np.concatenate,(a,b,cost))
    # The usual difference between neighbours is texture. It also makes equal colors split halfway.
    cost = cost+max(np.median(cost),1e-3)
    graph = coo_matrix((cost,(a,b)),shape=(h*w,h*w)).tocsr()
    owner = np.zeros(h*w,int)
    off = []
    for n,(name,part) in enumerate(strokes.items(),1):
        for line in part:
            y,x = draw(line,solid.shape)
            keep = solid[y,x]
            if not keep.any():
                off.append(f"{name} {[[round(float(v)) for v in q] for q in np.atleast_2d(line)]}")
            owner[ids[y[keep],x[keep]]] = n
    if off:
        raise ValueError("strokes that miss the figure: "+", ".join(off))
    seeds = np.flatnonzero(owner)
    far,_,source = dijkstra(graph,directed=False,indices=seeds,min_only=True,return_predecessors=True)
    label = np.zeros(h*w,int)
    ok = np.isfinite(far)&solid.ravel()
    label[ok] = owner[source[ok]]
    return label.reshape(h,w)


def spans(label, n):
    """Per height: left and right edge of a part and what lies beyond each (0 is the background)."""
    out = {}
    for y in np.flatnonzero((label==n).any(1)):
        x = np.flatnonzero(label[y]==n)
        l,r = int(x[0]),int(x[-1])
        out[int(y)] = (l,r,int(label[y,l-1]) if l else 0,int(label[y,r+1]) if r+1<label.shape[1] else 0)
    return out


def simplify(table, tolerance):
    """Fewest heights whose straight connections stay within tolerance of every measured edge."""
    keep = [0,len(table)-1]
    todo = [(0,len(table)-1)]
    while todo:
        a,b = todo.pop()
        if b-a<2:
            continue
        t = ((table[a:b+1,0]-table[a,0])/(table[b,0]-table[a,0]))[:,None]
        off = np.nanmax(np.abs(table[a:b+1,1:]-(table[a,1:]*(1-t)+table[b,1:]*t)),axis=1)
        i = int(off.argmax())
        if off[i]>tolerance:
            keep.append(a+i); todo += [(a,a+i),(a+i,b)]
    if len(keep)<3:
        keep.append(len(table)//2)
    return sorted(set(keep))


def edges(found, names, least=3):
    """Ranges where another part, not the background, ends this one. The true edge may lie hidden below it."""
    out = []
    for side,k in (("left",2),("right",3)):
        run = None
        for y,s in sorted(found.items())+[(None,None)]:
            n = s[k] if s else 0
            if run and (y is None or n!=run[0]):
                if run[0] and run[2]-run[1]+1>=least:
                    out.append(dict(side=side,y=[run[1],run[2]],by=names[run[0]-1]))
                run = None
            if y is not None:
                run = [n,run[1] if run else y,y]
    return out


def strangers(image, label, strokes, share=.002):
    """Patches whose color none of their part's strokes touches: most likely a part nobody marked."""
    color = nd.median_filter(lab(image),size=(3,3,1))
    off = np.zeros(label.shape)
    for n,part in enumerate(strokes.values(),1):
        own = np.concatenate([color[draw(line,label.shape)] for line in part])
        own = own[np.linspace(0,len(own)-1,min(len(own),60)).astype(int)]
        mask = label==n
        off[mask] = np.linalg.norm(color[mask][:,None]-own[None],axis=2).min(1)
    inside = label>0
    # Compared with how far this drawing's pixels usually are from their strokes, so texture does not count.
    odd = nd.binary_opening(off>5*np.median(off[inside]),iterations=2)
    out = []
    blobs,count = nd.label(odd)
    for i,box in enumerate(nd.find_objects(blobs),1):
        size = int((blobs==i).sum())
        if size<share*inside.sum():
            continue
        y,x = nd.center_of_mass(blobs==i)
        out.append(dict(part=list(strokes)[np.bincount(label[blobs==i]).argmax()-1],at=[round(x),round(y)],pixels=size))
    return sorted(out,key=lambda o:-o["pixels"])


def seen(ys, value, beyond, right=False):
    """An edge below another part is a guess. Bridge it from the heights where the background shows it."""
    free = beyond==0
    if free.sum()<3:
        return value
    guess = np.interp(ys,ys[free],value[free])
    # Occlusion can extend a part, never erase its observed pixels.
    return (np.maximum if right else np.minimum)(value,guess)


def visible_runs(mask):
    """Lossless horizontal runs. Adjacent runs need not belong to a single solid."""
    y,x = np.nonzero(np.diff(np.pad(mask,((0,0),(1,1))),axis=1))
    return np.column_stack((y[::2],x[::2],x[1::2])).tolist()


def upright(labels, views, names, along, tolerance=1.):
    """Measure a leaning solid as if it stood straight: rows and the rotate that leans them back.

    The lean is the slope of the part `along`, such as a brim, in the side view.
    """
    side = views["side"]
    index = {v:list(views[v]["strokes"]) for v in ("front","side")}
    def merged(v):
        ids = [index[v].index(n)+1 for n in names if n in index[v]]
        return np.where(np.isin(labels[v],ids),ids[0],labels[v]),ids[0]
    y,x = np.nonzero(labels["side"]==index["side"].index(along)+1)
    z = (x-side["origin"])*side["facing"]
    way = np.linalg.eigh(np.cov(z,y))[1][:,-1]
    slope = np.arctan2(-way[1]*np.sign(way[0]),abs(way[0]))
    py,pz = y.mean(),z.mean()
    label,n = merged("side")
    h = int(np.hypot(*label.shape))
    v,w = np.mgrid[-h:h+1,-h:h+1]
    # Upright (v, w) goes back to the drawing by the same turn the model gets.
    yy = np.round(py+v*np.cos(slope)-w*np.sin(slope)).astype(int)
    xx = np.round(side["origin"]+side["facing"]*(pz+v*np.sin(slope)+w*np.cos(slope))).astype(int)
    ok = (yy>=0)&(yy<label.shape[0])&(xx>=0)&(xx<label.shape[1])
    turned = np.zeros(v.shape,int)
    turned[ok] = label[yy[ok],xx[ok]]
    found = spans(turned,n)
    ys = np.array(sorted(found))
    raw = np.array([found[q] for q in ys],float)
    back,front = seen(ys,raw[:,0],raw[:,2])-h,seen(ys,raw[:,1]+1,raw[:,3],True)-h
    ys = ys-h
    # Each ring is widest at its middle depth, so the front view shows its width at that height.
    label,n = merged("front")
    found = spans(label,n)
    fy = np.array(sorted(found))
    raw = np.array([found[q] for q in fy],float)
    middle = py+ys*np.cos(slope)-(back+front)/2*np.sin(slope)
    left = np.interp(middle,fy,seen(fy,raw[:,0],raw[:,2]))
    right = np.interp(middle,fy,seen(fy,raw[:,1]+1,raw[:,3],True))
    table = np.c_[ys+py,left,right,back+pz,front+pz]
    center = (left[-1]+right[-1])/2
    return dict(rows=np.round(table[simplify(table,tolerance)],1).tolist(),
                rotate=dict(pivot=np.round([center,py,pz],1).tolist(),degrees=[round(float(np.degrees(slope)),1),0,0]))


def read(image, solids, views, tolerance=1.):
    """views: {front: {strokes}, side: {strokes, origin, facing}}. Returns labels per view and measured parts."""
    labels = {v:divide(image,solids[v],spec["strokes"]) for v,spec in views.items()}
    for v,spec in views.items():
        if SCENERY in spec["strokes"]:
            labels[v][labels[v]==list(spec["strokes"]).index(SCENERY)+1] = 0
    found = {v:{n:spans(labels[v],i) for i,n in enumerate(spec["strokes"],1)} for v,spec in views.items()}
    parts = {}
    for name in dict.fromkeys(n for spec in views.values() for n in spec["strokes"] if n!=SCENERY):
        entry = parts[name] = {}
        for v,spec in views.items():
            if name not in spec["strokes"]:
                continue
            names = list(spec["strokes"])
            pixels = labels[v]==names.index(name)+1
            entry.setdefault("visible",{})[v] = visible_runs(pixels)
            if v=="back" and "origin" in spec and "origin" in views.get("front",{}):
                entry["back_axis"] = spec["origin"]+views["front"]["origin"]
            if v=="side":
                entry["side_axis"] = [spec["origin"],spec["facing"]]
            mask = nd.binary_erosion(pixels)
            if mask.any():
                own = np.asarray(image)[mask][:,:3].astype(float)
                tone = own.mean(1)
                # The brighter half is the material without the shadows the model adds by itself.
                for key,some in (("color",own),("lit",own[tone>=np.median(tone)])):
                    entry.setdefault(key,{})[v] = "%02x%02x%02x"%tuple(np.median(some,axis=0).astype(int))
            hidden = edges(found[v][name],names)
            if hidden:
                entry.setdefault("hidden",{})[v] = hidden
        front,side = (found.get(v,{}).get(name) for v in ("front","side"))
        if not front:
            continue
        ys = np.array(sorted(front))
        raw = np.array([front[y] for y in ys],float)
        table = np.c_[ys,seen(ys,raw[:,0],raw[:,2]),seen(ys,raw[:,1]+1,raw[:,3],True)]
        if side:
            spec,sy = views["side"],np.array(sorted(side))
            raw = np.array([side[y] for y in sy],float)
            z = np.c_[seen(sy,raw[:,0],raw[:,2]),seen(sy,raw[:,1]+1,raw[:,3],True)]
            z = (z-spec["origin"])*spec["facing"]
            z.sort(axis=1)
            both = (ys>=sy[0])&(ys<=sy[-1])
            entry["depth_measured"] = [int(max(ys[0],sy[0])),int(min(ys[-1],sy[-1]))] if both.any() else None
            table = np.c_[table,np.interp(ys,sy,z[:,0]),np.interp(ys,sy,z[:,1])]
        entry["rows"] = np.round(table[simplify(table,tolerance)],1).tolist()
    return labels,parts


def trace(mask, path, points=6, beside=None, tuck=.35):
    """Center line and width of a long thin area, from a line drawn roughly along its middle.

    beside marks the other locks. A lock goes on below its neighbour, by the share tuck of its half width,
    because areas that only touch in the drawing would leave a gap in the solid."""
    p = np.asarray(path,float)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<2 or not np.isfinite(p).all():
        raise ValueError("A lock needs a path of two or more [x, y]")
    s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    if (np.diff(s)<=0).any():
        raise ValueError("Repeated path point")
    dense = np.linspace(0,s[-1],max(int(s[-1]*2),points*4))
    line = CubicSpline(s,p,axis=0,bc_type="natural")(dense) if len(p)>2 else p[0]+(p[1]-p[0])*(dense/s[-1])[:,None]
    along = np.gradient(line,axis=0)
    along /= np.linalg.norm(along,axis=1)[:,None]
    across = np.c_[-along[:,1],along[:,0]]
    # No lock is wider than it is long.
    step = np.arange(0,s[-1]/2,.25)
    edge,under = [],[]
    for sign in (-1,1):
        at = line[:,None]+sign*step[None,:,None]*across[:,None]
        inside = nd.map_coordinates(mask.astype(float),[at[...,1],at[...,0]],order=1)>.5
        inside[:,0] = True
        found = np.where(inside.all(1),np.nan,step[np.argmin(inside,axis=1)])
        edge.append(found)
        if beside is None:
            under.append(np.zeros(len(line)))
            continue
        past = line+sign*(np.nan_to_num(found)+1.5)[:,None]*across
        under.append(nd.map_coordinates(beside.astype(float),[past[:,1],past[:,0]],order=0))
    a,b = edge
    # Where another lock crosses, the edge jumps. The usual value nearby bridges it.
    near = max(3,len(dense)//points|1)
    def calm(v):
        ok = np.isfinite(v)
        if not ok.any():
            raise ValueError("The line does not follow an area of its own: check the path, or mark its neighbours")
        v = np.interp(np.arange(len(v)),np.flatnonzero(ok),v[ok])
        v = nd.median_filter(v,size=near,mode="nearest")
        # A tip only gets thinner. Growth there is a neighbour of the same color.
        last = len(v)*3//4
        v[last:] = np.minimum.accumulate(v[last:])
        return nd.gaussian_filter1d(v,near/4,mode="nearest")
    a,b = calm(a),calm(b)
    a,b = (v*(1+tuck*nd.gaussian_filter1d(nd.median_filter(u,size=near,mode="nearest"),near/4,mode="nearest")) for v,u in zip((a,b),under))
    # A wide lock does not bend within its own width. More points than that would turn uneven edges into a wavy line.
    points = int(np.clip(round(s[-1]/max(np.median(a+b),1))+2,3,points))
    at = np.linspace(0,len(dense)-1,points).round().astype(int)
    center = line+((b-a)/2)[:,None]*across
    return center[at],np.maximum((a+b)[at],.5)
