"""From measured hair to the hair parts of a design. Every length is measured or follows from the parts beneath."""
import copy

import numpy as np

from .character_shapes import domed
from .masses import core, simplify
from .strands import SPREAD

PER_POINT = ("path","width","depth")


def table(rows):
    """Sections at every height."""
    r = np.array([q[:5] for q in rows],float)
    ys = np.arange(np.ceil(r[0,0]),np.floor(r[-1,0])+1)
    return np.column_stack([ys,*(np.interp(ys,r[:,0],r[:,k]) for k in range(1,5))])


def rear_edge(mask, origin, facing, scale=1):
    """{height: depth} of the rear edge of what a side view shows, such as the face, the ear, the neck and the clothes."""
    return {int(y):float(facing*((np.flatnonzero(mask[y])[-1 if facing<0 else 0])-origin)/scale)
            for y in np.flatnonzero(mask.any(1))}


def enclose(t, q, room, exponent=2, n=72):
    """Grow sections t until the sections q of the head lie inside them, but not in front, where the face is open."""
    a = np.linspace(0,2*np.pi,n,endpoint=False)
    c,s = (np.sign(f(a))*np.abs(f(a))**(2/exponent) for f in (np.cos,np.sin))
    both,i,j = np.intersect1d(t[:,0],q[:,0],return_indices=True)
    l,r,b = np.minimum(t[i,1],q[j,1]-room),np.maximum(t[i,2],q[j,2]+room),np.minimum(t[i,3],q[j,3]-room)
    f = t[i,4]
    x = ((q[j,1]+q[j,2])/2)[:,None]+((q[j,2]-q[j,1])/2+room)[:,None]*c
    z = ((q[j,3]+q[j,4])/2)[:,None]+((q[j,4]-q[j,3])/2+room)[:,None]*s
    mx,w,mz,h = (l+r)/2,(r-l)/2,(b+f)/2,(f-b)/2
    far = np.hypot((x-mx[:,None])/w[:,None],(z-mz[:,None])/h[:,None])
    k = np.maximum(np.where(z<=mz[:,None],far,0).max(1),1)
    t[i,1:4] = np.column_stack([mx-w*k,mx+w*k,mz-h*k])


def body(rows, over, step, beneath=()):
    """The closed body of the hair.

    It encloses every part in over (sides and back), caps its front edge at the skull surface so front bangs
    do not bulge the mass out over the forehead, and below the skull keeps behind what the side views show
    beneath it. Opening the face, ear and neck is done by cut masks from the measured beneath views, so the
    skull behind the ear stays covered."""
    t = table(rows)
    all_over = [(table(domed(p,p["rows"])),SPREAD*(step+p.get("step",step)),p.get("exponent",2)) for p in over]
    skull = all_over[1:] if len(all_over)>1 else all_over
    skull_lo = min(q[0,0] for q,_,_ in skull)
    skull_hi = max(q[-1,0] for q,_,_ in skull)
    top_cap = max(q[0,4]+room for q,room,_ in skull if q[0,0]==skull_lo)
    min_thick = 2*SPREAD*step
    for p_tbl,room,exp in all_over:
        enclose(t,p_tbl,room,exp)
    for i,y in enumerate(t[:,0]):
        if y<=skull_hi:
            caps = [np.interp(y,q[:,0],q[:,4])+room for q,room,_ in skull if q[0,0]<=y<=q[-1,0]]
            cap = max(caps) if caps else top_cap
            t[i,4] = max(min(t[i,4],cap),t[i,3]+min_thick)
        else:
            yi = int(y)
            edges = [e[yi] for e in beneath if yi in e]
            if edges:
                t[i,4] = max(min(t[i,4],*edges),t[i,3]+min_thick)
    return np.round(t[simplify(t,SPREAD*step/2)],2).tolist()


def back_bottoms(hair_mask, figure_mask, origin, cx, scale=1):
    """Per-column bottom height of the contiguous back hair mass, plus the overall max height.

    Returns (max_y, end_fn) where end_fn(design_x) returns the measured local bottom height at that x
    (falling back to max_y outside the core columns)."""
    solid = core(hair_mask,figure_mask) if figure_mask is not None else hair_mask
    ys,xs = np.nonzero(solid)
    if not len(ys):
        return None,lambda _x: 0.
    max_y = int(ys.max())
    col_bottom = {}
    for ix in np.unique(xs):
        col_bottom[int(ix)] = int(np.flatnonzero(solid[:,ix])[-1])
    def end_at(design_x):
        ix = int(round(origin+(cx-design_x)*scale))
        return float(col_bottom.get(ix,max_y))
    return max_y,end_at


def choose(groups, end):
    """The locks to add to a body that ends at the height end (a number or a callable end(x)).

    Front locks and those that end higher stay whole. Of the others the drawing on the body shows the upper part, so
    only the tip is built. Its root lies one lock width inside the body. Returns whole locks, tips, and a line for each
    one left out."""
    end_at = end if callable(end) else (lambda _x,e=float(end): e)
    whole,tips,notes = {},{},[]
    for name,locks in groups:
        for n,lock in enumerate(locks):
            lock = copy.deepcopy(lock)
            path,width = lock["path"],lock["width"]
            k = len(path)
            if lock.get("side") is None:
                whole.setdefault(name,[]).append(lock)
                continue
            tip_idx = int(np.argmax([q[1] for q in path]))
            local_end = end_at(path[tip_idx][0])
            if max(q[1] for q in path)+np.mean(width)/2>=local_end:
                inside = [i for i,q in enumerate(path) if q[1]<=end_at(q[0])-width[i]]
                start = max(0,min(inside[-1] if inside else 0,k-3))
                for key in PER_POINT:
                    if isinstance(lock.get(key),list) and len(lock[key])==k:
                        lock[key] = lock[key][start:]
                lock.pop("hidden",None)
                tips.setdefault(name,[]).append(lock)
            elif lock["side"]=="back":
                notes.append(f"{name}[{n}]: ends on the body, so the drawing on the body shows it")
            else:
                whole.setdefault(name,[]).append(lock)
    return whole,tips,notes
