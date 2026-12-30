"""Surfaces from values. A part is given by its axis, the half width of its section at every height and in every direction, and the lines at which it begins and
ends as they are seen from in front and from behind. Whether a value was measured or estimated makes no difference here, and nothing here looks at the drawing."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as nd

import mesh
import solid


def directions(count):
    """Around the axis, beginning in front. x goes with the sine, z with the cosine."""
    t = np.arange(count)*2*np.pi/count; return np.sin(t),np.cos(t)


def section(half_x, half_z, count):
    """The radius of an oval in every direction, for every height."""
    s,c = directions(count); return 1/np.sqrt((s/half_x[:,None])**2+(c/half_z[:,None])**2)


def frame(left, right, back, front, count):
    """How far one can go from the axis in every direction and stay between these four sides, given for every height."""
    s,c = directions(count); side = np.where(s>=0,right[:,None],left[:,None]); end = np.where(c>=0,front[:,None],back[:,None])
    return np.minimum(side/np.maximum(abs(s),1e-6),end/np.maximum(abs(c),1e-6))


def holding(points, ys, cx, cz, count):
    """The least radius that goes around all of these points, for every height and direction. 0 where there are none."""
    i = np.rint(points[:,1]-ys[0]).astype(int); ok = (i>=0)&(i<len(ys)); p,i = points[ok],i[ok]; dx,dz = p[:,0]-cx[i],p[:,2]-cz[i]
    j = np.rint(np.arctan2(dx,dz)/(2*np.pi)*count).astype(int)%count; out = np.zeros((len(ys),count)); np.maximum.at(out,(i,j),np.hypot(dx,dz)); return out


def first_out(volume, ys, cx, cz, count):
    """Where a solid that one meets on the way from the axis outward ends again, for every height and direction. Where one meets none it goes on as at the nearest height that has it."""
    s,c = directions(count); shape = volume.v.shape; far = np.arange(0,np.hypot(shape[1],shape[2])*volume.h,volume.h/2); out = np.zeros((len(ys),count))
    for i,y in enumerate(ys):
        p = np.stack([cx[i]+far[:,None]*s,np.full((len(far),count),y),cz[i]+far[:,None]*c],-1); full = np.r_[volume.at(p)>.5,np.zeros((1,count),bool)]; met = np.maximum.accumulate(full,0); out[i] = np.where(met[-1],far[np.maximum((met&~full).argmax(0)-1,0)],np.nan)
    j = nd.distance_transform_edt(np.isnan(out),sampling=(1,len(ys)*count),return_distances=False,return_indices=True); return out[tuple(j)]


def settled(first, last, line, far):
    """A line from the first and last row it can be at in every column. Where it is not hidden the two are the same, and in between it runs from one such column to the next.
    far: which of the two is the further one, for a part whose end is hidden in all columns."""
    a,b = np.asarray(first,float),np.asarray(last,float); known = a==b; x = np.arange(len(a)); q = np.clip(np.interp(x,x[known],a[known]),a,b) if known.any() else (a,b)[far]
    return nd.gaussian_filter1d(q,line,mode="nearest")


def line_at(form, key, p):
    """The height of a line where these points are. From in front one sees where the front half ends, from behind where the back half does. At the sides the one goes over into the other.
    half, blur: how far the section goes to the sides at every height, and how far a line is smoothed. Where the outline turns away, a column ends at the outline and not at the end of the part. There the columns further in tell it."""
    c,z = np.interp(p[:,1],form["ys"],form["cx"]),p[:,2]-np.interp(p[:,1],form["ys"],form["cz"]); x = p[:,0]-c; t = (1+z/np.maximum(np.hypot(x,z),1e-6))/2; t = t*t*(3-2*t)
    most = np.maximum(np.interp(p[:,1],form["ys"],form["half"])-form["blur"],0); u = c+np.clip(x,-most,most); out = t*np.interp(u,*form[key]["front"])+(1-t)*np.interp(u,*form[key]["back"])
    if "within" in form:
        # What is wound around another part, and held between it and what grows from it, ends where that part ends.
        lo,hi = form["within"]; i = np.arctan2(p[:,0]-np.interp(p[:,1],form["ys"],form["cx"]),p[:,2]-np.interp(p[:,1],form["ys"],form["cz"]))/(2*np.pi)%1*len(lo); turn = np.arange(len(lo)+1); out = np.clip(out,np.interp(i,turn,np.r_[lo,lo[0]]),np.interp(i,turn,np.r_[hi,hi[0]]))
    return out


def toward(points, ys, cx, cz, count):
    """The number of the direction in which each point lies from the axis."""
    return np.rint(np.arctan2(points[:,0]-np.interp(points[:,1],ys,cx),points[:,2]-np.interp(points[:,1],ys,cz))/(2*np.pi)*count).astype(int)%count


def extent(points, ys, cx, cz, count):
    """The first and the last height at which a surface goes around the axis, for every direction."""
    j = toward(points,ys,cx,cz,count)
    lo,hi = np.full(count,np.inf),np.full(count,-np.inf); np.minimum.at(lo,j,points[:,1]); np.maximum.at(hi,j,points[:,1]); have = np.isfinite(lo); i = np.arange(count)
    return tuple(np.interp(i,i[have],q[have],period=count) for q in (lo,hi))


def depth(form, volume):
    """How deep every cell of a volume lies inside of the part."""
    ys,r = form["ys"],form["radius"]; Y,Z,X = volume.line(1),volume.line(2),volume.line(0); out = np.full(volume.v.shape,-np.inf,np.float32)
    for i in np.flatnonzero((Y>=ys[0])&(Y<=ys[-1])):
        x,z = np.meshgrid(X-np.interp(Y[i],ys,form["cx"]),Z-np.interp(Y[i],ys,form["cz"])); t = (np.arctan2(x,z)/(2*np.pi)%1)*r.shape[1]
        out[i] = nd.map_coordinates(r,[np.full(t.shape,Y[i]-ys[0]),t],order=1,mode="grid-wrap")-np.hypot(x,z)
        p = np.stack([x.ravel()+np.interp(Y[i],ys,form["cx"]),np.full(x.size,Y[i]),z.ravel()+np.interp(Y[i],ys,form["cz"])],1); out[i] = np.minimum(out[i],np.minimum(Y[i]-line_at(form,"begin",p),line_at(form,"end",p)-Y[i]).reshape(x.shape))
    return out


def around(form):
    """The surface of a part that goes around its axis. form: ys, cx, cz, radius (heights x directions), begin and end: per view the line over the columns x."""
    ys,cx,cz,radius = (np.asarray(form[k],float) for k in ("ys","cx","cz","radius")); s,c = directions(radius.shape[1])
    X,Z = cx[:,None]+radius*s,cz[:,None]+radius*c; p = np.stack([X,np.broadcast_to(ys[:,None],X.shape),Z],-1)
    down = np.gradient(p,axis=0); along = (np.roll(p,-1,1)-np.roll(p,1,1))/2; n = np.cross(down,along); n = solid.unit(n); n *= np.where((n[...,0]*s+n[...,2]*c).sum()<0,-1,1)
    h,w = X.shape; a = (np.arange(h-1)[:,None]*w+np.arange(w)).ravel(); b = (np.arange(h-1)[:,None]*w+(np.arange(w)+1)%w).ravel(); f = np.vstack([np.stack([a,b,a+w],1),np.stack([b,b+w,a+w],1)])
    m = dict(p=p.reshape(-1,3),n=n.reshape(-1,3),f=f); q = m["p"]
    return mesh.ends(m,np.minimum(q[:,1]-line_at(form,"begin",q),line_at(form,"end",q)-q[:,1]))
