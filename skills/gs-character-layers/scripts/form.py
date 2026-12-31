"""Lines and frames around an axis, from values. A part is given by its axis, the half width of its section at every height and in every direction, and the lines at which it begins and
ends as they are seen from in front and from behind. Whether a value was measured or estimated makes no difference here, and nothing here looks at the drawing."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as nd

import mesh
import solid
from shape import beside # How much further places lie from a limb than from its neighbours.


def directions(count):
    """Around the axis, beginning in front. x goes with the sine, z with the cosine."""
    t = np.arange(count)*2*np.pi/count; return np.sin(t),np.cos(t)


def frame(left, right, back, front, count):
    """How far one can go from the axis in every direction and stay between these four sides, given for every height."""
    s,c = directions(count); return 1/(np.max([k/np.maximum(q,1e-6)[:,None] for k,q in ((-s,left),(s,right),(-c,back),(c,front))],0)+0.) # Without the sum a side that is open would give a zero with a minus sign.


def settled(first, last, line, far):
    """A line from the first and last row it can be at in every column. Where it is not hidden the two are the same, and in between it runs from one such column to the next.
    far: which of the two is the further one, for a part whose end is hidden in all columns."""
    a,b = np.asarray(first,float),np.asarray(last,float); known = a==b; x = np.arange(len(a)); q = np.clip(np.interp(x,x[known],a[known]),a,b) if known.any() else (a,b)[far]
    return nd.gaussian_filter1d(q,line,mode="nearest")


def line_at(form, key, p):
    """The height of a line where these points are. From in front one sees where the front half ends, from behind where the back half does. At the sides the one goes over into the other.
    half, blur: how far the section goes to the sides at every height, and how far a line is smoothed. Where the outline turns away, a column ends at the outline and not at the end of the part. There the columns further in tell it.
    within: the first and last height in every direction. What is wound around another part, and held between it and what grows from it, ends where that part ends."""
    ys = form["ys"]; c,z = np.interp(p[:,1],ys,form["cx"]),p[:,2]-np.interp(p[:,1],ys,form["cz"]); x = p[:,0]-c; t = (1+z/np.maximum(np.hypot(x,z),1e-6))/2; t = t*t*(3-2*t)
    most = np.maximum(np.interp(p[:,1],ys,form["half"])-form["blur"],0); u = c+np.clip(x,-most,most); out = t*np.interp(u,*form[key]["front"])+(1-t)*np.interp(u,*form[key]["back"])
    lo,hi = form.get("within",(ys[:1]-1,ys[-1:]+1)); i = np.arctan2(x,z)/(2*np.pi)%1*len(lo); turn = np.arange(len(lo)+1); return np.clip(out,np.interp(i,turn,np.r_[lo,lo[0]]),np.interp(i,turn,np.r_[hi,hi[0]]))


def toward(points, ys, cx, cz, count):
    """The number of the direction in which each point lies from the axis."""
    return np.rint(np.arctan2(points[:,0]-np.interp(points[:,1],ys,cx),points[:,2]-np.interp(points[:,1],ys,cz))/(2*np.pi)*count).astype(int)%count


def extent(points, ys, cx, cz, count):
    """The first and the last height at which a surface goes around the axis, for every direction."""
    j = toward(points,ys,cx,cz,count)
    lo,hi = np.full(count,np.inf),np.full(count,-np.inf); np.minimum.at(lo,j,points[:,1]); np.maximum.at(hi,j,points[:,1]); have = np.isfinite(lo); i = np.arange(count)
    return tuple(np.interp(i,i[have],q[have],period=count) for q in (lo,hi))


# ---- stacks of ovals, and surfaces


def rows_of(ys, strip):
    """The rows of one stack of ovals, and its left, right, back and front there. strip: (first row, last row, left, right, first row, last row, back, front)."""
    a,b,x0,x1,c,d,z0,z1 = strip; m = slice(int(max(min(a,c)-ys[0],0)),int(max(b,d)-ys[0])+1); return [q[m] for q in (ys,x0,x1,z0,z1)]


def across_stack(ys, strips, view, a, rows, sign):
    """How far toward the viewer a stack of ovals reaches at places of a view: a across, on these rows. Nothing (nan) beside it."""
    out = [np.full(len(a),np.nan)]
    for q in strips:
        y,*sides = rows_of(ys,q); at = [np.interp(rows,y,k,left=np.nan,right=np.nan) for k in sides]; (l,r),(back,front) = (at[k:k+2] for k in (solid.ALONG[view],solid.INTO[view])); u = (a-(l+r)/2)/np.maximum((r-l)/2,.5)
        with np.errstate(invalid="ignore"): out.append(sign*(back+front)/2+(front-back)/2*np.sqrt(1-u*u))
    return sign*np.fmax.reduce(out)


def refined(m, size): return mesh.refine(m,size)
def calm(m, width): return mesh.calm(m,width)


def rim_place(t, plan):
    """Where in the plan these angles lie."""
    cx,hx,zm,zf,zb = plan; s = np.sin(t); return cx+hx*np.cos(t),zm+np.maximum(s,0)*(zf-zm)+np.minimum(s,0)*(zm-zb)


def rim_curve(plan, y, line):
    """Evaluate the ellipse and smooth over one drawn line at its actual spacing."""
    x,z = rim_place(np.arange(len(y))*2*np.pi/len(y),plan)
    each = np.hypot(x-np.roll(x,1),z-np.roll(z,1)).mean(); return np.c_[x,nd.gaussian_filter1d(y,line/each,mode="wrap"),z]


def side_heights(plan, tips, count):
    """Only the side was drawn. Both lateral ends lie on the line through its tips, at the root depth."""
    cx,hx,deep,zf,zb = plan; high,low = tips; side = float(np.interp(deep,[zb,zf],[low,high]))
    at = np.r_[cx-hx,np.arange(int(np.rint(2*hx)))+.5+cx-hx,cx+hx]; x,_ = rim_place(np.arange(count)*2*np.pi/count,plan)
    y = np.full(len(at),np.nan); y[[0,-1]] = side
    return np.hstack([np.interp(q,at,solid.fill_gaps(at,y,np.isfinite(y),[(cx,tip)])) for q,tip in zip(np.split(x,2),tips)])


def plate_edge(rule, mid):
    """Substitute the root centre into the inferred edge equations."""
    across = np.array(rule["across"])+mid[0]*rule["follow_x"]; zb,zf = np.array(rule["depth"])+mid[2]*rule["follow_z"]
    plan = ((across[0]+across[1])/2,np.ptp(across)/2,float(mid[2]),zf,zb)
    heights = dict(profile=lambda:rule["heights"],side=lambda:side_heights(plan,rule["tips"],rule["count"]))[rule["curve"]]()
    outer = rim_curve(plan,heights,rule["line"]); k = np.linspace(*across,len(outer)); lines_ = np.split(outer,2)
    t_ = np.minimum(*(np.interp(k,*(q[np.argsort(q[:,0])][:,:2].T)) for q in lines_))
    def unlimited():
        z = np.arange(zb+.5,zf); return z,np.full(len(z),np.inf)
    top = dict(profile=lambda:rule["top"],unlimited=unlimited)[rule["limit"]]()
    return dict(rim=outer,top=top,outline=(k,t_))
