"""Shapes as formulas. A part is a dict of numbers and arrays, q["kind"] says which shape it is, and out says how far places lie outside of it.
Nothing here is drawn or filled: whoever needs to know where a part ends asks its formula.

Coordinates are those of solid.py: X to the right from the middle of the front view, Y down, Z toward the viewer, in pixels of the drawing.
"""
from __future__ import annotations
import functools
import numpy as np
from scipy import ndimage as nd

import solid

FAR = 1e6 # Stands for a part that goes on without an end, in pixels. A table can be read between two such places, which it cannot with infinity.
NEAR = 8. # Up to this many pixels from a surface the distance to it is worked out as one. Further away only its sign and its order count.


# ---- tables

def directions(count):
    """Around the axis, beginning in front. x goes with the sine, z with the cosine."""
    t = np.arange(count)*2*np.pi/count; return np.sin(t),np.cos(t)


def corners(shape, i, j, wrap):
    """The four places of a table around row i and column j, and how far these lie on from the first of them. Past its ends a table stays as it is at the end. wrap: its last column is next to the first."""
    a,b = shape; i = np.clip(i,0,a-1); i0 = np.minimum(i.astype(int),max(a-2,0)); i1 = np.minimum(i0+1,a-1); j = j if wrap else np.clip(j,0,b-1); j0 = np.floor(j).astype(int); t = j-j0; j0,j1 = (q%b if wrap else np.minimum(q,b-1) for q in (j0,j0+1))
    return (i0*b+j0,i0*b+j1,i1*b+j0,i1*b+j1),i-i0,t


def read(table, at):
    """A table between its places, joined in straight lines, and how much it grows from one row and from one column to the next. at: from corners."""
    (a,b,c,d),s,t = at; flat = np.asarray(table,float).ravel(); a,b,c,d = (flat.take(k) for k in (a,b,c,d)); first,last = a+(b-a)*t,c+(d-c)*t
    return first+(last-first)*s,last-first,(b-a)*(1-s)+(d-c)*s


def place(view, origin, facing, p):
    """Row and column of places in the tables of a view. The same as solid.Views.place, for a value that carries its own origin and facing."""
    way = dict(front=1,back=-1,side=facing)[view]; return p[:,1]-.5,origin+way*p[:,solid.ALONG[view]]-.5


# ---- how far a place lies outside of a part

def out(q, p):
    """How far places lie outside of a part, in pixels: positive outside, negative inside, 0 on its surface. Near the surface it is the distance to it."""
    p = np.asarray(p,float); return KINDS[q["kind"]](q,p.reshape(-1,3)).reshape(p.shape[:-1])


def out_sheet(q, p):
    """What goes around an axis: between its inner and its outer radius, where something of it is left, and between its first and its last row."""
    ys = q["ys"]; rows,count = q["radius"].shape; index = np.arange(rows)
    def around(p):
        """The columns of the tables at places, how far these lie from the axis and in which direction, and how much the axis leans there."""
        i = np.interp(p[:,1],ys,index); k = np.minimum(i.astype(int),rows-2); s = i-k; high = np.diff(ys)[k]; (cx,dx),(cz,dz) = ((c[k]+np.diff(c)[k]*s,np.diff(c)[k]/high) for c in (q["cx"],q["cz"])); x,z = p[:,0]-cx,p[:,2]-cz; r = np.hypot(x,z); safe = np.maximum(r,1.)
        return corners((rows,count),i,np.arctan2(x,z)/(2*np.pi)%1*count,True),r,safe,x/safe,z/safe,high,(dx*x+dz*z)/safe,(dx*z-dz*x)/safe
    def off(table, near):
        """The axis can lean and the radius can change with height and direction. The difference of two radii, divided by how fast it changes from place to place, is the distance. And the way that leads out the fastest."""
        at,r,safe,x,z,high,ahead,beside = near; value,down,turn = read(table,at); turn = turn*count/(2*np.pi)/safe; up = -(ahead+down/high-turn*beside); steep = np.sqrt(1+turn**2+up**2); return (r-value)/steep,np.stack([x-turn*z,up,z+turn*x],1)/steep[:,None]
    def far(table):
        """The surface is bent, so the way to it is measured once more from just behind the place where the first guess ends. Where that is still outside by more, as beside an edge at which the radius jumps, the surface is not there, and it is no nearer than that less the way gone."""
        f,n = off(table,here); close = np.flatnonzero(abs(f)<NEAR); a,tiny = f[close],1e-3; p_ = p[close]-n[close]*(a+tiny)[:,None]; y = p_[:,1].copy(); p_[:,1] = np.clip(y,ys[0]+tiny,ys[-1]-tiny); rest = off(table,around(p_))[0]; same = (y==p_[:,1])&(abs(rest)<abs(a)/2+2*tiny)
        f[close] = np.where(same,a+tiny+rest,np.where(a>=0,np.maximum(a,rest-np.linalg.norm(p[close]-p_,axis=1)),a)); return f
    here = around(p); return np.max([far(q["radius"]),*([-far(q["inner"])] if q["inner"].any() else []),-read(q["keep"],here[0])[0],ys[0]-p[:,1],p[:,1]-ys[-1]],0)


@functools.lru_cache(maxsize=16)
def cloth_tree(key):
    """Places all over the middle of the cloth of a plate, so close that the one next to a place tells the distance. key: the values themselves, so the same values are worked out once."""
    from scipy.spatial import cKDTree
    q = {k:np.frombuffer(b).reshape(shape) for k,shape,b in key}; c = float(q["cloth"]); return cKDTree(cloth(q,min(c/4,np.sqrt(c/10))).reshape(-1,3))


def out_plate(q, p):
    """Cloth of even thickness around its middle."""
    key = tuple((k,np.shape(q[k]),np.asarray(q[k],float).tobytes()) for k in ("root","rim","bulge","rise","lift","cloth","ts")); return cloth_tree(key).query(p,workers=-1)[0]-q["cloth"]/2


def out_field(q, p):
    """What one view shows, half of its thickness to both sides of its middle, turned and moved to its place."""
    back = np.linalg.inv(q["turn"]); p = (p-q["move"])@back.T; i,j = place(q["view"],q["origin"],q["facing"],p); at = corners(q["edge"].shape,i,j,False); deep = p[:,solid.INTO[q["view"]]]; (mid,a,b),(half,c,d) = (read(q[k],at) for k in ("mid","half"))
    return np.max([(deep-mid-half)/np.sqrt(1+(a+c)**2+(b+d)**2),(mid-half-deep)/np.sqrt(1+(a-c)**2+(b-d)**2),-read(q["edge"],at)[0]],0)


def out_limb(q, p):
    """The skin around bones, inside of the room that every view leaves it, and above the floor."""
    from shared.bones import field,melt
    limbs,blend = [*q["own"],*q["near"]],q["blend"]; f = np.min([field(l,p) for l in limbs],0); close = abs(f)<4*blend # Further away nothing flows from one limb into the next.
    if close.any(): f[close] = melt(limbs,p[close],blend)
    for view,table,origin,facing in q["rooms"]: i,j = place(view,origin,facing,p); f = larger(f,-read(table,corners(np.shape(table),i,j,False))[0],blend)
    return np.maximum(f,p[:,1]-q["floor"])


@functools.lru_cache(maxsize=32)
def _pchip(u_bytes, w_bytes):
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(np.frombuffer(u_bytes),np.frombuffer(w_bytes))


def share(q, p):
    """How far places lie from the middle of the head, as a share of the way to its surface, in the section at their own height. And the least half width of that section."""
    ys = q["ys"]; y = p[:,1]; g = lambda k: np.interp(y,ys,np.broadcast_to(q[k],ys.shape)); close = np.clip(1-(y-ys[-1])/q["tipped"],0,1); c = g("turn"); half,plain,rear = (np.maximum(k*close,.5) for k in (g("half"),g("front")-c,c-g("back")))
    u = abs(p[:,0]-g("X"))/half; side = np.minimum(u,1); hu,hw = (np.asarray(k,float) for k in q["hollow"][:2]); side = u+g("deep")*(_pchip(hu.tobytes(),hw.tobytes())(side)-side) # The nose stands on the middle line of the face, wherever hair leaves its two edges.
    fore = np.maximum(plain+g("bump")*np.exp(-((p[:,0]-g("C"))/g("wide"))**2),.5); pw = g("power"); s = p[:,2]-c
    return np.where(s>0,(np.maximum(side,0)**pw+(np.maximum(s,0)/fore)**pw)**(1/pw),np.hypot(u,s/rear)),np.min([half,plain,rear],0)


def out_head(q, p):
    """The head without hair, one section for every height. For the values see body.Body.head."""
    r,least = share(q,p); f = (r-1)*least; close = np.flatnonzero(abs(f)<NEAR); h = 1e-3
    p_ = p[close]; n = np.stack([share(q,p_+h*k)[0]-share(q,p_-h*k)[0] for k in np.eye(3)],-1)/(2*h); slope = np.maximum(np.linalg.norm(n,axis=1),1e-6); n /= slope[:,None]; far = (r[close]-1)/slope
    rest = (share(q,p_-n*far[:,None])[0]-1)/slope; f[close] = far+np.where(abs(rest)<abs(far)/2,rest,0) # The skin is bent, so the way to it is measured once more from where the first guess ends, unless that led nowhere near it.
    return np.max([f,q["ys"][0]-p[:,1],p[:,1]-q["ys"][-1]-q["tipped"]],0)


def out_ball(q, p):
    """An oval body around mid. size: half its width, height and depth."""
    size = np.asarray(q["size"],float); x = (p-q["mid"])/size; r = np.linalg.norm(x,axis=1); tiny = 1e-9; return (r-1)*(r+tiny)/(np.linalg.norm(x/size,axis=1)+tiny/size.min())


def out_several(q, p):
    """Several parts that are one thing, as far as all of its limits let them go."""
    return np.max([np.min([out(k,p) for k in q["parts"]],0),*(out(k,p) for k in q["within"])],0)


@functools.lru_cache(maxsize=16)
def surface_tree(key):
    """Dense KD-tree of a 3D surface patch for distance and analytic normals."""
    from scipy.spatial import cKDTree
    g,cloth,closed_u = np.frombuffer(key[0]).reshape(key[1]),key[2],key[3]
    step = min(cloth/4,np.sqrt(cloth/10)) if cloth>0 else .5
    return cKDTree(surface_grid(dict(grid=g,closed_u=closed_u),max(step,1e-2)).reshape(-1,3))


def surface_grid(q, size):
    """Resample a (M, N, 3) 3D surface patch so steps in both directions do not exceed size."""
    g = np.asarray(q["grid"],float); m,n = g.shape[:2]; closed = bool(q["closed_u"])
    dv = np.linalg.norm(np.diff(g,axis=0),axis=-1).max(initial=size)
    du = np.linalg.norm(np.roll(g,-1,1)-g,axis=-1).max(initial=size) if closed else np.linalg.norm(np.diff(g,axis=1),axis=-1).max(initial=size)
    nv = max(int(np.ceil((m-1)*dv/size))+1,m); nu = max(int(np.ceil((n if closed else n-1)*du/size))+(0 if closed else 1),n)
    iv = np.linspace(0,m-1,nv); iu = np.linspace(0,n,nu+1)[:-1] if closed else np.linspace(0,n-1,nu)
    vi,ui = np.meshgrid(iv,iu,indexing="ij")
    return np.stack([nd.map_coordinates(g[...,k],[vi,ui],order=1,mode="grid-wrap" if closed else "nearest") for k in range(3)],-1)


def out_surface(q, p):
    """Signed distance to a 3D surface patch with thickness cloth."""
    g = np.asarray(q["grid"],float); key = (g.tobytes(),g.shape,float(q["cloth"]),bool(q["closed_u"]))
    return surface_tree(key).query(p,workers=-1)[0]-q["cloth"]/2


def _sweep_dense(q, step):
    """Resample a sweep centerline and frame along arc-length at spacing step."""
    s = np.asarray(q["s"],float); total = float(s[-1]); n = max(int(np.ceil(total/max(step,1e-2)))+1,len(s))
    ss = np.linspace(0,total,n)
    interp = lambda a: np.stack([np.interp(ss,s,a[:,k]) for k in range(a.shape[1])],-1) if a.ndim==2 else np.interp(ss,s,a)
    c,T,U,V = (interp(np.asarray(q[k],float)) for k in ("center","T","U","V"))
    T = solid.unit(T); U = solid.unit(U-(U*T).sum(1,keepdims=True)*T); V = np.cross(T,U)
    return ss,c,T,U,V,interp(np.asarray(q["rx"],float)),interp(np.asarray(q["rz"],float))


@functools.lru_cache(maxsize=32)
def _sweep_tree(key):
    from scipy.spatial import cKDTree
    c = np.frombuffer(key[0]).reshape(key[1]); return cKDTree(c)


def _sweep_eval(q, p):
    """Nearest centerline frame, local coordinates, and radii for points p."""
    rx,rz = np.asarray(q["rx"],float),np.asarray(q["rz"],float); step = max(min(float(rx.max()),float(rz.max()))/4,.25)
    _,c,T,U,V,rxs,rzs = _sweep_dense(q,step); k = _sweep_tree((c.tobytes(),c.shape)).query(p,workers=-1)[1]
    d = p-c[k]; u = (d*U[k]).sum(1); v = (d*V[k]).sum(1); w_raw = (d*T[k]).sum(1)
    w = np.where((k==0)&(w_raw<0)|(k==len(c)-1)&(w_raw>0),w_raw,0.)
    tiny = np.finfo(float).tiny; a = np.maximum(rxs[k],tiny); b = np.maximum(rzs[k],tiny); ce = np.minimum(a,b)
    return u,v,w,a,b,ce,U[k],V[k],T[k]


def out_sweep(q, p):
    """Signed distance to a 3D curve swept with elliptical cross-section (rx, rz)."""
    u,v,w,a,b,ce,_,_,_ = _sweep_eval(q,p); tiny = np.finfo(float).tiny
    x,y,z = u/a,v/b,w/ce; r = np.sqrt(x*x+y*y+z*z)
    return r*(r-1)/np.maximum(np.sqrt((x/a)**2+(y/b)**2+(z/ce)**2),tiny)


def beside(q, p):
    """How much further places lie from this limb than from its neighbours."""
    from shared.bones import field
    return np.min([field(l,p) for l in q["own"]],0)-np.min([field(l,p) for l in q["near"]],0,initial=np.inf)



# ---- one part around another

def known(q, size):
    """A part with places all over its surface, about size apart, and with the net of its skin where its surface is made of one. They belong to these values: whoever changes a value takes the part without them."""
    q = dict(plain(q),**SETTLED.get(q["kind"],lambda *_: {})(q,size)); return dict(q,places=sample(q,size))


def plain(q):
    """The part without the places on its surface."""
    return {k:v for k,v in q.items() if k!="places"}


def places_of(held):
    """The places on the surfaces of all these parts."""
    return np.vstack([np.zeros((0,3)),*(h["places"] for h in held)])


def room_of(held):
    """How much room for air every one of these places has. FAR where nothing limits it, see held."""
    return np.hstack([np.zeros(0),*(np.broadcast_to(h.get("room",FAR),len(h["places"])) for h in held)])


def air(pad, step):
    """The radius of the ball that stands for a place on a surface and the air around it. Places that lie step apart, each with such a ball, keep everything outside of the balls at least pad away from the surface between them too."""
    return np.sqrt(pad**2+step**2/2)


def stretches(first, last):
    """All whole numbers from first to last, both included, for many such stretches one after the other: the number of the stretch, and the whole number."""
    first,last = first.astype(int),last.astype(int); n = np.maximum(last-first+1,0); k = np.repeat(np.arange(len(n)),n); return k,first[k]+np.arange(len(k))-np.repeat(np.cumsum(n)-n,n)


def balls(size, i, high, across, line, rho, wrap):
    """A table of this size with a straight line in every place: how far along it one comes out of the last of many balls, and -inf where it meets none. rho: the radius of the balls, one for all or one for each.
    i: the row of the middle of every ball, high: how many rows it reaches up and down. across: from the numbers of balls and rows, the column of the middle there and how many columns the ball reaches to both sides.
    line: from the numbers of balls, rows and columns, how far along the line the middle of the ball lies, and the square of its distance from the line. wrap: the last column is next to the first."""
    rho = np.broadcast_to(rho,np.shape(i)); k,a = stretches(np.maximum(np.ceil(i-high),0),np.minimum(np.floor(i+high),size[0]-1)); j,wide = across(k,a); first,last = np.ceil(j-wide),np.floor(j+wide); m,b = stretches(*((first,last) if wrap else (np.maximum(first,0),np.minimum(last,size[1]-1))))
    k,a = k[m],a[m]; along,off = line(k,a,b); left = rho[k]**2-off; on = left>=0; table = np.full(size,-np.inf); np.maximum.at(table,(a[on],b[on]%size[1]),along[on]+np.sqrt(left[on])); return table


def above(size, i, j, high, rho, down=1., along=1., wrap=False):
    """The same for lines that stand side by side, square to the table. i, j, high: the row, the column and the height of the middle of every ball. down, along: how many pixels lie there from one row and from one column to the next."""
    down,along,rho = (np.broadcast_to(k,np.shape(i)) for k in (down,along,rho)); return balls(size,i,rho/down,lambda k,a: (j[k],np.minimum(rho[k]/along[k],size[1])),lambda k,a,b: (high[k],((a-i[k])*down[k])**2+((b-j[k])*along[k])**2),rho,wrap)


def reached(places, start, way, step):
    """How far along straight lines the outermost of these places lies that is no further than step from the line. 0 where there is none. start: where all lines begin, way: the direction of each."""
    p = places-start; along = p@way.T; return np.where((p**2).sum(1)[:,None]-along**2<=step**2,along,0.).max(0,initial=0.)


def covering(need, wide, wrap):
    """A smooth table that is nowhere less than need: its average, and what need has more than that. For that every place first gets the largest value as far as wide around it, and then the average of these over the same range, so each of them is at least what the place itself has more.
    Along an even slope the average is need itself, so there nothing is added. wide: how far that is in places of the table, one number or one for the rows and one for the columns. wrap: the last column is next to the first."""
    def even(table, most):
        for axis,k,mode in zip((0,1),np.maximum(np.ceil(np.broadcast_to(wide,2)).astype(int),1),("nearest","wrap" if wrap else "nearest")):
            w = np.exp(-.5*(np.arange(-k,k+1)/k)**2); table = nd.convolve1d(nd.maximum_filter1d(table,2*k+1,axis=axis,mode=mode) if most else table,w/w.sum(),axis=axis,mode=mode)
        return table
    need = np.asarray(need,float); usual = even(need,False); return np.minimum(usual+even(need-usual,True),even(need,True))


def larger(a, b, w):
    """The larger one of two numbers, without an edge where they change places. Never less than either. w: how wide the change is."""
    return (a+b+np.sqrt((a-b)**2+w**2))/2


# ---- values of parts

def surface(grid, cloth, closed_u=True):
    """A 3D surface patch (M, N, 3) with thickness cloth. closed_u=True for periodic rings (brims/collars), False for open panels (wings/armor plates)."""
    return dict(kind="surface",grid=np.asarray(grid,float),cloth=float(cloth),closed_u=bool(closed_u))


def sweep(center, rx, rz):
    """A 3D curve swept with tapered elliptical cross-section (rx, rz) using a twist-free parallel-transport frame."""
    c = np.asarray(center,float); rx = np.broadcast_to(np.asarray(rx,float),len(c)).copy(); rz = np.broadcast_to(np.asarray(rz,float),len(c)).copy()
    s = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
    T = solid.unit(np.gradient(c,axis=0)); U = np.zeros_like(T)
    ref = np.array([1.,0.,0.]) if abs(T[0,0])<abs(T[0,2]) else np.array([0.,0.,1.])
    U[0] = solid.unit(np.cross(T[0],ref)[None])[0]
    for i in range(1,len(c)): u = U[i-1]-np.dot(U[i-1],T[i])*T[i]; U[i] = u/max(float(np.linalg.norm(u)),np.finfo(float).tiny)
    V = np.cross(T,U)
    return dict(kind="sweep",center=c,s=s,T=T,U=U,V=V,rx=rx,rz=rz)


def sheet(ys, cx, cz, radius, inner=0., keep=np.inf, arc=None):
    """The values of what goes around an axis, one row per height and one column per direction. inner: 0 where it is full as far as the axis. keep: how much is left up to its border, for a part without one no number.
    arc: optional (start, end) angle bounds in radians per row (or scalar) for an open shell that exists only over [start, end]."""
    radius = np.asarray(radius,float); wide = lambda k: np.broadcast_to(np.asarray(k,float),radius.shape).copy(); kept_ = wide(keep)
    if arc is not None:
        a0,a1 = (np.broadcast_to(np.asarray(k,float)[:,None] if np.ndim(k)==1 else np.asarray(k,float),radius.shape) for k in arc)
        t = np.arange(radius.shape[1])*2*np.pi/radius.shape[1]; mid,half = (a0+a1)/2,(a1-a0)/2
        kept_ = np.minimum(kept_,(half-np.abs(np.angle(np.exp(1j*(t[None]-mid)))))*radius)
    return dict(kind="sheet",ys=np.asarray(ys,float),cx=np.asarray(cx,float),cz=np.asarray(cz,float),radius=radius,inner=wide(inner),keep=np.clip(kept_,-FAR,FAR))


def held(of, on=slice(None), room=np.array(FAR)):
    """What another part goes around of a part: these of the places on its surface. room: how far every place lies inside of the outline that is measured of the other part. There is no more air around it than that. of: a part with its places, see known."""
    return dict(places=of["places"][on],room=np.broadcast_to(room,len(of["places"]))[on])


def viewed(view, edge, mid, half, at):
    """The values of what one view shows, as it lies there. edge: the signed distance to its outline, mid: how deep its middle lies, half: half its thickness, for every pixel. at: solid.Views."""
    return dict(kind="field",view=view,edge=np.asarray(edge,float),mid=np.asarray(mid,float),half=np.asarray(half,float),origin=float(at.axes[view]["origin"]),facing=at.facing,turn=np.eye(3),move=np.zeros(3))


def nearest(table, mask):
    """A table with the values of the nearest place of the mask beside it."""
    _,(i,j) = nd.distance_transform_edt(~mask,return_indices=True); return np.asarray(table,float)[i,j]


def outlined(view, mask, mid, half, at, line):
    """The same from a mask. Toward the outline it gets thinner, within a quarter of its thickness."""
    edge = solid.evened(mask,line); return viewed(view,edge,nearest(mid,mask),np.minimum(nearest(half,mask),4*np.maximum(edge,0)),at)


def laid(q, held, pad, sign, line, step):
    """A field that lies on other parts. Its back stays where it is, and its front comes out of them and the air around them. sign: the side of its view on which it is seen. step: how far apart the places on the other parts lie."""
    on = q["edge"]>0; back = nearest(sign*q["mid"]-q["half"],on); p = (places_of(held)-q["move"])@q["turn"]; rho = air(pad,step)
    ys,xs = np.nonzero(on); i,j = place(q["view"],q["origin"],q["facing"],p); m = (i>=ys.min()-rho-2)&(i<=ys.max()+rho+2)&(j>=xs.min()-rho-2)&(j<=xs.max()+rho+2)
    need = np.maximum(back,above(on.shape,i[m],j[m],sign*p[m,solid.INTO[q["view"]]],rho)); front = np.maximum(back+2*q["half"],covering(nearest(need,on),line,False)); return dict(q,mid=sign*(front-q["half"]))


def mirrored(q, across):
    """A field on the other side: what lay at x lies at across-x."""
    flip = np.diag([-1.,1,1]); return dict(plain(q),turn=flip@q["turn"],move=flip@q["move"]+[across,0,0])


def oval_radius(ys, x0, x1, z0, z1, count):
    """The radius of an oval in every direction, for every row, from its four sides. It is measured from the middle between them."""
    s,c = directions(count); hx,hz = (np.broadcast_to(np.maximum((np.asarray(b,float)-a)/2,1e-6),len(ys))[:,None] for a,b in ((x0,x1),(z0,z1))); return 1/np.sqrt((s/hx)**2+(c/hz)**2)


def quarters(left, right, back, front, count):
    """The same from an axis that need not lie in the middle: how far its four sides lie from it, for every row. From one side to the next runs a quarter of an oval."""
    s,c = directions(count); x,z = (np.maximum(np.where(k<0,np.asarray(a,float)[:,None],np.asarray(b,float)[:,None]),1e-6) for k,a,b in ((s,left,right),(c,back,front))); return 1/np.sqrt((s/x)**2+(c/z)**2)


def rays(ys, cx, cz, count):
    """The places on an axis and the ways from there, for every row and direction."""
    s,c = directions(count); return np.stack(np.broadcast_arrays(*(np.asarray(k,float)[:,None] for k in (cx,ys,cz))),-1),np.stack([s,0*s,c],-1)[None]


def turned(p, ys, cx, cz, count, rho):
    """The radius at which the line from an axis comes out of the last of the balls around these places, for every row and direction. -inf where it meets none. The rows are one pixel apart, and each has its own place of the axis. rho: the radius of the balls, one for all or one for each."""
    rho = np.broadcast_to(rho,len(p)); each = count/(2*np.pi); at = lambda k,a: (p[k,0]-np.asarray(cx)[a],p[k,2]-np.asarray(cz)[a])
    def across(k, a): x,z = at(k,a); r = np.hypot(x,z); return np.arctan2(x,z)*each,np.where(r>rho[k],np.arcsin(rho[k]/np.maximum(r,rho[k])),np.pi)*each # A ball around the axis itself lies in every direction.
    def line(k, a, b): (x,z),s,c = at(k,a),np.sin(b/each),np.cos(b/each); return x*s+z*c,(p[k,1]-np.asarray(ys)[a])**2+(x*c-z*s)**2
    return balls((len(ys),count),p[:,1]-ys[0],rho,across,line,rho,True)


def needed(held, pad, ys, cx, cz, count, step):
    """The radius that a part has to have at least to go around others and the air around them, for every row and direction. A place has less air where there is less room for it, see held. Every place also covers what those next to it need, so that this holds between them too. step: how far apart the places on the others lie."""
    return nd.maximum_filter(np.maximum(turned(places_of(held),ys,cx,cz,count,air(np.minimum(pad,room_of(held)),step)),0),3,mode=("nearest","wrap"))


def section(places, ys, cx, cz, count, step):
    """The radius of a part from an axis, for every row and direction, from the places on its surface. Where a row has nothing of the part, it has the section of the nearest row that has. step: how far apart the places lie."""
    r = turned(places,ys,cx,cz,count,air(0,step)); return nearest(r,np.isfinite(r))


def around(own, need, line, gap):
    """The radius of a part that has its own size, and goes around what it holds. Its rows are one pixel apart. line: the width of a drawn line, over which it gives way."""
    own,need = np.broadcast_arrays(np.asarray(own,float),need); each = max(np.maximum(own,need).mean(),1.)*2*np.pi/own.shape[1]; return larger(own,covering(need,(line,line/each),True),gap)


def foot_ring(q):
    """The line on the outside of a sheet at which nothing of it is left any more, below: its places and its middle. They go around as the root of a plate does: evenly from the left (-x) over the back to the front, as shares of its width and its depth."""
    ys = q["ys"]; rows,count = q["radius"].shape
    def line(t):
        j = t/(2*np.pi)%1*count; at = lambda i: (lambda r,y: np.stack([np.interp(y,ys,q["cx"])+r*np.sin(t),y,np.interp(y,ys,q["cz"])+r*np.cos(t)],-1))(read(q["radius"],corners((rows,count),i,j,True))[0],np.interp(i,np.arange(rows),ys)); left = lambda i: read(q["keep"],corners((rows,count),i,j,True))[0]
        above = np.stack([left(np.full(len(t),float(i))) for i in range(rows)])>0; last = np.where(above.all(0),rows,above.argmin(0)); lo,hi = (np.clip(last+k,0,rows-1).astype(float) for k in (-1,0)) # The first row of which nothing is left, and the one before.
        for _ in range(40): mid = (lo+hi)/2; on = left(mid)>0; lo,hi = np.where(on,mid,lo),np.where(on,hi,mid)
        return at((lo+hi)/2)
    h = np.linspace(-np.pi,np.pi,count+1)[:-1]; wide = np.ptp(line(np.pi/2-h),axis=0); p = line(np.arctan2(wide[0]*np.cos(h),wide[2]*np.sin(h))); return p,(p.min(0)+p.max(0))/2


def plate(root, mid, rim, top, outline, cloth, line, step, hold, pad):
    """The values of a plate that grows out of a ring, such as a brim. root: the ring it starts from, going around mid, as foot_ring gives it. rim: its outer edge. top: its upper outline from the side, as (z, height).
    outline: its upper outline in front, as (x, height). cloth: how thick it is. line: the width of a drawn line, step: the distance of two splats. hold, pad: the parts that it lies over, and the air between."""
    # Two places to a splat, along the rim and from the root to it.
    each = step/2; h = np.linspace(-np.pi,np.pi,int(np.ceil(np.linalg.norm(rim-np.roll(rim,-1,0),axis=1).sum()/each))+1)[:-1]; ring = lambda a,p: np.stack([np.interp(h,a,k,period=2*np.pi) for k in p.T],-1)
    a = ring(np.linspace(-np.pi,np.pi,len(root)+1)[:-1],root); b = ring(np.arctan2((rim[:,2]-mid[2])/np.ptp(rim[:,2]),(rim[:,0]-mid[0])/np.ptp(rim[:,0])),rim); ts = np.linspace(0,1,int(np.ceil(np.linalg.norm(b-a,axis=1).max()/each))+1)
    g = a+(b-a)*ts[:,None,None]; soft = lambda k: nd.gaussian_filter1d(k,line/each,axis=0,mode="wrap")
    # The side view shows how the plate bulges between its root and its rim. That holds in the plane of that view and fades to the sides. It never comes above its outline in front.
    up = np.maximum(np.minimum(g[...,1]-np.interp(g[...,2],*top,left=np.inf,right=np.inf),g[...,1]-np.interp(g[...,0],*outline)),0); w = 4*ts*(1-ts); bulge = soft(w@up/(w@w)*np.sin(h)**2)
    # All places on one way from the root to the rim are lifted in the same direction: square to that way and to the ring, upward or outward.
    rise = solid.unit(soft(solid.unit(np.cross(b-a,np.roll(a,-1,0)-np.roll(a,1,0))))); g[...,1] -= bulge*w[:,None]
    tight = min(np.linalg.norm(k-np.roll(k,-1,0),axis=1).mean() for k in (a,b)) # At the root the directions lie closer together than at the rim. The width of a line holds there too.
    # Every place of the parts below counts in the place of the net that is nearest to it, if it lies in the direction in which that is lifted, and in all others around that one, as far as the ball around it reaches.
    from scipy.spatial import cKDTree
    p = places_of(hold); k = cKDTree(g.reshape(-1,3)).query(p,workers=-1)[1]; p = p-g.reshape(-1,3)[k]; i,j = np.divmod(k,len(h)); way = rise[j]; high = (p*way).sum(1); rho = air(pad,step); m = np.linalg.norm(p-way*high[:,None],axis=1)<=rho; i,j = i[m],j[m]
    down,along = np.linalg.norm(b-a,axis=1)/(len(ts)-1),np.linalg.norm(np.roll(g,-1,1)-g,axis=-1); lift = above((len(ts),len(h)),i,j,high[m],rho,down[j],along[i,j],True)
    lift = covering(np.maximum(lift+cloth/2,0),(line/each,line/tight),True); return dict(kind="plate",root=a,mid=np.asarray(mid,float),rim=b,bulge=bulge,rise=rise,lift=lift,cloth=float(cloth),ts=ts)


def hair(sides, ys, held, head, pad, line, step, count, at, shown, ends, centre=None):
    """The values of hair around a head: one smooth cover, as far out as it is measured, and full down to what it lies on.
    sides: left, right, back and front of it for every row of ys. held, head: the parts it lies on. pad: the air between. line: the width of a drawn line. at: solid.Views.
    shown: per view the signed distance to the outline of what is drawn of it, positive inside. ends: per view the signed distance to where it can go on, and how far the views disagree. centre: optional (cx, cz) axis anchored to the head."""
    ys = np.asarray(ys,float); x0,x1,z0,z1 = (np.asarray(k,float) for k in sides); cx,cz = ((x0+x1)/2,(z0+z1)/2) if centre is None else (np.asarray(centre[0],float),np.asarray(centre[1],float))
    own = quarters(np.maximum(cx-x0,0.),np.maximum(x1-cx,0.),np.maximum(cz-z0,0.),np.maximum(z1-cz,0.),count); axis,way = rays(ys,cx,cz,count); need = needed([*held,head],pad,ys,cx,cz,count,step); S = around(own,need,line,pad); s,c = way[0,:,0],way[0,:,2]
    turn = (np.roll(S,-1,1)-np.roll(S,1,1))*count/(4*np.pi)/np.maximum(S,1.); n = solid.unit(np.stack([s-turn*c,0*S,c+turn*s],-1)); looks = solid.faces(n.reshape(-1,3)) # How directly every view looks at the cover.
    face = lambda v: looks[v].reshape(S.shape); on = lambda R: axis+way*R[...,None]; ink = {v:np.clip(1+at.look(k,v,on(S))/line,0,1) for v,k in shown.items()}
    sure = lambda much: np.max([np.zeros(S.shape),*(np.where(face(v)>0,k,0) for v,k in much.items())],0) # A place is drawn as much as the view tells that shows it best, of those that see it from their own side.
    seen = sure(ink).max(1,keepdims=True); R = np.maximum(S*seen+need*(1-seen),need) # Only rows completely hidden (e.g. under a hat) hug the inner core; visible rows stay smooth without 2D mask cliffs.
    # Smoothly blend each facing view's reach with sharp facing weights so each view governs its own side cleanly without a 45-degree cut.
    p = on(R); ws = [(f:=np.maximum(face(v),0.))*f*f*f for v,_,_ in ends]; ds = [at.look(free,v,p)+loose+.5 for v,free,loose in ends]
    wsum = sum(ws,np.zeros(R.shape)); edge = np.where(wsum>0,sum((w*d for w,d in zip(ws,ds)),np.zeros(R.shape))/np.maximum(wsum,1e-9),R)
    keep = np.minimum(np.minimum(R,np.broadcast_to(np.minimum(ys-ys[0],ys[-1]-ys)[:,None],R.shape)),edge)
    full = R-np.maximum(need-pad,0); thick = full*np.sqrt(1-(1-np.clip(np.divide(keep,full,out=np.zeros(R.shape),where=full>0),0,1))**2); return sheet(ys,cx,cz,R,R-thick,keep) # Toward its border it gets thinner, down to nothing.


# ---- places on the surface of a part

def cloth(q, size):
    """Places in the middle of the cloth of a plate, no further apart than size, by row from the root to the rim and by direction. The middle ends half the thickness of the cloth before both of its ends, measured along the way, so that the round edges end in the lines themselves."""
    n = len(q["root"]); long = np.linalg.norm(q["rim"]-np.roll(q["rim"],-1,0),axis=1).sum(); h = np.linspace(0,n,max(int(np.ceil(long/size)),n)+1)[:-1]; ring = lambda k: nd.map_coordinates(k,[h],order=1,mode="grid-wrap"); a,b,rise = (np.stack([ring(k) for k in q[name].T],-1) for name in ("root","rim","rise")); bulge = ring(q["bulge"])
    ts = q["ts"]; most = np.linalg.norm(q["rim"]-q["root"],axis=1).max(); t = np.linspace(ts[0],ts[-1],max(int(np.ceil((ts[-1]-ts[0])*most/size)),len(ts))+1); i,j = np.meshgrid(np.interp(t,ts,np.arange(len(ts))),h,indexing="ij"); lift = read(q["lift"],corners(q["lift"].shape,i.ravel(),j.ravel(),True))[0].reshape(i.shape)
    g = a+(b-a)*t[:,None,None]+rise*lift[...,None]; g[...,1] -= bulge*(4*t*(1-t))[:,None]
    way = np.vstack([np.zeros(len(h)),np.cumsum(np.linalg.norm(np.diff(g,axis=0),axis=-1),0)]); half = np.minimum(q["cloth"]/2,way[-1]/2); rows = max(int(np.ceil(way[-1].max()/size)),1)+1; want = half+(way[-1]-2*half)*np.linspace(0,1,rows)[:,None]
    # Every way has its own length. All of them together, one after the other, are one growing row of numbers.
    first = np.r_[0,np.cumsum(way[-1]+1)[:-1]]; k = np.interp((want+first).T.ravel(),(way+first).T.ravel(),np.arange(way.size)); i = np.minimum(k.astype(int),way.size-2); flat = g.transpose(1,0,2).reshape(-1,3); return (flat[i]+(flat[i+1]-flat[i])*(k-i)[:,None]).reshape(len(h),rows,3).transpose(1,0,2)


def ending(edge, i, j):
    """The rows and columns at which a table gets to zero between two neighbours in a net. edge: the table at every place of the net. i, j: the rows and the columns of the net."""
    at = np.stack(np.meshgrid(i,j,indexing="ij")); got = []
    for e,p in ((edge,at),(edge.T,at.transpose(0,2,1))): a,b = e[:-1],e[1:]; m = (a>=0)!=(b>=0); p,to = p[:,:-1][:,m],p[:,1:][:,m]; got.append(p+(to-p)*(a[m]/(a[m]-b[m])))
    return np.hstack(got)


def across(a, b, size):
    """Places on the straight ways from a to b, both ends included, no further apart than size."""
    k = np.maximum(np.ceil(np.linalg.norm(b-a,axis=1)/size),1).astype(int); i = np.repeat(np.arange(len(k)),k+1); t = (np.arange(len(i))-np.repeat(np.cumsum(k+1)-k-1,k+1))/k[i]; return a[i]+(b-a)[i]*t[:,None]


def on_sheet(q, size):
    """The outer side, the inner one where it has one, and what lies between them where it ends."""
    i,j = sheet_net(q,size); p,on = sheet_at(q,*(k.ravel() for k in np.meshgrid(i,j,indexing="ij")))
    if not (q["inner"]>0).any(): return p[on]
    shape = q["radius"].shape; keep = lambda i,j: read(q["keep"],corners(shape,i,j,True))[0]
    ends = np.stack(np.meshgrid(i[[0,-1]],j,indexing="ij")).reshape(2,-1); ends = ends[:,keep(*ends)>0]; j = np.r_[j,shape[1]]; ends = np.hstack([ends,ending(keep(*np.meshgrid(i,j,indexing="ij")),i,j)]); return np.vstack([p[on],across(*sheet_at(q,*ends)[0],size)])


def between(x, long, size):
    """The places of a table and as many even ones between each two of them that no step is longer than size. long: how far it is in pixels from one place to the next."""
    k = np.maximum(np.ceil(np.asarray(long,float)/size-1e-9),1).astype(int); i = np.repeat(np.arange(len(k)),k); part = (np.arange(len(i))-np.repeat(np.cumsum(k)-k,k))/k[i]
    return np.r_[x[i]+(x[i+1]-x[i])*part,x[-1]]


def sheet_net(q, size):
    """The rows and the directions of its tables, and as many between as size asks for."""
    rows,count = q["radius"].shape; return between(np.arange(rows),np.diff(q["ys"]),size),between(np.arange(count+1),np.full(count,2*np.pi*max(q["radius"].max(),1.)/count),size)[:-1]


def sheet_at(q, i, j):
    """The places of the outer and of the inner side at these rows and columns of the tables, and which of them there are."""
    rows,count = q["radius"].shape; at = corners((rows,count),i,j,True); t = j*2*np.pi/count; y,cx,cz = (np.interp(i,np.arange(rows),q[k]) for k in ("ys","cx","cz")); outer,inner,keep = (read(q[k],at)[0] for k in ("radius","inner","keep"))
    return np.stack([np.stack([cx+r*np.sin(t),y,cz+r*np.cos(t)],-1) for r in (outer,inner)]),np.stack([keep>0,(keep>0)&(inner>0)])


def on_plate(q, size):
    """Both sides of the cloth, and its two edges."""
    g = cloth(q,size); n = solid.unit(np.cross(np.gradient(g,axis=0),np.roll(g,-1,1)-np.roll(g,1,1)))*q["cloth"]/2; t = q["ts"][[0,-1]][:,None,None]; i = [0,-1]
    edge = q["root"]+(q["rim"]-q["root"])*t+q["rise"]*q["lift"][i][...,None]; edge[...,1] -= q["bulge"]*(4*t*(1-t))[...,0]; return np.vstack([k.reshape(-1,3) for k in (g+n,g-n,edge)])


def on_field(q, size):
    """Both sides, at places between the pixels of the view, and what lies between them at the outline."""
    net = field_net(q,size); at = np.meshgrid(*net,indexing="ij"); p,on = field_at(q,*(k.ravel() for k in at)); ends = ending(read(q["edge"],corners(q["edge"].shape,*at,False))[0],*net); return np.vstack([p[on],across(*field_at(q,*ends)[0],size)])


def field_net(q, size):
    ys,xs = np.nonzero(q["edge"]>=0)
    if not len(ys): return [np.zeros(0),np.zeros(0)]
    h,w = q["edge"].shape
    return [np.arange(max(0,int(a.min())-1),min(k-1,int(a.max())+1)+1e-9,size) for a,k in ((ys,h),(xs,w))]


def field_at(q, i, j):
    """The places of the front and of the back at these rows and columns of the tables, and which of them there are."""
    at = corners(q["edge"].shape,i,j,False); edge,mid,half = (read(q[k],at)[0] for k in ("edge","mid","half")); view = q["view"]; p = np.zeros((2,*np.shape(i),3)); p[...,solid.ALONG[view]],p[...,1],p[...,solid.INTO[view]] = dict(front=1,back=-1,side=q["facing"])[view]*(j+.5-q["origin"]),i+.5,np.stack([mid+half,mid-half])
    return p@np.asarray(q["turn"],float).T+q["move"],np.stack([edge>=0]*2)


FLAT = .03 # How far, in pixels, the middle of an edge may lie inside of a round line that it follows.
EXACT = 1e-4 # So close to a surface, in pixels, a place counts as on it.


def pieces(radius, angle, size):
    """Into how many edges a round line is divided: none much longer than size, and none that cuts off more than FLAT of the round."""
    r = max(float(radius),FLAT); return max(int(np.ceil(angle*r/size)),int(np.ceil(angle/(2*np.arccos(1-min(FLAT/r,1))))),3)


def crossing(q, start, way, far):
    """How far one goes from start until one comes out of a part. far: a distance at which one is outside."""
    lo,hi = np.zeros(way.shape[:-1]),np.broadcast_to(np.asarray(far,float),way.shape[:-1]).copy()
    for _ in range(int(np.ceil(np.log2(max(float(hi.max()),1.)/1e-5)))): mid = (lo+hi)/2; inside = out(q,start+way*mid[...,None])<=0; lo,hi = np.where(inside,mid,lo),np.where(inside,hi,mid)
    return (lo+hi)/2


def settled(q, start, way, first, far, size):
    """How far one goes on these ways from the bone to where one first comes out of a part. first: how far it is without the neighbours and the room. Where that place lies inside, one goes on in steps of size until one is outside, up to far.
    Between the last place inside and the first one outside the secant method finds the surface. Where first lies outside, it does so between the bone and there. 0 for ways that do not come out."""
    shape_ = way.shape[:-1]; start,way = (np.broadcast_to(k,way.shape).reshape(-1,3) for k in (start,way)); at = np.broadcast_to(first,shape_).ravel().astype(float).copy(); off = out(q,start+way*at[:,None]); k = np.flatnonzero(abs(off)>EXACT)
    start,way,b,fb = start[k],way[k],at[k],off[k]; a,fa = np.zeros(len(k)),out(q,start); go = np.flatnonzero(fb<=0)
    for _ in range(int(np.ceil((far-b.min(initial=far))/size))): # Only the ways that are still inside go on.
        if not len(go): break
        a[go],fa[go] = b[go],fb[go]; b[go] = np.minimum(b[go]+size,far); fb[go] = out(q,start[go]+way[go]*b[go,None]); go = go[fb[go]<=0]
    at[k] = 0; ok = (fa<=0)&(fb>0); k,start,way,a,b,fa,fb = (c[ok] for c in (k,start,way,a,b,fa,fb))
    for _ in range(100):
        if not len(k): break
        t = b-fb*(b-a)/(fb-fa); f = out(q,start+way*t[:,None]); at[k] = t; inside = f<=0; go = abs(f)>EXACT
        a,b,fa,fb = np.where(inside,t,a),np.where(inside,b,t),np.where(inside,f,fa/2),np.where(inside,fb/2,f); k,start,way,a,b,fa,fb = (c[go] for c in (k,start,way,a,b,fa,fb)) # The end that stays counts half, or it would hold the other one back.
    return at.reshape(shape_)


def skin_net(q, size):
    """The net of the skin of every bone: where its ways begin, their directions, and how far it is to the surface, by row and direction. Every bone gets rings around it, and rings around both of its ends that close toward its direction. Its own sections tell how far it is. Where limbs flow into each other or a view leaves less room, it goes on from there. The floor is no part of it."""
    from shared.bones import axes,ends
    got = []
    for one in q["own"]:
        a,long,e,u,v = axes(one); t = np.asarray(one["t"],float); s = between(t,np.diff(t)*long,size); w,d = (np.interp(s,t,one[k]) for k in ("w","d")); wide = float(max(w.max(),d.max())); h = np.linspace(0,2*np.pi,pieces(wide,2*np.pi,size)+1)[:-1]; first,last = ends(one)
        tip = lambda c: np.linspace(0,np.pi/2,pieces(max(c,wide),np.pi/2,size)+1)[1:]; lo,hi = tip(first)[::-1],tip(last); rows = np.r_[np.full(len(lo),s[0]),s,np.full(len(hi),s[-1])]; bent = np.r_[lo,0*s,hi]; to = np.r_[np.full(len(lo),-first),0*s,np.full(len(hi),last)]
        w,d,cu,cv = (np.interp(rows,t,one[k])[:,None,None] for k in ("w","d","cu","cv")); c,z = np.cos(h)[:,None],np.sin(h)[:,None]; way = np.where(bent<np.pi/2,np.cos(bent),0)[:,None,None]*(w*c*u+d*z*v)+(np.sin(bent)*to)[:,None,None]*e
        start = np.broadcast_to(a+rows[:,None,None]*long*e+cu*u+cv*v,way.shape); reach = np.linalg.norm(way,axis=-1); far = 2*max(wide,first,last)+q["blend"]*(1+np.log(len(q["own"])+len(q["near"]))) # So far out no bone of its own thickness reaches, however softly it flows into others.
        way = way/reach[...,None]; got.append(dict(start=start,way=way,reach=settled(dict(q,floor=np.inf),start,way,reach,far,size)))
    return got


def nets(q, size):
    """The nets of a limb. They are worked out once, see known, and only anew for another size."""
    return next((k["nets"] for k in q.get("skin",()) if k["size"]==size),None) or skin_net(q,size)


SETTLED = dict(limb=lambda q,size: dict(skin=[dict(size=float(size),nets=nets(q,size))])) # What is worked out once of a part of this kind, for its places and for its surface.


def on_limb(q, size):
    """The places of its nets that lie on the skin, those below the floor drawn back toward the bone as far as that."""
    from shared.bones import field
    got = []
    for one,net in zip(q["own"],nets(q,size)):
        on = net["reach"]>0; a = net["start"][on]; way = net["way"][on]*net["reach"][on][:,None]; down = np.maximum(way[:,1],1e-9); p = a+way*np.clip((q["floor"]-a[:,1])/down,0,1)[:,None]; p = p[abs(out(q,p))<.05]
        others = [*(l for l in q["own"] if l is not one),*q["near"]]; got.append(p[field(one,p)<=np.min([field(l,p) for l in others],0,initial=np.inf)]) # Where another limb lies nearer, the skin is that one's.
    return np.vstack(got)


def on_head(q, size):
    """From the line where the face goes over into the side of the head outward, for every height, and the level end above."""
    ys = q["ys"]; y = np.linspace(ys[0],ys[-1]+q["tipped"],int(np.ceil((np.ptp(ys)+q["tipped"])/size))+2)[1:-1]; g = lambda k: np.interp(y,ys,np.broadcast_to(q[k],ys.shape)); wide = float(max(np.max(q["half"]),np.max(q["front"]-q["turn"])+np.max(q["bump"]),np.max(q["turn"]-q["back"])))
    def side(y, x, z):
        start,way = np.broadcast_arrays(*rays(y,x,z,int(np.ceil(2*np.pi*wide/size))))
        lo,hi = np.zeros(way.shape[:-1]),np.full(way.shape[:-1],2*wide)
        for _ in range(int(np.ceil(np.log2(max(2*wide,1.)/1e-5)))): mid = (lo+hi)/2; inside = share(q,(start+way*mid[...,None]).reshape(-1,3))[0].reshape(lo.shape)<=1; lo,hi = np.where(inside,mid,lo),np.where(inside,hi,mid)
        p = (start+way*((lo+hi)/2)[...,None]).reshape(-1,3); return p[abs(share(q,p)[0]-1)<.05]
    mid = np.array([np.broadcast_to(q["X"],ys.shape)[0],ys[0],np.broadcast_to(q["turn"],ys.shape)[0]]); top = side(*mid[[1,0,2],None]); return np.vstack([side(y,g("X"),g("turn")),across(np.broadcast_to(mid,top.shape),top,size)])


def on_ball(q, size):
    """From the middle outward."""
    half = np.asarray(q["size"],float); wide = float(half.max()); up = np.linspace(0,np.pi,int(np.ceil(np.pi*wide/size))+2)[:,None]; s,c = directions(int(np.ceil(2*np.pi*wide/size))+3); way = np.stack([np.sin(up)*s,-np.cos(up)+0*s,np.sin(up)*c],-1).reshape(-1,3); return np.asarray(q["mid"],float)+way/np.linalg.norm(way/half,axis=1)[:,None]


def on_several(q, size):
    """What lies on the surface of the whole."""
    p = np.vstack([sample(k,size) for k in q["parts"]]); return p[abs(out(q,p))<.1]


def on_surface(q, size):
    """Both sides of a 3D surface patch and its open boundary edges, offset outward by cloth/2."""
    g = surface_grid(q,size); closed = bool(q["closed_u"]); half = q["cloth"]/2
    dv = np.gradient(g,axis=0); du = np.roll(g,-1,1)-np.roll(g,1,1) if closed else np.gradient(g,axis=1)
    n = solid.unit(np.cross(dv,du))*half
    edges = [g[0]-solid.unit(dv[0])*half,g[-1]+solid.unit(dv[-1])*half]+([] if closed else [g[:,0]-solid.unit(du[:,0])*half,g[:,-1]+solid.unit(du[:,-1])*half])
    return np.vstack([*(k.reshape(-1,3) for k in (g+n,g-n)),*(e.reshape(-1,3) for e in edges)])


def on_sweep(q, size):
    """Rings sampled along a 3D swept elliptical tube plus hemispherical caps at non-zero ends."""
    _,c,T,U,V,rx,rz = _sweep_dense(q,size); pts = []
    for i in range(len(c)):
        rmax = max(float(rx[i]),float(rz[i]))
        if rmax<=np.finfo(float).tiny: pts.append(c[i:i+1]); continue
        nth = max(int(np.ceil(2*np.pi*rmax/size)),6); th = np.linspace(0,2*np.pi,nth+1)[:-1]
        pts.append(c[i]+(rx[i]*np.cos(th))[:,None]*U[i]+(rz[i]*np.sin(th))[:,None]*V[i])
    for idx,sgn in ((0,-1),(len(c)-1,1)):
        rmax = max(float(rx[idx]),float(rz[idx]))
        if rmax>size/2:
            ce = min(float(rx[idx]),float(rz[idx])); nphi = max(int(np.ceil((np.pi/2)*rmax/size)),2)
            for phi in np.linspace(0,np.pi/2,nphi+1)[1:]:
                r_ring = rmax*np.cos(phi); nth = max(int(np.ceil(2*np.pi*r_ring/size)),1); th = np.linspace(0,2*np.pi,nth+1)[:-1]
                pts.append(c[idx]+(sgn*ce*np.sin(phi))*T[idx]+(rx[idx]*np.cos(phi)*np.cos(th))[:,None]*U[idx]+(rz[idx]*np.cos(phi)*np.sin(th))[:,None]*V[idx])
    return np.vstack(pts)


KINDS = dict(sheet=out_sheet,plate=out_plate,surface=out_surface,sweep=out_sweep,field=out_field,limb=out_limb,head=out_head,ball=out_ball,several=out_several)
SAMPLES = dict(sheet=on_sheet,plate=on_plate,surface=on_surface,sweep=on_sweep,field=on_field,limb=on_limb,head=on_head,ball=on_ball,several=on_several)


def sample(q, size):
    """Places on the surface of a part, about size apart, for whoever has to know where it lies or how wide it is."""
    return SAMPLES[q["kind"]](q,size)


def normal(q, p):
    """Outward unit direction of the surface at places p, analytically where cheap and otherwise from the gradient of out."""
    p = np.asarray(p,float); h = 1e-2; kind = q["kind"]
    if kind=="ball": return solid.unit((p-q["mid"])/np.asarray(q["size"],float)**2)
    if kind=="plate":
        key = tuple((k,np.shape(q[k]),np.asarray(q[k],float).tobytes()) for k in ("root","rim","bulge","rise","lift","cloth","ts"))
        tree = cloth_tree(key); return solid.unit(p-tree.data[tree.query(p,workers=-1)[1]])
    if kind=="surface":
        g = np.asarray(q["grid"],float); tree = surface_tree((g.tobytes(),g.shape,float(q["cloth"]),bool(q["closed_u"])))
        return solid.unit(p-tree.data[tree.query(p,workers=-1)[1]])
    if kind=="sweep":
        u,v,w,a,b,ce,U,V,T = _sweep_eval(q,p)
        return solid.unit((u/(a*a))[:,None]*U+(v/(b*b))[:,None]*V+(w/(ce*ce))[:,None]*T)
    if kind=="head":
        g = np.stack([share(q,p+h*k)[0]-share(q,p-h*k)[0] for k in np.eye(3)],-1); n = solid.unit(g)
        return np.where((p[:,1]<=q["ys"][0]+h)[:,None],np.array([0.,-1.,0.]),n)
    if kind=="sheet" and not (q["inner"]>0).any(): q = dict(q,keep=np.full_like(q["keep"],FAR)); p = np.c_[p[:,0],np.clip(p[:,1],q["ys"][0]+h,q["ys"][-1]-h),p[:,2]]
    return solid.unit(np.stack([out(q,p+h*k)-out(q,p-h*k) for k in np.eye(3)],-1))
