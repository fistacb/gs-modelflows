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


def share(q, p):
    """How far places lie from the middle of the head, as a share of the way to its surface, in the section at their own height. And the least half width of that section."""
    from scipy.interpolate import PchipInterpolator
    ys = q["ys"]; y = p[:,1]; g = lambda k: np.interp(y,ys,np.broadcast_to(q[k],ys.shape)); close = np.clip(1-(y-ys[-1])/q["tipped"],0,1); c = g("turn"); half,plain,rear = (np.maximum(k*close,.5) for k in (g("half"),g("front")-c,c-g("back")))
    u = abs(p[:,0]-g("X"))/half; side = np.minimum(u,1); side = u+g("deep")*(PchipInterpolator(*q["hollow"][:2])(side)-side) # The nose stands on the middle line of the face, wherever hair leaves its two edges.
    fore = np.maximum(plain+g("bump")*np.exp(-((p[:,0]-g("C"))/g("wide"))**2),.5); pw = g("power"); s = p[:,2]-c
    return np.where(s>0,(np.maximum(side,0)**pw+(np.maximum(s,0)/fore)**pw)**(1/pw),np.hypot(u,s/rear)),np.min([half,plain,rear],0)


def out_head(q, p):
    """The head without hair, one section for every height. For the values see place.Placer.head."""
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


def beside(q, p):
    """How much further places lie from this limb than from its neighbours."""
    from shared.bones import field
    return np.min([field(l,p) for l in q["own"]],0)-np.min([field(l,p) for l in q["near"]],0,initial=np.inf)


ONLY = dict(limb=beside) # What some shapes have in common with their neighbours, and which share of it is theirs. Where the skin of one limb ends, that of the next goes on.


def outside(q, p):
    """How far places lie outside of the rows and the two sides between which a part is held."""
    left,right = (np.interp(p[:,1],q["ys"],q[k]) for k in ("left","right")); return np.max([left-p[:,0],p[:,0]-right,q["ys"][0]-p[:,1],p[:,1]-q["ys"][-1]],0)


def out_held(q, p):
    """What another part goes around of this one."""
    one = q["of"]; return np.max([out(one,p),outside(q,p),ONLY.get(one["kind"],lambda *_: np.full(len(p),-FAR))(one,p)],0)


# ---- one part around another

def known(q, size):
    """A part with places all over its surface, about size apart. They belong to these values: whoever changes a value takes the part without them."""
    return dict(plain(q),places=sample(q,size))


def plain(q):
    """The values alone."""
    return {k:v for k,v in q.items() if k!="places"}


def places_of(held):
    """The places on the surfaces of all these parts."""
    return np.vstack([np.zeros((0,3)),*(h["places"] for h in held)])


def air(pad, step):
    """The radius of the ball that stands for a place on a surface and the air around it. Places that lie step apart, each with such a ball, keep everything outside of the balls at least pad away from the surface between them too."""
    return np.sqrt(pad**2+step**2/2)


def stretches(first, last):
    """All whole numbers from first to last, both included, for many such stretches one after the other: the number of the stretch, and the whole number."""
    first,last = first.astype(int),last.astype(int); n = np.maximum(last-first+1,0); k = np.repeat(np.arange(len(n)),n); return k,first[k]+np.arange(len(k))-np.repeat(np.cumsum(n)-n,n)


def balls(size, i, high, across, line, rho, wrap):
    """A table of this size with a straight line in every place: how far along it one comes out of the last of many balls, and -inf where it meets none. rho: the radius of the balls.
    i: the row of the middle of every ball, high: how many rows it reaches up and down. across: from the numbers of balls and rows, the column of the middle there and how many columns the ball reaches to both sides.
    line: from the numbers of balls, rows and columns, how far along the line the middle of the ball lies, and the square of its distance from the line. wrap: the last column is next to the first."""
    k,a = stretches(np.maximum(np.ceil(i-high),0),np.minimum(np.floor(i+high),size[0]-1)); j,wide = across(k,a); first,last = np.ceil(j-wide),np.floor(j+wide); m,b = stretches(*((first,last) if wrap else (np.maximum(first,0),np.minimum(last,size[1]-1))))
    k,a = k[m],a[m]; along,off = line(k,a,b); left = rho**2-off; on = left>=0; table = np.full(size,-np.inf); np.maximum.at(table,(a[on],b[on]%size[1]),along[on]+np.sqrt(left[on])); return table


def above(size, i, j, high, rho, down=1., along=1., wrap=False):
    """The same for lines that stand side by side, square to the table. i, j, high: the row, the column and the height of the middle of every ball. down, along: how many pixels lie there from one row and from one column to the next."""
    down,along = (np.broadcast_to(k,np.shape(i)) for k in (down,along)); return balls(size,i,rho/down,lambda k,a: (j[k],np.minimum(rho/along[k],size[1])),lambda k,a,b: (high[k],((a-i[k])*down[k])**2+((b-j[k])*along[k])**2),rho,wrap)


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
    need = np.asarray(need,float); usual = even(need,False); return usual+even(need-usual,True)


def larger(a, b, w):
    """The larger one of two numbers, without an edge where they change places. Never less than either. w: how wide the change is."""
    return (a+b+np.sqrt((a-b)**2+w**2))/2


# ---- values of parts

def sheet(ys, cx, cz, radius, inner=0., keep=np.inf):
    """The values of what goes around an axis, one row per height and one column per direction. inner: 0 where it is full as far as the axis. keep: how much is left up to its border, for a part without one no number."""
    radius = np.asarray(radius,float); wide = lambda k: np.broadcast_to(np.asarray(k,float),radius.shape).copy(); return dict(kind="sheet",ys=np.asarray(ys,float),cx=np.asarray(cx,float),cz=np.asarray(cz,float),radius=radius,inner=wide(inner),keep=np.clip(wide(keep),-FAR,FAR))


def held(of, ys=(-FAR,FAR), left=(-FAR,-FAR), right=(FAR,FAR)):
    """The values of what another part goes around of a part: all that lies in these rows, between a left and a right end for every row, as one sees it from in front. A row without ends (nan) holds nothing. Without rows and ends it is the whole part. of: a part with its places, see known."""
    ends = lambda k,none: np.clip(np.where(np.isnan(k),none,k),-FAR,FAR); q = dict(kind="held",of=of,ys=np.asarray(ys,float),left=ends(np.asarray(left,float),FAR),right=ends(np.asarray(right,float),-FAR)); p = of["places"]; return dict(q,places=p[outside(q,p)<=0])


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
    on = q["edge"]>0; back = nearest(sign*q["mid"]-q["half"],on); p = (places_of(held)-q["move"])@q["turn"]
    need = np.maximum(back,above(on.shape,*place(q["view"],q["origin"],q["facing"],p),sign*p[:,solid.INTO[q["view"]]],air(pad,step))); front = np.maximum(back+2*q["half"],covering(nearest(need,on),line,False)); return dict(q,mid=sign*(front+back)/2,half=(front-back)/2)


def mirrored(q, across):
    """A field on the other side: what lay at x lies at across-x."""
    flip = np.diag([-1.,1,1]); return dict(plain(q),turn=flip@q["turn"],move=flip@q["move"]+[across,0,0])


def oval_radius(ys, x0, x1, z0, z1, count):
    """The radius of an oval in every direction, for every row, from its four sides. It is measured from the middle between them."""
    s,c = directions(count); hx,hz = (np.broadcast_to(np.maximum((np.asarray(b,float)-a)/2,1e-6),len(ys))[:,None] for a,b in ((x0,x1),(z0,z1))); return 1/np.sqrt((s/hx)**2+(c/hz)**2)


def rays(ys, cx, cz, count):
    """The places on an axis and the ways from there, for every row and direction."""
    s,c = directions(count); return np.stack(np.broadcast_arrays(*(np.asarray(k,float)[:,None] for k in (cx,ys,cz))),-1),np.stack([s,0*s,c],-1)[None]


def turned(p, ys, cx, cz, count, rho):
    """The radius at which the line from an axis comes out of the last of the balls around these places, for every row and direction. -inf where it meets none. The rows are one pixel apart, and each has its own place of the axis. rho: the radius of the balls."""
    each = count/(2*np.pi); at = lambda k,a: (p[k,0]-np.asarray(cx)[a],p[k,2]-np.asarray(cz)[a])
    def across(k, a): x,z = at(k,a); r = np.hypot(x,z); return np.arctan2(x,z)*each,np.where(r>rho,np.arcsin(rho/np.maximum(r,rho)),np.pi)*each # A ball around the axis itself lies in every direction.
    def line(k, a, b): (x,z),s,c = at(k,a),np.sin(b/each),np.cos(b/each); return x*s+z*c,(p[k,1]-np.asarray(ys)[a])**2+(x*c-z*s)**2
    return balls((len(ys),count),p[:,1]-ys[0],rho,across,line,rho,True)


def needed(held, pad, ys, cx, cz, count, step):
    """The radius that a part has to have at least to go around others and the air around them, for every row and direction. Every place also covers what those next to it need, so that this holds between them too. step: how far apart the places on the others lie."""
    return nd.maximum_filter(np.maximum(turned(places_of(held),ys,cx,cz,count,air(pad,step)),0),3,mode=("nearest","wrap"))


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
    p = places_of(hold); k = cKDTree(g.reshape(-1,3)).query(p)[1]; p = p-g.reshape(-1,3)[k]; i,j = np.divmod(k,len(h)); way = rise[j]; high = (p*way).sum(1); rho = air(pad,step); m = np.linalg.norm(p-way*high[:,None],axis=1)<=rho; i,j = i[m],j[m]
    down,along = np.linalg.norm(b-a,axis=1)/(len(ts)-1),np.linalg.norm(np.roll(g,-1,1)-g,axis=-1); lift = above((len(ts),len(h)),i,j,high[m],rho,down[j],along[i,j],True)
    lift = covering(np.maximum(lift+cloth/2,0),(line/each,line/tight),True); return dict(kind="plate",root=a,mid=np.asarray(mid,float),rim=b,bulge=bulge,rise=rise,lift=lift,cloth=float(cloth),ts=ts)


def hair(sides, ys, held, head, pad, line, step, count, at, shown, ends):
    """The values of hair around a head: one smooth cover, as far out as it is measured, and full down to what it lies on.
    sides: left, right, back and front of it for every row of ys. held, head: the parts it lies on. pad: the air between. line: the width of a drawn line. at: solid.Views.
    shown: per view the signed distance to the outline of what is drawn of it, positive inside. ends: per view the signed distance to where it can go on, and how far the views disagree."""
    ys = np.asarray(ys,float); x0,x1,z0,z1 = (np.asarray(k,float) for k in sides); cx,cz = (x0+x1)/2,(z0+z1)/2; own = oval_radius(ys,*sides,count); axis,way = rays(ys,cx,cz,count); need = needed([*held,head],pad,ys,cx,cz,count,step); S = around(own,need,line,pad); s,c = way[0,:,0],way[0,:,2]
    turn = (np.roll(S,-1,1)-np.roll(S,1,1))*count/(4*np.pi)/np.maximum(S,1.); n = solid.unit(np.stack([s-turn*c,0*S,c+turn*s],-1)); looks = solid.faces(n.reshape(-1,3)) # How directly every view looks at the cover.
    face = lambda v: looks[v].reshape(S.shape); on = lambda R: axis+way*R[...,None]; ink = {v:np.clip(1+at.look(k,v,on(S))/line,0,1) for v,k in shown.items()}
    sure = lambda much: np.max([np.zeros(S.shape),*(np.where(face(v)>0,k,0) for v,k in much.items())],0) # A place is drawn as much as the view tells that shows it best, of those that see it from their own side.
    seen = sure(ink); R = np.maximum(S*seen+need*(1-seen),need) # What no view shows lies on what it goes around, with the air between.
    # It ends where the view it faces shows that it ends. A view tells that up to half of a right angle to the side. How far a place is beyond that is measured along the cover. On its axis nothing of it is left.
    p = on(R); keep = np.min([R,np.broadcast_to(np.minimum(ys-ys[0],ys[-1]-ys)[:,None],R.shape),*(np.maximum(at.look(free,v,p)+loose+.5,(np.arccos(np.clip(face(v),-1,1))-np.pi/4)*R) for v,free,loose in ends)],0)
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
    """The outer side, the inner one where it has one, and what lies between them, or between the outer side and the axis, where it ends."""
    i,j = sheet_net(q,size); p,on = sheet_at(q,*(k.ravel() for k in np.meshgrid(i,j,indexing="ij"))); shape = q["radius"].shape; keep = lambda i,j: read(q["keep"],corners(shape,i,j,True))[0]
    ends = np.stack(np.meshgrid(i[[0,-1]],j,indexing="ij")).reshape(2,-1); ends = ends[:,keep(*ends)>=0]; j = np.r_[j,shape[1]]; ends = np.hstack([ends,ending(keep(*np.meshgrid(i,j,indexing="ij")),i,j)]); return np.vstack([p[on],across(*sheet_at(q,*ends)[0],size)])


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
    return np.stack([np.stack([cx+r*np.sin(t),y,cz+r*np.cos(t)],-1) for r in (outer,inner)]),np.stack([keep>=0,(keep>=0)&(inner>0)])


def on_plate(q, size):
    """Both sides of the cloth, and its two edges."""
    g = cloth(q,size); n = solid.unit(np.cross(np.gradient(g,axis=0),np.roll(g,-1,1)-np.roll(g,1,1)))*q["cloth"]/2; t = q["ts"][[0,-1]][:,None,None]; i = [0,-1]
    edge = q["root"]+(q["rim"]-q["root"])*t+q["rise"]*q["lift"][i][...,None]; edge[...,1] -= q["bulge"]*(4*t*(1-t))[...,0]; return np.vstack([k.reshape(-1,3) for k in (g+n,g-n,edge)])


def on_field(q, size):
    """Both sides, at places between the pixels of the view, and what lies between them at the outline."""
    net = field_net(q,size); at = np.meshgrid(*net,indexing="ij"); p,on = field_at(q,*(k.ravel() for k in at)); ends = ending(read(q["edge"],corners(q["edge"].shape,*at,False))[0],*net); return np.vstack([p[on],across(*field_at(q,*ends)[0],size)])


def field_net(q, size): return [np.arange(0,k-1+1e-9,size) for k in q["edge"].shape]


def field_at(q, i, j):
    """The places of the front and of the back at these rows and columns of the tables, and which of them there are."""
    at = corners(q["edge"].shape,i,j,False); edge,mid,half = (read(q[k],at)[0] for k in ("edge","mid","half")); view = q["view"]; p = np.zeros((2,*np.shape(i),3)); p[...,solid.ALONG[view]],p[...,1],p[...,solid.INTO[view]] = dict(front=1,back=-1,side=q["facing"])[view]*(j+.5-q["origin"]),i+.5,np.stack([mid+half,mid-half])
    return p@np.asarray(q["turn"],float).T+q["move"],np.stack([edge>=0]*2)


def leaving(q, start, way, far, step):
    """How far one goes on these ways until one first comes out of a part, step by step and then between the last two steps. 0 for ways that do not come out of it."""
    start,way = np.broadcast_arrays(start,way); size = start.shape[:-1]; start,way = start.reshape(-1,3),way.reshape(-1,3); end = np.zeros(len(start)); was = np.zeros(len(start),bool); left = np.arange(len(start))
    for k in range(int(np.ceil(far/step))+1): on = out(q,start[left]+way[left]*(k*step))<=0; done = was[left]&~on; end[left[done]] = k*step; was[left] = on; left = left[~done]
    k = np.flatnonzero(end); start,way,b = start[k],way[k],end[k]; a = b-step
    for _ in range(int(np.ceil(np.log2(max(step,1.)/1e-3)))+1): mid = (a+b)/2; on = out(q,start+way*mid[:,None])<=0; a,b = np.where(on,mid,a),np.where(on,b,mid)
    end[k] = b; return end.reshape(size)


def met(q, start, way, far, step):
    """The places where one first comes out of a part on these ways. Ways that do not end in its surface give none."""
    b = leaving(q,start,way,far,step); on = b>0; start,way = np.broadcast_arrays(start,way); p = start[on]+way[on]*b[on][:,None]; return p[abs(out(q,p))<.05]


def on_limb(q, size):
    """From the middle of every section outward, and around both ends."""
    from shared.bones import axes,ends,field
    got = []
    for one in q["own"]:
        a,long,e,u,v = axes(one); t = np.asarray(one["t"],float); s = np.linspace(t[0],t[-1],int(np.ceil((t[-1]-t[0])*long/size))+1); wide = float(max(*one["w"],*one["d"],*ends(one))); h = np.linspace(0,2*np.pi,int(np.ceil(2*np.pi*wide/size))+3)[:-1]; bent = np.linspace(0,np.pi/2,int(np.ceil(np.pi/2*wide/size))+2)[1:]
        s,b = np.r_[np.full(len(bent),t[0]),s,np.full(len(bent),t[-1])],np.r_[-bent,0*s,bent]; cu,cv = (np.interp(s,t,one[k])[:,None,None] for k in ("cu","cv")); b = b[:,None,None]
        p = met(q,a+(s*long)[:,None,None]*e+cu*u+cv*v,np.cos(b)*(np.cos(h)[:,None]*u+np.sin(h)[:,None]*v)+np.sin(b)*e,2*wide+4*q["blend"],min(size,min(*one["w"],*one["d"])/2)); others = [*(l for l in q["own"] if l is not one),*q["near"]]
        got.append(p[field(one,p)<=np.min([field(l,p) for l in others],0,initial=np.inf)]) # Where another limb lies nearer, the skin is that one's.
    return np.vstack(got)


def on_head(q, size):
    """From the line where the face goes over into the side of the head outward, for every height, and the level end above."""
    ys = q["ys"]; y = np.linspace(ys[0],ys[-1]+q["tipped"],int(np.ceil((np.ptp(ys)+q["tipped"])/size))+2)[1:-1]; g = lambda k: np.interp(y,ys,np.broadcast_to(q[k],ys.shape)); wide = float(max(np.max(q["half"]),np.max(q["front"]-q["turn"])+np.max(q["bump"]),np.max(q["turn"]-q["back"])))
    side = lambda y,x,z: met(q,*rays(y,x,z,int(np.ceil(2*np.pi*wide/size))),2*wide,min(size,.5)); mid = np.array([np.broadcast_to(q["X"],ys.shape)[0],ys[0],np.broadcast_to(q["turn"],ys.shape)[0]]); top = side(*mid[[1,0,2],None]); return np.vstack([side(y,g("X"),g("turn")),across(np.broadcast_to(mid,top.shape),top,size)])


def on_ball(q, size):
    """From the middle outward."""
    wide = float(np.max(q["size"])); up = np.linspace(0,np.pi,int(np.ceil(np.pi*wide/size))+2)[:,None]; s,c = directions(int(np.ceil(2*np.pi*wide/size))+3); return met(q,np.asarray(q["mid"],float),np.stack([np.sin(up)*s,-np.cos(up)+0*s,np.sin(up)*c],-1),2*wide,min(size,np.min(q["size"])/2))


def on_several(q, size):
    """What lies on the surface of the whole."""
    p = np.vstack([sample(k,size) for k in q["parts"]]); return p[abs(out(q,p))<.1]


KINDS = dict(held=out_held,sheet=out_sheet,plate=out_plate,field=out_field,limb=out_limb,head=out_head,ball=out_ball,several=out_several)
SAMPLES = dict(sheet=on_sheet,plate=on_plate,field=on_field,limb=on_limb,head=on_head,ball=on_ball,several=on_several)


def sample(q, size):
    """Places on the surface of a part, about size apart, for whoever has to know where it lies or how wide it is."""
    return SAMPLES[q["kind"]](q,size)
