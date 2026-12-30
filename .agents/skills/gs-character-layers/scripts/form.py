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


def out_of(form, p):
    """How far places lie outside of a part that goes around its axis, and whether they lie between its two ends in their own direction."""
    ys,r = form["ys"],form["radius"]; x,z = p[:,0]-np.interp(p[:,1],ys,form["cx"]),p[:,2]-np.interp(p[:,1],ys,form["cz"]); t = (np.arctan2(x,z)/(2*np.pi)%1)*r.shape[1]
    return np.hypot(x,z)-nd.map_coordinates(r,[p[:,1]-ys[0],t],order=1,mode="grid-wrap"),(p[:,1]>np.maximum(line_at(form,"begin",p),ys[0]))&(p[:,1]<np.minimum(line_at(form,"end",p),ys[-1]))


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


def plate(root, mid, rim, top, outline, gap, cloth, line, step):
    """A plate that grows out of a ring, such as a brim. root: the ring it starts from, going around mid. rim: its outer edge. top: its upper outline from the side, as (z, height), or None.
    outline: its upper outline in front, as (x, height). cloth: how thick it is. line: the width of a drawn line, step: the distance of two splats."""
    # Two places to a splat along the rim, so that the widest plate is as closed as a small one.
    round_ = np.linalg.norm(np.diff(np.r_[rim,rim[:1]],axis=0),axis=1).sum(); h = np.linspace(-np.pi,np.pi,int(np.ceil(2*round_/step))+1)[:-1]
    at = np.linspace(-np.pi,np.pi,len(root)+1)[:-1]; ring = np.stack([np.interp(h,at,root[:,i],period=2*np.pi) for i in range(3)],-1)
    ang = np.arctan2((rim[:,2]-mid[2])/np.ptp(rim[:,2]),(rim[:,0]-mid[0])/np.ptp(rim[:,0])); o = np.argsort(ang)
    edge = np.stack([nd.gaussian_filter1d(np.interp(h,ang[o],rim[o,i],period=2*np.pi),line/step,mode="wrap") for i in range(3)],-1)
    wide = np.linalg.norm(edge-ring,axis=1).max(); s = np.linspace(-gap/wide,1,int(2*wide))[:,None,None]; g = ring+(edge-ring)*s; t = s[...,0]
    if top is not None:
        # The side view shows how the plate bulges between its root and its rim. That holds in the plane of that view and fades to the sides. It never comes above its outline in front.
        share = np.clip(abs(np.sin(h)),0,1)[None]**2; up = np.interp(g[...,2],*top)-g[...,1]; up = np.where((g[...,2]>rim[:,2].min())&(g[...,2]<rim[:,2].max()),np.minimum(up,0),0)
        up = np.minimum(np.maximum(up,np.interp(g[...,0],*outline)-g[...,1]),0); clear = np.clip(t/max(gap/wide,1e-6),0,1)*np.clip((1-t)*wide/gap,0,1) # The two ends keep their measured places.
        g[...,1] += nd.gaussian_filter(up*share*clear,(line,2*line/step),mode=("nearest","wrap"))
    # Two sides, half the thickness of the cloth from the middle, that meet in the rim.
    n = mesh.net(g,True)["n"].reshape(g.shape); n = np.where(n[...,1:2]>0,-n,n); half = cloth/2; thick = half*np.sqrt(np.clip(1-np.clip((s*wide-wide+half)/half,0,1)**2,0,1))
    m = mesh.net(np.concatenate([g+n*thick,(g-n*thick)[::-1]]),True); up_ = (m["n"].reshape(-1,*g.shape[1:])[:len(g)]*n).sum()>0; return mesh.tidy(m if up_ else mesh.turned(m))


def faced(m, sign, wide, deep, to):
    """A piece that one view shows from in front and another one from the side, turned to where it faces. m: its surface, built toward the side view. sign: the side that view looks from.
    wide: its width in front, deep: its width from the side, to: (x, z) of the place it lies on, z on the surface below it."""
    full = float(np.hypot(wide,deep)); out = np.array([sign*deep,0,wide])/full; mid = (m["p"].min(0)+m["p"].max(0))/2; spin = np.array([[out[0]*sign,0,-out[2]*sign],[0,1,0],[out[2]*sign,0,out[0]*sign]])
    return dict(m,p=((m["p"]-mid)*[1,1,full/deep])@spin.T+[to[0],mid[1],to[1]]+out*np.ptp(m["p"][:,0])/2,n=solid.unit(m["n"]*[1,1,deep/full])@spin.T)


def face(f, v):
    """The head without hair, as one section for every height. f: for every height the middle X, half the width, the front without the nose, the back and the turn, where the face goes over into the side of the head;
    power: how flat the front is, bump and wide: how far the nose stands out and how wide it is there, C: the middle line of the face; hollow, deep: the bend of the front at the eyes and how much of it holds; tipped: how far the chin goes on below the last height."""
    ys = f["ys"]; gx,gz = v.line(0),v.line(2); bend = None
    if f["hollow"]:
        from scipy.interpolate import PchipInterpolator
        bend = PchipInterpolator(*f["hollow"][:2])
    for i,y in enumerate(v.line(1)):
        close = 1-max(y-ys[-1],0)/f["tipped"]
        if y<ys[0] or close<=0: continue
        g = lambda k: float(np.interp(y,ys,f[k])); half,c = g("half"),g("turn"); u = (gx-g("X"))/max(half*close,.5); fore,rear = max((g("front")-c)*close,.5),max((c-g("back"))*close,.5)
        s = np.where(gz>c,(gz-c)/fore,(gz-c)/rear)[:,None]; pw = np.where(s>0,g("power"),2.); ahead = g("bump")*np.exp(-((gx-g("C"))/g("wide"))**2) # The nose stands on the middle line of the face, wherever hair leaves its two edges.
        s = np.where(s>0,(gz[:,None]-c)/np.maximum(fore+ahead,.5)[None],s); u = abs(u); side = u
        if bend is not None and g("deep")>0: side = np.where(u<1,u+g("deep")*(bend(np.minimum(u,1))-u),u)
        r = (np.where(s>0,side[None],u[None])**pw+abs(s)**pw)**(1/pw); v.v[i] = np.clip(.5+(1-r)*min(half,fore,rear)/(2*v.h),0,1)


def flesh(shape, near, blend, places, size, h):
    """How far places on a grid of size, h apart, lie outside of the skin of a limb. Neighbours flow into each other, so the skin lies further out at a joint than either limb alone. blend 0: the limb by itself."""
    from shared.bones import field,melt
    f = np.min([field(l,places) for l in shape["own"]],0)
    if blend:
        close = abs(f)<4*blend+2*h; f[close] = melt(shape["own"]+near,places[close],blend)
        # The sections of two limbs meet at an angle, which leaves a line all around the joint. Skin runs on over it as softly as limbs flow into each other.
        f = nd.gaussian_filter(f.reshape(size),blend/h,mode="nearest").ravel()
    return np.maximum(f,places[:,1]-shape["floor"]) if "floor" in shape else f


# ---- from the values of a part to its solid and its surface

CELLS = 6e6 # About the largest grid that one part gets, so that a part takes seconds.


def grid(low, high, least=1.):
    low,high = np.asarray(low,float),np.asarray(high,float); return solid.Volume(low,high,max(least,(np.prod(high-low)/CELLS)**(1/3)))


def facing(v, view):
    """The place in a view of every column of cells one looks along there."""
    side = view=="side"; y,a = np.meshgrid(v.line(1),v.line(2 if side else 0),indexing="ij"); return np.stack([0*a,y,a] if side else [a,y,0*a],-1)


def along(v, view, t):
    """A value for every column of cells that a view looks along, given to all cells of the column."""
    return t[:,:,None] if view=="side" else t[:,None,:]


def inward(v, view):
    """How deep every cell lies in a view."""
    return v.line(0)[None,None] if view=="side" else v.line(2)[None,:,None]


def behind(v, view, mask, mid, half, at, line):
    """Fill a volume behind an outline of a view. mid, half: for every pixel the depth of its middle and half its thickness."""
    p = facing(v,view); _,(j,i) = nd.distance_transform_edt(~mask,return_indices=True); far = at.look(solid.evened(mask,line),view,p)
    h,m = np.minimum(at.look(half[j,i],view,p),4*far),at.look(mid[j,i],view,p) # The outline is that of the view, the thickness ends there within a quarter of itself.
    rows = np.flatnonzero((h>-v.h).any(1))
    if len(rows): r = slice(rows[0],rows[-1]+1); part = solid.Volume.__new__(solid.Volume); part.h = v.h; part.v = v.v[r]; part.fill(along(v,view,h[r])-abs(inward(v,view)-along(v,view,m[r])))


def outlined(q, at, line, step):
    """What one view shows of a part, as deep as mid and half say. more: the same for other views. wrist: a cuff in front, and between which depths the arm ends that comes out of it."""
    view,mask,mid,half,margin = q["view"],q["mask"],q["mid"],q["half"],q.get("margin",2.)
    y,x = np.nonzero(mask); a = np.sort(at.across(view,np.array([x.min(),x.max()+1.]))); d = [(mid-half)[mask].min(),(mid+half)[mask].max()]
    lo,hi = ([d[0],y.min(),a[0]],[d[1],y.max()+1,a[1]]) if view=="side" else ([a[0],y.min(),d[0]],[a[1],y.max()+1,d[1]])
    v = grid(np.subtract(lo,margin),np.add(hi,margin),step/2)
    for k in ((view,mask,mid,half),*q.get("more",[])): behind(v,*k,at,line)
    if q.get("wrist"):
        cuff,a,b = q["wrist"]; out = along(v,"front",np.maximum(-at.look(cuff,"front",facing(v,"front")),0)); z = inward(v,"front")
        v.v = np.minimum(v.v,np.clip(.5+np.minimum(b+out-z,z-a+out)/(2*v.h),0,1).astype(np.float32))
    return v


def ball(q, at, line, step):
    """An oval body around mid. size: half its width, height and depth."""
    mid,size = q["mid"],q["size"]; v = solid.Volume(mid-size-2,mid+size+2,step/2); Y,Z,X = np.meshgrid(v.line(1),v.line(2),v.line(0),indexing="ij")
    v.fill((1-np.sqrt(sum(((c-m)/k)**2 for c,m,k in zip((X,Y,Z),mid,size))))*size.min()); return v


def head(q, at, line, step):
    v = grid(q["low"],q["high"]); face(q,v); return v


def wound(q, at, line, step):
    """The solid of a part that goes around its axis."""
    v = grid(q["low"],q["high"]); v.fill(depth(q["form"],v)); return v


def skin(q, v, push, at, plain=False):
    """Signed distance of all cells to the skin of a limb. push: per view how far the skin gives way there. q["kept"] keeps what does not depend on that."""
    p = np.stack([k.ravel() for k in np.meshgrid(*(v.line(k) for k in (1,2,0)),indexing="ij")],1)[:,[2,0,1]]; key = plain,v.h,v.v.shape
    if key not in q["kept"]: q["kept"][key] = flesh(q,q["near"],0 if plain else q["blend"],p,v.v.shape,v.h)
    f = q["kept"][key]
    if not plain:
        for view,far in push.items(): f = f+at.look(far,view,p)
    return f.reshape(v.v.shape),p


def limb(q, push, at):
    """The solid of a limb as the clothes go around it, and which cells are its own. The round end of a limb inside of its neighbour is no skin. The neighbour has the skin there."""
    from shared.bones import field
    room = q["wide"]+4+2*q["blend"]; v = solid.Volume(q["low"]-room,q["high"]+room,2.); f,p = skin(q,v,push,at,q["drawn"]); v.fill(-f); i = np.flatnonzero(v.v.ravel()>=.5); mine = np.zeros(v.v.size,bool)
    mine[i] = np.min([field(l,p[i]) for l in q["own"]],0)<=np.min([field(l,p[i]) for l in q["near"]],0) if q["near"] else True; return v,mine.reshape(v.v.shape)


def limb_skin(q, v, at, line, step):
    """The skin of a limb up to where that of its neighbours begins."""
    from shared.bones import field
    room = q["wide"]+2*q["blend"]; v = grid(q["low"]-room,q["high"]+room); v.fill(-skin(q,v,q["push"],at)[0]); m = mesh.wrap(v)
    return mesh.ends(m,np.min([field(l,m["p"]) for l in q["near"]],0)-np.min([field(l,m["p"]) for l in q["own"]],0)+step) if q["near"] else m


def room(v, rooms, at):
    """How full every cell can be at most. rooms: per view the signed distance to where the part may lie, and how far the views disagree."""
    out = np.ones_like(v.v)
    for view,free,loose in rooms: out = np.minimum(out,along(v,view,np.clip(.5+(at.look(free,view,facing(v,view))+loose)/(2*v.h),0,1).astype(np.float32)))
    return out


def thick(own, round_, look, least, line):
    """Half the thickness of what is drawn, for every column of a volume. It ends evenly at the outline, not at the corners of the pixels."""
    _,(j,i) = nd.distance_transform_edt(~own,return_indices=True); return np.minimum(np.maximum(look(round_[j,i]),least),4*look(solid.evened(own,line)))


def reach(v, shown, at, line):
    """Every drawn pixel of the part has the part behind it. What the sections miss, such as a thin tip, goes on at the depth of the nearest place, as thick as it is wide.
    shown: per view the outline, half the width of what is drawn, and whether it goes on at the middle of the figure."""
    for view,own,round_,middle in shown:
        axis = 2 if view=="side" else 1; full = v.v>=.5; there = full.any(axis); p = facing(v,view); look = lambda t: at.look(t,view,p); miss = (look(own.astype(float))>=.5)&~there
        if not miss.any() or not there.any(): continue
        D = v.line(0 if view=="side" else 2); first,last = full.argmax(axis),full.shape[axis]-1-np.flip(full,axis).argmax(axis); mid = (D[first]+D[last])/2
        if middle: mid = np.where(there,mid,0.)
        _,(j,i) = nd.distance_transform_edt(~there,return_indices=True); mid = mid[j,i]; half = thick(own,round_,look,v.h,line); half = np.where(there,np.minimum(half,(D[last]-D[first])/2),half) # Where there is something already it gets no thicker.
        v.fill(along(v,view,half)-abs(inward(v,view)-along(v,view,mid)))


def stack(ys, strips, low, high):
    """One oval for every row of every strip: (first row, last row, left, right, first row, last row, back, front). Returns the solid and that of the first strip alone."""
    v = grid(low,high); trunk = None
    for a,b,x0,x1,a_,b_,z0,z1 in strips: m = (ys>=min(a,a_))&(ys<=max(b,b_)); solid.oval(v,ys[m],*(q[m] for q in (x0,x1,z0,z1))); trunk = v.v.copy() if trunk is None else trunk
    return v,trunk


def places(v, soft=0.):
    """Places on the surface of a solid, for whoever has to know how deep it lies."""
    return mesh.wrap(v,soft)["p"]


def around_held(v, hold, pad):
    """Only the air around what a part holds."""
    out = solid.Volume.__new__(solid.Volume); out.low,out.h,out.v = v.low,v.h,np.zeros_like(v.v)
    for s in hold: out.add(s,pad)
    return out.v


def closed(q, at, line, step):
    """A closed round shape. Where something comes out of it below, it goes around that, in depth in any case, and in front inside of its outline."""
    v = q["stack"]; free = room(v,q["rooms"],at)
    if q["foot"] is None: v.v = np.minimum(v.v,free)
    else: own,held = v.v,around_held(v,q["hold"],q["pad"]); v.v = np.maximum(solid.over(own,0*own,free),solid.over(0*own,held,room(v,[k for k in q["rooms"] if k[0]=="front"],at)))
    reach(v,q["shown"],at,line); return v


def closed_skin(q, v, at, line, step):
    m = mesh.wrap(v,1.); f = q["foot"]
    if f is None: return m
    x,y,z = m["p"].T; return mesh.ends(m,np.minimum(f[0]*x+f[1]*z+f[2]*z*z+f[3]-y,edge_of(m,q["ends"],at,q["gap"],True)))


def edge_of(m, ends, at, most, hem):
    """How far every place of a surface lies inside of its part. It ends where the view it faces shows that it ends. ends: per view the signed distance to where the part may lie, and how far the views disagree.
    All views look level. The cut end of a cloth looks up or down: it belongs to the front or to the back half. hem: the side view tells how far down each half goes. Strands have no common hem."""
    p,n = m["p"],m["n"]; out = np.full(len(p),np.inf); cut = abs(n[:,1])>np.sqrt(.5); n = np.where(cut[:,None],np.c_[0*n[:,:2],np.where(p[:,2]>=np.median(p[:,2]),1.,-1.)],solid.unit(n*[1,0,1]))
    for view,free,loose in ends:
        ahead = abs(n[:,0]) if view=="side" else n[:,2]*(1 if view=="front" else -1)
        if view=="side" and hem: ahead = np.where(cut,1.,ahead)
        out = np.where(ahead>np.sqrt(.5),np.minimum(out,at.look(free,view,p)+loose+.5),out)
    return np.minimum(out,most)


def clear_of_skin(v, bare, face, at):
    """Where a view shows skin, nothing of the hair lies between it and the viewer. The hair there is the one behind the head. bare: per view the signed distance to that skin, and how far the views disagree. face: the middle of the face, in x and z."""
    for view,skin_,loose in bare:
        side = view=="side"; far = at.look(skin_,view,facing(v,view))-loose; free = np.clip(.5-far/(2*v.h),0,1).astype(np.float32)
        ahead = -at.facing*(v.line(0)-face[0]) if side else v.line(2)-face[1]; back = np.clip(.5-ahead/(2*v.h),0,1).astype(np.float32); v.v = np.minimum(v.v,np.maximum(along(v,view,free),back[None,None] if side else back[None,:,None]))


def fringe(v, q, at, line):
    """A pixel of hair in the front view shows hair of the front half, not the inside of the hair behind the head. Where the side view shows
    skin at the depth of the strands above and below, the strand lies as far forward as the side view leaves room for it. Returns the share of the drawn hair that this moves."""
    own,round_ = q["fringe"]; Z = v.line(2); ahead = Z>q["face"][1]; p = facing(v,"front"); look = lambda t: at.look(t,"front",p); last = lambda m: m.shape[1]-1-m[:,::-1].argmax(1); drawn = look(own.astype(float))>=.5
    full = (v.v>=.5)&ahead[None,:,None]; there = full.any(1); miss = drawn&~there
    if not miss.any() or not there.any(): return None
    _,(j,i) = nd.distance_transform_edt(~there,return_indices=True); crest = Z[last(full)][j,i]
    most = solid.Volume.__new__(solid.Volume); most.low,most.h,most.v = v.low,v.h,room(v,q["rooms"],at).astype(np.float32); clear_of_skin(most,q["bare"],q["face"],at)
    free = (most.v>=.5)&ahead[None,:,None]&(Z[None,:,None]<=crest[:,None]); ok = miss&free.any(1); front = Z[last(free)]
    half = np.where(free.any(1),thick(own,round_,look,v.h,line),-v.h); add = solid.Volume.__new__(solid.Volume); add.low,add.h,add.v = v.low,v.h,np.zeros_like(v.v)
    add.fill(half[:,None]-abs(Z[None,:,None]-(front-half)[:,None])); v.v = np.maximum(v.v,np.minimum(add.v,most.v)); return float(ok.sum()/max(1,drawn.sum()))


def strands(q, at, line, step):
    """Strands around the head: a cover of the scalp, and on it one round strand for every stretch between two drawn lines, in every view. Their crests run through the measured outline.
    sides: left, right, back and front for every row of ys. deep: half a usual strand. locks: per view the outline and half the thickness of every strand. scalp: the solids that stay covered."""
    ys,sides,pad = q["ys"],q["sides"],q["pad"]; top,low = ys[0],ys[-1]; x0,x1,z0,z1 = sides; more = 6+pad; beyond = 4
    whole = grid(np.array([x0.min(),top,z0.min()])-more,np.array([x1.max(),low,z1.max()])+more); solid.oval(whole,np.r_[top-beyond,ys,low+beyond],*(np.r_[k[0],k,k[-1]] for k in sides))
    # It also goes around what it holds, by the one rule for all layers: inside of the room that the views leave it.
    held = around_held(whole,q["hold"],pad); Y = whole.line(1); held[(Y<top-beyond)|(Y>low+beyond)] = 0; whole.v = solid.over(whole.v,held,room(whole,q["rooms"],at)); reach(whole,q["shown"],at,line); shell = places(whole,1.)
    # As deep as half a usual strand below the crests lies the cover that they all rest on.
    inner = (nd.distance_transform_edt(np.pad(whole.v>=.5,1))[1:-1,1:-1,1:-1]-.5)*whole.h; v = solid.Volume.__new__(solid.Volume); v.low,v.h = whole.low,whole.h
    v.v = np.minimum(np.clip(.5+(inner-q["deep"])/(2*v.h),0,1),whole.v).astype(np.float32); v.v = np.maximum(v.v,np.minimum(around_held(whole,q["scalp"],pad),whole.v)) # The head stays covered.
    for view,own,half in q["locks"]:
        for sign in ((1,-1) if view=="side" else (1 if view=="front" else -1,)):
            deep = solid.depth_map(shell,own.shape,at,view,sign); have = np.isfinite(deep)
            if not (have&own).any(): continue
            _,(j,i) = nd.distance_transform_edt(~have,return_indices=True); crest = nd.gaussian_filter(np.where(have,deep,0)[j,i],line); half_ = np.maximum(half,step/2); behind(v,view,own,sign*(crest-half_),half_,at,line)
    v.v = np.minimum(v.v,room(v,q["rooms"],at)); reach(v,q["shown"],at,line); clear_of_skin(v,q["bare"],q["face"],at)
    if q["fringe"] is not None: q["moved"] = fringe(v,q,at,line)
    return v


def strands_skin(q, v, at, line, step):
    m = mesh.wrap(v,.5); y = m["p"][:,1]; return mesh.ends(m,np.minimum(np.minimum(y-q["ys"][0]+.5,q["ys"][-1]+1.5-y),edge_of(m,q["ends"],at,q["gap"],False)))


def mirrored(q, x):
    """The same surface on the other side. x: where its corners lie across there."""
    return {**q,**mesh.turned(dict(p=np.c_[x,q["p"][:,1:]],n=-q["n"]*[-1,1,1],f=q["f"]))}


# How the solid of every kind of shape is filled, whether others go around that solid, and how its surface is read off. A plate and what goes around an axis have their surface directly.
KINDS = dict(outline=(outlined,False,lambda q,v,*_: mesh.wrap(v)),ball=(ball,False,lambda q,v,*_: mesh.wrap(v)),head=(head,True,lambda q,v,*_: mesh.wrap(v,1.5)),limb=(None,False,limb_skin),
             around=(wound,True,lambda q,v,*_: around(q["form"])),closed=(closed,True,closed_skin),strands=(strands,True,strands_skin),plate=(None,False,lambda q,v,*_: plate(**q["form"])))


def refined(m, size): return mesh.refine(m,size)
