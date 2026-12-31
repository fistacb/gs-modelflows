"""Surfaces from the values of parts. A part is a dict of numbers and arrays, and shape.out says how far a place lies outside of it. Every surface here is a net of rows and directions, or of the pixels of a view, whose corners lie where that is zero.

A surface is a dict: p (corners), n (outward directions), f (triangles) and, once painted, rgb (a color per corner). See mesh.py.
"""
import numpy as np
from scipy import ndimage as nd

import form
import mesh
import shape
import solid
from color import color
from schema import kept,save_surfaces
from shape import between

FLAT = .03 # How far, in pixels, the middle of an edge may lie inside of a round line that it follows.
MOST = 1e4 # Stands for a part that goes on without an end, in pixels.


def pieces(radius, angle, size):
    """Into how many edges a round line is divided: none much longer than size, and none that cuts off more than FLAT of the round."""
    r = max(float(radius),FLAT); return max(int(np.ceil(angle*r/size)),int(np.ceil(angle/(2*np.arccos(1-min(FLAT/r,1))))),3)


def read(table, i, j, wrap=False):
    """A table between its places, joined in straight lines. wrap: its last column is next to the first."""
    a,b = table.shape; i0 = np.clip(np.floor(i).astype(int),0,max(a-2,0)); j0 = np.floor(j).astype(int); s,t = i-i0,j-j0; i1 = np.minimum(i0+1,a-1); j0,j1 = (q%b if wrap else np.clip(q,0,b-1) for q in (j0,j0+1))
    return (table[i0,j0]*(1-t)+table[i0,j1]*t)*(1-s)+(table[i1,j0]*(1-t)+table[i1,j1]*t)*s


def sheeted(i, j, room):
    """A flat net over the rows i and columns j of a table, up to the line where room, one number per corner, falls to zero. Its corners are places in the table."""
    at = np.stack([*np.meshgrid(i,j,indexing="ij"),np.zeros((len(i),len(j)))],-1); k = np.arange(room.size).reshape(room.shape); a,b,c,d = (q.ravel() for q in (k[:-1,:-1],k[1:,:-1],k[1:,1:],k[:-1,1:]))
    return mesh.ends(dict(p=at.reshape(-1,3),n=np.tile([0.,0.,1.],(room.size,1)),f=np.vstack([np.stack([a,b,c],1),np.stack([a,c,d],1)])),room.ravel())


def whole(p, f):
    """The surface with one corner at every place, without triangles that have no area, because corners of them lie at one place."""
    m = mesh.tidy(dict(p=p,n=np.zeros_like(p),f=f)); f = m["f"]; m = mesh.tidy(dict(m,f=f[(f!=np.roll(f,-1,1)).all(1)])); return dict(m,n=mesh.facing(m["p"],m["f"]))


def volume(p, f): return float(np.einsum("ij,ij->",p[f[:,0]],np.cross(p[f[:,1]],p[f[:,2]]))/6)


def doubled(outer, inner, f, same):
    """Two surfaces that have the same net, the second one with its sides exchanged, and what lies between their borders. Where the two meet at the border there is nothing between them.
    same: a number for every corner. Corners with one number are one place of the net, so there is no border between them."""
    count = len(outer); a,b = f.ravel(),np.roll(f,-1,1).ravel(); some = int(same.max())+1; edge = ~np.isin(same[a].astype(np.int64)*some+same[b],same[b].astype(np.int64)*some+same[a]); a,b = a[edge],b[edge]
    return whole(np.vstack([outer,inner]),np.vstack([f,f[:,::-1]+count,np.stack([b,a,a+count],1),np.stack([b,a+count,b+count],1)]))


def crossing(q, start, way, far):
    """How far one goes from start until one comes out of a part. far: a distance at which one is outside."""
    lo,hi = np.zeros(way.shape[:-1]),np.broadcast_to(np.asarray(far,float),way.shape[:-1]).copy()
    for _ in range(int(np.ceil(np.log2(max(float(hi.max()),1.)/1e-5)))): mid = (lo+hi)/2; inside = shape.out(q,start+way*mid[...,None])<=0; lo,hi = np.where(inside,mid,lo),np.where(inside,hi,mid)
    return (lo+hi)/2


def sheet(q, size):
    """What goes around an axis. The net is that of its tables, with as many rows and directions between as size asks for."""
    ys,r = np.asarray(q["ys"],float),np.asarray(q["radius"],float); rows,count = r.shape; inner,keep = (np.broadcast_to(np.asarray(q[k],float),r.shape) for k in ("inner","keep")); keep = np.clip(keep,-MOST,MOST)
    i = between(np.arange(rows),np.diff(ys),size); j = between(np.arange(count+1),np.full(count,2*np.pi*r.max()/count),size); m = sheeted(i,j,read(keep,i[:,None],j[None],True))
    i,j = m["p"][:,0],m["p"][:,1]%count; f = m["f"][:,::-1]; t = j*2*np.pi/count; y,x,z = (np.interp(i,np.arange(rows),q[k]) for k in ("ys","cx","cz")); at = lambda k: np.stack([x+k*np.sin(t),y,z+k*np.cos(t)],1)
    outer = at(read(r,i,j,True))
    if not (inner>0).any(): return whole(outer,f) # It is full as far as its axis.
    _,same = np.unique(np.round(np.stack([i,j],1)*1e4).astype(np.int64),axis=0,return_inverse=True); return doubled(outer,at(read(inner,i,j,True)),f,same.ravel())


def plate(q, size):
    """What grows out of a ring, half of the cloth to both sides of its middle. Both of its edges are round. The middle ends half of the cloth before them, measured along the way from the root to the rim."""
    ts,root,rim,rise,bulge,lift = (np.asarray(q[k],float) for k in ("ts","root","rim","rise","bulge","lift")); count = len(root); half = q["cloth"]/2
    t = between(ts,np.diff(ts)*np.linalg.norm(rim-root,axis=1).max(),size); h = between(np.arange(count+1),np.maximum(*(np.linalg.norm(np.roll(k,-1,0)-k,axis=1) for k in (root,rim))),size)[:-1]
    ring = lambda k: np.stack([np.interp(h,np.arange(count+1),np.r_[c,c[:1]]) for c in k.T],1)
    a,b,up = ring(root),ring(rim),ring(rise); swell = ring(bulge[:,None])[:,0]
    def middle(t): s = t[...,None]; g = a+(b-a)*s+up*read(lift,np.interp(t,ts,np.arange(len(ts))),np.broadcast_to(h,t.shape),True)[...,None]; g[...,1] -= swell*4*t*(1-t); return g
    t = np.repeat(t[:,None],len(h),1); g = middle(t); far = np.r_[np.zeros((1,len(h))),np.cumsum(np.linalg.norm(np.diff(g,axis=0),axis=-1),0)]
    less = np.minimum(half,far[-1]*.49) # A way that is shorter than the cloth is thick keeps a little of its middle, which has a direction.
    first,last = (np.array([np.interp(k,x,t[:,0]) for k,x in zip(to,far.T)]) for to in (less,far[-1]-less)); g = middle(first+(last-first)*(t-t[0])/(t[-1]-t[0]))
    n = mesh.net(g)["n"].reshape(g.shape).copy(); turn = np.linspace(0,np.pi,pieces(half,np.pi,size)+1)[1:-1,None,None]; rounds = []
    for k,near in ((-1,-2),(0,1)): # The rim, then the root.
        along = mesh.unit(np.roll(g[k],-1,0)-np.roll(g[k],1,0)); n[k] = mesh.unit(n[k]-(n[k]*along).sum(1)[:,None]*along); out = np.cross(along,n[k]); out *= np.sign((out*(g[k]-g[near])).sum(1))[:,None]; rounds.append(g[k]+half*(np.cos(turn)*n[k]+np.sin(turn)*out))
    top,low = g+half*n,g-half*n; m = mesh.net(np.concatenate([top,rounds[0],low[::-1],rounds[1][::-1],top[:1]])); return whole(m["p"],m["f"][:,::int(np.sign(volume(m["p"],m["f"])))])


def field(q, size):
    """What one view shows, half of its thickness to both sides of its middle, on the pixels of that view."""
    tables = [np.asarray(q[k],float) for k in ("edge","mid","half")]; edge = tables[0]; k,o = solid.ALONG[q["view"]],solid.INTO[q["view"]]; turn = np.asarray(q["turn"],float); way = dict(front=1,back=-1,side=q["facing"])[q["view"]] # Which way the columns run, as in solid.Views.
    i,j = (between(np.arange(a,b+1),np.ones(b-a),size) for a,b in ((max(c.min()-1,0),min(c.max()+1,n-1)) for c,n in zip(np.nonzero(edge>0),edge.shape))); m = sheeted(i,j,read(edge,i[:,None],j[None])); i,j = m["p"][:,0],m["p"][:,1]; mid,half = (read(c,i,j) for c in tables[1:]); half = np.maximum(half,0)
    def at(deep): p = np.zeros((len(i),3)); p[:,k],p[:,1],p[:,o] = way*(j+.5-q["origin"]),i+.5,deep; return p@turn.T+np.asarray(q["move"],float)
    ways = np.eye(3)[[1,k,o]]*[[1],[way],[1]]; side = int(np.sign(np.linalg.det(ways)*np.linalg.det(turn))) # Whether rows, columns and depth turn like height, width and depth do.
    return doubled(at(mid+half),at(mid-half),m["f"][:,::side],np.arange(len(i)))


def limb(q, size):
    """The skin around bones. Every bone gets rings around it, and rings around both of its ends that close toward its direction. Where another bone lies nearer by more than the largest radius of this one, that one alone has the skin. Up to there both have the same. A way that does not come out of the skin gives no corner. Below the floor there is none, and the surface is level there."""
    from shared.bones import axes,ends
    got = []
    for one in q["own"]:
        a,long,e,u,v = axes(one); t = np.asarray(one["t"],float); s = between(t,np.diff(t)*long,size); step = min(size,min(*one["w"],*one["d"])/2); w,d = (np.interp(s,t,one[k]) for k in ("w","d")); wide = float(max(w.max(),d.max())); h = np.linspace(0,2*np.pi,pieces(wide,2*np.pi,size)+1)[:-1]; first,last = ends(one)
        tip = lambda c: np.linspace(0,np.pi/2,pieces(max(c,wide),np.pi/2,size)+1)[1:]; lo,hi = tip(first)[::-1],tip(last); rows = np.r_[np.full(len(lo),s[0]),s,np.full(len(hi),s[-1])]; bent = np.r_[lo,0*s,hi]; to = np.r_[np.full(len(lo),-first),0*s,np.full(len(hi),last)]
        w,d,cu,cv = (np.interp(rows,t,one[k])[:,None,None] for k in ("w","d","cu","cv")); start = a+rows[:,None,None]*long*e+cu*u+cv*v; c,z = np.cos(h)[:,None],np.sin(h)[:,None]
        way = mesh.unit(np.where(bent<np.pi/2,np.cos(bent),0)[:,None,None]*(w*c*u+d*z*v)+(np.sin(bent)*to)[:,None,None]*e)
        skin = dict(q,floor=np.inf); others = [*(l for l in q["own"] if l is not one),*q["near"]]; far = 2*max(wide,first,last)+q["blend"]*(1+np.log(1+len(others))) # So far out no bone of its own thickness reaches, however softly it flows into others.
        reach = shape.leaving(skin,start,way,far,step); m = mesh.net(start+way*reach[...,None]); m["f"] = m["f"][(reach.ravel()[m["f"]]>0).all(1)]; m["from"] = np.broadcast_to(start,way.shape).reshape(-1,3); above,below = (mesh.ends(m,side*(q["floor"]-m["p"][:,1])) for side in (1,-1))
        below["p"] = below["from"]+(below["p"]-below["from"])*((q["floor"]-below["from"][:,1])/(below["p"][:,1]-below["from"][:,1]))[:,None] # What would lie below goes back toward the bone as far as the floor.
        m = joined([above,below]); m = whole(m["p"],m["f"]); got.append(mesh.ends(m,wide-form.beside(dict(own=[one],near=others),m["p"])))
    return joined(got)


def joined(parts):
    """Several surfaces as one."""
    first = np.cumsum([0,*(len(m["p"]) for m in parts)]); return dict(p=np.vstack([m["p"] for m in parts]),n=np.vstack([m["n"] for m in parts]),f=np.vstack([m["f"]+k for m,k in zip(parts,first)]))


def head(q, size):
    """The head, one ring for every height around the place where the face goes over into the side of the head. It ends level above and below."""
    ys = np.asarray(q["ys"],float); end = ys[-1]+q["tipped"]; sides = np.stack([np.broadcast_to(k,ys.shape) for k in (q["half"],np.subtract(q["front"],q["turn"]),np.subtract(q["turn"],q["back"]))])
    knots = np.unique(np.r_[ys,np.clip(end-q["tipped"]*.5/np.maximum(sides[:,-1],.5),ys[-1],end),end]) # Below the last row the sections shrink evenly, each side of them until it is half a pixel wide.
    wide = np.stack([np.interp(knots,np.r_[ys,end],np.r_[k,0]) for k in sides]); y = between(knots,np.hypot(np.diff(knots),abs(np.diff(wide)).max(0)),size); y = np.clip(y,y[0]+1e-3,y[-1]-1e-3); at = lambda k: np.interp(y,ys,np.broadcast_to(q[k],ys.shape))
    start = np.stack([at("X"),y,at("turn")],1)[:,None]; wide = float(sides.max()); s,c = form.directions(pieces(wide,2*np.pi,size)); way = np.broadcast_to(np.stack([s,0*s,c],1),(len(y),len(s),3))
    g = start+way*crossing(q,start,way,2*(wide+float(np.max(q["bump"]))+1))[...,None]; lid = lambda k: np.broadcast_to(start[k],g[k].shape)[None]; m = mesh.net(np.concatenate([lid(0),g,lid(-1)])); return whole(m["p"],m["f"][:,::-1])


def ball(q, size):
    """An oval body around mid. size of the part: half its width, height and depth."""
    r = np.asarray(q["size"],float); up = np.linspace(0,np.pi,pieces(r.max(),np.pi,size)+1)[1:-1]; s,c = form.directions(pieces(r.max(),2*np.pi,size)); g = np.zeros((len(up)+2,len(s),3)); g[0,:,1],g[-1,:,1] = -1,1
    g[1:-1] = np.stack([np.outer(np.sin(up),s),np.outer(-np.cos(up),1+0*s),np.outer(np.sin(up),c)],-1); m = mesh.net(np.asarray(q["mid"],float)+g*r); return whole(m["p"],m["f"][:,::-1])


def several(q, size):
    """Parts that are one thing. Of each there is what lies outside of all others and inside of all that they have to stay within."""
    got = []
    for k,one in enumerate(q["parts"]): m = made(one,size); got.append(mesh.ends(m,np.min([np.full(len(m["p"]),MOST),*(shape.out(l,m["p"]) for i,l in enumerate(q["parts"]) if i!=k),*(-shape.out(l,m["p"]) for l in q["within"])],0)))
    return joined(got)


KINDS = dict(sheet=sheet,plate=plate,field=field,limb=limb,head=head,ball=ball,several=several)


def made(q, size):
    """The surface of a part from its values. size: about how far its corners lie apart, in pixels. Tables that are finer keep their own places."""
    return KINDS[q["kind"]](q,size)


def painted(part, sheet):
    """The surface of a placed part at its place, with a color for every corner. part: see place.Placer.kept. sheet: the views that show it."""
    m = form.refined(made(part["value"],part["size"]),part["size"]); return dict(m,p=m["p"]+part["move"],rgb=np.clip(color(part["color"],sheet,sheet.line,m["p"],form.calm(m,sheet.line)),0,255))


def build(work):
    """From placed/ to surface/: the surface of every part, made once."""
    sheets = {k:solid.views_from(q) for k,q in kept(work/"placed/ink.npz").items()}; save_surfaces(work,{n:painted(q,sheets[q["drawn"]]) for n,q in kept(work/"placed/values.npz").items()})
