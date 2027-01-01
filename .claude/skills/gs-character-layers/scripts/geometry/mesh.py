"""Surfaces as corners and triangles. The placement hands these over; build.py lays splats on them and on nothing else.

A surface is a dict: p (corners), n (outward directions), f (triangles) and, once painted, rgb (a color per corner).
A shape that is changed is changed here, or before it gets here. Splats are laid anew afterwards.
"""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import common.solid as solid


def unit(v): return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def facing(v, f):
    """Directions of the corners from the triangles around them, the larger ones counting more."""
    c = np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); out = np.zeros_like(v)
    for k in range(3): out += np.stack([np.bincount(f[:,k],c[:,i],len(v)) for i in range(3)],1)
    return unit(out)


def ends(m, room):
    """The surface up to where room, one number per corner, falls to zero. The border runs along that line, not along corners."""
    room = np.asarray(room,float); f = m["f"]; rest = {k:[m[k]] for k in {*m}-{"f"}}; on = room[f]>0; total = on.sum(1); done = [f[total==3]]; at = len(m["p"])
    # One corner that stays gives one triangle, one that goes leaves a square, which is two.
    for want,lone,left in ((1,on,((0,3,4),)),(2,~on,((3,1,2),(3,2,4)))):
        q = f[total==want]; first = lone[total==want].argmax(1); r = np.arange(len(q)); a,b,c = (q[r,(first+i)%3] for i in range(3))
        for other in (b,c):
            t = room[a]/(room[a]-room[other])
            for k in rest: rest[k].append(m[k][a]+(m[k][other]-m[k][a])*t[:,None])
        five = np.stack([a,b,c,at+r,at+len(q)+r],1); done += [five[:,list(k)] for k in left]; at += 2*len(q)
    out = {k:np.vstack(q) for k,q in rest.items()}; return tidy({**out,"n":unit(out["n"]),"f":np.vstack(done)})


def tidy(m):
    """Corners that no triangle uses are dropped, and corners at one place are one."""
    _,first,same = np.unique(np.round(m["p"]*1e4).astype(np.int64),axis=0,return_index=True,return_inverse=True); used,f = np.unique(first[same.ravel()][m["f"]],return_inverse=True)
    return {**{k:m[k][used] for k in {*m}-{"f"}},"f":f.reshape(-1,3)}


def refine(m, size):
    """Edges longer than size get a corner in the middle, until there are none. The surface itself stays as it is."""
    rest = {k:m[k] for k in {*m}-{"f"}}; f = m["f"]; far = np.linalg.norm(m["p"][f]-m["p"][np.roll(f,-1,1)],axis=-1).max()
    for _ in range(int(np.ceil(np.log2(max(far/size,1))))+1):
        e = np.sort(np.stack([f,np.roll(f,-1,1)],-1),-1); long = np.linalg.norm(rest["p"][e[...,0]]-rest["p"][e[...,1]],axis=-1)>size; count = len(rest["p"])
        code = e[...,0].astype(np.int64)*count+e[...,1]; some,which = np.unique(code[long],return_inverse=True); mid = np.full(f.shape,-1); mid[long] = count+which.ravel()
        for k in rest: rest[k] = np.vstack([rest[k],(rest[k][some//count]+rest[k][some%count])/2])
        total = long.sum(1); six = np.c_[f,mid]; out = [f[total==0]]
        for turn in range(3):
            i,j,k = turn,(turn+1)%3,(turn+2)%3
            for q,four in (((total==1)&long[:,i],((i,i+3,k),(i+3,j,k))),((total==2)&~long[:,k],((i+3,j,j+3),(i,i+3,j+3),(i,j+3,k))),(total==3,((i,i+3,k+3),))): out += [six[q][:,list(t)] for t in four]
        f = np.vstack([*out,mid[total==3]])
    return {**rest,"n":unit(rest["n"]),"f":f}


def net(g):
    """A surface through rows of places, g[row, place]. The last place of a row is next to the first."""
    i = np.arange(g.shape[0]*g.shape[1]).reshape(g.shape[:2]); j = np.roll(i,-1,1); q = [k.ravel() for k in (i[:-1],i[1:],j[1:],j[:-1])]; v = g.reshape(-1,3); f = np.vstack([np.stack(q[:3],1),np.stack([q[0],*q[2:]],1)])
    return dict(p=v,n=facing(v,f),f=f)


def calm(m, width):
    """The directions of a surface, each averaged with those around it as far as width along the surface. A view is chosen by them, and unevenness finer than a drawn line is not seen in any view."""
    from scipy.sparse import coo_matrix
    f,n = m["f"],unit(m["n"]); i,j = f.ravel(),np.roll(f,-1,1).ravel(); size = float(np.linalg.norm(m["p"][i]-m["p"][j],axis=1).mean()); k = len(n)
    near = coo_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[j,i])),(k,k)).tocsr(); near.data[:] = 1; much = np.asarray(near.sum(1)).ravel()[:,None]+1
    for _ in range(int(np.ceil((width/size)**2))): n = (near@n+n)/much # So many steps of one edge reach that far.
    return unit(n)


def lay(m, step):
    """Places for splats, one to every square of step by step on the surface, with direction and color. Each is a place of
    the surface itself."""
    v,f = m["p"],m["f"]; p = v[f]; long = np.linalg.norm(p-np.roll(p,-1,1),axis=2).max(1); parts = np.maximum(np.ceil(2*long/step),1).astype(int)
    P,T,W = [],[],[]
    for k in np.unique(parts):
        q = np.flatnonzero(parts==k); i,j = (g.ravel() for g in np.meshgrid(np.arange(k),np.arange(k),indexing="ij")); up = i+j<k; down = i+j<k-1
        w = np.vstack([np.c_[i[up]+1/3,j[up]+1/3],np.c_[i[down]+2/3,j[down]+2/3]])/k; w = np.c_[1-w.sum(1),w]
        P.append(np.einsum("wk,tkd->twd",w,p[q]).reshape(-1,3)); T.append(np.repeat(q,len(w))); W.append(np.tile(w,(len(q),1)))
    P,T,W = np.vstack(P),np.concatenate(T),np.vstack(W); mix = lambda a: np.einsum("nk,nkd->nd",W,a[f[T]])
    n = unit(mix(m["n"])); cell = np.floor(P/step).astype(np.int64); off = np.linalg.norm(P/step-cell-.5,axis=1); cell -= cell.min(0); size = cell.max(0)+1
    # The two sides of a thin sheet are two surfaces.
    main = np.abs(n).argmax(1); side = n[np.arange(len(n)),main]>0
    key = ((cell[:,0]*size[1]+cell[:,1])*size[2]+cell[:,2])*2+side; o = np.lexsort((off,key)); first = o[np.r_[True,np.diff(key[o])>0]]
    return P[first],n[first],np.einsum("nk,nkd->nd",W[first],m["rgb"][f[T[first]]])


class Under:
    """Everything a garment is worn over. Tells how far outside of it a place lies, negative inside, and the way out."""
    def __init__(self, parts):
        """parts: the surfaces of what lies below, each with p and n."""
        self.parts = [(cKDTree(m["p"]),m["p"],m["n"]) for m in parts]

    def __call__(self, p):
        """The nearest corner of every part tells how far away it is, and its direction on which side. The part with the smallest value counts."""
        d,way = [],[]
        for tree,q,n in self.parts: far,i = tree.query(p); d.append(far*np.sign(((p-q[i])*n[i]).sum(1))); way.append(n[i])
        k = np.argmin(d,0),np.arange(len(p)); return np.stack(d)[k],np.stack(way)[k]


def over(m, own, new, gap, scale, size, turns=8):
    """A garment laid over what is under it on another body, from the inside out.

    m: its surface, already in the size and place for the new body. own: how far each corner lay outside of what is under it on
    its own body. new: Under, on the new body. Every corner keeps that room, up to gap. What has to give way takes the cloth
    around it along, both sides of it alike, so that it keeps its thickness and gets no step. A corner that was inside on its own
    body closes an end of the garment, across the body. Returns the surface, how far each corner went, and by how much something below still comes out."""
    p = m["p"].copy(); room = np.minimum(own,gap)*scale; wide = 4.
    for _ in range(turns):
        d,way = new(p); lack = solid.over(d,room,np.inf)-d; push = lack[:,None]*way
        low = np.floor(p.min(0)/size).astype(int); at = tuple((np.floor(p/size).astype(int)-low).T); shape = [k.max()+1 for k in at]; flat = np.ravel_multi_index(at,shape)
        blur = lambda w: nd.gaussian_filter(np.bincount(flat,w,int(np.prod(shape))).reshape(shape),wide)[at]
        near = np.stack([blur(push[:,k]) for k in range(3)],1)/np.maximum(blur(np.ones(len(p))),1e-9)[:,None]; p += near+np.maximum(lack-np.einsum("ij,ij->i",near,way),0)[:,None]*way
    for _ in range(turns): d,way = new(p); p += 2*(solid.over(d,room,np.inf)-d)[:,None]*way # Only to make sure of the room. On an even slope one step is enough. In a fold the way out turns, and only going on past it gets there.
    return dict(m,p=p,n=facing(p,m["f"])),p-m["p"],float(np.maximum(np.minimum(room,0)-new(p)[0],0).max(initial=0))
