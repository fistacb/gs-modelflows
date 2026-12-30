"""Surfaces as corners and triangles. The placement hands these over; build.py lays splats on them and on nothing else.

A surface is a dict: p (corners), n (outward directions), f (triangles) and, once painted, rgb (a color per corner).
A shape that is changed is changed here, or before it gets here. Splats are laid anew afterwards.
"""
import numpy as np
from scipy import ndimage as nd
import solid


def unit(v): return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def facing(v, f):
    """Directions of the corners from the triangles around them, the larger ones counting more."""
    c = np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); out = np.zeros_like(v)
    for k in range(3): out += np.stack([np.bincount(f[:,k],c[:,i],len(v)) for i in range(3)],1)
    return unit(out)


def wrap(volume, soft=0.):
    """The surface where a volume is half full. One corner lies in every cell that the surface runs through."""
    a = nd.gaussian_filter(np.pad(volume.v,3),soft) if soft else np.pad(volume.v,3); full = a>=.5
    count = np.zeros(np.array(a.shape)-1,np.int8); corner = [(i,j,k) for i in (0,1) for j in (0,1) for k in (0,1)]
    part = lambda q,c: q[tuple(slice(s,q.shape[i]-1+s) for i,s in enumerate(c))]
    for c in corner: count += part(full,c)
    cell = np.argwhere((count>0)&(count<len(corner)))
    if not len(cell): raise ValueError("a part came out empty") # Placer.run goes on with the others and reports it.
    value = np.stack([a[tuple((cell+c).T)] for c in corner],1); at = np.zeros((len(cell),3)); hits = np.zeros(len(cell))
    for i,c in enumerate(corner):
        for j,d in enumerate(corner):
            if j<=i or np.abs(np.subtract(c,d)).sum()!=1: continue
            p,q = value[:,i],value[:,j]; m = (p>=.5)!=(q>=.5); t = np.where(m,(.5-p)/np.where(m,q-p,1),0)
            at += m[:,None]*(np.array(c)+t[:,None]*np.subtract(d,c)); hits += m
    at = cell+at/hits[:,None]
    ids = np.full(count.shape,-1,np.int32); ids[tuple(cell.T)] = np.arange(len(cell)); f = []
    for k in range(3):
        i,j = (k+1)%3,(k+2)%3; lo = [slice(1,-1)]*3; hi = list(lo); lo[k],hi[k] = slice(0,-1),slice(1,None)
        x,y = full[tuple(lo)],full[tuple(hi)]; e = np.argwhere(x!=y); e[:,i] += 1; e[:,j] += 1
        four = []
        for s,t in ((1,1),(0,1),(0,0),(1,0)): q = e.copy(); q[:,i] -= s; q[:,j] -= t; four.append(ids[tuple(q.T)])
        four = np.stack(four,1); out = full[tuple(e.T)]; four[~out] = four[~out][:,::-1]; f += [four[:,[0,1,2]],four[:,[0,2,3]]]
    slope = np.stack([nd.map_coordinates(np.gradient(a,axis=k),at.T,order=1) for k in range(3)],1)
    v = (at[:,[2,0,1]]-3)*volume.h+volume.low; n = -unit(slope[:,[2,0,1]]); f = np.vstack(f)
    # The grid counts height, depth, width. That is a turn of width, height, depth, so the triangles keep their sense.
    return dict(p=v,n=n,f=f)


def ends(m, room):
    """The surface up to where room, one number per corner, falls to zero. The border runs along that line, not along corners."""
    room = np.asarray(room,float); room = np.where(room==0,1e-9,room); f = m["f"]; on = room[f]>0; total = on.sum(1)
    keys = [k for k in m if k!="f"]; done = [f[total==3]]; new = {k:[m[k]] for k in keys}; at = len(m["p"])
    for want in (1,2):
        q,s = f[total==want],on[total==want]
        if not len(q): continue
        lone = (s if want==1 else ~s).argmax(1); r = np.arange(len(q)); a,b,c = (q[r,(lone+i)%3] for i in range(3)); two = []
        for other in (b,c):
            t = room[a]/(room[a]-room[other])
            for k in keys: new[k].append(m[k][a]+(m[k][other]-m[k][a])*t[:,None])
            two.append(at+r); at += len(q)
        done += [np.stack([a,*two],1)] if want==1 else [np.stack([two[0],b,c],1),np.stack([two[0],c,two[1]],1)]
    out = {k:np.vstack(q) for k,q in new.items()}; out["f"] = np.vstack(done); out["n"] = unit(out["n"]); return tidy(out)


def tidy(m):
    """Corners that no triangle uses are dropped, and corners at one place are one."""
    key = np.round(m["p"]*1e4).astype(np.int64); _,first,same = np.unique(key,axis=0,return_index=True,return_inverse=True); same = same.ravel()
    side = np.einsum("ij,ij->i",m["n"],m["n"][first][same])>0 # Two sides of a sheet without thickness stay two.
    to = np.where(side,first[same],np.arange(len(same))); f = to[m["f"]]; f = f[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2])]
    used,f = np.unique(f,return_inverse=True)
    return {**{k:q[used] for k,q in m.items() if k!="f"},"f":f.reshape(-1,3)}


def refine(m, size):
    """Edges longer than size get a corner in the middle, until there are none. The surface itself stays as it is."""
    keys = [k for k in m if k!="f"]; m = dict(m)
    while True:
        f = m["f"]; e = np.sort(np.stack([f,np.roll(f,-1,1)],-1),-1); long = np.linalg.norm(m["p"][e[...,0]]-m["p"][e[...,1]],axis=-1)>size
        if not long.any(): m["n"] = unit(m["n"]); return m
        code = e[...,0].astype(np.int64)*len(m["p"])+e[...,1]; some,which = np.unique(code[long],return_inverse=True); mid = np.full(f.shape,-1); mid[long] = len(m["p"])+which.ravel()
        a,b = some//len(m["p"]),some%len(m["p"])
        for k in keys: m[k] = np.vstack([m[k],(m[k][a]+m[k][b])/2])
        out = [f[~long.any(1)]]; total = long.sum(1)
        for turn in range(3):
            i,j,k = turn,(turn+1)%3,(turn+2)%3
            q = (total==1)&long[:,i]; g,h = f[q],mid[q]; out += [np.stack([g[:,i],h[:,i],g[:,k]],1),np.stack([h[:,i],g[:,j],g[:,k]],1)]
            q = (total==2)&~long[:,k]; g,h = f[q],mid[q]; out += [np.stack([h[:,i],g[:,j],h[:,j]],1),np.stack([g[:,i],h[:,i],h[:,j]],1),np.stack([g[:,i],h[:,j],g[:,k]],1)]
        g,h = f[total==3],mid[total==3]; out += [np.stack([g[:,0],h[:,0],h[:,2]],1),np.stack([h[:,0],g[:,1],h[:,1]],1),np.stack([h[:,2],h[:,1],g[:,2]],1),h]
        m["f"] = np.vstack(out)


def join(parts):
    """Several surfaces as one."""
    at = np.cumsum([0]+[len(q["p"]) for q in parts]); keys = [k for k in parts[0] if k!="f"]
    return {**{k:np.vstack([q[k] for q in parts]) for k in keys},"f":np.vstack([q["f"]+i for q,i in zip(parts,at)])}


def net(g, closed):
    """A surface through rows of places, g[row, place]. closed: the last place of a row is next to the first."""
    a,b = g.shape[:2]; i = np.arange(a*b).reshape(a,b); j = np.roll(i,-1,1); q = [i[:-1],i[1:],j[1:],j[:-1]]
    if not closed: q = [k[:,:-1] for k in q]
    q = [k.ravel() for k in q]; v = g.reshape(-1,3); f = np.vstack([np.stack([q[0],q[1],q[2]],1),np.stack([q[0],q[2],q[3]],1)])
    return dict(p=v,n=facing(v,f),f=f)


def turned(m):
    """The same surface with its two sides exchanged."""
    return {**m,"n":-m["n"],"f":m["f"][:,::-1]}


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


def filled(p, size):
    """What a surface encloses, as cells. In every cross section, along each of the three directions, what lies inside of a
    closed line is filled, so that a garment that is open below counts as full too. Returns the corner of the cells and the cells."""
    from scipy import ndimage as nd
    low = np.floor(p.min(0)/size).astype(int)-3; at = np.round(p/size).astype(int)-low; v = np.zeros(at.max(0)+4,bool); v[tuple(at.T)] = True; v = nd.binary_closing(v,np.ones((3,3,3))); out = v.copy()
    for k in range(3): out |= nd.binary_fill_holes(v,nd.generate_binary_structure(3,1)&(np.abs(np.indices((3,3,3))[k]-1)==0))
    return low,out


class Under:
    """Everything a garment is worn over, as one solid. Tells how far outside of it a place lies, negative inside, and the way out."""
    def __init__(self, solids, places, size, margin=16):
        """solids: from filled. places: the corners of the garment, which say how much space is needed."""
        from scipy import ndimage as nd
        self.size = size; self.low = np.floor(places.min(0)/size).astype(int)-margin; shape = np.ceil(places.max(0)/size).astype(int)+margin-self.low; v = np.zeros(shape,bool)
        for low,s in solids:
            a = np.maximum(low,self.low); b = np.minimum(low+s.shape,self.low+shape)
            if (a<b).all(): v[tuple(slice(*q) for q in zip(a-self.low,b-self.low))] |= s[tuple(slice(*q) for q in zip(a-low,b-low))]
        self.any = v.any(); d = (nd.distance_transform_edt(~v)-nd.distance_transform_edt(v)).astype(np.float32) if self.any else np.full(shape,np.inf,np.float32)
        self.d = nd.gaussian_filter(d,1.) if self.any else d

    def __call__(self, p):
        from scipy import ndimage as nd
        if not self.any: return np.full(len(p),np.inf),np.zeros((len(p),3))
        q = (p/self.size-self.low).T; at = lambda k,o: nd.map_coordinates(self.d,q+o*np.eye(3)[k][:,None],order=1,mode="nearest")
        return at(0,0)*self.size,unit(np.stack([at(k,1)-at(k,-1) for k in range(3)],1))


def over(m, own, new, gap, scale, size, turns=16):
    """A garment laid over what is under it on another body, from the inside out.

    m: its surface, already in the size and place for the new body. own: how far each corner lay outside of what is under it on
    its own body. new: Under, on the new body. Every corner keeps that room, up to gap. What has to give way takes the cloth
    around it along, both sides of it alike, so that it keeps its thickness and gets no step. A corner that was inside on its own
    body closes an end of the garment, across the body, and only goes along. Returns the surface, how far each corner went, and by how much something below still comes out."""
    from scipy import ndimage as nd
    p = m["p"].copy(); out = own>=0; room = np.where(out,np.minimum(own,gap)*scale,-np.inf); wide = 4.
    for turn in range(turns):
        d,way = new(p); lack = solid.over(d,room,np.inf)-d
        if not (lack>.05*size).any(): break
        push = lack[:,None]*way
        if turn<turns//2: # The last turns only make sure of the room.
            low = np.floor(p.min(0)/size).astype(int); at = tuple((np.floor(p/size).astype(int)-low).T); shape = [k.max()+1 for k in at]; flat = np.ravel_multi_index(at,shape)
            blur = lambda w: nd.gaussian_filter(np.bincount(flat,w,int(np.prod(shape))).reshape(shape),wide)[at]
            near = np.stack([blur(push[:,k]) for k in range(3)],1)/np.maximum(blur(np.ones(len(p))),1e-9)[:,None]
            short = np.maximum(lack-np.einsum("ij,ij->i",near,way),0); push = near+short[:,None]*way
        else: push = 2*push # On an even slope one step is enough. In a fold the way out turns, and only going on past it gets there.
        p += push
    left = float(np.maximum(-new(p)[0][out],0).max(initial=0)) # How far something below still comes out. Nothing, unless there was no room.
    return dict(m,p=p,n=facing(p,m["f"])),p-m["p"],left
