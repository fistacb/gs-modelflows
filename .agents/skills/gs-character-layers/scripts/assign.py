"""Which part every drawn pixel shows: the one that fits best, by one calculation for all parts.

Two things speak for a part at a pixel: how near the coarse answer of SAM 3 for it is, and how usual the color of the pixel is in that part, nearby and as a whole.
Both are chances, so they are multiplied. Pixels of one color that lie side by side are judged together, so that a border comes to lie on a change of color."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as nd

BINS = 32
SPREAD = 1.5
MISSED = .05
STEP = .2
LEAK = .98
TURNS = 2


def guided(guide, r):
    """An average over the neighbourhood that does not run across a change of color (guided filter). Returns the function that takes one picture."""
    box = lambda q: nd.uniform_filter(q,(2*r+1,2*r+1)+(0,)*(q.ndim-2),mode="nearest"); I = guide; m = box(I); C = box(I[...,:,None]*I[...,None,:])-m[...,:,None]*m[...,None,:]
    # A change of color counts as one if it is larger than what the picture varies by within its even places.
    even = np.median(np.trace(C,axis1=2,axis2=3))/3+1e-6; inv = np.linalg.inv(C+even*np.eye(3))
    def run(q):
        mq = box(q); a = np.einsum("...ij,...j",inv,box(I*q[...,None])-m*mq[...,None]); b = mq-(a*m).sum(-1); return (box(a)*I).sum(-1)+box(b)
    return run


def halfway(image, solid_):
    """An edge lies where the color is halfway between the paper and what is drawn there. A pixel at the paper that has less than half of it is paper.
    A mixed pixel has the hue of what is drawn beside it. Pale skin beside a dark line is as light, but has a hue of its own."""
    a = np.asarray(image,float); paper = np.median(a[~solid_],axis=0) if (~solid_).any() else np.full(3,255.); d = a-paper; off = np.linalg.norm(d,axis=-1); h,w = off.shape
    y,x = np.nonzero(solid_&nd.binary_dilation(~solid_,np.ones((3,3)))); j,i = np.indices((5,5)).reshape(2,-1)-2; v,u = np.clip(y[:,None]+j,0,h-1),np.clip(x[:,None]+i,0,w-1); k = off[v,u].argmax(1); n = d[v[np.arange(len(y)),k],u[np.arange(len(y)),k]]
    p = d[y,x]; t = (p*n).sum(1)/np.maximum((n*n).sum(1),1e-9); mixed = (t<.5)&(np.linalg.norm(p-t[:,None]*n,axis=1)<=off[y,x]/2); out = solid_.copy(); out[y[mixed],x[mixed]] = False; return out


def ink(image, solid_, line=1.):
    """The drawn lines, 0 to 1: how much darker a thin place is than what lies on both sides of it, against the line around the figure."""
    t = np.asarray(image,float).mean(-1); w = 2*int(np.ceil(line+1))+1; d = nd.grey_closing(t,size=(w,w))-t; rim = solid_&~nd.binary_erosion(solid_,iterations=2)
    return np.clip(d/max(np.quantile(d[rim],.75),1.),0,1)


def spread(m, stop, cell):
    """Like a blur as wide as cell, but it passes a drawn line only as far as the line is faint."""
    q = m.astype(float); down,right = np.minimum(1-stop[1:],1-stop[:-1]),np.minimum(1-stop[:,1:],1-stop[:,:-1])
    for _ in range(int(np.ceil(cell*cell/(2*STEP)))):
        a = down*(q[1:]-q[:-1])*STEP; b = right*(q[:,1:]-q[:,:-1])*STEP; q[:-1] += a; q[1:] -= a; q[:,:-1] += b; q[:,1:] -= b
    return q


def chances(image, first, solid_, count, cell):
    """The two chances for every part at every pixel, multiplied, as logarithms."""
    a = np.asarray(image,float); q = np.minimum((a/256*BINS).astype(int),BINS-1); h,w = first.shape; out = np.zeros((count+1,h,w),np.float32); least = 1/first.size; stop = np.where(solid_,ink(image,solid_),1.)*LEAK; total = (first>0).sum()
    for k in range(count+1):
        m = first==k
        if not m.any(): out[k] = -np.inf; continue
        # An answer of SAM 3 is off by about one cell. Now and then it misses a place altogether, and then a large part is as much likelier to show there as it is larger.
        near = (1-MISSED)*spread(m,stop,cell)+MISSED*m.sum()/total
        H = np.zeros((BINS,)*3); np.add.at(H,tuple(q[m].T),1); H = nd.gaussian_filter(H,SPREAD)
        out[k] = np.log(near)+np.log(H[tuple(np.moveaxis(q,-1,0))]/m.sum()+least)
    return out


def owners(image, first, solid_, count, cell, turns=None):
    """first: the coarse regions, 0 where none is known. solid_: the pixels that are drawn at all."""
    solid_ = halfway(image,solid_)
    a = nd.gaussian_filter(np.asarray(image,float),(.5,.5,0))/255; run = guided(a,int(np.ceil(cell))); o = np.where(solid_,first,0)
    for _ in range(turns or TURNS):
        L = chances(image,o,solid_,count,cell); L[0] = -np.inf; top = L.max(0); P = np.exp(L-top); P /= P.sum(0)
        o = np.where(solid_,np.stack([run(p) if p.any() else p-1 for p in P]).argmax(0),0)
    o = beside_lines(image,o,solid_); kept = worth(o,L,solid_); return enclosed(kept),kept!=o # A shine or a speck does not show the color of the part it lies on.


def beside_lines(image, owner, solid_):
    """A drawn line has the color of the line and not of a part, so its color does not tell whose it is. Each half of it goes to the colored area that is nearest."""
    dark = solid_&(ink(image,solid_)>.5); area = solid_&~dark
    if not area.any(): return owner
    j,i = nd.distance_transform_edt(~area,return_indices=True)[1]; return np.where(dark,owner[j,i],owner)


def worth(owner, L, solid_):
    """Every separate piece has to explain the drawing better by more than it takes to describe it: its place, and one of three directions for every step along its outline.
    Otherwise it is a shine or a speck of the part around it. Both ways are summed up over the piece, and the better one is taken."""
    out = owner.copy(); place = np.log(solid_.sum())
    for k in np.unique(owner[owner>0]):
        lab,n = nd.label(owner==k,np.ones((3,3))); size = np.bincount(lab.ravel()); size[0] = 0
        for i,s in enumerate(nd.find_objects(lab),1):
            s = tuple(slice(max(q.start-1,0),q.stop+1) for q in s); m = lab[s]==i; p = np.pad(m,1).astype(int); rim = np.abs(np.diff(p,axis=0)).sum()+np.abs(np.diff(p,axis=1)).sum()
            near = np.unique(owner[s][nd.binary_dilation(m)&~m]); near = near[near>0]; total = {int(j):float(L[j][s][m].sum()) for j in near}; total[int(k)] = float(L[k][s][m].sum())-(size.argmax()!=i)*(place+rim*np.log(3))
            out[s][m] = max(total,key=total.get)
    return out


def enclosed(owner):
    """What has the color of the paper but lies in the middle of one single part, such as the white of an eye, is that part. An opening between several parts is none of them."""
    out = owner.copy(); lab,n = nd.label(owner==0); grown = nd.grey_dilation(owner,size=3)
    least = np.where(owner>0,owner,owner.max()+1); low = nd.minimum(nd.grey_erosion(least,size=3),lab,range(1,n+1)); high = nd.maximum(grown,lab,range(1,n+1)); edge = np.unique(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]])
    one = np.r_[0,np.where(np.equal(low,high),high,0)].astype(int); one[edge] = 0; return np.where(owner==0,one[lab],out)
