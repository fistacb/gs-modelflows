"""The rim of a plate that stands out all around: one closed curve, so that the plate from its root to this curve looks in every view as it is drawn.

A place of the rim is given by its angle t: x = cx+hx*cos(t), and z runs from the widest place to the front for sin(t)>0 and to the back for sin(t)<0.
Its height is a sum of waves. The plate goes straight from the root to the rim. What a view shows as its upper line is the highest place of the plate in that
column, be it on the rim or not, and the lower line the lowest one. That holds for a level plate, a leaning one and a bent one alike."""
from __future__ import annotations
import numpy as np

WAVES = 8
UPPER,LOWER,REACH,CLEAR = range(4)
OTHERS = .1 # The views of a drawing do not agree to the pixel. A pixel off in the first one, the front, counts as much as ten in the others.


LEAST,MOST = np.array([-np.inf,-np.inf,-np.inf,0.]),np.array([np.inf,np.inf,0.,np.inf]) # How far each kind of line can lie off: an outline either way, a bound only to the side on which it is broken.


def counting(seen): return np.r_[1.,np.full(len(seen)-1,OTHERS)] # How much every view counts.


def waves(t): return np.stack([np.ones_like(t)]+[f(k*t) for k in range(1,WAVES+1) for f in (np.cos,np.sin)],-1)


def place(t, plan):
    """Where in the plan these angles lie."""
    cx,hx,zm,zf,zb = plan; s = np.sin(t); return cx+hx*np.cos(t),zm+np.maximum(s,0)*(zf-zm)+np.minimum(s,0)*(zm-zb)


class Plate:
    """Places all over the plate, and in which column of every view each of them lies. root: x, y, z of the line it grows from, by the direction seen from the middle of the plan."""
    def __init__(self, plan, root, mid, facing, count=720, steps=12):
        cx,hx,zm,zf,zb = plan; t = np.arange(count)*2*np.pi/count; x,z = place(t,plan); turn = np.arctan2((z-mid[2])/(zf-zb),(x-mid[0])/(2*hx)); at = np.linspace(-np.pi,np.pi,len(root)+1)[:-1]
        r = np.stack([np.interp(turn,at,root[:,i],period=2*np.pi) for i in range(3)],-1); s = np.linspace(0,1,steps)[:,None]
        self.x,self.z = (r[:,0]*(1-s)+x*s).ravel(),(r[:,2]*(1-s)+z*s).ravel(); self.rest = (r[:,1]*(1-s)).ravel(); self.A = (waves(t)[None]*s[...,None]).reshape(-1,2*WAVES+1)
        ahead = dict(front=self.z-mid[2],back=mid[2]-self.z,side=-facing*(self.x-mid[0])); self.near = {v:np.flatnonzero(q>0) for v,q in ahead.items()}; self.across = dict(front=self.x,back=self.x,side=self.z)

    def shown(self, view, u, c):
        """For every column of a view: the highest place, the lowest one, and the lowest one of the near half."""
        h = self.rest+self.A@c; col = np.clip(np.rint(self.across[view]-u[0]).astype(int),0,len(u)-1); out = []
        for m,sign in ((np.arange(len(h)),1),(np.arange(len(h)),-1),(self.near[view],-1)): i = m[np.lexsort((sign*h[m],col[m]))]; k,first = np.unique(col[i],return_index=True); out.append(i[first][np.abs(np.arange(len(u))[:,None]-k).argmin(1)])
        return out


def fit(seen, plate, turns=30):
    """seen: {view: (the columns, one after another, rows of (column, y, kind))}. Against the paper a line is the outline itself (UPPER, LOWER). Against another
    part it is either the outline or the place where that part hides the plate. Two things hold in both cases, and only they are used: the plate reaches at least
    that far down (REACH), and its near half does not cover what shows there (CLEAR). Returns the waves and how far each line lies off."""
    kind,y = np.concatenate([q for _,q in seen.values()])[:,[2,1]].T; kind = kind.astype(int); stiff = np.repeat(np.arange(WAVES+1)**2,2)[1:].astype(float); D0 = 1/(stiff+1); c = np.zeros(len(stiff)); c[0] = y.mean()
    count = np.repeat(counting(seen),[len(q) for _,q in seen.values()])
    for i in range(turns):
        # All views together settle which half is which. From there on the first one gets its way more and more.
        at = np.concatenate([np.stack(plate.shown(v,u,c))[np.array([0,1,1,2])[q[:,2].astype(int)],q[:,0].astype(int)] for v,(u,q) in seen.items()]); B = plate.A[at]; now = B@c
        off = np.clip(now-y+plate.rest[at],LEAST[kind],MOST[kind]); goal = now-off; w = np.maximum(abs(off),1.)**-.5*count**min(2*i/turns,1); w[(kind>LOWER)&(off==0)] = 0 # A bound counts only while it is broken.
        D = B*D0*w[:,None]; s,V = np.linalg.eigh(D.T@D); s = np.maximum(s,0); r = V.T@(D.T@(w*goal))
        # As stiff as predicts the lines best from one another (generalized cross validation).
        best = min((((w*goal-D@(V@(r/(s+l))))**2).sum()/max((w>0).sum()-(s/(s+l)).sum(),1)**2,l) for l in s.max()*np.logspace(-9,0,19))[1]; c = c+((V@(r/(s+best)))*D0-c)*.7
    return c,off


def solve(seen, cx, hx, zf, zb, root, mid, facing):
    """The rim, together with the depth of its widest place: the one with which the views agree best."""
    got = []; parts = np.cumsum([len(q) for _,q in seen.values()])[:-1]
    for k in np.linspace(0,1,12)[1:-1]: p = (cx,hx,zb+(zf-zb)*k,zf,zb); c,o = fit(seen,Plate(p,root,mid,facing)); got.append((float(np.dot([np.abs(q).mean() for q in np.split(o,parts)],counting(seen))),p,c))
    return min(got,key=lambda q:q[0])[1:]
