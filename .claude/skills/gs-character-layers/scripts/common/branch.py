"""A drawn shape as strips: every way down through it from an upper to a lower end. A plain shape is one strip, one with a hanging tip two, one with two peaks two.
Where strips run together each keeps its own side, and its share of the width grows evenly up to the end it runs to."""
from __future__ import annotations
import numpy as np


def runs(row):
    e = np.flatnonzero(np.diff(np.r_[False,row,False])); return e.reshape(-1,2)


def strips(m):
    """m: rows x columns. Returns for every strip (first row, left edges, right edges), the edges as columns."""
    rows = [runs(q) for q in m]; meet = lambda y,i,j: min(rows[y][i][1],rows[y+1][j][1])>max(rows[y][i][0],rows[y+1][j][0])
    down = {(y,i):[(y+1,j) for j in range(len(rows[y+1])) if meet(y,i,j)] for y in range(len(rows)-1) for i in range(len(rows[y]))}; down.update({(len(rows)-1,i):[] for i in range(len(rows[-1]))})
    under = {q for k in down.values() for q in k}; paths = []; todo = [[q] for q in down if q not in under]
    while todo:
        p = todo.pop(); k = down[p[-1]]; todo += [p+[q] for q in k]; paths += [p]*(not k)
    # Strips that share all but a notch in the drawn edge are one: of those that end side by side the longest stands for them.
    out = []
    for p in paths:
        e = np.array([rows[y][i] for y,i in p],float); up = np.ones(len(p)); share = np.repeat([[0.,1.]],len(p),0); used = {q:sum(q in o for o in paths) for q in p}; many = np.array([used[q] for q in p])
        own = np.flatnonzero(many==many.min()); a,b = own[0],own[-1]
        for edge,line in ((a,np.arange(a)),(b,np.arange(b+1,len(p)))):
            if not len(line): continue
            whole = e[line[-1] if edge==a else line[0]]; wide = max(whole[1]-whole[0],1); f = np.clip((e[edge]-whole[0])/wide,0,1); t = abs(line-edge)/len(line); share[line] = np.stack([f[0]*(1-t),f[1]+(1-f[1])*t],1)
        out.append((p[0][0],e[:,0]+share[:,0]*(e[:,1]-e[:,0]),e[:,0]+share[:,1]*(e[:,1]-e[:,0])))
    return out


def pairs(front, side):
    """Which strip of one view is which of the other: each goes with the one that begins and ends at the most similar heights."""
    cost = np.array([[abs(a[0]-b[0])+abs(a[1]-b[1]) for b in side] for a in front]); return sorted({(i,int(j)) for i,j in enumerate(cost.argmin(1))}|{(int(i),j) for j,i in enumerate(cost.argmin(0))})
