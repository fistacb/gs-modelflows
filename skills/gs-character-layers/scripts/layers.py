"""python layers.py WORK    Every place where an inner part comes out of one that lies further out.

Reads the finished surfaces in WORK/surface and the order of the parts in WORK/placed, and nothing else: not what a part is said to go around, and not the drawing.
Both surfaces are cut at the same heights, two to a pixel. From the middle of the inner part a ray goes through every point of its outline. Whatever lies beyond the outer part on that ray has come out.
Only the outside of the outer part counts, not the lining of a thick one. Where the ray does not meet it, the outer part is open or has ended. There is no tolerance but the error of the numbers in the file: 32 bits hold a place in a sheet to 1e-4 px."""
import json
import sys
from pathlib import Path
import numpy as np

ROWS = 2 # Cuts to a pixel.
TURN = 720 # Sectors of a turn. They only sort the pieces of an outline, so that few have to be compared.
EXACT = 1e-4


def ranges(n):
    """For n[i] entries of every i: which i each entry belongs to, and its number within that."""
    i = np.repeat(np.arange(len(n)),n); return i,np.arange(len(i))-np.repeat(np.cumsum(n)-n,n)


def cut(p, f):
    """The outline of a surface at every height: row, and both ends of each piece as (x, z), in the order in which the outside lies to the same hand."""
    q = np.asarray(p,float)[f]; y = q[...,1]*ROWS; low = np.ceil(y.min(1)).astype(int); t,more = ranges(np.ceil(y.max(1)).astype(int)-low); row = low[t]+more; q,y = q[t],y[t]; above = y<=row[:,None]
    # One corner lies on one side of the height, and two on the other. The two edges from it are cut.
    one = (above==(above.sum(1)==1)[:,None]).argmax(1); i = np.arange(len(t)); ends = []
    for k in (1,2): b = (one+k)%3; s = (row-y[i,one])/(y[i,b]-y[i,one]); ends.append((q[i,one]+s[:,None]*(q[i,b]-q[i,one]))[:,[0,2]])
    ends = np.stack(ends,1); out = np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])[:,[0,2]]; back = cross(ends[:,1]-ends[:,0],out)>0; ends[back] = ends[back][:,::-1]; return row,ends


def middles(row, ends):
    """The middle of the outline at every height, from the first to the last."""
    k = row-row.min(); size = np.linalg.norm(ends[:,1]-ends[:,0],axis=1)+1e-9; total = np.bincount(k,size); at = np.flatnonzero(total)
    return row.min()+at,np.stack([np.bincount(k,size*ends.mean(1)[:,a])[at]/total[at] for a in (0,1)],1)


def cross(a, b): return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def beside(seen):
    """Whether all that is met lies on one side: half a turn meets nothing."""
    some = np.cumsum(np.hstack([np.zeros((len(seen),1),int),seen,seen]),1); half = TURN//2; return seen.any(1)&(some[:,half:half+TURN]==some[:,:TURN]).any(1)


class Around:
    """The outline of one outer part as seen from a middle at every height."""
    def __init__(self, cut_, first, c):
        row,ends = cut_; k = row-first; ok = (k>=0)&(k<len(c)); k,ends = k[ok],ends[ok]; ok = np.isfinite(c[k]).all(1); k = k[ok]; self.a = a = ends[ok]-c[k][:,None]
        turn = np.arctan2(a[...,1],a[...,0]); wide = np.arctan2(cross(a[:,0],a[:,1]),(a[:,0]*a[:,1]).sum(1)); start = np.where(wide<0,turn[:,1],turn[:,0]); s = np.floor(start/(2*np.pi)*TURN).astype(int)
        t,more = ranges(np.floor((start+abs(wide))/(2*np.pi)*TURN).astype(int)-s+1); key = k[t]*TURN+(s[t]+more)%TURN; order = np.argsort(key,kind="stable"); self.key,self.t = key[order],t[order]
        # A middle inside meets the outline in more than half of all directions, as if a straight line closed the opening. From outside no more than half of them meet it.
        self.seen = np.zeros((len(c),TURN),bool); self.seen.ravel()[key] = True; self.holds = self.seen.sum(1)>TURN/2

    def met(self, k, d):
        """The nearest place where the ray along d at height k meets the outline, and the farthest where it meets the outside of it, as shares of the length of d. inf and -inf if it does not."""
        mine = k*TURN+np.floor(np.arctan2(d[:,1],d[:,0])/(2*np.pi)*TURN).astype(int)%TURN; lo = np.searchsorted(self.key,mine); j,more = ranges(np.searchsorted(self.key,mine,"right")-lo); a = self.a[self.t[lo[j]+more]]
        u,v,way = a[:,0],a[:,1],d[j]; x,y = cross(way,u),cross(way,v); hit = (x*y<=0)&(x!=y); j,u,v,way,x,y = (q[hit] for q in (j,u,v,way,x,y)); at = ((u+(x/(x-y))[:,None]*(v-u))*way).sum(1)/(way*way).sum(1)
        near,far = np.full(len(d),np.inf),np.full(len(d),-np.inf); ahead = at>0; np.minimum.at(near,j[ahead],at[ahead]); ahead &= x<=y; np.maximum.at(far,j[ahead],at[ahead]); return near,far


def pierced(p, f, row, c):
    """How often the line of middles goes through a surface."""
    line = np.c_[c[:,0],row/ROWS,c[:,1]]; o,way = line[:-1],np.diff(line,axis=0); q = np.asarray(p,float)[f]; y = q[...,1]*ROWS; low = np.searchsorted(row,np.floor(y.min(1)),"right")-1; low = np.maximum(low,0)
    t,more = ranges(np.maximum(np.minimum(np.searchsorted(row,np.ceil(y.max(1))),len(o))-low,0)); k = low[t]+more; a,u,v = q[t,0],q[t,1]-q[t,0],q[t,2]-q[t,0]; h = np.cross(way[k],v); det = (u*h).sum(1); ok = det!=0
    k,a,u,v,h,det = (z[ok] for z in (k,a,u,v,h,det)); s = o[k]-a; b1 = (s*h).sum(1)/det; g = np.cross(s,u); b2 = (way[k]*g).sum(1)/det; at = (v*g).sum(1)/det; return int(((b1>=0)&(b2>=0)&(b1+b2<1)&(at>=0)&(at<1)).sum())


def out_of(inner, outers, faces):
    """Points of an inner outline that lie beyond an outer part, how far, at which heights, and whether the inner part leaves the outer one through its side, as an arm does at the shoulder: its middle goes through the surface, and one of its own ends lies beside the outer part.
    outers: the outlines of the pieces of the outer part. Where a second piece begins before the first one ends, as with two trouser legs, both are one. faces: the surfaces of these pieces."""
    row,c = middles(*inner); first = row[0]; full = np.full((row[-1]-first+1,2),np.nan); full[row-first] = c; pieces = [Around(q,first,full) for q in outers]; k = np.repeat(inner[0]-first,2); d = inner[1].reshape(-1,2)-full[k]; size = np.linalg.norm(d,axis=1); k,d,size = k[size>0],d[size>0],size[size>0]
    met = [q.met(k,d) for q in pieces]; held = np.array([q.holds[k] for q in pieces]); reach = np.max([np.where(h,far,-np.inf) for h,(_,far) in zip(held,met)],0)
    for _ in pieces[1:]:
        for near,far in met: reach = np.where(near<=reach,np.maximum(reach,far),reach)
    beyond = size*(1-reach); bad = np.isfinite(reach)&(beyond>EXACT); return beyond[bad],(k[bad]+first)/ROWS,bad.any() and beside(np.any([q.seen for q in pieces],0)[row[[0,-1]]-first]).any() and any(pierced(o["p"],o["f"],row,c) for o in faces)


def part(n): return n[:-2] if n[-2:] in ("_R","_L") else n


def crossings(faces, layer):
    """[(inner, outer, points, largest distance, first and last height, whether it leaves through the side)] for all pairs. faces: {built piece: dict(p, f)}. layer: {built piece: its place in the order from the inside out}."""
    cuts = {n:cut(q["p"],q["f"]) for n,q in faces.items()}; span = {n:(int(r.min()),int(r.max())) if len(r) else (1,0) for n,(r,_) in cuts.items()}; out = []; whole = {}
    for n in faces: whole.setdefault(part(n),[]).append(n)
    for a in faces:
        a0,a1 = span[a]
        for b,q in whole.items():
            if layer[a]<layer[q[0]]:
                near = [n for n in q if a0<=span[n][1] and span[n][0]<=a1]
                if near:
                    d,y,leaves = out_of(cuts[a],[cuts[n] for n in near],[faces[n] for n in near])
                    if len(d): out.append((a,b,len(d),float(d.max()),float(y.min()),float(y.max()),bool(leaves)))
    return sorted(out,key=lambda q:-q[3])


def check(work):
    """(what comes out, what leaves through a side) of a finished placement. The skin is one surface, and lies innermost."""
    work = Path(work); parts = json.loads((work/"placed/placement.json").read_text(encoding="utf8"))["parts"]
    with np.load(work/"surface/surfaces.npz") as z: faces = {n:dict(p=z[f"{n}/p"],f=z[f"{n}/f"]) for n in parts}
    found = crossings(faces,{n:-1 if q["unit"]=="body" else q["layer"] for n,q in parts.items()}); return [q for q in found if not q[-1]],[q for q in found if q[-1]]


def lines(rows): return [f"{a} comes out of {b}: {n} points, up to {d:.4g} px, rows {y0:.0f} to {y1:.0f}" for a,b,n,d,y0,y1,_ in rows]


if __name__=="__main__":
    bad,leave = check(sys.argv[1]); print("\n".join([f"COMES OUT: {len(bad)} pairs",*lines(bad),f"LEAVES THROUGH THE SIDE, for a look, not an error: {len(leave)} pairs",*lines(leave)])); sys.exit(bool(bad))
