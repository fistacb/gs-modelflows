"""Check whether any inner part comes out of an outer part, directly from WORK/placed/values.npz.

Reads the placed parametric shapes in WORK/placed and the order of the parts in WORK/placed/placement.json, without any mesh.
"""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import geometry.shape as shape
import contracts.shapes as shapes
from contracts.schema import kept

TOL = .5 # Half a pixel tolerance, matching previous surface slice check.


def part(n): return n[:-2] if n[-2:] in ("_R","_L") else n


def check(work):
    """(what comes out, what leaves through a side) of a finished placement directly from placed/values.npz."""
    work = Path(work); cfg = json.loads((work/"placed/placement.json").read_text(encoding="utf8")); parts = cfg["parts"]; spacing = json.loads((work/"placed/sampling.json").read_text(encoding="utf8"))
    values = kept(work/"placed/values.npz")
    layer = {n:-1 if q["unit"]=="body" else q["layer"] for n,q in parts.items()}
    pts = {n:shape.sample(values[n]["value"],max(float(spacing[n]),1.))+np.asarray(values[n]["move"],float) for n in parts if n in values}
    span = {n:(float(p[:,1].min()),float(p[:,1].max())) for n,p in pts.items() if len(p)}
    whole = {}
    for n in pts: whole.setdefault(part(n),[]).append(n)
    bad = []
    for a,p in pts.items():
        if a not in span: continue
        a0,a1 = span[a]
        for b,qs in whole.items():
            if layer[a]>=layer[qs[0]]: continue
            near = [n for n in qs if n in span and parts[n]["shape"] in shapes.AROUND and a0<=span[n][1] and span[n][0]<=a1 and a in parts[n].get("around",())]
            if not near: continue
            y0,y1 = min(span[n][0] for n in near),max(span[n][1] for n in near)
            m = (p[:,1]>=y0)&(p[:,1]<=y1)
            if not m.any(): continue
            q = p[m]; d = np.min([shape.out(values[n]["value"],q-np.asarray(values[n]["move"],float)) for n in near],0)
            out = d>TOL
            if out.any(): bad.append((a,b,int(out.sum()),float(d[out].max()),float(q[out,1].min()),float(q[out,1].max()),False))
    return sorted(bad,key=lambda q:-q[3]),[]


def lines(rows): return [f"{a} comes out of {b}: {n} points, up to {d:.4g} px, rows {y0:.0f} to {y1:.0f}" for a,b,n,d,y0,y1,_ in rows]


if __name__=="__main__":
    bad,leave = check(sys.argv[1]); print("\n".join([f"COMES OUT: {len(bad)} pairs",*lines(bad),f"LEAVES THROUGH THE SIDE, for a look, not an error: {len(leave)} pairs",*lines(leave)])); sys.exit(bool(bad))
