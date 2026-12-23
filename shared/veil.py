"""Does hair that floats over the face hide an eye once the head turns?

In the front view depth is invisible, so a lock at a wrong depth looks right there and slides over the eye from any other side.
The same hair laid on the skin is the reference, so a hairstyle that covers an eye on purpose is not reported."""
import numpy as np
from scipy.spatial import cKDTree

TURNS = (-45,-30,-15,0,15,30,45)


def hidden(eye, cover, reach, turns=TURNS):
    """For each turn in degrees, which eye points have a covering point in front. Design axes: x right, y down, z to the viewer."""
    result = []
    for turn in np.radians(turns):
        c,s = np.cos(turn),np.sin(turn)
        flat = lambda q: np.c_[q[:,0]*c-q[:,2]*s,q[:,1]]
        deep = lambda q: q[:,0]*s+q[:,2]*c
        seen = np.zeros(len(eye),bool)
        if len(cover):
            # Only points in front of an eye point can hide it. Sixteen neighbors reach through both walls of a lock.
            gap,near = cKDTree(flat(cover)).query(flat(eye),k=min(16,len(cover)),distance_upper_bound=reach)
            gap,near = gap.reshape(len(eye),-1),near.reshape(len(eye),-1)
            z = np.r_[deep(cover),-np.inf]
            seen = (z[near]>deep(eye)[:,None]+reach).any(1)
        result.append(seen)
    return np.array(result)


def veils(eye, center, radii, locks, host, reach):
    """locks: {name: (points, thickness)}, thickness None for a lock that already lies on the head. Returns the worst turn at which floating hides the middle of the eye, or None.

    The middle half of the eye holds the iris. It counts as hidden when more of it is covered than stays visible."""
    middle = eye[(((eye[:,:2]-center)/radii)**2).sum(1)<.25]
    if len(middle)<8 or not locks:
        return None
    now,laid = {},{}
    for name,(q,thick) in locks.items():
        now[name] = laid[name] = hidden(middle,q,reach)
        if thick is not None:
            down = q.copy()
            down[:,2] = np.minimum(q[:,2],host.front(q[:,0],q[:,1],strict=False)+thick)
            laid[name] = hidden(middle,down,reach)
    a,b = (np.any(list(v.values()),0).mean(1) for v in (now,laid))
    bad = (a>.5)&(b<=.5)
    if not bad.any():
        return None
    k = int(np.argmax(np.where(bad,a-b,-1)))
    gain = {n:float(now[n][k].mean()-laid[n][k].mean()) for n in locks}
    return dict(turn=TURNS[k],hidden=round(float(a[k]),2),laid=round(float(b[k]),2),
                parts=[n for n in sorted(gain,key=gain.get,reverse=True) if gain[n]>.1])
