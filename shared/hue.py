"""Find colors that a drawing left on the wrong part, by hue instead of brightness.

Shadow, highlight and black ink change how bright a color is and leave its shares of red, green and blue nearly alone.
Skin beside hair or a red cord over grey cloth changes the shares, also where it is dark or half mixed."""
import numpy as np
from scipy.spatial import cKDTree

SMALLEST = .045  # Shares closer than this look like one hue.
DARK = 60        # Below this sum of RGB the shares are noise, so they count less.


def shares(color):
    color = np.asarray(color,float)
    return color/np.maximum(color.sum(-1,keepdims=True),DARK)


def strays(colors, own, also=()):
    """Which colors have another hue than the part's own color. A part that varies more by itself gets more room.

    also: colors of a pattern that belongs to the part. Mixtures between them and the own color stay too."""
    if not len(colors):
        return np.zeros(0,bool)
    h = shares(colors)
    if len(also):
        start = shares(own)
        gaps = []
        for v in shares(also)-start:
            t = ((h-start)@v/max(v@v,1e-9)).clip(0,1)
            gaps.append(np.linalg.norm(h-start-t[:,None]*v,axis=1))
        gap = np.min(gaps,axis=0)
        return gap>max(6*1.4826*np.median(gap),SMALLEST)
    middle = np.median(h,axis=0)
    off = np.linalg.norm(middle-shares(own))
    if off>SMALLEST:
        # Most of the drawing here belongs to a neighbor. Its colors must not pass as variety of the part itself.
        return np.linalg.norm(h-shares(own),axis=1)>max(off/2,SMALLEST)
    spread = 1.4826*np.median(np.linalg.norm(h-middle,axis=1))
    return np.linalg.norm(h-shares(own),axis=1)>max(6*spread,SMALLEST)


def report(points, colors, labels, names, own, checked, least=.01):
    """Parts that carry the hue of another part: {name: (share, that part, where in design units)}."""
    result = {}
    trees = {}
    for i in checked:
        at = np.flatnonzero(labels==i)
        far = at[strays(colors[at],own[i])]
        if len(far)<least*len(at) or not len(far):
            continue
        change = shares(colors[far])-shares(own[i])
        found = []
        for j,color in enumerate(own):
            if j==i or color is None:
                continue
            toward = shares(color)-shares(own[i])
            size = np.linalg.norm(toward)
            if size<SMALLEST:
                continue
            # The same direction from the own hue: a pure, a dark and a mixed tone of that part all count.
            like = far[change@toward/size>.9*np.linalg.norm(change,axis=1)]
            if len(like)<least*len(at):
                continue
            if j not in trees:
                trees[j] = cKDTree(points[labels==j][::4])
            found.append((float(np.median(trees[j].query(points[like][::4])[0])),j,like))
        if found:
            _,j,like = min(found,key=lambda f:f[:2])
            result[names[i]] = dict(share=round(len(like)/len(at),3),like=names[j],at=np.median(points[like],axis=0)[:2].round().astype(int).tolist())
    return result
