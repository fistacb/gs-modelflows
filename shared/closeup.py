"""Use an enlarged drawing of one area, and find drawn details that the model does not have."""
import numpy as np
from scipy import ndimage as nd


def fit(match):
    """Scale and offset from design pixels to close-up pixels, from points visible in both drawings."""
    pairs = np.asarray(match,float)
    if pairs.ndim!=3 or pairs.shape[1:]!=(2,2) or len(pairs)<2 or not np.isfinite(pairs).all():
        raise ValueError("match lists two or more [[x,y in the design],[x,y in the close-up]]")
    a,b = pairs[:,0],pairs[:,1]
    da,db = a-a.mean(0),b-b.mean(0)
    if (da**2).sum()<1:
        raise ValueError("match points are too close together")
    k = float((da*db).sum()/(da**2).sum())
    if k<=0:
        raise ValueError("match points are swapped")
    move = b.mean(0)-k*a.mean(0)
    off = np.linalg.norm(k*a+move-b,axis=1)/k
    return k,move,off


def missing(drawing, model, mask, cells=11, most=8):
    """Places whose drawn pattern has no counterpart nearby in the model: [(x, y)], the strongest first.

    The picture is cut into overlapping tiles, cells per side. Each tile looks for its best match in the model up to
    half a tile away, so features that sit a little elsewhere still count. Broad shading, brightness and grain do not."""
    size = drawing.shape[0]
    tile = size//cells
    grain = tile/14
    def flat(image):
        image = nd.gaussian_filter(image.astype(float),(grain,grain,0))
        return image-nd.gaussian_filter(image,(tile/2,tile/2,0))
    # Outside the figure there is nothing to look for. Fill it, so that the background makes no edge.
    hole = nd.distance_transform_edt(~mask,return_indices=True)[1]
    want,have = flat(drawing[hole[0],hole[1]]),flat(model[hole[0],hole[1]])
    reach = tile//2
    shifts = range(-reach,reach+1,max(2,tile//12))
    corners = [(y,x) for y in range(0,size-tile+1,tile//2) for x in range(0,size-tile+1,tile//2) if mask[y:y+tile,x:x+tile].mean()>.6]
    if not corners:
        return []
    pad = np.pad(have,((reach,reach),(reach,reach),(0,0)),mode="edge")
    found = []
    for y,x in corners:
        keep = mask[y:y+tile,x:x+tile]
        a = want[y:y+tile,x:x+tile][keep]
        a = a-a.mean(0)
        power = np.sqrt((a**2).mean())
        best = 0.
        for dy in shifts:
            for dx in shifts:
                b = pad[y+reach+dy:y+reach+dy+tile,x+reach+dx:x+reach+dx+tile][keep]
                b = b-b.mean(0)
                best = max(best,(a*b).sum()/max(np.sqrt((a**2).sum()*(b**2).sum()),1e-9))
        found.append((power*(1-best),best,x+tile/2,y+tile/2))
    lost = np.array([f[0] for f in found])
    result = []
    for i in np.argsort(-lost):
        # Half unlike, and stronger than the usual difference between a drawing and a rendering.
        if found[i][1]>.5 or lost[i]<np.median(lost) or len(result)==most:
            continue
        x,y = found[i][2:]
        if all(np.hypot(x-q[0],y-q[1])>=tile for q in result):
            result.append((float(x),float(y)))
    return result
