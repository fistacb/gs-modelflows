"""Opt-in lower face reshaping for centered elliptical head profiles."""
import hashlib
import numpy as np


def smooth(a, b, x):
    if a == b:
        raise ValueError("zero blend interval")
    t = np.clip((x-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def apply(cloud, parts, frame, spec):
    from scipy.interpolate import PchipInterpolator
    p = parts[spec["host"]]
    block = cloud[p["start"]:p["stop"]]
    cx, floor, unit = frame
    ox, oy, oz = spec.get("origin", [cx, 0, 0])
    sx, sy, sz = spec.get("scale", [1, 1, 1])
    if min(sx, sy, sz, unit) <= 0:
        raise ValueError("positive contour scales required")
    x, z, y = block[:, :3].astype(float).T*unit
    u, v, z = (x+(cx-ox))/sx, ((floor-oy)-y)/sy, (-z-oz)/sz
    start, end = spec["depth"]
    width = spec.get("width", [start, end])
    if end <= start or not start <= width[0] < width[1]:
        raise ValueError("invalid depth or width transition")
    active = v >= start
    if not active.any():
        raise ValueError("face contour misses host")

    def profile(key):
        rows = np.asarray(spec[key], float)
        h, radius, back, front = rows.T
        if (min(radius) <= 0 or np.any(back >= front) or h[0] > start
                or h[-1] < v.max()-1e-3):
            raise ValueError("invalid contour range: "+key)
        return PchipInterpolator(h, rows[:, 1:])(v.clip(h[0], h[-1])).T

    r, back, front = profile("source")
    rr, bb, ff = profile("target")
    c = np.sqrt(np.clip(1-(u/r)**2, 0, 1))*np.sign(z-(back+front)/2)
    X = u*(1+smooth(*width, v)*(rr/r-1))
    V = v.copy()
    for key in ("chin", "underside"):
        if key in spec:
            lo, hi, amount = spec[key]
            if lo < start or hi <= lo or amount*1.5 <= lo-hi:
                raise ValueError("invalid or folding chin transition")
            V += smooth(lo, hi, v)*(1 if key=="chin" else smooth(-.1, .95, -c))*amount

    def relief(key):
        delta = np.zeros_like(v)
        for x0, y0, dx, dy, height in spec.get(key, []):
            if dx <= 0 or dy <= 0 or x0 < 0:
                raise ValueError("invalid mirrored relief")
            delta += height*np.exp(-.5*((v-y0)/dy)**2)*np.exp(-.5*((abs(u)-x0)/dx)**2)
        return np.maximum(c, 0)*delta

    surface = (bb+ff)/2+(ff-bb)*c/2+relief("relief")
    Z = z+(surface-z)*smooth(start, end, v)+relief("detail")
    xyz = np.c_[X*sx+(ox-cx), -(Z*sz+oz), floor-oy-V*sy]/unit
    result = block.copy()
    result[active, :3] = xyz[active]
    if "shade" in spec:
        lo, hi, light, dark = spec["shade"]
        if lo < start or hi <= lo or np.any((np.array([light,dark])<0)|(np.array([light,dark])>255)):
            raise ValueError("invalid jaw shade")
        t = smooth(lo, hi, v)[:, None]
        skin = np.array(light)-smooth(.5, -.7, c)[:, None]*(np.array(light)-dark)
        result[:, 6:9] = block[:, 6:9]*(1-t)+(skin/255-.5)/.28209479*t
    if not np.isfinite(result).all():
        raise ValueError("nonfinite contour")
    block[:] = result
    x, z, y = block[:, :3].astype(float).T*unit
    x, z, y = x+cx, -z, floor-y
    p["rows"] = [[float(y[i].mean()), float(x[i].min()), float(x[i].max()),
                  float(z[i].min()), float(z[i].max())]
                 for i in np.array_split(y.argsort(), min(len(y), 25))]
    p["hash"] = hashlib.sha256(block.tobytes()).hexdigest()
    return {"host": spec["host"], "affected": int(active.sum())}
