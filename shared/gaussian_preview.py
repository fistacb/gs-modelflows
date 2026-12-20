"""Orthographic CPU renderer for isotropic DC character splats."""
import math
import numpy as np
from PIL import Image

try:
    from numba import njit
except ImportError:
    njit = None


def _fast(acc, trans, order, u, v, sigma, color, opacity):
    h, w = trans.shape
    for i in order:
        x, y, r = u[i], v[i], sigma[i]
        b = 3.2*r
        for j in range(max(0, int(y-b)), min(h, int(y+b)+1)):
            dy = (j+.5-y)**2
            for k in range(max(0, int(x-b)), min(w, int(x+b)+1)):
                t = trans[j,k]
                if t < .001:
                    continue
                a = opacity[i]*math.exp(-.5*((k+.5-x)**2+dy)/(r*r))
                if a < .003:
                    continue
                for ch in range(3):
                    acc[j,k,ch] += t*a*color[i,ch]
                trans[j,k] = t*(1-a)


def _numpy(acc, trans, order, u, v, sigma, color, opacity):
    h, w = trans.shape
    pixels = np.arange(max(h,w), dtype=float)+.5
    for i in order:
        x, y, r = u[i], v[i], sigma[i]
        b = 3.2*r
        xs = slice(max(0,int(x-b)), min(w,int(x+b)+1))
        ys = slice(max(0,int(y-b)), min(h,int(y+b)+1))
        t = trans[ys,xs]
        if t.max() < .001:
            continue
        d2 = (pixels[xs]-x)**2 + (pixels[ys,None]-y)**2
        a = opacity[i]*np.exp(-.5*d2/(r*r))
        a[(a < .003) | (t < .001)] = 0
        acc[ys,xs] += (a*t)[:,:,None]*color[i]
        t *= 1-a


_composite = njit(_fast) if njit else _numpy


def preview(data, path, angles=(0,45,90,180), size=(540,790)):
    """Fit every angle with a common scale and composite front to back at 2x."""
    if data.ndim != 2 or data.shape[1] != 17 or not len(data) or not np.isfinite(data).all():
        raise ValueError("Expected finite Nx17 Gaussian rows")
    if not np.allclose(data[:,10:13],data[:,10:11]):
        raise ValueError("Character preview requires isotropic scales")
    w,h = (2*i for i in size)
    xyz = data[:,:3]
    xyz = xyz-(xyz.min(0)+xyz.max(0))/2
    x,y,z = xyz.T
    radius = np.exp(data[:,10].astype(float))
    color = np.clip((data[:,6:9]*.28209479+.5)*255,0,255)
    alpha = 1/(1+np.exp(-np.clip(data[:,9],-60,60)))
    views = [(math.cos(math.radians(a)),math.sin(math.radians(a))) for a in angles]
    half = max(np.max(np.abs(x*c+y*s)+3.2*radius) for c,s in views)
    tall = np.max(np.abs(z)+3.2*radius)
    scale = .47*min(w/half,h/tall)
    sigma = np.sqrt((radius*scale)**2+.2)
    sheet = Image.new("RGB",(size[0]*len(views),size[1]))
    for n,(c,s) in enumerate(views):
        u = w/2+(x*c+y*s)*scale
        v = h/2-z*scale
        order = np.argsort(y*c-x*s,kind="stable")
        acc = np.zeros((h,w,3),np.float32)
        trans = np.ones((h,w),np.float32)
        _composite(acc,trans,order,u,v,sigma,color,alpha)
        acc += trans[:,:,None]*np.array([31,35,50],np.float32)
        tile = acc.reshape(h//2,2,w//2,2,3).mean((1,3))
        sheet.paste(Image.fromarray(tile.clip(0,255).astype("uint8")),(n*size[0],0))
    with path.open("xb") as f:
        sheet.save(f,format="PNG")
