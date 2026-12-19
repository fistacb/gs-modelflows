"""Front-view agreement between a generated cloud and the front drawing, used to choose an engine."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from geometry import unpack
from stages import register, render

BG = .93
METRICS = (("iou", max), ("delta_e", min), ("ssim", max))


def _lab(rgb):
    c = np.where(rgb > .04045, ((rgb+.055)/1.055)**2.4, rgb/12.92)
    xyz = c @ np.array([[.4124,.3576,.1805],[.2126,.7152,.0722],[.0193,.1192,.9505]]).T
    xyz /= np.array([.95047, 1., 1.08883])
    f = np.where(xyz > .008856, np.cbrt(xyz), 7.787*xyz+16/116)
    return np.stack([116*f[...,1]-16, 500*(f[...,0]-f[...,1]), 200*(f[...,1]-f[...,2])], -1)


def _ssim(a, b):
    mu_a, mu_b = gaussian_filter(a, 1.5), gaussian_filter(b, 1.5)
    va = gaussian_filter(a*a, 1.5)-mu_a**2
    vb = gaussian_filter(b*b, 1.5)-mu_b**2
    cov = gaussian_filter(a*b, 1.5)-mu_a*mu_b
    c1, c2 = .01**2, .03**2
    return ((2*mu_a*mu_b+c1)*(2*cov+c2))/((mu_a**2+mu_b**2+c1)*(va+vb+c2))


def front_view(v, front, camera, override=None, size=512):
    """Render the cloud from the front in the drawing's own pixel frame (orthographic, as QA does)."""
    basis, scale, origin, _ = register(v, front, camera, override)
    p, cov, rgb, alpha = unpack(v, basis, scale, origin)
    h, w = front.shape[:2]
    side = max(h, w)
    view = (size, np.array([(w-1)/2, (h-1)/2, 0.]), size/side)
    color = np.asarray(render((p, cov, rgb, alpha), view, 0), float)/255
    blank = np.asarray(render((p, cov, np.zeros_like(rgb), alpha), view, 0), float)/255
    cover = np.clip(1-blank.mean(-1)/BG, 0, 1)
    pad = np.zeros((side, side, 4))
    pad[(side-h)//2:(side-h)//2+h, (side-w)//2:(side-w)//2+w] = front
    design = np.asarray(Image.fromarray(np.uint8(pad*255)).resize((size, size), Image.LANCZOS), float)/255
    return color, cover, design


def agreement(color, cover, design):
    mine, theirs = cover > .5, design[..., 3] > .5
    union, both = mine | theirs, mine & theirs
    iou = both.sum()/max(union.sum(), 1)
    drawn = design[..., :3]*design[..., 3:]+BG*(1-design[..., 3:])
    delta = np.linalg.norm(_lab(color)-_lab(drawn), axis=-1)[both].mean() if both.any() else float("inf")
    ys, xs = np.where(union)
    if ys.size:
        box = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]
        gray = lambda x: x[box] @ np.array([.299, .587, .114])
        ssim = float(_ssim(gray(color), gray(drawn)).mean())
    else:
        ssim = 0.
    return dict(iou=round(float(iou), 4), delta_e=round(float(delta), 2), ssim=round(ssim, 4))


def choose(scores):
    """Each metric names its best candidate; the candidate best on most metrics wins, IoU breaks ties."""
    wins = {name: 0 for name in scores}
    for key, best in METRICS:
        wins[best(scores, key=lambda n: scores[n][key])] += 1
    return max(scores, key=lambda n: (wins[n], scores[n]["iou"])), wins


def sheet(design, renders, path, size=512):
    canvas = Image.new("RGB", ((1+len(renders))*size, size+24), "#203342")
    from PIL import ImageDraw
    pen = ImageDraw.Draw(canvas)
    drawn = design[..., :3]*design[..., 3:]+BG*(1-design[..., 3:])
    for i, (label, img) in enumerate([("design", drawn)]+renders):
        pen.text((i*size+8, 5), label, fill="white")
        canvas.paste(Image.fromarray(np.uint8(np.clip(img, 0, 1)*255)), (i*size, 24))
    canvas.save(path)
