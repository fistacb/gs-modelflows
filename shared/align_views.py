"""Bring the front, side and back drawings of one character to one scale, side by side on one sheet.

The front drawing keeps its own pixels, so what is read there is a design coordinate. The other drawings are scaled and
moved until the heights that both show agree.
"""
import numpy as np
from PIL import Image

def reading(height):
    return max(1,round(height/3/100))

VIEW = {"image","box","center","heights","facing","background"}


def check(name, view):
    need = {"image","box","center","heights"}|({"facing"} if name=="side" else set())
    if not isinstance(view,dict) or not need<=set(view) or set(view)-VIEW:
        raise ValueError(f"{name}: {', '.join(sorted(need))} and optional background")
    l,t,r,b = view["box"]
    if not (l<r and t<b and l<=view["center"]<=r):
        raise ValueError(f"{name}: box is [left, top, right, bottom] around the figure, with center inside")
    if name=="side" and view["facing"] not in (1,-1):
        raise ValueError("side: facing is 1 when the character looks to the right of the picture, -1 to the left")


def fit(name, view, front):
    """Scale and shift of the heights, and how far each height misses."""
    shared = [k for k in front["heights"] if k in view["heights"]]
    if len(shared)<2:
        raise ValueError(f"{name}: heights needs two or more names that front has too")
    own = np.array([view["heights"][k] for k in shared],float)
    goal = np.array([front["heights"][k] for k in shared],float)
    (k,move),*_ = np.linalg.lstsq(np.c_[own,np.ones(len(own))],goal,rcond=None)
    if k<=0:
        raise ValueError(f"{name}: heights run downward in both drawings")
    return float(k),float(move),{n:round(float(v),1) for n,v in zip(shared,own*k+move-goal)}


def cut_out(image, view, load_color):
    """Make a plain background transparent. White clothes stay, because only what touches the edge goes.

    Also returns the color of the background and how far its pixels stray from it, or None."""
    from scipy import ndimage as nd
    image = np.array(image.convert("RGBA"))
    if "background" not in view:
        return image,None
    far = np.abs(image[...,:3].astype(float)-load_color(view["background"])).sum(2)
    # The threshold every reference picture uses.
    same,_ = nd.label((far<=40)|(image[...,3]<128))
    edge = np.unique(np.r_[same[0],same[-1],same[:,0],same[:,-1]])
    outside = np.isin(same,edge[edge>0])
    # Next to the figure the background is softened by its edge.
    paper,plain = None,image[(nd.distance_transform_edt(outside)>reading(view["box"][3]-view["box"][1]))&(image[...,3]>=128)][:,:3].astype(float)
    if len(plain):
        tone = np.median(plain,0)
        paper = dict(color=bytes(tone.round().astype(np.uint8)).hex(),noise=float(np.percentile(np.abs(plain-tone).sum(1),99.9)))
    image[outside,3] = 0
    return image,paper


def align(views, load, load_color):
    """The sheet, the reference block for the design, the moved back drawing alone, and the heights that miss."""
    if "front" not in views or set(views)-{"front","side","back"}:
        raise ValueError("views: front, and side and back when there are any")
    for name,view in views.items():
        check(name,view)
    front = views["front"]
    base,paper = cut_out(load(front["image"]),front,load_color)
    h,w = base.shape[:2]
    slots,reference,missed,back = [base],{},{},None
    l,t,r,b = front["box"]
    reference["front"] = dict(origin=front["center"],crop=[l,t,r,b])
    if "background" not in front:
        reference["front"]["scenery"] = True
    if paper:
        reference["front"]["paper"] = paper
    left = w
    for name in ("side","back"):
        if name not in views:
            continue
        view = views[name]
        k,move,missed[name] = fit(name,view,front)
        cut,paper = cut_out(load(view["image"]),view,load_color)
        picture = Image.fromarray(cut)
        l,t,r,b = view["box"]
        # The back drawing takes the same width as the front, so that it can also color the back of a part.
        room = w if name=="back" else int(np.ceil((r-l)*k))
        origin = front["center"] if name=="back" else int(round((view["center"]-l)*k))
        moved = picture.transform((room,h),Image.AFFINE,(1/k,0,view["center"]-origin/k,0,1/k,-move/k),Image.BICUBIC)
        slots.append(np.array(moved))
        if name=="back":
            back = moved
        box = [max(0,round(origin+(l-view["center"])*k)),max(0,round(t*k+move)),
               min(room,round(origin+(r-view["center"])*k)),min(h,round(b*k+move))]
        reference[name] = dict(origin=left+origin,crop=[left+box[0],box[1],left+box[2],box[3]])
        if name=="side":
            reference[name]["facing"] = view["facing"]
        if "background" not in view:
            reference[name]["scenery"] = True
        if paper:
            reference[name]["paper"] = paper
        left += room
    return Image.fromarray(np.concatenate(slots,1)),reference,back,missed
