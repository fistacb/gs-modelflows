"""What the answers of the local models say: which view a figure shows, and what SAM 3 found in it. Also which pixels show the far limb, and the picture of the finished division."""
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as nd
import common.solid as solid
from contracts.schema import read

SAID = .35 # The threshold the tagger's author publishes for general tags.


def name_views(tags):
    """front, side, back and separate items, by what the tagger says about the pose."""
    get = lambda k,*q: max(tags[k].get(t,0) for t in q)
    left = [k for k in tags if get(k,"no_humans")<.5]
    items = [k for k in tags if k not in left]
    if not left: raise ValueError("no person on the sheet")
    out = {}
    for name,words in (("back",("from_behind","facing_away")),("side",("from_side","profile"))):
        best = max(left,key=lambda k:get(k,*words))
        if get(best,*words)>=.35 and len(left)>1: out[name] = best; left.remove(best)
    out["front"] = max(left,key=lambda k:get(k,"looking_at_viewer","straight-on","solo"))
    return out,items


def masks_of(folder, view):
    """All candidates of a figure: rows with word, score and scope, and their masks."""
    with np.load(Path(folder)/f"{view}.npz") as z: return read(Path(folder)/"found.json")["found"][view],z["bits"]


def far_limbs(limbs, owner, dark):
    """Pixels of the far arm or leg in a side view. limbs: {number of a part: the pixels of its regions that the agent called far, and those of all others}. dark: the drawn lines.
    Every area between drawn lines belongs to one limb as a whole: to the far one if most of its pixels lie nearest to a far region. A line belongs to the area nearest to it."""
    out = np.zeros(owner.shape,bool); nearest = lambda a: tuple(nd.distance_transform_edt(~a,return_indices=True)[1])
    for n,(far,rest) in limbs.items():
        own = owner==n; lab,c = nd.label(own&~dark); most = nd.mean(far[nearest(far|rest)],lab,np.arange(c+1))>.5; most[0] = False; out |= own&most[lab[nearest(lab>0)]]
    return out


def remainder(mask, cell):
    """The largest connected piece of a mask after what is thinner than a cell is left out. Nothing if nothing is that wide."""
    lab,_ = nd.label(solid.opened(mask,cell),np.ones((3,3))); size = np.bincount(lab.ravel()); size[0] = 0; return (lab>0)&(lab==size.argmax())


COLORS = [tuple(int(255*q) for q in __import__("colorsys").hsv_to_rgb((i*.381966)%1,.55+.4*(i%2),1-.35*((i//2)%2))) for i in range(64)]


def picture(crops, owners, names, out, scale=1.):
    """The owners over the drawing, with a list of colors, for a person to check."""
    tiles = []
    for v,im in crops.items():
        a = np.asarray(im,float); o = owners[v]
        c = np.array([(255,255,255)]+COLORS[:len(names)],float)[o]
        edge = nd.grey_erosion(o,size=3)!=nd.grey_dilation(o,size=3)
        mix = np.where(edge[...,None],0,.35*a+.65*c)
        tiles.append(Image.fromarray(np.where((o==0)[...,None]&~edge[...,None],a,mix).astype(np.uint8)))
    w,h = sum(t.width for t in tiles)+150,max(t.height for t in tiles)
    page = Image.new("RGB",(w,h),"white"); x = 0
    for t in tiles: page.paste(t,(x,0)); x += t.width
    d = ImageDraw.Draw(page)
    for i,n in enumerate(names):
        d.rectangle((x+8,8+i*18,x+20,20+i*18),fill=COLORS[i]); d.text((x+26,8+i*18),n,fill="black")
    page.save(out)
