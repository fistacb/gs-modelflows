"""Give every drawn pixel one owner, from the answers of the local models alone.

The tagger tells the views apart. SAM 3 finds each part by its name.
Edges are then moved onto the drawn lines, so a mask of a coarse model ends where the drawing ends.
"""
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as nd
import solid
from schema import read

# SAM 3 was trained to answer yes at one half.
SURE = .5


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


def named(rows, masks, words, around):
    """Which answers name the part that was asked for inside of a larger thing. Asked for a brim, the model may answer with the whole hat, and asked for a cloth, with one beside it.
    So an answer counts by how sure the model is, how firm its border is and how much of it lies in that thing, times how unlike it is to all of it.
    Whoever asked has seen the part in the drawing, so the best answer is taken. It may reach below what lies over it. Further ones for other places have to be sure by themselves, and lie in that thing for the most part."""
    win = [q["score"]*q.get("stable",1.)*(m&around).sum()/max(m.sum(),1)*(1-(m&around).sum()/max((m|around).sum(),1)) for q,m in zip(rows,masks)]; out = []
    for i in sorted((i for i,q in enumerate(rows) if q["word"] in words and win[i]>0),key=lambda i:-win[i]):
        if not out or rows[i]["score"]>=SURE and 2*(masks[i]&around).sum()>masks[i].sum() and not any((masks[i]&masks[j]).any() for j in out): out.append(i)
    return out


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
