"""Find the figures on a sheet: background, boxes, and which one is the front, side, back or a separate item."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd


def background(image):
    """The color of the sheet's border and how far its own noise strays from it."""
    a = np.asarray(image.convert("RGB")).astype(float)
    k = max(2,min(a.shape[:2])//100)
    rim = np.concatenate([a[:k].reshape(-1,3),a[-k:].reshape(-1,3),a[:,:k].reshape(-1,3),a[:,-k:].reshape(-1,3)])
    color = np.median(rim,axis=0)
    off = abs(rim-color).sum(1)
    noise = float(np.quantile(off[off<=np.quantile(off,.95)],.99))
    return color,noise


def foreground(image):
    """Everything that is not background. Background enclosed by a figure stays background."""
    color,noise = background(image)
    a = np.asarray(image.convert("RGB")).astype(float)
    off = abs(a-color).sum(2)
    # The threshold splits background from the lightest drawn color, by the emptiest place between them.
    h,e = np.histogram(off[off<200],bins=100,range=(0,200))
    low = max(int(np.ceil((3*noise+3)/2)),1)
    level = e[low+int(np.argmin(nd.uniform_filter1d(h.astype(float),3)[low:max(low+1,30)]))+1]
    return off>level,color,float(level)


def boxes(mask):
    """One box per separate figure. Crumbs of noise are left out."""
    lab,n = nd.label(mask,np.ones((3,3)))
    size = np.bincount(lab.ravel())[1:]
    out = []
    for i,s in enumerate(nd.find_objects(lab)):
        if size[i]>=.02*size.max(): out.append([s[1].start,s[0].start,s[1].stop,s[0].stop,int(size[i])])
    # Pieces that overlap in both directions belong to one figure.
    joined = True
    while joined:
        joined = False
        for i in range(len(out)):
            for j in range(i+1,len(out)):
                a,b = out[i],out[j]
                if a[0]<b[2] and b[0]<a[2] and a[1]<b[3] and b[1]<a[3]:
                    out[i] = [min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3]),a[4]+b[4]]; out.pop(j); joined = True; break
            if joined: break
    return sorted(out)


def draft(sheet, out):
    """Crops of all figures, still without names."""
    im = Image.open(sheet).convert("RGB")
    mask,color,level = foreground(im)
    found = boxes(mask)
    if not found: raise ValueError("the sheet shows no figure")
    pad = max(4,round(im.height*.01))
    cfg = dict(sheet=str(Path(sheet).name),background="%02x%02x%02x"%tuple(color.round().astype(int)),threshold=level,figures=[])
    for n,(l,t,r,b,_) in enumerate(found):
        k = f"figure{n+1}"; cfg["figures"].append(k)
        others = [q for i,q in enumerate(found) if i!=n]
        left = max([0]+[(q[2]+l)//2 for q in others if q[2]<=l]); right = min([im.width]+[(q[0]+r+1)//2 for q in others if q[0]>=r])
        cfg[k] = dict(crop=[max(left,l-pad),max(0,t-pad),min(right,r+pad),min(im.height,b+pad)],box=[l,t,r,b])
    Path(out).write_text(json.dumps(cfg,indent=1),encoding="utf8")
    return cfg
