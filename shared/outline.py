"""The outside of the whole figure against the drawing: which part sticks out or falls short, and where.

An overlap of 90% still hides a wrong shoulder or a missing hem, so every place counts, not the average.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from .fidelity import drawn, owner, placed
from .size_report import kept, solid, views


def places(want, have, front, names, limit):
    """Areas at least limit pixels thick that only one of the two shapes covers, largest first, with the part they belong to."""
    r = max(1,int(limit/2))
    y,x = np.mgrid[-r:r+1,-r:r+1]
    disk = x*x+y*y<=r*r
    near = nd.distance_transform_edt(front<0,return_distances=False,return_indices=True)
    found = []
    for kind,mask in (("short",want&~have),("too much",have&~want)):
        blobs,_ = nd.label(nd.binary_opening(mask,structure=disk))
        for i,box in enumerate(nd.find_objects(blobs),1):
            v,u = np.nonzero(blobs[box]==i)
            v,u = v+box[0].start,u+box[1].start
            # What is missing belongs to the closest part that is there.
            own = front[near[0][v,u],near[1][v,u]]
            own = own[own>=0]
            part = names[np.bincount(own).argmax()] if len(own) else None
            found.append(dict(part=part,kind=kind,at=[int(np.median(u)),int(np.median(v))],box=[int(u.min()),int(v.min()),int(u.max()),int(v.max())],
                              share=round(len(v)/max(1,int(want.sum())),4)))
    return sorted(found,key=lambda f:-f["share"])


def seen_from_behind(front, view, back, shape, corner):
    """The drawn front shape turned around into the pixels of the back view."""
    (mask,(l,t)),(u0,v0) = front,corner
    v,u = np.mgrid[:shape[0],:shape[1]]
    kf,kb = view.get("scale",1),back.get("scale",1)
    x = view["origin"]-(u+u0-back["origin"])*kf/kb-l
    y = (v+v0-back.get("offset_y",0))*view.get("scale_y",kf)/back.get("scale_y",kb)+view.get("offset_y",0)-t
    x,y = np.rint(x).astype(int),np.rint(y).astype(int)
    inside = (x>=0)&(y>=0)&(x<mask.shape[1])&(y<mask.shape[0])
    out = np.zeros(shape,bool)
    out[inside] = mask[y[inside],x[inside]]
    return out


def outline(cloud, cfg, parts, load, path=None):
    """{view: {limit, places}} in pixels of the sheet. path gets the drawing with the outline of the model over it."""
    spec,used = views(cfg)
    if not used:
        return {}
    sheet = load(spec["sheet"],"RGBA")
    index = np.concatenate([np.full(p["stop"]-p["start"],i) for i,p in enumerate(parts.values())])
    data = kept(np.c_[cloud,index],spec,parts)
    q,index = data[:,:17],data[:,17].astype(int)
    result,cells,shape = {},[],{}
    for name,view in used.items():
        want = nd.binary_fill_holes(nd.binary_opening(solid(spec,view,sheet)))
        l,t,r,b = view.get("crop",[0,0,sheet.shape[1],sheet.shape[0]])
        want = want[t:b,l:r]
        if not want.any():
            raise ValueError(f"reference {name}: nothing found inside the crop")
        shape[name] = want,(l,t)
        x,y,away,radius = placed(q,cfg,name,view)
        have = drawn(q,x-l,y-t,away,radius,want.shape)[1]
        front = np.where(have,owner(x-l,y-t,away,radius,index,want.shape),-1)
        # The same limit as for the edges in size_report.
        limit = max(4,.015*np.ptp(np.flatnonzero(want.any(1))))
        full = nd.binary_fill_holes(have)
        if name=="back" and "front" in shape:
            # Front and back drawings never agree fully. Only what contradicts both of them can be put right.
            turned = seen_from_behind(shape["front"],used["front"],view,want.shape,(l,t))
            full = np.where(want==turned,full,want)
        found = places(want,full,front,list(parts),limit)
        for f in found:
            f["at"] = [f["at"][0]+l,f["at"][1]+t]
            f["box"] = [f["box"][0]+l,f["box"][1]+t,f["box"][2]+l,f["box"][3]+t]
        result[name] = dict(limit=round(float(limit),1),places=found)
        if path is not None:
            cells.append((name,sheet[t:b,l:r,:3],have,found,(l,t)))
    if path is not None:
        draw(cells,path)
    return result


def draw(cells, path, height=1100):
    images = []
    for name,image,have,found,(l,t) in cells:
        k = height/image.shape[0]
        out = np.array(Image.fromarray(np.uint8(image)).resize((round(image.shape[1]*k),height),Image.LANCZOS))
        big = np.asarray(Image.fromarray(np.uint8(have)*255).resize(out.shape[1::-1],Image.BILINEAR))>127
        out[big&~nd.binary_erosion(big,iterations=2)] = [0,90,255]
        out = Image.fromarray(out)
        pen = ImageDraw.Draw(out)
        pen.text((6,6),name,fill="black",stroke_fill="white",stroke_width=2,font_size=20)
        for n,f in enumerate(found[:12],1):
            u,v = (f["at"][0]-l)*k,(f["at"][1]-t)*k
            pen.text((u,v),str(n),fill=(200,0,0) if f["kind"]=="short" else (0,60,200),stroke_fill="white",stroke_width=3,font_size=22,anchor="mm")
        images.append(out)
    board = Image.new("RGB",(sum(i.width for i in images),height),"white")
    x = 0
    for i in images:
        board.paste(i,(x,0)); x += i.width
    board.save(path)
