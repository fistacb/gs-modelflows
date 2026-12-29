"""What is drawn inside the outline of each item: its lines, patterns and shadows, as areas of one color.

read() finds the areas in one drawing. Each is a color and a polygon in the numbers of the design, so nothing of the picture
itself is kept. paint() gives the splats of a part the color of the area they lie in, seen from the side they face."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, find_objects, grey_closing, label, maximum_filter, uniform_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .quarter_view import COLOR_STEP
from .texture_sampling import rgb

FACING = .5     # cosine. Past 60 degrees a drawn pixel would stretch over more than two
FINE = 2        # corners per pixel, so that a line one pixel wide keeps both of its sides
BOX = np.ones((3,3))


def reading(height):
    """Pixels that a point read on the enlarged grid may be off: a hundredth of a piece, and three pieces show the whole figure."""
    return max(1,round(height/3/100))


def along(path, width, count=60):
    """Center, direction and width at even steps of a lock."""
    p,w = np.asarray(path,float)[:,:2],np.asarray(width,float)
    s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    u = np.linspace(0,s[-1],count)
    c = PchipInterpolator(s,p)(u)
    d = np.gradient(c,axis=0)
    return c,d/np.maximum(np.linalg.norm(d,axis=1),1e-9)[:,None],PchipInterpolator(s,w)(u)


def rim(mark, square):
    """The middle of the wire of a ring or frame, or the edge of a dot."""
    a = np.linspace(0,2*np.pi,65)
    c = np.c_[np.cos(a),np.sin(a)]
    if square:
        c /= abs(c).max(1)[:,None]
    return np.asarray(mark["center"],float)[:2]+c*mark["radii"]


def outlines(one, reach=None):
    """Closed outlines of a measured item. reach: [left, right] of the drawing, for a band that runs across it."""
    if "rows" in one:
        v = np.array(one["rows"],float)
        y = np.linspace(v[0,0],v[-1,0],80)
        a,b = (PchipInterpolator(v[:,0],v[:,k])(y) for k in (1,2))
        yield np.r_[np.c_[a,y],np.c_[b,y][::-1]]
    for lock in one.get("locks",[]):
        c,d,w = along(lock["path"],lock["width"])
        off = np.c_[-d[:,1],d[:,0]]*w[:,None]/2
        yield np.r_[c+off,(c-off)[::-1]]
    for mark in one.get("dot",[]):
        yield rim(mark,False)
    if "band" in one and reach is not None:
        y,h = one["band"]["y"],one["band"]["width"]/2
        yield np.array([[reach[0],y-h],[reach[1],y-h],[reach[1],y+h],[reach[0],y+h]])


def cover(one, put, shape, reach, off):
    """The pixels inside the outlines of an item. put turns numbers of the design into pixels."""
    pic = Image.new("1",shape[::-1])
    pen = ImageDraw.Draw(pic)
    for p in outlines(one,reach):
        pen.polygon([tuple(v) for v in put(p)],fill=1)
    for key in ("ring","frame"):
        for mark in one.get(key,[]):
            pen.line([tuple(v) for v in put(rim(mark,key=="frame"))],fill=1,width=max(1,int(np.ceil(mark["width"]))))
    # A point may be a few pixels off, and so may the outline between two points.
    return binary_dilation(np.array(pic),BOX,off)


def palette(pixels):
    """The colors of an area, the most frequent first. Each is a visible step away from the others."""
    bins,count = np.unique(np.round(pixels/8).astype(int),axis=0,return_counts=True)
    found = []
    for c in bins[np.argsort(-count,kind="stable")]*8.:
        if all(np.abs(c-g).sum()>=COLOR_STEP for g in found):
            found.append(c)
    return np.array(found)


def nearest(pixels, colors):
    best,index = np.full(len(pixels),np.inf),np.zeros(len(pixels),int)
    for k,c in enumerate(colors):
        far = np.abs(pixels-c).sum(1)
        hit = far<best
        best[hit],index[hit] = far[hit],k
    return index


def flat_areas(colors, on):
    """(area number of each pixel, 0 outside the figure; index of its color)."""
    index = np.full(on.shape,-1)
    tones = palette(colors[on])
    index[on] = nearest(colors[on],tones)
    areas,n = np.zeros(on.shape,int),0
    for k in range(len(tones)):
        g,c = label(index==k)
        areas[g>0] = g[g>0]+n
        n += c
    return areas,index


def behind(colors, on, paper, spots, off):
    """The background that shows between the items, for example between the hair and the neck.

    It has the very color of the background around the figure. White cloth on white paper has a color spot of its own."""
    far = np.abs(colors-rgb(paper["color"])).sum(2)
    groups,n = label(on&(far<=paper["noise"]))
    if not n:
        return np.zeros(on.shape,bool)
    size = np.zeros(n+1)
    np.maximum.at(size,groups.ravel(),distance_transform_edt(groups>0).ravel())
    hole = size>off
    hole[[groups[y,x] for x,y in spots]+[0]] = False
    # Its softened edge belongs to it.
    return binary_dilation(hole[groups],BOX,2)&(far<COLOR_STEP)


def owners(colors, on, covers, spots):
    """The item each pixel belongs to, 0 where no outline covers it.

    An area belongs to an item whose outline covers it and from whose color spots it is reached over the smallest steps of color.
    If several are equal, to the topmost. covers and spots run from the body outward."""
    areas,index = flat_areas(colors,on)
    n,flat = areas.max(),areas.ravel()
    size = np.maximum(np.bincount(flat,minlength=n+1),1)
    mean = np.stack([np.bincount(flat,colors[...,k].ravel(),n+1) for k in range(3)],1)/size[:,None]
    side = [np.c_[a[k],b[k]] for a,b in ((areas[1:],areas[:-1]),(areas[:,1:],areas[:,:-1])) for k in [(a!=b)&(a>0)&(b>0)]]
    pair = np.unique(np.sort(np.concatenate(side),1),axis=0)
    step = np.abs(mean[pair[:,0]]-mean[pair[:,1]]).sum(1)+1
    top,owner,above = np.full(on.shape,np.inf),np.zeros(on.shape,int),np.zeros(on.shape,bool)
    for item in range(len(covers),0,-1):
        own = covers[item-1]
        start = {areas[y,x] for x,y in spots[item-1] if own[y,x]}
        # Something in front can divide an item. Each piece starts from its own largest color.
        pieces,count = label(own,BOX)
        for j in range(1,count+1):
            piece = (pieces==j)&on
            if start&set(np.unique(areas[piece]).tolist())-{0}:
                continue
            piece = piece&~above if (piece&~above).any() else piece
            if piece.any():
                k = np.bincount(index[piece]).argmax()
                start.add(np.bincount(areas[piece&(index==k)]).argmax())
        above |= own
        start = sorted(int(v) for v in start-{0})
        if not start:
            continue
        inside = np.bincount(flat,own.ravel(),n+1)>size/2
        inside[start] = True
        use = inside[pair].all(1)
        graph = coo_matrix((step[use],pair[use].T),(n+1,n+1)).tocsr()
        far = np.round(dijkstra(graph,directed=False,indices=start,min_only=True)/COLOR_STEP)
        score = np.where(own&on,far[areas],np.inf)
        better = score<top
        top[better],owner[better] = score[better],item
    return owner


def light(colors):
    """Brightness of a pixel. The background counts as white, or a black line would not end there."""
    return colors[...,:3].sum(-1)


def rims(colors, on, owner, off):
    """Give the dark line between two items to the one in front. It is drawn around that one, whatever its color is close to."""
    bright = np.where(on,light(colors),765.)
    size = 2*off+1
    line = on&(grey_closing(bright,(size,size))-bright>=COLOR_STEP)
    # A line reaches no farther than its own width from the area that it surrounds.
    front = maximum_filter(np.where(line,0,owner),size)
    return np.where(line&(owner>0),np.maximum(front,owner),owner)


def polygons(colors, mask, zero, plain):
    """Areas of one color in mask as [color, polygon], the largest first. All of them lie on one area of the plain color.

    Where something in front covers the item, the plain color goes on. A line drawn around it must not fill it."""
    import cv2
    tones = palette(colors[mask])
    index = np.full(mask.shape,-1)
    index[mask] = nearest(colors[mask],tones)

    def edge(own, corner):
        """Outlines of an area, each joined to its holes by a cut without width."""
        big = np.kron(own,np.ones((FINE,FINE),np.uint8)).astype(np.uint8)
        # Every corner stays. A simplified outline moves by as much as a thin line is wide.
        lines,tree = cv2.findContours(big,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        lines = [line[:,0] for line in lines]
        for k,line in enumerate(lines):
            if tree[0][k][3]>=0:
                continue
            path = [line]
            for j,hole in enumerate(lines):
                if tree[0][j][3]==k and len(hole)>2:
                    path += [hole,hole[:1],line[:1]]
            yield float(cv2.contourArea(line)),(np.concatenate(path)+.5)/FINE+corner

    tone = lambda pixels: bytes(np.median(pixels,0).round().astype(np.uint8)).hex()
    # Holes in the item are places that something else covers.
    under = [[plain,pack(zero(p))] for _,p in edge(binary_fill_holes(mask),np.zeros(2))]
    found = []
    for k in range(len(tones)):
        groups,_ = label(index==k,BOX)
        for j,box in enumerate(find_objects(groups),1):
            own = groups[box]==j
            # Even one pixel counts: the splats average what is smaller than they are, and what is left out would show the plain color.
            found += [(size,[tone(colors[box][own]),pack(zero(p))]) for size,p in edge(own,[box[1].start,box[0].start])]
    return under+[v for _,v in sorted(found,key=lambda f:-f[0])]


def pack(points):
    return " ".join(f"{x:g},{y:g}" for x,y in np.round(points,1).tolist())


def unpack(text):
    return np.array([p.split(",") for p in text.split()],float)


def read(image, figure, crop, zero, sign, items, spots, plain, paper=None):
    """One drawing. items: {name: measured shapes} from the body outward, spots: {name: [[x, y], ..]} on their own colors.
    plain: {name: its plain color}.

    Returns {name: [[color, polygon], ..]}, the wide areas in no outline as (pixels, box, spot, color), and the spots that lie
    beside the outline of their own item as (name, spot)."""
    l,t,r,b = crop
    colors = image[t:b,l:r,:3].astype(float)
    on = figure[t:b,l:r]&(image[t:b,l:r,3]>127)
    put = lambda p: np.c_[sign*(np.asarray(p,float)[:,0]-zero)-l,np.asarray(p,float)[:,1]-t]
    back = lambda p: np.c_[zero+sign*(p[:,0]+l),p[:,1]+t]
    names,off = list(items),reading(b-t)
    covers = [cover(items[n],put,on.shape,back(np.array([[0,0],[r-l,0]]))[:,0],off) for n in names]
    beside,starts = [],[]
    for n,own in zip(names,covers):
        starts.append([])
        for spot in spots[n]:
            x,y = np.floor(put([spot])[0]).astype(int)
            if 0<=x<on.shape[1] and 0<=y<on.shape[0] and own[y,x]:
                starts[-1].append((x,y))
            else:
                beside.append((n,spot))
    if paper:
        on &= ~behind(colors,on,paper,[p for s in starts for p in s],off)
    if not on.any() or not names:
        return {},[],beside
    # A lock and a dot show their own color in the middle.
    inner = [[tuple(np.floor(put(np.asarray(q)[None,:2])[0]).astype(int)) for q in
              [along(k["path"],k["width"],3)[0][1] for k in items[n].get("locks",[])]+[m["center"] for m in items[n].get("dot",[])]] for n in names]
    inside = lambda p: 0<=p[0]<on.shape[1] and 0<=p[1]<on.shape[0]
    owner = owners(colors,on,covers,[s+[p for p in m if inside(p)] for s,m in zip(starts,inner)])
    owner = rims(colors,on,owner,off)
    left,_ = label(on&(owner==0))
    size = distance_transform_edt(left>0)
    wide,gaps = np.zeros(on.shape,bool),[]
    for j,box in enumerate(find_objects(left),1):
        own = left[box]==j
        thick = np.where(own,size[box],0)
        # What is no wider than the reading of a point is a line, or the edge of the item beside it.
        if thick.max()>off:
            wide[box] |= own
            y,x = np.unravel_index(thick.argmax(),thick.shape)
            corner = back(np.array([[box[1].start,box[0].start],[box[1].stop,box[0].stop],[x+box[1].start,y+box[0].start]],float))
            tone = bytes(np.median(colors[box][own],0).round().astype(np.uint8)).hex()
            gaps.append((int(own.sum()),[*sorted(corner[:2,0].round().astype(int).tolist()),*corner[:2,1].round().astype(int).tolist()],
                         corner[2].round().astype(int).tolist(),tone))
    near = distance_transform_edt(owner==0,return_indices=True)[1]
    full = np.where(on&~wide,owner[near[0],near[1]],0)
    areas = {}
    for k,box in enumerate(find_objects(full,max_label=len(names)),1):
        if box is not None:
            corner = np.array([box[1].start,box[0].start])
            areas[names[k-1]] = polygons(colors[box],full[box]==k,lambda p: back(p+corner),plain[names[k-1]])
    return areas,sorted(gaps,key=lambda g:-g[0]),beside


# The axis across each drawing. One side stands for both when only one is drawn.
ACROSS = dict(front=0,back=0,left=2,right=2)


def paint(item, q, normal, allowed, c, step):
    """Replace the generated color of every splat by the drawn one, in the drawing that it faces most.

    What no drawing shows keeps the generated color and its shadow."""
    views,weight = [],[]
    drawn = {spec["side"]:spec["areas"] for spec in item["drawn"]}
    if set(drawn)-set(ACROSS):
        raise ValueError(f"drawn side: {', '.join(ACROSS)}")
    both = not {"left","right"}<=set(drawn)
    for side,areas in drawn.items():
        if areas:
            views.append((ACROSS[side],areas))
            # A drawing with x across is seen along the depth, one with depth across along x.
            toward = normal[:,2-ACROSS[side]]*(1 if side in ("front","right") else -1)
            weight.append(abs(toward) if both and side in ("left","right") else toward)
    c = np.asarray(c,float)
    if not views:
        return c
    weight = np.array(weight)
    order = np.argsort(-weight,axis=0)
    todo = np.asarray(allowed,bool).copy()
    for rank in range(len(views)):
        for k,(axis,areas) in enumerate(views):
            on = np.flatnonzero(todo&(order[rank]==k)&(weight[k]>=FACING))
            if len(on):
                tone,hit = look_up(areas,q[on][:,[axis,1]],step)
                c[on[hit]] = tone[hit]
                todo[on[hit]] = False
    return c


def look_up(areas, spots, step):
    """The mean color of the areas under a splat at each spot, and whether they cover most of it."""
    shapes = [(rgb(tone),unpack(line)) for tone,line in areas]
    corner = np.min([p.min(0) for _,p in shapes],0)-1
    w,h = np.ceil((np.max([p.max(0) for _,p in shapes],0)+1-corner)*FINE).astype(int)
    pic = Image.new("RGBA",(int(w),int(h)),(0,0,0,0))
    pen = ImageDraw.Draw(pic)
    for tone,p in shapes:
        at = (p-corner)*FINE-.5
        pen.polygon([tuple(v) for v in at],fill=(*(int(v) for v in tone),255))
    pic = np.array(pic,float)
    seen = pic[...,3:]/255
    size = max(1,round(step*FINE))
    mean = uniform_filter(np.dstack([pic[...,:3]*seen,seen]),(size,size,1),mode="constant")
    x,y = np.floor((spots-corner)*FINE).astype(int).T
    ok = (x>=0)&(y>=0)&(x<w)&(y<h)
    got = np.zeros((len(spots),4))
    got[ok] = mean[y[ok],x[ok]]
    return got[:,:3]/np.maximum(got[:,3:],1e-6),got[:,3]>.5
