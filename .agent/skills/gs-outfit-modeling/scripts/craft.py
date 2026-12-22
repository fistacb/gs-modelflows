"""Surface details in source-pixel and local garment coordinates."""
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion


def bytes_to_rgb(code):
    r,g,b = bytes.fromhex(code)
    return r,g,b


def measured_bands(front, marks, x, y, depth, border, edge, kind):
    """Sheet-space landmarks; return depths in drawing pixels."""
    ox,oy = front["offset"]
    mask = front["mask"]
    if kind=="gusset":
        # Outer edge, seam centre, seam edge on one normal to the outline.
        a,b,c = np.asarray(marks["seam"],float)
        inset = np.linalg.norm(b-a)
        radius = np.linalg.norm(c-b)
        if not 0<radius<inset<=edge.max():
            raise ValueError("Seam must fit inside the face")
        # EDT measures centre to centre; half a pixel reaches the outline.
        dist = edge-.5
        bead = radius*np.exp(-((dist-inset)/radius)**2)
        bevel = np.minimum(inset,depth/2)
        shoulder = np.sqrt(np.maximum(0,bevel**2-np.maximum(0,bevel-dist)**2))
        face = depth/2-bevel+shoulder
        return face+bead,-face,border,np.ones_like(edge)
    if kind!="loop":
        raise ValueError("Unknown measured construction")
    left,top,right,bottom = np.asarray(marks["knot"],float)-[ox,oy,ox,oy]
    end = float(marks["loop_bottom"])-oy
    if not (x.min()<left<right<x.max() and 0<=top<bottom<=end<len(mask)):
        raise ValueError("Knot or loop outside silhouette")
    knot = (x>=left)&(x<=right)&(y>=top)&(y<=bottom)
    if not knot.any():
        raise ValueError("Knot misses mask")
    wing = y<end
    centre = (left+right)/2
    half = (right-left)/2
    span = np.where(x<centre,left-x.min(),x.max()-right)
    r = np.clip((abs(x-centre)-half)/span,0,1)
    # Elliptical cross section spans from the measured knot edge to the tip.
    arch = np.sqrt(4*r*(1-r))
    thickness = float(marks["band_thickness"])
    if not 0<thickness<depth:
        raise ValueError("Check band thickness in sheet pixels")
    radius = (depth-thickness)/2
    phase = 2*np.pi*y/end
    crease = thickness*np.cos(phase)*(1-r)
    tail = thickness*np.sin(2*np.pi*(y-end)/(len(mask)-end))
    mid = np.where(wing,crease,tail)
    half_gap = np.where(wing,radius*arch,0)+thickness/2
    dome = np.sqrt(np.maximum(0,1-((x-centre)/half)**2))
    half_gap[knot] = (thickness/2+radius*dome)[knot]
    mid[knot] = 0
    side = border & (~wing | knot | ((1-r)*span<=thickness))
    return mid+half_gap,mid-half_gap,side,np.ones_like(edge)


def relief(front, rule):
    mask = front["mask"]
    y,x = np.nonzero(mask)
    width = np.ptp(x)+1
    depth = width*float(rule["depth_ratio"])
    if not 0<depth<=width:
        raise ValueError("Check relief depth")
    rgb = front["rgb"][y,x]
    edge = distance_transform_edt(np.pad(mask,1))[1:-1,1:-1][y,x]
    border = (mask & ~binary_erosion(mask))[y,x]
    kind = rule["construction"]
    if "landmarks" not in rule:
        raise ValueError(f"{kind} needs measured landmarks; see references/measurement.md")
    high,low,side,_ = measured_bands(front,rule["landmarks"],x,y,depth,border,edge,kind)
    # Preserve the drawing. Mirror its colour on an unobserved back.
    pts = [np.c_[x,y,high],np.c_[x,y,low]]
    colors = [rgb,rgb]
    wall = np.median(rgb,axis=0) if "edge_color" not in rule else np.array(bytes_to_rgb(rule["edge_color"]))
    # Sample the wall at the same one-pixel pitch as the source faces.
    counts = np.ceil((high-low)[side]).astype(int)
    ids = np.flatnonzero(side)
    # Project the measured edge luminance around both lips of the wall.
    # A loop uses the thickness of its band, a gusset uses its seam inset.
    marks = rule["landmarks"]
    lip = (np.linalg.norm(np.subtract(*marks["seam"][:2])) if kind=="gusset"
           else float(marks["band_thickness"]))
    rings = np.floor(edge-.5).astype(int)
    levels = np.unique(rings[rings<=lip])
    luminance = np.array([np.median(rgb[rings==r].mean(1)) for r in levels])
    if luminance.size==0 or not luminance[-1]:
        levels,luminance = np.array([0]),np.array([1.])
    for i in range(1,counts.max(initial=0)):
        active = counts>i
        k = ids[active]
        z = low[k]+(high[k]-low[k])*i/counts[active]
        pts.append(np.c_[x[k],y[k],z])
        inset = np.minimum(z-low[k],high[k]-z)
        tone = np.interp(inset,levels,luminance)/luminance[-1]
        colors.append(np.clip(wall*tone[:,None],0,255))
    return np.vstack(pts),np.vstack(colors)


def fabric(tone,p,normal,waist,mat,folder):
    """Triplanar weave from a drawing swatch registered by waist span."""
    from PIL import Image
    amount = float(mat["fabric_finish"])
    if not 0<=amount<=1:
        raise ValueError("fabric_finish must be in [0,1]")
    if amount==0:
        return
    swatch = mat.get("swatch")
    if not swatch:
        raise ValueError("Positive fabric_finish needs a registered swatch")
    span = float(swatch["waist_px"])
    with Image.open(folder/swatch["image"]) as im:
        x,y,r,b = swatch["box"]
        if not (0<=x<r<=im.width and 0<=y<b<=im.height and 0<span<np.inf):
            raise ValueError("Invalid material swatch registration")
        tile = np.asarray(im.crop((x,y,r,b)).convert("L"),float)
    if not tile.mean():
        raise ValueError("Black swatch has no relative luminance")
    tile /= tile.mean()
    h,w = tile.shape
    a,b,c = np.floor(p/waist*span).astype(int).T
    samples = np.column_stack((tile[b%h,c%w],tile[c%h,a%w],tile[b%h,a%w]))
    weights = normal**2
    tone *= 1+amount*((samples-1)*weights).sum(1)/np.maximum(weights.sum(1),np.finfo(float).eps)


def link(source, dest, spec, frame, children=()):
    """Bend the last segment toward a measured socket, preserving its cross-section."""
    a,b = source[:,:3].astype(float),dest[:,:3]
    point = np.asarray(spec["socket"],float)
    if point.shape!=(3,) or not np.all((point>=0)&(point<=1)):
        raise ValueError("Normalized XYZ socket required")
    goal = b.min(0)+point*np.ptp(b,axis=0)
    socket = b[np.linalg.norm(b-goal,axis=1).argmin()]
    axis = int(spec.get("axis",2))
    f = float(spec.get("reach",1))
    if not 0<f<=1 or axis not in (0,1,2) or np.ptp(a[:,axis])<=0:
        raise ValueError("Invalid link direction")
    if spec.get("end","min") not in ("min","max"):
        raise ValueError("Invalid link end")
    u = (a[:,axis]-a[:,axis].min())/np.ptp(a[:,axis])
    if spec.get("end","min")=="max":
        u = 1-u
    end = a[u==0].mean(0)
    t = np.clip(1-u/f,0,1)
    source[:,:3] = a+(socket-end)*(t*t*(3-2*t))[:,None]
    for child in children:
        pos = (child[:,axis].mean()-a[:,axis].min())/np.ptp(a[:,axis])
        if spec.get("end","min")=="max":
            pos = 1-pos
        k = np.clip(1-pos/f,0,1)
        child[:,:3] += (socket-end)*(k*k*(3-2*k))
    error = np.linalg.norm(source[:,:3]-socket,axis=1).min()
    return dict(nearest=float(error*frame[2]),initial=float(np.linalg.norm(socket-end)*frame[2]))
