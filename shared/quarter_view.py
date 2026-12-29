"""Three-quarter drawing of a face -> the "face" entry of a head part.

Front and side drawings leave the roundness between them open. A three-quarter drawing shows it as the far cheek and jaw line.
The angle of that drawing is solved from landmarks that the front drawing shows too, so it is never assumed.
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, lsq_linear
from .geometry import Profile

TILT = np.radians(20)  # A tilt this large counts like one design unit of reading error.


def project(cam, x, y, z):
    """Design units (x from the turning axis, y down, z to the viewer) to drawing pixels."""
    s,yaw,pitch,roll,tx,ty = cam
    a = x*np.cos(yaw)-z*np.sin(yaw)
    b = y*np.cos(pitch)+(x*np.sin(yaw)+z*np.cos(yaw))*np.sin(pitch)
    return np.stack([tx+s*(a*np.cos(roll)-b*np.sin(roll)),ty+s*(a*np.sin(roll)+b*np.cos(roll))],-1)


def solve_camera(marks, center):
    """marks: {name: {front: [[x, y], ...], quarter: [[X, Y], ...], depth: z}}, seen with the face turned to image left.

    A mirrored pair may leave out depth, which is then solved. A single point needs depth, read in the side view.
    """
    free,P,Q,where = [],[],[],[]
    for name,m in marks.items():
        f,q = np.asarray(m["front"],float),np.asarray(m["quarter"],float)
        if f.shape!=q.shape or f.ndim!=2 or f.shape[1]!=2 or len(f) not in (1,2):
            raise ValueError(f"{name}: one point or a mirrored pair, in front and in quarter")
        if m.get("depth") is None:
            if len(f)<2:
                raise ValueError(f"{name}: a single point needs its depth from the side view")
            free.append(name)
        for a,b in zip(f,q):
            P.append(a); Q.append(b); where.append(name)
    P,Q = np.array(P),np.array(Q)
    if 2*len(P)<6+len(free)+2 or not free:
        raise ValueError("Too few landmarks: use at least two mirrored pairs and one point with a depth")
    mid = P[:,1].mean()
    known = np.array([marks[n].get("depth") if n not in free else 0 for n in where],float)
    slot = np.array([free.index(n) if n in free else -1 for n in where])
    depth = lambda v: np.where(slot>=0,v[6:][slot],known)
    miss = lambda v: project(v[:6],P[:,0]-center,P[:,1]-mid,depth(v))-Q
    scale = np.ptp(Q[:,1])/np.ptp(P[:,1])
    start = np.r_[scale,.6,0,0,Q.mean(0),np.full(len(free),known[slot<0].mean() if (slot<0).any() else np.ptp(P[:,0])/2)]
    # A drawing is not a photo. One landmark drawn by convention, often the nose, must not pull the angle: soft loss in design units.
    # Few landmarks cannot tell a tilted head from other depths. Such drawings are made level, so of two answers take the level one.
    fit = least_squares(lambda v:np.r_[miss(v).ravel()/scale,v[2:4]/TILT],start,loss="soft_l1",x_scale=np.maximum(abs(start),.1))
    v = fit.x
    off = np.linalg.norm(miss(v),axis=1)/v[0]
    return v[:6],mid,{n:float(off[[w==n for w in where]].max()) for n in marks},dict(zip(free,v[6:].tolist()))


def outward(y, v):
    """The closest line to v that bends outward everywhere. It assumes nothing else about the shape."""
    A = np.c_[np.ones(len(y)),y-y[0],-np.maximum(y[:,None]-y[None,1:-1],0)]
    low = np.r_[-np.inf,-np.inf,np.zeros(len(y)-2)]
    return A@lsq_linear(A,v,(low,np.inf)).x


def face_entry(part, quarter, turn):
    """part: head part with sections. quarter: marks and cheek, [X, Y] along the far skin outline from the eye to the chin."""
    if not isinstance(quarter,dict) or set(quarter)-{"image","marks","cheek"} or not {"marks","cheek"}<=set(quarter):
        raise ValueError("quarter: marks, cheek and optional image: "+part["id"])
    marks,cheek = quarter["marks"],quarter["cheek"]
    rows = np.asarray(part["sections"],float)
    shape = {k:v for k,v in part.items() if k!="face"}
    center = float(np.interp(np.mean([p[1] for m in marks.values() for p in m["front"]]),rows[:,0],rows[:,1]))
    cam,mid,miss,depths = solve_camera(marks,center)
    s,yaw,pitch,roll,tx,ty = cam
    if not 0<np.degrees(yaw)<90:
        raise ValueError(f"The solved angle is {np.degrees(yaw):.0f} degrees. Mirror the drawing so the face looks to image left, and check the pairs' order")
    d = np.asarray(cheek,float)-[tx,ty]
    if d.ndim!=2 or d.shape[1]!=2 or len(d)<4:
        raise ValueError("cheek: at least four points from the eye to the chin")
    reach = -(d[:,0]*np.cos(roll)+d[:,1]*np.sin(roll))/s
    down = (-d[:,0]*np.sin(roll)+d[:,1]*np.cos(roll))/s
    t = np.linspace(-np.pi,0,361)
    entry = None
    y = mid+down
    for _ in range(6):
        host = Profile(dict(shape,**({"face":entry} if entry else {})))
        q = host.place(np.repeat(t,len(y)),np.tile(np.clip(y,host.lo,host.hi),len(t))).reshape(len(t),len(y),3)
        k = ((q[...,0]-center)*np.cos(yaw)-q[...,2]*np.sin(yaw)).argmin(0),np.arange(len(y))
        along = (q[k][:,0]-center)*np.sin(yaw)+q[k][:,2]*np.cos(yaw)
        y = mid+(down-along*np.sin(pitch))/np.cos(pitch)
        o = np.argsort(y)
        # Reading errors of half a pixel dent the cheek, but cheek to chin is one outward curve.
        curve = outward(y[o],reach[o])
        entry = dict(angle=round(float(np.degrees(yaw)),2),outline=np.c_[y[o],curve].round(2).tolist(),turn=turn)
    return entry,dict(angle=round(float(np.degrees(yaw)),1),pitch=round(float(np.degrees(pitch)),1),roll=round(float(np.degrees(roll)),1),
                      landmark_miss={k:round(v,2) for k,v in miss.items()},solved_depth={k:round(v,1) for k,v in depths.items()},
                      cheek_moved=round(float(abs(curve-reach[o]).max()),2),
                      camera=cam.tolist(),mid=float(mid),center=center)


def grid(image, box, path, step=None, zero=0, sign=1):
    """Enlarge a part of a drawing with a labeled grid. The number at pixel x is zero+sign*x, by default the pixel itself."""
    from PIL import Image, ImageDraw
    l,t,r,b = box
    zoom = max(1,1600//max(r-l,b-t))
    step = step or max(1,round(80/zoom))
    with Image.open(image) as im:
        out = im.convert("RGBA").crop(box).resize(((r-l)*zoom,(b-t)*zoom),Image.LANCZOS)
    d = ImageDraw.Draw(out)
    for x in range(l,r):
        if (zero+sign*x)%step==0:
            d.line([((x-l)*zoom,0),((x-l)*zoom,out.height)],fill=(110,150,230)); d.text(((x-l)*zoom+2,2),str(zero+sign*x),fill=(200,0,0))
    for y in range(-(-t//step)*step,b,step):
        d.line([(0,(y-t)*zoom),(out.width,(y-t)*zoom)],fill=(110,150,230)); d.text((2,(y-t)*zoom+2),str(y),fill=(200,0,0))
    out.save(path)


def scale_of(reference, view):
    """How a view of the sheet is numbered in the design: x on the front and back, depth on the side."""
    front,own = reference["front"]["origin"],reference[view]["origin"]
    zero,sign = dict(front=(0,1),back=(front+own,-1),side=(-own*reference[view].get("facing",1),reference[view].get("facing",1)))[view]
    if zero!=int(zero):
        raise ValueError(f"{view}: origin must be a whole number")
    return int(zero),sign


# Sum of the three channel differences at which a neighboring pixel counts as another color.
COLOR_STEP = 60


def settle(found):
    """Give the blended pixels between two colors, one or two wide, back to both sides. A thin line has a color of its own and stays."""
    found = [[a,b,np.asarray(c,float)] for a,b,c in found]
    i = 0
    while i<len(found):
        a,b,c = found[i]
        before = found[i-1] if i and found[i-1][1]==a else None
        after = found[i+1] if i+1<len(found) and found[i+1][0]==b else None
        if before and np.abs(c-before[2]).sum()<=COLOR_STEP/2:
            before[2] = (before[2]*(before[1]-before[0])+c*(b-a))/(b-before[0]); before[1] = b
        elif b-a<=2 and before and after:
            span = after[2]-before[2]
            t = np.clip((c-before[2])@span/max(span@span,1e-9),0,1)
            if np.abs(before[2]+t*span-c).sum()>COLOR_STEP/2:
                i += 1
                continue
            before[1] = after[0] = a+int(round((1-t)*(b-a)))
        elif b-a==1 and (before or after):
            # The outermost pixel is mixed with what was behind the figure.
            if before: before[1] = b
            else: after[0] = a
        else:
            i += 1
            continue
        found.pop(i)
        i = max(0,i-1)
    return found


def runs(folder, view, left=None, top=None, right=None, bottom=None, step=1):
    """What the drawing shows at each height: [(y, [(from, to, color), ...]), ...] in design numbers.

    Clear pixels are left out, so a gap between two runs is a gap in the figure. A new run starts where the color changes.
    """
    from PIL import Image
    folder = Path(folder)
    reference = json.loads((folder/"reference.json").read_text(encoding="utf8"))
    zero,sign = scale_of(reference,view)
    l,t,r,b = reference[view]["crop"]
    with Image.open(folder/reference["sheet"]) as im:
        image = np.array(im.convert("RGBA").crop((l,t,r,b)))
    solid = image[...,3]>127
    if solid.all():
        raise ValueError(f"{view}: nothing is transparent. Give align_views.py the background color")
    rows = []
    for y in range(max(t,t if top is None else top),min(b,b if bottom is None else bottom+1),step):
        ink,on = image[y-t,:,:3].astype(float),solid[y-t]
        found,a = [],None
        for x in range(r-l+1):
            inside = x<r-l and on[x]
            if a is not None and (not inside or np.abs(ink[x]-np.median(ink[a:x],0)).sum()>COLOR_STEP):
                found.append((a,x,np.median(ink[a:x],0)))
                a = None
            if inside and a is None:
                a = x
        named = sorted((*sorted((zero+sign*(l+a),zero+sign*(l+z))),"".join(f"{int(v):02x}" for v in c)) for a,z,c in settle(found))
        named = [r for r in named if (left is None or r[1]>left) and (right is None or r[0]<right)]
        if named:
            rows.append((y,named))
    return rows


def enlarge_views(folder, out):
    """Every view of an aligned sheet in enlarged pieces, numbered as in the design. Three pieces from head to foot."""
    folder,out = Path(folder),Path(out)
    reference = json.loads((folder/"reference.json").read_text(encoding="utf8"))
    out.mkdir(parents=True,exist_ok=True)
    made = []
    for view in ("front","side","back"):
        if view not in reference:
            continue
        zero,sign = scale_of(reference,view)
        l,t,r,b = reference[view]["crop"]
        tall = math.ceil((b-t)/3)
        wide = math.ceil((r-l)/math.ceil((r-l)/tall))
        lap = tall//10                                                          # a part on a seam is whole in one of the two pieces
        for row,y in enumerate(range(t,b,tall)):
            for col,x in enumerate(range(l,r,wide)):
                path = out/f"{view}_{row+1}{col+1}.png"
                grid(folder/reference["sheet"],(max(l,x-lap),max(t,y-lap),min(r,x+wide+lap),min(b,y+tall+lap)),path,None,zero,sign)
                made.append(path)
    return made
