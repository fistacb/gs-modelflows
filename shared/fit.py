"""Move the measured values of clothes from the body they were drawn on to another body.

Every value keeps its place along the bones and its distance from the skin. Only the numbers move: the clothes are built
again from them, so nothing is stretched. Both bodies are read from their finished points, whatever kinds of parts they use."""
import copy
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from .drawn import pack, unpack

ARM = ("upper_arm","forearm","hand")
LEG = ("thigh","shin","foot")
TRUNK = ("chest","spine_lower","pelvis","neck","root")
# Lengths that grow with the body, and values that mean the same on every body.
LENGTHS = set("""width thickness lift line_width groove_depth size radius radii r R z pitch mask_pad feather step length""".split())
KEEP = set("""id kind bone layer fabric color shade_color inner_color rim_color cap_color line_color spiral_color exponent close surface look
material unit overlap contact paint taper grooves edge section outline cup mass shine curl spread mark count ends paint_ends dense facing
face direction up thumb side planes depth_ratio shade_share theta gradient white_threshold estimate""".split())
SIDES = ("left","right")


def scaled(v, s):
    return (np.asarray(v,float)*s).tolist()


class Body:
    """The outline of a body along its height, and along each arm."""

    def __init__(self, points, frame, parts):
        """points: the splats of the finished body. parts: its parts.json."""
        cx,floor,unit = frame
        q = np.asarray(points,float)*unit
        q = np.c_[q[:,0]+cx,floor-q[:,2],-q[:,1]]
        self.names,clouds = {},{}
        for name,p in parts.items():
            if p.get("kind")!="decal":
                self.names.setdefault(p["bone"],[]).append(name)
                clouds.setdefault(p["bone"],[]).append(q[p["start"]:p["stop"]])
        self.clouds = {k:np.concatenate(v) for k,v in clouds.items()}
        missing = [b for b in ("head","chest") if b not in self.clouds]
        if missing:
            raise ValueError(f"The body has no part on bone {missing[0]}")
        self.marks = self.landmarks()
        self.outlines = {"head":self.outline(["head"]),"trunk":self.trunk()}
        self.arms = {}
        for side in ("_L","_R"):
            leg = [b+side for b in LEG if b+side in self.clouds]
            if leg:
                self.outlines["leg"+side] = self.outline(leg)
            arm = [b+side for b in ARM if b+side in self.clouds]
            if arm:
                self.arms["arm"+side] = self.arm(arm)

    def height(self, stem, pick):
        """The top or the bottom of a bone's parts. Two sides are averaged."""
        v = [pick(self.clouds[b][:,1]) for b in (stem,stem+"_L",stem+"_R") if b in self.clouds]
        return float(np.mean(v)) if v else None

    def landmarks(self):
        """Heights that mean the same on every body, from the top down. Parts overlap, so a joint is the middle of the overlap."""
        joint = lambda a,b: None if None in (a,b) else (a+b)/2
        top = lambda b: self.height(b,np.min)
        low = lambda b: self.height(b,np.max)
        found = dict(crown=top("head"),chin=low("head"),shoulder=top("chest"),waist=joint(low("chest"),top("pelvis")),
                     crotch=low("pelvis"),knee=joint(low("thigh"),top("shin")),ankle=joint(low("shin"),top("foot")),floor=low("foot"))
        return {k:v for k,v in found.items() if v is not None}

    def outline(self, bones):
        """[left, right, back, front] at each height."""
        q = np.concatenate([self.clouds[b] for b in bones if b in self.clouds])
        return Outline(q[:,1],q[:,[0,2]])

    def trunk(self):
        line = self.outline([b for b in TRUNK if b!="neck"])
        legs = [b+s for b in LEG for s in ("_L","_R") if b+s in self.clouds]
        if not legs:
            return line
        # A skirt hangs around both legs, and what hangs from the hips does not narrow again at the knees.
        both = self.outline(legs)
        y = np.r_[line.y,both.y[both.y>line.y[-1]]]
        v = line(y)
        low = y>=both.y[0]
        v[low,::2],v[low,1::2] = np.minimum(v[low,::2],both(y[low])[:,::2]),np.maximum(v[low,1::2],both(y[low])[:,1::2])
        k = int(np.argmax(low))
        v[k:,::2],v[k:,1::2] = np.minimum.accumulate(v[k:,::2]),np.maximum.accumulate(v[k:,1::2])
        return Outline.of(y,v)

    def arm(self, bones):
        parts = [self.clouds[b] for b in bones]
        d = parts[-1].mean(0)-parts[0].mean(0) if len(parts)>1 else None
        if d is None:
            q = parts[0]-parts[0].mean(0)
            d = np.linalg.svd(q,full_matrices=False)[2][0]
            d = d*np.sign(d@(parts[0].mean(0)-self.clouds["chest"].mean(0)))
        d = d/np.linalg.norm(d)
        depth = np.array([0,0,1.])-d[2]*d
        depth /= np.linalg.norm(depth)
        across = np.cross(depth,d)
        # Across an arm that points sideways is down in the drawing, on both sides of the body.
        across *= 1 if across[1]>=0 else -1
        axes = np.stack([d,across,depth])
        along = [p@d for p in parts]
        joints = [along[0].min(),*[(a.max()+b.min())/2 for a,b in zip(along,along[1:])],along[-1].max()]
        q = np.concatenate(parts)@axes.T
        return dict(axes=axes,joints=dict(zip([*bones,"end"],joints)),outline=Outline(q[:,0],q[:,1:]))


class Outline:
    def __init__(self, s, q):
        """The outermost points of each slice. Slices are as thick as the points need to close the ring."""
        n = max(2,min(200,len(s)//200))
        edges = np.linspace(s.min(),s.max(),n+1)
        k = np.clip(np.searchsorted(edges,s,"right")-1,0,n-1)
        v = np.full((n,4),np.nan)
        for i in range(n):
            if (k==i).any():
                a,b = q[k==i].min(0),q[k==i].max(0)
                v[i] = a[0],b[0],a[1],b[1]
        have = ~np.isnan(v[:,0])
        self.y,self.v = ((edges[1:]+edges[:-1])/2)[have],v[have]

    @classmethod
    def of(cls, y, v):
        self = cls.__new__(cls)
        self.y,self.v = y,v
        return self

    def __call__(self, y):
        return np.stack([np.interp(y,self.y,c) for c in self.v.T],-1)


class Along:
    """Landmark to landmark, and at body scale beyond the ends."""

    def __init__(self, src, dst, scale, what):
        shared = [k for k in src if k in dst]
        a,b = (np.array([m[k] for k in shared],float) for m in (src,dst))
        if len(a)<2 or (np.diff(a)<=0).any() or (np.diff(b)<=0).any():
            raise ValueError(f"{what}: the joints of the two bodies do not match: {shared} at {np.round(a).tolist()} and {np.round(b).tolist()}")
        self.a,self.b,self.scale,self.line = a,b,scale,PchipInterpolator(a,b)

    def __call__(self, y):
        y = np.asarray(y,float)
        inside = self.line(np.clip(y,self.a[0],self.a[-1]))
        return inside+(np.minimum(y-self.a[0],0)+np.maximum(y-self.a[-1],0))*self.scale


class Fit:
    def __init__(self, src, dst):
        self.src,self.dst = src,dst
        size = lambda b: b.marks[[k for k in ("floor","ankle","knee","crotch","waist") if k in src.marks and k in dst.marks][0]]-b.marks["shoulder"]
        self.body = size(dst)/size(src)
        self.head = (dst.marks["chin"]-dst.marks["crown"])/(src.marks["chin"]-src.marks["crown"])
        low = [k for k in src.marks if k!="crown" and k!="chin"]
        self.down = Along({k:src.marks[k] for k in low},dst.marks,self.body,"trunk and legs")
        self.up = Along({k:src.marks[k] for k in ("crown","chin")},dst.marks,self.head,"head")
        self.arm = {k:Along(src.arms[k]["joints"],dst.arms[k]["joints"],self.body,k) for k in src.arms if k in dst.arms}

    def chain(self, bone):
        stem,side = (bone[:-2],bone[-2:]) if bone[-2:] in ("_L","_R") else (bone,"")
        name = "head" if bone=="head" else "trunk" if bone in TRUNK else "arm"+side if stem in ARM else "leg"+side if stem in LEG else None
        if name is None or name not in {**self.src.outlines,**self.src.arms} or name not in {**self.dst.outlines,**self.dst.arms}:
            raise ValueError(f"no matching bone {bone} on both bodies")
        return name

    def axes(self, chain):
        """The directions of width and thickness in a cross section, on each body."""
        if chain in self.arm:
            return [(self.src.arms[chain]["axes"][k],self.dst.arms[chain]["axes"][k]) for k in (1,2)]
        return [(np.eye(3)[k],np.eye(3)[k]) for k in (0,2)]

    def scale(self, chain):
        return self.head if chain=="head" else self.body

    def tall(self, chain, y):
        """A height on one body as a height on the other."""
        return (self.up if chain=="head" else self.down)(y)

    def across(self, q, a, b, s):
        """q: offsets in a cross section. Inside the body they keep their share of it, outside their distance from the skin."""
        ca,cb = (np.stack([v[:,::2].T[i]+v[:,1::2].T[i] for i in (0,1)],1)/2 for v in (a,b))
        ra,rb = (np.maximum(np.stack([v[:,1]-v[:,0],v[:,3]-v[:,2]],1)/2,1e-6) for v in (a,b))
        o = q-ca
        e = np.linalg.norm(o/ra,axis=1)[:,None]
        skin = o/np.maximum(e,1)
        return cb+skin/ra*rb+(o-skin)*s,e[:,0],ra,rb

    def points(self, chain, p, more=False):
        """[x, y, depth] on one body to the same place on the other."""
        p = np.atleast_2d(np.asarray(p,float))
        s = self.scale(chain)
        if chain in self.arm:
            A,B = self.src.arms[chain],self.dst.arms[chain]
            q = p@A["axes"].T
            t = self.arm[chain](q[:,0])
            o,e,ra,rb = self.across(q[:,1:],A["outline"](q[:,0]),B["outline"](t),s)
            out = np.c_[t,o]@B["axes"]
        else:
            t = self.tall(chain,p[:,1])
            o,e,ra,rb = self.across(p[:,[0,2]],self.src.outlines[chain](p[:,1]),self.dst.outlines[chain](t),s)
            out = np.c_[o[:,0],t,o[:,1]]
        return (out,e,ra,rb) if more else out

    def middle(self, chain, p, k):
        """The body's own coordinate k (0 x, 2 depth) next to points whose coordinate k is not given."""
        p = np.asarray(p,float)
        if chain in self.arm:
            A = self.src.arms[chain]
            ends = [A["joints"][j] for j in A["joints"]]
            t = np.linspace(ends[0],ends[-1],50)
            v = A["outline"](t)
            c = np.c_[t,(v[:,0]+v[:,1])/2,(v[:,2]+v[:,3])/2]@A["axes"]
            near = 2-k
            order = np.argsort(c[:,near])
            return np.interp(p[:,near],c[order,near],c[order,k])
        v = self.src.outlines[chain](p[:,1])
        return (v[:,0]+v[:,1])/2 if k==0 else (v[:,2]+v[:,3])/2

    def flat(self, chain, path, side="front"):
        """[x, y] on the front or back, [depth, y] on the left or right."""
        path = np.atleast_2d(np.asarray(path,float))
        given,free = (2,0) if side in SIDES else (0,2)
        p = np.zeros((len(path),3))
        p[:,given],p[:,1] = path.T
        p[:,free] = self.middle(chain,p,free)
        return self.points(chain,p)[:,[given,1]]

    def rows(self, chain, rows):
        """Heights are added where the body changes between two measured ones, so the cloth follows the new body there too."""
        rows = np.asarray(rows,float)
        if len(rows)<2:
            raise ValueError("rows: at least two heights")
        between = PchipInterpolator(rows[:,0],rows[:,1:],axis=0)
        def move(y):
            v = between(y)
            mx,mz = (v[:,0]+v[:,1])/2,(v[:,2]+v[:,3])/2
            # The four outermost points of a section. The skin's middle keeps a one-sided part on its side.
            l,r = (self.points(chain,np.c_[v[:,i],y,self.middle(chain,np.c_[v[:,i],y,mz],2)]) for i in (0,1))
            b,f = (self.points(chain,np.c_[self.middle(chain,np.c_[mx,y,v[:,i]],0) if chain not in self.arm else mx,y,v[:,i]]) for i in (2,3))
            return np.c_[(l[:,1]+r[:,1]+b[:,1]+f[:,1])/4,l[:,0],r[:,0],b[:,2],f[:,2]]
        y = rows[:,0]
        allowed = 2*self.scale(chain)
        for _ in range(4):
            out = move(y)
            if (np.diff(out[:,0])<=0).any():
                raise ValueError("rows: heights change their order on the other body")
            mid = (y[1:]+y[:-1])/2
            want = move(mid)
            off = abs(PchipInterpolator(out[:,0],out[:,1:],axis=0)(np.clip(want[:,0],out[0,0],out[-1,0]))-want[:,1:]).max(1)
            if not (off>allowed).any():
                break
            y = np.sort(np.r_[y,mid[off>allowed]])
        return np.round(move(y),2).tolist()


def place(fit, chain, spec, side, rename):
    """One lock, line, crease, ring or braid."""
    out = dict(spec)
    side = spec.get("side",side)
    s = fit.scale(chain)
    if "path" in spec:
        p = np.asarray(spec["path"],float)
        if p.shape[1]==2:
            out["path"] = fit.flat(chain,p,side).tolist()
        else:
            q,e,ra,rb = fit.points(chain,p,True)
            # A strand around a limb is a sleeve. Its two sides are moved, so each keeps its own distance from the skin.
            for k,(key,axis) in enumerate(zip(("width","thickness"),fit.axes(chain))):
                if key in spec and "outline" not in spec:
                    v = np.asarray(spec[key],float)
                    w = np.full(len(p),float(v)) if v.ndim==0 else np.interp(np.linspace(0,1,len(p)),np.linspace(0,1,len(v)),v)
                    around = (e<1)&(w/2>=ra[:,k]*.5)
                    a,b = (fit.points(chain,p+t*w[:,None]/2*axis[0]) for t in (-1,1))
                    size = ((b-a)*axis[1]).sum(1)
                    q = np.where(around[:,None],q+(((a+b)/2-q)*axis[1]).sum(1)[:,None]*axis[1],q)
                    out[key] = np.where(around,size,w*s).tolist() if around.any() or v.ndim else float(v*s)
            out["path"] = q.tolist()
    for key in ("ring","frame","dot"):
        if key in spec:
            c = spec[key]["center"]
            out[key] = dict(center=(fit.flat(chain,c,side) if len(c)==2 else fit.points(chain,c))[0].tolist(),radii=scaled(spec[key]["radii"],s))
    if "around" in spec:
        out["around"] = band(fit,chain,spec["around"],rename)
    if "host" in spec:
        out["host"] = hosts(spec["host"],rename)
    for key in LENGTHS&set(spec):
        if out[key] is spec[key]:
            out[key] = scaled(spec[key],s)
    return out


def hosts(v, rename):
    return [rename.get(h,h) for h in v] if isinstance(v,list) else rename.get(v,v)


def band(fit, chain, v, rename):
    return dict(v,host=hosts(v["host"],rename),y=fit.tall(chain,v["y"]).tolist())


def part(fit, item, rename):
    """One part of a garment on the other body."""
    name = item["id"]
    if "baked" in item or "masks" in item:
        raise ValueError(f"{name}: colors taken from a projected drawing belong to its own shape. Build the part from measured colors")
    # picture() moves the picture of a pattern once the new shape is known.
    pictures = {k:item[k] for k in ("front","back") if k in item}
    item = {k:v for k,v in item.items() if k not in pictures}
    chain = fit.chain(item["bone"])
    s = fit.scale(chain)
    side = item.get("side","front")
    if item.get("kind")=="strand":
        # Locks take what they do not set themselves from the part, and a sleeve needs its width next to its path.
        if "locks" in item:
            shared = {k:item[k] for k in ("width","thickness") if k in item}
            locks = [place(fit,chain,{**shared,**p},side,rename) for p in item["locks"]]
            item = {**{k:v for k,v in item.items() if k not in shared},"locks":locks}
        out = place(fit,chain,item,side,rename)
    elif item.get("kind")=="stitches":
        out = place(fit,chain,{**item,"outline":None},side,rename)
        out.pop("outline")
    else:
        out = dict(item)
        for key in LENGTHS&set(item):
            out[key] = scaled(item[key],s)
    for key,v in item.items():
        if key in KEEP or key in LENGTHS or key in ("path","ring","frame","dot","around","host"):
            continue
        if key=="locks" and item.get("kind")=="strand":
            continue
        if key=="rows":
            out[key] = fit.rows(chain,v)
        elif key in ("lines","creases"):
            out[key] = [{**place(fit,chain,p,"front",rename),**({"depth":float(p["depth"])*s} if "depth" in p else {})} for p in v]
        elif key=="zones":
            out[key] = [{**z,**({"poly":fit.flat(chain,z["poly"],z.get("side","front")).tolist()} if "poly" in z else {}),
                         **({"y":fit.tall(chain,z["y"]).tolist()} if "y" in z else {})} for z in v]
        elif key=="drawn":
            out[key] = [dict(d,areas=moved_areas(fit,chain,d["areas"],d["side"])) for d in v]
        elif key=="braid":
            out[key] = place(fit,chain,v,"front",rename)
        elif key=="rose":
            out[key] = dict(v,center=fit.points(chain,v["center"])[0].tolist(),radius=float(v["radius"])*s)
        elif key in ("center","wrist"):
            out[key] = (fit.points(chain,v) if len(v)==3 else fit.flat(chain,v,side))[0].tolist()
        elif key=="cut":
            out[key] = fit.flat(chain,v).tolist()
        elif key=="opening":
            # The same rounding as the rows, whose first and last height it may not pass.
            out[key] = [[round(float(fit.tall(chain,y)),2),a] for y,a in v] if np.ndim(v) else v
        elif key=="hem":
            out[key] = [[a,d*s] for a,d in v] if np.ndim(v) else v*s
        elif key in ("flutes","folds","roll"):
            out[key] = {k:(fit.flat(chain,x,k).tolist() if k in ("front","back","left","right") and x else
                           scaled(x,s) if k in ("depth","hem","radius") else x) for k,x in v.items()}
        elif key=="dome":
            out[key] = {k:scaled(x,s) if np.isscalar(x) else x for k,x in v.items()}
        elif key=="trim":
            out[key] = [{**t,**({"width":float(t["width"])*s} if "width" in t else {})} for t in v]
        elif key=="rotate":
            out[key] = dict(v,pivot=fit.points(chain,v["pivot"])[0].tolist())
        else:
            raise ValueError(f"{name}: {key} cannot be moved to another body")
    return {**out,**pictures}


def moved_areas(fit, chain, areas, side):
    """All areas of one side at once, since a drawing has thousands of corners."""
    lines = [unpack(line) for _,line in areas]
    if not lines:
        return areas
    moved = np.split(fit.flat(chain,np.concatenate(lines),side),np.cumsum([len(p) for p in lines])[:-1])
    return [[tone,pack(p)] for (tone,_),p in zip(areas,moved)]


def picture(old, new, image, src, dst, back, heights):
    """The picture of a part's pattern, moved like the part. Pictures are read at the x and y of the design.

    old, new: the part on both bodies. image: RGBA of the old one. src, dst: x of both figures' middle. back: read from behind.
    heights: [old, new] heights, for a part made of rows."""
    image = np.asarray(image,float)
    ink = np.dstack([image[...,:3]*image[...,3:]/255,image[...,3]])
    turn = lambda x,c: 2*c-x if back else x
    if "rows" in new:
        a,b = (np.asarray(p["rows"],float) for p in (old,new))
        # A hem may hang below the last row.
        lo,hi = np.array([b[:,1].min(),b[:,0].min()]),np.array([b[:,2].max(),b[:,0].max()+np.ptp(b[:,0])/2])
    else:
        lines = [(curve({**old,**p}),curve({**new,**q})) for p,q in zip(old.get("locks",[old]),new.get("locks",[new]))]
        reach = max(n[1].max() for _,n in lines)
        every = np.concatenate([n[0] for _,n in lines])
        lo,hi = every.min(0)-reach,every.max(0)+reach
    left,right = sorted((turn(lo[0],dst),turn(hi[0],dst)))
    w,h = int(np.ceil(right))+2,int(np.ceil(hi[1]))+2
    out = np.zeros((h,w,4))
    x0,y0 = max(int(left)-1,0),max(int(lo[1])-1,0)
    # Four samples per pixel, so that a pattern drawn larger does not break up.
    for dx,dy in ((-.25,-.25),(.25,-.25),(-.25,.25),(.25,.25)):
        u,y = np.meshgrid(np.arange(x0,w)+dx,np.arange(y0,h)+dy)
        x = turn(u,dst).ravel(); y = y.ravel()
        if "rows" in new:
            tall = np.interp(y,heights[1],heights[0])
            at = np.clip(tall,a[0,0],a[-1,0])
            ol,oright = PchipInterpolator(a[:,0],a[:,1:3])(at).T
            nl,nright = PchipInterpolator(b[:,0],b[:,1:3])(np.clip(y,b[0,0],b[-1,0])).T
            px,py = ol+(x-nl)/np.maximum(nright-nl,1e-6)*(oright-ol),tall
            use = np.ones(len(x),bool)
        else:
            best = np.full(len(x),np.inf); px,py = np.zeros((2,len(x)))
            for (c,cw,ct),(d,dw,dt) in lines:
                far,i = cKDTree(d).query(np.c_[x,y])
                near = far/np.maximum(dw[i],1e-6)
                hit = near<best
                i = i[hit]; o = np.c_[x,y][hit]-d[i]
                along,across = (o*dt[i]).sum(1),o[:,1]*dt[i,0]-o[:,0]*dt[i,1]
                k = cw[i]/np.maximum(dw[i],1e-6)
                q = c[i]+(k*along)[:,None]*ct[i]+(k*across)[:,None]*np.c_[-ct[i,1],ct[i,0]]
                px[hit],py[hit],best[hit] = q[:,0],q[:,1],near[hit]
            use = best<2
        got = np.stack([map_coordinates(ink[...,k],[py,turn(px,src)],order=1,mode="constant") for k in range(4)],1)*use[:,None]
        out[y0:,x0:] += got.reshape(h-y0,w-x0,4)/4
    a = out[...,3:]
    return np.dstack([np.where(a>0,out[...,:3]*255/np.maximum(a,1e-6),0),a]).round().clip(0,255).astype(np.uint8)


def curve(lock):
    """Center line, half width and direction of a lock in the drawing."""
    p = np.asarray(lock["path"],float)
    s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    u = np.linspace(0,1,120)
    c = (PchipInterpolator(s/s[-1],p[:,:2])(u) if len(p)>2 else p[0,:2]+(p[1]-p[0])[:2]*u[:,None])
    v = np.asarray(lock["width"],float)
    w = np.full(len(u),float(v)) if v.ndim==0 else np.interp(u,s/s[-1] if len(v)==len(p) else np.linspace(0,1,len(v)),v)
    if "outline" in lock:
        w = np.full(len(u),w.max())
    t = np.gradient(c,axis=0)
    return c,w/2,t/np.maximum(np.linalg.norm(t,axis=1),1e-9)[:,None]


def item(fit, garment):
    """A whole item. Names of body parts become the names of the other body's parts on the same bone."""
    rename = {a:fit.dst.names[b][0] for b,names in fit.src.names.items() if b in fit.dst.names for a in names}
    out = copy.deepcopy(garment)
    out["parts"] = []
    for p in garment["parts"]:
        try:
            out["parts"].append(part(fit,p,rename))
        except ValueError as e:
            raise ValueError(f"{garment['id']}: {p['id']}: {e}") from e
    return out
