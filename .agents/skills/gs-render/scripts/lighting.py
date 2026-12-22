"""View-dependent highlights for isotropic splats, in model space."""
import re
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

# specular strength, roughness, edge reflection, opacity multiplier
PRESETS = dict(matte=(0,1,0,1), cloth=(.035,.72,.025,1),
               leather=(.18,.47,.075,1), metal=(.85,.29,.32,1),
               eye=(.77,.22,.12,1), glass=(.52,.24,.53,.72),
               water=(.38,.31,.62,.78))
# The last known word is the object itself: water_bottle_bag is a bag.
HINTS = dict(metal="metal gold brass watch buckle armor chain sword earring",
             eye="eye iris pupil", glass="glass vial gem crystal",
             water="drop water tentacle jelly", leather="bag belt boot leather",
             matte="skin face lip mouth neck",
             cloth="patch mask tie cloth hat hood hair scarf ribbon coat dress")


def material(name, value):
    kinds = {w:k for k,words in HINTS.items() for w in words.split()}
    found = [w.lower() for w in re.findall("[A-Z]+(?![a-z])|[A-Z]?[a-z]+",name)]
    guess = next((kinds[w] for word in reversed(found)
                  for w in (word,word.removesuffix("s")) if w in kinds), "cloth")
    options = {"preset":value} if isinstance(value,str) else value
    keys = ["specular","roughness","fresnel","opacity"]
    if not isinstance(options,dict) or set(options)-set(keys+["preset"]):
        raise ValueError(f"Invalid material for {name}")
    preset = options.get("preset",guess)
    if preset not in PRESETS:
        raise ValueError(f"Unknown material {preset}")
    params = np.array([options.get(k,v) for k,v in zip(keys,PRESETS[preset])],float)
    if not ((params>=0)&(params<=1)).all():
        raise ValueError(f"Material values outside 0..1 for {name}")
    return params


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)


class Surface:
    """Keep neighbors on one part. Refit tangent planes after deformation."""
    def __init__(self, points):
        rng = np.random.default_rng(42)
        self.ids = rng.choice(len(points),min(len(points),max(128,len(points)//12)),replace=False)
        seeds = points[self.ids]
        self.near = cKDTree(points).query(seeds,k=min(32,len(points)))[1]
        dist,self.blend = cKDTree(seeds).query(points,k=4)
        weights = 1/(dist+1e-7)
        self.weights = (weights/weights.sum(1,keepdims=True)).astype('f')
        self.cached = None

    def normals(self, points, moving):
        if not moving and self.cached is not None:
            return self.cached
        d = points[self.near]
        d -= d.mean(1,keepdims=True)
        n = np.linalg.eigh(d.transpose(0,2,1)@d)[1][:,:,0]
        # PCA signs are arbitrary. Align locally before averaging.
        nb = n[self.blend]
        sign = np.where((nb*nb[:,:1]).sum(2)<0,-1.,1.).astype('f')
        result = unit(np.einsum("ijk,ij->ik",nb,self.weights*sign))
        if not moving:
            self.cached = result
        return result


class Lighting:
    def __init__(self, xyz, parts, config, env=None):
        if set(config)-{"light","intensity","parts","default"}:
            raise ValueError("Unknown lighting option")
        self.light = np.asarray(config.get("light",[-.55,-.8,.75]),'f')
        self.power = float(config.get("intensity",1))
        if (self.light.shape!=(3,) or not np.isfinite(self.light).all()
                or np.linalg.norm(self.light)<1e-6 or not 0<=self.power<=10):
            raise ValueError("Invalid light")
        self.light = unit(self.light)
        self.env = None
        if env:
            with Image.open(env) as im:
                self.env = np.asarray(im.convert("RGB"),'f')/255
        parts = parts or {"model":dict(start=0,stop=len(xyz))}
        overrides = config.get("parts",{})
        if set(overrides)-set(parts):
            raise ValueError(f"Unknown parts: {set(overrides)-set(parts)}")
        self.groups = []
        for name,p in parts.items():
            sl = slice(p["start"],p["stop"])
            params = material(name,overrides.get(name,p.get("material",config.get("default",{}))))
            surface = Surface(xyz[sl]) if len(xyz[sl])>=4 and (params[0] or params[2]) else None
            self.groups.append((sl,params,surface))

    def shade(self, xyz, color, opacity, view, moving):
        rgb, alpha = color.copy(),opacity.copy()
        half = unit(self.light+view)
        for sl,(strength,rough,edge,trans),surface in self.groups:
            alpha[sl] *= trans
            if surface is None:
                continue
            n = surface.normals(xyz[sl],moving)
            nv = (n*view).sum(1)
            n[nv<0] *= -1
            nv = abs(nv).clip(0,1)
            nl = (n*self.light).sum(1).clip(0,1)
            spec = strength*nl*(n*half).sum(1).clip(0,1)**(2/max(.01,rough**2))
            rim = edge*(1-nv)**4
            reflected = 2*nv[:,None]*n-view
            if self.env is None:
                sky = np.array([.72,.86,1.],'f')*(.72+.28*reflected[:,2:3])
            else:
                h,w = self.env.shape[:2]
                x = ((np.arctan2(reflected[:,0],-reflected[:,1])/(2*np.pi)+.5)*w).astype(int)%w
                y = (np.arccos(reflected[:,2].clip(-1,1))/np.pi*(h-1)).astype(int)
                sky = self.env[y,x]
                rim += .38*strength*(1-rough)
            base = rgb[sl]
            mix = (self.power*rim[:,None]).clip(0,1)
            base += mix*(255*sky-base)
            base += (255-base*.72)*(self.power*spec[:,None])
        return rgb.clip(0,255),alpha
