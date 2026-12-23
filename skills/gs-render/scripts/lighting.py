"""View-dependent highlights for isotropic splats, in model space."""
import re
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from shared.surfaces import reflections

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


def studio(d):
    """Brightness and tint around a metal object: sky, darker horizon, warm floor and soft lamps on every side.

    Lamps stand all around so a turntable never loses its highlights. The key lamp is front left, like the bake.
    """
    x,y,z = d.T
    up = np.interp(z,[-1,-.4,-.14,.05,.5,1],[.75,.72,.42,.8,1.12,1.25])
    turn = np.degrees(np.arctan2(x,-y))
    lamps = np.zeros(len(d))
    # azimuth from the front, width, strength
    for at,wide,power in ((-38,20,1.3),(62,13,.8),(150,20,1.1),(-125,13,.8)):
        off = (turn-at+180)%360-180
        lamps += power*np.exp(-(off/wide)**2)
    lamps *= np.exp(-((z-.3)/.42)**2)
    warm = np.clip(-z*2,0,1)[:,None]
    tint = (1-warm)*np.array([.97,1,1.05])+warm*np.array([1.05,1,.94])
    return ((up+lamps)[:,None]*tint).astype('f')


def turned(quaternion, v):
    """Rotate directions by the w, x, y, z rotation of each splat."""
    q = unit(quaternion)
    t = 2*np.cross(q[:,1:],v)
    return v+q[:,:1]*t+np.cross(q[:,1:],t)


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
    def __init__(self, data, parts, config, env=None):
        xyz = data[:,:3]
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
            # Metal needs brightness relative to the room, not to the exposure of the photo.
            rows = np.cos((np.arange(len(self.env))+.5)/len(self.env)*np.pi-np.pi/2)[:,None,None]
            self.level = float((self.env*rows).mean()/rows.mean())
        parts = parts or {"model":dict(start=0,stop=len(xyz))}
        overrides = config.get("parts",{})
        if set(overrides)-set(parts):
            raise ValueError(f"Unknown parts: {set(overrides)-set(parts)}")
        self.groups = []
        for name,p in parts.items():
            sl = slice(p["start"],p["stop"])
            params = material(name,overrides.get(name,p.get("material",config.get("default",{}))))
            shiny = len(xyz[sl])>=4 and (params[0] or params[2])
            stored = data[sl,3:6].astype('f')
            known = np.linalg.norm(stored,axis=1)>.5
            surface = Surface(xyz[sl]) if shiny and not known.any() else None
            metal = None
            if shiny and known.any() and "baked_polish" in p:
                # Take the painted reflections back out, or light would be counted twice.
                n = stored*known[:,None]
                gain = np.where(known,reflections(np.c_[n[:,0],-n[:,2],-n[:,1]],float(p["baked_polish"])),1)
                metal = gain[:,None].astype('f'),float(p["baked_polish"])
            # Keep directions relative to the resting splat, so a pose only has to apply its own rotation.
            stored = turned(data[sl,13:17]*np.array([1,-1,-1,-1]),stored).astype('f')
            self.groups.append((sl,params,surface,stored if shiny and known.any() else None,known,metal))

    def around(self, d):
        h,w = self.env.shape[:2]
        x = ((np.arctan2(d[:,0],-d[:,1])/(2*np.pi)+.5)*w).astype(int)%w
        y = (np.arccos(d[:,2].clip(-1,1))/np.pi*(h-1)).astype(int)
        return self.env[y,x]

    def shade(self, xyz, color, opacity, view, moving, rotation):
        rgb, alpha = color.copy(),opacity.copy()
        half = unit(self.light+view)
        for sl,(strength,rough,edge,trans),surface,stored,known,metal in self.groups:
            alpha[sl] *= trans
            if surface is None and stored is None:
                continue
            if stored is None:
                n = surface.normals(xyz[sl],moving).copy()
                nv = (n*view).sum(1)
                n[nv<0] *= -1
                nv = abs(nv).clip(0,1)
            else:
                n = turned(rotation[sl],stored)
                nv = (n*view).sum(1).clip(0,1)
            nl = (n*self.light).sum(1).clip(0,1)
            spec = strength*nl*(n*half).sum(1).clip(0,1)**(2/max(.01,rough**2))
            rim = edge*(1-nv)**4
            reflected = 2*nv[:,None]*n-view
            if metal is not None:
                gain,polish = metal
                plain = rgb[sl]/gain
                room = studio(reflected) if self.env is None else .8*self.around(reflected)/max(self.level,1e-3)
                shape = .85+.35*(n*self.light).sum(1)[:,None]
                lit = plain*((1-polish)*shape+polish*room)
                # Grazing metal mirrors the room in its own color, a little paler.
                lit += (self.power*rim*polish)[:,None].clip(0,1)*(255*room.clip(0,1)-lit)*.5
                lit += (255-lit.clip(0,255))*(self.power*spec*.6)[:,None].clip(0,1)
                rgb[sl] = np.where(known[:,None],lit,rgb[sl])
                continue
            if stored is not None:
                rim,spec = rim*known,spec*known
            if self.env is None:
                sky = np.array([.72,.86,1.],'f')*(.72+.28*reflected[:,2:3])
            else:
                sky = self.around(reflected)
                rim += .38*strength*(1-rough)
            base = rgb[sl]
            mix = (self.power*rim[:,None]).clip(0,1)
            base += mix*(255*sky-base)
            base += (255-base*.72)*(self.power*spec[:,None])
        return rgb.clip(0,255),alpha
