"""Measurement space = image right, image down, depth towards viewer."""
from pathlib import Path
import hashlib
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

# Locate the bundled package, canonical checkout, or repository agent mirror.
_skill = Path(__file__).resolve().parents[1]
for _root in (_skill, _skill.parent.parent, _skill.parent.parent.parent):
    if (_root / "shared" / "geometry.py").is_file():
        sys.path.insert(0, str(_root))
        break
else:
    raise ImportError("Missing shared geometry. Install this skill with install_skills.py --target codex --only gs-mascot-modeling.")

from shared.geometry import Profile
from shared.surfaces import finish
from shared.texture_sampling import rgb, sample

def oval(p,step):
    r=np.asarray(p['radii'],float)
    if (r<=0).any(): raise ValueError(p['id'])
    n=max(32,int(4*np.pi*np.mean(r*np.roll(r,1))*1.35/step**2))
    i=np.arange(n)
    t=i*2.3999632297
    u=2*(i+.5)/n-1
    v=np.sqrt(1-u*u)*(1+p.get('taper',0)*u)
    pts=np.c_[np.cos(t)*v,u,np.sin(t)*v]*r
    rot=Rotation.from_euler('xyz',p.get('rotate',[0,0,0]),degrees=True)
    q=rot.apply(pts)
    return q+p['center'],q[:,2]>0

def paint(p,q,front,image,rng):
    x,y,z=q.T
    colors=np.tile(rgb(p['color']),(len(q),1))
    for layer in p.get('paint',[]):
        if 'polygon' in layer:
            poly=np.asarray(layer['polygon'])
            start=np.floor(poly.min(0)).astype(int)
            size=np.ceil(poly.max(0)-start).astype(int)+1
            mask=Image.new('L',tuple(size))
            ImageDraw.Draw(mask).polygon([tuple(pair) for pair in (poly-start)],fill=1)
            ix,iy=np.rint(q[:,:2]-start).astype(int).T
            valid=(ix>=0)&(ix<size[0])&(iy>=0)&(iy<size[1])
            sel=np.zeros(len(x),bool)
            sel[valid]=np.asarray(mask)[iy[valid],ix[valid]]
        else:
            cx,cy,rx,ry=layer['ellipse']
            sel=((x-cx)/rx)**2+((y-cy)/ry)**2<=1
        sel &= front
        colors[sel]=rgb(layer['color']) if 'color' in layer else sample(image,x[sel],y[sel])
    if p.get('grain'):
        colors+=rng.normal(0,p['grain'],(len(q),1))
    return colors.clip(0,255)

def build_parts(cfg,image,load=None):
    step=cfg['step']
    hosts={}
    records=[]
    def add(p,q,color,size,owner=None,hidden=False):
        if len(q)==0 or size<=0 or not np.isfinite(q).all(): raise ValueError(p['id'])
        records.append(dict(id=p['id'],bone=p.get('bone',cfg['bones'][0]['name']),q=q,color=np.broadcast_to(color,q.shape),size=size,hidden=hidden,host=owner))
    for p in cfg['parts']:
        pid=p['id']
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256((str(cfg.get('seed',0))+pid).encode()).digest()[:8],'little'))
        st=p.get('step',step)
        if 'sections' in p:
            hosts[pid]=Profile(p)
            q,side=hosts[pid].rings(st,rng)
        else:
            q,side=oval(p,st)
        color=paint(p,q,side,image,rng)
        gain=finish(cfg,p,q,st,hosts.get(pid),colors=color,load=load)
        if gain is not None:
            color=(color*gain.reshape(len(q),-1)).clip(0,255)
        add(p,q,color,p.get('sigma',.8*st))
    for raw in cfg.get('features',[]):
        host=hosts[raw['host']]
        p=dict(raw)
        p.setdefault('bone',next(r['bone'] for r in records if r['id']==p['host']))
        off=p.get('offset',1.8*step)
        st=p.get('step',step*.34)
        if 'path' in p:
            path=np.asarray(p['path'])
            dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
            x,y=PchipInterpolator(dist,path,axis=0)(np.linspace(0,dist[-1],max(2,int(dist[-1]/st)))).T
        else:
            cx,cy,rx,ry=p['ellipse']
            y,x=np.mgrid[-ry:ry:st,-rx:rx:st]
            valid=(x/rx)**2+(y/ry)**2<=1
            x,y=x[valid]+cx,y[valid]+cy
        q=np.c_[x,y,host.front(x,y)+off]
        add(p,q,rgb(p['color']) if 'color' in p else sample(image,x,y),p.get('sigma',st*.92),host)
        if 'close' in p:
            cx,cy,rx,ry=p['ellipse']
            close=p['close']
            x=np.arange(-rx,rx,st)
            y=cy+close.get('shift',0)+close.get('arc',0)*(x/rx)**2
            x+=cx
            line=dict(p,id=p['id']+'_line')
            add(line,np.c_[x,y,host.front(x,y)+off],rgb(close.get('color','#321f31')),close.get('sigma',step*.65),host,True)
    return records
