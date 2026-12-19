"""Measurement space = image right, image down, depth towards viewer."""
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from scipy.ndimage import map_coordinates

def rgb(s):
    return np.array(list(bytes.fromhex(s.lstrip('#'))),float)

def sample(image,x,y):
    if image is None:
        raise ValueError('Texture requested without a front image')
    return np.stack([map_coordinates(ch,[y,x],order=1,mode='nearest') for ch in image.transpose(2,0,1)],1)

class Profile:
    def __init__(self,part):
        rows = np.asarray(part['sections'],float)
        if len(rows)<3 or rows.shape[1]!=5 or (rows[:,2]<0).any() or (rows[:,3]<rows[:,4]).any():
            raise ValueError('Bad sections: '+part['id'])
        self.lo,self.hi=rows[0,0],rows[-1,0]
        self.fn=PchipInterpolator(rows[:,0],rows[:,1:],axis=0,extrapolate=False)
        self.bumps=part.get('relief',[])
        self.power=2/part.get('exponent',2)

    def relief(self,x,y):
        return sum(a*np.exp(-((x-cx)/rx)**2-((y-cy)/ry)**2) for cx,cy,rx,ry,a in self.bumps)

    def front(self,x,y,strict=True):
        v=self.fn(np.clip(y,self.lo,self.hi))
        cx,r,f,b=v.T
        u=np.abs(x-cx)/np.maximum(r,1e-6)
        if strict and ((u>1.001).any() or (y<self.lo).any() or (y>self.hi).any()):
            raise ValueError('Facial patch extends beyond its host surface')
        c=(1-u.clip(0,1)**(2/self.power))**(self.power/2)
        return (f+b)/2+(f-b)/2*c+self.relief(x,y)*np.minimum(1,c*3)

    def rings(self,step,rng):
        ys=np.linspace(self.lo,self.hi,2049)
        a,b,c,d=self.fn(ys).T
        # Include center shifts and changing radii in sampling density.
        arc=np.cumsum(np.r_[0,np.hypot(np.diff(ys),np.maximum(abs(np.diff(a))+abs(np.diff(b)),np.maximum(abs(np.diff(c)),abs(np.diff(d)))))])
        rows=np.interp(np.arange(0,arc[-1],step),arc,ys)
        cx,r,f,b=self.fn(rows).T
        count=np.maximum(6,np.ceil(2*np.pi*np.maximum(r,(f-b)/2)/step)).astype(int)
        t=np.concatenate([(np.arange(n)+rng.random())*2*np.pi/n for n in count])
        y=np.repeat(rows,count)
        cx,r,f,b=self.fn(y).T
        pw=lambda v:np.sign(v)*abs(v)**self.power
        x=cx+r*pw(np.sin(t))
        c=pw(np.cos(t))
        z=(f+b)/2+(f-b)/2*c+self.relief(x,y)*np.clip(c*3,0,1)
        return np.c_[x,y,z],c>0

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

def build_parts(cfg,image):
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
        add(p,q,paint(p,q,side,image,rng),p.get('sigma',.8*st))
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
