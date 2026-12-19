"""Profile sections use image right, image down and depth toward the viewer."""
import numpy as np
from scipy.interpolate import PchipInterpolator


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
