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
        self.folds=self.check_folds(part)

    @staticmethod
    def check_folds(part):
        """Vertical folds: ridges keep the measured outline and valleys sink inward."""
        f=part.get('folds')
        if f is None:
            return None
        if not isinstance(f,dict) or set(f)-{'count','depth','from','to','hem','vary','phase'} or not {'count','depth'}<=set(f):
            raise ValueError('folds: count, depth and optional from, to, hem, vary, phase: '+part['id'])
        if type(f['count'])!=int or not 3<=f['count']<=80 or min(f['depth'],f.get('hem',0))<0 or not 0<=f.get('vary',.3)<=1:
            raise ValueError('folds: count 3..80, depth and hem not negative, vary 0..1: '+part['id'])
        if f.get('hem') and ('bottom' in part.get('close',[]) or 'bottom' in part.get('dome',{})):
            raise ValueError('A wavy hem needs an open bottom: '+part['id'])
        return f

    def wave(self,t,y):
        """0 on ridges, 1 in valleys, faded in from the start height."""
        f=self.folds
        a=f.get('from',self.lo); b=f.get('to',self.hi)
        k=np.clip((y-a)/(b-a),0,1) if b>a else np.asarray(y>=a,float)
        v=f.get('vary',.3)
        turn=f['count']*t+np.radians(f.get('phase',0))+v*(1.7*np.sin(2*t+.6)+1.1*np.sin(3*t+2.1))
        return (.5-.5*np.cos(turn))*(k*k*(3-2*k) if b>a else k)

    def place(self,t,y):
        """Points on the surface. Angle 0 faces the viewer and pi/2 is image right."""
        t,y=np.broadcast_arrays(np.asarray(t,float),np.asarray(y,float))
        cx,r,f,b=self.fn(np.clip(y,self.lo,self.hi)).T
        pw=lambda v:np.sign(v)*abs(v)**self.power
        s,c=pw(np.sin(t)),pw(np.cos(t))
        d=(f-b)/2
        if self.folds:
            w=self.wave(t,y)
            sink=np.minimum(self.folds['depth']*w,.6*np.minimum(r,d))
            r,d=r-sink,d-sink
            h=self.folds.get('hem',0)
            if h:
                y=y-h*w*np.clip(1-(self.hi-y)/(4*h),0,1)
        x=cx+r*s
        return np.stack([x,y,(f+b)/2+d*c+self.relief(x,y)*np.clip(c*3,0,1)],-1)

    def angle(self,x,y,z):
        """Angle of a point near the surface, for place()."""
        cx,r,f,b=self.fn(np.clip(y,self.lo,self.hi)).T
        un=lambda v:np.sign(v)*abs(v)**(1/self.power)
        return np.arctan2(un((x-cx)/np.maximum(r,1e-6)),un((z-(f+b)/2)/np.maximum((f-b)/2,1e-6)))

    def outward(self,t,y):
        e=.01; g=.25
        a=self.place(t+e,y)-self.place(t-e,y)
        y1,y0=np.clip(y+g,self.lo,self.hi),np.clip(y-g,self.lo,self.hi)
        n=np.cross(a,self.place(t,y1)-self.place(t,y0))
        return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9)

    def relief(self,x,y):
        return sum(a*np.exp(-((x-cx)/rx)**2-((y-cy)/ry)**2) for cx,cy,rx,ry,a in self.bumps)

    def front(self,x,y,strict=True):
        v=self.fn(np.clip(y,self.lo,self.hi))
        cx,r,f,b=v.T
        u=np.abs(x-cx)/np.maximum(r,1e-6)
        if strict and ((u>1.001).any() or (y<self.lo).any() or (y>self.hi).any()):
            raise ValueError('Facial patch extends beyond its host surface')
        if self.folds:
            # Folds move x too. Iterate for the angle whose point lands on x.
            y=np.clip(y,self.lo,self.hi)
            t=np.arcsin(((x-cx)/np.maximum(r,1e-6)).clip(-1,1))
            for _ in range(12):
                sink=np.minimum(self.folds['depth']*self.wave(t,y),.6*np.minimum(r,(f-b)/2))
                w=((x-cx)/np.maximum(r-sink,1e-6)).clip(-1,1)
                t=np.arcsin(np.sign(w)*abs(w)**(1/self.power))
            return self.place(t,y)[...,2]
        c=(1-u.clip(0,1)**(2/self.power))**(self.power/2)
        return (f+b)/2+(f-b)/2*c+self.relief(x,y)*np.minimum(1,c*3)

    def rings(self,step,rng):
        ys=np.linspace(self.lo,self.hi,2049)
        a,b,c,d=self.fn(ys).T
        # Include center shifts and changing radii in sampling density.
        arc=np.cumsum(np.r_[0,np.hypot(np.diff(ys),np.maximum(abs(np.diff(a))+abs(np.diff(b)),np.maximum(abs(np.diff(c)),abs(np.diff(d)))))])
        rows=np.interp(np.arange(0,arc[-1],step),arc,ys)
        cx,r,f,b=self.fn(rows).T
        round_=2*np.pi*np.maximum(r,(f-b)/2)
        if self.folds:
            # Folded cloth is longer than its outline.
            round_=np.hypot(round_,2.4*self.folds['count']*self.folds['depth'])
        count=np.maximum(6,np.ceil(round_/step)).astype(int)
        t=np.concatenate([(np.arange(n)+rng.random())*2*np.pi/n for n in count])
        y=np.repeat(rows,count)
        if self.folds:
            q=self.place(t,y)
            return q,np.cos(t)>0
        cx,r,f,b=self.fn(y).T
        pw=lambda v:np.sign(v)*abs(v)**self.power
        x=cx+r*pw(np.sin(t))
        c=pw(np.cos(t))
        z=(f+b)/2+(f-b)/2*c+self.relief(x,y)*np.clip(c*3,0,1)
        return np.c_[x,y,z],c>0
