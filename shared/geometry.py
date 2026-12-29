"""Profile sections use image right, image down and depth toward the viewer."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq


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
        self.face_info=None
        self.face=self.check_face(part)

    def check_face(self,part):
        """Shape a face from the far cheek and jaw line of a three-quarter drawing.

        angle: degrees the head is turned in that drawing.
        outline: [y, reach], how far the far side of the face extends from the turning axis at x center, depth 0.
        turn: [y, depth] of the line where the face is widest, read along the front of the ear and down the jaw.
        quarter: landmarks of such a drawing, which replace angle and outline (see quarter_view.py).
        Front and side outlines stay as measured. Only the roundness between them follows the drawing.
        """
        f=part.get('face')
        if f is None or f is False:
            return None
        if isinstance(f,dict) and 'quarter' in f:
            from .quarter_view import face_entry
            if set(f)!={'quarter','turn'}:
                raise ValueError('face: quarter and turn, or angle, outline and turn: '+part['id'])
            f,self.face_info=face_entry(part,f['quarter'],f['turn'])
        if not isinstance(f,dict) or set(f)!={'angle','outline','turn'} or part.get('folds') or not 0<f['angle']<90:
            raise ValueError('face: angle between 0 and 90, outline [[y, reach]] and turn [[y, depth]], without folds: '+part['id'])
        outline,turn=(np.asarray(f[k],float) for k in ('outline','turn'))
        for v in (outline,turn):
            if v.ndim!=2 or v.shape[1]!=2 or len(v)<2 or not np.isfinite(v).all() or (np.diff(v[:,0])<=0).any() or v[0,0]<self.lo or v[-1,0]>self.hi:
                raise ValueError('face: outline and turn need at least two entries within the rows, from top to bottom: '+part['id'])
        line=PchipInterpolator(turn[:,0],turn[:,1])
        ys=np.linspace(turn[0,0],turn[-1,0],200)
        _,_,front,back=self.fn(ys).T
        off=(line(ys)>=front)|(line(ys)<=back)
        if off.any():
            raise ValueError(f"face turn must lie between the front and the back of the rows, but not at y={ys[off][0]:.0f}: "+part['id'])
        ends=self.fn(turn[[0,-1],0])
        share=(turn[[0,-1],1]-ends[:,3])/(ends[:,2]-ends[:,3])
        def depth(y):
            # Beyond the measured heights the head closes, so the line keeps its place between front and back.
            y=np.clip(np.asarray(y,float),self.lo,self.hi)
            _,_,front,back=self.fn(y).T
            out=back+(front-back)*np.where(y<turn[0,0],share[0],share[1])
            return np.where((y>=turn[0,0])&(y<=turn[-1,0]),line(np.clip(y,turn[0,0],turn[-1,0])),out)
        t=np.radians(f['angle'])
        powers=[]
        for y,reach in outline:
            _,r,front,_=self.fn(y)
            m=float(depth(y))
            u,v,g=r*np.cos(t),(front-m)*np.sin(t),reach-m*np.sin(t)
            # The reach of |x/a|^e+|z/b|^e=1 is (u^q+v^q)^(1/q) with q=e/(e-1): max(u,v) is a wedge, u+v a box.
            if not max(u,v)<g<u+v:
                raise ValueError(f"face outline y={y:g}: reach {reach:g} does not fit the front and side outlines, which allow {max(u,v)+m*np.sin(t):.1f} to {u+v+m*np.sin(t):.1f}. Measure it, the rows and turn again: "+part['id'])
            top=max(u,v)
            q=brentq(lambda q:top*((u/top)**q+(v/top)**q)**(1/q)-g,1,1e3)
            powers.append((q-1)/q)
        spread=PchipInterpolator(outline[:,0],powers)
        return depth,lambda y:spread(np.clip(y,outline[0,0],outline[-1,0]))

    def halves(self,y,r,f,b):
        """Depth of the widest line, depth of the front and back half, and the power of each."""
        if self.face is None:
            d=(f-b)/2
            return (f+b)/2,d,d,self.power,self.power
        depth,power=self.face
        m=depth(y)
        return m,f-m,m-b,2*power(y),self.power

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
        m,ahead,behind,p0,p1=self.halves(y,r,f,b)
        near=np.cos(t)>=0
        d,p=np.where(near,ahead,behind),np.where(near,p0,p1)
        pw=lambda v:np.sign(v)*abs(v)**p
        s,c=pw(np.sin(t)),pw(np.cos(t))
        if self.folds:
            w=self.wave(t,y)
            sink=np.minimum(self.folds['depth']*w,.6*np.minimum(r,d))
            r,d=r-sink,d-sink
            h=self.folds.get('hem',0)
            if h:
                y=y-h*w*np.clip(1-(self.hi-y)/(4*h),0,1)
        x=cx+r*s
        return np.stack([x,y,m+d*c+self.relief(x,y)*np.clip(c*3,0,1)],-1)

    def angle(self,x,y,z):
        """Angle of a point near the surface, for place()."""
        cx,r,f,b=self.fn(np.clip(y,self.lo,self.hi)).T
        m,ahead,behind,p0,p1=self.halves(y,r,f,b)
        near=z>=m
        un=lambda v:np.sign(v)*abs(v)**(1/np.where(near,p0,p1))
        return np.arctan2(un((x-cx)/np.maximum(r,1e-6)),un((z-m)/np.maximum(np.where(near,ahead,behind),1e-6)))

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
        m,ahead,_,p,_=self.halves(y,r,f,b)
        c=(1-u.clip(0,1)**(2/p))**(p/2)
        return m+ahead*c+self.relief(x,y)*np.minimum(1,c*3)

    def span(self,side,y):
        """Both ends of the section seen from one side: x for front and back, depth for left and right."""
        cx,r,f,b=self.fn(np.clip(y,self.lo,self.hi)).T
        return (cx-r,cx+r) if side in ('front','back') else (b,f)

    def reach(self,side,u,y):
        """How far the surface stands out toward one side. u is x for front and back, depth for left and right."""
        if side=='front':
            return self.front(u,y,strict=False)
        y=np.clip(y,self.lo,self.hi)
        cx,r,f,b=self.fn(y).T
        m,ahead,behind,p0,p1=self.halves(y,r,f,b)
        if side=='back':
            c=np.maximum(0,1-(abs(u-cx)/np.maximum(r,1e-6)).clip(0,1)**(2/p1))**(p1/2)
            return behind*c-m
        near=u>=m
        d,p=np.where(near,ahead,behind),np.where(near,p0,p1)
        s=np.maximum(0,1-(abs(u-m)/np.maximum(d,1e-6)).clip(0,1)**(2/p))**(p/2)
        return r*s+cx*(1 if side=='right' else -1)

    def rings(self,step,rng):
        ys=np.linspace(self.lo,self.hi,2049)
        a,b,c,d=self.fn(ys).T
        # Include center shifts and changing radii in sampling density.
        arc=np.cumsum(np.r_[0,np.hypot(np.diff(ys),np.maximum(abs(np.diff(a))+abs(np.diff(b)),np.maximum(abs(np.diff(c)),abs(np.diff(d)))))])
        rows=np.interp(np.arange(0,arc[-1],step),arc,ys)
        cx,r,f,b=self.fn(rows).T
        if self.face or self.power<1 and not self.folds:
            # Equal angles leave gaps in the middle of a flat side, so space the points by length along the ring.
            # Angles crowd at the four quarter turns, where the section moves fastest.
            u=np.linspace(0,1,181)[:-1]
            grid=np.r_[(np.arange(-2,2)[:,None]+u**3*(10-15*u+6*u*u)).ravel(),2]*np.pi/2
            ring=self.place(np.tile(grid,len(rows)),np.repeat(rows,len(grid))).reshape(len(rows),len(grid),3)
            t,y=[],[]
            face_points=[]
            for line,row in zip(ring,rows):
                along=np.r_[0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
                n=max(6,int(np.ceil(along[-1]/step)))
                targets=(np.arange(n)+rng.random())*along[-1]/n
                t.append(np.interp(targets,along,grid))
                if self.face:
                    # Inverting to angle and raising to a fractional power again
                    # skips the centre of flat faces. Sample the spatial arc directly.
                    face_points.append(np.column_stack([np.interp(targets,along,col) for col in line.T]))
                y.append(np.full(n,row))
            t,y=np.concatenate(t),np.concatenate(y)
            if self.face:
                return np.concatenate(face_points),np.cos(t)>0
            return self.place(t,y),np.cos(t)>0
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
