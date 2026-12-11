"""Stage 4 option: rebuild the nose as an anime-style wedge (robe-01, user OK 2026-12-10).
Use when the generated nose looks unnatural in profile (ball tip, flat bridge). Front is -Y, Z-up, height 1.
 base   = face without nose: per x column, linear in z between a row above the root and a row below the tip
 target = base - h(x,z): bridge from root (h=0) to a sharp tip (HTIP), then a short underside back to base (DU)
          cross-section: ridge, half width W0 at root -> W1 at tip
 old points sticking out of base (>CUTB) and in front of the target are removed; new thin splats are laid on the
 target surface (2 layers), colour = nearest old front-surface colour, underside darkened by UDARK.
The nose is found automatically inside --win (x0 x1 z0 z1). Default window fits robe-01 (head cut 0.865).
  python anime_nose.py head.ply out.ply [--htip 0.0085 --du 0.003 ...]"""
import sys, json, argparse, numpy as np
from pathlib import Path
from scipy.ndimage import generic_filter, gaussian_filter
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ply_io import read_ply, write_ply
def depthmap(d,win,cell=0.0012):
    x0,x1,z0,z1=win; op=1/(1+np.exp(-d["opacity"]))
    k=(d["z"]>z0)&(d["z"]<z1)&(op>0.3)&(d["x"]>x0)&(d["x"]<x1)
    x,y,z=d["x"][k],d["y"][k],d["z"][k]
    nx=int(round((x1-x0)/cell)); nz=int(round((z1-z0)/cell))
    ix=((x-x0)/cell).astype(int); iz=((z1-z)/cell).astype(int)
    D=np.full((nz,nx),np.nan)
    ok=(ix>=0)&(ix<nx)&(iz>=0)&(iz<nz); ix,iz,y=ix[ok],iz[ok],y[ok]
    o=np.argsort(-y); D[iz[o],ix[o]]=y[o]
    D=generic_filter(D,np.nanmin,size=3,mode="nearest"); D=generic_filter(D,np.nanmedian,size=5,mode="nearest")
    return D,cell
def relief(D,s=7):
    m=np.isfinite(D); f=np.where(m,D,0)
    sm=gaussian_filter(f,s)/np.maximum(gaussian_filter(m.astype(float),s),1e-6)
    return sm-D, m
ap=argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('out')
ap.add_argument('--htip',type=float,default=0.0085); ap.add_argument('--w0',type=float,default=0.0022)
ap.add_argument('--w1',type=float,default=0.0040); ap.add_argument('--du',type=float,default=0.0030)
ap.add_argument('--pw',type=float,default=1.3,help='bridge curve exponent (1=straight, >1 slightly concave)')
ap.add_argument('--tip-dz',type=float,default=0.0,help='move the tip down(+)/up(-) from the measured tip')
ap.add_argument('--udark',type=float,default=0.85); ap.add_argument('--cutb',type=float,default=0.0012)
ap.add_argument('--sp',type=float,default=0.00045); ap.add_argument('--st',type=float,default=0.0005)
ap.add_argument('--sn',type=float,default=0.00015)
ap.add_argument('--win',type=float,nargs=4,default=[-0.05,0.05,0.88,0.96],help='x0 x1 z0 z1 of the face area')
A=ap.parse_args()
d,_=read_ply(A.src); X0,X1,Z0,Z1=A.win; D,c=depthmap(d,A.win); R,m=relief(D)
nz,nx=D.shape; zs=Z1-np.arange(nz)*c; xs=X0+np.arange(nx)*c
sub=np.where(np.isfinite(R),R,-1); sub[:,:int(nx*.3)]=-1; sub[:,int(nx*.7):]=-1
iz,ix=np.unravel_index(np.argmax(sub),sub.shape); xc,zt0=xs[ix],zs[iz]
j=iz
while j>0 and R[j,ix]>0.002: j-=1
zr=zs[j]; zt=zt0-A.tip_dz
zA=zr+0.003; zB=zt0-0.008                      # rows used for the base (above root / below old nose)
jA=int(round((Z1-zA)/c)); jB=int(round((Z1-zB)/c))
def colfill(row):
    ok=np.isfinite(row); return np.interp(xs,xs[ok],row[ok])
yA=colfill(np.nanmean(D[jA-1:jA+2],0)); yB=colfill(np.nanmean(D[jB-1:jB+2],0))
def base(x,z):
    a=np.interp(x,xs,yA); b=np.interp(x,xs,yB); t=(zA-z)/(zA-zB); return a+(b-a)*t
def ss(t): t=np.clip(t,0,1); return t*t*(3-2*t)
def hgt(x,z):
    t=(zr-z)/(zr-zt); s=(zt-z)/A.du
    hm=np.where(t<=1, A.htip*np.clip(t,0,1)**A.pw, A.htip*np.clip(1-s,0,1))
    w=np.where(t<=1, A.w0+(A.w1-A.w0)*np.clip(t,0,1), A.w1)
    return hm*ss(1-np.abs(x-xc)/w)
def target(x,z): return base(x,z)-hgt(x,z)
print(f'xc {xc:+.4f} root z {zr:.4f} tip z {zt:.4f} (measured {zt0:.4f}); base y at tip {base(xc,zt):+.4f} -> tip y {target(xc,zt):+.4f}')
# --- remove old nose material in front of the new surface
x,y,z=d["x"],d["y"],d["z"]
win=(np.abs(x-xc)<A.w1*1.5+0.004)&(z<zr+0.001)&(z>zt-A.du-0.004)
bs=base(x,z); tg=target(x,z)
rem=win&(y<bs-A.cutb)&(y<tg-0.0003)
# --- new splats on the target surface (area-weighted sampling)
g=0.0001; gx_=np.arange(xc-A.w1-0.0005,xc+A.w1+0.0005,g); gz_=np.arange(zt-A.du-0.0003,zr+0.0003,g)
GX,GZ=np.meshgrid(gx_,gz_); GX,GZ=GX.ravel(),GZ.ravel()
hh=hgt(GX,GZ); keep=hh>0.0002; GX,GZ=GX[keep],GZ[keep]
e=2e-5
dyx=(target(GX+e,GZ)-target(GX-e,GZ))/(2*e); dyz=(target(GX,GZ+e)-target(GX,GZ-e))/(2*e)
area=np.sqrt(1+dyx**2+dyz**2)
rng=np.random.default_rng(0); acc=rng.random(len(GX))<area*g*g/A.sp**2
GX,GZ,dyx,dyz=GX[acc],GZ[acc],dyx[acc],dyz[acc]
GY=target(GX,GZ)
n=np.stack([-dyx,np.ones_like(dyx),-dyz],1); n/=np.linalg.norm(n,axis=1,keepdims=True)   # points +y (into head)
# frame: n, t1 = normalize(x_axis - (x.n)n), t2 = n x t1
t1=np.stack([np.ones_like(GX),0*GX,0*GX],1); t1-= (t1*n).sum(1,keepdims=True)*n; t1/=np.linalg.norm(t1,axis=1,keepdims=True)
t2=np.cross(n,t1); Rm=np.stack([t1,t2,n],2)          # columns
def mat2q(V):
    tr=V[:,0,0]+V[:,1,1]+V[:,2,2]
    q=np.stack([np.sqrt(np.clip(1+tr,1e-12,None))/2,
      np.copysign(np.sqrt(np.clip(1+V[:,0,0]-V[:,1,1]-V[:,2,2],0,None))/2,V[:,2,1]-V[:,1,2]),
      np.copysign(np.sqrt(np.clip(1-V[:,0,0]+V[:,1,1]-V[:,2,2],0,None))/2,V[:,0,2]-V[:,2,0]),
      np.copysign(np.sqrt(np.clip(1-V[:,0,0]-V[:,1,1]+V[:,2,2],0,None))/2,V[:,1,0]-V[:,0,1])],-1)
    return q/np.linalg.norm(q,axis=1,keepdims=True)
q=mat2q(Rm)
# colour: nearest old front-surface point (front = within 0.0015 of the old depth map) in (x,z)
op=1/(1+np.exp(-d["opacity"]))
jx=np.clip(((x-X0)/c).astype(int),0,nx-1); jz=np.clip(((Z1-z)/c).astype(int),0,nz-1)
fr=D[jz,jx]; front=(np.abs(x-xc)<0.02)&(z>zt-0.02)&(z<zr+0.01)&(op>0.5)&np.isfinite(fr)&(y<fr+0.0015)
tree=cKDTree(np.stack([x[front],z[front]],1)); _,nn=tree.query(np.stack([GX,GZ],1),k=6)
fdc=np.stack([d[f"f_dc_{i}"] for i in range(3)],1)[front]
col=0.5+0.28209479*np.median(fdc[nn],1)
under=np.clip(n[:,2],0,1)                            # surface facing down has inward normal pointing up (+z)
col=col*(1-(1-A.udark)*under[:,None])
newfdc=(col-0.5)/0.28209479
def mk(offset):
    o=np.zeros(len(GX),dtype=d.dtype)
    P=np.stack([GX,GY,GZ],1)+n*offset
    o["x"],o["y"],o["z"]=P.T
    for i in range(3): o[f"f_dc_{i}"]=newfdc[:,i]
    o["opacity"]=np.log(0.99/0.01)
    o["scale_0"]=np.log(A.st); o["scale_1"]=np.log(A.st); o["scale_2"]=np.log(A.sn)
    for i in range(4): o[f"rot_{i}"]=q[:,i]
    return o
new=np.concatenate([d[~rem],mk(0.0001),mk(0.0007)])
write_ply(A.out,new)
info=dict(src=A.src,args=vars(A),xc=float(xc),root_z=float(zr),tip_z=float(zt),tip_y=float(target(xc,zt)),
          base_y_tip=float(base(xc,zt)),removed=int(rem.sum()),added=int(2*len(GX)),points=int(len(new)))
json.dump(info,open(Path(A.out).with_suffix('.json'),'w'),indent=1); print(info)
