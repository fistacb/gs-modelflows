"""Checks of surface.py on shapes that are made up here."""
import time
import unittest
import numpy as np
from scipy.spatial import cKDTree

import form
import mesh
import shape
import surface


def box(rows, columns): return np.meshgrid(np.arange(rows)+.5,np.arange(columns)+.5,indexing="ij")


def tube(radius=20., inner=0., keep=np.inf, rows=41, count=180):
    """A sheet around a level axis."""
    full = lambda k: np.broadcast_to(np.asarray(k,float),(rows,count)); return shape.sheet(np.arange(rows)+10.,np.full(rows,3.),np.full(rows,-2.),full(radius),inner,keep)


def round_sheet(R=20.):
    """A ball as a sheet that is full as far as its axis."""
    rows = int(2*R)+1; ys = np.arange(rows)-R; return dict(tube(np.sqrt(np.maximum(R*R-ys*ys,0))[:,None],rows=rows,count=360),ys=ys,cx=0*ys,cz=0*ys)


def patch(deep=4.):
    """A piece of a sheet that gets thinner toward the line at which it ends, all around."""
    i,j = np.meshgrid(np.arange(61),np.arange(360),indexing="ij"); keep = 22-np.hypot(i-30,(j-180)*.5); thick = 2*deep*np.sqrt(1-(1-np.clip(keep/deep,0,1))**2); return tube(40.,40-thick,keep,61,360)


def disc(R=20., view="front", turn=np.eye(3), move=(0,0,0)):
    y,x = box(60,70); d = R-np.hypot(y-30,x-35); return dict(kind="field",view=view,edge=d,mid=np.full(d.shape,5.),half=np.sqrt(np.maximum(R*R-(R-np.maximum(d,0))**2,0))/2,origin=30.,facing=-1,turn=np.asarray(turn,float),move=np.asarray(move,float))


def brim():
    """A plate with a bulge at its sides and a place where it is lifted."""
    h = np.linspace(-np.pi,np.pi,241)[:-1]; way = np.stack([np.cos(h),0*h,np.sin(h)],1); ts = np.linspace(0,1,41); root = 30*way; rim = 62*way+[0,10,0]; rise = mesh.unit(np.cross(rim-root,np.stack([-np.sin(h),0*h,np.cos(h)],1))); rise *= -np.sign(rise[:,1:2])
    return dict(kind="plate",root=root,mid=np.zeros(3),rim=rim,bulge=3*np.sin(h)**2,rise=rise,lift=2*np.outer(np.sin(np.pi*ts)**2,np.exp(-(h/.5)**2)),cloth=4.,ts=ts)


def bone(a, b, w=8., d=6.): t = np.linspace(0,1,9); return dict(a=a,b=b,t=t,w=np.full(9,w),d=np.full(9,d),cu=np.zeros(9),cv=np.zeros(9))


def arm(near=(), floor=np.inf): return dict(kind="limb",own=[bone([0,0,0],[30,40,0])],near=list(near),blend=2.,rooms=[],floor=floor)


def foot(): return dict(arm(floor=4.),own=[bone([0,0,0],[4,2,30],8.,7.)])


def skull():
    ys = np.arange(41.); u = ys/40; wide = 22*np.sqrt(1-(1.5*u-.6)**2*.8); ones = np.ones(41); shares = np.linspace(0,1.5,7)
    return dict(kind="head",ys=ys,X=2*ones,half=wide,front=24*ones,back=-20*ones,turn=0*ones,power=2.4*ones,bump=4*np.exp(-((ys-22)/5)**2),wide=4*ones,C=2*ones,hollow=(shares,shares,(12,20)),deep=0*ones,tipped=6.)


def egg(mid=(3,4,5), size=(12,20,9)): return dict(kind="ball",mid=np.array(mid,float),size=np.array(size,float))


def two(): return dict(kind="several",parts=[egg((0,0,0),(15,15,15)),egg((14,0,0),(15,12,12))],within=[egg((7,0,0),(40,40,10))])


SHAPES = dict(tube=tube,round_sheet=round_sheet,shell=lambda: tube(20.,16.),patch=patch,disc=disc,brim=brim,arm=arm,foot=foot,skull=skull,egg=egg)
CLOSED = {k:SHAPES[k] for k in ("round_sheet","shell","patch","disc","brim","arm","foot","skull","egg")}


def border(m):
    """How many edges are not used by exactly two triangles, and how many of those by two that turn the same way."""
    a,b = m["f"].ravel(),np.roll(m["f"],-1,1).ravel(); n = len(m["p"]); one = a.astype(np.int64)*n+b; _,k = np.unique(np.minimum(a,b).astype(np.int64)*n+np.maximum(a,b),return_counts=True); return int((k!=2).sum()),len(one)-len(np.unique(one))


def off_edge(m, *lines):
    """Corners that do not lie on a border or beside one."""
    a,b = m["f"].ravel(),np.roll(m["f"],-1,1).ravel(); n = len(m["p"]); e = np.minimum(a,b).astype(np.int64)*n+np.maximum(a,b); some,k = np.unique(e,return_counts=True); lone = some[k!=2]; near = np.zeros(n,bool); near[np.r_[lone//n,lone%n]] = True; return ~near


def apart(p, m):
    """How far places lie from a surface, at most: the distance to the nearest of the triangles around each."""
    m = mesh.refine(m,1.); t = m["p"][m["f"]]; _,i = cKDTree(t.mean(1)).query(p,k=16); t = t[i]; p = p[:,None]; n = mesh.unit(np.cross(t[:,:,1]-t[:,:,0],t[:,:,2]-t[:,:,0])); inside = np.ones(i.shape,bool); far = np.full(i.shape,np.inf)
    for k in range(3):
        a,e = t[:,:,k],t[:,:,(k+1)%3]-t[:,:,k]; w = p-a; inside &= (np.cross(e,w)*n).sum(-1)>=0; far = np.minimum(far,np.linalg.norm(w-e*np.clip((w*e).sum(-1)/np.maximum((e*e).sum(-1),1e-12),0,1)[...,None],axis=-1))
    return float(np.where(inside,abs(((p-t[:,:,0])*n).sum(-1)),far).min(1).max())


class Checks(unittest.TestCase):
    def test_corners_lie_on_the_part(self):
        for size in (2.,1.,.5):
            for name,make in SHAPES.items():
                q = make(); m = surface.made(q,size); far = abs(shape.out(q,m["p"])[off_edge(m)]).max(); print(f"{name} {size}: {len(m['p'])} corners, out {far:.4f}"); self.assertLessEqual(far,.1,(name,size))

    def test_closed(self):
        for size in (2.,1.,.5):
            for name,make in CLOSED.items():
                m = surface.made(make(),size); self.assertEqual(border(m),(0,0),(name,size)); self.assertGreater(surface.volume(m["p"],m["f"]),0,name)

    def test_directions_go_outward(self):
        thin = dict(patch=lambda p: 22-np.hypot(p[:,1]-40,(np.degrees(np.arctan2(p[:,0]-3,p[:,2]+2))%360-180)*.5)<1) # There it is thinner than the way that is gone inward.
        for name,make in SHAPES.items():
            q = make(); m = surface.made(q,1.); on = off_edge(m)&~thin.get(name,lambda p: np.zeros(len(p),bool))(m["p"]); p,n = m["p"][on],m["n"][on]; self.assertGreater(shape.out(q,p+n*.5).min(),0,name); self.assertLess(shape.out(q,p-n*.5).max(),0,name)

    def test_turned_views(self):
        """Every view, moved and turned, mirrored too, gives a closed surface with its outside outward."""
        c,s = np.cos(.7),np.sin(.7); spin = np.array([[c,0,s],[0,1,0],[-s,0,c]])
        for view in ("front","side","back"):
            for turn in (np.eye(3),spin,spin*[[-1],[1],[1]]):
                for facing in (-1,1): q = dict(disc(20.,view,turn,(5,6,7)),facing=facing); m = surface.made(q,1.); self.assertEqual(border(m),(0,0)); self.assertGreater(surface.volume(m["p"],m["f"]),0); self.assertLessEqual(abs(shape.out(q,m["p"])).max(),.1)

    def test_even_directions(self):
        """No steps: the directions are those of the round shape."""
        off = lambda n,true: float(np.degrees(np.arccos(np.clip((n*mesh.unit(true)).sum(1),-1,1))).max())
        m = surface.made(tube(),1.); a = off(m["n"],(m["p"]-[3,0,-2])*[1,0,1]); m = surface.made(egg((0,0,0),(20,20,20)),1.); b = off(m["n"],m["p"]); print(f"directions: cylinder {a:.3f}, ball {b:.3f} degrees"); self.assertLessEqual(max(a,b),2.)

    def test_half_the_size_gives_the_same_shape(self):
        for name,make in SHAPES.items():
            q = make(); a,b = surface.made(q,1.),surface.made(q,.5); far = max(apart(a["p"],b),apart(b["p"],a)); print(f"{name}: {far:.4f} between two sizes"); self.assertLessEqual(far,.1,name)

    def test_neighbours_and_pieces(self):
        """A limb ends where its neighbour lies nearer by the largest radius of its bone. Of several parts only the outside of all is left."""
        q = arm([bone([30,40,0],[60,40,0])]); m = surface.made(q,1.); wide = max(max(q["own"][0][k]) for k in ("w","d")); self.assertGreaterEqual((wide-form.beside(q,m["p"])).min(),-.1); self.assertLessEqual(abs(shape.out(q,m["p"])).max(),.1)
        q = two(); m = surface.made(q,1.); d = shape.out(q,m["p"]); print(f"several: out {abs(d).max():.4f}"); self.assertLessEqual(abs(d).max(),.1); self.assertGreater(len(m["p"]),1000)

    def test_edges_and_floor(self):
        """The round edge of a plate ends at the measured rim. A foot is level at the floor."""
        q = brim(); m = surface.made(q,.5); far = max(apart(q[k],m) for k in ("root","rim")); print(f"plate: root and rim {far:.4f} from the surface"); self.assertLessEqual(far,.1); self.assertLessEqual(abs(shape.out(q,q["rim"])).max(),.1)
        q = foot(); m = surface.made(q,1.); self.assertLessEqual(m["p"][:,1].max(),4.+1e-6); self.assertGreater((abs(m["p"][:,1]-4)<1e-6).sum(),50)

    def test_room_and_narrow_plate(self):
        """A limb stays inside of the room that a view leaves it, two bones of one limb are one skin, and a plate that is narrower than its cloth is thick at one side is still closed."""
        y,x = box(80,100); q = dict(arm(),rooms=[("front",30+.7*(y-20)+3-(x-20),20.,-1)]); q["own"] = [bone([0,20,0],[30,60,0])]; m = surface.made(q,1.); far = abs(shape.out(q,m["p"])).max(); print(f"limb in a room: out {far:.4f}"); self.assertLessEqual(far,.1); self.assertEqual(border(m),(0,0))
        q = dict(arm(),own=[bone([0,0,0],[30,40,0]),bone([30,40,0],[60,40,0])]); m = surface.made(q,1.); far = abs(shape.out(q,m["p"])).max(); print(f"limb of two bones: out {far:.4f}"); self.assertLessEqual(far,.1)
        q = brim(); h = np.linspace(-np.pi,np.pi,241)[:-1]; q["rim"] = q["root"]+(q["rim"]-q["root"])*(.05+.95*np.cos(h/2)**2)[:,None]; m = surface.made(q,1.); far = abs(shape.out(q,m["p"])).max(); print(f"narrow plate: out {far:.4f}"); self.assertEqual(border(m),(0,0)); self.assertLessEqual(far,.1)

    def test_time(self):
        i,j = np.meshgrid(np.arange(200),np.arange(700)*2*np.pi/700,indexing="ij"); q = tube(100+5*np.sin(3*j)+.1*i,95+5*np.sin(3*j)+.1*i,150-i+20*np.cos(j),200,700); start = time.perf_counter(); m = surface.made(q,1.); far = time.perf_counter()-start; print(f"200 rows, 700 directions: {far:.2f} s, {len(m['p'])} corners"); self.assertLess(far,5)


if __name__=="__main__": unittest.main()
