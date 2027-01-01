"""Checks of shape.py. All figures here are made up from numbers. No drawing is needed."""
import time
import unittest
import numpy as np

import geometry.mesh as mesh
import place.rim as rim
import geometry.shape as shape
import common.solid as solid

ROWS = np.arange(0.,101.)


def ball(mid, r): return dict(kind="ball",mid=np.array(mid,float),size=np.broadcast_to(np.asarray(r,float),3).copy())


def rod(a, b, r, near=(), floor=np.inf):
    one = bone(a,b,r); return dict(kind="limb",own=[one],near=list(near),blend=2.,floor=floor)


def bone(a, b, r): return dict(a=a,b=b,t=[0,1],w=[r,r],d=[r,r],cu=[0,0],cv=[0,0],cap=[r,r])


def leaning(r, lean, inner=0., count=720):
    """A round cylinder that leans to the side, as a sheet, and the exact distance to it."""
    cx = np.tan(lean)*(ROWS-50); wide = lambda k: shape.oval_radius(ROWS,cx-k/np.cos(lean),cx+k/np.cos(lean),0*ROWS-k,0*ROWS+k,count); e = np.array([np.sin(lean),np.cos(lean),0]); mid = np.array([0,50.,0])
    q = shape.sheet(ROWS,cx,0*ROWS,wide(r),wide(inner) if inner else 0.); return q,lambda p: np.linalg.norm(p-mid-((p-mid)@e)[:,None]*e,axis=1)


def skull(r, rows=161):
    """A ball in the values of a head."""
    ys = np.linspace(-r,r,rows)+50; h = np.sqrt(np.maximum(r*r-(ys-50)**2,0)); o = 0*ys; same = np.linspace(0,1,5)
    return dict(kind="head",ys=ys,X=o,half=h,front=h,back=-h,turn=o,power=o+2,bump=o,wide=o+4,C=o,hollow=(same,same,(0,1)),deep=o,tipped=.01)


def ring(x, z, y=0., count=720): h = np.linspace(-np.pi,np.pi,count+1)[:-1]; return np.stack([x*np.cos(h),0*h+y,z*np.sin(h)],-1)


def brim(top=0., hold=(), cloth=2., pad=1., root=40., wide=90.):
    z = np.array([-200.,200.]); return shape.plate(ring(root,root),np.zeros(3),ring(wide,wide*.9),(z,0*z+top),(z,0*z+top),cloth,4.,2.,[shape.known(k,2.) for k in hold],pad)


def normal(q, p):
    h = 1e-2; return mesh.unit(np.stack([shape.out(q,p+h*k)-shape.out(q,p-h*k) for k in np.eye(3)],-1))


def bends(g, across):
    """The largest turn of a surface, in degrees per pixel, between places that are next to each other in a net. across: every how many places, in rows and in directions, about one pixel lies between."""
    g = g[::across[0],::across[1]]; n = mesh.net(g)["n"].reshape(g.shape)[1:-1]; g = g[1:-1]; got = []
    for axis in (0,1):
        a,b = ((k[:-1],k[1:]) if axis==0 else (k,np.roll(k,-1,1)) for k in (n,g)); far = np.linalg.norm(b[1]-b[0],axis=-1); got.append((np.degrees(np.arccos(np.clip((a[0]*a[1]).sum(-1),-1,1)))/np.maximum(far,.5)).max())
    return max(got)


def net(q): ys = q["ys"]; s,c = shape.directions(q["radius"].shape[1]); r = q["radius"]; return np.stack([q["cx"][:,None]+r*s,np.broadcast_to(ys[:,None],r.shape),q["cz"][:,None]+r*c],-1)


class Views(solid.Views):
    def __init__(self, middle): self.axes = {v:dict(origin=float(middle),facing=-1) for v in solid.VIEWS}; self.facing = -1


def wig(held=(), pad=1., wide=40., bare=False, rows=np.arange(0.,81.)):
    """Hair as a long oval around the height, on a ball for a head."""
    arc = None
    if bare:
        a0 = np.where(rows>30,float(np.arcsin(min(15./wide,1.))),0.)
        a1 = np.where(rows>30,2*np.pi-float(np.arcsin(min(15./wide,1.))),2*np.pi)
        arc = (a0,a1)
    return shape.hair([0*rows-wide,0*rows+wide,0*rows-wide*1.1,0*rows+wide*1.1],rows,[shape.known(k,1.) for k in held],shape.known(ball((0,40,0),30),1.),pad,4.,1.,360,arc=arc)


class Checks(unittest.TestCase):
    def setUp(self): self.r = np.random.default_rng(3)

    def said(self, what, value): print(f"  {what}: {value}")

    def near(self, q, p, exact, name, most=.1, deep=2., far=2.):
        """deep, far: how many pixels inside and outside of the surface still count as near it."""
        m = (exact>-deep)&(exact<far); self.assertGreater(m.sum(),200,name); off = float(abs(shape.out(q,p)-exact)[m].max()); self.said(f"distance, {name}",round(off,4)); self.assertLess(off,most,name)
        self.assertTrue((shape.out(q,p[exact>.1])>0).all(),name); self.assertTrue((shape.out(q,p[exact<-.1])<0).all(),name)

    def test_distance(self):
        box = lambda half,mid=(0,50,0): np.array(mid)+self.r.uniform(-1,1,(60000,3))*half
        for lean in (0,.5): q,far = leaning(20,lean,14); p = box((50,30,30)); d = far(p); self.near(q,p,np.maximum(d-20,14-d),f"round sheet leaning by {lean}")
        q = brim(); p = box((100,4,100),(0,0,0)); r = np.hypot(p[:,0],p[:,2]); m = (r>45)&(r<78); self.near(q,p[m],abs(p[m,1])-1,"flat plate",deep=.5) # Its middle is one pixel below its surface.
        i,j = np.indices((80,90)); x,y = j+.5-45,i+.5-40; turn = np.array([[np.cos(.7),0,np.sin(.7)],[0,1,0],[-np.sin(.7),0,np.cos(.7)]]); move = np.array([7.,50.,-3.])
        for view,facing in (("front",-1),("back",-1),("side",-1),("side",1)):
            q = dict(kind="field",view=view,edge=30.-abs(y),mid=0.*x+2,half=0.*x+3,origin=45.,facing=facing,turn=turn,move=move-turn@[0,40.,0]); w = self.r.uniform(-1,1,(60000,3))*[10,34,10]; o = solid.INTO[view]; self.near(q,w@turn.T+move,np.maximum(abs(w[:,o]-2)-3,abs(w[:,1])-30),f"flat field {view} {facing}")
        d = np.hypot(x,y); q = dict(kind="field",view="front",edge=30-d,mid=0*x,half=np.sqrt(np.clip(900-d*d,0,None)),origin=45.,facing=-1,turn=np.eye(3),move=np.array([0.,-40,0])); p = self.r.uniform(-1,1,(60000,3))*[33,33,33]; p = p[np.hypot(p[:,0],p[:,1])<22]; self.near(q,p,np.linalg.norm(p,axis=1)-30,"round field",deep=1.,far=1.) # The distance is taken from the slope of the surface, so it is off by the square of the distance where that is round.
        a,b = np.array([-20,40,3.]),np.array([25,70,-5.]); p = box((45,45,20)); t = np.clip((p-a)@(b-a)/((b-a)@(b-a)),0,1); d = np.linalg.norm(p-a-t[:,None]*(b-a),axis=1)-9; self.near(rod(a,b,9.),p,d,"limb"); self.near(rod(a,b,9.,floor=60.),p,np.maximum(d,p[:,1]-60),"limb on the floor")
        self.near(rod(a,b,9.),p,d,"limb without a clothing mask")
        p = box((36,36,36)); d = np.linalg.norm(p-[0,50,0],axis=1)-30; self.near(ball((0,50,0),30),p,d,"ball"); m = abs(p[:,1]-50)<24; self.near(skull(30.),p[m],d[m],"head",deep=1.,far=1.)
        e = np.linalg.norm(p-[20,50,0],axis=1)-30; self.near(dict(kind="several",parts=[ball((0,50,0),30),ball((20,50,0),30)],within=[ball((10,50,0),28)]),p,np.maximum(np.minimum(d,e),np.linalg.norm(p-[10,50,0],axis=1)-28),"several")

    def test_never_less(self):
        less = 0.
        for k in range(100): a = self.r.random((30,50))**6*40; b = self.r.random((30,50))*40; w = self.r.uniform(.3,9); less = max(less,(a-shape.covering(a,w,bool(k%2))).max(),(np.maximum(a,b)-shape.larger(a,b,w)).max())
        self.said("covering and larger, most below",less); self.assertLess(less,1e-9)

    def test_covering_adds_nothing_to_a_slope(self):
        i,j = np.indices((80,90)); off = 0.
        for down,along in ((1.,0.),(0.,-2.),(.7,1.3)):
            for wide in (1.,4.,7.5): k = 3*int(np.ceil(wide)); need = 20+down*i+along*j; off = max(off,abs(shape.covering(need,wide,False)-need)[k:-k,k:-k].max())
        self.said("covering, most above an even slope",round(float(off),9)); self.assertLess(off,.05)

    def held(self, q, outer, pad, low, high):
        """How far places that lie pad outside of the inner part stick out of the outer one."""
        p = shape.sample(q,.5); p = p+self.r.uniform(-.2,.2,p.shape); n = normal(q,p); p = p-n*shape.out(q,p)[:,None]; p = p+n*pad; p = p[(p[:,1]>low)&(p[:,1]<high)&(abs(shape.out(q,p)-pad)<.02)]; self.assertGreater(len(p),10000); return float(shape.out(outer,p).max())

    def test_over(self):
        trunk = shape.sheet(ROWS,.1*(ROWS-50),0*ROWS,shape.oval_radius(ROWS,0*ROWS-30,0*ROWS+30,0*ROWS-18,0*ROWS+18,400)); arm = rod(np.array([22.,-10,4]),np.array([40.,110,-6]),9.); pad = 1.5
        need = shape.needed([shape.known(k,1.) for k in (trunk,arm)],pad,ROWS,0*ROWS+4,0*ROWS,500,1.); coat = shape.sheet(ROWS,0*ROWS+4,0*ROWS,shape.around(shape.oval_radius(ROWS,0*ROWS-28,0*ROWS+28,0*ROWS-20,0*ROWS+20,500),need,4.,pad))
        for name,q in (("trunk in a coat",trunk),("arm in a coat",arm)): d = self.held(q,coat,pad,1,99); self.said(name,round(d,4)); self.assertLess(d,.05)
        bump = ball((26,40,16),12); w = wig([bump]); full = dict(w,inner=0*w["inner"],keep=0*w["keep"]+shape.FAR)
        for name,q in (("head in hair",ball((0,40,0),30)),("ball in hair",bump)): d = self.held(q,full,1.,1,79); self.said(name,round(d,4)); self.assertLess(d,.05)
        low = ball((60,10,0),14); plate = brim(hold=[low]); p = shape.sample(low,.5); self.assertGreater(len(p),10000); d = float((1-shape.out(plate,p)).max()); self.said("ball under a brim",round(d,4)); self.assertLess(d,.05)

    def test_smooth(self):
        bump = ball((12,40,10),28); got = {"hair, oval alone":bends(net(wig(pad=3.)),(1,1)),"hair, pushed by a ball":bends(net(wig([bump],3.)),(1,1))}; self.assertGreater((wig([bump],3.)["radius"]-wig(pad=3.)["radius"]).max(),1)
        for name,hold in (("brim, level",()),("brim, pushed up",(ball((66,30,0),32),))): q = brim(-6.,hold); g = shape.cloth(q,1.); got[name] = bends(g[2:-2],(1,1)); self.assertEqual(q["lift"].max()>1,bool(hold))
        for name,k in got.items(): self.said(name+", degrees per pixel",round(float(k),2))
        self.assertLess(max(got.values()),5)

    def test_a_slanted_band_goes_around_a_slanted_rod(self):
        """A rod leans by half of a right angle, and a band is wound square around it. In front the band is a slanted box, so most rows show only a piece of it. In every row it goes around the whole rod, and stands out as far as it is drawn to."""
        import place.clothing as place
        rod_,wide,out = 15.,8.,4.; e = np.array([1,1,0])/np.sqrt(2); mid = np.array([0,60.,0]); R = rod_+out; ys = np.arange(120.)+.5
        # The band reaches wide along the rod to both sides, and R across it. In front that is a box, and at the side the front of the ovals that lie in it.
        up = np.sqrt(2)*(ys-60)
        a,b = np.maximum(-np.sqrt(2)*wide-(ys-60),(ys-60)-np.sqrt(2)*R),np.minimum(np.sqrt(2)*wide-(ys-60),(ys-60)+np.sqrt(2)*R); on = a<b; u = np.maximum(abs(up)-wide,0); z = np.sqrt(np.maximum(R*R-u*u,0))
        table = lambda l,r: np.where(on[:,None,None],np.stack([np.stack([k,0*k,0*k,0*k],-1) for k in (l,r)],1),np.nan); x = np.arange(-60,60)+.5; rows = np.flatnonzero(on)
        first,last = np.maximum(-np.sqrt(2)*wide-x,x-np.sqrt(2)*R)+60,np.minimum(np.sqrt(2)*wide-x,x+np.sqrt(2)*R)+60; m = first<last; line = dict(x=x[m],begin=[first[m]]*2,end=[last[m]]*2)
        b_ = place.Placer.__new__(place.Placer); b_.gap,b_.step,b_.line = 1.,1.,1.; b_.clear,b_.notes,b_.forms = {},{},{}; b_.colors,b_.sizes = {},{}; b_.roles = dict(rod=dict(shape="wrap",layer=1),band=dict(shape="band",layer=2)); b_.plans = dict(hosts=dict(band="rod")); b_.lines = dict(band=dict(front=line))
        b_.values = dict(rod=shape.known(rod(mid-90*e,mid+90*e,rod_),1.)); b_.places = {n:q["places"] for n,q in b_.values.items()}; b_.within = lambda n: dict(rod=shape.held(b_.values["rod"])); b_.rows = lambda n: (int(rows[0]),int(rows[-1]),int(rows[0]))
        b_.sheet = solid.Views({v:dict(origin=60.,facing=1) for v in ("front","side")},["band"],{v:np.zeros((1,1),bool) for v in ("front","side")},{"front":{"band"},"side":{"band"}},1.,{},{("front","band"):table(a,b),("side","band"):table(-z,z)})
        from infer.visibility import edge_rules
        b_.sheet.edges = edge_rules(b_.sheet)
        b_.band("band"); q = b_.values["band"]; g = net(q); p = g.reshape(-1,3)-mid; far = np.linalg.norm(p-(p@e)[:,None]*e,axis=1).reshape(g.shape[:2]); self.said("slanted band, least distance from the axis of the rod",round(float(far.min()),3)); self.assertGreater(far.min(),rod_+b_.gap)
        real = dict(left=np.sqrt(2)*out,right=np.sqrt(2)*out,back=out,front=out)
        for k,v in b_.notes["band"]["stands_out"].items(): self.said(f"slanted band, stands out at the {k}, measured and real",(v,round(float(real[k]),2))); self.assertAlmostEqual(v,real[k],delta=b_.step)
        off = {k:abs(q-h) for k,q,h in (("sides",np.ptp(g[...,0],axis=1)/2,np.sqrt(2)*R),("depth",np.ptp(g[...,2],axis=1)/2,R))}
        for k,d in off.items(): self.said(f"slanted band, half its {k} in any row, most off by",round(float(d.max()),3)); self.assertLess(d.max(),b_.step)

    def test_plate_ends(self):
        for top in (0.,-8.,8.):
            q = brim(top); self.assertAlmostEqual(q["bulge"].max()>1,top<0); off = [float(abs(shape.out(q,ring(*k))).max()) for k in ((40,40),(90,81))]; self.said(f"root and rim, outline at {top}",np.round(off,4)); self.assertLess(max(off),.1)
        q = brim(-8.); p = shape.sample(q,1.); r = p[(abs(p[:,0])<5)&(abs(np.hypot(p[:,0],p[:,2])-60.5)<2),1].mean(); self.assertLess(r,-3); self.assertLess(abs(q["bulge"][abs(np.sin(np.linspace(-np.pi,np.pi,len(q["bulge"])+1)[:-1]))<.02]).max(),.1)

    def test_foot(self):
        q,far = leaning(20,.2); foot = np.array([.1,-.2,.002,60.]); g = net(q); q["keep"] = foot[0]*g[...,0]+foot[1]*g[...,2]+foot[2]*g[...,2]**2+foot[3]-g[...,1]; p,mid = shape.foot_ring(q); self.assertLess(abs(far(p)-20).max(),.01); turn = np.arctan2(p[:,0]-np.interp(p[:,1],ROWS,q["cx"]),p[:,2]); self.assertLess(abs(shape.read(q["keep"],shape.corners(q["keep"].shape,p[:,1],turn/(2*np.pi)%1*720,True))[0]).max(),1e-6)
        h = np.arctan2((p[:,2]-mid[2])/np.ptp(p[:,2]),(p[:,0]-mid[0])/np.ptp(p[:,0])); self.assertLess(abs(np.angle(np.exp(1j*(h-np.linspace(-np.pi,np.pi,len(p)+1)[:-1])))).max(),.05)

    def test_hair(self):
        w = wig(); r = w["radius"]; thick = r-w["inner"]; self.assertTrue((thick>=0).all()); self.assertLess(thick[w["keep"]<=0].max(initial=0),1e-9); self.assertGreater(thick[40].max(),9)
        bump = ball((26,40,16),12); w = wig([bump]); rows = w["ys"]; need = shape.needed([shape.known(k,1.) for k in (bump,ball((0,40,0),30))],1.,rows,0*rows,0*rows,360,1.); m = w["keep"]>=w["radius"]-need+1; self.assertGreater(m.sum(),50); self.assertLess(abs(w["inner"]-np.maximum(need-1,0))[m].max(),1e-9) # Away from its border it is full down to what it holds.
        w = wig(bare=True); keep = w["keep"]; self.assertLess(keep[60,0],0); self.assertGreater(keep[60,180],3); self.assertGreater(keep[15,0],3)

    def test_hair_bridges_only_internal_gaps(self):
        ys = np.arange(6.)
        need = np.ones((6,2))
        need[2,1] = 9.
        r = shape.hair_radius(ys,np.repeat([[0.,4.,0.,0.,10.,0.]],2,axis=0).T,need,[False,True,False,False,True,False])
        np.testing.assert_allclose(r,[[1,1],[4,4],[6,9],[8,8],[10,10],[1,1]])

    def test_rim_uses_local_tilt(self):
        x = np.array([-8.,0.,8.])
        near,far = [rim.baseline(x,(10.,50.),tip,0.,20.) for tip in (20.,40.)]
        np.testing.assert_allclose(near,[8,20,40])
        np.testing.assert_allclose(far,[20,40,52])

    def test_hidden_hair(self):
        """No view draws the hair: it lies on the head with the air between."""
        rows = np.arange(0.,81.); head = shape.known(ball((0,40,0),30),1.)
        w = shape.hair([0*rows-45,0*rows+45,0*rows-45,0*rows+45],rows,[],head,1.,4.,1.,360,seen=np.zeros(len(rows),bool)); self.assertLess(abs(w["radius"]-shape.needed([head],1.,rows,0*rows,0*rows,360,1.)).max(),1e-9); self.assertGreater(w["keep"][20:60].min(),0); self.assertLessEqual(w["keep"][:5].max(),0)

    def test_the_skin_of_one_limb_does_not_reach_another(self):
        """Two bones stand side by side, with a little air between their surfaces. All ways from the one end on its own surface."""
        a,b = np.array([0,0,0.]),np.array([0,90,0.]); side = np.array([22.,0,0]); q = rod(a,b,9.,[bone(a+side,b+side,9.)])
        for net in shape.skin_net(q,1.): p = (net["start"]+net["way"]*net["reach"][...,None]).reshape(-1,3); self.said("two limbs, furthest toward the other",round(float(p[:,0].max()),3)); self.assertGreater(net["reach"].min(),8); self.assertLess(p[:,0].max(),11); self.assertLess(abs(shape.out(q,p)).max(),.01)

    def test_a_leaning_rim_is_as_high_left_as_right(self):
        """A brim that leans forward, the same on both sides. A crown hides the middle of its upper line in front."""
        x = np.arange(180)+.5-90; s = 24*np.sqrt(1-(x/90)**2); upper = np.where(abs(x)>40,10-s,np.nan); p = rim.closed((0.,90.,0.,80.,-80.),[(x,upper,10+s)],(10.,10.),(34.,-14.),2.,720); t = np.arange(720)
        off = float(abs(p[:,1]-p[(360-t)%720,1]).max()); self.said("rim, left against right",round(off,9)); self.assertLess(off,1e-6); self.assertGreater(p[180,1]-p[540,1],40)

    def test_sample(self):
        near = rod(np.array([0,90.,0]),np.array([0,150.,0]),9.)["own"]; at = brim(-6.)
        for name,q in dict(sheet=leaning(20,.3,14)[0],plate=at,limb=rod(np.array([0,30.,0]),np.array([0,90.,0]),9.,near),head=skull(30.),ball=ball((0,5,9),(20,9,4)),several=dict(kind="several",parts=[ball((0,0,0),20),ball((15,0,0),20)],within=[ball((5,0,0),24)])).items():
            p = shape.sample(q,1.); off = float(abs(shape.out(q,p)).max()); self.said(f"sample, {name}: {len(p)} places, off by",round(off,3)); self.assertGreater(len(p),1000); self.assertLess(off,.12,name)
        i,j = np.indices((80,90)); d = np.hypot(j+.5-45,i+.5-40); q = dict(kind="field",view="side",edge=30-d,mid=0*d,half=np.sqrt(np.clip(900-d*d,0,None)),origin=45.,facing=1,turn=np.eye(3),move=np.zeros(3)); p = shape.sample(q,.5); self.assertLess(abs(np.linalg.norm(p-[0,40,0],axis=1)-30).max(),.6)

    def test_time(self):
        rows = np.arange(0.,200.); o = 0*rows; z = np.array([-200.,200.]); held = [shape.sheet(rows,o,o,shape.oval_radius(rows,o-50,o+50,o-35,o+35,700)),skull(40.),ball((20,120,20),25),rod(np.array([30.,0,0]),np.array([60.,200,0]),12.,[bone([0,0,0.],[0,200,0.],30.),bone([-30.,0,0],[-60,200,0.],12.)]),shape.plate(ring(40,40,100.),np.array([0,100.,0]),ring(70,63,100.),(z,0*z+100),(z,0*z+100),2.,4.,2.,[],1.)]
        held = [shape.known(k,1.) for k in held]; t = time.time(); need = shape.needed(held,2.,rows,o,o,700,1.); t = time.time()-t; self.said("needed, 200 x 700, 5 parts, seconds",round(t,2)); self.assertGreater(need.min(),35); self.assertLess(t,10)

    def test_closed_rows_have_no_seam_beside_an_opening(self):
        ys = np.arange(5.)
        start = np.array([0.,0.,.5,.5,0.])
        q = shape.sheet(ys,0*ys,0*ys,np.full((5,64),20.),keep=3.,arc=(start,2*np.pi-start))
        self.assertTrue((q["keep"][start==0]==3.).all())
        self.assertTrue((q["keep"][start>0,0]<0).all())

    def test_open_sheet_arc(self):
        """An open sheet with arc=(pi/3, 5*pi/3) has no points in the front opening and stays exact on its surface."""
        ys = np.arange(0.,40.); o = 0*ys; q = shape.sheet(ys,o,o,np.full((40,360),20.),arc=(np.pi/3,5*np.pi/3))
        p = shape.sample(q,1.); self.assertGreater(len(p),1000)
        ang = np.arctan2(p[:,0],p[:,2])%(2*np.pi)
        self.assertTrue(((ang>=np.pi/3-.05)&(ang<=5*np.pi/3+.05)).all())
        self.assertLess(abs(shape.out(q,p)).max(),.15)
        n = shape.normal(q,p); self.assertLess(abs(np.linalg.norm(n,axis=1)-1.).max(),1e-5)

    def test_surface_patch(self):
        """Both periodic (brim) and open (wing/panel) 3D surface patches sample cleanly with exact distance and unit normals."""
        for closed_u in (True,False):
            with self.subTest(closed_u=closed_u):
                t = np.linspace(0,1,12)[:,None]; u = np.linspace(0,2*np.pi,36,endpoint=False)[None] if closed_u else np.linspace(-1,1,20)[None]
                g = np.stack([(20+25*t)*np.cos(u),4*t*(1-t)*(-10.)+10*t+0*u,(20+25*t)*np.sin(u)],-1) if closed_u else np.stack([30*u+0*t,25*t+0*u,5*np.sin(np.pi*t)+0*u],-1)
                q = shape.surface(g,2.,closed_u=closed_u); p = shape.sample(q,1.5); self.assertGreater(len(p),500)
                self.assertLess(abs(shape.out(q,p)).max(),.25)
                n = shape.normal(q,p); self.assertLess(abs(np.linalg.norm(n,axis=1)-1.).max(),1e-5)

    def test_sweep(self):
        """A curved tapered 3D sweep (hair lock / cord / horn / tail) has exact distance, clean sampling, and analytic normals."""
        t = np.linspace(0,1,30); c = np.c_[15*np.sin(np.pi*t),60*t,10*t*t]; rx = 8*(1-.8*t); rz = 4*(1-.8*t)
        q = shape.sweep(c,rx,rz); p = shape.sample(q,1.); self.assertGreater(len(p),800)
        self.assertLess(abs(shape.out(q,p)).max(),.25)
        self.assertLess(shape.out(q,c[5:-5]).max(),-1.)
        n = shape.normal(q,p); self.assertLess(abs(np.linalg.norm(n,axis=1)-1.).max(),1e-5)


if __name__=="__main__": unittest.main()
