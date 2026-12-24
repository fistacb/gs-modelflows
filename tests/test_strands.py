import unittest

import numpy as np
from scipy.spatial import cKDTree
from shared.character_shapes import copied_locks, domed, generate
from shared.geometry import Profile
from shared.strands import SPREAD


def sections(rows):
    return [[y,(l+r)/2,(r-l)/2,f,b] for y,l,r,b,f in rows]


def build(item, hosts=None, step=1):
    item = dict(dict(id="x",color="808080"),**item)
    result = generate(item,item.get("rows"),step,np.random.default_rng(1),hosts or {},sections)
    return result[0],result[-1]


HAND = dict(kind="hand",wrist=[0,0,0],direction=[1,0,0],up=[0,-1,0],thumb=[0,0,1],length=40,width=20)


def colored(item):
    item = dict(dict(id="x",color="e0e0e0",kind="strand",face=[0,0,1],thickness=4),**item)
    q,c,_,_,frame = generate(item,None,1,np.random.default_rng(1),{},sections)
    return q,np.asarray(c),frame


class DrawnHair(unittest.TestCase):
    def test_locks_that_copy_the_drawing_are_named(self):
        many = dict(kind="strand",locks=[{}]*6)
        parts = [dict(many,id="front",edge=.5,surface=dict(type="anime",shade=.5)),dict(many,id="plain"),
                 dict(many,id="drawn",paint=dict(views=[]),edge=.9),dict(kind="strand",id="cord",path=[])]
        self.assertEqual(copied_locks(dict(parts=parts)),[])
        self.assertEqual(copied_locks(dict(parts=parts,projection={})),
                         [dict(part="front",twice=["edge","anime"]),dict(part="plain",twice=[])])

    PAIR = dict(locks=[dict(path=[[0,0,0],[0,60,0]],width=30),dict(path=[[50,0,0],[50,60,0]],width=14)],edge=1)

    def test_drawn_line_is_equally_wide_on_every_lock(self):
        q,c,frame = colored(dict(self.PAIR,line_color="4040c0",line_width=2))
        for center,half in ((0,15),(50,7)):
            on = (abs(q[:,0]-center)<=half)&(abs(q[:,1]-30)<8)
            off = abs(q[on,0]-center)
            blue = c[on,0]<100
            self.assertGreater(off[blue].min(),half-4)
            # Only the line changes color. The rest keeps the exact hair color.
            np.testing.assert_allclose(c[on][off<half-4.5],224)
        plain = colored(self.PAIR)[1]
        np.testing.assert_allclose(np.ptp(plain,axis=1),0,atol=1e-9)

    def test_locks_lit_as_one_surface(self):
        q,_,frame = colored(self.PAIR)
        self.assertNotIn("light",frame)
        q,_,frame = colored(dict(self.PAIR,mass=1))
        outer = frame["normal"][:,2]>.3
        np.testing.assert_allclose(frame["light"][outer],np.tile([0,0,1],(outer.sum(),1)),atol=1e-6)
        under = frame["normal"][:,2]<-.3
        np.testing.assert_allclose(frame["light"][under],frame["normal"][under],atol=1e-6)
        with self.assertRaises(ValueError):
            colored(dict(self.PAIR,mass=2))

    def test_light_band_breaks_at_every_lock(self):
        q,c,frame = colored(dict(self.PAIR,shine=dict(y=[20,40],tooth=6,color="ffffff")))
        lit = c.min(1)>254
        self.assertTrue(lit.any())
        self.assertTrue(((q[lit,1]>17)&(q[lit,1]<43)).all())
        self.assertGreater(frame["normal"][lit,2].min(),-1e-6)
        self.assertEqual(set(frame["lock"][lit]),{0,1})
        self.assertLess((abs(frame["across"][lit])/frame["half"][lit]).max(),1)
        with self.assertRaises(ValueError):
            colored(dict(self.PAIR,shine=dict(y=[40,20],tooth=6,color="ffffff")))


class Strands(unittest.TestCase):
    def test_taper_and_cover(self):
        q,frame = build(dict(kind="strand",path=[[0,0,0],[0,40,0],[0,80,0]],width=[10,20,4],thickness=6,
                             ends=["round","point"]))
        at = lambda y: np.ptp(q[abs(q[:,1]-y)<1.5][:,0])
        # What is seen reaches one splat radius past the outermost points on both sides.
        self.assertAlmostEqual(at(40)+2*SPREAD,20,delta=.5)
        self.assertLess(at(78),4)
        self.assertLess(np.ptp(q[:,2]),6.5)
        np.testing.assert_allclose(np.linalg.norm(frame["normal"],axis=1),1,atol=1e-6)
        # No holes wider than the splats can cover, including the closed ends.
        self.assertLess(cKDTree(q).query(q,k=4)[0][:,-1].max(),2.2)
        self.assertLess(abs(q[:,1].min()),.6)

    def test_fine_tip(self):
        item = dict(kind="strand",path=[[0,0,0],[0,40,0],[0,80,0]],width=[10,12,.6],thickness=4,ends=["round","point"])
        q,frame = build(item,step=2)
        size = frame["pitch"]
        self.assertAlmostEqual(size[abs(q[:,1]-30)<3].min(),2)       # full size where the strand is wide
        self.assertAlmostEqual(size[q[:,1]>78].max(),.5,delta=.15)     # a quarter at the tip, so it stays sharp
        self.assertLess(cKDTree(q[q[:,1]>70]).query(q[q[:,1]>70],k=3)[0][:,-1].max(),2)
        # A dark edge needs a splat on both sides of every ring.
        q,frame = build(dict(item,edge=.6),step=2)
        middle = abs(q[:,1]-30)<8
        ring = np.unique(np.round(frame["along"][middle],4))
        on_edge = middle&(abs(np.cos(frame["angle"]))>.9999)
        self.assertEqual(on_edge.sum(),2*len(ring))

    def test_ridge(self):
        item = dict(kind="strand",path=[[0,0,0],[0,40,0],[0,80,0]],width=20,thickness=8,ends=["flat","flat"])
        round_,_ = build(item)
        ridge,frame = build(dict(item,section="ridge"))
        half = lambda q: q[(abs(abs(q[:,0])-5)<.6)&(q[:,2]>0)][:,2].mean()
        self.assertAlmostEqual(ridge[:,2].max(),round_[:,2].max(),delta=.3)   # same crest
        self.assertLess(half(ridge),half(round_)-.8)                          # flatter sides
        self.assertTrue(np.isfinite(frame["normal"]).all())
        with self.assertRaises(ValueError):
            build(dict(item,section="square"))

    def test_outline_and_cup(self):
        leaf = dict(kind="strand",path=[[0,0,0],[0,50,0],[0,100,0]],width=40,thickness=4,ends=["round","round"],outline=[[0,.3],[.4,1],[.8,.7],[1,.08]])
        flat,_ = build(leaf)
        wide = lambda q,y: np.ptp(q[abs(q[:,1]-y)<1.5][:,0])+2*SPREAD
        self.assertAlmostEqual(wide(flat,40),40,delta=1)
        self.assertAlmostEqual(wide(flat,80),28,delta=1.5)
        self.assertGreater(wide(flat,60),35)                # a curve between the points, not a corner
        cupped,frame = build(dict(leaf,cup=.5))
        side = (abs(cupped[:,1]-40)<2)&(abs(cupped[:,0])>18)
        self.assertAlmostEqual(cupped[side][:,2].mean(),9,delta=2)      # both sides rise toward face
        front = (abs(cupped[:,1]-40)<4)&(cupped[:,0]>8)&(cupped[:,0]<14)&(np.sin(frame["angle"])>.5)
        self.assertLess(frame["normal"][front][:,0].max(),0)            # and the hollow looks to its middle
        self.assertLess(cKDTree(cupped).query(cupped,k=4)[0][:,-1].max(),2.4)
        for wrong in (dict(outline=[[0,1],[1,.5]]),dict(outline=[[0,.5],[.5,.9],[1,0]]),dict(width=[1,2,3]),dict(cup=2)):
            with self.assertRaises(ValueError):
                build(dict(leaf,**wrong))

    def test_host_follows_surface(self):
        rows = [[0,-30,30,-20,20],[50,-40,40,-30,30],[100,-30,30,-20,20]]
        host = Profile(dict(id="body",sections=sections(rows)))
        for side,sign in (("front",1),("back",-1)):
            q,frame = build(dict(kind="strand",host="body",side=side,lift=3,path=[[-20,20],[20,80]],width=6,thickness=2,
                                 ends=["flat","flat"]),{"body":host})
            depth = host.front(q[:,0],q[:,1])
            gap = sign*q[:,2]-depth
            self.assertGreater(gap.min(),.5)
            self.assertLess(gap.max(),6.5)
        with self.assertRaises(ValueError):
            build(dict(kind="strand",host="none",path=[[0,0],[1,9]],width=3))

    def test_hand(self):
        flat,_ = build(dict(HAND,curl=0),step=.6)
        self.assertAlmostEqual(flat[:,0].max(),40,delta=5)
        self.assertGreater(flat[:,2].max(),-flat[:,2].min())     # thumb side
        tips = np.sort(flat[flat[:,0]>32][:,2])
        self.assertGreater(np.diff(tips).max(),.5)               # separate fingers
        fist,_ = build(dict(HAND,curl=1),step=.6)
        self.assertLess(fist[:,0].max(),flat[:,0].max()-8)
        self.assertGreater(fist[:,1].max(),flat[:,1].max()+4)    # curls away from the back
        for bad in (dict(curl=2),dict(thumb=[1,0,0]),dict(length=0)):
            with self.assertRaises(ValueError):
                build(dict(HAND,**bad))

    def test_invalid(self):
        good = dict(kind="strand",path=[[0,0,0],[0,9,0]],width=3)
        for bad in (dict(width=[1,2,3]),dict(width=-1),dict(face=[0,1,0]),dict(ends=["round"]),dict(grooves=.5),
                    dict(path=[[0,0,0],[0,0,0]]),dict(locks=[])):
            with self.assertRaises(ValueError):
                build(dict(good,**bad))

    ROWS = [[0,-30,30,-20,20],[50,-40,40,-30,30],[100,-50,50,-40,40]]

    def test_folds(self):
        plain = Profile(dict(id="a",sections=sections(self.ROWS)))
        host = Profile(dict(id="a",sections=sections(self.ROWS),folds={"count":12,"depth":6,"from":30,"to":90,"hem":4}))
        t = np.linspace(-3.1,3.1,900)
        np.testing.assert_allclose(host.place(t,20),plain.place(t,20))
        size = lambda p: np.linalg.norm(p[:,[0,2]],axis=1)
        sink = size(plain.place(t,100))-size(host.place(t,100))
        self.assertGreater(sink.min(),-.5)          # never grows past the measured outline
        self.assertGreater(sink.max(),4)
        self.assertEqual(np.sum(np.diff(np.sign(np.diff(sink)))<0),12)
        self.assertAlmostEqual(np.ptp(host.place(t,100)[:,1]),4,delta=.1)
        q = host.place(t,80)
        self.assertTrue(((host.outward(t,80)*q)[:,[0,2]].sum(1)>0).mean()>.95)
        np.testing.assert_allclose(host.angle(*q.T),t,atol=.05)
        points,_ = host.rings(1,np.random.default_rng(1))
        self.assertLess(cKDTree(points).query(points,k=4)[0][:,-1].max(),3)
        for bad in (dict(count=2,depth=1),dict(depth=1),dict(count=9,depth=-1),dict(count=9,depth=1,deep=1)):
            with self.assertRaises(ValueError):
                Profile(dict(id="a",sections=sections(self.ROWS),folds=bad))
        with self.assertRaises(ValueError):
            Profile(dict(id="a",sections=sections(self.ROWS),close=["bottom"],folds=dict(count=9,depth=1,hem=2)))

    def test_around_and_stitches(self):
        host = Profile(dict(id="b",sections=sections(self.ROWS)))
        band = dict(kind="strand",width=4,thickness=2,lift=1,around=dict(host="b",y=[40,70]))
        q,_ = build(band,{"b":host})
        self.assertAlmostEqual(q[q[:,2]>29][:,1].mean(),40,delta=2)
        self.assertAlmostEqual(q[q[:,2]<-28][:,1].mean(),70,delta=3)
        turn = np.sort(np.degrees(host.angle(*q.T)))
        self.assertLess(np.diff(turn).max(),6)      # closed at the back
        q,_ = build(dict(band,around=dict(host="b",y=50,angles=[90,270])),{"b":host})
        self.assertLess(q[:,2].max(),4)
        row = dict(kind="stitches",count=7,size=[8,8],width=1.5,lift=1,around=dict(host="b",y=50))
        q,_ = build(row,{"b":host},step=.5)
        center = host.place(host.angle(*q.T),q[:,1])
        self.assertLess(np.linalg.norm(q-center,axis=1).max(),4)
        self.assertGreater(((q-center)*host.outward(host.angle(*q.T),q[:,1])).sum(1).min(),-.3)
        groups = np.degrees(np.sort(host.angle(*q.T)))
        self.assertEqual(int((np.diff(groups)>8).sum()),6)
        for bad in (dict(count=0),dict(mark="star"),dict(around=dict(host="none",y=5)),dict(around=dict(host="b",y=500))):
            with self.assertRaises(ValueError):
                build(dict(row,**bad),{"b":host})

    def test_zones(self):
        host = Profile(dict(id="x",sections=sections(self.ROWS)))
        item = dict(rows=self.ROWS,zones=[dict(color="ff0000",y=[80,101]),dict(color="00ff00",poly=[[-9,10],[9,10],[9,40],[-9,40]]),
                                          dict(color="0000ff",angles=[80,100])])
        item = dict(dict(id="x",color="808080"),**item)
        q,c = generate(item,item["rows"],1,np.random.default_rng(1),{"x":host},sections)[:2]
        kind = c.argmax(1)*(np.ptp(c,axis=1)>1)-(np.ptp(c,axis=1)<=1)
        self.assertTrue((q[kind==0][:,1]>=80).all())
        self.assertTrue((q[kind==1][:,2]>0).all())  # an outline drawn on the front stays off the back
        self.assertTrue((q[kind==2][:,0]>0).all())
        self.assertTrue(all((kind==k).any() for k in (-1,0,1,2)))
        with self.assertRaises(ValueError):
            generate(dict(item,zones=[dict(color="ff0000")]),item["rows"],1,np.random.default_rng(1),{"x":host},sections)

    def test_dome(self):
        rows = [[10,-20,20,-20,20],[20,-36,36,-36,36],[40,-40,40,-40,40]]
        out = domed(dict(dome={"top":5}),rows)
        self.assertEqual(out[-3:],[[float(v) for v in r] for r in rows])
        self.assertAlmostEqual(out[0][0],5)
        self.assertAlmostEqual(out[0][2],0,places=6)
        half = np.array([r[2] for r in out]); y = np.array([r[0] for r in out])
        slope = np.diff(half)/np.diff(y)
        self.assertTrue((np.diff(slope)<1e-6).all())             # one smooth bulge, no notch
        with self.assertRaises(ValueError):
            domed(dict(kind="shell",dome={"top":5}),rows)
