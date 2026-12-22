import unittest

import numpy as np
from scipy.spatial import cKDTree
from shared.character_shapes import domed, generate
from shared.geometry import Profile


def sections(rows):
    return [[y,(l+r)/2,(r-l)/2,f,b] for y,l,r,b,f in rows]


def build(item, hosts=None, step=1):
    item = dict(dict(id="x",color="808080"),**item)
    result = generate(item,item.get("rows"),step,np.random.default_rng(1),hosts or {},sections)
    return result[0],result[-1]


HAND = dict(kind="hand",wrist=[0,0,0],direction=[1,0,0],up=[0,-1,0],thumb=[0,0,1],length=40,width=20)


class Strands(unittest.TestCase):
    def test_taper_and_cover(self):
        q,frame = build(dict(kind="strand",path=[[0,0,0],[0,40,0],[0,80,0]],width=[10,20,4],thickness=6,
                             ends=["round","point"]))
        at = lambda y: np.ptp(q[abs(q[:,1]-y)<1.5][:,0])
        self.assertAlmostEqual(at(40),20,delta=1)
        self.assertLess(at(78),4)
        self.assertLess(np.ptp(q[:,2]),6.5)
        np.testing.assert_allclose(np.linalg.norm(frame["normal"],axis=1),1,atol=1e-6)
        # No holes wider than the splats can cover, including the closed ends.
        self.assertLess(cKDTree(q).query(q,k=4)[0][:,-1].max(),2.2)
        self.assertLess(abs(q[:,1].min()),.6)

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
