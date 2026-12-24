import unittest
import numpy as np
from shared.geometry import Profile
from shared.surfaces import finish


class SurfaceTest(unittest.TestCase):
    def test_profiles(self):
        p = dict(id="head", sections=[[0,0,2,2,-2],[40,0,40,30,-30],[80,0,2,2,-2]])
        host = Profile(p)
        xyz,_ = host.rings(1,np.random.default_rng(42))
        cfg = dict(surface="yarn",step=1,seed="bear")
        a,b = xyz.copy(),xyz.copy()
        gain = finish(cfg,p,a,1,host)
        np.testing.assert_array_equal(gain,finish(cfg,p,b,1,host))
        np.testing.assert_array_equal(a,b)
        self.assertTrue(np.isfinite(a).all())
        self.assertGreater(gain.std(),.1)
        self.assertGreater(np.linalg.norm(a-xyz,axis=1).max(),.5)
        self.assertIsNone(finish(cfg,dict(p,surface="plain"),b,1,host))
        np.testing.assert_array_equal(a,b)
        with self.assertRaises(ValueError):
            finish(cfg,p,b,2,host)

    def test_gem(self):
        p = dict(id="head", sections=[[0,0,2,2,-2],[40,0,40,30,-30],[80,0,2,2,-2]])
        host = Profile(p)
        q,_ = host.rings(2,np.random.default_rng(0))
        for part,profile in [(p,host),(dict(id="ear",radii=[40,40,30],center=[0,40,0]),None)]:
            a,b = q.copy(),q.copy()
            tint = finish({"surface":"gem"},part,a,2,profile)
            self.assertEqual(tint.shape,q.shape)
            self.assertTrue(np.isfinite(tint).all())
            self.assertFalse(np.allclose(q,a))
            np.testing.assert_array_equal(tint,finish({"surface":"gem"},part,b,2,profile))
            np.testing.assert_array_equal(a,b)
            with self.assertRaises(ValueError):
                finish({"surface":{"type":"gem","cuts":1}},part,b,2,profile)

    def test_oval(self):
        xyz = np.array([[10.,0,0],[0,10,0],[0,0,10],[0,0,-10]])
        p = dict(id="ear",radii=[10]*3,center=[0]*3,rotate=[0,0,30])
        a = xyz.copy()
        self.assertIsNone(finish({"surface":"anime"},p,a,1))
        gain = finish({"surface":{"type":"anime","shade":1}},p,a,1)
        self.assertGreater(np.ptp(gain),0)
        np.testing.assert_array_equal(a,xyz)
        finish({"step":1,"surface":"yarn"},p,a,1)
        self.assertFalse(np.array_equal(a,xyz))


class Daylight(unittest.TestCase):
    def test_the_back_is_lit_like_the_front(self):
        from shared.surfaces import daylight
        way = np.random.default_rng(0).normal(size=(500,3)); way /= np.linalg.norm(way,axis=1)[:,None]
        np.testing.assert_allclose(daylight(way),daylight(way*[1,1,-1]))
        # Seen from the front nothing changes, and undersides stay in shadow on both sides.
        front = way[way[:,2]>0]
        np.testing.assert_allclose(daylight(front),front@np.array([-.42,-.68,.6]))
        self.assertLess(daylight(np.array([[0,1,.0],[0,.9,-.44]])).max(),0)
