import unittest
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"skills/gs-outfit-modeling/scripts"))
from fit_rules import contact_shift, tolerances, ratios
from craft import measured_bands


class PolicyTests(unittest.TestCase):
    def test_contact(self):
        self.assertEqual(contact_shift([1,3,8],{"compression":1},"drawing"),7)
        self.assertAlmostEqual(contact_shift([0,10],{},"rigid"),10)
        with self.assertRaises(ValueError):
            contact_shift([1],{"compression":-1},"rigid")

    def test_limits(self):
        r = dict(iou=.85,size_error=0,offset=0,outside=0)
        self.assertGreater(max(ratios(r,tolerances({}))),1)
        self.assertLess(max(ratios(r,tolerances({},dict(min_iou=.8)))),1)
        r["outside"] = .001
        self.assertGreater(max(ratios(r,tolerances({},dict(min_iou=.8)))),1)

    def test_seam_scale(self):
        def sample(scale):
            a = np.arange(1,10)*scale
            pts = np.array([[0,0],[4,0],[5,0]])*scale
            high,*_ = measured_bands(dict(offset=[0,0],mask=None),dict(seam=pts),
                                      a,a,12*scale,None,a+.5,"gusset")
            return high/scale
        np.testing.assert_allclose(sample(1),sample(3))
        self.assertEqual(sample(1).argmax(),3)

    def test_asymmetric_knot(self):
        y,x = np.indices((32,40)).reshape(2,-1)
        marks = dict(knot=[6,2,12,12],loop_bottom=15,band_thickness=1)
        hi,lo,*_ = measured_bands(dict(offset=[0,0],mask=np.ones((32,40))),
            marks,x,y,10,x==0,x,"loop")
        self.assertEqual((hi-lo).reshape(32,40)[6,9],10)
        self.assertTrue((hi>lo).all())
