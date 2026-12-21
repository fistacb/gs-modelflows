import unittest
import numpy as np
from shared.geometry import Profile
from shared.character_shapes import generate


class CollarTest(unittest.TestCase):
    def test_collar_styles(self):
        for scale in (1,1.6):
            def profile(rows):
                return Profile(dict(id="part",sections=np.array(rows)*scale))
            hosts = {"neck":profile([[0,0,6,5,-4],[10,0,6,6,-5],[22,0,7,7,-6]]),
                     "torso":profile([[15,0,9,8,-7],[30,0,27,18,-15],[75,0,25,16,-14]])}
            def build(style):
                item = dict(kind="collar",neck="neck",host="torso",color="ffeedd",
                            style=style,gem="3097ab")
                return generate(item,[],scale,None,hosts,None)
            signatures = []
            for style in ("round","stand","frill","sailor"):
                xyz,colors,front,paint = build(style)
                self.assertEqual(colors.shape,xyz.shape)
                self.assertTrue(np.isfinite(xyz).all())
                self.assertTrue(((colors>=0)&(colors<=255)).all())
                self.assertFalse(paint.any())
                self.assertLess(xyz[:,0].min(),-6*scale)
                self.assertGreater(xyz[:,0].max(),6*scale)
                signatures.append(tuple(xyz.max(0)))
            self.assertEqual(len(set(signatures)),4)
            with self.assertRaises(ValueError):
                build("unknown")
