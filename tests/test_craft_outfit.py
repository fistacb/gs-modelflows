import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"skills/gs-outfit-modeling/scripts"))
import craft


class CraftTests(unittest.TestCase):
    def test_return_and_side(self):
        front = dict(mask=np.ones((32,40),bool),rgb=np.full((32,40,3),140.))
        for kind in ("loop","gusset"):
            xyz,color = craft.relief(front,dict(construction=kind,depth_ratio=.35,
                                               edge_color="dbab62",loop_end=.5))
            self.assertTrue(np.isfinite(xyz).all())
            self.assertEqual(xyz.shape,color.shape)
            self.assertGreater(np.ptp(xyz[:,2]),8)
            self.assertGreater(len(xyz),2*32*40)
            np.testing.assert_array_equal(xyz[:1280,:2],xyz[1280:2560,:2])

    def test_socket_and_hardware(self):
        a = np.zeros((101,17))
        a[:,2] = np.linspace(0,1,101)
        dest = np.array([[.2,0.,0.]])
        piece = a[:3].copy()
        report = craft.link(a,dest,dict(socket=[.5,.5,0]),[0,0,1],[piece])
        self.assertLess(report["nearest"],.01)
        self.assertGreater(piece[0,0],.19)
        self.assertEqual(a[-1,0],0)
        np.testing.assert_allclose(np.diff(piece[:,2]),.01)
        self.assertEqual(np.ptp(piece[:,0]),0)
