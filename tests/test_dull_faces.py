import unittest

import numpy as np
from shared.surfaces import dull_faces


def cloud(ink):
    """A round head of one color, in model axes: the front is at small depth, the third axis is up."""
    way = np.random.default_rng(1).normal(size=(4000,3))
    way /= np.linalg.norm(way,axis=1,keepdims=True)
    out = np.zeros((4000,17),np.float32)
    out[:,:3] = way
    out[:,6:9] = (np.asarray(ink)/255-.5)/.28209479
    return out


class DullFaces(unittest.TestCase):
    PARTS = dict(head=dict(start=0,stop=4000))

    def run_on(self, ink, **extra):
        item = dict(dict(id="head",color="feede3",face=dict(marks=1)),**extra)
        return dull_faces(dict(parts=[item]),self.PARTS,cloud(ink))

    def test_reports_only_a_visible_difference(self):
        self.assertEqual(self.run_on([254,237,227]),[])
        self.assertEqual(self.run_on([252,234,223]),[])
        (name,given,shown,share), = self.run_on([247,224,214])
        self.assertEqual((name,given,shown),("head","feede3","f7e0d6"))
        self.assertEqual(share,1)

    def test_only_plain_painted_faces_count(self):
        dark = [200,150,140]
        self.assertEqual(self.run_on(dark,kind="strand"),[])
        self.assertEqual(self.run_on(dark,face=False),[])
        self.assertEqual(self.run_on(dark,gradient=[[0,"feede3"],[1,"c89080"]]),[])


if __name__ == "__main__":
    unittest.main()
