import sys
from pathlib import Path
import unittest
import tempfile
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"skills/gs-outfit-modeling/scripts"))
import measure_drawing as md
import outfit


class MeasureTests(unittest.TestCase):
    def test_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            im = np.full((24,24,3),255,np.uint8)
            im[2:22,6:18] = [130,60,90]
            im[9:15,3:21] = [130,60,90]
            rules = dict(test=dict(box=[0,0,24,24],place=[0,0,18,20,0],depth_ratio=.5))
            report = md.measure(Image.fromarray(im),rules,root,root/"out")
            self.assertEqual(report["test"]["iou"],1)
            p = dict(profile=[[0,1,1],[1,1,1]])
            md.apply(p,dict(region="test"),report,root/"out")
            self.assertAlmostEqual(p["profile"][10][1],1.5)
            self.assertEqual(p["profile"][0][1],1)

    def test_asymmetric_body(self):
        body = np.array([[i,j,k] for i in [-1,1] for j in range(101) for k in [-4,8]])
        panel = dict(profile=[[0,1,1],[1,1,1]],fit="flare",
                     body_depth=dict(front=.1,back=.05,thickness=.01))
        curve,_ = outfit.sample_profile(panel,body,100,1,20)
        _,mid,_,depth = curve(.5)
        self.assertAlmostEqual(mid-depth,-5.2)
        self.assertAlmostEqual(mid+depth,10.2)
        panel["body_depth"]["volume"] = True
        _,mid,_,depth = outfit.sample_profile(panel,body,100,1,20)[0](.5)
        self.assertLessEqual(mid-depth,-10)
        self.assertGreaterEqual(mid+depth,10.2)
