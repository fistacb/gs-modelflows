import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT/"skills/gs-character-modeling"
with patch.object(sys,"path",[str(SKILL/"scripts"),*sys.path]):
    import tailor
from shared.outfits import sleeve_clearance


class Tailoring(unittest.TestCase):
    def test_axes(self):
        p = np.array([[.1,-.25,.6]])
        np.testing.assert_allclose(tailor.xyz(p,[300,500,400]),[[340,260,100]])

    def test_sleeve_rotates_around_joint(self):
        arm = dict(start=[0,0],end=[10,0],length=10)
        target = dict(start=[1,2],end=[1,22],length=20,width=2,depth=2)
        pts = np.array([[0.,-2,-1],[0,2,1],[10,-2,-1],[10,2,1]])
        out,_ = tailor.sleeve(pts,arm,target,6)
        np.testing.assert_allclose(out[:2].mean(0),[1,2,0])
        np.testing.assert_allclose(out[2:].mean(0),[1,22,0])
        self.assertAlmostEqual(np.ptp(out[:,0]),6)

    def test_supported_corner(self):
        x,y = np.meshgrid(np.arange(7.),np.arange(7.))
        front = np.c_[x.ravel(),y.ravel(),y.ravel()+1]
        host = np.vstack([front,front-[0,0,10]])
        bag = np.array([[2.,0,4],[2,6,4],[4,6,4]])
        record = tailor.seat(bag,host,2,.1,.3)
        self.assertGreater(record["shift"],0)
        self.assertEqual(record["remaining"],0)
        self.assertGreaterEqual(bag[1,2],7.1)
        with self.assertRaises(ValueError):
            tailor.seat(bag+30,host,2,.1)

    def test_contact_only(self):
        skirt = np.array([[1.,0,z] for z in np.linspace(0,1,100)]+[[-1.,0,0]])
        sleeve = np.array([[.9,0,.5],[2.,0,.5],[.9,0,2]])
        self.assertGreater(sleeve_clearance(skirt,sleeve,0,True),0)
        np.testing.assert_allclose(sleeve,[[1,0,.5],[2,0,.5],[.9,0,2]])

    def test_rejected_outline_has_no_model(self):
        # A bad independent reference measurement must stop output.
        work = ROOT/"work"
        work.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            src = Path(tmp)/"dress"
            out = Path(tmp)/"rejected"
            with patch.object(tailor.character_layers,"preview"):
                tailor.character_layers.build(SKILL/"examples/wardrobe/design.json",src)
            pattern = dict(name="sample",shells=["bodice","belt","dress_hem"],belt="belt",
                           sleeves={"puff_R":17,"puff_L":17},attachments={"collar":{}},
                           sections=[[0,25,20],[20,32,24],[30,27,21],[60,55,36]],
                           checks=[[30,500]],chest_start=20,waist_y=30,ease=1.12,
                           max_ease=1.8,tolerance=.1)
            with self.assertRaisesRegex(ValueError,"Pattern review"):
                tailor.fit(src,src,pattern,out)
            self.assertIn("width@30",json.loads((out/"fit.json").read_text())["review"])
            self.assertFalse((out/"static.ply").exists())
