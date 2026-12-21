from pathlib import Path
import json
import tempfile
import unittest
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT/"skills/gs-outfit-modeling"
sys.path.insert(0,str(SKILL/"scripts"))
import outfit
import character_layers


class DirectOutfitTest(unittest.TestCase):
    def test_wardrobe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            body = root/"body"
            character_layers.build(ROOT/"skills/gs-character-modeling/examples/wardrobe/design.json",
                                   body,base_only=True)
            m,original = outfit.load(body)
            for example in ("coat","pleated"):
                dest = root/example
                outfit.build(body,SKILL/"examples"/(example+".json"),dest)
                result,blocks = outfit.load(dest)
                for k in m["wardrobe"]["base"]:
                    np.testing.assert_array_equal(blocks[k],original[k])
                for k in result["wardrobe"]["garments"]:
                    np.testing.assert_allclose(np.linalg.norm(blocks[k][:,13:],axis=1),1,atol=1e-5)
                    self.assertTrue(np.isfinite(blocks[k]).all())
                review = outfit.read(dest/"review.json")
                self.assertEqual(review["status"],"visual_review_required")
                self.assertTrue(review["unmeasured"])
            pattern = outfit.read(SKILL/"examples/coat.json")
            pattern["inventory"].append("missing")
            outfit.write(root/"missing.json",pattern)
            with self.assertRaisesRegex(ValueError,"Missing inventory"):
                outfit.build(body,root/"missing.json",root/"bad")
            self.assertFalse((root/"bad").exists())

    def test_refit_keeps_painted_attributes(self):
        from refit import warp_parts
        cloud = np.ones((24,17),dtype="<f4")
        cloud[:,2] = np.linspace(0,1,24)
        blocks = {"dress":cloud}
        meta = dict(frame=[0,1,1],wardrobe=dict(base=["head"]),parts={"dress":{}})
        rule = dict(parts=["dress"],stations=[[0,1,1,0],[1,1.1,1.2,.1]])
        self.assertEqual(warp_parts(meta,blocks,[rule],{}),{"dress"})
        np.testing.assert_array_equal(blocks["dress"][:,3:],cloud[:,3:])
        np.testing.assert_allclose(blocks["dress"][0,:3],[1.1,1.2,-.1])
        with self.assertRaises(ValueError):
            warp_parts(meta,blocks,[dict(rule,parts=["head"])],{})

    def test_strip_and_opening(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.fromarray(np.array([[[255,0,0],[0,0,255]]]*2,dtype=np.uint8)).save(root/"d.png")
            patch = dict(image="d.png",rect=[0,0,1,1],rows=[[0,1,0,0],[1,1,0,1]])
            color = np.zeros((2,3))
            outfit.panel_strip(color,np.array([0,1]),np.array([.5,.5]),patch,root)
            np.testing.assert_allclose(color,[[0,0,1],[1,0,0]])
        item = dict(profile=[[0,1,1],[1,1,1]],fit="flare",ease=0,
                    arc_rows=[[0,0,360],[1,90,270]])
        body = np.array([[0,v,0] for v in np.linspace(0,1,100)])
        surface = outfit.surface(item,(np.zeros(3),np.eye(3),1,body),.01,2,None,{})
        np.testing.assert_allclose(surface(np.zeros(2),np.array([0.,1.])),[[0,0,1],[1,1,0]],atol=1e-6)

    def test_clearance(self):
        guide = np.array([0.,1.])
        profile = outfit.PchipInterpolator(guide,[[0,0,1,1]]*2)
        p = np.array([[1.5,.6,.1],[1.1,.2,.3]])
        _,check = outfit.clear_profile(profile,guide,p,{},2,.01)
        self.assertEqual(check["before"],2)
        self.assertEqual(check["after"],0)

    def test_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"mask.png"
            ref = np.zeros((64,64),np.uint8)
            ref[10:50,10:40] = 255
            Image.fromarray(ref).save(path)
            y,x = np.nonzero(ref)
            pts = np.c_[x,y,x]
            def score(p):
                return outfit.compare_mask(path,p,[0,0,64,64],.5,path.with_name("overlay.png"))
            self.assertEqual(score(pts)["iou"],1.)
            self.assertGreater(score(pts+[6,0,0])["offset"],.03)
