import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"skills/gs-outfit-modeling/scripts"))
import drawing


class DrawingTests(unittest.TestCase):
    def test_width(self):
        guides = dict(g=dict(anchors=dict(top=0,waist=100),seam="waist",span=40))
        body = dict(top=0,chest=dict(y=40),waist=dict(width=20,depth=16,y=100),
                    limbs={k:dict(end=[0,y]) for k,y in [("thigh_L",200),("shin_L",300)]})
        for freedom,hem in ((0,2),(1,3)):
            p = dict(host="chest",draft=dict(guide="g",bands=[[100,0,40],[150,0,80]],
                    freedom=freedom,repeat=dict(visible=7,relief=4,swing=5)))
            drawing.draft(p,guides,body)
            self.assertEqual(p["profile"][0][1],1)
            self.assertEqual(p["profile"][1][1],hem)
            self.assertEqual(p["pleats"],dict(count=14,depth=.05,wave=.05))

    def test_overlap(self):
        a = dict(id="a",fit="flare",profile=[[0,1,1],[1,2,2]])
        b = dict(id="b",fit="flare",profile=[[.8,2,2],[1.3,3,3]],sewn_under="a")
        drawing.nest([b,a],.01)
        self.assertLess(b["profile"][0][1],1.8)
        self.assertEqual(b["profile"][-1],[1.3,3,3])
        a["sewn_under"]="b"
        b["sewn_under"]="a"
        with self.assertRaises(ValueError):
            drawing.nest([a,b],.01)
