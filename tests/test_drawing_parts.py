import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.drawing_parts import divide, read, strangers


def drawing():
    """A blue coat over grey legs, with a brown bag hiding the coat's right edge from y 40 to 60."""
    a = np.full((140,120,3),255,np.uint8)
    solid = np.zeros((140,120),bool)
    def box(l,t,r,b,color):
        a[t:b,l:r] = color
        solid[t:b,l:r] = True
    box(40,90,80,130,(90,90,95))
    for y in range(20,90):
        w = 20+(y-20)//4
        box(60-w,y,60+w,y+1,(60,90,150))
    box(80,40,110,60,(120,70,40))
    rng = np.random.default_rng(0)
    return np.clip(a+rng.normal(0,3,a.shape),0,255).astype(np.uint8),solid


FRONT = dict(coat=[[[60,30],[60,80]]],legs=[[[60,100],[60,120]]],bag=[[[95,45],[95,55]]])


class DrawingParts(unittest.TestCase):
    def test_parts_end_at_color_edges(self):
        image,solid = drawing()
        label = divide(image,solid,FRONT)
        self.assertEqual(label[0,0],0)
        self.assertGreater((label[95:128,42:78]==2).mean(),.98)
        self.assertGreater((label[42:58,83:108]==3).mean(),.98)
        self.assertGreater((label[62:87,45:75]==1).mean(),.98)

    def test_rows_bridge_an_edge_below_another_part(self):
        image,solid = drawing()
        _,parts = read(image,dict(front=solid),dict(front=dict(strokes=FRONT)))
        rows = np.array(parts["coat"]["rows"])
        for y in (30,50,80):
            half = 20+(y-20)//4
            self.assertAlmostEqual(np.interp(y,rows[:,0],rows[:,1]),60-half,delta=2)
            self.assertAlmostEqual(np.interp(y,rows[:,0],rows[:,2]),60+half,delta=2)
        self.assertTrue(any(h["by"]=="bag" and h["side"]=="right" for h in parts["coat"]["hidden"]["front"]))

    def test_side_view_gives_depth(self):
        image,solid = drawing()
        views = dict(front=dict(strokes=FRONT),side=dict(strokes=dict(legs=FRONT["legs"],coat=FRONT["coat"],bag=FRONT["bag"]),origin=50,facing=-1))
        _,parts = read(image,dict(front=solid,side=solid),views)
        self.assertTrue(np.allclose(np.array(parts["legs"]["rows"])[:,3:],[-30,10],atol=2))

    def test_an_unmarked_part_is_reported(self):
        image,solid = drawing()
        marked = {k:v for k,v in FRONT.items() if k!="bag"}
        found = strangers(image,divide(image,solid,marked),marked)
        self.assertEqual([f["part"] for f in found],["coat"])
        self.assertTrue(80<found[0]["at"][0]<110 and 40<found[0]["at"][1]<60)
        self.assertEqual(strangers(image,divide(image,solid,FRONT),FRONT),[])

    def test_a_stroke_off_the_figure_is_refused(self):
        image,solid = drawing()
        with self.assertRaisesRegex(ValueError,"hat"):
            divide(image,solid,dict(FRONT,hat=[[[5,5],[10,5]]]))


if __name__ == "__main__":
    unittest.main()
