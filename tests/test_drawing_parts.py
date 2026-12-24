import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.drawing_parts import divide, read, strangers, trace, upright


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
        tone = {k:sum(bytes.fromhex(parts["coat"][k]["front"])) for k in ("color","lit")}
        self.assertGreater(tone["lit"],tone["color"])
        self.assertLess(tone["lit"],tone["color"]+20)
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

    def test_a_leaning_solid_is_measured_upright(self):
        # A drum, 60 wide, 40 deep and 50 high with a brim along its lower end, leaning back by 30 degrees.
        a = np.radians(30)
        y,x = np.mgrid[:160,:160]
        dy,dz = y-90,x-80
        v,w = dy*np.cos(a)+dz*np.sin(a),-dy*np.sin(a)+dz*np.cos(a)
        side = np.where((abs(w)<=20)&(v>=-40)&(v<=10),1+(v>4),0)
        high = 90+np.array([-40,10])*np.cos(a)
        front = np.where((abs(x-80)<=30)&(y>=high[0])&(y<=high[1]),1+(y>high[1]-5),0)
        views = {k:dict(strokes=dict(drum=[],brim=[])) for k in ("front","side")}
        views["side"].update(origin=80,facing=1)
        out = upright(dict(front=front,side=side),views,["drum","brim"],"brim")
        rows = np.array(out["rows"])
        self.assertAlmostEqual(out["rotate"]["degrees"][0],30,delta=1.5)
        self.assertAlmostEqual(np.ptp(rows[:,0]),50,delta=2)
        middle = rows[(rows[:,0]>rows[0,0]+5)&(rows[:,0]<rows[-1,0]-5)] if len(rows)>3 else rows
        self.assertTrue(np.allclose(middle[:,4]-middle[:,3],40,atol=2.5))
        self.assertTrue(np.allclose(middle[:,2]-middle[:,1],60,atol=2))

    def test_a_stroke_off_the_figure_is_refused(self):
        image,solid = drawing()
        with self.assertRaisesRegex(ValueError,"hat"):
            divide(image,solid,dict(FRONT,hat=[[[5,5],[10,5]]]))


class Trace(unittest.TestCase):
    def test_width_and_center_come_from_the_area(self):
        yy,xx = np.mgrid[:120,:80]
        mask = abs(xx-40)<=8
        # The line is drawn 3 pixels beside the middle.
        path,width = trace(mask,[[43,5],[43,60],[43,115]])
        self.assertLess(abs(path[:,0]-40).max(),1)
        self.assertLess(abs(width[:5]-17).max(),1.5)

    def test_runs_below_a_neighbour_but_not_over_the_background(self):
        yy,xx = np.mgrid[:120,:80]
        mask,beside = abs(xx-40)<=8,(xx>48)&(xx<70)
        alone,_ = trace(mask,[[40,5],[40,115]])
        path,width = trace(mask,[[40,5],[40,115]],beside=beside)
        self.assertGreater((path[:,0]+width/2).min(),50)
        self.assertLess(abs(path[:,0]-width/2-31.5).max(),1)

    def test_tip_never_grows(self):
        yy,xx = np.mgrid[:120,:80]
        mask = abs(xx-40)<=np.where(yy<90,8-yy/15,20)
        _,width = trace(mask,[[40,2],[40,117]],12)
        self.assertLessEqual(width[-1],width[8]+.1)
        with self.assertRaises(ValueError):
            trace(mask,[[40,2]])


if __name__ == "__main__":
    unittest.main()
