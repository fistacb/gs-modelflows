import unittest
import numpy as np
from shared.fidelity import unfinished
from shared.outline import outline, places, seen_from_behind


def wall(boxes):
    """Flat walls of splats in design pixels: (x0, y0, x1, y1), in a frame of 100 high standing on y 110."""
    q,parts,n = [],{},0
    for name,(a,b,c,d) in boxes.items():
        v,u = np.mgrid[b:d,a:c]
        p = np.zeros((v.size,17),np.float32)
        p[:,0],p[:,2] = (u.ravel()+.5-50)/100,(110-v.ravel()-.5)/100
        p[:,9],p[:,10:13],p[:,13] = 4,np.log(.006),1
        q.append(p); parts[name] = dict(start=n,stop=n+len(p)); n += len(p)
    return np.concatenate(q),parts


class Outline(unittest.TestCase):
    def setUp(self):
        self.sheet = np.zeros((120,220,4),np.uint8)
        self.sheet[10:110,30:70] = 255        # body, front
        self.sheet[60:110,70:90] = 255        # a hem that hangs lower on one side
        self.sheet[10:110,130:170] = 255      # body, back
        self.cfg = dict(frame=[50,110,100],parts=[dict(id="body"),dict(id="hem")],
                        reference=dict(sheet="s",front=dict(origin=50,crop=[0,0,110,120]),back=dict(origin=150,crop=[110,0,220,120])))
        self.load = lambda name,mode: self.sheet

    def test_a_matching_figure_has_no_places(self):
        q,parts = wall(dict(body=(30,10,70,110),hem=(70,60,90,110)))
        found = outline(q,self.cfg,parts,self.load)
        self.assertEqual(found["front"]["places"],[])
        # The back drawing lacks the hem that the front shows. No model can satisfy both.
        self.assertEqual(found["back"]["places"],[])

    def test_parts_that_miss_the_drawing_are_named(self):
        q,parts = wall(dict(body=(15,10,70,110),hem=(70,60,76,110)))
        found = outline(q,self.cfg,parts,self.load)["front"]["places"]
        self.assertEqual({(f["part"],f["kind"]) for f in found},{("body","too much"),("hem","short")})
        ends = {f["part"]:f["edges"] for f in found}
        # The hem ends at 76 and is drawn to 90, in the numbers of the design.
        self.assertEqual(ends["hem"]["edge"],"x")
        for y,model,drawing in ends["hem"]["rows"]:
            self.assertAlmostEqual(model,76,delta=2)
            self.assertAlmostEqual(drawing,90,delta=2)
        steps = {s["step"]:s["why"] for s in unfinished(self.cfg,dict(outline=dict(front=dict(limit=4,places=found))))}
        self.assertIn("too much",steps["body"])
        self.assertIn("short",steps["hem"])

    def test_thin_differences_do_not_count(self):
        want = np.zeros((60,60),bool); want[10:50,10:50] = True
        have = np.roll(want,2,1)
        self.assertEqual(places(want,have,np.where(have,0,-1),["a"],6),[])

    def test_the_back_is_the_front_turned_around(self):
        mask = np.zeros((20,40),bool); mask[:,25:30] = True
        turned = seen_from_behind((mask,(0,0)),dict(origin=20),dict(origin=60),(20,40),(40,0))
        self.assertEqual(np.flatnonzero(turned[5]).tolist(),[10+k for k in range(1,6)])


if __name__ == "__main__":
    unittest.main()
