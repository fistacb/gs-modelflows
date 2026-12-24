import unittest
import numpy as np
from shared.fidelity import fidelity, unfinished


def wall(colors, y=0.):
    """A flat wall of splats, one per pixel, 80 wide and 100 high."""
    h,w,_ = colors.shape
    v,u = np.mgrid[:h,:w]
    q = np.zeros((h*w,17),np.float32)
    q[:,0],q[:,1],q[:,2] = (u.ravel()+.5-w/2)/100,y,(110-v.ravel()-10.5)/100
    q[:,6:9] = (colors.reshape(-1,3)/255-.5)/.28209479
    q[:,9],q[:,10:13],q[:,13] = 4,np.log(.006),1
    return q


class Fidelity(unittest.TestCase):
    def setUp(self):
        self.cloth = np.full((100,80,3),150.)
        self.cloth[::8] = self.cloth[1::8] = 40
        self.sheet = np.zeros((120,100,4),np.uint8)
        self.sheet[10:110,10:90] = np.dstack([self.cloth,np.full((100,80),255)])
        self.cfg = dict(frame=[50,110,100],parts=[dict(id="cloth",color="969696")],reference=dict(sheet="s",front=dict(origin=50)))

    def check(self, colors):
        q = wall(colors)
        return fidelity(q,self.cfg,{"cloth":dict(start=0,stop=len(q))},lambda name,mode: self.sheet)

    def test_plain_part_is_named(self):
        found = self.check(np.full((100,80,3),130.))
        self.assertEqual([f["part"] for f in found["front"]["blank"]],["cloth"])
        steps = unfinished(self.cfg,dict(fidelity=found))
        self.assertIn("cloth",[s["step"] for s in steps])

    def test_drawn_part_passes(self):
        found = self.check(self.cloth)
        self.assertEqual(found["front"]["blank"],[])
        self.assertGreater(found["front"]["shows"],.6)

    def test_approval_needs_a_reason(self):
        found = self.check(np.full((100,80,3),130.))
        review = dict(fidelity=found,face_guessed=["head"])
        ok = dict(self.cfg,approved={"cloth":"plain on purpose","head":"simple head","reference.side":"front only","reference.back":"front only"})
        self.assertEqual(unfinished(ok,review),[])
        with self.assertRaises(ValueError):
            unfinished(dict(self.cfg,approved={"cloth":""}),review)

    def test_hair_without_a_measured_mass_is_unfinished(self):
        hair = dict(id="bangs",kind="strand",bone="head",host=["head"],locks=[{}]*6,color="969696")
        cfg = dict(self.cfg,parts=[hair])
        self.assertIn("reference.masses",[s["step"] for s in unfinished(cfg,{})])
        cfg["reference"] = dict(cfg["reference"],masses={"hair":{"parts":["bangs"],"front":"m"}})
        steps = lambda share: [s["step"] for s in unfinished(cfg,dict(masses={"hair":{"front":{"overlap":share}}}))]
        self.assertIn("reference.masses.hair.front",steps(.4))
        self.assertNotIn("reference.masses.hair.front",steps(.7))


if __name__ == "__main__":
    unittest.main()
