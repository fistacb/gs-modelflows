import unittest

import numpy as np
from shared.character_shapes import generate
from shared.geometry import Profile


def build(**item):
    item = dict(dict(id="x",color="a03040",kind="strand"),**item)
    q,_,_,_,frame = generate(item,None,1,np.random.default_rng(1),{},lambda rows: rows)
    return q,frame


class Ornaments(unittest.TestCase):
    def test_rose_has_the_measured_size_and_faces_its_way(self):
        q,frame = build(rose=dict(center=[10,20,5],radius=30,petals=[6,5,4]))
        self.assertEqual(frame["lock"].max()+1,6+5+4+1)
        self.assertLess(abs(np.ptp(q[:,0])/2-30),4)
        self.assertLess(abs(np.median(q[:,0])-10),3)
        # The bud stands in front of the outer petals.
        out = np.hypot(q[:,0]-10,q[:,1]-20)
        self.assertGreater(q[out<6,2].max(),q[out>27,2].max())
        side,_ = build(rose=dict(center=[0,0,0],radius=30,petals=[6,5,4],face=[1,0,0]))
        self.assertGreater(np.ptp(side[:,2]),np.ptp(side[:,0]))

    def test_braid_alternates_and_keeps_its_width(self):
        q,frame = build(width=20,braid=dict(path=[[0,0,0],[0,120,0]]))
        self.assertLess(abs(np.ptp(q[:,0])-20),6)
        middle = [np.sign(q[frame["lock"]==k,0].mean()) for k in range(frame["lock"].max()+1)]
        self.assertTrue(all(a!=b for a,b in zip(middle,middle[1:])))
        # No gap along the middle.
        level = np.unique(np.round(q[abs(q[:,0])<2,1]/3))
        self.assertLessEqual(np.diff(level).max(),1)

    def test_braid_lies_on_a_host(self):
        hosts = {"ball":Profile(dict(sections=[[0,0,20,20,-20],[30,0,40,40,-40],[60,0,20,20,-20]]))}
        item = dict(id="x",color="a03040",kind="strand",width=10,braid=dict(host="ball",side="back",path=[[-25,30],[0,34],[25,30]]))
        q = generate(item,None,1,np.random.default_rng(1),hosts,lambda rows: rows)[0]
        self.assertLess(np.median(q[:,2]),-25)

    def test_wrong_fields(self):
        for bad in (dict(rose=dict(center=[0,0,0])),dict(rose=dict(center=[0,0,0],radius=9,petals=[2])),
                    dict(width=9,braid=dict(face=[0,0,1])),dict(width=9,braid=dict(path=[[0,0,0],[0,9,0]],taper=0))):
            with self.assertRaises(ValueError):
                build(**bad)


if __name__ == "__main__":
    unittest.main()
