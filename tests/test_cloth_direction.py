import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).parents[1]/"skills/gs-character-rig/scripts"))

import wardrobe
from shared.cloth import cloth
from shared.geometry import Profile


def hang(**extra):
    item = dict(id="sleeve",color="808080",thickness=2,**extra)
    profile = Profile(dict(id="sleeve",sections=[[0,50,20,20,-20],[20,50,20,20,-20],[40,50,20,20,-20]]))
    q,_,_,paint,_,_ = cloth(item,profile,1.5)
    return q[paint]


class TestClothDirection(unittest.TestCase):
    def test_facing_turns_the_short_side_of_the_hem(self):
        hem = [[0,0],[180,60]]
        for facing,axis,sign in ((0,2,1),(90,0,1),(-90,0,-1)):
            q = hang(hem=hem,facing=facing)
            low = q[q[:,1]>90]                              # only the long side reaches this far
            self.assertGreater(len(low),10)
            middle = 50 if axis==0 else 0
            self.assertTrue(((low[:,axis]-middle)*sign<0).all(),facing)

    def test_each_side_can_have_its_own_hem(self):
        q = hang(hem=[[-180,0],[-90,0],[0,0],[90,60],[180,0]])
        self.assertGreater(q[q[:,0]>65,1].max(),95)
        self.assertLess(q[q[:,0]<35,1].max(),50)
        # The same numbers on both sides reach the same depth on both, as with 0..180.
        for hem in ([[-180,9],[-90,30],[0,0],[90,30],[180,9]],[[0,0],[90,30],[180,9]]):
            q = hang(hem=hem)
            for side in (q[q[:,0]>69],q[q[:,0]<31]):
                self.assertAlmostEqual(side[:,1].max(),70,delta=.5)
        with self.assertRaises(ValueError):
            hang(hem=[[-180,0],[0,0],[180,5]])

    def test_dense_adds_columns_only_where_asked(self):
        even,dense = hang(),hang(dense=[[0,4],[20,4],[40,1],[180,1]])
        front = lambda q: (np.abs(np.degrees(np.arctan2(q[:,0]-50,q[:,2])))<15).sum()
        back = lambda q: (np.abs(np.degrees(np.arctan2(q[:,0]-50,q[:,2])))>150).sum()
        self.assertGreater(front(dense),3*front(even))
        self.assertLess(back(dense),1.25*back(even))
        with self.assertRaises(ValueError):
            hang(dense=.5)

    def test_opened_counts_real_gaps(self):
        x,y = (v.ravel().astype(float) for v in np.meshgrid(np.arange(40),np.arange(10)))
        base = np.zeros((len(x),17)); base[:,0],base[:,2] = x,y; base[:,10:13] = np.log(.77)
        weights = np.zeros((len(x),2)); weights[:,0] = np.clip((25-x)/10,0,1); weights[:,1] = 1-weights[:,0]
        r = SimpleNamespace(base=base,weights=weights,rig=dict(parts=dict(skirt=dict(start=0,stop=len(x)))))
        pull = lambda far: base[:,:3]+np.c_[weights[:,1]*far,0*x,0*x]
        sheet = wardrobe.threads(base[:,:3],r,["skirt"])
        self.assertLess(wardrobe.opened(pull(5),sheet)["skirt"],.01)
        self.assertGreater(wardrobe.opened(pull(40),sheet)["skirt"],.2)
        # Larger splats on the same points stay closed.
        base[:,10:13] = np.log(2.5)
        self.assertEqual(wardrobe.opened(pull(40),wardrobe.threads(base[:,:3],r,["skirt"]))["skirt"],0)
        # A stiff part shares two bones evenly. It keeps its shape, so it is no cloth, even where its splats are sparse.
        base[:,10:13] = np.log(.2); weights[:] = .5
        self.assertEqual(wardrobe.threads(base[:,:3],r,["skirt"]),[])


if __name__=="__main__":
    unittest.main()
