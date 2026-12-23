"""Enlarged drawings, and drawn details that the model does not have."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"skills/gs-character-rig/scripts")]
import wardrobe
from shared.closeup import fit, missing


def face(marks):
    """A shaded disc with short dark lines, 220 pixels wide."""
    y,x = np.mgrid[:220,:220]
    image = np.repeat((210-.2*x)[:,:,None],3,2)
    for cx,cy in marks:
        image[(abs(x-cx)<14)&(abs(y-cy)<2)] = 40
    return image,np.hypot(x-110,y-110)<100


class Closeup(unittest.TestCase):
    def test_fit(self):
        k,move,off = fit([[[10,20],[130,50]],[[30,20],[190,50]],[[20,60],[160,170]]])
        self.assertAlmostEqual(k,3)
        np.testing.assert_allclose(k*np.array([10,20])+move,[130,50],atol=1e-6)
        self.assertLess(off.max(),1e-6)
        off = fit([[[10,20],[130,50]],[[30,20],[190,50]],[[20,60],[160,200]]])[2]
        self.assertGreater(off.max(),1.5)          # a misread point shows up
        for bad in ([[[1,2],[3,4]]],[[[1,2],[3,4]],[[1,2],[5,6]]],[[[0,0],[9,9]],[[9,9],[0,0]]]):
            with self.assertRaises(ValueError):
                fit(bad)

    def test_missing(self):
        marks = [(70,90),(150,90),(110,150)]
        drawing,mask = face(marks)
        same = face([(x+3,y+2) for x,y in marks])[0]-25       # moved a little and darker
        self.assertEqual(missing(drawing,same,mask),[])
        found = missing(drawing,face(marks[:2])[0],mask)
        self.assertTrue(found)
        self.assertLess(np.hypot(found[0][0]-110,found[0][1]-150),25)

    def test_paths_move_with_the_part(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"new").mkdir()
            part = {"front":{"image":"big.png","match":[[[0,0],[0,0]],[[9,9],[27,27]]]}}
            before = part["front"]
            wardrobe.relocate(part,root,root/"new")
            self.assertEqual(part["front"]["image"],"../big.png")
            self.assertEqual(part["front"]["match"],before["match"])
            self.assertEqual(before["image"],"big.png")       # the source design stays as it was


if __name__=="__main__":
    unittest.main()
