from pathlib import Path
import json
import unittest
import numpy as np
from shared.outfits import dress, covered, fitted
from shared.geometry import Profile


class OutfitTest(unittest.TestCase):
    def test_fit(self):
        path = Path(__file__).resolve().parents[1]/"skills/gs-character-modeling/examples/bell_dress.json"
        for width,height in [(40,60),(100,110)]:
            rows = [[y,0,width,-20,20] for y in (0,height/2,height)]
            cfg = dict(parts=[dict(id="torso",bone="chest",rows=rows)],
                       rig=dict(bindings={"torso":{"bones":["chest","spine"]}}))
            cover,profiles = dress(cfg,path,lambda p:p["rows"])
            coat = cover["torso"][0]
            row = coat["rows"][0]
            self.assertAlmostEqual(row[0],height*.13)
            self.assertAlmostEqual(row[2]-row[1],width*1.11)
            self.assertEqual(cfg["rig"]["bindings"]["bodice"],cfg["rig"]["bindings"]["torso"])
            self.assertEqual(profiles["bell_skirt"],"skirt")

    def test_opening(self):
        host = Profile(dict(id="coat",sections=[[y,0,12,12,-12] for y in [0,5,10]]))
        coat = dict(id="coat",cut=[[-2,0],[2,0],[2,10],[-2,10]])
        points = np.array([[0,5,10],[0,5,-10],[0,0,-10],[13,5,1],[5,5,7]])
        np.testing.assert_array_equal(covered(points,[coat],{"coat":host},1),
                                      [False,True,False,False,True])
        with self.assertRaises(ValueError):
            fitted([[0,-2,2,-2,2],[1,-2,2,-2,2]],[[0,1,1]] )

    def test_flare_reference(self):
        rows = [[0,-8,8,-5,5],[5,-10,10,-6,6],[10,-1,3,-2,2]]
        bands = [[.5,1,1],[1,1.5,2],[1.5,2,3]]
        out = fitted(rows,bands,.5)
        np.testing.assert_allclose(out[-1],[15,-19,21,-18,18])
        with self.assertRaises(ValueError):
            fitted(rows,bands,1.1)

    def test_skirt_contact(self):
        import sys
        from unittest.mock import patch
        with patch.object(sys,'path',['skills/gs-character-rig/scripts',*sys.path]):
            from rig import clear_skirts
        points = np.array([[x,y,z] for z in np.linspace(0,1,48)
                           for x,y in [(0,-1),(0,1),(1,0),(-1,0)]]+[[0,-.8,.2]])
        parts = dict(hem=dict(start=0,stop=192,bone='root',outfit_physics='skirt'),
                     leg=dict(start=192,stop=193,bone='thigh_L'))
        before = points.copy()
        clear_skirts(points,parts)
        np.testing.assert_array_equal(points,before)
        points[-1,1] = -1.3
        clear_skirts(points,parts)
        self.assertLess(points[40,1],-1.3)
        self.assertEqual(points[-1,1],-1.3)
        np.testing.assert_array_equal(points[188:192],before[188:192])

    def test_wearer_surface_and_folds(self):
        from shared.surfaces import pleat
        import tempfile
        cfg = dict(parts=[],outfit_surfaces={'cloth':dict(step=.5,surface='yarn')})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.json'
            path.write_text(json.dumps(dict(parts=[dict(id='hem',fabric='cloth',step=.4)])))
            dress(cfg,path,lambda p:None)
        self.assertEqual(cfg['parts'][0]['surface'],'yarn')
        self.assertEqual(cfg['parts'][0]['step'],.4)
        profile = Profile(dict(id='hem',sections=[[y,0,10,8,-8] for y in (0,5,10)]))
        points = np.array([[0.,0.,8.],[0.,10.,8.]])
        pleat(points,profile,dict(count=12,depth=.1,wave=.1))
        np.testing.assert_allclose(points,[[0,0,8],[0,11,8.8]])
        with self.assertRaises(ValueError):
            pleat(points,profile,dict(count=0))
