import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"skills/gs-outfit-modeling/scripts"))
import outfit
from accessories import coverage


class FitTests(unittest.TestCase):
    def test_views(self):
        a = np.zeros((2,17))
        a[1,0] = 10
        b = a[:1].copy()
        b[:,1] = 1
        self.assertEqual(coverage(a,[b],"back"),.5)
        self.assertEqual(coverage(a,[b],"front"),0)
        b[:,9] = -20
        self.assertEqual(coverage(a,[b],"back"),0)

    def test_layers(self):
        cfg = dict(parts=[dict(id=k,profile=[[0,2,3]]) for k in ("a","b","c")])
        self.assertIs(outfit.fit_sections(cfg),cfg)
        cfg["section_groups"] = [dict(parts=["a","b"],width_ratio=.75,rocker=[0,0,0],section_power=1)]
        result = outfit.fit_sections(cfg)
        self.assertEqual([p["profile"][0][1:] for p in result["parts"]],[[1.5,3],[1.5,3],[2,3]])
        self.assertEqual(cfg["parts"][0]["profile"][0][1],2)
        cfg["section_groups"] *= 2
        with self.assertRaises(ValueError):
            outfit.fit_sections(cfg)
