from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "gs-modeling" / "scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    from accessory_cage import CageSolver


class AccessoryCageTest(unittest.TestCase):
    def setUp(self):
        # hip at z 0.5; one thigh hanging down along -z at x 0; a block hanging next to it at x +0.06
        self.bones = {"spine_lower": {"head": [0, 0, 0.5]},
                      "thigh_L": {"head": [0, 0, 0.5], "tail": [0, 0, 0.1]}}
        rng = np.random.default_rng(0)
        z = rng.uniform(0.12, 0.48, 400)
        a = rng.uniform(0, 2 * np.pi, 400)
        leg = np.column_stack([0.03 * np.cos(a), 0.03 * np.sin(a), z])
        self.xyz = leg.astype(np.float32)
        self.W = np.tile(np.array([[0.0, 1.0]], np.float32), (len(leg), 1))
        blk = np.column_stack([rng.uniform(0.05, 0.08, 200), rng.uniform(-0.02, 0.02, 200), rng.uniform(0.25, 0.45, 200)])
        self.cages = [{"name": "blk", "bone": "cage_blk", "base_weights": {"spine_lower": 1.0},
                       "pivot": [0.065, 0.0, 0.45], "samples": blk.tolist()}]
        self.solver = CageSolver(self.cages, self.bones, ["spine_lower", "thigh_L"], self.xyz, self.W)

    def world(self, thigh_deg_y):
        a = np.radians(thigh_deg_y)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], np.float32)
        h = np.array([0, 0, 0.5], np.float32)
        I = np.eye(3, dtype=np.float32)
        return {"spine_lower": (I, h, np.zeros(3, np.float32)), "thigh_L": (R, h, (h - R @ h).astype(np.float32))}

    def test_rest_pose_leaves_block_alone(self):
        w = self.world(0.0)
        info = self.solver.solve(w)["blk"]
        self.assertEqual(info["deg"], 0.0)
        np.testing.assert_allclose(w["cage_blk"][0], np.eye(3), atol=1e-6)

    def test_leg_swinging_into_block_pushes_it_out(self):
        self.solver.reset()
        w = self.world(-25.0)        # thigh swings toward +x, into the block
        info = self.solver.solve(w)["blk"]
        self.assertGreater(info["pen_pts_before"], 0)
        self.assertLess(info["pen_pts_after"], info["pen_pts_before"])
        self.assertGreater(info["deg"], 1.0)
        R = w["cage_blk"][0]
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=4)   # rigid: pure rotation


if __name__ == "__main__":
    unittest.main()
