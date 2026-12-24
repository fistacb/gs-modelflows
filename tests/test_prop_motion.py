import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/gs-action-motion/scripts"))
from prop_motion import grip_offset, inspect_motion, solve


class TestPropMotion(unittest.TestCase):
    def test_stroke(self):
        delta = grip_offset([0, 0, 0], [0, 0, 1], [0, 0, 0.25], .5)
        np.testing.assert_allclose(delta, [0, 0, -.25])
        e = np.zeros((3, 3))
        b = Rotation.from_euler("x", [[0], [8], [0]], degrees=True).as_matrix()
        a, tips, err = solve(e, [[0, .4], [.1, .3], [2, 0]], [-.2, 0, 0],
                             [0, 0, .6], b, np.eye(3), [0, 20, -5], [[1, 0, 0], [0, 0, 1]])
        np.testing.assert_allclose(err[:2], 0, atol=1e-8)
        self.assertGreater(err[2], 1)
        self.assertLess(tips[0, 1], 0)
        np.testing.assert_allclose(np.linalg.det(a), 1)
        report = inspect_motion(a, a @ b, e, e + [0, 0, .01], 20, loop=True)
        np.testing.assert_allclose(report["wrist_deg"], [0, 8, 0], atol=1e-8)
        np.testing.assert_allclose(report["slip"], .01)
        self.assertGreater(report["hand_deg_s"][0], 0)

    def test_roll_and_turn(self):
        args = ([0, 0, .2], [0, 0, .8], [np.eye(3)] * 2, np.eye(3))
        a, tips, err = solve(np.zeros((2, 3)), [[0, 0, 1]] * 2, *args, roll=[15, 15])
        np.testing.assert_allclose(a[0], a[1])
        np.testing.assert_allclose(tips, [[0, 0, 1]] * 2)
        with self.assertRaises(ValueError):
            solve(np.zeros((2, 3)), [[0, 0, 1], [0, 0, -1]], *args)
