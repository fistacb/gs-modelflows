from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "gs-modeling" / "scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    from accessory_types import ACCESSORY_TYPES, resolve_accessory
    from accessory_cage import CageSolver


class ResolveAccessoryTest(unittest.TestCase):
    def test_no_type_is_left_as_written(self):
        acc = {"name": "a", "cage": True, "max_deg": 10}
        self.assertEqual(resolve_accessory(acc), acc)

    def test_type_defaults_and_entry_override(self):
        out = resolve_accessory({"name": "bag", "type": "hanging", "max_deg": 30})
        self.assertTrue(out["cage"])
        self.assertEqual(out["pivot_mode"], "top")
        self.assertEqual(out["max_deg"], 30)              # entry wins over the type
        self.assertNotIn("description", out)

    def test_strapped_has_no_cage(self):
        self.assertFalse(resolve_accessory({"name": "t", "type": "strapped"})["cage"])

    def test_dangling_is_a_cage_hung_from_its_root(self):
        out = resolve_accessory({"name": "tent", "type": "dangling", "attach_bone": "head"})
        self.assertTrue(out["cage"])
        self.assertEqual(out["pivot_mode"], "top")
        self.assertEqual(out["blend_width"], 0.0)

    def test_unknown_type_lists_known(self):
        with self.assertRaises(SystemExit) as cm:
            resolve_accessory({"name": "x", "type": "nope"})
        for k in ACCESSORY_TYPES:
            self.assertIn(k, str(cm.exception))

    def test_every_type_has_description_and_cage_flag(self):
        for k, v in ACCESSORY_TYPES.items():
            self.assertIn("description", v, k)
            self.assertIn("cage", v, k)


class PerCageCollideTest(unittest.TestCase):
    def test_collide_limits_capsules(self):
        bones = {"spine_lower": {"head": [0, 0, 0.5]},
                 "thigh_L": {"head": [0, 0, 0.5], "tail": [0, 0, 0.1]},
                 "upper_arm_L": {"head": [0.2, 0, 0.9], "tail": [0.2, 0, 0.6]}}
        rng = np.random.default_rng(0)
        leg = np.column_stack([0.03 * np.cos(a := rng.uniform(0, 6.28, 100)), 0.03 * np.sin(a), rng.uniform(0.12, 0.48, 100)])
        arm = leg + np.array([0.2, 0, 0.45])
        xyz = np.vstack([leg, arm]).astype(np.float32)
        W = np.zeros((200, 3), np.float32); W[:100, 1] = 1; W[100:, 2] = 1
        s = [[0.07, 0, 0.3]]
        cages = [{"name": "legs", "bone": "cage_a", "base_weights": {"spine_lower": 1.0}, "pivot": [0.07, 0, 0.45], "samples": s},
                 {"name": "arms", "bone": "cage_b", "base_weights": {"spine_lower": 1.0}, "pivot": [0.07, 0, 0.45], "samples": s,
                  "collide": ["upper_arm"]}]
        sol = CageSolver(cages, bones, ["spine_lower", "thigh_L", "upper_arm_L"], xyz, W)
        names = lambda c: {sol.caps[k][0] for k in c["_caps"]}
        self.assertEqual(names(cages[0]), {"thigh_L", "upper_arm_L"})   # default LIMBS
        self.assertEqual(names(cages[1]), {"upper_arm_L"})


if __name__ == "__main__":
    unittest.main()
