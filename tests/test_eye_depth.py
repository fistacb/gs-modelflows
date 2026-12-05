from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "gs-modeling" / "scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import step2_fit_skeleton as skeleton


class EyeDepthTests(unittest.TestCase):
    def test_sparse_support_cannot_anchor_an_eye(self):
        xyz = np.zeros((10, 3))
        self.assertIsNone(skeleton.fit_eye_surface(xyz, np.ones(10, dtype=bool), np.zeros(3), np.ones(3)))


if __name__ == "__main__":
    unittest.main()
