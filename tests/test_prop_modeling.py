import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import install_skills
from shared.ply_io import read_ply


class Props(unittest.TestCase):
    def test_standalone(self):
        work = Path("work").resolve()
        work.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            root = Path(tmp)
            with patch.object(install_skills, "global_target_dirs", return_value=[("test", root)]):
                install_skills.install_global("codex", names=["gs-prop-modeling"])
            skill = root / "gs-prop-modeling"
            cmd = [sys.executable, "-B", skill/"scripts/build_prop.py", skill/"examples/lantern.json"]
            for name in ["a", "b"]:
                subprocess.run(cmd+[root/name], cwd=root, check=True)
            folder = root/"a/v1_prop"
            ply = folder/"prop.ply"
            self.assertEqual(ply.read_bytes(), (root/"b/v1_prop/prop.ply").read_bytes())
            points, _ = read_ply(ply)
            meta = json.loads((folder/"meta.json").read_bytes())
            self.assertEqual(len(points), meta["splat_count"])
            self.assertEqual(points["z"].min(), 0)
            np.testing.assert_allclose(sum(points[k]**2 for k in ("nx","ny","nz")), 1, atol=1e-5)
            for args in [[root/"a"], [root/"c", "--max-splats", "10"]]:
                self.assertNotEqual(subprocess.run(cmd+args, cwd=root, capture_output=True).returncode, 0)
