"""Exercise installed skills away from the checkout and each other."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import install_skills


class TestStandaloneModeling(unittest.TestCase):
    def install(self, name):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        with patch.object(install_skills, "global_target_dirs", return_value=[("test", root)]):
            install_skills.install_global("codex", names=(name,))
        self.assertEqual(list(root.iterdir()), [root / name])
        return root / name

    def test_character_only(self):
        skill = self.install("gs-character-modeling")
        design = skill.parent / "design.json"
        design.write_text(json.dumps(dict(
            frame=[10, 20, 20], step=1,
            parts=[dict(id="coat", layer="outer", bone="chest", color="f08086",
                        rows=[[1, 8, 12, -2, 2], [5, 4, 16, -6, 6], [9, 6, 14, -4, 4]])]
        )), encoding="utf8")
        out = skill.parent / "result"
        for script, args in [("character_layers.py", [design, out]), ("character_audit.py", [out])]:
            subprocess.run([sys.executable, "-B", skill / "scripts" / script, *args],
                           cwd=skill.parent, check=True)
        self.assertTrue((out / "static.ply").is_file())

    def test_mascot_only(self):
        skill = self.install("gs-mascot-modeling")
        out = skill.parent / "result"
        subprocess.run([sys.executable, "-B", skill / "scripts/mascot.py", "build",
                        skill / "examples/pear.json", out], cwd=skill.parent, check=True)
        self.assertTrue((out / "model/rig.ply").is_file())
