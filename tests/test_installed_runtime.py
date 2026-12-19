"""Check the default installation without a checkout or archived workflows."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import install_skills


class InstalledRuntime(unittest.TestCase):
    def test_entry_points(self):
        work = Path("work").resolve()
        work.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            root = Path(tmp)
            with patch.object(install_skills, "global_target_dirs", return_value=[("test", root)]):
                install_skills.install_global("codex")
            for name in ("gs-modeling", "gs-modeling-v3", "gs-rig-v3"):
                self.assertFalse((root / name).exists())
            for skill, script in [
                ("gs-stage", "render_stage_walk"),
                ("gs-stage", "assemble_stage"),
                ("gs-to-sprite", "render_hd2d_sprites"),
                ("gs-to-sprite", "render_action_sprites"),
                ("gs-relight", "relight_ply"),
                ("gs-relight", "reflect_visor_video"),
                ("gs-poster", "render_poster"),
                ("gs-pose-from-ref", "pose_from_ref"),
                ("gs-pose-from-ref", "pose_from_video"),
            ]:
                with self.subTest(script=script):
                    entry = root / skill / "scripts" / (script+".py")
                    result = subprocess.run([sys.executable, "-B", entry, "--help"],
                                            cwd=root, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / "gs-to-mesh/shared/vork_render.py").is_file())
