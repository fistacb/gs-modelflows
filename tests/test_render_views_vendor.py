from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "gs-modeling" / "scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import render_views


def make_vendor(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / render_views.VENDOR_MARKER).write_text("//", encoding="utf-8")
    return root


class ResolveVendorDirTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.renderer = self.tmp / "spark_demo"
        env = patch.dict(os.environ)
        env.start()
        os.environ.pop("SPARK_VENDOR", None)
        self.addCleanup(env.stop)
        self.addCleanup(self._tmp.cleanup)

    def test_explicit_vendor_wins(self):
        explicit = make_vendor(self.tmp / "explicit")
        os.environ["SPARK_VENDOR"] = str(make_vendor(self.tmp / "env"))
        make_vendor(self.renderer / "vendor")
        self.assertEqual(render_views.resolve_vendor_dir(str(explicit), self.renderer), explicit)

    def test_env_beats_renderer_vendor(self):
        env_dir = make_vendor(self.tmp / "env")
        os.environ["SPARK_VENDOR"] = str(env_dir)
        make_vendor(self.renderer / "vendor")
        self.assertEqual(render_views.resolve_vendor_dir(None, self.renderer), env_dir)

    def test_renderer_vendor_fallback(self):
        vendor = make_vendor(self.renderer / "vendor")
        self.assertEqual(render_views.resolve_vendor_dir(None, self.renderer), vendor)

    def test_invalid_explicit_does_not_fall_through_to_valid_default(self):
        make_vendor(self.renderer / "vendor")
        with self.assertRaises(SystemExit) as ctx:
            render_views.resolve_vendor_dir(str(self.tmp / "nope"), self.renderer)
        msg = str(ctx.exception)
        self.assertIn("--vendor", msg)
        self.assertIn("sync-vendor", msg)

    def test_invalid_env_does_not_fall_through_to_valid_default(self):
        make_vendor(self.renderer / "vendor")
        os.environ["SPARK_VENDOR"] = str(self.tmp / "envdir")
        with self.assertRaises(SystemExit) as ctx:
            render_views.resolve_vendor_dir(None, self.renderer)
        msg = str(ctx.exception)
        self.assertIn(str(self.tmp / "envdir"), msg)
        self.assertIn("SPARK_VENDOR", msg)

    def test_missing_default_explains_setup(self):
        with self.assertRaises(SystemExit) as ctx:
            render_views.resolve_vendor_dir(None, self.renderer)
        self.assertIn(str(self.renderer / "vendor"), str(ctx.exception))
        self.assertIn("GS_SPARK_DIR", str(ctx.exception))

    def test_no_hardcoded_vendor_default(self):
        self.assertFalse(hasattr(render_views, "DEFAULT_VENDOR"))


if __name__ == "__main__":
    unittest.main()
