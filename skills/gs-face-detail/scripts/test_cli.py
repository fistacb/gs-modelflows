"""Synthetic regression through the published CLI. No model downloads or user files."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

SCRIPT = Path(__file__).resolve().with_name("run.py")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FaceCLI(unittest.TestCase):
    def setUp(self):
        root = Path("work/face-detail-astra")
        root.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name)
        self.out = self.src / "result"
        names = ["x", "y", "z", "opacity", "rot_0", "rot_1", "rot_2", "rot_3",
                 "scale_0", "scale_1", "scale_2", "f_dc_0", "f_dc_1", "f_dc_2", "extra"]
        x, y = np.meshgrid(np.arange(4, 29, 2), np.arange(4, 29, 2))
        v = np.zeros(x.size + 2, dtype=[(k, "f4") for k in names])
        v["x"][:-2], v["y"][:-2] = x.ravel(), y.ravel()
        v["opacity"] = 9
        v["rot_0"] = 1
        v["extra"] = np.arange(len(v))
        for i in range(3):
            v[f"scale_{i}"] = np.log(1.25)
        # A local dark fleck, an occluded splat and an out-of-face splat.
        self.middle = x.size // 2
        v["f_dc_0"][self.middle] = -1.4
        v["z"][self.middle] = .3
        v["x"][-2:], v["y"][-2:] = [16, 36], [16, 40]
        v["z"][-2] = -10
        for i in range(3):
            v[f"scale_{i}"][-2] = np.log(.15)
        self.orig = v
        PlyData([PlyElement.describe(v, "vertex")]).write(self.src/"final.ply")
        Image.new("RGBA", (32, 32), (128, 128, 128, 255)).save(self.src/"front.png")
        self.cfg = dict(focus=[16, 16, 0], size=64, span=32, depth=[-12, 1],
                        patches=[dict(part="skin", model=[9, 9, 23, 23],
                                      front=[10, 8, 24, 22], confirmed=True)])
        self.bind()

    def bind(self):
        qa = dict(run=dict(front="front.png", source_hash=sha(self.src/"front.png")),
                  orthographic=True, basis=np.eye(3).tolist(), pixels_per_unit=1,
                  origin=[0, 0, 0], final_hash=sha(self.src/"final.ply"))
        (self.src/"qa.json").write_text(json.dumps(qa))
        self.cfg["qa_hash"] = sha(self.src/"qa.json")

    def invoke(self, success=True):
        config = self.src/"detail.json"
        config.write_text(json.dumps(self.cfg))
        p = subprocess.run([sys.executable, "-B", str(SCRIPT), str(self.src), str(self.out),
                            "--config", str(config)], capture_output=True, text=True)
        if not success:
            self.assertNotEqual(p.returncode, 0)
            return p.stderr
        self.assertEqual(p.returncode, 0, p.stderr)
        return json.loads((self.out/"report.json").read_text())

    def test_visible_colour_only(self):
        r = self.invoke()
        v = PlyData.read(self.out/"final.ply", mmap=False)["vertex"].data
        self.assertIn(self.middle, r["changed_ids"])
        self.assertGreater(v["f_dc_0"][self.middle], self.orig["f_dc_0"][self.middle])
        self.assertEqual(len(v), len(self.orig))
        for k in v.dtype.names:
            if not k.startswith("f_dc_"):
                self.assertEqual(v[k].tobytes(), self.orig[k].tobytes())
        fixed = ((v["x"] - 16)**2 + (v["y"] - 16)**2 > 49) | (v["z"] < -1)
        self.assertEqual(v[fixed].tobytes(), self.orig[fixed].tobytes())
        self.assertEqual(set(r["views"]), {"0", "-45", "45", "-90", "90"})
        self.assertTrue(all(m["alpha_changed"] == 0 for m in r["views"].values()))
        before, after = r["patches"][0]["mae_255"]
        self.assertLess(after, before)
        qa = json.loads((self.out/"qa.json").read_text())
        self.assertEqual(qa["final_hash"], sha(self.out/"final.ply"))
        self.assertEqual(sha(self.out/"front.png"), sha(self.src/"front.png"))
        self.assertIn("already exists", self.invoke(False))

    def unchanged(self):
        self.assertEqual(self.invoke()["changed"], 0)
        self.assertEqual(sha(self.src/"final.ply"), sha(self.out/"final.ply"))

    def test_unconfirmed(self):
        self.cfg["patches"][0]["confirmed"] = False
        self.unchanged()

    def test_footprint_protected(self):
        self.cfg["protect"] = [[14, 14, 18, 18]]
        self.unchanged()

    def test_locked_sample(self):
        self.cfg["lock_centers"] = [[15, 15, 17, 17]]
        self.assertNotIn(self.middle, self.invoke()["changed_ids"])

    def test_transparent_reference(self):
        Image.new("RGBA", (32, 32)).save(self.src/"front.png")
        self.bind()
        self.unchanged()

    def test_wrong_colour(self):
        Image.new("RGB", (32, 32), "red").save(self.src/"front.png")
        self.bind()
        self.unchanged()

    def test_stale_model(self):
        with (self.src/"final.ply").open("ab") as f:
            f.write(b"!")
        self.assertIn("final_hash mismatch", self.invoke(False))
        self.assertFalse(self.out.exists())

    def test_stale_registration(self):
        self.cfg["qa_hash"] = "0"*64
        self.assertIn("qa_hash mismatch", self.invoke(False))

    def test_stale_reference(self):
        Image.new("RGB", (32, 32)).save(self.src/"front.png")
        self.assertIn("front hash mismatch", self.invoke(False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
