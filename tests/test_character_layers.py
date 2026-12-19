import sys
import unittest
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/gs-character-modeling/scripts"))
import character_layers as layers
import character_audit as audit


class TestCharacter(unittest.TestCase):
    def test_profile(self):
        f = np.zeros((8, 12), bool)
        f[:, 2:8] = True
        rows = layers.measure(f, f, [1, 3, 6], 5)
        self.assertEqual(rows[0], [1, 2, 7, -2, 3])
        f[3, 4] = False
        with self.assertRaises(ValueError):
            layers.measure(f, f, [1, 3, 6], 5)

    def test_local_edit(self):
        import json
        config = dict(frame=[10, 20, 20], step=1, parts=[
            dict(id=name, layer=name, bone="chest", color="f08086",
                 rows=[[1, 8, 12, -2, 2], [5, 4, 16, -6, 6], [9, 6, 14, -4, 4]])
            for name in ("coat", "shirt")])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "design.json"
            def run(name):
                path.write_text(json.dumps(config), encoding="utf8")
                out = path.parent / name
                layers.build(path, out)
                return audit.read(out)
            a = run("base")
            config["parts"][0]["step"] = .75
            b = run("edit")
            self.assertEqual(audit.compare(a, b, ["coat"]), ["coat"])
            with self.assertRaises(ValueError):
                audit.compare(a, b, [])
