import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from shared.wardrobe import select
from shared.outfits import dress


ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT/"skills/gs-character-modeling/examples/wardrobe/design.json"


class Wardrobe(unittest.TestCase):
    def test_protection(self):
        cfg = json.loads(DESIGN.read_text())
        _,state = select(cfg,DESIGN,None,True)
        self.assertIsNone(state["selected"])
        with tempfile.TemporaryDirectory() as tmp:
            invalid = Path(tmp)/"invalid.json"
            invalid.write_text(json.dumps(dict(remove=["torso"],parts=[])))
            with self.assertRaisesRegex(ValueError,"cannot remove"):
                dress(cfg,invalid,None,state)
        cfg["parts"] = [p for p in cfg["parts"] if p["bone"]!="foot_L"]
        with self.assertRaisesRegex(ValueError,"foot_L"):
            select(cfg,DESIGN)
        with self.assertRaisesRegex(ValueError,"separate"):
            select({},DESIGN,None,True)

    def test_build_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for variant,args in [("base",["--base-only"]),("dress",[]),("jacket",["--outfit","jacket"])]:
                out = root/variant
                result = subprocess.run([sys.executable,"-B",ROOT/"skills/gs-character-rig/scripts/rig.py",
                                         "build",DESIGN,out,*args],cwd=root,capture_output=True)
                self.assertEqual(result.returncode,0,result.stderr)
                audit = json.loads((out/"static/audit.json").read_text())
                report = json.loads((out/"report.json").read_text())
                self.assertFalse(report["inactive"])
                self.assertEqual(report["proportions"]["source"],"skeleton")
                self.assertEqual(audit["proportions"]["source"],"design")
                state = report["wardrobe"]
                n = state["base_points"]
                rig = out/"v1"
                bones = (rig/"rig_skeleton.json").read_bytes()
                with np.load(rig/"skin_weights.npz") as skin:
                    weights = skin["weights"][:n]
                if variant=="base":
                    self.assertFalse(state["garments"])
                    master = state["base_sha256"],bones,weights
                else:
                    self.assertEqual(state["selected"],variant)
                    self.assertEqual(state["base_sha256"],master[0])
                    self.assertEqual(bones,master[1])
                    np.testing.assert_array_equal(weights,master[2])
                    self.assertGreater(audit["outfit"]["hidden"]["torso"],0)
                    self.assertEqual("dress_hem" in state["garments"],variant=="dress")
