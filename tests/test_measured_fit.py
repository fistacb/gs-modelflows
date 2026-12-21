import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT/"skills/gs-outfit-modeling"
sys.path.insert(0,str(SKILL/"scripts"))
import quality_fit as fit
import character_layers


class QualityFit(unittest.TestCase):
    def test_measured(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            body = root/"body"
            character_layers.build(ROOT/"skills/gs-character-modeling/examples/wardrobe/design.json",
                                   body,base_only=True)
            design = SKILL/"examples/measured.json"
            result = fit.run(body,design,root/"trial")
            self.assertEqual(result["status"],"visual_review_required")
            self.assertEqual(result["missing_views"]["mantle"],["back"])
            self.assertEqual(result["unmeasured"],["cord"])
            with self.assertRaises(FileExistsError):
                fit.run(body,design,root/"trial")
            cfg = fit.outfit.read(design)
            cfg["parts"][0]["ease"] = .12
            fit.outfit.write(root/"wide.json",cfg)
            db = root/"budget.sqlite"
            result = fit.run(body,root/"wide.json",root/"wide","test",1,db)
            self.assertEqual(len(result["history"]),2)
            self.assertEqual(result["selected"],min(result["history"],key=lambda r:r["score"])["folder"])
            self.assertEqual(fit.reserve(db,"test","manual"),2)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fit.run(None,None,None,"",1)
        with self.assertRaises(ValueError):
            fit.run(None,None,None,"turn",4)
