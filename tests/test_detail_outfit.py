from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT/"skills/gs-outfit-modeling"
sys.path.insert(0,str(SKILL/"scripts"))
import outfit
import character_layers


class DetailReplay(unittest.TestCase):
    def test_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            character_layers.build(ROOT/"skills/gs-character-modeling/examples/wardrobe/design.json",
                                   root/"base",base_only=True)
            cfg = outfit.read(SKILL/"examples/stacked.json")
            cfg.pop("stacks")
            cfg["parts"][1]["pleats"] = dict(count=12,depth=.06,wave=.02)
            brief = root/"design.json"
            outfit.write(brief,cfg)
            outfit.build(root/"base",brief,root/"first")
            cfg["parts"] = cfg["parts"][1:]
            cfg["replace_only"] = cfg["inventory"] = ["coat"]
            outfit.write(brief,cfg)
            outfit.build(root/"first",brief,root/"second")
            self.assertEqual((root/"first/static.ply").read_bytes(),(root/"second/static.ply").read_bytes())
            cfg["replace_only"] = ["coat","shirt"]
            outfit.write(brief,cfg)
            with self.assertRaisesRegex(ValueError,"exactly"):
                outfit.build(root/"first",brief,root/"third")
