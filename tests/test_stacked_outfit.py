import tempfile
import unittest
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT/"skills/gs-outfit-modeling"
sys.path.insert(0,str(SKILL/"scripts"))
import outfit
import character_layers
from stack_fit import properties


class StackedOutfit(unittest.TestCase):
    def test_material(self):
        self.assertFalse(properties(dict(kind="lace"))[-1])
        self.assertFalse(properties(dict(occlusion="never"))[-1])
        self.assertEqual(properties(dict(kind="metal"))[1],0)
        with self.assertRaises(ValueError):
            properties(dict(compressibility=2))

    def test_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            body = root/"body"
            character_layers.build(ROOT/"skills/gs-character-modeling/examples/wardrobe/design.json",
                                   body,base_only=True)
            meta,original = outfit.load(body)
            design = SKILL/"examples/stacked.json"
            for aniso in (False,True):
                cfg = outfit.read(design)
                cfg["anisotropic"] = aniso
                d = root/str(aniso)
                outfit.write(root/"input.json",cfg)
                outfit.build(body,root/"input.json",d)
                _,blocks = outfit.load(d)
                for name in meta["wardrobe"]["base"]:
                    np.testing.assert_array_equal(original[name],blocks[name])
                layers = outfit.read(d/"stack.json")
                self.assertGreater(layers[-1]["compressed"],0)
                self.assertGreater(layers[-1]["max_lift"],0)
                self.assertGreater((blocks["shirt"][:,9]>-15).sum(),0)
                self.assertTrue(np.isfinite(blocks["coat"]).all())
                self.assertEqual(bool(np.any(blocks["shirt"][:,12]!=blocks["shirt"][:,10])),aniso)
