from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

skill = Path(__file__).resolve().parents[1]/"skills/gs-character-modeling"
sys.path.insert(0,str(skill/"scripts"))
import character_layers
from preserve_base import assemble, load


class PreserveBase(unittest.TestCase):
    def test_donor_only_supplies_named_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            design = skill/"examples/wardrobe/design.json"
            character_layers.build(design,root/"master",base_only=True)
            character_layers.build(design,root/"donor",outfit="jacket")
            _, original = load(root/"master")
            m, donor = load(root/"donor")
            plan = dict(detach=["torso"],supplement=["torso"],wear=m["wardrobe"]["garments"])
            assemble(root/"master",root/"donor",plan,root/"base")
            assemble(root/"master",root/"donor",plan,root/"wear",True)
            m1, base = load(root/"base")
            m2, wear = load(root/"wear")
            self.assertEqual(m1["wardrobe"]["base_sha256"],m2["wardrobe"]["base_sha256"])
            for name in original:
                if name!="torso":
                    np.testing.assert_array_equal(original[name],base[name])
                    np.testing.assert_array_equal(base[name],wear[name])
            np.testing.assert_array_equal(base["torso"],original["torso"])
            np.testing.assert_array_equal(wear["torso"],donor["torso"])
            for name in plan["wear"]:
                np.testing.assert_array_equal(wear[name],donor[name])
            with self.assertRaises(ValueError):
                assemble(root/"master",root/"donor",dict(plan,detach=["face"]),root/"bad")
