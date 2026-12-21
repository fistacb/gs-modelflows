import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT/"skills/gs-outfit-modeling"
sys.path.insert(0,str(SKILL/"scripts"))
import finish
import outfit
import character_layers


class WholeLook(unittest.TestCase):
    def test_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            character_layers.build(ROOT/"skills/gs-character-modeling/examples/wardrobe/design.json",
                                   d/"body",base_only=True)
            cfg = outfit.read(SKILL/"examples/drafted-sleeves.json")
            cfg["parts"].append(dict(id="pin",host="bell",material="edge",pair=True,
                mount=dict(at=[.5,.5],size=[.09,.08,.05],offset=[0,0,.02])))
            cfg["inventory"].append("pin")
            plan = dict(image="ref.png",views=[[0,0,80,80]],size=[120,180],
                features=dict(arm=dict(box=[0,0,60,60],parts=["bell","innerCuff"],
                                       inspect="cuff",side="R")))
            with self.assertRaisesRegex(ValueError,"unlisted"):
                finish.check(plan,cfg)
            plan["features"]["arm"]["parts"].append("pin")
            Image.new("RGB",(80,80)).save(d/"ref.png")
            outfit.write(d/"plan.json",plan)
            outfit.write(d/"design.json",cfg)
            finish.run(d/"body",d/"plan.json",d/"design.json",d/"out")
            entry = outfit.read(d/"out/inspection.json")["arm"]
            self.assertIn("pin_R",entry["parts"])
            self.assertNotIn("pin_L",entry["parts"])
            self.assertEqual(entry["status"],"inspect")
            self.assertTrue((d/"out"/entry["sheet"]).is_file())
            self.assertTrue((d/"out/look.png").is_file())
