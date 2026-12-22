import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT/"skills/gs-outfit-modeling"
PROP = ROOT/"skills/gs-prop-modeling"
sys.path[:0] = [str(SKILL/"scripts"),str(PROP/"scripts")]
import outfit
import character_layers
import quality_fit
import accessories
import build_prop


class Accessories(unittest.TestCase):
    def test_prop_after_stack(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            body = root/"body"
            character_layers.build(ROOT/"skills/gs-character-modeling/examples/wardrobe/design.json",
                                   body,base_only=True)
            asset = root/"v1_prop"
            asset.mkdir()
            data,meta = build_prop.build(outfit.read(PROP/"examples/lantern.json"),300000)
            (asset/"prop.ply").write_bytes(outfit.splat_ply_bytes(data))
            outfit.write(asset/"meta.json",meta)
            cfg = outfit.read(SKILL/"examples/stacked.json")
            cfg["inventory"].append("pin")
            cfg["parts"].append(dict(id="pin",host="coat",asset=dict(
                source="v1_prop",at=[.1,.45],width=.15,rotate=[2,-12,5])))
            outfit.write(root/"design.json",cfg)
            quality_fit.run(body,root/"design.json",root/"test")
            dest = root/"test/candidate-0"
            report = outfit.read(dest/"accessories.json")
            self.assertGreater(len(report),1)
            self.assertEqual(len(report),len(meta["parts"]))
            _,blocks = outfit.load(dest)
            placed = np.vstack([blocks[n] for n in report])
            np.testing.assert_array_equal(placed[:,6:10],data[:,6:10])
            scale = next(iter(report.values()))["scale"]
            indices = np.arange(0,len(data),max(1,len(data)//50))
            distances = lambda v: np.linalg.norm(v[indices,:3]-v[0,:3],axis=1)
            np.testing.assert_allclose(distances(placed),scale*distances(data),atol=1e-6)
            cfg["stacks"][0]["layers"].append("pin")
            outfit.write(root/"invalid.json",cfg)
            with self.assertRaisesRegex(ValueError,"Rigid accessories"):
                outfit.build(body,root/"invalid.json",root/"bad")

    def test_corruption(self):
        from scipy.spatial.transform import Rotation
        block = np.zeros((8,17),np.float32)
        block[:,13] = 1
        checks = {"a":(block,Rotation.identity(),np.zeros(3),np.zeros(3),1,"host",0,"a",0)}
        for col in [0,6,9,10,14]:
            damaged = block.copy()
            damaged[0,col] += .2
            with self.assertRaises(ValueError):
                accessories.verify(checks,{"a":damaged})
