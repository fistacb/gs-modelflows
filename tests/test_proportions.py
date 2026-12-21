import unittest
from shared.proportions import measure


class Proportions(unittest.TestCase):
    def fixture(self):
        rows = dict(head=[10,35],chest=[36,63])
        for side in ('_L','_R'):
            rows.update({k+side:v for k,v in dict(upper_arm=[39,50],thigh=[58,79],
                         shin=[78,96],foot=[95,110]).items()})
        return dict(frame=[50,110,100],wardrobe=dict(anchors={k:k for k in rows}),
                    parts={k:dict(rows=[[y,40,60,-5,5] for y in v]) for k,v in rows.items()})

    def test_limits(self):
        info = self.fixture()
        result = measure(info,spec={"ranges":{"inseam":[.4,.45]}})
        self.assertEqual(result["review"],["inseam"])
        self.assertEqual(result["ratios"]["heads"],4)
        self.assertEqual(result["ratios"]["inseam"],.47)
        self.assertFalse(measure(info)["review"])
        with self.assertRaises(ValueError):
            measure(info,spec={"ranges":{"inseem":[.4,.45]}})

    def test_skeleton(self):
        info = self.fixture()
        bones = {k:dict(head=[.1 if k.endswith("_L") else -.1,0,(110-p["rows"][0][0])/100])
                 for k,p in info["parts"].items()}
        bones["shin_L"]["head"][2] = .6
        result = measure(info,bones)
        self.assertIn("joint_order_L",result["review"])
        self.assertAlmostEqual(result["ratios"]["pelvis_span"],.2)
