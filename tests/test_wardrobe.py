"""Splitting a design into items, dressing a body, and refusing outfits that were not really checked."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"skills/gs-character-rig/scripts"),str(ROOT/"skills/gs-character-modeling/scripts")]
import wardrobe


def tube(name, bone, layer, y, half, **more):
    top,bottom = y
    return dict(id=name,bone=bone,layer=layer,color="c08060",close=["top","bottom"],
                rows=[[v,50-half,50+half,-half,half] for v in (top,(top+bottom)/2,bottom)],**more)


def arm(name, bone, layer, x, width, **more):
    return dict(id=name,kind="strand",bone=bone,layer=layer,color="c08060",face=[0,0,1],
                path=[[x[0],34,0],[sum(x)/2,34,0],[x[1],34,0]],width=width,thickness=width,**more)


BODY = [tube("head","head","base",(4,24),9), tube("torso","chest","base",(28,60),9),
        tube("waist","pelvis","base",(56,70),9), arm("arm","upper_arm_L","base",(56,76),6),
        arm("wrist","forearm_L","base",(74,92),5)]
SHIRT = dict(id="shirt",slots=["top"],order=10,parts=[tube("shirt","chest","outer",(27,66),12)],
             covers={"shirt":["torso"]},provides={"torso":"shirt"},ignore={"shirt":["arm","waist"]})
BELT = dict(id="belt",slots=["waist"],order=20,covers={"belt":["torso"]},
            parts=[dict(id="belt",kind="strand",bone="pelvis",layer="gear",color="503020",width=4,thickness=2,
                        lift=2,around={"host":"@torso","y":52})])


class Wardrobe(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.put("base",dict(frame=[50,100,100],step=1.5,parts=BODY,provides={"torso":"torso"}))

    def put(self, name, data):
        (self.root/f"{name}.json").write_text(json.dumps(data),encoding="utf8")
        return self.root/f"{name}.json"

    def wear(self, *items):
        for i in items:
            self.put(i["id"],i)
        return self.put("outfit",dict(base="base.json",items=[i["id"]+".json" for i in items]))

    def dress(self, name, *items, **more):
        with contextlib.redirect_stdout(io.StringIO()):
            return wardrobe.dress(self.wear(*items),self.root/name,**more)

    def test_body_is_identical_under_different_clothes(self):
        bare = self.dress("bare")
        worn = self.dress("worn",SHIRT,BELT,compare=self.root/"bare")
        self.assertEqual((bare["status"],worn["status"]),("passed","passed"),worn["problems"])
        self.assertEqual(bare["body"],worn["body"])
        self.assertEqual(bare["skeleton"],worn["skeleton"])

    def test_contact_shadow_changes_color_only(self):
        self.put("base",dict(frame=[50,100,100],step=1.5,parts=BODY,provides={"torso":"torso"},contact=dict(strength=.6,reach=20)))
        bare = self.dress("bare")
        worn = self.dress("worn",SHIRT,compare=self.root/"bare")
        self.assertEqual(worn["status"],"passed",worn["problems"])
        self.assertEqual(bare["body"],worn["body"])

    def test_tight_garment_fails(self):
        tight = dict(SHIRT,parts=[tube("shirt","chest","outer",(27,66),6)])
        self.assertTrue(any("torso shows through shirt" in p for p in self.dress("tight",tight)["problems"]))

    def test_check_that_measures_nothing_fails(self):
        far = dict(SHIRT,covers={"shirt":["head"]})
        self.assertTrue(any(p.startswith("unmeasured") for p in self.dress("far",far)["problems"]))
        gone = dict(SHIRT,covers={"shirt":["torsoo"]})
        self.assertTrue(any(p.startswith("unmeasured") for p in self.dress("gone",gone)["problems"]))

    def test_forgotten_part_is_reported(self):
        shirt = {k:v for k,v in SHIRT.items() if k!="ignore"}
        self.assertTrue(any(p.startswith("unlisted: arm") for p in self.dress("forgot",shirt)["problems"]))

    def test_ignore_takes_patterns_for_garments_too(self):
        plain = wardrobe.compose(self.wear(SHIRT),self.root/"x")[1]["pairs"]
        self.assertEqual(wardrobe.compose(self.wear(dict(SHIRT,ignore={"sh*":["arm","waist"]})),self.root/"y")[1]["pairs"],plain)
        with self.assertRaisesRegex(ValueError,"nothing matches coat"):
            wardrobe.compose(self.wear(dict(SHIRT,ignore={"coat":["arm"]})),self.root/"z")

    def test_body_on_a_bound_bone_must_be_checked(self):
        bound = dict(SHIRT,ignore={"shirt":["arm"]},rig=dict(bindings=dict(shirt=dict(bones=["chest","pelvis"],blend=.03))))
        found = lambda item,name: [p for p in self.dress(name,item)["problems"] if "shirt bends with waist" in p]
        self.assertTrue(found(bound,"open"))
        self.assertFalse(found(dict(bound,ignore=SHIRT["ignore"]),"listed"))

    def test_surface_follows_what_is_worn(self):
        for items,host in (((BELT,),"torso"),((SHIRT,BELT),"shirt")):
            design,_ = wardrobe.compose(self.wear(*items),self.root/"x")
            belt = next(p for p in design["parts"] if p["id"]=="belt")
            self.assertEqual(belt["around"]["host"],host)

    def test_conflicts_are_refused(self):
        coat = dict(SHIRT,id="coat",parts=[tube("coat","chest","outer",(27,66),14)],covers={"coat":["torso"]},provides={},ignore={})
        hides = dict(coat,slots=["over"],hides=["torso"])
        stray = dict(coat,slots=["over"],parts=[tube("coat","tail","outer",(27,66),14)])
        for items,text in (((SHIRT,coat),"both use slot top"),((hides,),"moves the skeleton"),((stray,),"no part on bone tail")):
            with self.assertRaisesRegex(ValueError,text):
                wardrobe.compose(self.wear(*items),self.root/"x")

    def test_split_gives_back_the_same_model(self):
        full = self.put("full",dict(frame=[50,100,100],step=1.5,parts=BODY+SHIRT["parts"]))
        plan = self.put("plan",{"shirt":dict({k:v for k,v in SHIRT.items() if k!="id"},parts=["shirt"])})
        wardrobe.split(full,plan,self.root/"set")
        design,_ = wardrobe.compose(self.root/"set/outfit.json",self.root/"set")
        source = json.loads(full.read_text(encoding="utf8"))["parts"]
        self.assertEqual({p["id"]:p for p in design["parts"]},{p["id"]:p for p in source})

    def test_sideways_arm_turns_at_the_shoulder(self):
        self.dress("bones")
        bones = json.loads((self.root/"bones/rig/v1/rig_skeleton.json").read_text(encoding="utf8"))["bones"]
        self.assertAlmostEqual(bones["upper_arm_L"]["head"][0],.06,3)
        self.assertAlmostEqual(bones["forearm_L"]["head"][0],.24,3)

    def test_stiff_hem_over_a_bending_leg_fails(self):
        leg = tube("leg","thigh_L","base",(62,98),7)
        self.put("base",dict(frame=[50,100,100],step=1.5,parts=BODY+[leg]))
        skirt = dict(id="skirt",slots=["legs"],order=5,parts=[tube("skirt","chest","outer",(40,80),11)],
                     covers={"skirt":["leg","waist"]},ignore={"skirt":["arm"]})
        found = self.dress("stiff",skirt)["problems"]
        self.assertTrue(any(p.startswith("squat") and ("sinks" in p or "shows" in p) for p in found),found)
        self.assertFalse(any(p.startswith("rest") for p in found),found)

    def test_hem_follows_partly(self):
        import numpy as np
        import rig
        bones = {"chest":dict(head=[0,0,1],tail=[0,0,2]),"thigh":dict(head=[0,0,1],tail=[0,0,0])}
        data = np.zeros((2,17))
        data[:,2] = 2,0
        w = rig.skin(data,{"coat":dict(start=0,stop=2,bone="chest")},bones,
                     {"bindings":{"coat":{"bones":["chest","thigh"],"blend":.1,"follow":.3}}})
        np.testing.assert_allclose(w,[[1,0],[.7,.3]],atol=1e-6)


if __name__ == "__main__":
    unittest.main()
