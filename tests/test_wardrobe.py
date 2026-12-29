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

    def test_narrow_belt_is_measured(self):
        for width in (3,4,8):
            belt = dict(BELT,parts=[dict(BELT["parts"][0],width=width)])
            worn = self.dress(f"belt{width}",SHIRT,belt)
            self.assertEqual(worn["problems"],[])
            tested = [r["tested"] for r in worn["check"]["rest"] if r["garment"]=="belt"]
            self.assertGreater(tested[0],20)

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

    def test_drawn_bare_body_is_not_reported_as_unlisted(self):
        # When the drawing shows the arm in front, it is intentionally outside the shirt and needs no ignore entry.
        shown = [dict(p,drawn=[dict(side="front",areas=[["c08060","50,26 82,26 82,42 50,42"]])]) if p["id"]=="arm" else p for p in BODY]
        self.put("base",dict(frame=[50,100,100],step=1.5,parts=shown,provides={"torso":"torso"}))
        shirt = dict(SHIRT,ignore={"shirt":["waist"]})
        worn = self.dress("bare_arm",shirt)
        self.assertFalse(any("arm" in p for p in worn["problems"]),worn["problems"])

    def test_ignore_takes_patterns_for_garments_too(self):
        plain = wardrobe.compose(self.wear(SHIRT),self.root/"x")[1]["pairs"]
        self.assertEqual(wardrobe.compose(self.wear(dict(SHIRT,ignore={"sh*":["arm","waist"]})),self.root/"y")[1]["pairs"],plain)
        with self.assertRaisesRegex(ValueError,"nothing matches coat"):
            wardrobe.compose(self.wear(dict(SHIRT,ignore={"coat":["arm"]})),self.root/"z")

    def test_covers_takes_patterns_for_garments_too(self):
        self.put("one",dict(SHIRT,covers={"sh*":["torso"]},ignore={"shirt":["arm","waist"]}))
        self.assertEqual(wardrobe.load_item(self.root/"one.json")["covers"],{"shirt":["torso"]})
        self.put("two",dict(SHIRT,covers={"sh*":["torso"],"shirt":["waist"]}))
        with self.assertRaisesRegex(ValueError,"twice"):
            wardrobe.load_item(self.root/"two.json")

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

    def test_clothes_fit_another_body(self):
        """A taller, wider body in a drawing of another size. The body stays as it is and the clothes keep off the skin."""
        def other(p):
            p = json.loads(json.dumps(p))
            if "rows" in p:
                p["rows"] = [[2*y,100+2.6*(l-50),100+2.6*(r-50),2.6*b,2.6*f] for y,l,r,b,f in p["rows"]]
            else:
                p["path"] = [[100+2.4*(x-50),2*y,2*z] for x,y,z in p["path"]]
                p["width"] = p["thickness"] = 3*p["width"]
            return p
        sleeve = dict(id="sleeve",slots=["arm"],order=5,parts=[arm("sleeve","upper_arm_L","outer",(58,74),10)],covers={"sleeve":["arm"]},ignore={"sleeve":["wrist","torso"]})
        names = {"torso":"body","waist":"hips"}
        self.put("wearer_base",dict(frame=[100,200,200],step=3,parts=[dict(other(p),id=names.get(p["id"],p["id"])) for p in BODY],provides={"torso":"body"}))
        wearer = self.put("wearer",dict(base="wearer_base.json",items=[]))
        with contextlib.redirect_stdout(io.StringIO()):
            bare = wardrobe.dress(wearer,self.root/"wearer_bare")
            wardrobe.fit(self.wear(SHIRT,BELT,sleeve),wearer,self.root/"swapped")
            worn = wardrobe.dress(self.root/"swapped/outfit.json",self.root/"wearer_worn",compare=self.root/"wearer_bare")
        self.assertEqual((worn["status"],worn["problems"]),("passed",[]))
        self.assertEqual(bare["body"],worn["body"])
        shirt = json.loads((self.root/"swapped/items/shirt.json").read_text(encoding="utf8"))
        self.assertEqual(shirt["covers"],{"shirt":["body"]})
        # 3 off the skin on a trunk of half width 9 becomes 3 body scales off a half width of 23.4.
        middle = [r for r in shirt["parts"][0]["rows"] if 70<r[0]<110][0]
        self.assertAlmostEqual((middle[2]-middle[1])/2,23.4+3*2,delta=1.)

    def test_clothes_on_the_owners_hair_are_refused(self):
        clip = dict(id="clip",slots=["clip"],order=30,covers={},parts=[dict(id="clip",kind="strand",bone="head",layer="gear",color="503020",width=3,host="hair",path=[[45,8],[55,8]])])
        clothes = self.wear(clip)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError,"clip lies on .*hair"):
            wardrobe.fit(clothes,clothes,self.root/"swapped")

    def test_split_gives_back_the_same_model(self):
        full = self.put("full",dict(frame=[50,100,100],step=1.5,parts=BODY+SHIRT["parts"]))
        plan = self.put("plan",{"shirt":dict({k:v for k,v in SHIRT.items() if k!="id"},parts=["shirt"])})
        wardrobe.split(full,plan,self.root/"set")
        design,_ = wardrobe.compose(self.root/"set/outfit.json",self.root/"set")
        source = json.loads(full.read_text(encoding="utf8"))["parts"]
        self.assertEqual({p["id"]:p for p in design["parts"]},{p["id"]:p for p in source})

    def test_body_under_clothes_keeps_its_own_color(self):
        import numpy as np
        from PIL import Image
        # Only the neck shows, and the drawing has it in the dark shadow of the collar.
        im = np.full((100,100,3),255,np.uint8); im[10:24,41:59] = (70,45,30); im[24:86,34:66] = (60,90,60)
        Image.fromarray(im).save(self.root/"sheet.png")
        body = tube("body","chest","base",(12,80),8)
        coat = dict(tube("coat","chest","outer",(24,84),14),color="3c5a3c")
        full = self.put("full",dict(frame=[50,100,100],step=1.5,parts=[body,coat],contact={"strength":.6,"reach":8},
                                    projection=dict(sheet="sheet.png",background="ffffff",front=dict(origin=50))))
        plan = self.put("plan",{"coat":dict(slots=["top"],order=10,parts=["coat"],covers={"coat":["body"]})})
        wardrobe.split(full,plan,self.root/"set")
        base = json.loads((self.root/"set/base.json").read_text(encoding="utf8"))
        self.assertIn("contact",base)
        colors = np.load(next((self.root/"set/colors").glob("body.npy")))*.28209479+.5
        own = np.array([0xc0,0x80,0x60])/255
        off = np.abs(colors-own).max(1)
        self.assertGreater((off<.03).mean(),.5)
        # The shadow stays on the drawn neck: 12 of 68 rows, front half only. It may not spread below the collar.
        self.assertGreater((off>.2).mean(),.02)
        self.assertLess((off>.2).mean(),12/68/2)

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
        self.assertFalse([p for p in self.dress("stiff",skirt)["problems"] if not p.startswith("unlisted")])
        self.assertTrue((self.root/"stiff/preview.png").is_file())
        found = wardrobe.move(self.root/"stiff")["problems"]
        self.assertTrue(any(p.startswith("squat") and ("sinks" in p or "shows" in p) for p in found),found)
        self.assertFalse(any(p.startswith("rest") for p in found),found)

    def test_trim_on_bending_cloth_must_ride_on_it(self):
        leg = tube("leg","thigh_L","base",(62,98),7)
        self.put("base",dict(frame=[50,100,100],step=1.5,parts=BODY+[leg]))
        cloth = tube("skirt","pelvis","outer",(56,84),12)
        plate = dict(id="plate",kind="strand",bone="pelvis",layer="outer",color="909090",path=[[50,68,14.5],[50,75,14.5],[50,82,14.5]],
                     width=12,thickness=2.5,face=[0,0,1])
        def problems(name,**ride):
            bind = {"skirt":dict(bones=["pelvis","thigh_L"],blend=.05,follow=.9),**ride}
            item = dict(id="skirt",slots=["legs"],order=5,parts=[cloth,plate],covers={"skirt":["leg"]},
                        ignore={"skirt":["arm","waist","torso"]},rig=dict(bindings=bind))
            self.dress(name,item)
            return [p for p in wardrobe.move(self.root/name)["problems"] if "disappears" in p]
        found = problems("fixed")
        self.assertTrue(any(p.startswith("squat: plate disappears under skirt") for p in found),found)
        self.assertEqual(problems("riding",plate=dict(on="skirt",stiff=True)),[])

    def test_only_what_lies_outside_the_cloth_rides_on_it(self):
        from types import SimpleNamespace
        import numpy as np
        def wall(half,z):
            a,h = np.meshgrid(np.linspace(0,2*np.pi,90,endpoint=False),z)
            way = np.stack([np.cos(a),np.sin(a),0*a],-1).reshape(-1,3)
            return way*half+np.c_[np.zeros((a.size,2)),h.ravel()],way
        z = np.linspace(0,30,31)
        cloth,trim = wall(12,z),wall(13,z)
        inner = [np.concatenate(v) for v in zip(wall(10,z[8:]),wall(13,z[:8]))]
        for part,expected in ((trim,1),(inner,0)):
            xyz,way = np.concatenate([cloth[0],part[0]]),np.concatenate([cloth[1],part[1]])
            n = len(cloth[0])
            weights = np.zeros((len(xyz),2))
            # Cloth: the second bone takes over towards the lower end.
            weights[:n,0] = xyz[:n,2]/40+.1
            weights[:n,1] = 1-weights[:n,0]
            weights[n:,0] = 1
            info = {"cloth":dict(start=0,stop=n),"part":dict(start=n,stop=len(xyz))}
            runtime = SimpleNamespace(rig=dict(parts=info),weights=weights)
            self.assertEqual(len(wardrobe.resting(xyz,way,runtime,["cloth","part"],1.)),expected)

    def test_riders_copy_or_average_the_cloth(self):
        import numpy as np
        import rig
        bones = {"chest":dict(head=[0,0,1],tail=[0,0,2]),"thigh":dict(head=[0,0,1],tail=[0,0,0])}
        data = np.zeros((120,17))
        data[:60,2] = data[60:,2] = np.linspace(2,0,60)
        parts = {"trim":dict(start=60,stop=120,bone="chest"),"coat":dict(start=0,stop=60,bone="chest")}
        coat = {"bones":["chest","thigh"],"blend":.1}
        w = rig.skin(data,parts,bones,{"bindings":{"coat":coat,"trim":dict(on="coat")}})
        self.assertLess(abs(w[60:]-w[:60]).max(),.35)
        self.assertGreater(np.ptp(w[60:,1]),.9)
        w = rig.skin(data,parts,bones,{"bindings":{"coat":coat,"trim":dict(on="coat",stiff=True)}})
        self.assertLess(np.ptp(w[60:],axis=0).max(),1e-6)
        np.testing.assert_allclose(w.sum(1),1,atol=1e-5)
        for bad in (dict(on="hat"),dict(on="trim"),dict(on="coat",blend=.1)):
            with self.assertRaises(ValueError):
                rig.skin(data,parts,bones,{"bindings":{"coat":coat,"trim":bad}})

    def test_hem_follows_partly(self):
        import numpy as np
        import rig
        bones = {"chest":dict(head=[0,0,1],tail=[0,0,2]),"thigh":dict(head=[0,0,1],tail=[0,0,0])}
        data = np.zeros((2,17))
        data[:,2] = 2,0
        w = rig.skin(data,{"coat":dict(start=0,stop=2,bone="chest")},bones,
                     {"bindings":{"coat":{"bones":["chest","thigh"],"blend":.1,"follow":.3}}})
        np.testing.assert_allclose(w,[[1,0],[.7,.3]],atol=1e-6)

    def test_layered_garment_over_stocking_is_not_called_a_rider(self):
        from types import SimpleNamespace
        import numpy as np
        def wall(half,z):
            a,h = np.meshgrid(np.linspace(0,2*np.pi,90,endpoint=False),z)
            way = np.stack([np.cos(a),np.sin(a),0*a],-1).reshape(-1,3)
            return way*half+np.c_[np.zeros((a.size,2)),h.ravel()],way
        z = np.linspace(0,30,31)
        sock,skirt = wall(12,z),wall(13,z)
        xyz,way = np.concatenate([sock[0],skirt[0]]),np.concatenate([sock[1],skirt[1]])
        n = len(sock[0])
        weights = np.zeros((len(xyz),2))
        weights[:n,0] = xyz[:n,2]/40+.1; weights[:n,1] = 1-weights[:n,0]
        weights[n:,0] = 1
        info = {"stocking":dict(start=0,stop=n),"skirt":dict(start=n,stop=len(xyz))}
        runtime = SimpleNamespace(rig=dict(parts=info),weights=weights)
        self.assertEqual(wardrobe.resting(xyz,way,runtime,["stocking","skirt"],1.,owners={"stocking":"shoes","skirt":"skirt"}),[])
        weights[n:,0] = xyz[n:,2]/50+.2; weights[n:,1] = 1-weights[n:,0]
        self.assertEqual(wardrobe.resting(xyz,way,runtime,["stocking","skirt"],1.),[])

    def test_split_preserves_rig_bindings_validates_covers_and_autofades_inner(self):
        import numpy as np
        from PIL import Image
        bad = dict(SHIRT,covers={"shirt":[{"parts":["torso"],"y":[30,50]}]})
        with self.assertRaisesRegex(ValueError,"covers"):
            wardrobe.compose(self.wear(bad),self.root/"x")
        im = np.full((100,100,3),255,np.uint8)
        im[10:24,41:59] = (70,45,30)
        im[24:86,34:66] = (60,90,60)
        Image.fromarray(im).save(self.root/"sheet.png")
        head = dict(tube("head","head","base",(4,24),9),face=False)
        eye = dict(id="eye",kind="decal",host="head",bone="head",layer="face",color="202020",center=[50,14],radii=[2,2],lift=.5)
        torso = tube("torso","chest","base",(12,80),6)
        inner = dict(tube("inner","chest","inner",(12,80),8),color="c08060")
        outer = dict(tube("outer","chest","outer",(24,84),14),color="3c5a3c")
        full = self.put("full_cov",dict(
            frame=[50,100,100],step=1.5,parts=[head,eye,torso,inner,outer],
            contact={"strength":.6,"reach":8},
            rig=dict(bindings=dict(inner=dict(bones=["chest","pelvis"],blend=.04),outer=dict(bones=["chest","pelvis"],blend=.05))),
            projection=dict(sheet="sheet.png",background="ffffff",front=dict(origin=50)),
        ))
        plan = self.put("plan_cov",{
            "inner":dict(slots=["under"],order=5,parts=["inner"],covers={}),
            "outer":dict(slots=["over"],order=10,parts=["outer"],covers={"outer":["inner"]}),
        })
        wardrobe.split(full,plan,self.root/"set_cov")
        self.assertTrue((self.root/"set_cov/colors/inner.npy").is_file())
        self.assertFalse((self.root/"set_cov/colors/head.npy").exists())
        self.assertFalse((self.root/"set_cov/colors/eye.npy").exists())
        colors = np.load(self.root/"set_cov/colors/inner.npy")*.28209479+.5
        own = np.array([0xc0,0x80,0x60])/255
        off = np.abs(colors-own).max(1)
        self.assertGreater((off<.03).mean(),.5)
        self.assertLess((off>.2).mean(),12/68/2)
        item_outer = json.loads((self.root/"set_cov/items/outer.json").read_text(encoding="utf8"))
        self.assertIn("outer",item_outer["rig"]["bindings"])


if __name__ == "__main__":
    unittest.main()
