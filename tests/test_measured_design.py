import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"skills/gs-character-modeling/scripts"),str(ROOT/"skills/gs-character-rig/scripts")]
import character_layers
import measured_design as md
import wardrobe


class MeasuredDesign(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = {}
        self.cfg = dict(frame=[50,100,100],step=1.5,measurements="parts.json",parts=[],
                        wardrobe=dict(top=dict(order=1,parts=["shirt"],slots=["top"],covers=dict(shirt=["torso"]))))
        for name,bone,lo,hi,width in [
                ("head","head",4,24,9),("torso","chest",28,60,9),
                ("waist","pelvis",56,70,9),("shirt","chest",27,66,13)]:
            self.data[name] = dict(lit=dict(front="af7654"),rows=[
                [y,50-width,50+width,-width,width] for y in [lo,(hi+lo)/2,hi]])
            self.cfg["parts"].append(dict(id=name,bone=bone,layer="outer" if name=="shirt" else "base"))
        self.path = self.root/"intent.json"
        self.out = self.root/"run"
        self.measure()

    def measure(self):
        f = self.root/"parts.json"
        f.write_text(json.dumps(self.data))
        marks = self.root/"marks.json"
        marks.write_text("{}")
        image = self.root/"drawing"
        image.write_bytes(b"fixture")
        md.record(f,marks,image)

    def resolve(self):
        return md.resolve(self.cfg,self.root)

    def test_independent_sleeves(self):
        top = self.cfg["wardrobe"]["top"]
        for side,x,width in [("R",20,9),("L",80,12)]:
            arm,sleeve,bone = "arm_"+side,"sleeve_"+side,"upper_arm_"+side
            for name,w,layer in [(arm,4,"base"),(sleeve,width,"outer")]:
                self.cfg["parts"].append(dict(id=name,bone=bone,layer=layer))
                self.data[name] = dict(lit=dict(front="af7654"),
                    rows=[[y,x-w,x+w,-w,w] for y in (30,40,50)])
            self.data[sleeve].update(pair=dict(group="sleeves",side=side),
                visible=dict(front=[row[:3] for row in self.data[sleeve]["rows"]]))
            top["parts"].append(sleeve)
            top["covers"][sleeve] = [arm]
        self.measure()
        design,trace = self.resolve()
        for p in design["parts"]:
            if p["id"].startswith("sleeve"):
                self.assertEqual(p["rows"],self.data[p["id"]]["rows"])
                self.assertEqual(trace["parts"][p["id"]]["pair"]["side"],p["id"][-1])
        self.cfg["parts"][-1]["source"] = "sleeve_R"
        with self.assertRaisesRegex(ValueError,"wrong side"):
            self.resolve()
        self.cfg["parts"][-1].pop("source")
        top["covers"]["shirt"] += ["arm_R","arm_L"]
        with self.assertRaisesRegex(ValueError,"measure sleeves independently"):
            self.resolve()

    def test_reused_material(self):
        self.cfg["parts"][-1]["source"] = "torso"
        with self.assertRaisesRegex(ValueError,"independent measurements"):
            self.resolve()

    def test_stable_face_decal_is_flush(self):
        self.data["eye_R"] = dict(lit=dict(front="543628"),visible=dict(front=[[10,42,48],[12,41,49],[13,42,48]]),rows=[[10,42,48],[12,41,49],[14,42,48]])
        self.cfg["parts"].append(dict(id="eye_R",layer="face",kind="decal",host="head",bone="head"))
        self.measure()
        d,_ = self.resolve()
        eye = next(p for p in d["parts"] if p["id"]=="eye_R")
        self.assertEqual(eye["center"],[45,12])
        self.assertEqual(eye["contact"],0)
        self.assertEqual(eye["paint"]["views"],[])
        self.assertNotIn("lift",eye)
        self.assertIn("head",character_layers.rest(d))

    def test_real_pixels_to_separate_face_features(self):
        import subprocess
        from PIL import Image,ImageDraw
        root = self.root
        tool = ROOT/"skills/gs-character-modeling/scripts/measure_parts.py"
        self.cfg["measurements"]="measured/parts.json"
        self.cfg["frame"]=[50,100,100]
        self.cfg["parts"] = self.cfg["parts"][:1]
        self.cfg["wardrobe"]={}
        self.cfg["parts"][0].update(depth_ratio=.8,reason="front only")
        for name,role in [("eye_R","eye"),("eye_L","eye"),("brow_R","brow"),("brow_L","brow")]:
            self.cfg["parts"].append(dict(id=name,role=role,bone="head",host="head",
                layer="face",kind="decal" if role=="eye" else "strand"))
        for width in (8,13):
            im=Image.new("RGBA",(100,100))
            pen=ImageDraw.Draw(im)
            pen.rectangle((20,10,80,85),fill="#f6ceac")
            strokes={"head":[[[25,15],[25,70]]]}
            for side,x,w in [("R",30,width),("L",58,10)]:
                for role,y,h in [("eye",40,7),("brow",29,4)]:
                    pen.rectangle((x,y,x+w-1,y+h-1),fill="#472a25")
                    strokes[role+"_"+side]=[[[x+1,y+2],[x+w-2,y+2]]]
            im.save(root/"sheet.png")
            marks=dict(sheet="sheet.png",front=dict(strokes=strokes),pairs={
                k:dict(R=k+"_R",L=k+"_L") for k in ("eye","brow")})
            (root/"marks.json").write_text(json.dumps(marks))
            subprocess.run([sys.executable,"-B",str(tool),str(root/"marks.json"),str(root/"measured")],
                           check=True,stdout=subprocess.DEVNULL)
            design,trace=self.resolve()
            by_id={x["id"]:x for x in design["parts"]}
            self.assertEqual(trace["mode"],"new")
            self.assertEqual(trace["inherited"],[])
            self.assertEqual(by_id["eye_R"]["radii"][0],width/2)
            self.assertEqual(by_id["eye_L"]["radii"][0],5)
            self.assertEqual(by_id["brow_R"]["locks"][0]["path"][-1][0],29+width)
            if width==8:
                old=by_id
            else:
                for k in ("eye_L","brow_L"):
                    self.assertEqual(by_id[k],old[k])
        self.path.write_text(json.dumps(self.cfg))
        with contextlib.redirect_stdout(io.StringIO()):
            character_layers.build(self.path,self.out)
        self.assertEqual(set(md.read(self.out/"v1/parts.json")["parts"]),set(by_id))
        self.cfg["parts"][1]["source"]="eye_L"
        with self.assertRaisesRegex(ValueError,"wrong side"):
            self.resolve()

    def test_quarter_landmarks_only_from_verified_pixels(self):
        keys=["pupil_R","pupil_L","corner_R","corner_L","nose"]
        t={k:dict(visible=dict(front=[[5+i,10+i,14+i]],side=[[5+i,70,73]]),
                  side_axis=[80,-1]) for i,k in enumerate(keys)}
        t["jaw"]=dict(visible=dict(side=[[y,79,82] for y in range(5,10)]),side_axis=[80,-1])
        t["cheek"]=dict(visible=dict(front=[[y,4+y,20] for y in range(5,10)]))
        f=self.root/"quarter.json"
        f.write_text(json.dumps(t))
        image=self.root/"quarter.png"
        image.write_bytes(b"quarter")
        md.record(f,self.root/"marks.json",image)
        spec=dict(id="head",face=dict(quarter_measurements=f.name,turn="jaw",cheek="cheek",
            pairs=dict(pupils=keys[:2],corners=keys[2:4]),singles=dict(nose="nose")))
        result=md.measured_face(spec,t,self.root,{"parts":{}},{})
        self.assertEqual(result["quarter"]["marks"]["nose"]["depth"],9)
        self.assertEqual(result["quarter"]["cheek"][0],[9,5])
        self.assertEqual(result["turn"][0],[5,0])
        image.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"Remeasure"):
            md.measured_face(spec,t,self.root,{"parts":{}},{})
        spec["face"]={"quarter":{"marks":{}},"turn":[[0,0]]}
        with self.assertRaisesRegex(ValueError,"landmark IDs"):
            md.measured_face(spec,t,self.root,{"parts":{}},{})

    def test_independent_generation_and_dress(self):
        from unittest.mock import patch
        self.path.write_text(json.dumps(self.cfg))
        with contextlib.redirect_stdout(io.StringIO()):
            with patch.object(character_layers,"generate",side_effect=AssertionError("planning sampled a part")):
                run = wardrobe.prepare_units(self.path,self.out)
            original = character_layers.generate
            called = []
            def observe(part,*args):
                called.append(part["id"])
                return original(part,*args)
            with patch.object(character_layers,"generate",side_effect=observe):
                top = wardrobe.make_unit(run,"top")
                self.assertEqual(called,["shirt"])
                self.assertEqual(list(md.read(top/"parts.json")["parts"]),["shirt"])
                self.assertFalse((run/"units/body").exists())
                called.clear()
                wardrobe.make_unit(run,"body")
                self.assertEqual(called,["head","torso","waist"])
            with patch.object(character_layers,"generate",side_effect=AssertionError("resampled")):
                full = wardrobe.assemble_units(run)
                bare = self.root/"bare"
                wardrobe.dress(run/"set/body_only.json",bare)
                result = wardrobe.dress(run/"set/outfit.json",self.root/"dressed",bare)
                self.assertEqual(result["problems"],[])
                self.assertEqual(result["body"],md.read(bare/"wardrobe.json")["body"])
            # Equivalence only checks that decomposition did not alter the builder.
            character_layers.build(self.path,self.root/"control")
            self.assertEqual((full/"static.ply").read_bytes(),(self.root/"control/v1/static.ply").read_bytes())
            (top/"0.npz").write_bytes(b"stale")
            with self.assertRaisesRegex(ValueError,"changed unit"):
                wardrobe.unit_files(run,["top"])

    def test_replace_measured_item_without_body_generation(self):
        from unittest.mock import patch
        from PIL import Image
        self.cfg["contact"]={"strength":.4}
        self.path.write_text(json.dumps(self.cfg))
        with contextlib.redirect_stdout(io.StringIO()):
            v1 = wardrobe.prepare_units(self.path,self.out)
            wardrobe.make_unit(v1,"body")
            wardrobe.make_unit(v1,"top")
            wardrobe.assemble_units(v1)
            bare=self.root/"bare"
            wardrobe.dress(v1/"set/body_only.json",bare)
            shirt=self.data["shirt"]
            shirt["rows"][1][1]-=1
            shirt["visible"]={"front":[[30,37,63]]}
            source=self.root/"replacement.png"
            Image.new("RGB",(100,100),"blue").save(source)
            marks=self.root/"item_marks.json"
            marks.write_text(json.dumps(dict(frame=self.cfg["frame"],front={"origin":50})))
            measurement=self.root/"item.json"
            measurement.write_text(json.dumps(dict(shirt=shirt)))
            md.record(measurement,marks,source)
            self.cfg["item_measurements"]={"top":"item.json"}
            self.path.write_text(json.dumps(self.cfg))
            v2=wardrobe.prepare_units(self.path,self.out,"different shirt width")
            self.assertEqual(md.read(v2/"measurement.json")["parts"]["shirt"]["measurement_set"],"item/top")
            with self.assertRaisesRegex(ValueError,"changed inputs"):
                wardrobe.make_unit(v2,"top",v1)
            wardrobe.make_unit(v2,"top")
            with patch.object(character_layers,"generate",side_effect=AssertionError("resampled")):
                wardrobe.make_unit(v2,"body",v1)
                wardrobe.assemble_units(v2)
                outfit=self.root/"mix.json"
                outfit.write_text(json.dumps(dict(base=str(v1/"set/base.json"),items=[str(v2/"set/items/top.json")])))
                result=wardrobe.dress(outfit,self.root/"mix",bare)
                self.assertEqual(result["problems"],[])
                self.assertEqual(result["skeleton"],md.read(bare/"wardrobe.json")["skeleton"])
                self.assertNotEqual(md.digest(v1/"units/top/static.ply"),md.digest(v2/"units/top/static.ply"))
                self.assertEqual(md.digest(v1/"units/body/static.ply"),md.digest(v2/"units/body/static.ply"))

    def test_generation_to_outfit(self):
        self.path.write_text(json.dumps(self.cfg))
        with contextlib.redirect_stdout(io.StringIO()):
            character_layers.build(self.path,self.out)
            run = self.out/"v1"
            self.assertEqual(md.read(run/"design.json")["parts"][-1]["rows"],self.data["shirt"]["rows"])
            self.assertEqual(md.read(run/"audit.json")["depth"]["shirt"],"measured")
            folder = self.root/"set"
            wardrobe.split(run/"design.json",run/"plan.json",folder)
            body = self.root/"bare"
            wardrobe.dress(folder/"body_only.json",body)
            result = wardrobe.dress(folder/"outfit.json",self.root/"full",body)
            self.assertEqual(result["problems"],[])
            self.assertEqual(result["body"],md.read(body/"wardrobe.json")["body"])

    def test_measurement_change_and_tamper(self):
        self.data["shirt"]["rows"][1][1] -= 2
        self.measure()
        self.assertEqual(self.resolve()[0]["parts"][-1]["rows"][1][1],35)
        (self.root/"parts.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"Remeasure"):
            self.resolve()
        self.measure()
        (self.root/"drawing").write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError,"Remeasure"):
            self.resolve()

    def test_order_and_overrides(self):
        shirt = self.cfg["parts"][-1]
        for key in ["rows","color","hidden_rows","depth_ratio"]:
            shirt[key] = 1
            with self.assertRaises(ValueError):
                self.resolve()
            del shirt[key]
        self.cfg["wardrobe"]["top"]["covers"] = {}
        with self.assertRaisesRegex(ValueError,"covers"):
            self.resolve()

    def test_clearance(self):
        self.data["shirt"]["rows"][1][1] = 42
        self.measure()
        with self.assertRaisesRegex(ValueError,"insufficient clearance"):
            self.resolve()
        self.data["shirt"]["hidden"] = dict(front=[dict(side="left",y=[40,50],by="cape")])
        self.measure()
        self.cfg["parts"][-1].update(infer_edges=True,reason="cape covers left edge")
        design,trace = self.resolve()
        self.assertEqual(design["parts"][-1]["rows"][1][1:3],[39.5,63])
        self.assertEqual(len(trace["parts"]["shirt"]["extensions"]),1)

    def test_constrain_only_unobserved_body_at_initial_resolution(self):
        spec = self.cfg["parts"][1]
        original = [[y,32,52,-9,9] for y in (28,44,60)]
        spec.update(hidden_rows=original,reason="covered by clothing")
        self.data["torso"].pop("rows")
        self.measure()
        design,trace = self.resolve()
        self.assertTrue(trace["parts"]["torso"]["front_constraints"])
        torso = design["parts"][1]
        for y,l,r,b,f in torso["rows"]:
            self.assertEqual((l,r,b,f),(38.5,58.5,-9,9))
        self.assertEqual(original[0][1:3],[32,52])
        self.assertEqual(design["parts"][-1]["rows"],self.data["shirt"]["rows"])

    def test_observed_clothing_limits_only_hidden_edge(self):
        item = dict(id="inside",rows=[[y,0,59,-5,5] for y in (30,40,50)])
        data = dict(visible=dict(front=[[y,42,59] for y in (30,40,50)]),
                    hidden=dict(front=[dict(side="left",y=[30,40])]))
        data["rows"] = item["rows"]
        plans = md.front_plan([dict(id="inside",infer_edges=True),dict(id="outer")],
            {"outer":"top"},{"top":dict(covers=dict(outer=["inside"]))},
            dict(inside=data,outer=self.data["shirt"]),1.5)
        item["rows"] = plans["inside"][0]
        self.assertEqual(item["rows"][0][1:3],[38.5,59])
        self.assertEqual(item["rows"][-1][1:3],[0,59])

    def test_simplified_rows_cannot_crop_visible_front(self):
        data = dict(rows=[[y,-2,2,-1,1] for y in (0,2,4)],
                    visible=dict(front=[[1,-4,-1],[1,1,3]]))
        rows,log = md.front_plan([dict(id="part")],{},{},dict(part=data),1)["part"]
        self.assertEqual(rows[1],[1,-4,3,-1,1])
        self.assertTrue(log["visible_limits"])
        self.assertEqual(len(data["rows"]),3)

    def test_limits_cross_occluded_intermediate_layer(self):
        heights = (0,1,2)
        specs = [dict(id="base",reason="covered",hidden_rows=[[y,-9,9,-2,2] for y in heights]),
                 dict(id="middle",infer_edges=True),dict(id="outer")]
        table = dict(outer=dict(rows=[[y,-8,8,-7,7] for y in heights]),
                     middle=dict(rows=[[y,-10,10,-5,5] for y in heights],
                                 hidden=dict(front=[dict(side=k,y=[0,2]) for k in ("left","right")]),
                                 visible=dict(front=[[y,-3,3] for y in heights])))
        plans = md.front_plan(specs,dict(middle="a",outer="b"),
            dict(a=dict(covers=dict(middle=["base"])),b=dict(covers=dict(outer=["middle"]))),table,1)
        self.assertEqual(plans["base"][0][1][1:3],[-6,6])
        self.assertEqual(plans["middle"][0][1][1:3],[-7,7])
        self.assertEqual(plans["outer"][0],table["outer"]["rows"])

    def test_asymmetric_opening_projects_to_observed_edges(self):
        from shared.cloth import Sheet
        p = dict(id="outer",kind="cloth",opening=20,exponent=4,
                 rows=[[y,-10,10,-5,5] for y in (0,1,2)])
        data = dict(visible=dict(front=[[y,l,r] for y in (0,1,2) for l,r in [(-10,-2),(5,10)]]))
        md.measured_opening(p,data,{})
        q = Sheet(p,md.profile(p)).at(3,21)[0]
        self.assertAlmostEqual(q[1,0,0],5)
        self.assertAlmostEqual(q[1,-1,0],-2)

    def test_open_lining_depth_uses_support_without_moving_front(self):
        import numpy as np
        from shared.cloth import Sheet
        inside = dict(id="inner",rows=[[y,-8,8,-9,9] for y in (0,5,10)])
        outer = dict(id="outer",kind="cloth",opening=30,thickness=1,
                     rows=[[y,-12,12,-3,3] for y in (0,5,10)])
        with self.assertRaises(md.ClearanceError):
            md.enclose(outer,inside,1)
        md.fit_layers(outer,[inside],{},1,{},dict(under=["inner"]))
        self.assertTrue(outer["supports"])
        sheet = Sheet(outer,md.profile(outer))
        q = sheet.at(11,61)[0]
        before = q.copy()
        after,_ = sheet.drape(q,1)
        np.testing.assert_array_equal(before[...,:2],after[...,:2])
        md.enclose(outer,inside,1)

    def test_front_priority_across_sources(self):
        original = self.data["shirt"]["rows"]
        for row in original:
            row[3:] = [3,4]
        self.measure()
        design,trace = self.resolve()
        fitted = design["parts"][-1]["rows"]
        self.assertTrue(trace["parts"]["shirt"]["depth_adjustments"])
        self.assertEqual(trace["parts"]["shirt"]["origin"],"measured+inferred")
        for y,l,r,b,f in fitted:
            self.assertEqual((l,r),(37,63))
            if 28<=y<=60:
                self.assertLessEqual(b,-10.5)
                self.assertGreaterEqual(f,10.5)
        self.data["shirt"]["rows"] = [row[:3] for row in original]
        self.cfg["parts"][-1].update(depth_ratio=1/26,depth_center=3.5,reason="occluded")
        self.measure()
        self.assertEqual(self.resolve()[0]["parts"][-1]["rows"],fitted)

    def test_layer_scale_and_span(self):
        for unit in (1,7):
            def part(name,r,d):
                return dict(id=name,rows=[[y*unit,-r*unit,r*unit,-d*unit,d*unit] for y in range(5)])
            outer = part("outer",5,1)
            md.fit_layers(outer,[part("inside",3,4)],{},unit,{},dict(under=["inside"]),[unit,3*unit])
            for y,l,r,b,f in outer["rows"]:
                self.assertEqual((l,r),(-5*unit,5*unit))
                self.assertEqual(f,5*unit if unit<=y<=3*unit else unit)

    def test_mount_overhang_requires_contact(self):
        host = md.profile(dict(self.data["torso"],id="support"))
        part = dict(id="trim",rows=[[y,48,52,-1,2] for y in (26,30,32)])
        log = {}
        md.mount(part,host,1,"front",log)
        self.assertEqual(part["rows"][0],[26,48,52,10,13])
        self.assertEqual(log["mount_estimates"],[[26,"front",10]])
        with self.assertRaisesRegex(ValueError,"no supporting surface"):
            md.mount(dict(id="free",rows=[[y,48,52,-1,2] for y in range(3)]),host,1,"front")

    def test_mount_on_garment(self):
        self.cfg["parts"].append(dict(id="pin",bone="chest",layer="gear",host="shirt"))
        self.cfg["wardrobe"]["top"]["parts"].append("pin")
        self.data["pin"] = dict(color=dict(front="eeeeee"),rows=[[y,48,52,-1,2] for y in (34,36,38)])
        self.measure()
        design,trace = self.resolve()
        self.assertEqual(design["parts"][-1]["rows"][0],[34,48,52,14.5,17.5])

    def test_missing_depth(self):
        self.data["torso"]["rows"] = [r[:3] for r in self.data["torso"]["rows"]]
        self.measure()
        with self.assertRaisesRegex(ValueError,"explain"):
            self.resolve()
        self.cfg["parts"][1].update(depth_ratio=1,reason="side occluded")
        design,trace = self.resolve()
        self.assertEqual(design["parts"][1]["rows"][0],[28,41,59,-9,9])
        self.assertIn("depth",trace["parts"]["torso"])

    def test_revision_limit(self):
        self.path.write_text(json.dumps(self.cfg))
        for i in range(1,4):
            _,_,out = md.prepare(self.path,self.out,None if i==1 else "review")
            out.mkdir(parents=True)
            (out/"audit.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"Two corrections"):
            md.prepare(self.path,self.out,"again")

    def test_cloth_opening_preserves_both_edges(self):
        import numpy as np
        from shared.cloth import Sheet
        from shared.geometry import Profile
        profile = Profile(dict(id="coat",sections=[[y,50,20,20,-20] for y in (0,20,40)]))
        sheet = Sheet(dict(id="coat",opening=[[0,20,35],[40,30,50]]),profile)
        _,_,angles,_ = sheet.at(5,21)
        np.testing.assert_allclose(np.degrees(angles[[0,-1],0]),[35,50])
        np.testing.assert_allclose(np.degrees(angles[[0,-1],-1]),[340,330])

    def test_refresh_cloth_edges(self):
        design,_ = self.resolve()
        design["reference"] = {"sheet":"drawing"}
        shirt = design["parts"][-1]
        shirt.update(kind="cloth",hem=[[0,3],[180,9]],bone="upper_arm_R")
        (self.root/"base.json").write_text(json.dumps(design))
        self.cfg.update(base_design="base.json",parts=[dict(id="shirt",edges=True)])
        self.data["shirt"].update(visible=dict(front=[[27,35,65]]),
            hidden=dict(front=[dict(side="right",y=[26,28])]),pair=dict(group="arms",side="R"))
        self.measure()
        current,trace = self.resolve()
        self.assertEqual(current["parts"][-1]["rows"][0][1:3],[35,63])
        self.assertEqual(current["parts"][-1]["hem"],shirt["hem"])
        self.data["shirt"]["pair"]["side"]="L"
        self.measure()
        with self.assertRaisesRegex(ValueError,"wrong side"):
            self.resolve()

    def test_measured_update_keeps_existing_sculpt(self):
        design,_ = self.resolve()
        design["reference"] = {"sheet":"drawing"}
        design["parts"].extend([
            dict(id="eyes",layer="face",kind="decal",host="head",bone="head"),
            dict(id="hand",layer="base",kind="hand",bone="hand_R",curl=.35),
            dict(id="lace",layer="trim",kind="stitches",host="shirt",bone="chest"),
        ])
        design["parts"][3].update(flutes={"count":9},hem=[[0,1],[90,8]])
        self.cfg["wardrobe"]["top"]["parts"].append("lace")
        (self.root/"base.json").write_text(json.dumps(design))
        self.cfg.update(base_design="base.json",parts=[dict(id="head",measure_color=True)])
        self.data["head"]["lit"]["front"] = "eeab98"
        self.measure()
        current,trace = self.resolve()
        self.assertEqual(current["parts"][0]["color"],"eeab98")
        self.assertEqual(current["parts"][1:],design["parts"][1:])
        self.assertEqual(trace["parts"]["lace"]["source"],"base_design")
        self.cfg["parts"][0]["rows"] = []
        with self.assertRaisesRegex(ValueError,"replacement geometry"):
            self.resolve()

    def test_measured_horizontal_arm_and_fingers(self):
        for name,kind,l,r in [("arm","tube_x",58,78),("fingers","hand",78,92)]:
            self.data[name] = dict(lit=dict(front="ffcaaa"),
                                   visible=dict(front=[[y,l,r] for y in range(31,37)]))
            part = dict(id=name,layer="base",bone="hand_L",kind=kind,reason="side occluded")
            if kind=="hand":
                part.update(direction=[1,0,0],up=[0,0,-1],thumb=[0,-1,0])
            self.cfg["parts"].append(part)
        self.measure()
        design,_ = self.resolve()
        parts = {p["id"]:p for p in design["parts"]}
        self.assertEqual(parts["arm"]["x"],[58,78])
        self.assertEqual(parts["fingers"]["wrist"],[78,34,0])
        self.assertEqual(parts["fingers"]["length"],14)
        self.path.write_text(json.dumps(self.cfg))
        with contextlib.redirect_stdout(io.StringIO()):
            character_layers.build(self.path,self.out)
        self.assertEqual(set(md.read(self.out/"v1/parts.json")["parts"]),set(parts))

    def test_fit_only_moves_hidden_edges(self):
        design,_ = self.resolve()
        design["reference"] = {"sheet":"drawing"}
        design["parts"][-1]["rows"][1][1] = 42
        (self.root/"base.json").write_text(json.dumps(design))
        self.cfg.update(base_design="base.json",parts=[dict(id="shirt",fit_inside=True)])
        with self.assertRaisesRegex(ValueError,"clearance"):
            self.resolve()
        self.data["shirt"]["hidden"] = {"front":[dict(side="left",y=[28,60],by="cape")]}
        self.measure()
        current,trace = self.resolve()
        self.assertTrue(trace["parts"]["shirt"]["extensions"])
        self.assertEqual(current["parts"][:-1],design["parts"][:-1])
        self.assertTrue(all(row[2]==63 for row in current["parts"][-1]["rows"]))

    def test_visible_islands_and_occlusion(self):
        import numpy as np
        from shared.drawing_parts import visible_runs,seen
        self.assertEqual(visible_runs(np.array([[1,1,0,1,0]],bool)),[[0,0,2],[0,3,4]])
        y = np.arange(4)
        beyond = np.array([1,0,0,0])
        self.assertEqual(seen(y,np.array([4,12,12,12]),beyond)[0],4)
        self.assertEqual(seen(y,np.array([16,6,6,6]),beyond,True)[0],16)

    def test_panel_gap_and_lining(self):
        import numpy as np
        from shared.character_shapes import shape
        self.data["shirt"] = dict(lit=dict(front="ffffff"),visible=dict(
            front=[[y,l,l+4] for y in range(31,40) for l in (44,52)]))
        self.cfg["parts"][-1].update(kind="panel",side="back")
        self.measure()
        design,_ = self.resolve()
        p = design["parts"][-1]
        q,_,_,_,_ = shape(p,[],1.5,None,{},None)
        self.assertFalse(((q[:,0]>=48)&(q[:,0]<52)).any())
        self.assertTrue(np.all(q[:,2]<=-np.sqrt(81-(q[:,0]-50)**2)-1.5+1e-7))

    def test_back_only_fills_observed_spans(self):
        data = dict(back_axis=100,visible=dict(front=[[5,20,24],[5,36,40]],
                                               back=[[5,50,68],[5,74,77]]))
        log = {}
        self.assertEqual(md.panel_runs(data,"back",log),[[5,20,26],[5,32,40]])
        self.assertEqual(log["back_pixels"],6)
        self.assertEqual(md.panel_runs(data,"front",{}),data["visible"]["front"])

    def test_opening_is_empty_but_back_still_collides(self):
        cloth = dict(id="cape",kind="cloth",opening=75,thickness=1,
                     rows=[[y,-10,10,-10,10] for y in (0,10,20)])
        def support(z):
            return dict(id="support",rows=[[y,-3,3,z-3,z+3] for y in (0,10,20)])
        md.enclose(cloth,support(9),1)
        with self.assertRaisesRegex(ValueError,"intersects"):
            md.enclose(cloth,support(-9),1)
