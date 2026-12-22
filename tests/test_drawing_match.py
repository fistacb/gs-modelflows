import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path[:0] = [str(Path("skills/gs-character-rig/scripts").resolve())]
import wardrobe

BUILD = Path("skills/gs-character-modeling/scripts/character_layers.py").resolve()


class DrawingMatch(unittest.TestCase):
    """The builder must refuse a model that leaves the measured procedure."""

    def setUp(self):
        Path("work").mkdir(exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir="work")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        sheet = Image.new("RGB",(200,120),"white")
        masks = [Image.new("L",(200,120)) for _ in range(2)]
        for x,m in zip((50,150),masks):
            for d,fill in ((ImageDraw.Draw(sheet),"#b04030"),(ImageDraw.Draw(m),255)):
                d.rectangle([x-25,10,x+25,109],fill=fill)
        ImageDraw.Draw(sheet).rectangle([25,60,175,109],fill="#3050a0")
        ImageDraw.Draw(sheet).rectangle([76,0,124,119],fill="white")
        sheet.save(self.root/"sheet.png")
        for n,m in zip("fs",masks):
            m.save(self.root/(n+".png"))
        self.part = dict(id="body",bone="chest",layer="base",color="b04030",masks=["f.png","s.png"],origin=150,facing=-1,
                         heights=[10,35,60,85,109],exponent=2.6,close=["top","bottom"])

    def build(self, *parts, **extra):
        design = dict(frame=[50,110,100],step=1.5,parts=list(parts),**extra,projection=dict(sheet="sheet.png",background="ffffff",
                      front=dict(origin=50,crop=[0,0,100,120]),right=dict(origin=150,crop=[100,0,200,120])))
        (self.root/"d.json").write_text(json.dumps(design),encoding="utf8")
        out = self.root/f"o{len(list(self.root.glob('o*')))}"
        run = subprocess.run([sys.executable,"-B",str(BUILD),str(self.root/"d.json"),str(out)],capture_output=True,text=True,encoding="utf8",errors="replace")
        self.assertTrue((out/"audit.json").exists(),run.stderr)
        audit = json.loads((out/"audit.json").read_text(encoding="utf8"))
        self.assertEqual(run.returncode==0,audit["status"]=="passed",run.stderr)
        return audit

    def test_measured_model_passes(self):
        audit = self.build(self.part)
        self.assertEqual(audit["violations"],{})
        self.assertEqual(audit["status"],"passed")

    def test_typed_sections_need_the_users_approval(self):
        part = {k:v for k,v in self.part.items() if k not in ("masks","origin","facing","heights")}
        part["rows"] = [[y,25,75,-25,25] for y in (10,60,109)]
        audit = self.build(part)
        self.assertEqual(list(audit["violations"]),["rows:body"])
        note = dict(rule="rows:body",why="no side view",approved="yes, use rows")
        audit = self.build(part,deviations=[note])
        self.assertEqual((audit["status"],audit["approved_deviations"]),("passed",[note]))

    def test_repainted_or_misshapen_model_fails(self):
        audit = self.build(dict(self.part,paint=dict(views=[])))
        self.assertIn("paint:body",audit["violations"])
        self.assertTrue(any(k.startswith("front:") for k in audit["violations"]))

    def test_hidden_part_must_stay_hidden(self):
        inner = dict(id="core",bone="chest",layer="base",color="ffffff",hidden="inside",close=["top","bottom"])
        fine = dict(inner,rows=[[y,40,60,-10,10] for y in (30,60,90)])
        self.assertEqual(self.build(self.part,fine)["violations"],{})
        out = dict(inner,rows=[[y,40,60,-10,40] for y in (30,60,90)])
        self.assertIn("hidden:core",self.build(self.part,out)["violations"])

    def test_split_keeps_the_drawing_and_refuses_a_failed_design(self):
        inner = dict(id="core",bone="chest",layer="base",color="ffffff",hidden="inside",close=["top","bottom"],
                     rows=[[y,40,60,-10,10] for y in (30,60,90)])
        plan = self.root/"plan.json"
        plan.write_text(json.dumps(dict(coat=dict(slots=["top"],order=1,parts=["body"],covers=dict(body=["core"])))),encoding="utf8")
        self.assertEqual(self.build(self.part,inner)["status"],"passed")
        wardrobe.split(self.root/"d.json",plan,self.root/"set")
        coat = json.loads((self.root/"set/items/coat.json").read_text(encoding="utf8"))["parts"][0]
        self.assertIn("baked",coat)
        colors = np.load(self.root/"set/colors/body.npy")*.28209479+.5
        close = lambda c: (np.abs(colors-np.array(c)/255).max(1)<.08).mean()
        self.assertGreater(close((176,64,48)),.3)
        self.assertGreater(close((48,80,160)),.3)
        self.assertNotIn("projection",json.loads((self.root/"set/base.json").read_text(encoding="utf8")))
        self.build(self.part,dict(inner,rows=[[y,40,60,-10,40] for y in (30,60,90)]))
        with self.assertRaises((ValueError,SystemExit)):
            wardrobe.split(self.root/"d.json",plan,self.root/"bad")
        self.assertFalse((self.root/"bad/base.json").exists())


if __name__ == "__main__":
    unittest.main()
