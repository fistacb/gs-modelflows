import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from shared.texture_sampling import prepare_texture


class Workflow(unittest.TestCase):
    def setUp(self):
        Path("work").mkdir(exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir="work")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def cli(self, tool, *args, error=None):
        script = Path("skills", "gs-"+tool+"-modeling", "scripts",
                      "mascot.py" if tool=="mascot" else "character_layers.py").resolve()
        result = subprocess.run([sys.executable, "-B", script, *args], cwd=self.root,
                                capture_output=True)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_white(self):
        img = np.full((7,7,4), 255, np.uint8)
        img[1:-1,1:-1,:3] = [50,60,70]
        img[3,3,:3] = 255
        clean = prepare_texture(img,245)
        self.assertEqual(clean[0,0].tolist(), [50,60,70,0])
        self.assertEqual(clean[3,3].tolist(), [255]*4)
        np.testing.assert_array_equal(prepare_texture(img), img)

    def test_character(self):
        for name, scale in [("f",1),("s",2)]:
            a = np.zeros((20*scale,20*scale),np.uint8)
            a[2*scale:15*scale+1,5*scale:15*scale+1] = 255
            Image.fromarray(a).save(self.root/(name+".png"))
        part = dict(id="coat",color="905010",bone="chest",layer="outer",
                    masks=["f.png","s.png"],origin=20,facing=-1,anchors=[[2,4],[15,30]])
        design = dict(frame=[10,16,15],step=1,parts=[part])
        path = self.root/"d.json"
        path.write_text(json.dumps(design))
        self.cli("character",path,"a")
        data = json.loads((self.root/"a/parts.json").read_text(encoding="utf8"))
        self.assertEqual(data["parts"]["coat"]["rows"][0],[2,5,15,-5,5])
        part["masks"].pop()
        path.write_text(json.dumps(design))
        self.cli("character",path,"b",error=b"depth_ratio")
        part["depth_ratio"]=.65
        path.write_text(json.dumps(design))
        self.cli("character",path,"b","--before","a",error=b"unexpected edits")
        self.cli("character",path,"c","--before","a","--allow","coat")
        audit=json.loads((self.root/"c/audit.json").read_text(encoding="utf8"))
        self.assertEqual(audit["changed"],["coat"])
        self.assertEqual(audit["depth"]["coat"],"estimated")

    def test_mascot(self):
        cfg=json.loads(Path("skills/gs-mascot-modeling/examples/pear.json").read_text(encoding="utf8"))
        (self.root/"manual.json").write_text(json.dumps(cfg))
        self.cli("mascot","build","manual.json","run","--require-measurements",error=b"section_plan")
        sections=cfg["parts"][0].pop("sections")
        for view in ("front","side"):
            img=np.zeros((256,256,4),np.uint8)
            for y,x,r,near,far in sections:
                l,h=(x-r,x+r) if view=="front" else (128-near,128-far)
                img[y,l:h+1,3]=255
            Image.fromarray(img).save(self.root/(view+".png"))
            self.cli("mascot","measure",view+".png",view)
        plan=dict(front="front/rows.json",side="side/rows.json",front_y=[0,255],
                  side_y=[0,255],side_axis=128,samples=[dict(y=r[0]) for r in sections])
        (self.root/"plan.json").write_text(json.dumps(plan))
        cfg["parts"][0]["section_plan"]="plan.json"
        cfg["front"]="front/mask.png"
        (self.root/"d.json").write_text(json.dumps(cfg))
        self.cli("mascot","build","d.json","run","--require-measurements")
        result=json.loads((self.root/"run/design.json").read_text(encoding="utf8"))
        self.assertEqual(result["parts"][0]["sections"],sections)
        self.cli("mascot","pack","run","pack.zip",error=b"warning-reason")
        self.cli("mascot","pack","run","pack.zip","--warning-reason","sparse test mask")
        self.assertTrue((self.root/"run/warning_decisions.jsonl").exists())
