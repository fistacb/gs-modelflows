import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import install_skills


class CharacterRig(unittest.TestCase):
    def test_rig(self):
        work = Path("work").resolve()
        work.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            root = Path(tmp)
            with patch.object(install_skills,"global_target_dirs",return_value=[("test",root)]):
                install_skills.install_global("codex",names=["gs-character-rig"])
            scripts = root/"gs-character-rig/scripts"

            def run(command,*args,fail=False):
                result = subprocess.run([sys.executable,"-B",scripts/command,*args],
                                        cwd=root,capture_output=True)
                self.assertEqual(result.returncode!=0,fail,result.stderr)

            def part(bone,x,y,h,r,name=None):
                return dict(id=name or bone,bone=bone,layer="body",color="a85030",
                            rows=[[t,x-r,x+r,-r,r] for t in [y,y+h/2,y+h]])

            parts=[part("chest",50,28,26,11),part("head",50,5,20,10),
                   part("head",54,14,3,2,"eye"),part("chest",50,29,39,13,"cape")]
            for side,sign in [("_L",1),("_R",-1)]:
                for b,x,y,h in [("thigh",6,55,18),("shin",6,73,20),("foot",6,93,5),
                                ("upper_arm",15,29,13),("forearm",15,42,13),("hand",15,55,6)]:
                    parts.append(part(b+side,50+x*sign,y,h,3))
            parts.extend([part("upper_arm_L",65,30,21,4,"sleeve"),part("hand_L",65,57,12,1,"tool")])
            rig=dict(bindings={"sleeve":{"bones":["upper_arm_L","forearm_L"]}},
                     expressions={"blink":{"eye":{"scale":[1,1,.1]}}})
            config=dict(frame=[50,98,95],parts=parts,step=1.8,rig=rig)
            (root/"design.json").write_text(json.dumps(config))
            run("rig.py","build","design.json","result")
            out=root/"result"
            def load(name):
                return json.loads((out/name).read_text())
            self.assertEqual((out/"static/static.ply").read_bytes(),(out/"v1/master.ply").read_bytes())
            self.assertTrue(load("report.json")["physics"])
            self.assertFalse(load("report.json")["inactive"])
            self.assertIn("cape",load("physics/physics.json")["groups"])
            self.assertIn("shin_L",load("physics/physics.json")["colliders"])
            run("physics.py","bake","result/v1","wind","--project","result/physics",
                "--motion","result/physics/gust.json","--time","1.6")
            self.assertTrue(all(r["outside"]==0 for r in load("stress.json")))
            table=load("v1/expressions.json")["parts"]
            def span(name):
                return slice(table[name]["start"],table[name]["stop"])
            with np.load(out/"v1/skin_weights.npz") as sw:
                names=sw["bone_names"].tolist()
                weights=sw["weights"]
                self.assertTrue((weights[span("tool"),names.index("hand_L")]==1).all())
                self.assertEqual(set(np.flatnonzero(weights[span("sleeve")].sum(0))),
                                 {names.index("upper_arm_L"),names.index("forearm_L")})
            (root/"pose.json").write_text(json.dumps(dict(rotation={"forearm_L":[40,0,0]},
                                                          expression={"blink":1})))
            run("rig.py","pose","result/v1","pose.json","posed.ply")
            def points(p):
                return np.frombuffer(p.read_bytes().split(b"end_header\n",1)[1],"<f4").reshape(-1,17)
            rest=points(out/"v1/master.ply")
            wind=points(root/"wind/frame_00000.ply")
            self.assertFalse(np.allclose(wind[span("cape")],rest[span("cape")]))
            np.testing.assert_array_equal(wind[span("head")],rest[span("head")])
            self.assertEqual((out/"preview.png").read_bytes(), (out/"static/preview.png").read_bytes())
            self.assertNotEqual((root/"posed.png").read_bytes(), (out/"preview.png").read_bytes())
            posed=points(root/"posed.ply")
            np.testing.assert_array_equal(posed[span("hand_R")],rest[span("hand_R")])
            self.assertFalse(np.allclose(posed[span("tool")],rest[span("tool")]))
            self.assertLess(np.ptp(posed[span("eye"),2]),.2*np.ptp(rest[span("eye"),2]))
            run("rig.py","build","result/static","second")
            (root/"bad.json").write_text(json.dumps({"bones":{"chest":{"parent":"head"}}}))
            run("rig.py","build","result/static","bad","--plan","bad.json",fail=True)
