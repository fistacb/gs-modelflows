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
            parts[-1]["material"] = "metal"
            (root/"theme.json").write_text(json.dumps({"parts":{"cape":{"surface":{"type":"yarn","pitch":14}}}}))
            rig=dict(bindings={"sleeve":{"bones":["upper_arm_L","forearm_L"]}},
                     expressions={"blink":{"eye":{"scale":[1,1,.1]}}})
            config=dict(frame=[50,98,95],parts=parts,step=1.8,rig=rig,
                        face_fit=dict(host="head",lifts=dict(eye=.6)))
            (root/"design.json").write_text(json.dumps(config))
            outfit = {"remove":["cape"],"parts":[dict(id="cape",color="a85030",physics="cape",
                      fit=dict(host="chest",hide=True,bands=[[0,1.2,1.2],[.6,1.3,1.3],[1.5,1.4,1.4]]))]}
            (root/"outfit.json").write_text(json.dumps(outfit))
            run("rig.py","build","design.json","result","--theme","theme.json","--outfit","outfit.json")
            out=root/"result"
            def load(name):
                return json.loads((out/name).read_text())
            self.assertEqual((out/"static/static.ply").read_bytes(),(out/"v1/master.ply").read_bytes())
            self.assertGreater(load("static/audit.json")["outfit"]["hidden"]["chest"],0)
            self.assertAlmostEqual(load("static/audit.json")["face_fit"]["eye"]["after"],.6,places=4)
            self.assertTrue(load("report.json")["physics"])
            self.assertFalse(load("report.json")["inactive"])
            self.assertIn("cape",load("physics/physics.json")["groups"])
            self.assertIn("shin_L",load("physics/physics.json")["colliders"])
            run("physics.py","bake","result/v1","wind","--project","result/physics",
                "--motion","result/physics/gust.json","--time","1.6")
            self.assertTrue(all(r["outside"]==0 for r in load("stress.json")))
            table=load("v1/expressions.json")["parts"]
            self.assertEqual(table["tool"]["material"],"metal")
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
            target = root/"standalone"
            with patch.object(install_skills,"global_target_dirs",return_value=[("test",target)]):
                install_skills.install_global("codex",names=["gs-render"])
            scripts = target/"gs-render/scripts"
            run("render.py","still","result/static/static.ply","test.png",
                "--size","80","120","--background","transparent")
            from PIL import Image
            with Image.open(root/"test.png") as image:
                self.assertEqual(image.size,(80,120))
                self.assertEqual(image.getchannel("A").getextrema()[0],0)
                self.assertGreater(image.getchannel("A").getextrema()[1],0)
            run("render.py","still","result/static/static.ply","test.png",fail=True)
            (root/"materials.json").write_text(json.dumps({"parts":{"tool":"glass"}}))
            Image.new("RGB",(32,16),"skyblue").save(root/"env.png")
            run("render.py","still","result/static/static.ply","lit.png","--size","80","120",
                "--materials","materials.json","--environment","env.png","--background","transparent")
            self.assertNotEqual((root/"lit.png").read_bytes(),(root/"test.png").read_bytes())
            keys = [dict(time=t, rotation={"forearm_L":[90*t,0,0]}, expression={"blink":t})
                    for t in (0,1)]
            (root/"clip.json").write_text(json.dumps(dict(duration=1,keys=keys)))
            for mode,options in [
                ("turntable",["--seconds","1","--pose","pose.json"]),
                ("motion",["--motion","clip.json","--physics","result/physics",
                           "--scene","result/physics/gust.json"])]:
                run("render.py",mode,"result/v1",mode+".mp4","--reflect","--size","80","120","--fps","4",*options)
                import imageio_ffmpeg
                frames = imageio_ffmpeg.read_frames(str(root/(mode+".mp4")))
                self.assertEqual(next(frames)["size"],(80,120))
                data = list(frames)
                self.assertEqual(len(data),4)
                self.assertNotEqual(data[0],data[1])
