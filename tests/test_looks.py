import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from shared.themes import apply_looks, apply_theme
from shared.textures import crop, draw, evaluate, seam

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys,"path",[str(ROOT/"skills/gs-character-modeling/scripts"),*sys.path]):
    import character_audit
    import character_layers


def design(**extra):
    rows = [[10,40,60,-10,10],[40,30,70,-20,20],[70,40,60,-10,10]]
    parts = [dict(id="body",bone="chest",layer="body",color="808080",rows=rows),
             dict(id="cape",kind="shell",bone="chest",layer="coat",color="406080",inner_color="203040",
                  rim_color="ffffff",thickness=3,rows=[[y,l-6,r+6,b-6,f+6] for y,l,r,b,f in rows],
                  cut=[[35,5],[65,5],[65,80],[35,80]]),
             dict(id="strand",kind="tube",bone="head",layer="hair",color="a05030",path=[[20,10,0],[15,40,4],[20,70,0]],r=5),
             dict(id="ring",kind="torus",bone="chest",layer="gear",color="909090",center=[90,40,0],R=12,r=4),
             dict(id="roll",kind="tube_x",bone="chest",layer="gear",color="705040",spiral_color="ffffff",x=[80,110],y=70,z=0,r=6),
             dict(id="eye",kind="decal",host="body",bone="head",layer="face",color="101010",center=[50,35],radii=[3,3])]
    return dict(dict(frame=[50,80,80],step=1,seed=1,parts=parts),**extra)


class Looks(unittest.TestCase):
    def build(self, cfg, tiles=None):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name,image in (tiles or {}).items():
                Image.fromarray(image).save(tmp/name)
            (tmp/"d.json").write_text(json.dumps(cfg),encoding="utf8")
            with patch.object(character_layers,"preview"):
                character_layers.build(tmp/"d.json",tmp/"out")
            state = json.loads((tmp/"out/parts.json").read_text(encoding="utf8"))
            raw = (tmp/"out/static.ply").read_bytes()
            data = np.frombuffer(raw[raw.index(b"end_header\n")+11:],"<f4").reshape(-1,17)
            return state["parts"],{k:data[p["start"]:p["stop"]] for k,p in state["parts"].items()}

    def test_whole_model_and_parts(self):
        _,plain = self.build(design())
        for look,material in (("gem","glass"),("metal","metal"),("anime",None)):
            info,cloud = self.build(design(look=look))
            for k in ("body","cape","strand","ring","roll"):
                self.assertFalse(np.array_equal(cloud[k][:,6:9],plain[k][:,6:9]),(look,k))
                self.assertEqual(info[k].get("material"),material)
                self.assertTrue(np.isfinite(cloud[k]).all())
            np.testing.assert_array_equal(cloud["eye"],plain["eye"])
        cfg = design()
        cfg["parts"][3]["look"] = "metal"
        info,cloud = self.build(cfg)
        self.assertEqual([k for k in plain if not np.array_equal(cloud[k],plain[k])],["ring"])

    def test_resolution(self):
        cfg = design(look="ruby",looks=dict(ruby=dict(base="gem",color="c01838"),scarf=dict(base="ruby",material="cloth")))
        cfg["parts"][0]["material"] = "leather"
        cfg["parts"][2]["look"] = "scarf"
        cfg["parts"][3]["surface"] = "plain"
        body,cape,strand,ring,_,eye = apply_looks(cfg)["parts"]
        self.assertEqual((body["color"],body["material"]),("c01838","glass"))
        self.assertNotEqual(cape["inner_color"],"203040")
        self.assertEqual((strand["color"],strand["material"]),("c01838","cloth"))
        self.assertEqual((ring["color"],ring["surface"]),("909090","plain"))
        self.assertEqual(eye["surface"],"plain")
        self.assertEqual(cfg["parts"][0]["color"],"808080")
        for bad in (dict(look="unknown"),dict(look="a",looks=dict(a=dict(base="a")))):
            with self.assertRaises(ValueError):
                apply_looks(design(**bad))

    def test_theme_with_projection_settings(self):
        cfg = design()
        cfg["parts"][0]["paint"] = {"views":["front"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"t.json"
            path.write_text(json.dumps(dict(look="anime",parts={"r*":{"look":"metal"}})),encoding="utf8")
            result = apply_looks(apply_theme(cfg,path))["parts"]
        self.assertEqual(result[3]["material"],"metal")
        self.assertEqual(result[0]["surface"]["type"],"anime")

    def test_texture(self):
        tiles = {f"t-{k}.png":v for k,v in draw(dict(size=[64,64],height="0.5+0.5*sin(2*pi*x)",
                                                      tint="0.6+0.4*sin(2*pi*x)")).items()}
        surface = dict(type="texture",tint="t-tint.png",height="t-height.png",size=8,relief=.2)
        cfg = design()
        for i in range(5):
            cfg["parts"][i]["surface"] = surface
        _,plain = self.build(design())
        _,cloud = self.build(cfg,tiles)
        for k in ("body","cape","strand","ring","roll"):
            self.assertGreater((cloud[k][:,6]-plain[k][:,6]).std(),.1,k)
            self.assertGreater(np.linalg.norm(cloud[k][:,:3]-plain[k][:,:3],axis=1).max(),.002,k)
        # A pale part keeps its pattern and never clips to white.
        pale = design()
        pale["parts"][0].update(color="f0e8e0",surface=surface)
        _,cloud = self.build(pale,tiles)
        rgb = cloud["body"][:,6:9]*.28209479+.5
        self.assertGreater(rgb[:,0].std(),.05)
        self.assertLess((rgb.min(1)>.93).mean(),.05)
        cfg["parts"][0]["surface"] = dict(surface,size=2)
        with self.assertRaises(ValueError):
            self.build(cfg,tiles)
        cfg = design()
        cfg["parts"][5]["surface"] = surface
        with self.assertRaises(ValueError):
            self.build(cfg,tiles)

    def test_recipes(self):
        recipes = json.loads((ROOT/"shared/texture_recipes.json").read_text(encoding="utf8"))
        for name,recipe in recipes.items():
            for image in draw(recipe).values():
                self.assertGreater(image.std(),4,name)
        with self.assertRaisesRegex(ValueError,"repeat"):
            draw(dict(height="x"))
        for bad in ("__import__('os')","x.real","(1).__class__","[x]","y if x else 0","open(x)"):
            with self.assertRaises((ValueError,SyntaxError)):
                evaluate(bad,dict(x=np.zeros(2),y=np.zeros(2)))

    def test_crop_repeats(self):
        x = np.linspace(0,255,64)
        ramp = np.stack([np.add.outer(x,x)/2]*3,2).astype("uint8")
        self.assertGreater(seam(ramp),1.5)
        self.assertLess(seam(crop(Image.fromarray(ramp),[0,0,64,64])),1.5)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"tiles/scale"
            r = subprocess.run([sys.executable,"-B",ROOT/"shared/textures.py","draw",
                                ROOT/"shared/texture_recipes.json",out,"--name","scales"],capture_output=True)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertTrue(Path(f"{out}-repeat.png").is_file())
