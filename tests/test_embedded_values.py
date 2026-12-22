"""Keep one design, one machine or one color scheme out of the generic tools."""
from pathlib import Path
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from shared.geometry import Profile
from shared.surfaces import finish

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    path = ROOT/"skills"/path
    spec = importlib.util.spec_from_file_location("embedded_"+path.stem,path)
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys,"path",[str(path.parent),str(ROOT),*sys.path]):
        spec.loader.exec_module(module)
    return module


class EmbeddedValues(unittest.TestCase):
    def test_no_personal_paths(self):
        # Standard Windows install and font folders are fine.
        pattern = re.compile(r"\b(?!C:[\\/]+(?:Program Files|Windows))[A-Z]:[\\/]+\w|/(?:home|Users)/\w")
        found = []
        for folder in ("skills","shared","renderer"):
            for path in (ROOT/folder).rglob("*"):
                if path.suffix not in (".py",".js",".mjs",".md",".json",".html") or {"node_modules","vendor"}&set(path.parts):
                    continue
                for i,line in enumerate(path.read_text(encoding="utf8").splitlines(),1):
                    if len(line)<2000 and pattern.search(line):
                        found.append(f"{path.relative_to(ROOT)}:{i}")
        self.assertEqual(found,[])

    def test_short_cape_moves_less(self):
        physics = load("gs-character-rig/scripts/physics.py")
        base = dict(windGain=.12,inertia=.02,limit=.16)
        long,short = dict(base),dict(base,limit=.05)
        physics.shorten(long,{},.32)
        physics.shorten(short,{"limit":.05},.1)
        self.assertEqual(long,base)
        self.assertAlmostEqual(short["windGain"],.04)
        self.assertEqual(short["limit"],.05)        # an explicit setting stays

    def test_physics_names(self):
        physics = load("gs-character-rig/scripts/physics.py")
        expected = dict(hair_front="hair",hairBack_L="hair",hairback="hair",hair_ribbon="ribbon",winter_cape="cape",
                        dress_hem="skirt",coat_hem="skirt",miniskirt="skirt",handbag="bag",pouch_R="bag",
                        fox_tail="tail",tail_L="tail",coat_tail="skirt",tassel_R1="pendant",charm_bracelet="pendant",
                        hairpin="fixed",hair_pin="fixed",chair="fixed",escape_hatch="fixed",cape_clasp="fixed",
                        backpack="fixed",coat="fixed",head="fixed")
        expected.update({"前髪":"hair","髪飾り":"fixed","スカート":"skirt","房飾り":"pendant"})
        self.assertEqual({k:physics.category(k) for k in expected},expected)
        for name in ("coat","scarf","dress","sleeve_L","着物"):
            self.assertTrue(physics.loose(name),name)
        self.assertFalse(physics.loose("coat_hem"))
        self.assertFalse(physics.loose("torso"))

    def test_gem_keeps_hue(self):
        p = dict(id="g",sections=[[0,50,10,10,-10],[30,50,30,30,-30],[60,50,10,10,-10]])
        host = Profile(p)
        q,_ = host.rings(1.,np.random.default_rng(0))
        neutral = finish({},dict(p,surface="gem"),q.copy(),1.,host)
        np.testing.assert_allclose(neutral,neutral[:,:1]*[1,1,1])
        self.assertGreater(np.ptp(neutral),.3)
        ice = finish({},dict(p,surface=dict(type="gem",cool=1)),q.copy(),1.,host)
        self.assertGreater(ice[:,2].mean(),ice[:,1].mean())
        with self.assertRaises(ValueError):
            finish({},dict(p,surface=dict(type="gem",cool=2)),q.copy(),1.,host)

    def test_material_uses_object_word(self):
        lighting = load("gs-render/scripts/lighting.py")
        for name,preset in dict(eye_patch="cloth",eye_L="eye",drop_earring="metal",water_bottle_bag="leather",
                                water_drop="water",boots="leather",goldTrim="metal",head="cloth").items():
            np.testing.assert_array_equal(lighting.material(name,{}),lighting.PRESETS[preset],name)

    def test_stage_palette(self):
        script = ROOT/"skills/gs-stage/scripts/compile_theme_from_image.py"
        module = load("gs-stage/scripts/compile_theme_from_image.py")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            scene = np.random.default_rng(1).integers(0,255,(400,1000,3),np.uint8)
            Image.fromarray(scene).save(tmp/"scene.png")
            Image.new("RGB",(1000,400),"#88bbee").save(tmp/"sky.png")
            sheet = scene.copy()
            for i in range(10):
                x,y = int(1000*(.850,.880,.909,.938,.968)[i%5]),int(400*(.180,.245)[i//5])
                sheet[y-9:y+10,x-12:x+13] = [i*25,255-i*20,(i*70)%255]
            Image.fromarray(sheet).save(tmp/"sheet.png")
            for name in ("scene","sky"):
                with self.assertRaises(ValueError):
                    module.extract_palette_template(tmp/(name+".png"))
            for name,mode in (("scene","kmeans"),("sheet","template")):
                r = subprocess.run([sys.executable,"-B",script,"--image",tmp/(name+".png"),"--out",tmp/"t.json"],
                                   capture_output=True,text=True)
                self.assertEqual(r.returncode,0,r.stderr)
                self.assertIn(f"({mode})",r.stdout)

    def test_face_region_scales(self):
        light = load("gs-relight/scripts/world_lighting.py")
        xyz = np.random.default_rng(0).uniform([-.3,-.2,0],[.3,.2,1],(3000,3))
        op = np.ones(len(xyz))
        _,small = light.estimate_char_anime_normals(xyz,op)
        _,large = light.estimate_char_anime_normals(xyz*3,op)
        np.testing.assert_allclose(small,large,atol=1e-6)
        _,tall = light.estimate_char_anime_normals(xyz,op,face_center=(0,0,.93),face_radii=(.07,.08,.07))
        self.assertGreater(xyz[tall>0,2].min(),.85)

    def test_blender_override(self):
        module = load("gs-to-mesh/scripts/build_game_lowpoly_glb.py")
        with tempfile.NamedTemporaryFile() as f, patch.dict(os.environ,GS_BLENDER_BIN=f.name):
            self.assertEqual(module.find_blender_bin(),Path(f.name))
