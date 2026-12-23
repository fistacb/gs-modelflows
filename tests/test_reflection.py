import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"skills/gs-character-modeling/scripts"),str(ROOT/"skills/gs-render/scripts")]
from character_layers import build
from lighting import Lighting, studio, turned
from shared.ply_io import read_ply

ROWS = [[20,30,70,-20,20],[50,26,74,-24,24],[80,30,70,-20,20]]


def make(folder, **extra):
    """A silver barrel. Returns the cloud and its part table."""
    part = dict(id="plate",bone="chest",layer="body",color="8c90a0",rows=ROWS,look="metal",**extra)
    config = Path(folder)/"design.json"
    config.write_text(json.dumps(dict(frame=[50,100,100],step=1.5,parts=[part])),encoding="utf8")
    build(config,Path(folder)/"out")
    points = read_ply(Path(folder)/"out/static.ply")[0]
    names = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
    data = np.column_stack([points[k] for k in names]).astype("f")
    return data,json.loads((Path(folder)/"out/parts.json").read_text(encoding="utf8"))["parts"]


def shade(data, parts, view, env=None, **config):
    color = ((data[:,6:9]*.28209479+.5)*255).clip(0,255)
    light = Lighting(data,parts,config,env)
    return light.shade(data[:,:3],color,np.ones(len(data),"f"),np.asarray(view,"f"),False,data[:,13:17])[0]


class Reflection(unittest.TestCase):
    def test_painted_bands_are_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            data,parts = make(tmp)
            painted = ((data[:,6:9]*.28209479+.5)*255)
            self.assertGreater(painted[:,0].std(),8)
            Image.new("RGB",(32,16),(200,200,200)).save(Path(tmp)/"even.png")
            # In an even room, without a lamp, polished metal has one tone apart from its matte share.
            result = shade(data,parts,[0,-1,0],Path(tmp)/"even.png",intensity=0)
            self.assertLess(result[:,0].std(),painted[:,0].std()*.6)
            hue = result/result.sum(1,keepdims=True)
            np.testing.assert_allclose(hue.mean(0),np.array([140,144,160])/444,atol=.01)

    def test_directions_match_the_surface_after_a_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            data,_ = make(tmp,rotate=dict(pivot=[50,50,0],degrees=[0,0,90]))
            n = data[:,3:6]
            np.testing.assert_allclose(np.linalg.norm(n,axis=1),1,atol=1e-4)
            out = data[:,:3]-data[:,:3].mean(0)
            # The barrel now lies on its side: its long axis is x, so outward has no x part.
            self.assertGreater((n[:,1:]*out[:,1:]).sum(1).min(),0)
            self.assertLess(abs(n[:,0]).mean(),.3)

    def test_highlights_stay_in_the_room_when_the_part_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            data,parts = make(tmp)
            r = Rotation.from_euler("z",70,degrees=True)
            posed = data.copy()
            posed[:,:3] = r.apply(data[:,:3])
            posed[:,13:17] = np.roll(r.as_quat(),1)
            light = Lighting(data,parts,{})
            flat = np.full((len(data),3),120,"f")
            a = light.shade(posed[:,:3],flat,np.ones(len(data),"f"),np.array([0,-1,0],"f"),True,posed[:,13:17])[0]
            n = turned(posed[:,13:17],data[:,3:6])
            np.testing.assert_allclose(n,r.apply(data[:,3:6]),atol=1e-5)
            b = light.shade(data[:,:3],flat,np.ones(len(data),"f"),np.array([0,-1,0],"f"),False,data[:,13:17])[0]
            self.assertGreater(abs(a-b).mean(),5)

    def test_every_side_has_a_lamp(self):
        for yaw in range(0,360,15):
            a = np.radians(yaw+np.linspace(-90,90,91))
            room = studio(np.c_[np.sin(a),-np.cos(a),np.full(91,.3)])
            self.assertGreater(room.max(),1.4,yaw)

    def test_older_models_still_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            data,parts = make(tmp)
            data[:,3:6] = 0
            del parts["plate"]["baked_polish"]
            self.assertTrue(np.isfinite(shade(data,parts,[0,-1,0])).all())


if __name__ == "__main__":
    unittest.main()
