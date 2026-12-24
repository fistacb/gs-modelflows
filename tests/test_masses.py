import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from shared.geometry import Profile
from shared.masses import check, volume
from shared.strands import seen_twice, surface_path

ROOT = Path(__file__).resolve().parents[1]


def label(shape, *boxes):
    """Boxes [part, left, top, right, bottom], later ones on top."""
    m = np.zeros(shape,int)
    for n,l,t,r,b in boxes:
        m[t:b,l:r] = n
    return m


def ball(guide=False):
    y = np.linspace(-40,40,21)
    r = np.sqrt(np.maximum(1600-y**2,1))
    h = Profile(dict(id="b",sections=np.c_[y+100,0*y+50,r,r,-r]))
    h.guide = guide
    return h


class Volume(unittest.TestCase):
    used = dict(front=dict(origin=50,strokes=dict(hair=0,hat=0)),side=dict(origin=50,facing=-1,strokes=dict(hair=0,hat=0)),
                back=dict(origin=50,strokes=dict(hair=0,hat=0)))

    def test_every_view_gives_its_own_direction(self):
        rows = np.array(volume(dict(front=label((100,100),(1,30,20,70,80)),side=label((100,100),(1,20,20,60,80))),self.used,["hair"]))
        middle = rows[len(rows)//2]
        np.testing.assert_allclose(middle[1:],[30,70,-10,30],atol=1)

    def test_the_back_view_shows_an_edge_hidden_in_front(self):
        front = label((100,100),(1,30,20,70,80),(2,30,20,45,80))
        rows = np.array(volume(dict(front=front,side=label((100,100),(1,20,20,60,80)),back=label((100,100),(1,30,20,72,80))),self.used,["hair"]))
        np.testing.assert_allclose(rows[len(rows)//2,1:3],[28,70],atol=1.5)

    def test_the_body_ends_where_the_tips_separate(self):
        # Two thin tips hang from a closed mass: a body down to their ends would be a board between them.
        back = label((100,100),(1,30,20,70,60),(1,30,60,36,80),(1,64,60,70,80))
        rows = np.array(volume(dict(front=label((100,100),(1,30,20,70,80)),side=label((100,100),(1,20,20,60,80)),back=back),self.used,["hair"]))
        self.assertLessEqual(abs(rows[-1,0]-59),2)
        guide = np.array(volume(dict(front=label((100,100),(1,30,20,70,80)),side=label((100,100),(1,20,20,60,80)),back=back),self.used,["hair"],tips=True))
        self.assertEqual(guide[-1,0],79)
        whole = np.array(volume(dict(front=label((100,100),(1,30,20,70,80)),side=label((100,100),(1,20,20,60,80)),back=label((100,100),(1,30,20,70,80))),self.used,["hair"]))
        self.assertEqual(whole[-1,0],79)

    def test_waves_of_hanging_hair_do_not_ring_the_body(self):
        y,x = np.mgrid[:200,:120]
        wave = 4*np.sin(y*2*np.pi/24)
        side = ((y>=10)&(y<190)&(x>=40)&(x<80+wave)).astype(int)
        front = label((200,120),(1,30,10,70,190))
        rows = np.array(volume(dict(front=front,side=side),self.used,["hair"]))
        low = np.interp(np.arange(110,170),rows[:,0],rows[:,3])
        self.assertLess(np.ptp(low),2.5)

    def test_one_hidden_side_follows_the_other(self):
        front = label((100,100),(1,30,20,70,80),(2,55,20,90,80))
        rows = np.array(volume(dict(front=front,side=label((100,100),(1,20,20,60,80))),self.used,["hair"]))
        np.testing.assert_allclose(rows[len(rows)//2,1:3],[30,70],atol=1.5)


    def test_a_hood_over_the_whole_rear_keeps_the_depth_in_sight(self):
        side = label((100,100),(2,20,10,90,90),(1,50,20,80,80),(1,40,60,80,70))
        rows = np.array(volume(dict(front=label((100,100),(1,30,20,70,80)),side=side),self.used,["hair"]))
        self.assertTrue((rows[:,4]>rows[:,3]).all())
        np.testing.assert_allclose(rows[len(rows)//2,3:],[-30,10],atol=1.5)


class Root(unittest.TestCase):
    def test_a_lock_widens_evenly_from_its_hidden_root(self):
        from importlib.util import module_from_spec, spec_from_file_location
        spec = spec_from_file_location("measure_locks",ROOT/"skills/gs-character-modeling/scripts/measure_locks.py")
        tool = module_from_spec(spec); spec.loader.exec_module(tool)
        # A hat cuts the first measured points: too narrow and off the middle.
        path,width = tool.join(np.array([[50.,0],[50,10]]),np.array([[40.,20],[52,35],[53,60],[54,90]]),np.array([12.,40,30,10]))
        self.assertEqual(path.tolist(),[[50,0],[50,10],[52,35],[53,60],[54,90]])
        self.assertTrue((np.diff(width[:3])>0).all())
        self.assertEqual([width[0],width[2]],[20,40])


class Sides(unittest.TestCase):
    def test_locks_lie_inside_the_guide_on_every_side(self):
        for side,axis,sign in (("front",2,1),("back",2,-1),("right",0,1),("left",0,-1)):
            across = 0 if axis==0 else 50
            c,n,_,_ = surface_path([[across,80],[across,120]],ball(True),1.,side,2.,4.)
            out = sign*(c[:,axis]-(50 if axis==0 else 0))
            self.assertLess(out.max(),40,side)
            self.assertGreater(out.min(),32,side)
            self.assertGreater((sign*n[:,axis]).min(),.8,side)

    def test_a_lock_at_the_outline_stays_on_its_side(self):
        c,_,_,_ = surface_path([[88,80],[92,100],[88,120]],ball(True),1.,"front",2.,4.)
        self.assertGreater(c[:,2].min(),15)

    def test_a_root_above_the_guide_and_beside_the_head_still_has_a_place(self):
        head = Profile(dict(id="h",sections=[[40,50,10,20,-20],[90,50,10,20,-20],[140,50,10,20,-20]]))
        c,_,_,_ = surface_path([[75,50],[75,70],[75,100]],[ball(True),head],1.,"front",2.,4.)
        self.assertTrue(np.isfinite(c).all())

    def test_a_lock_does_not_sink_into_the_head(self):
        head = Profile(dict(id="h",sections=[[60,50,20,45,-20],[100,50,20,45,-20],[140,50,20,45,-20]]))
        c,_,_,_ = surface_path([[50,70],[50,130]],[ball(True),head],1.,"front",2.,6.)
        self.assertGreaterEqual(c[:,2].min(),45)


    def test_a_lock_seen_in_two_views_keeps_its_depth_and_faces_outward(self):
        c,n,_,_ = seen_twice([[80,80,10],[82,100,8],[80,120,5]],ball(True))
        np.testing.assert_allclose(c[[0,-1]],[[80,80,10],[80,120,5]],atol=1e-6)
        self.assertGreater(n[:,0].min(),.8)


    def test_a_lock_seen_in_two_views_comes_out_of_the_head(self):
        head = Profile(dict(id="h",sections=[[60,50,20,25,-25],[100,50,20,25,-25],[140,50,20,25,-25]]))
        c,_,_,_ = seen_twice([[50,80,10],[50,120,10]],ball(True),[head],2.)
        self.assertGreaterEqual(c[:,2].min(),25.9)


class Tools(unittest.TestCase):
    def test_locks_measured_in_every_view_share_one_space(self):
        """The same lock on the image right and rear of the head, seen facing left and from behind."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            image = np.full((100,100,3),255,np.uint8)
            image[20:80,60:70] = [120,60,40]
            Image.fromarray(image).save(tmp/"a.png")
            for name,extra in (("side",dict(view="side",facing=-1,origin=50,both=True)),("back",dict(view="back",origin=50,center=200))):
                (tmp/f"{name}.json").write_text(json.dumps(dict(image="a.png",parts=dict(hair=[dict(path=[[65,22],[65,78]])]),**extra)))
                subprocess.run([sys.executable,"-B",str(ROOT/"skills/gs-character-modeling/scripts/measure_locks.py"),str(tmp/f"{name}.json"),str(tmp/name)],check=True,capture_output=True)
            side = json.loads((tmp/"side/locks.json").read_text())["hair"]
            back = json.loads((tmp/"back/locks.json").read_text())["hair"]
        self.assertEqual(sorted(l["side"] for l in side),["left","right"])
        np.testing.assert_allclose(np.array(side[0]["path"])[:,0],-15,atol=1.5)
        self.assertEqual(back[0]["side"],"back")
        np.testing.assert_allclose(np.array(back[0]["path"])[:,0],185,atol=1.5)


    def test_the_side_view_gives_the_depth_of_a_front_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            image = np.full((100,100,3),255,np.uint8)
            image[20:80,20:30] = [120,60,40]
            Image.fromarray(image).save(tmp/"a.png")
            (tmp/"l.json").write_text(json.dumps(dict(image="a.png",side=dict(origin=70,facing=-1),
                parts=dict(hair=[dict(path=[[25,22],[25,78]],side_path=[[60,20],[66,80]])]))))
            subprocess.run([sys.executable,"-B",str(ROOT/"skills/gs-character-modeling/scripts/measure_locks.py"),str(tmp/"l.json"),str(tmp/"o")],check=True,capture_output=True)
            path = np.array(json.loads((tmp/"o/locks.json").read_text())["hair"][0]["path"])
        np.testing.assert_allclose(path[[0,-1],2],[10,4],atol=.5)


class Check(unittest.TestCase):
    def test_missing_hair_is_named_with_its_place(self):
        v,u = np.mgrid[20:60,30:70]
        q = np.zeros((v.size,17),np.float32)
        q[:,0],q[:,2] = (u.ravel()+.5-50)/100,(100-v.ravel()-.5)/100
        q[:,9],q[:,10:13],q[:,13] = 4,np.log(.006),1
        sheet = np.full((100,100,4),255,np.uint8)
        want = np.uint8(label((100,100),(1,30,20,70,80)))*255
        cfg = dict(frame=[50,100,100],reference=dict(sheet="s",front=dict(origin=50),masses=dict(hair=dict(parts=["hair_*"],front="m"))))
        found = check(q,cfg,{"hair_a":dict(start=0,stop=len(q))},lambda name,mode: want if name=="m" else sheet)["hair"]["front"]
        self.assertAlmostEqual(found["overlap"],.67,delta=.05)
        self.assertEqual([p["kind"] for p in found["places"]],["missing"])
        self.assertAlmostEqual(found["places"][0]["at"][1],70,delta=3)


if __name__ == "__main__":
    unittest.main()
