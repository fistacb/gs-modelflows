import json
import tempfile
import unittest
from pathlib import Path

import sys
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"skills/gs-character-modeling/scripts"))
from scipy.spatial import cKDTree
from shared import size_report
from shared.character_shapes import flat_lids, generate, turned
from shared.form import contact, sunken_eyes
from character_layers import feather
from shared.geometry import Profile
from shared.yarn_units import yarn
from shared.surfaces import finish, reflections, wrap
from tests.test_strands import build, sections

ROWS = [[0,-20,20,-20,20],[40,-30,30,-30,30],[80,-40,40,-40,40]]


def host(**k):
    return {"x":Profile(dict(id="x",sections=sections(ROWS),**k))}


def full(item, step=1.5):
    item = dict(dict(id="x",color="808080",rows=ROWS),**item)
    return generate(item,item["rows"],step,np.random.default_rng(1),host(),sections)


class Form(unittest.TestCase):
    def test_cloth_opening_lining_and_outline(self):
        item = dict(kind="cloth",opening=60,thickness=4,inner_color="ff0000",flutes=dict(count=8,depth=6),hem=[[60,0],[180,15]],
                    trim=[dict(color="00ff00",width=5,edges=["hem"])])
        q,c,front,paint,frame = full(item)
        self.assertFalse(((q[:,2]>25)&(abs(q[:,0])<8)&(q[:,1]<78)).any())       # open in front
        self.assertAlmostEqual(q[:,1].max(),95,delta=2)                         # the back hem hangs lower
        self.assertLessEqual(np.hypot(q[:,0],q[:,2]).max(),40.5)                # folds stay inside the measured outline
        self.assertGreater((c[:,0]>150).mean(),.3)
        self.assertGreater(((c[:,1]>150)&(c[:,0]<60)).sum(),50)
        for bad in (dict(opening=200),dict(flutes=dict(count=1,depth=2)),dict(trim=[dict(color="00ff00")]),dict(roll=dict(radius=0))):
            with self.assertRaises(ValueError):
                full(dict(item,**bad))

    def test_gradient_follows_the_cloth(self):
        # A base color with empty channels must work too.
        for color in ("000000","ff0000","808080"):
            _,c,_,paint,frame = full(dict(kind="cloth",color=color,gradient=[[0,"000000"],[1,"ff0000"]]))
            self.assertGreater(np.corrcoef(frame["level"][paint],c[paint][:,0])[0,1],.99,color)
        with self.assertRaises(ValueError):
            full(dict(kind="cloth",gradient=[[0,"000000"]]))

    def test_scalp_leaves_the_face_free(self):
        q,_ = build(dict(kind="strand",width=9,thickness=4,scalp=dict(host="x",count=16,angles=[70,290],tip=100)),host())
        self.assertFalse(((q[:,2]>25)&(abs(q[:,0])<12)&(q[:,1]>20)).any())
        self.assertGreater(q[:,1].max(),88)
        # The locks lie on the head and do not sink into it.
        low = q[(q[:,1]>70)&(q[:,1]<80)]
        self.assertGreater(np.hypot(low[:,0],low[:,2]).max(),40)
        with self.assertRaises(ValueError):
            build(dict(kind="strand",width=9,scalp=dict(host="none",count=9,angles=[0,90],tip=100)),host())

    def test_units_are_separate_solids_inside_the_outline(self):
        q,c,_,paint,_ = full(dict(rows=ROWS))
        for spec in (dict(type="knit",width=8),dict(type="cord",width=6),dict(type="fur",width=4,length=14)):
            frame = wrap(q,dict(id="x"),host()["x"])
            frame["active"] = np.ones(len(q),bool)
            p,tone,size = yarn(dict(id="x",unit=spec),q,np.asarray(c,float),frame,1.5,np.random.default_rng(2))
            self.assertEqual(len(p),len(size))
            grow = np.hypot(p[:,0],p[:,2])-np.interp(p[:,1],[0,40,80],[20,30,40])
            self.assertLess(np.percentile(grow,99.5),1.5,spec)
            # Real relief, not a painted pattern.
            self.assertGreater(np.ptp(np.percentile(grow[:-len(q)],[3,97])),.15*spec["width"],spec)
        for bad in (dict(type="knit"),dict(type="knit",width=2),dict(type="fur",width=4),dict(type="felt",width=5)):
            with self.assertRaises(ValueError):
                yarn(dict(id="x",unit=bad),q,np.asarray(c,float),frame,1.5,np.random.default_rng(2))

    def test_attached_parts_turn_with_their_host(self):
        items = dict(hat=dict(id="hat",rotate=dict(pivot=[0,0,0],degrees=[90,0,0])),band=dict(id="band",around=dict(host="hat")),shoe=dict(id="shoe"))
        np.testing.assert_allclose(turned(items["band"],items)[0].apply([0,1,0]),[0,0,1],atol=1e-9)
        self.assertIsNone(turned(items["shoe"],items))

    def test_sunken_eyes_are_found_at_an_angle(self):
        rows = [[0,-20,20,-30,30],[30,-40,40,-40,45],[60,-40,40,-40,45],[90,-12,12,0,38]]
        plain = Profile(dict(id="h",sections=sections(rows)))
        self.assertLess(sunken_eyes(plain,38,52)[0],.005)
        bumps = [[s*24,45,13,11,-5] for s in (-1,1)]+[[s*26,68,12,12,5] for s in (-1,1)]
        kinked = Profile(dict(id="h",sections=sections(rows),relief=bumps))
        self.assertGreater(sunken_eyes(kinked,38,52)[0],.02)

    def test_yarn_stays_on_its_own_strand(self):
        # Two parallel locks 60 apart: no yarn may land in the empty space between them.
        path = lambda x: [[x,0,0],[x,30,2],[x,60,0]]
        for kind in ("cord","knit"):
            item = dict(id="s",kind="strand",color="ffffff",ends=["round","point"],unit=dict(type=kind,width=4),
                        locks=[dict(path=path(x),width=[9,11,3]) for x in (0,60)])
            rng = np.random.default_rng(1)
            q,colors,_,_,frame = generate(item,[],1,rng,{},sections)
            x,tone,size = yarn(item,q,np.asarray(colors,float),frame,1,rng)
            self.assertTrue((np.minimum(abs(x[:,0]),abs(x[:,0]-60))<7.5).all(),kind)
            tip = x[(x[:,1]>52)&(abs(x[:,0])<20)]
            self.assertGreater(len(tip),40,kind)

    def test_feather_keeps_lines_and_blush(self):
        n = 400
        x = np.linspace(-9.9,9.9,n)
        cloud = np.zeros((2*n,17))
        cloud[:,0] = np.r_[x,x]/100
        put = lambda c: (np.asarray(c)-.5)/.28209479
        cloud[:n,6:9] = put([.9,.8,.7])                                        # the face below
        cloud[n:,6:9] = put([.92,.82,.72])                                     # a slightly paler patch
        cloud[n+5,6:9] = put([.2,.1,.1])                                       # a lash at the rim
        parts = dict(face=dict(start=0,stop=n),eye=dict(start=n,stop=2*n))
        cfg = dict(frame=[0,0,100],parts=[dict(id="eye",kind="decal",host="face",center=[0,0],radii=[10,10],feather=.5)])
        before = cloud.copy()
        feather(cloud,cfg,parts)
        self.assertTrue(np.allclose(cloud[n,6:9],before[0,6:9],atol=.01))       # rim takes the face color
        self.assertTrue(np.allclose(cloud[n+200,6:9],before[n+200,6:9]))        # middle is untouched
        self.assertTrue(np.allclose(cloud[n+5,6:9],before[n+5,6:9]))            # the lash stays

    def test_yarn_leaves_the_light_on_the_body_to_the_surface(self):
        q,c,_,_,frame = full(dict(color="808080"))
        frame = wrap(q,dict(id="x"),host()["x"])
        frame["active"] = np.ones(len(q),bool)
        for spec in (dict(type="knit",width=8),dict(type="cord",width=6),dict(type="fur",width=4,length=16)):
            p,tone,_ = yarn(dict(id="x",unit=spec),q,np.asarray(c,float),frame,1.5,np.random.default_rng(2))
            light = tone.mean(1)
            self.assertAlmostEqual(light[p[:,2]<-10].mean()/light[p[:,2]>10].mean(),1,delta=.04,msg=spec["type"])

    def test_a_later_zone_is_not_darkened_by_an_earlier_one(self):
        q,c,*_ = full(dict(color="efe5d4",zones=[dict(color="102040",y=[20,60]),dict(color="efe5d4",y=[20,60])]))
        band = (q[:,1]>25)&(q[:,1]<55)
        np.testing.assert_allclose(c[band].max(0),[0xef,0xe5,0xd4],atol=1)

    def test_planes_and_creases(self):
        a = full(dict())[0]
        q,_,_,_,frame = full(dict(planes=dict(corners=[0,90,180,270],strength=1)))
        r = lambda p: np.hypot(p[:,0],p[:,2])/np.interp(p[:,1],[0,40,80],[20,30,40])
        self.assertLess(r(q).min(),.8)       # faces sink
        self.assertGreater(r(q).max(),.99)   # corners stay
        np.testing.assert_allclose(np.linalg.norm(frame["normal"],axis=1),1,atol=1e-6)
        fold = dict(path=[[-15,40],[15,40]],depth=4,width=6)
        q,c,*_ = full(dict(creases=[fold]))
        moved = np.linalg.norm(q-a,axis=1)
        self.assertGreater(moved.max(),3)
        self.assertLess(moved[a[:,2]<0].max(),1e-9)                             # only the front
        self.assertLess(moved[abs(a[:,1]-40)>25].max(),.1)
        for bad in (dict(planes=dict(corners=[0,90])),dict(creases=[dict(path=[[0,1]],depth=1,width=1)]),
                    dict(creases=[dict(fold,path=[[900,900],[910,900]])])):
            with self.assertRaises(ValueError):
                full(bad)

    def test_shadow_uses_the_drawn_color(self):
        q,c,*_ = full(dict(rows=ROWS))
        part = dict(id="x",color="fde3cd",shade_color="f2b9a0",surface=dict(type="anime",shade=1))
        gain = finish(dict(frame=[0,0,100],step=1.5),part,np.asarray(q,float),1.5,host()["x"])
        dark = gain[gain[:,2].argmin()]*[0xfd,0xe3,0xcd]
        np.testing.assert_allclose(dark,[0xf2,0xb9,0xa0],atol=1)

    def test_missing_shadow_color_is_reported(self):
        from shared.character_shapes import grey_shadows
        leg,arm,coat = dict(id="leg",layer="body",color="feede3",shade_color="e9b3a8"),dict(id="arm",layer="body",color="FEEDE3"),dict(id="coat",layer="outer",color="feede3")
        self.assertEqual(grey_shadows([leg,arm,coat]),[dict(part="arm",like="leg")])
        self.assertEqual(grey_shadows([arm,coat]),[])

    def test_shadow_keeps_the_tint_of_a_pattern(self):
        from shared.surfaces import shade_ratio
        part = dict(color="a7a16d",shade_color="596964")
        own,white,black = shade_ratio(part,np.array([[0xa7,0xa1,0x6d],[230,226,224],[0,0,0]],float))
        np.testing.assert_allclose(own*[0xa7,0xa1,0x6d],[0x59,0x69,0x64],atol=1)
        self.assertLess(np.ptp(white),1e-6)
        self.assertLess(white.max(),1)
        self.assertTrue(np.isfinite(black).all())

    def test_portrait_keeps_the_scale_of_the_drawing(self):
        sheet = np.full((120,100,3),255,np.uint8)
        yy,xx = np.mgrid[:120,:100]
        sheet[(xx-50)**2+(yy-40)**2<20**2] = 0
        rng = np.random.default_rng(1)
        v = rng.standard_normal((40000,3)); v *= 20/np.linalg.norm(v,axis=1)[:,None]
        cloud = np.zeros((40000,17),np.float32)
        cloud[:,:3] = v/100+[0,0,.7]
        cloud[:,6:9],cloud[:,9],cloud[:,10:13] = 1.5,4,np.log(.002)
        cfg = dict(frame=[50,110,100],reference=dict(sheet="s.png",background="ffffff",face=[20,10,80,70],front=dict(origin=50,crop=[0,0,100,120])))
        load = lambda name,mode: np.asarray(Image.fromarray(sheet).convert(mode))
        with tempfile.TemporaryDirectory() as folder:
            size_report.portrait(cloud,cfg,{},load,Path(folder)/"f.png",size=200)
            im = np.asarray(Image.open(Path(folder)/"f.png").convert("L")).astype(int)
        drawn = (im[100,:200]<128).sum()
        for k in (1,2,3):
            seen = np.flatnonzero(im[100,200*k:200*(k+1)]>120)
            self.assertAlmostEqual(np.ptp(seen),drawn,delta=7)
            self.assertAlmostEqual(seen.mean(),100,delta=5)

    def test_contact_shadow_under_a_lid(self):
        g = np.stack(np.meshgrid(np.arange(-40,40.),np.arange(-40,40.)),-1).reshape(-1,2)
        floor = np.c_[g[:,0],np.zeros(len(g)),g[:,1]]
        lid = floor[(abs(g)<15).all(1)]-[0,8,0]
        q = np.vstack([floor,lid])
        n = np.tile([0.,-1,0],(len(q),1))                                      # y points down
        dark = contact(q,np.r_[np.zeros(len(floor),int),np.ones(len(lid),int)],1,30,n)[:len(floor)]
        self.assertGreater(dark[(abs(g)<6).all(1)].min(),.4)
        ring = abs(g).max(1)
        fade = [dark[(ring>=a)&(ring<a+8)].mean() for a in range(0,40,8)]
        self.assertTrue((np.diff(fade)<0).all())                               # fades with distance
        self.assertLess(fade[-1],.25*fade[0])

    def test_locks_shade_as_one_mass(self):
        g = np.stack(np.meshgrid(np.arange(-20,20.),np.arange(-20,20.)),-1).reshape(-1,2)
        sheet = lambda y: np.c_[g[:,0],np.full(len(g),y),g[:,1]]
        q = np.vstack([sheet(0.),sheet(-5.),sheet(-14.)])                      # two locks under a hat
        n = np.tile([0.,-1,0],(len(q),1))
        part = np.repeat([0,1,2],len(g))
        inner = (abs(g)<5).all(1)
        lone = contact(q[part<2],part[part<2],1,30,n[part<2],np.zeros(2*len(g),int))
        self.assertEqual(lone.max(),0)                                          # locks alone: no shadow at all
        self.assertGreater(contact(q[part<2],part[part<2],1,30,n[part<2])[:len(g)][inner].min(),.4)
        hat = contact(q,part,1,30,n,np.where(part<2,0,-1))
        self.assertGreater(hat[part==1][inner].min(),.4)                        # the hat still shades them

    def test_strand_edge_line(self):
        from shared.strands import strands
        lock = dict(path=[[0,0,0],[0,40,0]],width=20,thickness=4,face=[0,0,1],ends=["flat","flat"])
        q,tone,_ = strands(dict(lock,edge=1),1,np.random.default_rng(0),{})
        middle = (q[:,1]>5)&(q[:,1]<35)
        # width is the visible width, so the outermost splat centers sit inside it by their own spread.
        rim = abs(q[middle,0]).max()
        self.assertTrue(8.5<rim<10)
        self.assertLess(tone[middle&(abs(q[:,0])>rim-.3)].max(),0)
        self.assertEqual(tone[middle&(abs(q[:,0])<rim-2)].min(),1)
        with self.assertRaises(ValueError):
            strands(dict(lock,edge=2),1,np.random.default_rng(0),{})

    def test_flat_lids(self):
        # A crown that is still curving in when it is cut off, and a body with a straight wall.
        head = [[56,-34,34,-62,18],[62,-48,48,-74,30],[75,-66,66,-92,44],[112,-99,99,-117,70]]
        wall = [[0,-20,20,-20,20],[40,-21,21,-21,21],[80,-22,22,-22,22]]
        def found(ground=np.inf,flip=False,**parts):
            items = [dict(id=k,**v) for k,v in parts.items()]
            rows = {i["id"]:(i["rows"],"") for i in items}
            hosts = {k:Profile(dict(id=k,sections=sections(v[0]))) for k,v in rows.items()}
            return flat_lids(items,rows,hosts,ground)
        self.assertEqual(found(head=dict(rows=head,close=["top"])),[("head","top")])
        self.assertEqual(found(head=dict(rows=head,dome=dict(top=7))),[])
        self.assertEqual(found(body=dict(rows=wall,close=["top","bottom"])),[])
        hat = [[20,-60,60,-90,60],[60,-60,60,-90,60],[90,-60,60,-90,60]]
        self.assertEqual(found(head=dict(rows=head,close=["top"]),hat=dict(rows=hat)),[])
        sole = [[-y,l,r,b,f] for y,l,r,b,f in head[::-1]]
        self.assertEqual(found(sole=dict(rows=sole,close=["bottom"])),[("sole","bottom")])
        self.assertEqual(found(ground=-57,sole=dict(rows=sole,close=["bottom"])),[])

    def test_metal_shines_from_every_side(self):
        # The same curved plate, turned to each side, must look the same from there.
        a,b = np.meshgrid(np.linspace(-1.2,1.2,41),np.linspace(-1,1,31))
        n = np.stack([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)],-1).reshape(-1,3)
        front = reflections(n,.8)
        for turned_ in (n*[-1,1,-1],n[:,[2,1,0]]*[1,1,-1],n[:,[2,1,0]]*[-1,1,1]):
            np.testing.assert_allclose(reflections(turned_,.8),front,atol=1e-9)
        self.assertGreater(front.std(),.1)

    def test_size_report(self):
        sheet = np.full((120,100,3),255,np.uint8)
        sheet[10:110,30:70] = 0
        cfg = dict(frame=[50,110,100],reference=dict(sheet="s.png",background="ffffff",front=dict(origin=50,crop=[0,0,100,120])))
        y,x = np.mgrid[10:110,30:80]                                           # ten pixels too wide on the right
        cloud = np.zeros((x.size,17),np.float32)
        cloud[:,0],cloud[:,2] = (x.ravel()+.5-50)/100,(110-y.ravel()-.5)/100
        cloud[:,10:13] = np.log(.005)
        load = lambda name,mode: np.asarray(Image.fromarray(sheet).convert(mode))
        front = size_report.measure(cloud,cfg,{},load)["front"]
        self.assertGreater(front["overlap"],.7)
        self.assertLess(front["overlap"],.9)
        cfg["reference"]["skip"] = ["none"]
        with self.assertRaises(ValueError):
            size_report.measure(cloud,cfg,{},load)


class FlatSides(unittest.TestCase):
    def test_no_gap_in_the_middle_of_a_flat_side(self):
        rows = [[0,0,40,40,-40],[30,0,40,40,-40],[60,0,40,40,-40]]
        for exponent in (2,2.7,4):
            p = Profile(dict(id="a",exponent=exponent,sections=rows))
            q,_ = p.rings(1,np.random.default_rng(1))
            ring = q[abs(q[:,1]-q[len(q)//2,1])<1e-6]
            ring = ring[np.argsort(np.arctan2(ring[:,0],ring[:,2]))]
            self.assertLess(np.linalg.norm(np.diff(ring[:,[0,2]],axis=0),axis=1).max(),1.3,exponent)


if __name__ == "__main__":
    unittest.main()
