import unittest
import numpy as np
from shared.character_shapes import generate, shrink
from shared.character_projection import ownership, project
from shared.geometry import Profile


def sections(rows):
    y,l,r,a,b=np.array(rows,float).T
    return np.column_stack([y,(l+r)/2,(r-l)/2,b,a])


class TestSurfaces(unittest.TestCase):
    rows=[[0,0,10,-5,5],[5,0,10,-5,5],[10,0,10,-5,5]]

    def make(self, kind, **opts):
        p=dict(kind=kind,id="base",color="887766",**opts)
        host=Profile(dict(id="base",sections=sections(self.rows),relief=[[5,5,3,3,2]]))
        return generate(p,self.rows,.5,np.random.default_rng(0),{"base":host},sections)

    def test_shell(self):
        a=shrink([[0,0,.4,0,.2],[1,0,0,1,1]],8)
        np.testing.assert_allclose(a,[[0,0,.4,0,.2],[1,0,0,1,1]])
        q,c,f,paint,_=self.make("shell",cut=[[2,2],[8,2],[8,8],[2,8]],thickness=1,
                              inner_color="555555",rim_color="ffffff",close=["top"])
        x,y,z=q.T
        inside=(abs(x-5)<2.9)&(abs(y-5)<2.9)
        self.assertFalse((inside&(z>0)).any())
        self.assertTrue((inside&(z<0)).any())
        self.assertTrue(((y==0)&(abs(x-5)<1)&(abs(z)<1)).any())
        self.assertTrue((~paint).any())

    def test_tubes_and_decal(self):
        q,*_=self.make("torus",center=[0,0,0],R=7,r=1,theta=37)
        self.assertGreater(np.linalg.norm(q,axis=1).min(),5.99)
        q,*_=self.make("tube",path=[[0,0,0],[10,2,3],[10,10,3]],r=1)
        self.assertTrue(np.isfinite(q).all())
        q,c,_,paint,_=self.make("tube_x",x=[-5,5],y=0,z=0,r=4,
                              ends=["open","spiral"],spiral_color="000000")
        self.assertTrue((q[~paint,0]==5).all())
        self.assertEqual(len(np.unique(c[~paint],axis=0)),2)
        q,*_=self.make("decal",host="base",center=[5,5],radii=[1,1],lift=.8)
        self.assertGreater(q[:,2].min(),7)
        with self.assertRaises(ValueError):
            self.make("decal",host="base",center=[0,0],radii=[2,2])

    def test_fur_takes_the_drawing_and_breaks_the_outline(self):
        import json,sys,tempfile
        from pathlib import Path
        from PIL import Image
        sys.path.insert(0,str(Path(__file__).parents[1]/"skills/gs-character-modeling/scripts"))
        from character_layers import build
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            im = np.full((100,100,3),255,np.uint8); im[8:92,20:80] = (200,150,100); im[50:92,20:80] = (90,60,40)
            Image.fromarray(im).save(tmp/"sheet.png")
            def ball(name,**unit):
                part = dict(id="ball",bone="head",layer="body",color="c89664",rows=[[15,30,70,-20,20],[50,25,75,-25,25],[85,30,70,-20,20]],dome=dict(top=4,bottom=4))
                if unit: part["unit"] = unit
                cfg = dict(frame=[50,92,84],step=1.2,parts=[part],projection=dict(sheet="sheet.png",background="ffffff",front=dict(origin=50)))
                (tmp/f"{name}.json").write_text(json.dumps(cfg),encoding="utf8")
                build(tmp/f"{name}.json",tmp/name)
                raw = (tmp/name/"static.ply").read_bytes(); raw = raw[raw.index(b"end_header")+11:]
                part = json.loads((tmp/name/"parts.json").read_text(encoding="utf8"))["parts"]["ball"]
                q = np.frombuffer(raw,"<f4").reshape(-1,17); self.assertEqual(part["stop"],len(q))
                return q
            plain,flat,tall = ball("plain"),ball("flat",type="fur",width=2.4,length=9),ball("tall",type="fur",width=2.4,length=9,lift=4)
            for q in (flat,tall):
                front = q[q[:,1]<-.15]; red = front[:,6]*.28209479+.5
                self.assertGreater(red[front[:,2]>.7].mean()-red[front[:,2]<.3].mean(),.25)
            reach = lambda q: np.percentile(np.hypot(q[:,0],q[:,1])[abs(q[:,2]-.5)<.1],99.5)*84
            self.assertLess(reach(flat)-reach(plain),1.5)
            self.assertGreater(reach(tall)-reach(plain),1.5)
            for wrong in (dict(lift=20),dict(lift=2,tuft=50)):
                with self.assertRaises(ValueError):
                    ball("wrong",type="fur",width=2.4,length=9,**wrong)

    def test_occlusion_and_raw_mask(self):
        x=np.array([4.,4.,8.])
        *_,owner,_=ownership(x,x,np.array([1,3,1]),np.arange(3),12,12)
        self.assertEqual(owner[4,4],1)
        image=np.full((12,12,4),255,np.uint8)
        image[4,4]=[255,0,0,255]
        cfg=dict(frame=[0,12,1],parts=[dict(id=str(i),kind="decal",host="0",center=[1,1],radii=[.5,.5]) for i in range(3)],
                 projection=dict(sheet="sheet",background="ffffff",margin=0,front=dict(origin=0)))
        parts={str(i):dict(start=i,stop=i+1,index=i) for i in range(3)}
        cloud=np.zeros((3,17))
        cloud[:,:3]=np.array([[4,-1,8],[4,-3,8],[8,-1,4]])
        result=project(cloud,cfg,parts,np.ones(3,bool),lambda *_:image)
        self.assertEqual(result["direct"]["front"],1)
        self.assertGreater(cloud[1,6],1)
        np.testing.assert_allclose(cloud[[0,2],6:9],0)
