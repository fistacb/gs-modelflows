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
