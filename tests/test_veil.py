import unittest

import numpy as np
from shared.geometry import Profile
from shared.strands import lock
from shared.veil import veils


def ball(name, lo, hi, half, front):
    y = np.linspace(lo,hi,15)
    k = np.sqrt(np.maximum(1-((y-(lo+hi)/2)/((hi-lo)/2))**2,.02))
    return Profile(dict(id=name,sections=[[v,0,half*c,front*c,-front*c] for v,c in zip(y,k)]))


HEAD,CAP = ball("head",0,100,40,40),ball("cap",-10,55,46,46)
HOSTS = dict(head=HEAD,cap=CAP)
EYE,RADII = np.array([18.,60.]),np.array([8.,6.])
BANG = dict(path=[[4,5],[4,30],[4,75]],width=[14,14,12],thickness=4,ends=["round","point"])


def eye():
    x,y = (v.ravel() for v in np.meshgrid(np.linspace(-1,1,33),np.linspace(-1,1,33)))
    keep = x**2+y**2<=1
    x,y = EYE[0]+RADII[0]*x[keep],EYE[1]+RADII[1]*y[keep]
    return np.c_[x,y,HEAD.front(x,y)]


def points(spec):
    return lock(spec,1.,np.random.default_rng(1),HOSTS)[0]


class Veil(unittest.TestCase):
    def test_laid_hair_rests_on_the_outer_surface(self):
        q = points(dict(BANG,host=["head","cap"]))
        top = np.maximum(HEAD.front(q[:,0],q[:,1],strict=False),np.where(q[:,1]<=CAP.hi,CAP.front(q[:,0],q[:,1],strict=False),-99))
        front = q[:,2]-top
        self.assertGreater(np.percentile(front,60),0)
        # On the forehead below the cap the lock lies on the skin and does not keep the height of the cap.
        tip = q[(q[:,1]>62)&(q[:,1]<70)]
        self.assertLess((tip[:,2]-HEAD.front(tip[:,0],tip[:,1])).max(),4.5)

    def test_laid_hair_keeps_the_drawn_position(self):
        # Beside the middle the skin slopes. Lifting along the slope must not move the lock sideways.
        q = points(dict(path=[[26,20],[28,45],[27,70]],width=6,thickness=4,ends=["flat","flat"],host=["head","cap"]))
        near = q[abs(q[:,1]-45)<2]
        self.assertAlmostEqual((near[:,0].min()+near[:,0].max())/2,28,delta=1)

    def test_floating_hair_is_reported(self):
        floating = dict(BANG,path=[[4,5,52],[4,30,62],[4,75,62]])
        found = veils(eye(),EYE,RADII,{"bang":(points(floating),4.)},HEAD,1.2)
        self.assertIsNotNone(found)
        self.assertEqual(found["parts"],["bang"])
        self.assertLess(found["turn"],0)         # the near-side eye passes behind hair next to the nose
        self.assertIsNone(veils(eye(),EYE,RADII,{"bang":(points(dict(BANG,host=["head","cap"])),None)},HEAD,1.2))

    def test_hair_drawn_over_the_eye_is_a_choice(self):
        over = points(dict(BANG,path=[[18,5],[18,30],[18,80]],width=[20,20,20],host=["head","cap"]))
        over[:,2] += .5
        self.assertIsNone(veils(eye(),EYE,RADII,{"bang":(over,4.)},HEAD,1.2))

    def test_measured_face_has_a_surface_beyond_its_ends(self):
        # Hair roots start above the head. A face with a measured roundness once gave no depth there.
        rows = [[y,0,40,40,-40] for y in (0,25,50,75,100)]
        head = Profile(dict(id="head",sections=rows,face=dict(angle=45,outline=[[20,48],[80,48]],turn=[[10,0],[90,0]])))
        z = head.front(np.array([0.,10.,10.]),np.array([-20.,50.,130.]),strict=False)
        self.assertTrue(np.isfinite(z).all())

    def test_a_lock_on_several_surfaces_can_lie_on_the_back(self):
        q = points(dict(BANG,host=["head","cap"],side="back"))
        inside = (q[:,1]>HEAD.lo)&(q[:,1]<HEAD.hi)
        self.assertTrue(np.isfinite(q).all() and inside.any())
        skin = HEAD.reach("back",q[inside,0],q[inside,1])
        self.assertGreater(np.mean(q[inside,2]<skin+.5),.95)

    def test_lift_and_hosts_are_checked(self):
        for bad in (dict(host=["head","none"]),dict(host=[]),dict(host=["head","cap"],lift=[1,2]),dict(host=["head","cap"],side="up")):
            with self.assertRaises(ValueError):
                points(dict(BANG,**bad))
        points(dict(BANG,host=["head","cap"],lift=[3,2,1]))
        points(dict(BANG,host=None,path=[[0,0,50],[0,40,55]],width=5))


if __name__ == "__main__":
    unittest.main()
