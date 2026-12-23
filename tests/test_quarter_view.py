import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.character_shapes import decal, lower
from shared.geometry import Profile
from shared.quarter_view import face_entry, outward, project, solve_camera

ROWS = [[100,70,130,-30,34],[120,66,134,-30,40],[140,66,134,-26,42],[160,72,128,-18,42],[175,84,116,2,38],[182,94,106,14,34]]
TURN = [[110,2],[150,2],[182,24]]

R = np.array(ROWS,float)
PART = dict(id="head",exponent=2.6,sections=np.c_[R[:,0],(R[:,1]+R[:,2])/2,(R[:,2]-R[:,1])/2,R[:,4],R[:,3]].tolist())


def section(face=None, power=2.6):
    r = np.array(ROWS,float)
    part = dict(id="head",exponent=power,sections=np.c_[r[:,0],(r[:,1]+r[:,2])/2,(r[:,2]-r[:,1])/2,r[:,4],r[:,3]].tolist())
    return Profile(dict(part,**({"face":face} if face else {})))


def reach(host, y, angle):
    a = np.radians(angle)
    q = host.place(np.linspace(-np.pi,np.pi,1441),np.full(1441,float(y)))
    return -((q[:,0]-100)*np.cos(a)-q[:,2]*np.sin(a)).min()


class QuarterView(unittest.TestCase):
    def test_section_reaches_the_drawn_line_and_keeps_front_and_side(self):
        plain = section()
        face = dict(angle=40,outline=[[y,reach(plain,y,40)-1.5] for y in (125,145,165)],turn=TURN)
        host = section(face)
        for y,want in face["outline"]:
            self.assertAlmostEqual(reach(host,y,40),want,delta=.02)
            for angle in (0,90):
                self.assertAlmostEqual(reach(host,y,angle),reach(plain,y,angle),delta=.02)
        q = host.place(np.linspace(-1.2,1.2,9),np.full(9,140.))
        np.testing.assert_allclose(host.front(q[:,0],q[:,1]),q[:,2],atol=1e-6)

    def test_points_cover_a_flat_front_evenly(self):
        plain = section()
        host = section(dict(angle=40,outline=[[y,reach(plain,y,40)+3] for y in (125,145,165)],turn=TURN))
        q,_ = host.rings(1.,np.random.default_rng(1))
        for y in np.unique(q[:,1]):
            ring = q[q[:,1]==y]
            self.assertLess(np.linalg.norm(ring-np.roll(ring,1,axis=0),axis=1).max(),1.05)

    def test_patches_stay_in_the_outline(self):
        plain = section()
        host = section(dict(angle=40,outline=[[y,reach(plain,y,40)+3] for y in (125,145,165)],turn=TURN))
        skin = host.rings(.25,np.random.default_rng(0))[0]
        eye = dict(id="eye",host="head",center=[121,130],radii=[9,8],color="000000",lift=0.)
        cheek = dict(eye,id="cheek",center=[124,140],radii=[7,5])
        above,none = [(eye,.7),(cheek,.7)],np.random.default_rng(0)
        for it in (eye,cheek):
            for lift in (0.,2.):
                far = cKDTree(skin).query(decal(dict(it,lift=lift),.6,none,dict(head=host))[0])[0]
                self.assertLess(abs(far-lift).max(),.2)       # the same distance on the turning cheek
        q = skin[skin[:,2]>30]
        low = lower(q,"head",host,above,1.)
        moved = np.linalg.norm(low-q,axis=1)
        inside = np.hypot((q[:,0]-121)/9,(q[:,1]-130)/8)<.5
        self.assertGreater(moved[inside].min(),.99)           # hidden skin gives way
        both = inside&(np.hypot((q[:,0]-124)/7,(q[:,1]-140)/5)<.4)
        self.assertFalse(both.any() and moved[both].min()<1.6)
        outside = (np.hypot((q[:,0]-121)/9,(q[:,1]-130)/8)>1)&(np.hypot((q[:,0]-124)/7,(q[:,1]-140)/5)>1)
        self.assertEqual(moved[outside].max(),0)              # the rest does not move

    def test_impossible_line_is_refused(self):
        with self.assertRaisesRegex(ValueError,"does not fit"):
            section(dict(angle=40,outline=[[125,90],[165,20]],turn=TURN))

    def test_angle_and_line_are_recovered_from_a_drawing(self):
        true = section(dict(angle=38,outline=[[125,reach(section(),125,38)-1],[145,reach(section(),145,38)-2],[170,reach(section(),170,38)-1]],turn=TURN))
        cam = (3.5,np.radians(38),.05,-.04,400.,300.)
        mid = 140.
        see = lambda x,y,z: project(cam,x-100,y-mid,z)
        marks = {}
        for name,x,y in (("eye",20,125),("mouth",9,160),("lid",24,115)):
            f = [[100-x,y],[100+x,y]]
            marks[name] = dict(front=f,quarter=[see(*p,float(true.front(np.array([p[0]]),np.array([p[1]]))[0])).tolist() for p in map(lambda v:tuple(map(float,v)),f)])
        marks["chin"] = dict(front=[[100,180]],quarter=[see(100.,180.,35.).tolist()],depth=35)
        # mid is the mean landmark height
        shift = np.mean([p[1] for m in marks.values() for p in m["front"]])-mid
        t = np.linspace(-np.pi,0,721)
        cheek = []
        for y in np.linspace(118,174,9):
            q = true.place(t,np.full(721,y)); s = see(q[:,0],q[:,1],q[:,2]); cheek.append(s[s[:,0].argmin()].tolist())
        entry,info = face_entry(PART,dict(marks=marks,cheek=cheek),TURN)
        self.assertAlmostEqual(info["angle"],38,delta=.5)
        host = section(entry)
        for y in (130,145,160):
            self.assertAlmostEqual(reach(host,y,38),reach(true,y,38),delta=.6)

    def test_few_landmarks_do_not_tilt_the_head(self):
        # Read by hand: two pairs and a chin also fit a head tilted by 22 degrees.
        marks = dict(pupil=dict(front=[[343,104.3],[371.2,104.3]],quarter=[[326.7,592.3],[486.7,586]]),
                     mouth=dict(front=[[349.1,131.2],[365.2,131.4]],quarter=[[344,763.3],[436.7,771.3]]),
                     chin=dict(front=[[357,146.2]],quarter=[[387.3,872.7]],depth=46))
        cam = solve_camera(marks,356.6)[0]
        self.assertLess(abs(np.degrees(cam[2:4])).max(),8)
        self.assertAlmostEqual(np.degrees(cam[1]),32,delta=3)

    def test_line_is_smoothed_outward_only(self):
        y = np.arange(8.)
        good = 20-y**2/5
        np.testing.assert_allclose(outward(y,good),good,atol=1e-5)
        bent = good.copy(); bent[4] -= .5
        self.assertLessEqual(np.diff(outward(y,bent),2).max(),1e-6)


if __name__ == "__main__":
    unittest.main()
