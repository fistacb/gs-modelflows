import copy
import unittest

import numpy as np

from shared.character_shapes import cut_mask, tuck
from shared.geometry import Profile
from shared.hair_parts import back_bottoms, body, choose, rear_edge, table

HEAD = {"id":"head","rows":[[25,35,65,0,22],[45,35,65,0,22],[60,40,60,5,18]]}
CRANIUM = {"id":"cranium","rows":[[10,30,70,-20,20],[40,30,70,-20,12],[60,35,65,-20,0]]}
HAIR = [[y,28,72,-25,35] for y in range(5,101,5)]


class HairParts(unittest.TestCase):
    def test_body_covers_the_skull_caps_the_forehead_and_tucks_below(self):
        side = np.zeros((120,100),bool)
        side[65:95,45:80] = True  # neck/clothes below skull, facing right, middle at x 50
        t = table(body(HAIR,[HEAD,CRANIUM],1,[rear_edge(side,50,1)]))
        on = (t[:,0]>=10)&(t[:,0]<=60)
        self.assertTrue((t[on,1]<30).all() and (t[on,2]>70).all() and (t[on,3]<-20).all())
        # Forehead cap follows cranium front (+room), not bangs protruding to z=35.
        fore = (t[:,0]>=15)&(t[:,0]<=38)
        self.assertTrue((t[fore,4]<25).all())
        # Behind ear height (y=40..55), hair does NOT collapse behind the cranium front.
        ear = (t[:,0]>=40)&(t[:,0]<=55)
        self.assertTrue((t[ear,4]>0).all())
        # Below the skull (y=68..92), hair begins behind the measured rear edge (-5).
        below = (t[:,0]>=68)&(t[:,0]<=92)
        self.assertTrue((t[below,4]<=-5).all())

    def test_profile_cut_mask_opens_face_and_back_void_while_keeping_skull_hair(self):
        prof = Profile(dict(id="hair",sections=[[y,50,25,20,-20] for y in (10,50,90)]))
        q,fr = prof.rings(2.,np.random.default_rng(0))
        m_side = np.zeros((100,100),bool)
        m_side[35:55,40:60] = True  # ear/cheek at z=[-10, 10] with origin=50, facing=-1
        keep = cut_mask(q,fr,prof,{"right":{"mask":"m","origin":50,"facing":-1}},lambda *_:np.uint8(m_side)*255,cx=50)
        removed = q[~keep]
        self.assertTrue((removed[:,0]>50).all())
        self.assertTrue(((removed[:,1]>=34)&(removed[:,1]<=56)&(removed[:,2]>=-11)&(removed[:,2]<=11)).all())
        # Behind the ear (z < -12) remains intact on the right side.
        back_right = (q[:,0]>50)&(q[:,1]>=35)&(q[:,1]<=55)&(q[:,2]<-12)
        self.assertTrue(back_right.any())
        self.assertTrue(keep[back_right].all())

    def test_profile_cut_through_removes_both_sides_of_back_void(self):
        prof = Profile(dict(id="hair",sections=[[y,50,25,20,-20] for y in (10,50,90)]))
        q,fr = prof.rings(2.,np.random.default_rng(0))
        m_back = np.zeros((100,100),bool)
        m_back[60:95,45:55] = True
        keep = cut_mask(q,fr,prof,{"back":{"mask":"m","origin":50,"through":True}},lambda *_:np.uint8(m_back)*255,cx=50)
        hole = (q[:,1]>=61)&(q[:,1]<=90)&(abs(q[:,0]-50)<4)
        self.assertTrue((~keep[hole]).all())
        self.assertTrue(keep[q[:,1]<50].all())

    def test_only_the_tips_are_added(self):
        done = {"path":[[50,20],[50,40],[50,60],[50,80]],"width":[5]*4,"side":"back"}
        tip = {"path":[[50,y] for y in (20,40,60,80,95,115)],"width":[5,5,5,5,8,1],"side":"back"}
        fringe = {"path":[[50,10],[48,20],[46,28]],"width":[6,6,2]}
        cheek = {"path":[[10,20],[12,50],[12,70]],"width":[6,6,2],"side":"left"}
        whole,tips,notes = choose([("bangs",[fringe]),("rear",[done,tip]),("cheek",[cheek])],100)
        self.assertEqual(whole,{"bangs":[fringe],"cheek":[cheek]})
        self.assertEqual(tips["rear"][0]["path"][0],[50,80])
        self.assertEqual(len(tips["rear"][0]["width"]),3)
        self.assertEqual(len(notes),1)

    def test_choose_follows_per_column_bottom(self):
        mask = np.zeros((120,100),bool)
        mask[10:70,30:50] = True
        mask[10:95,50:70] = True
        max_y,end_fn = back_bottoms(mask,mask,50,50)
        self.assertEqual(max_y,94)
        high = {"path":[[60,y] for y in (20,40,60,80)],"width":[5]*4,"side":"back"}
        low = {"path":[[40,y] for y in (20,40,60,80)],"width":[5]*4,"side":"back"}
        _,tips,notes = choose([("back",[high,low])],end_fn)
        self.assertEqual(len(tips["back"]),1)
        self.assertEqual(tips["back"][0]["path"][0][0],60)
        self.assertEqual(len(notes),1)

    def test_hair_hangs_behind_the_clothes(self):
        cfg = {"step":1,"parts":[{"id":"hair","behind":["shirt"],"rows":[[5,28,72,-30,25],[50,25,75,-35,25],[100,25,75,-35,25]]},
                                 {"id":"shirt","rows":[[60,30,70,-15,15],[110,30,70,-18,15]]}]}
        t = np.array(tuck(copy.deepcopy(cfg))["parts"][0]["rows"])
        self.assertTrue((t[t[:,0]>=60,4]<-15).all())
        self.assertTrue((t[t[:,0]<59,4]>0).any())
        cfg["parts"][1]["rows"][1][3] = -60
        with self.assertRaisesRegex(ValueError,"no room behind"):
            tuck(cfg)

    def test_tuck_from_leaves_skull_covered_above_threshold(self):
        cfg = {"step":1,"parts":[{"id":"hair","behind":{"parts":["neck"],"from":60},"rows":[[10,28,72,-30,25],[50,25,75,-35,25],[110,25,75,-35,25]]},
                                 {"id":"neck","rows":[[40,35,65,-10,10],[120,35,65,-10,10]]}]}
        t = np.array(tuck(copy.deepcopy(cfg))["parts"][0]["rows"])
        self.assertTrue((t[t[:,0]<60,4]>20).all())
        # Smooth 45-degree bevel at y=60 (no 1-pixel cliff).
        at_from = t[np.isclose(t[:,0],60),4]
        self.assertGreater(at_from[0],24)
        self.assertTrue((t[t[:,0]>=100,4]<-10).all())


if __name__ == "__main__":
    unittest.main()
