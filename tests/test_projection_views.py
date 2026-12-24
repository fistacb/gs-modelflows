import unittest

import numpy as np

from shared.character_projection import project

W,H = 40,40


def wall(view):
    """A flat 40 x 40 sheet of splats that faces the view. Returns the cloud and its horizontal design coordinate."""
    a,y = (v.ravel().astype(float) for v in np.meshgrid(np.arange(W),np.arange(H)))
    cloud = np.zeros((len(a),17))
    if view=="front":
        cloud[:,:3] = np.c_[a,-5+.001*np.sin(a),H-y]
    else:
        side = 5 if view=="right" else -5
        cloud[:,:3] = np.c_[side+.001*np.sin(a),-a,H-y]
    return cloud,a,y


def paint(view, plan, image, ids=("wall",), **extra):
    cloud,a,y = wall(view)
    # A second sheet behind the first gives the normals an outside.
    back = cloud.copy()
    back[:,1 if view=="front" else 0] *= -1
    both = np.vstack([cloud,back])
    cfg = dict(frame=[0,H,1],parts=[dict(id=ids[0])],projection=dict(sheet="sheet",**{view:plan},**extra))
    parts = {ids[0]:dict(start=0,stop=len(both),index=0)}
    project(both,cfg,parts,np.ones(len(both),bool),lambda name,_:image[name])
    return ((both[:len(a),6:9]*.28209479+.5)*255).round(),a,y


def blank(h=H, w=W, color=(10,20,30)):
    im = np.full((h,w,4),255,np.uint8)
    im[:,:,:3] = color
    return im


def hanging(locks):
    """Two sheets of hair, one behind the other, seen from the front. Returns the colors of the rear one."""
    a,y = (v.ravel().astype(float) for v in np.meshgrid(np.arange(W),np.arange(H)))
    cloud = np.zeros((2*len(a),17))
    cloud[:len(a),:3] = np.c_[a,-5+.001*np.sin(a),H-y]
    cloud[len(a):,:3] = np.c_[a,5+.001*np.sin(a),H-y]
    item = dict(id="hair",layer="hair",kind="strand",locks=[{}]*locks)
    known = {"hair":np.tile([0.,0.,1.],(len(cloud),1))}
    image = blank()
    image[:,::4,:3] = 0
    cfg = dict(frame=[0,H,1],parts=[item],projection=dict(sheet="sheet",front=dict(origin=0),margin=0))
    project(cloud,cfg,{"hair":dict(start=0,stop=len(cloud),index=0)},np.ones(len(cloud),bool),lambda n,_:image,known)
    return ((cloud[:len(a),6:9]*.28209479+.5)*255).round(),a,y,image


class TestProjectionViews(unittest.TestCase):
    def test_a_visible_lock_keeps_the_drawn_pixel(self):
        rgb,x,y,image = hanging(2)
        mid = (x>3)&(x<36)&(y>3)&(y<36)
        np.testing.assert_allclose(rgb[mid],image[y[mid].astype(int),x[mid].astype(int),:3],atol=1)

    def test_only_the_pixels_of_the_part_color_it(self):
        # A red ribbon hangs in front of the hair in the drawing, but not in the model.
        image = blank()
        image[:,15:25,:3] = [200,0,0]
        mask = np.full((H,W),255,np.uint8)
        mask[:,13:27] = 0
        cloud,a,y = wall("front")
        back = cloud.copy()
        back[:,1] *= -1
        both = np.vstack([cloud,back])
        cfg = dict(frame=[0,H,1],parts=[dict(id="hair",paint=dict(only=dict(front="mask")))],projection=dict(sheet="sheet",front=dict(origin=0)))
        files = dict(sheet=image,mask=mask)
        project(both,cfg,dict(hair=dict(start=0,stop=len(both),index=0)),np.ones(len(both),bool),lambda n,_:files[n])
        rgb = ((both[:len(a),6:9]*.28209479+.5)*255).round()
        self.assertLess(rgb[(y>5)&(y<34)&(a>5)&(a<34),0].max(),20)

    def test_larger_drawing_is_placed_by_design_points(self):
        big = blank(120,120)
        big[:,60:,:3] = 200
        rgb,x,y = paint("front",dict(image="big",match=[[[0,0],[0,0]],[[39,39],[117,117]]]),dict(sheet=blank(),big=big))
        mid = (y>5)&(y<34)
        self.assertTrue((rgb[mid&(x>21)&(x<35),0]==200).all())
        self.assertTrue((rgb[mid&(x<19)&(x>4),0]==10).all())

    def test_flip_uses_one_side_for_the_other(self):
        im = blank()
        im[:,30:,:3] = 200                                       # the drawn front of the body
        plain,z,y = paint("left",dict(origin=0),dict(sheet=im))
        other,z,y = paint("right",dict(origin=0,flip=True),dict(sheet=im))
        mid = (y>5)&(y<34)&(z>3)&(z<36)
        np.testing.assert_array_equal(plain[mid],other[mid])
        self.assertTrue((other[mid&(z>32),0]==200).all())

    def test_reserved_area_colors_only_the_named_part(self):
        im = blank()
        im[10:30,10:30,:3] = 200
        plan = dict(origin=0,exclude=[dict(poly=[[9,9],[31,9],[31,31],[9,31]],keep=["tag*"])])
        inside = lambda r: (r[1]>12)&(r[1]<28)&(r[2]>12)&(r[2]<28)
        r = paint("front",plan,dict(sheet=im),("cloth",))
        self.assertLess(r[0][inside(r),0].max(),60)
        r = paint("front",plan,dict(sheet=im),("tag_1",))
        self.assertEqual(r[0][inside(r),0].min(),200)

    def test_background_mixed_into_the_rim_is_not_used(self):
        im = blank(color=(255,255,255))
        im[6:34,6:34,:3] = 180                                   # the blurred rim
        im[7:33,7:33,:3] = 10
        rgb,x,y = paint("front",dict(origin=0),dict(sheet=im),background="ffffff")
        self.assertLess(rgb[:,0].max(),130)

    def test_avoided_color_stays_out(self):
        im = blank()
        im[10:30,10:30,:3] = (250,200,170)
        cfg_paint = dict(avoid=[["fac8aa",60]],fill=0)
        cloud,a,y = wall("front")
        back = cloud.copy(); back[:,1] *= -1
        both = np.vstack([cloud,back])
        cfg = dict(frame=[0,H,1],parts=[dict(id="hair",paint=cfg_paint)],projection=dict(sheet="s",front=dict(origin=0)))
        project(both,cfg,dict(hair=dict(start=0,stop=len(both),index=0)),np.ones(len(both),bool),lambda *_:im)
        red = (both[:len(a),6]*.28209479+.5)*255
        self.assertLess(red.max(),140)
        self.assertAlmostEqual(red[(a==5)&(y==20)][0],10,delta=1)

    def test_avoid_may_not_reach_the_own_color(self):
        cloud,a,y = wall("front")
        cfg = dict(frame=[0,H,1],parts=[dict(id="skirt",color="4f4643",paint=dict(avoid=[["b84c2b",170]]))],projection=dict(sheet="s",front=dict(origin=0)))
        with self.assertRaisesRegex(ValueError,"own color"):
            project(cloud,cfg,dict(skirt=dict(start=0,stop=len(a),index=0)),np.ones(len(a),bool),lambda *_:blank())

    def grey_cloth(self, **options):
        """Grey cloth with black ink, and a red cord drawn over it in a light, a shaded and a mixed tone."""
        im = blank(color=(120,105,100))
        im[8:14,6:34,:3] = (24,21,20)
        for k,tone in enumerate(((184,76,43),(74,31,18),(150,90,70))):
            im[18+4*k:22+4*k,6:34,:3] = tone
        cloud,a,y = wall("front")
        back = cloud.copy(); back[:,1] *= -1
        cord = cloud[:40].copy(); cord[:,1] -= 1; cord[:,2] = 100    # the cord itself, elsewhere
        every = np.vstack([cloud,back,cord])
        parts = [dict(id="cloth",color="786964",paint=dict(options)),dict(id="cord",color="b84c2b",paint=dict(views=[]))]
        cfg = dict(frame=[0,H,1],parts=parts,projection=dict(sheet="s",front=dict(origin=0)))
        n = 2*len(cloud)
        info = project(every,cfg,dict(cloth=dict(start=0,stop=n,index=0),cord=dict(start=n,stop=n+40,index=1)),np.ones(len(every),bool),lambda *_:im)
        rgb = (every[:len(a),6:9]*.28209479+.5)*255
        return rgb[(a>10)&(a<30)],y[(a>10)&(a<30)],info["bleed"]

    def test_foreign_hue_is_reported(self):
        rgb,y,bleed = self.grey_cloth()
        self.assertGreater(rgb[(y==20),0].min(),170)
        self.assertEqual(bleed["cloth"]["like"],"cord")
        self.assertEqual(self.grey_cloth(hue="any")[2],{})

    def test_own_hue_drops_every_tone_and_keeps_ink(self):
        rgb,y,bleed = self.grey_cloth(hue="own")
        self.assertEqual(bleed,{})
        self.assertLess((rgb[:,0]-rgb[:,2])[(y>=18)&(y<30)].max(),25)
        self.assertLess(rgb[(y==11)].max(),30)
        with self.assertRaisesRegex(ValueError,"hue"):
            self.grey_cloth(hue="red")

    def test_listed_pattern_stays_and_other_colors_go(self):
        rgb,y,_ = self.grey_cloth(hue=["b84c2b"])
        self.assertGreater(rgb[(y==20),0].min(),170)       # the pattern and its mixture with the cloth
        self.assertGreater((rgb[:,0]-rgb[:,2])[y==28].min(),60)
        rgb,y,_ = self.grey_cloth(hue=["2b4cb8"])
        self.assertLess((rgb[:,0]-rgb[:,2])[(y>=18)&(y<30)].max(),25)

    def test_guessed_color_that_refuses_the_drawing_is_reported(self):
        cloud,a,y = wall("front")
        def lost(color):
            c = cloud.copy()
            cfg = dict(frame=[0,H,1],parts=[dict(id="robe",color=color,paint=dict(hue="own"))],projection=dict(sheet="s",front=dict(origin=0)))
            im = blank(color=(76,85,59)); im[:12,:,:3] = (50,74,75)
            return project(c,cfg,dict(robe=dict(start=0,stop=len(a),index=0)),np.ones(len(a),bool),lambda *_:im)["lost"]
        self.assertEqual(lost("4c553b"),{})
        self.assertEqual(lost("324a4b")["robe"]["drawn"],"4c553b")

    def test_neighbor_covering_most_of_a_part_goes(self):
        from shared.hue import strays
        rng = np.random.default_rng(0)
        fur = np.array([224,185,143])*rng.uniform(.5,1,(700,1))+rng.normal(0,4,(700,3))
        cloth = np.array([50,74,51])*rng.uniform(.6,1.4,(300,1))+rng.normal(0,1,(300,3))
        far = strays(np.r_[fur,cloth],np.array([50,74,51.]))
        self.assertGreater(far[:700].mean(),.95)
        self.assertLess(far[700:].mean(),.05)

    def test_wrong_match_is_refused(self):
        with self.assertRaisesRegex(ValueError,"colors nothing"):
            paint("front",dict(image="big",match=[[[900,0],[0,0]],[[939,39],[39,39]]]),dict(sheet=blank(),big=blank()))

    def test_carry_on_keeps_vertical_stripes_under_an_ornament(self):
        # Vertical striped hair occluded by a horizontal red ribbon masked out by paint.only.
        image = blank(color=(210,180,170))
        image[:,::4,:3] = (140,110,100)
        image[15:25,:,:3] = (200,20,20)
        mask = np.full((H,W),255,np.uint8)
        mask[14:26,:] = 0
        cloud,a,y = wall("front")
        back = cloud.copy(); back[:,1] *= -1
        both = np.vstack([cloud,back])
        cfg = dict(frame=[0,H,1],parts=[dict(id="hair",color="d2b4aa",paint=dict(only=dict(front="mask"),hue="own"))],
                   projection=dict(sheet="sheet",front=dict(origin=0)))
        files = dict(sheet=image,mask=mask)
        project(both,cfg,dict(hair=dict(start=0,stop=len(both),index=0)),np.ones(len(both),bool),lambda n,_:files[n])
        rgb = ((both[:len(a),6:9]*.28209479+.5)*255).round()
        under = (y>=16)&(y<=23)&(a>=6)&(a<=33)
        on_stripe = under&(a.astype(int)%4==0)
        off_stripe = under&(a.astype(int)%4==2)
        self.assertLess(rgb[on_stripe,0].max(),155)
        self.assertGreater(rgb[off_stripe,0].min(),195)
        self.assertLess((rgb[under,0]-rgb[under,2]).max(),60)

    def test_carry_on_side_is_not_overwritten_by_neighbor_fill(self):
        image = blank(color=(210,180,170))
        image[:,::4,:3] = (140,110,100)
        image[14:26,:,:3] = (200,20,20)
        mask = np.full((H,W),255,np.uint8)
        mask[13:27,:] = 0
        cloud,a,y = wall("right")
        back = cloud.copy(); back[:,0] *= -1
        both = np.vstack([cloud,back])
        cfg = dict(frame=[0,H,1],parts=[dict(id="hair",color="d2b4aa",paint=dict(only=dict(right="mask"),hue="own"))],
                   projection=dict(sheet="sheet",right=dict(origin=W-1,crop=[0,0,W,H])))
        files = dict(sheet=image,mask=mask)
        project(both,cfg,dict(hair=dict(start=0,stop=len(both),index=0)),np.ones(len(both),bool),lambda n,_:files[n])
        rgb = ((both[:len(a),6:9]*.28209479+.5)*255).round()
        under = (y>=16)&(y<=23)&(a>=6)&(a<=33)
        on_stripe = under&((W-1-a.astype(int))%4==0)
        off_stripe = under&((W-1-a.astype(int))%4==2)
        self.assertLess(rgb[on_stripe,0].max(),155)
        self.assertGreater(rgb[off_stripe,0].min(),195)

    def test_carry_on_tall_occlusion_does_not_stretch_boundary_pixel(self):
        from shared.character_projection import carry_on
        im = np.full((40,30,3),(210,180,170),np.uint8)
        im[4,15] = (40,20,20)
        im[35,15] = (40,20,20)
        drawn = np.ones((40,30),bool)
        drawn[5:35,:] = False
        out = carry_on(im,drawn)
        self.assertGreater(out[20,15,0],170)


if __name__=="__main__":
    unittest.main()
