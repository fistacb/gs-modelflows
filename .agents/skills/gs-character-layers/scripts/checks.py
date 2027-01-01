from types import SimpleNamespace
import unittest
from pathlib import Path
import tempfile
import json
import numpy as np
import infer.joints as joints
import infer.relate as relate
from common.names import twin

MODULES = {'agent': 'infer.agent',
 'anatomy': 'common.anatomy',
 'assign': 'common.assign',
 'body': 'place.body',
 'branch': 'common.branch',
 'branches': 'tests.branches',
 'build': 'build.pipeline',
 'color': 'build.color',
 'draft': 'measure.draft',
 'drawing': 'tests.drawing',
 'figures': 'measure.figures',
 'form': 'geometry.form',
 'gauge': 'infer.gauge',
 'infer': 'infer.pipeline',
 'joints': 'infer.joints',
 'label': 'common.label',
 'landmarks': 'measure.landmarks',
 'layers': 'review.layers',
 'measure': 'measure.pipeline',
 'mesh': 'geometry.mesh',
 'names': 'common.names',
 'parts': 'place.parts',
 'place': 'place.clothing',
 'relate': 'infer.relate',
 'review': 'review.pipeline',
 'rim': 'place.rim',
 'sam3_words': 'measure.sam3_words',
 'schema': 'contracts.schema',
 'settle': 'place.pipeline',
 'shape': 'geometry.shape',
 'shapes': 'contracts.shapes',
 'sheet': 'infer.sheet',
 'skeleton': 'place.skeleton',
 'solid': 'common.solid',
 'tags': 'measure.tags'}
SOURCES = {n+".py":p.replace(".","/")+".py" for n,p in MODULES.items()}


class Checks(unittest.TestCase):
    def test_decal_mask(self):
        import numpy as np
        from PIL import Image
        from shared import character_shapes as shapes
        class Flat:
            def front(self,x,y,*args): return np.zeros_like(x)
        with tempfile.TemporaryDirectory() as temp:
            file=Path(temp)/"sample.png"
            Image.new("RGB",(5,5),(25,48,70)).save(file)
            it=dict(host="skin",center=[2.5,2.5],radii=[2.5,2.5],color="000000",lift=0,
                    decal_sheet=str(file),decal_runs=[[0,0,5],[1,0,1],[1,4,5],[4,0,5]])
            q,c,_=shapes.decal(it,1,np.random.default_rng(0),{"skin":Flat()})
            self.assertTrue((c==[25,48,70]).all())
            self.assertTrue(shapes.cover(it,q[:,0],q[:,1],1).all())
            self.assertFalse(shapes.cover(it,np.array([2]),np.array([1]),1).any())

    def test_names_exist(self):
        """Every name a function uses is a builtin or is set at the outermost level of its file. The files are compiled, not run."""
        import builtins
        import dis
        def codes(code,name):
            yield name,code
            for c in code.co_consts:
                if hasattr(c,"co_code"): yield from codes(c,c.co_name if name=="<module>" else f"{name}.{c.co_name}")
        def named(code,*ops): return {i.argval for i in dis.get_instructions(code) if i.opname in ops}
        missing=[]
        for file in sorted(Path(__file__).resolve().parent.rglob("*.py")):
            top=compile(file.read_text(encoding="utf-8"),str(file),"exec"); every=[*codes(top,"<module>")]
            known={*dir(builtins),"__file__","__annotations__",*named(top,"STORE_NAME"),*(n for _,c in every for n in named(c,"STORE_GLOBAL"))}
            for where,c in every: # A class body also reads the names it set itself.
                missing+=[(file.name,where,n) for n in sorted(named(c,"LOAD_GLOBAL","LOAD_NAME")-known-named(c,"STORE_NAME"))]
        self.assertFalse(missing,"names that are never set (file, function, name):\n"+"\n".join(map(" ".join,missing)))

def drawn(folder, *size):
    """The figure of drawing.py, cut into pieces as if the local models had been asked, with the answers of an agent."""
    import tests.drawing as drawing
    import measure.pipeline as measure
    drawing.draw(folder,*size); measure.divide(folder/"measured")

def figure(scale=500.):
    """A clothed figure whose skeleton is known, read the way a drawing is."""
    import numpy as np
    import place.skeleton as k
    from shared.bones import extent
    t=k.template("female")
    at=lambda q:np.asarray(q)*scale+[300,500,0]
    j={n:at(v) for n,v in t["joints"].items()}
    ground=float(at([0,t["ground"],0])[1])
    limbs=k.pose(t,j,scale,{n:1. for n in t["limbs"]},(scale,at(t["chin"]),t["chin"]),{n:np.array([0.,1.,1.,ground]) for n in ("foot_R","foot_L")})
    points={n:[*(np.round(j[n][:2]/6)*6),.8] for n in k.MAIN}
    chin,half=at(t["chin"]),t["head_width"]*scale/2
    for i,x in ((0,-40),(2,0),(4,40)): points[f"face0_{i}"]=[300+x,float(chin[1]),.9]
    points.update(ear_right=[300-half,0,.9],ear_left=[300+half,0,.9])
    def seen(names,wide,views=("front","side")):
        rows={}
        for n in names:
            for y,(l,r,b,z) in extent([limbs[n]]).items():
                q=rows.setdefault(y,[l,r,b,z]); rows[y]=[min(q[0],l),max(q[1],r),min(q[2],b),max(q[3],z)]
        rows=dict(sorted(rows.items()))
        out=dict(front=[[y,q[0]-wide,q[1]+wide] for y,q in rows.items()],side=[[y,q[2]-wide,q[3]+wide] for y,q in rows.items()])
        return dict(side_axis=[0,1],visible={v:out[v] for v in views})
    table=dict(face=seen(["head"],0),dress=seen(["torso","hips"],15),**{f"{n}_{s}":seen([part+s for part in q],w)
        for s in "RL" for n,q,w in (("sleeve",["upper_arm_","forearm_"],15),("tights",["thigh_","shin_"],2),("shoe",["foot_","shin_"],4))})
    cfg=dict(frame=[300,ground,900],build="female",step=2,head="face",feet=dict(foot_R=["shoe_R"],foot_L=["shoe_L"]),
        girth={"shin_"+s:dict(id="tights_"+s,layers=["tights_"+s],y=[q[0][0],q[-1][0]]) for s in "RL" for q in [table["tights_"+s]["visible"]["front"]]},
        inside=dict(torso=["dress"],hips=["dress"],**{part+s:[c+s] for s in "RL" for part,c in
            (("upper_arm_","sleeve_"),("forearm_","sleeve_"),("thigh_","tights_"),("shin_","tights_"))}))
    return cfg,table,points,j

class Skeleton(unittest.TestCase):
    def test_known_body(self):
        import numpy as np
        import place.skeleton as k
        cfg,table,points,truth=figure()
        rows,shapes,report,problems=k.fit(cfg,table,points,k.grid(points))
        self.assertEqual(problems,[])
        for n,(r,l) in report["bone_length"].items(): self.assertLess(abs(r-l)/max(r,l),.05,n)
        for n in k.MAIN:
            self.assertLess(np.linalg.norm(np.subtract(report["joints"][n]["final"][:2],truth[n][:2])),12,n)
        for s in k.SIDES.values():
            a,b,c=(np.array(report["joints"][f"{n}_{s}"]["final"]) for n in ("shoulder","elbow","wrist"))
            u=(b-a)[1]/(c-a)[1]
            self.assertLessEqual(b[2],a[2]+u*(c-a)[2]+3,"elbow bends forward")
        # Splats of the whole body cover every joint without a hole and none lies buried inside.
        from scipy.spatial import cKDTree
        from shared.bones import field,surface
        step=2.; q=np.vstack([surface(v,step)[0] for n,v in shapes.items() if n!="cranium"])
        self.assertLess(cKDTree(q).query(q,k=4)[0][:,3].max(),3*step)
        for n in ("thigh_R","shin_L","forearm_R"):
            self.assertGreater(field(shapes[n]["own"][0],q).min(),-6*step,n)
    def test_short_boot_does_not_shorten_feet(self):
        import place.skeleton as k
        cfg,table,points,_=figure()
        before=k.fit(cfg,table,points,k.grid(points))[-2]
        side=table["shoe_L"]["visible"]["side"]
        toe=max(b for _,_,b in side); heel=min(a for _,a,_ in side)
        table["shoe_L"]["visible"]["side"]=[[y,a,min(b,heel+.75*(toe-heel))] for y,a,b in side]
        del table["shoe_R"]["visible"]["side"]
        *_,report,problems=k.fit(cfg,table,points,k.grid(points))
        self.assertEqual(before["feet"],report["feet"])
        self.assertIn("foot_L",report["unresolved"])
    def test_silhouette(self):
        """An arm the side view does not show still stays inside the figure."""
        import place.skeleton as k
        cfg,table,points,_=figure()
        del table["sleeve_R"]["visible"]["side"]
        front,side=k.bounds(table,["sleeve_R"])
        y=sorted(side)[len(side)//2]
        self.assertEqual(side[y][0],min(a for d in table.values() if "side" in d["visible"] for a,_ in k.runs_of(d,"side").get(y,[])))
        rows,*_,problems=k.fit(cfg,table,points,k.grid(points))
        self.assertEqual(problems,[])
        for h,(_,_,b,f) in rows["forearm_R"].items():
            if h in side: self.assertTrue(b>=side[h][0]-4 and f<=side[h][1]+4,h)
    def test_wrong_knee(self):
        import place.skeleton as k
        cfg,table,points,_=figure()
        points["knee_right"][0]+=110
        *_,problems=k.fit(cfg,table,points,k.grid(points))
        self.assertRegex(" ".join(problems),"joints disagree|leaves the clothes")
    def test_tight_clothes(self):
        import place.skeleton as k
        cfg,table,points,_=figure()
        original=k.fit(cfg,table,points,k.grid(points))[-2]
        for v in table["dress"]["visible"].values():
            for q in v:
                c=(q[1]+q[2])/2; q[1:]=[c-20,c+20]
        *_,report,problems=k.fit(cfg,table,points,k.grid(points))
        self.assertEqual(original["joints"],report["joints"])
        self.assertEqual(original["girth"],report["girth"])
        self.assertRegex(" ".join(problems),"leaves the clothes")
    def test_missing_joint(self):
        import place.skeleton as k
        cfg,table,points,_=figure()
        points["hip_left"][2]=0
        with self.assertRaisesRegex(ValueError,"hip_left"): k.fit(cfg,table,points,k.grid(points))
    def test_smooth_joint(self):
        import numpy as np
        from shared.bones import melt,surface
        one=lambda a,b:dict(a=a,b=b,t=[0,1],w=[10,10],d=[8,8],cu=[0,0],cv=[0,0])
        straight=[one([0,0,0],[0,50,0]),one([0,50,0],[0,100,0])]
        edge=np.array([[10.,y,0] for y in range(20,81,5)])
        self.assertLess(abs(melt(straight,edge,2.)).max(),.5,"a straight limb swells at its joint")
        q,normal=surface(dict(own=[straight[0]],near=[straight[1]],blend=2.),1.)
        self.assertLess(abs(melt(straight,q,2.)).max(),.5)
        self.assertLess(q[:,1].max(),62)
        self.assertGreater((normal[:,0]*q[:,0]).mean(),0)

class Gauge(unittest.TestCase):
    """Numbers come from the pixels: known shapes are drawn, and have to be read back."""
    def disc(self, x, y, a, b):
        j,i = np.indices((120,100)); return ((i+.5-x)/a)**2+((j+.5-y)/b)**2<=1

    def test_enclosed_part_is_told_apart(self):
        import infer.gauge as gauge
        o = np.zeros((120,100),int); o[20:100,20:80] = 1; o[50:60,45:55] = 2
        self.assertEqual(gauge.around(o),[(2,1)])

    def test_face_outline_is_that_of_the_pixels(self):
        import infer.gauge as gauge
        from infer.sheet import Sheet
        face = self.disc(50,60,25,35); hair = np.zeros_like(face); hair[:70,:40] = True; hair &= self.disc(50,50,40,45)
        o = np.where(hair,2,np.where(face,1,0)); pic = np.zeros((*o.shape,3))
        sheet = Sheet(dict(front=pic),dict(front=o),["face","hair"],dict(front=dict(origin=50.)),np.array([[False,False],[True,False]]))
        got = gauge.face_lines(sheet); whole = {int(y):np.flatnonzero(face[y]) for y in np.flatnonzero(face.any(1))}
        self.assertEqual(got["chin"],max(whole))
        for y,l,r in got["front"]:
            if len(whole[y])<2: continue
            self.assertEqual(r,whole[y][-1]+1-50)
            if y>=70: self.assertEqual(l,whole[y][0]-50)
        self.assertTrue(all(l is None for y,l,r in got["front"] if 40<y<69))

    def test_lines_between_strands_are_read(self):
        import infer.gauge as gauge
        own = np.zeros((90,120),bool); own[10:80,10:110] = True; pic = np.full((90,120,3),160.); pic[10:80,43:45] = pic[10:80,76:78] = 60; pic[40:42,20:23] = 60
        k = gauge.grooves(pic,own,1.); self.assertTrue(k[20:70,43:45].any(1).all() and k[20:70,76:78].any(1).all()); self.assertFalse(k[20:70,14:38].any() or k[20:70,50:70].any())

    def test_marks_do_not_move_with_the_guess(self):
        import infer.gauge as gauge
        face = self.disc(50,60,30,40); pic = np.full((120,100,3),(240,210,190),float); pic[55:61,35:43] = (60,30,30); pic[80:82,46:54] = (150,60,60)
        found = gauge.marks(pic,face,1.); self.assertEqual(len(found),2)
        for dx in (-3,0,4): self.assertEqual(gauge.nearest(found,(39+dx,58+dx),5)["box"],[35,55,43,61])
        self.assertIsNone(gauge.nearest(found,(70,30),5))


class Describe(unittest.TestCase):
    """The table build.py works with: what touches and what goes around what is measured, which of two is in front is what the agent says."""
    SAID = dict(coat=dict(in_front_of=["sleeve","stocking"],reason="x"),head=dict(in_front_of=["coat"],reason="x"),belt=dict(attached_to="coat",reason="x"))
    def host_choice(self, front, side, back, answers=None):
        names = ["arm_R","arm_L","pin","tag"]
        owner = {v:np.array([[a,3,b],[0,0,0],[a,4,b]]) for v,(a,b) in zip(("front","side","back"),(front,side,back))}
        sheet = SimpleNamespace(names=names,id=dict(zip(names,range(1,5))),owner=owner,views=owner.keys)
        return relate.hosts(sheet,dict(arm={},pin=dict(host="arm"),tag=dict(host="arm")),answers)

    def test_host_contact_priority(self):
        right,left,tie = (1,0),(2,2),(1,2)
        self.assertEqual(self.host_choice(right,left,left)["pin"],"arm_R")
        self.assertEqual(self.host_choice(tie,right,left)["pin"],"arm_R")
        self.assertEqual(self.host_choice(tie,tie,left)["pin"],"arm_L")

    def test_host_ties_reported_together(self):
        with self.assertRaises(SystemExit) as caught: self.host_choice(*[(1,2)]*3)
        for name in ("pin","tag","arm_R","arm_L","host_side"): self.assertIn(name,str(caught.exception))

    def test_host_side_only_breaks_ties(self):
        answers = dict(pin=dict(host_side="L"),tag=dict(host_side="R"))
        self.assertEqual(self.host_choice(*[(1,2)]*3,answers),dict(pin="arm_L",tag="arm_R"))
        self.assertEqual(self.host_choice((1,0),(1,2),(1,2),answers)["pin"],"arm_R")

    def figure(self, first):
        import infer.gauge as gauge
        o = np.zeros((400,200),int); ids = ["head","coat","belt","sleeve","stocking","pin"]; j,i = np.indices(o.shape)
        o[(i-100)**2+(j-40)**2<30**2] = 1
        box = dict(coat=np.s_[70:230,60:140],belt=np.s_[140:155,60:140],pin=np.s_[100:110,95:105])
        o[230:380,70:92] = o[230:380,108:130] = 5
        o[box["coat"]] = 2; o[80:200,35:75] = o[80:200,125:165] = 4
        if first=="coat": o[box["coat"]] = 2
        o[box["belt"]] = 3; o[box["pin"]] = 6
        p = dict(ear_right=[75,40],ear_left=[125,40],eye_right=[88,38],eye_left=[112,38],shoulder_right=[62,82],shoulder_left=[138,82],elbow_right=[52,140],elbow_left=[148,140],
                 wrist_right=[50,198],wrist_left=[150,198],hip_right=[82,215],hip_left=[118,215],knee_right=[81,300],knee_left=[119,300],ankle_right=[81,378],ankle_left=[119,378])
        parts = [dict(id=n,shape=s) for n,s in zip(ids,("head","wrap","band","tube","tube","attached"))]
        return parts,dict(front=gauge.overlaps(o)),p

    def test_table_follows_the_drawing(self):
        parts,seen,p = self.figure("coat"); t,note = relate.describe(parts,seen,p,self.SAID); self.assertEqual(note["undecided"],[])
        self.assertEqual({n:r["on"] for n,r in t.items()},dict(head="head",coat="torso",belt="torso",sleeve="arm",stocking="leg",pin="torso"))
        self.assertIn("torso",t["coat"]["limbs"]); self.assertEqual(t["sleeve"]["limbs"],["arm"]); self.assertTrue(t["sleeve"]["paired"])
        self.assertGreater(t["coat"]["layer"],t["sleeve"]["layer"]); self.assertGreater(t["pin"]["layer"],t["coat"]["layer"])
        self.assertEqual((t["pin"]["host"],t["pin"]["unit"],t["belt"]["unit"]),("coat","coat","coat"))
        t,_ = relate.describe(parts,seen,p,dict(sleeve=dict(in_front_of=["coat"],reason="x"))); self.assertGreater(t["sleeve"]["layer"],t["coat"]["layer"])

    def test_an_arm_that_hangs_before_a_coat_is_not_inside_of_it(self):
        """The coat gets wide below the waist, and the forearms hang in front of it. It goes around the trunk and the upper arms at most."""
        import infer.gauge as gauge
        parts,seen,p = self.figure("coat"); o = seen["front"]["owner"].copy(); o[170:230,30:170] = 2; o[150:200,35:75] = o[150:200,125:165] = 4
        t,_ = relate.describe(parts,dict(front=gauge.overlaps(o)),p)
        self.assertEqual({"forearm_R","forearm_L"}&set(t["coat"]["beside"]),{"forearm_R","forearm_L"}); self.assertIn("torso",t["coat"]["limbs"])

    def test_a_hat_goes_over_the_hair(self):
        """Hair is seen before the far half of the brim, and the brim parts the crown from the hair. Neither turns the order round."""
        import infer.gauge as gauge
        parts,seen,p = self.figure("coat"); o = seen["front"]["owner"].copy(); j,i = np.indices(o.shape); top = 5
        o[(i-100)**2/85**2+(j-32)**2/22**2<1] = 8; o[((i-100)**2+(j-40)**2<36**2)&(j>26)] = 9; o[(i-100)**2+(j-44)**2<24**2] = 1; o[top:16,80:120] = 7; o[16:20,75:125] = 10
        parts += [dict(id=n,shape=s) for n,s in (("hat","closed"),("brim","flare"),("hair","strand"),("ribbon","band"))]
        t,_ = relate.describe(parts,dict(front=gauge.overlaps(o)),p,dict(brim=dict(attached_to="hat",in_front_of=["hair"],reason="x"),ribbon=dict(attached_to="hat",reason="x")))
        for n in ("hat","brim"): self.assertGreater(t[n]["layer"],t["hair"]["layer"],n)
        self.assertEqual(t["ribbon"]["host"],"hat"); self.assertGreater(t["ribbon"]["layer"],t["hat"]["layer"])

    def test_a_seam_ends_the_wrap(self):
        """Where neither a wrap nor a tube is in front, they are joined. The wrap does not go around the limb in the tube."""
        parts,seen,p = self.figure("coat"); p = {**p,"elbow_right":[70,110],"elbow_left":[130,110]}
        self.assertIn("arm",relate.describe(parts,seen,p,self.SAID)[0]["coat"]["limbs"])
        t,note = relate.describe(parts,seen,p,dict(sleeve=dict(next_to=["coat"],reason="x"))); self.assertIn("sleeve",t["coat"]["unsure"]); self.assertNotIn("arm",t["coat"]["limbs"]); self.assertNotIn(("coat","sleeve"),note["undecided"])

    def test_only_what_does_not_follow_is_asked(self):
        """Pairs without an answer are handed back. What follows from the answers and from what a part is fixed to is not asked."""
        parts,seen,p = self.figure("coat"); _,note = relate.describe(parts,seen,p); self.assertEqual(note["unfixed"],["belt"]) # The coat surrounds the pin, and the belt meets the sleeves as well.
        _,note = relate.describe(parts,seen,p,dict(belt=self.SAID["belt"])); self.assertEqual(note["unfixed"],[]); self.assertIn(("coat","sleeve"),note["undecided"])
        self.assertFalse({("coat","pin"),("belt","coat")}&set(note["undecided"]))
        t,note = relate.describe(parts,seen,p,self.SAID); self.assertEqual(note["undecided"],[]); self.assertEqual(note["source"]["belt"]["in_front_of"]["sleeve"],"follows from the others")

    def test_what_the_agent_says_counts_only_where_two_parts_touch(self):
        parts,seen,p = self.figure("coat"); plain,_ = relate.describe(parts,seen,p,self.SAID); far,note = relate.describe(parts,seen,p,{**self.SAID,"stocking":dict(in_front_of=["pin"],reason="x")})
        self.assertEqual(note["unused"],[("stocking","pin")]); self.assertEqual({n:q["layer"] for n,q in far.items()},{n:q["layer"] for n,q in plain.items()})
        for q in (dict(in_front_of=["sleeve"],reason="x"),dict(next_to=["sleeve"],reason="x")):
            with self.assertRaises(ValueError): relate.describe(parts,seen,p,dict(sleeve=dict(in_front_of=["coat"],reason="x"),coat=q))

    def test_answers_that_go_round_in_a_circle_are_named(self):
        import infer.relate as tool
        layer,dropped,_ = tool.order(["a","b","c"],[("a","b",2.),("b","c",2.),("c","a",2.)],{}); self.assertEqual(dropped,[("c","a")]); self.assertGreater(layer["a"],layer["c"])

class Ends(unittest.TestCase):
    """Where a surface begins and ends, all the way around."""
    def pipe(self, **more):
        import geometry.form as form
        ys = np.arange(0.,101.); n = 360; x = np.arange(-40.,41.); flat = (x,np.full(81,80.))
        return dict(ys=ys,cx=np.zeros(101),cz=np.zeros(101),radius=np.full((101,n),30.),half=np.full(101,30.),blur=4.,begin=dict(front=(x,np.zeros(81)),back=(x,np.zeros(81))),end=dict(front=flat,back=flat),**more)

    def cut(self, f):
        """The surface of what lies around that axis, between its two lines."""
        import geometry.form as form
        import geometry.shape as shape
        r = f["radius"]; start,way = shape.rays(f["ys"],f["cx"],f["cz"],r.shape[1]); p = (start+way*r[...,None]).reshape(-1,3); keep = np.minimum(p[:,1]-form.line_at(f,"begin",p),form.line_at(f,"end",p)-p[:,1]).reshape(r.shape); q = shape.sheet(f["ys"],f["cx"],f["cz"],r,0.,keep); pts = shape.sample(q,1.); return dict(p=pts,n=shape.normal(q,pts))

    def test_a_narrow_place_is_not_the_end(self):
        """Wide, narrow, and wide again, like a boot with a cuff. In the outer columns paper shows between the two wide places."""
        import infer.gauge as gauge
        from infer.sheet import Sheet
        o = np.zeros((100,60),int); o[10:40,10:50] = 1; o[40:70,20:40] = 1; o[70:90,10:50] = 1
        s = Sheet({"front":np.zeros((100,60,3))},{"front":o},["boot"],{"front":dict(origin=30.)},np.zeros((1,1),bool)); q = gauge.lines(s,"front","boot")
        self.assertTrue((np.array(q["end"])==90).all())

    def test_a_rounded_outline_is_not_where_the_sides_end(self):
        import geometry.form as form
        f = self.pipe(); x = np.arange(-40.,41.); f["end"]["front"] = f["end"]["back"] = (x,80-20.*(abs(x)>27)) # In front the outline turns away at its two sides. The part goes on to 80 all around.
        self.assertTrue((form.line_at(f,"end",np.array([[30.,60.,0.],[0.,60.,30.],[-30.,60.,0.]]))>78).all())
        slant = (x,80-x/2); f["end"]["front"] = f["end"]["back"] = slant; self.assertTrue(np.allclose(form.line_at(f,"end",np.array([[-20.,60.,20.],[20.,60.,20.]])),[90,70])) # A real slant stays.

    def test_what_goes_around_an_axis_faces_outward(self):
        """Its outward directions point away from the axis."""
        import common.solid as solid
        f = self.pipe(); m = self.cut(f); away = m["p"]*[1,0,1]-np.stack([np.interp(m["p"][:,1],f["ys"],f["cx"]),0*m["p"][:,0],np.interp(m["p"][:,1],f["ys"],f["cz"])],1)
        self.assertGreater((m["n"]*solid.unit(away)).sum(1).min(),.9)

    def test_a_band_keeps_its_own_end_across_a_slanted_join(self):
        import geometry.form as form
        t = np.linspace(0,2*np.pi,2000,endpoint=False); host = np.concatenate([np.c_[30*np.sin(t),h*(60-20*np.cos(t)),30*np.cos(t)] for h in np.linspace(0,1,60)]) # Its lower edge is slanted.
        f = self.pipe(); f["within"] = form.extent(host,f["ys"],f["cx"],f["cz"],360); p = self.cut(f)["p"]
        # A slanted host ending at 40 in front does not cut the measured band at 80.
        for z in (30,-30): self.assertAlmostEqual(p[abs(p[:,2]-z)<.3][:,1].max(),80,delta=1.5)
        np.testing.assert_array_equal(p,self.cut(self.pipe())["p"])


class Around(unittest.TestCase):
    """What a part goes around, on solids whose place is known."""
    ON = dict(face="head",torso="torso",hips="torso",upper_arm="arm",hand="arm",thigh="leg")

    def solid(self, *sides):
        """The values of a block between these sides: left, right, top, bottom, back, front."""
        x0,x1,y0,y1,z0,z1 = sides; y,x = np.mgrid[:140,:140]+.5; x = x-70; o = np.ones(x.shape); return dict(kind="field",view="front",edge=np.min([x-x0,x1-x,y-y0,y1-y],0),mid=o*(z0+z1)/2,half=o*(z1-z0)/2,origin=70.,facing=1,turn=np.eye(3),move=np.zeros(3))

    def built(self, b, values):
        """Gives a placer the values of parts that were settled before."""
        import geometry.shape as shape
        b.values = {n:shape.known(q,b.step) for n,q in values.items()}; b.places = {n:q["places"] for n,q in b.values.items()}; b.colors,b.sizes,b.given,b.deep = {},{},{},{}

    def lines(self, solids):
        """The bones that a placer looks for, one down the middle of every block. solids: {name: sides}."""
        return {n.removeprefix("body_").replace("face","head"):dict(own=[dict(a=[(x0+x1)/2,y0,(z0+z1)/2],b=[(x0+x1)/2,y1,(z0+z1)/2])]) for n,(x0,x1,y0,y1,z0,z1) in solids.items()}

    def inferred(self, b):
        """Run the dimensional inference on the same synthetic tables as the placer."""
        from place.body import Plans
        q = Plans.__new__(Plans); q.__dict__.update(vars(b)); q.roles = {k:dict({"unit":k},**v) for k,v in b.roles.items()}
        q.__dict__.pop("plans", None)
        from infer.visibility import column_rules
        if hasattr(q,"columns"):
            resolved = column_rules(q.sheet,q.columns)
            q.columns = {(v,n):a for v,row in resolved.items() for n,a in row.items()}
        from infer.visibility import Visibility,edge_rules
        q.sequence = b.order() if hasattr(b,"order") else Visibility.order(q)
        if not hasattr(b,"order"):
            q.sheet.edges = edge_rules(q.sheet)
        q.coverage = {}
        for n in q.sheet.names:
            if not hasattr(b,"order") and hasattr(q,"ends") and q.views_of(n):
                rows = [q.told("rows",v,k) for v,k in q.views_of(n)]
                q.coverage[n] = [Visibility.covered(q,n,0,min(r[0] for r in rows)),
                                 Visibility.covered(q,n,1,max(r[1] for r in rows))]
        q.openings,q.sweeps = Visibility.curves(q,q.sequence) if not hasattr(b,"order") else ({},{})
        b.plans = q.plans(getattr(b,"hosts",{}))

    def surface_of(self, b, name):
        import geometry.shape as shape
        q = b.values[name]; p = shape.sample(q,b.step); return dict(p=p,n=shape.normal(q,p))

    def placer(self, solids, name, role, rows, edges=(), kind="place.Placer"):
        """solids: {name: sides}. edges: {(view, name): (first row, last row, one end, other end)}, what is measured of a part. In all other rows its ends are hidden. kind: the class it is of."""
        import importlib
        import common.solid as solid
        borders = {}
        for (view,n),(a,b,l,r) in dict(edges).items(): q = borders[view,n] = np.full((120,2,4),np.nan); q[a:b+1] = [[l,0,0,0],[r,0,0,0]]
        own = getattr(importlib.import_module(MODULES[kind.split(".")[0]]),kind.split(".")[1]); b = own.__new__(own); b.notes = {}; b.clear = {}; b.gap,b.step,b.line,b.middle = 2.,1.,2.,5.; self.built(b,{n:self.solid(*q) for n,q in solids.items()})
        b.roles = {**{n.removesuffix("_R").removesuffix("_L"):dict(shape="skin",layer=0,limbs=[],covers_bones=[],on=self.ON[n.removeprefix("body_").removesuffix("_R").removesuffix("_L")]) for n in solids},name.removesuffix("_R"):dict(dict(covers_bones=[]),**role)}
        b.shapes = self.lines(solids); b.hosts = {}; b.holds = relate.holds([*(n for n in solids if not n.startswith("body_")),name],b.roles,{})
        b.sheet = solid.Views({v:dict(origin=60.,facing=1) for v in ("front","side")},[name],{v:np.zeros((1,1),bool) for v in ("front","side")},{"front":{name},"side":set()},2.,{},borders); b.rows = lambda n: (*rows,rows[0])
        from infer.visibility import edge_rules
        b.sheet.edges = edge_rules(b.sheet)
        return b

    def test_a_slanted_foot_is_open_all_around(self):
        """In front the shape ends high, behind it ends low, and there a cape hides its lowest rows. Its surface goes down to the foot in every direction, and no further. Nothing closes it below."""
        import infer.gauge as gauge
        import place.clothing as place
        from infer.sheet import Sheet
        y,x = np.mgrid[:90,:80]+.5; u = x-40; hat = (abs(u)<20)&(y>10); front,side = np.zeros((2,90,80),int); names = ["hat","hair","cape"]
        front[(abs(u)<20)&(y>10)&(y<80)] = 2; front[hat&(y<40-.5*np.sqrt(np.maximum(400-u*u,0)))] = 1; side[(abs(u)<20)&(y>10)&(y<80)] = 2; side[hat&(y<40-.5*u)] = 1; side[(u<-4)&(u>-30)&(y>35)&(y<80)] = 3 # The foot lies at 30 in front and at 50 behind.
        s = Sheet({v:np.zeros((90,80,3)) for v in ("front","side")},dict(front=front,side=side),names,dict(front=dict(origin=40.),side=dict(origin=40.,facing=1)),np.array([[0,1,0],[0,0,0],[1,1,0]],bool)); low = int(max(np.flatnonzero((o==1).any(1))[-1] for o in s.owner.values())); self.assertLess(low,44)
        b = place.Placer.__new__(place.Placer); b.sheet = s; b.gap,b.step,b.line = 1.,1.,1.; b.clear,b.notes,b.forms,b.hats = {},{},{},{}; self.built(b,dict(core=self.solid(-5,5,18,30,-5,5))); b.roles = {n:dict(shape=k,layer=i,limbs=["head"],on="head") for i,(n,k) in enumerate(dict(hat="closed",hair="strand",cape="wrap").items())}
        b.tables = {f"{v}/strips/hat":gauge.strips(s,v,["hat"],low) for v in s.owner}; b.columns = {(v,"hat"):gauge.columns(s,v,["hat"]) for v in s.owner}; b.rows = lambda n: (10,low,10); b.within = lambda n: dict(core=b.whole("core")); b.under_of = lambda n: "core"
        self.inferred(b); b.closed("hat"); p = self.surface_of(b,"hat")["p"]; foot = b.foot_at(p[:,0],p[:,2],"hat"); self.assertGreater(foot.max(),low+4); self.assertLess((p[:,1]-foot).max(),1.)
        wall = np.hypot(p[:,0],p[:,2])>17; turn = np.floor(np.arctan2(p[:,0],p[:,2])/(2*np.pi)*36).astype(int)%36
        for k in np.unique(turn): self.assertLess(abs((p[:,1]-foot)[wall&(turn==k)].max()),1.,k)
        self.assertFalse(((np.hypot(p[:,0],p[:,2])<15)&(p[:,1]>30)).any()); self.assertEqual(len(b.forms["hat"]["ys"]),len(b.forms["hat"]["cx"]))

    def test_what_covers_the_legs_goes_around_the_hips_above_them(self):
        """Its upper rows are hidden, and there the hips are wider than the thighs. They lie in it all the same, over their whole width."""
        body = dict(body_hips=(-30,30,20,50,-15,15),body_thigh_R=(-25,-3,51,100,-10,10),body_thigh_L=(3,25,51,100,-10,10)); b = self.placer(body,"hose",dict(shape="wrap",layer=2,limbs=["leg"],on="leg",covers_bones=["thigh_R","thigh_L","torso","hips","neck"]),(20,90),{("front","hose"):(60,90,-28.,28.)})
        got = b.within("hose"); self.assertEqual({*got},{*body}); self.assertEqual(len(got["body_hips"]["places"]),len(b.places["body_hips"]))

    def test_a_sleeve_does_not_go_around_the_trunk(self):
        """The trunk reaches between the two ends of the sleeve, as one sees it from in front. The sleeve covers the bones of the arm alone."""
        b = self.placer(dict(body_torso=(-20,20,10,60,-12,12),body_upper_arm_R=(-35,-15,15,55,-8,8)),"sleeve_R",dict(shape="tube",layer=2,limbs=["arm"],on="arm",covers_bones=["upper_arm_R","forearm_R","upper_arm_L","forearm_L"]),(15,55),{("front","sleeve_R"):(20,50,-38.,-12.)})
        self.assertEqual({*b.within("sleeve_R")},{"body_upper_arm_R"})

    def test_a_hand_before_a_dress_is_not_inside_of_it(self):
        """The body is built before all clothes, also a hand and an arm that are drawn before the dress."""
        b = self.placer(dict(body_torso=(-20,20,10,60,-12,12),body_upper_arm_R=(-15,-5,20,45,14,24),hand_R=(-15,-5,46,55,14,24)),"dress",dict(shape="wrap",layer=2,limbs=["torso"],on="torso",covers_bones=["torso","hips","neck"]),(10,60),{("front","dress"):(10,60,-24.,24.)})
        self.assertEqual({*b.within("dress")},{"body_torso"})

    def test_a_layer_contains_all_that_it_goes_around(self):
        import geometry.shape as shape
        from scipy.spatial import cKDTree
        b = self.placer(dict(body_hips=(-30,30,20,50,-15,15),body_thigh_R=(-25,-3,51,100,-10,10)),"hose",dict(shape="wrap",layer=2,limbs=["leg"],on="leg",covers_bones=["thigh_R","thigh_L","torso","hips","neck"]),(20,90)); hold = b.within("hose"); self.assertEqual(len(hold),2)
        ys = np.arange(0.,116.); need = shape.needed([*hold.values()],2.,ys,0*ys,0*ys,360,1.); made = shape.sheet(ys,0*ys,0*ys,shape.around(0*need,need,2.,2.))
        near = cKDTree(shape.sample(made,.25))
        for v in hold.values(): p = v["places"]; self.assertLess(shape.out(made,p).max(),0); self.assertGreater(near.query(p)[0].min(),2.-.1)

    def test_a_band_does_not_go_around_the_plate_that_grows_from_it(self):
        """A ribbon around a hat need not enclose the brim. The hat, the hair and the head in it stay inside of the ribbon."""
        b = self.placer(dict(face=(-12,12,15,70,-12,12)),"ribbon",dict(shape="band",layer=4,limbs=["head"],on="head",covers_bones=["head"],host="hat"),(20,30),{("front","ribbon"):(20,30,-20.,20.)})
        for n,shape,layer,sides in (("hair","strand",1,(-14,14,13,60,-14,14)),("hat","closed",3,(-18,18,10,32,-18,18)),("brim","flare",3,(-35,35,29,32,-35,35))): b.roles[n] = dict(shape=shape,layer=layer,limbs=["head"],on="head",covers_bones=["head"]); v = {**b.values,n:self.solid(*sides)}; self.built(b,v)
        b.sheet.id["brim"] = 2; b.sheet.hides = {v:np.zeros((2,2),bool) for v in b.sheet.hides}; b.roles["face"]["covers_bones"] = ["head"]; b.sheet.grown = dict(hat=["brim"],ribbon=["brim"]); b.holds = relate.holds(["ribbon","face","hair","hat","brim"],b.roles,b.sheet.grown); self.assertEqual([*b.within("ribbon")],["face","hair","hat"])

    def test_bare_skin_has_the_color_it_is_drawn_with_on_the_same_limb(self):
        """A hand is drawn beside the thigh, and the neck shows. The thigh has the usual color of skin all over, the neck that of the drawn neck, and beside it the usual one."""
        import place.body as body
        import build.color as color_
        import common.solid as solid
        names = ["hand_R","neck"]; box = slice(0,120),slice(0,120); inks = {}
        for n,color,rows,cols in (("hand_R",(200.,40.,40.),slice(70,90),slice(30,45)),("neck",(40.,40.,200.),slice(10,30),slice(50,70))): sure = np.zeros((120,120)); sure[rows,cols] = 1; inks["front",n] = box,np.zeros((120,120,3))+color,sure
        b = body.Body.__new__(body.Body); b.line = 2.; b.skin = np.array([240.,200.,180.]); b.sheet = solid.Views({"front":dict(origin=60.)},names,{"front":np.zeros((2,2),bool)},{"front":{*names}},2.,inks,{},names)
        b.roles = {**{"body_"+n:dict(shape="skin",on=on) for n,on in (("thigh","leg"),("neck","torso"))},"hand":dict(shape="hand",on="arm"),"neck":dict(shape="neck",on="torso")}; n = np.zeros((3,3))+[0,0,1]
        np.testing.assert_allclose(color_.color(b.bare_color("thigh_R"),b.sheet,b.line,np.array([[-14.,80,8],[-22,80,8],[10,110,8]]),n),np.tile(b.skin,(3,1))) # Beside the hand, behind it, and far from it.
        np.testing.assert_allclose(color_.color(b.bare_color("neck"),b.sheet,b.line,np.array([[0.,20,8],[5,25,8],[0,60,8]]),n),[(40,40,200),(40,40,200),b.skin])

    def test_what_holds_nothing_is_as_deep_as_the_gap(self):
        """Only the front shows it, and it goes around nothing. So it reaches to both sides of the axis of the figure as far as cloth keeps from what it covers."""
        b = self.placer({},"bag",dict(shape="wrap",layer=2,limbs=["torso"],on="torso"),(20,60),{("front","bag"):(20,60,-14.,10.)}); q = np.array(b.sections("bag",np.arange(20,61),{}))
        self.assertTrue(np.isfinite(q).all()); np.testing.assert_allclose(q[1]-q[0],24.); np.testing.assert_allclose(q[3]-q[2],2*b.gap); np.testing.assert_allclose((q[2]+q[3])/2,5.)

    def drawn(self, names, roles, front, side, back, solids):
        """A placer that has measured these pictures, a number for every pixel. Every part is drawn over those that come after it in the list. solids: {name: values}, what was settled before."""
        import infer.gauge as gauge
        import place.clothing as place
        import common.solid as solid
        from infer.sheet import Sheet
        o = dict(front=front,side=side,back=back); shape = front.shape; n = len(names); s = Sheet({v:np.zeros((*shape,3)) for v in o},o,names,dict(front=dict(origin=60.),side=dict(origin=60.,facing=1),back=dict(origin=60.)),np.triu(np.ones((n,n),bool),1))
        b = place.Placer.__new__(place.Placer); b.sheet = s; b.gap,b.step,b.line,b.middle = 2.,1.,1.,0.; b.clear,b.notes,b.forms,b.joints = {},{},{},{}; b.roles = {n:dict(dict(covers_bones=["torso"]),**q) for n,q in roles.items()}; self.built(b,solids); b.shapes = self.lines(dict(torso=(0,0,15,95,0,0)))
        b.hosts,b.holds = relate.hosts(s,b.roles),relate.holds(names,b.roles,{})
        b.ends = gauge.beyond(s,b.line); b.lines = {k:{v:gauge.lines(s,v,k) for v in o if s.seen(v,k)} for k in names}; b.tables = {}
        for v,q in o.items():
            b.tables[f"{v}/figure/all"] = q>0
            for k in [k for k in names if s.seen(v,k)]:
                own,within,over = gauge.lying(s,v,k); r = np.flatnonzero(own.any(1)); b.tables.update({f"{v}/{i}/{k}":t for i,t in dict(rows=r[[0,-1]],shape=own,strips=gauge.strips(s,v,[k],0),round=2.*own).items()})
        b.most = {k:max(b.views_of(k),key=lambda q:b.tables[f"{q[0]}/shape/{q[1]}"].sum()) for k in names}; self.inferred(b); return b

    def coat(self, **more):
        """A coat from row 20 to 79, 20 to each side. All views draw its hem round: over the last rows its outline comes in to half of that. more: {name: (role, sides)}, what lies under it and shows beside it in front."""
        y,x = np.mgrid[:120,:120]+.5; u = x-60; half = 10+10*np.sqrt(np.clip(1-(np.maximum(y-68,0)/12)**2,0,1)); own = (y>20)&(y<80)&(abs(u)<half); front = own*1
        for i,(_,q) in enumerate(more.values()): front[~own&(u>q[0])&(u<q[1])&(y>q[2])&(y<q[3])] = i+2
        roles = {"coat":dict(shape="wrap",layer=3,limbs=["torso"],on="torso",covers_bones=["torso","hips","upper_arm_R","upper_arm_L"]),"body_torso":dict(shape="skin",layer=0,limbs=[],on="torso"),**{n.removesuffix("_R"):r for n,(r,_) in more.items()}}
        b = self.drawn(["coat",*more],roles,front,own*1,own*1,dict(body_torso=self.solid(-8,8,15,95,-6,6),**{n:self.solid(*q) for n,(_,q) in more.items()})); b.shapes.update(self.lines({"upper_arm"+n[-2:]:q for n,(_,q) in more.items()})); return b

    def test_foreground_bridge_stops_at_background_and_inner_cloth(self):
        import infer.gauge as gauge
        own = np.array([[1,2,2,1],[1,0,2,1],[1,3,2,1],[2,2,1,1]])
        sheet = SimpleNamespace(owner={"front":own},id={"outer":1},
            hides={"front":np.array([[0,0,1],[1,0,1],[0,0,0]],bool)})
        expected = own==1
        expected[0] = True
        np.testing.assert_array_equal(gauge.support(sheet,"front","outer"),expected)

    def test_foreground_is_not_an_opening(self):
        import place.clothing as place
        b = self.coat()
        b.roles["coat"]["open"] = True
        gap = np.full((120,120),-1.)
        b.tables["front/opening/coat"] = gap
        rows = np.arange(20,80)
        radius = np.full((len(rows),128),20.)
        axis = np.zeros(len(rows))
        self.inferred(b)
        self.assertIsNone(b.open_arc("coat",rows,axis,radius))
        gap[40:50,55:65] = 1.
        self.inferred(b)
        left,right = b.open_arc("coat",rows,axis,radius)
        self.assertTrue(np.array_equal(left>0,(rows>=40)&(rows<50)))
        self.assertTrue(np.array_equal(right<2*np.pi,left>0))

    def test_sampling_preserves_close_points(self):
        import build.pipeline as build
        from unittest.mock import patch
        p = np.array([[0.,0.,0.],[.1,0.,0.],[.2,0.,0.]])
        n = np.tile([0.,0.,1.],(3,1))
        with patch.object(build.shape,"sample",return_value=p),patch.object(build.shape,"normal",return_value=n),patch.object(build.color,"color",return_value=n):
            got,normal,rgb = build.splats_of({}, {}, None, 1., 1.)
        np.testing.assert_array_equal(got,p)
        np.testing.assert_array_equal(normal,n)

    def test_a_round_hem_does_not_close_the_cloth(self):
        """The line of the hem is drawn round. The cloth goes down to it as wide as it is above, and nothing closes it below."""
        b = self.coat(); b.around_axis("coat"); r = b.forms["coat"]["radius"]; m = self.surface_of(b,"coat"); p,n = m["p"],m["n"]; self.assertEqual(len(r),60); self.assertGreater(np.diff(r[30:],axis=0).min(),-b.step)
        low = p[:,1]>50; self.assertGreater(np.hypot(p[low][:,0],p[low][:,2]).min(),18.); self.assertLess(abs(n[low][:,1]).max(),.5)

    def test_a_sleeve_beside_a_round_hem_stays_inside_of_the_coat(self):
        """The sleeve hangs within the width of the coat. Only where the hem turns in it shows beside it."""
        import geometry.shape as shape
        b = self.coat(sleeve_R=(dict(shape="tube",layer=2,limbs=["arm"],on="arm",covers_bones=["upper_arm_R","upper_arm_L"]),(-19,-13,30,95,-3,3))); p = b.places["sleeve_R"]; got = b.within("coat")["sleeve_R"]; row = (p[:,1]>=30)&(p[:,1]<=79)
        self.assertTrue((b.sheet.owner["front"][70:80]==2).any()); self.assertEqual(((got["places"][:,1]>=30)&(got["places"][:,1]<=79)).sum(),row.sum())
        b.around_axis("coat"); q = b.values["coat"]; q = shape.sheet(np.r_[q["ys"][0]-99,q["ys"],q["ys"][-1]+99],*(np.pad(q[k],((1,1),*((0,0),)*(q[k].ndim-1)),mode="edge") for k in ("cx","cz","radius"))); p = p[(p[:,1]>32)&(p[:,1]<79)]; self.assertLess(shape.out(q,p).max(),-b.gap_of("coat")+b.step/2) # Without its two ends.

    def test_a_slanted_band_goes_down_to_its_line_behind(self):
        """In front the sash runs from 30 to 40, behind from 50 to 60. Each half ends where its own view shows it."""
        y,x = np.mgrid[:120,:120]+.5; u = x-60; pic = {}
        for v,wide,top in (("front",20,30),("back",20,50),("side",12,40-10*u/12)): on = abs(u)<wide; pic[v] = np.where(on&(y>top)&(y<top+10),1,2*(on&(y>10)&(y<90)))
        b = self.drawn(["sash","shirt"],dict(sash=dict(shape="band",layer=3,limbs=["torso"],on="torso",host="shirt"),shirt=dict(shape="wrap",layer=2,limbs=["torso"],on="torso")),pic["front"],pic["side"],pic["back"],dict(shirt=self.solid(-20,20,10,90,-12,12)))
        b.band("sash"); p = self.surface_of(b,"sash")["p"]; p = p[abs(p[:,0])<5]
        for sign,top,low in ((1,30,40),(-1,50,60)): q = p[sign*p[:,2]>0][:,1]; self.assertAlmostEqual(q.min(),top,delta=b.step); self.assertAlmostEqual(q.max(),low,delta=b.step)

    def test_what_the_side_draws_further_back_lies_there(self):
        """A round pin on a round trunk, behind the middle of its side. In front it shows at the edge."""
        import geometry.shape as shape
        y,x = np.mgrid[:120,:120]+.5; u = x-60; ys = np.arange(10.,91.); v = shape.sheet(ys,0*ys,0*ys,np.full((81,360),20.)); trunk = (abs(u)<20)&(y>10)&(y<90)
        front,side = (np.where(q,1,2*trunk) for q in (((u+19.5)/2.5)**2+((y-50)/4)**2<1,np.hypot(u+11,y-50)<4))
        b = self.drawn(["pin","shirt"],dict(pin=dict(shape="attached",layer=3,limbs=[],on="torso",host="shirt"),shirt=dict(shape="wrap",layer=2,limbs=["torso"],on="torso")),front,side,2*trunk,dict(shirt=v))
        b.attached("pin"); self.assertEqual({*b.values},{"shirt","pin"}); z = self.surface_of(b,"pin")["p"][:,2]; self.assertAlmostEqual((z.min()+z.max())/2,-11.,delta=2*b.step)

    def only(self, view, name, role, solids, mask, **more):
        """A placer with a part that this view alone shows. As in the real tables, a view that does not show it has an empty outline and no rows of it."""
        import infer.gauge as gauge
        b = self.placer(solids,name,role,(30,50),**more); s = b.sheet
        if role.get("host"):
            b.roles["skin"] = dict(shape="skin",skin=True,layer=0,on=role["on"])
            b.hosts = dict.fromkeys((name,twin(name)),role["host"])
        s.axes["back"] = dict(origin=60.,facing=1); s.hides["back"] = np.zeros((1,1),bool); s.shown = {v:{name} if v==view else set() for v in ("front","side","back")}
        b.tables = {f"{v}/figure/all":np.ones(mask.shape,bool) for v in s.shown}; b.tables.update({f"{v}/shape/{name}":np.zeros(mask.shape,bool) for v in s.shown}); b.tables.update({f"{view}/{k}/{name}":q for k,q in (("shape",mask),("strips",gauge.strips(SimpleNamespace(owner={view:mask*1},id={name:1},hides=s.hides),view,[name],0)),("round",2.*mask),("locks",2.*mask))}); b.most = {k:(view,name) for k in (name,twin(name))}; return b

    def test_what_only_the_back_shows_lies_on_the_back(self):
        """The columns of the back view run the other way: 48 to 56 are 4 to 12 from the middle."""
        mask = np.zeros((120,120),bool); mask[30:50,48:56] = True
        for shape in ("attached","cord"):
            with self.subTest(shape=shape):
                b = self.only("back","bow",dict(shape=shape,layer=2,limbs=[],on="torso",host="skin"),dict(body_torso=(-20,20,10,60,-12,12)),mask); self.inferred(b); b.attached("bow"); self.assertEqual({n for n in b.values if n.startswith("bow")},{"bow"})
                p = self.surface_of(b,"bow")["p"]; self.assertEqual(b.given["bow"]["host"],"body_torso"); self.assertLess(p[:,2].max(),-11.); self.assertGreater(p[:,2].min(),-24.); self.assertAlmostEqual((p[:,0].min()+p[:,0].max())/2,8.,delta=1.5)

    def test_what_only_the_side_shows_lies_on_both_limbs(self):
        """Of a pair the side view shows the near one. The far one is its mirror image, on the limb of its own side."""
        mask = np.zeros((120,120),bool); mask[60:76,56:64] = True
        for shape in ("attached","cord"):
            with self.subTest(shape=shape):
                b = self.only("side","pin_R",dict(shape=shape,layer=2,limbs=[],on="leg",host="skin"),dict(body_thigh_R=(-25,-3,30,100,-10,10),body_thigh_L=(3,25,30,100,-10,10)),mask); b.sheet.names.append("pin_L"); b.sheet.id["pin_L"] = 2; b.tables["side/shape/pin_L"] = 0*mask>0; b.sheet.hides = {v:np.zeros((2,2),bool) for v in b.sheet.hides}
                self.inferred(b)
                for n in ("pin_R","pin_L"): b.attached(n); self.assertEqual(b.given[n]["host"],"body_thigh"+n[-2:])
                self.assertEqual({n for n in b.values if n.startswith("pin")},{"pin_R","pin_L"})
                self.assertLess(self.surface_of(b,"pin_R")["p"][:,0].max(),-24.); self.assertGreater(self.surface_of(b,"pin_L")["p"][:,0].min(),24.)

    def test_a_plate_goes_on_outward_over_what_reaches_out_below_it(self):
        """Hair reaches out further than the ring that the plate grows from, and the side view shows the plate bulged. In every direction the plate goes on from its ring to its rim without turning back, and it lies outside of the hair and the air around that."""
        import geometry.shape as shape
        h = np.linspace(-np.pi,np.pi,721)[:-1]; ring = lambda r,y: np.stack([r*np.cos(h),0*h+y,r*np.sin(h)],-1); hold = [shape.known(self.solid(*k),1.) for k in ((-34,34,52,90,-30,30),(-8,8,52,90,-44,44))]; z = np.arange(-60.,61.)
        q = shape.plate(ring(20,50.),np.zeros(3),ring(60,66.),(z,66-20*np.sqrt(np.clip(1-(z/60)**2,0,1))),(z,np.full(len(z),40.)),2.,2.,1.,hold,2.)
        far = np.linalg.norm(shape.cloth(q,.5)[...,[0,2]],axis=-1); self.assertLess((np.maximum.accumulate(far,0)-far).max(),1.)
        p = shape.sample(q,1.); self.assertGreater(min(shape.out(k,p).min() for k in hold),2.-1.)

    def crown(self, tip, under):
        """A placer that has built a closed shape, 40 wide, with a foot that lies at 30 in front and at 50 behind. tip: whether a tip hangs beside it. under: the sides of what it sits on."""
        import infer.gauge as gauge
        import place.clothing as place
        from infer.sheet import Sheet
        y,x = np.mgrid[:90,:80]+.5; u = x-40; hat = (abs(u)<20)&(y>10); front,side = np.zeros((2,90,80),int); names = ["hat","hair"]
        front[(abs(u)<20)&(y>10)&(y<80)] = 2; front[hat&(y<40-.5*np.sqrt(np.maximum(400-u*u,0)))] = 1; side[(abs(u)<20)&(y>10)&(y<80)] = 2; side[hat&(y<40-.5*u)] = 1
        front[tip&((u>=20)&(u<34)&(y>10)&(y<15)|(u>26)&(u<34)&(y>10)&(y<42))] = 1
        s = Sheet({v:np.zeros((90,80,3)) for v in ("front","side")},dict(front=front,side=side),names,dict(front=dict(origin=40.),side=dict(origin=40.,facing=1)),np.array([[0,1],[0,0]],bool)); low = int(max(np.flatnonzero((o==1).any(1))[-1] for o in s.owner.values()))
        b = place.Placer.__new__(place.Placer); b.sheet = s; b.gap,b.step,b.line = 1.,1.,1.; b.clear,b.notes,b.forms,b.hats = {},{},{},{}; self.built(b,dict(core=self.solid(*under))); b.roles = {n:dict(shape=k,layer=i,limbs=["head"],on="head") for i,(n,k) in enumerate(dict(hat="closed",hair="strand").items())}
        b.tables = {f"{v}/strips/hat":gauge.strips(s,v,["hat"],low) for v in s.owner}; b.columns = {(v,"hat"):gauge.columns(s,v,["hat"]) for v in s.owner}; b.rows = lambda n: (10,low,10); b.within = lambda n: dict(core=b.whole("core")); b.under_of = lambda n: "core"
        self.inferred(b); b.closed("hat"); return b

    def test_a_plate_starts_on_the_surface_of_what_it_grows_from(self):
        """The shape goes around something wider than it is drawn. The ring lies on its surface as built, begins on the left and goes around over the back, and does not reach out to a tip that hangs beside the shape."""
        import geometry.shape as shape
        for tip,under,wide in ((False,(-24,24,14,80,-23,23),25.),(True,(-5,5,18,30,-5,5),20.)):
            with self.subTest(tip=tip):
                b = self.crown(tip,under); foot = b.hats["hat"]; ring = foot["ring"]; part = len(ring)//4; v = b.values["hat"]; f = b.forms["hat"]
                out = ring-np.stack([np.interp(ring[:,1],f["ys"],f["cx"]),ring[:,1],np.interp(ring[:,1],f["ys"],f["cz"])],1); out /= np.linalg.norm(out,axis=1)[:,None]
                self.assertLess(shape.out(v,ring-out).max(),.1); self.assertGreater(shape.out(v,ring+out).min(),0) # Closer than that a place counts as on the surface.
                self.assertAlmostEqual(ring[:,0].max(),wide,delta=1.5); self.assertAlmostEqual(ring[:,0].min(),-wide,delta=1.5)
                turn = np.unwrap(np.arctan2(ring[:,2]-foot["mid"][2],ring[:,0]-foot["mid"][0])); self.assertAlmostEqual(abs(turn[0]),np.pi,delta=.1); self.assertAlmostEqual(turn[-1]-turn[0],2*np.pi,delta=.1); self.assertGreater(ring[part:3*part,0].mean(),ring[:,0].mean())

    def hatted(self, *built):
        """A placer that has built these of a hat, its brim and the hair in them, from the inside out. The hat is 32 wide and ends level at 40, and from there the brim runs evenly down to 52, where it is 68 wide.
        Below the brim the hair is drawn 40 wide. What the hat hides of it is estimated too large: it begins above the hat, is wider than that, and comes out over the brim."""
        import infer.gauge as gauge
        import common.names as names_
        import place.clothing as place
        from infer.sheet import Sheet
        y,x = np.mgrid[:100,:100]+.5; u = abs(x-50); o = np.zeros((100,100),int); o[(u<20)&(y>52)&(y<80)] = 3; o[(u<34)&(y>40+np.maximum(u-16,0)*2/3)&(y<52)] = 2; o[(u<16)&(y>14)&(y<40)] = 1
        s = Sheet({v:np.zeros((100,100,3)) for v in ("front","side")},dict(front=o,side=o),["hat","brim","hair"],dict(front=dict(origin=50.),side=dict(origin=50.,facing=1)),np.array([[0,1,1],[0,0,1],[0,0,0]],bool)); rows = dict(hat=(14,39),brim=(40,51),hair=(0,79))
        b = place.Placer.__new__(place.Placer); b.sheet = s; b.gap,b.step,b.line = 2.,1.,1.; b.clear,b.notes,b.forms,b.hats,b.grows = {},{},{},{},{}; self.built(b,dict(face=self.solid(-8,8,24,70,-8,8)))
        b.roles = dict(face=dict(shape="head",layer=0,limbs=[],on="head"),**{n:dict(shape=k,layer=i,limbs=["head"],on="head",host=h) for n,k,i,h in (("hair","strand",1,None),("hat","closed",2,None),("brim","flare",3,"hat"))}); names_.brims(s,b.roles)
        b.tables = {f"{v}/shape/hair":m==3 for v,m in s.owner.items()}; b.tables.update({f"{v}/seen/{n}":m==s.id[n] for v,m in s.owner.items() for n in s.names}); b.tables.update({f"{v}/bare/all":np.zeros((100,100),bool) for v in s.owner}); b.tables.update({f"{v}/strips/hat":gauge.strips(s,v,["hat"],39) for v in s.owner}); b.columns = {(v,n):gauge.columns(s,v,[n]) for v in s.owner for n in ("hat","brim")}
        b.rows = lambda n: (*rows[n],rows[n][0]); b.hosts = dict(brim="hat"); b.within = lambda n: {k:b.whole(k) for k in b.values if k!="face" or n=="hat"}; b.under_of = lambda n: "face"
        def sections(name, ys, hold): half = np.where(ys<52,46.,20.); return [-half,half,-half,half]
        b.sections = sections; self.inferred(b)
        for n in built: dict(hair=b.strand,hat=b.closed,brim=b.flare)[n](n)
        return b

    def test_plate_equation_uses_the_finished_foot(self):
        from unittest.mock import patch
        import geometry.form as form
        with patch.object(form,"plate_edge",wraps=form.plate_edge) as edge:
            b = self.hatted("hat")
            edge.assert_not_called()
            self.assertEqual(b.plans["hosts"]["brim"],"hat")
            b.flare("brim")
            edge.assert_called_once_with(b.plans["plates"]["brim"],b.hats["hat"]["mid"])

    def test_missing_attachments_are_reported_together(self):
        from contracts.shapes import FIXED
        b = self.hatted()
        b.sheet.names = sorted(FIXED)
        b.roles.update({n:dict(shape=n,layer=2) for n in FIXED})
        b.order = lambda: b.sheet.names
        b.rows = lambda n: (10,20,10)
        b.hosts = {}
        with self.assertRaises(SystemExit) as error: self.inferred(b)
        for n in FIXED: self.assertIn("attached_to of "+n,str(error.exception))

    def test_hidden_hair_lies_on_the_head_and_does_not_move_the_hat(self):
        """The hat and its brim were measured, and the hair under them was not. So the hair lies on the head with the air between, and both get the surface that they have without it. Of the brim that is all beyond the hat and the air around it."""
        import geometry.mesh as mesh
        from scipy.spatial import cKDTree
        b,bare = self.hatted("hair","hat","brim"),self.hatted("hat","brim"); p = self.surface_of(b,"hair")["p"]; far = np.hypot(p[:,0],p[:,2]); self.assertGreater(p[far<14][:,1].min(),14.); self.assertGreater((p[:,1]-40-np.maximum(far-16,0)*2/3)[(far>18)&(far<33)].min(),0.)
        for k in abs(p[(p[:,1]>26)&(p[:,1]<50)][:,[0,2]]).max(0): self.assertAlmostEqual(k,8+b.gap_of("hair"),delta=b.step) # The head is 8 wide to each side.
        import geometry.shape as shape
        for n in ("hat","brim"):
            q,k = (e.values[n] for e in (b,bare)); off = lambda e,f: cKDTree(shape.sample(f,b.step/4)).query(shape.sample(e,b.step)[np.hypot(shape.sample(e,b.step)[:,0],shape.sample(e,b.step)[:,2])>dict(hat=0,brim=18)[n]])[0].max(); self.assertLess(max(off(q,k),off(k,q)),b.step,n)

    def test_drawn_hair_stays_where_it_is_drawn(self):
        """The outline itself is smoothed, so the last pixel before it is left out."""
        from scipy import ndimage as nd
        import geometry.shape as shape
        b = self.hatted("hair"); v = b.values["hair"]; d = np.arange(-50,50.1,.5)
        for view,o in b.sheet.owner.items():
            with self.subTest(view=view):
                y,x = np.nonzero(nd.binary_erosion(o==3)); a = b.sheet.across(view,x+.5); p = np.zeros((len(y),len(d),3)); p[...,1] = y[:,None]+.5; p[...,dict(front=0,side=2)[view]] = a[:,None]; p[...,dict(front=2,side=0)[view]] = d; near = [shape.out(v,p+np.insert([i,j],dict(front=2,side=0)[view],0)).min(1) for i in (-.5,0,.5) for j in (-.5,0,.5)]; self.assertLessEqual(np.min(near,0).max(),0) # Somewhere within the pixel.

    def in_the_other_view(self, y, z, wide):
        """What gauge.strips tells of a part that the side view shows as one strip: its middle z and its width at the rows y."""
        return np.stack([0*y,y,60+z-wide/2,0*y+1,0*y,60+z+wide/2,0*y+1,0*y],1)

    def test_a_flat_piece_is_as_thick_as_the_other_view_shows_it(self):
        """On the chest lies a flat thing. The side widths range from 4 to 12. Their lower quartile, 6, is its thickness. Where that view does not show it, it is as thick as the gap. In front it lies outside of what is under them and the air around that."""
        import common.solid as solid
        mask = np.zeros((120,120),bool); mask[25:55,48:72] = True; y = np.arange(25.,55.)
        for strips,thick in (({"side/strips/patch":self.in_the_other_view(y,18-np.linspace(2.,6.,len(y)),np.linspace(4.,12.,len(y)))},6.),({},2.)):
            with self.subTest(side=bool(strips)):
                b = self.only("front","patch",dict(shape="attached",layer=2,limbs=[],on="torso",host="skin"),dict(body_torso=(-20,20,10,70,-12,12)),mask); b.sheet.shown["side"] = {k.split("/")[2] for k in strips}; b.tables.update({**strips,"front/round/patch":solid.swell(mask)})
                self.inferred(b); b.attached("patch"); q = self.surface_of(b,"patch"); p,n = q["p"],q["n"]; deep = lambda m: np.ptp(p[m][:,2]); inner = np.minimum(12-abs(p[:,0]),15-abs(p[:,1]-40)) # How far from its outline.
                self.assertAlmostEqual(deep(inner>10),thick,delta=1.); self.assertGreater(p[(n[:,2]>.5)&(inner>1)][:,2].min(),12+2-1.)
                edge = abs(inner-1.5)<.5; self.assertLessEqual(deep(edge),deep(inner>10))

    def test_a_cord_is_fixed_at_the_end_that_touches_its_host(self):
        """The host lies behind one end of a cord, and the side view shows the other end far in front of it. That end lies where the side view shows it, whether it is the upper or the lower one."""
        for name,rows,host,away in (("up",(15,50),(40,90),(15,18)),("down",(40,75),(10,50),(72,75))):
            with self.subTest(goes=name):
                y = np.arange(rows[0],rows[1]+1.); mask = np.zeros((120,120),bool); mask[rows[0]:rows[1]+1,56:64] = True; z = np.interp(y,*((rows,(40.,16.)) if name=="up" else (rows,(16.,40.))))
                b = self.only("front","cord",dict(shape="cord",layer=2,limbs=[],on="torso",host="skin"),dict(body_torso=(-20,20,*host,-12,12)),mask); b.sheet.shown["side"] = {"cord"}; b.tables["side/strips/cord"] = self.in_the_other_view(y,z,6)
                self.inferred(b); b.attached("cord"); p = self.surface_of(b,"cord")["p"]; q = p[(p[:,1]>=away[0])&(p[:,1]<=away[1]),2]
                self.assertAlmostEqual((q.min()+q.max())/2,z[(y>=away[0])&(y<=away[1])].mean(),delta=2*b.step)

    def test_an_ear_that_only_the_side_shows_sits_on_the_side_of_the_head(self):
        """Its thickness comes from the front view. Without that it is the usual one, two drawn lines."""
        mask = np.zeros((120,120),bool); mask[30:50,56:64] = True; b = self.only("side","ear_R",dict(shape="ear",layer=0,limbs=[],on="head"),dict(face=(-15,15,10,70,-15,15)),mask,kind="body.Body"); b.sheet.inks = {("side","ear_R"):((slice(0,120),slice(0,120)),np.zeros((120,120,3)),np.ones((120,120)))}
        side = np.full((2,120),np.nan); side[:,30:50] = [[-4.],[4.]]; b.tables.update({"side/shape/ear_R":mask,"side/span/ear_R":side}); b.ear("ear_R"); p = self.surface_of(b,"ear_R")["p"]; self.assertAlmostEqual((p[:,0].min()+p[:,0].max())/2,-15.,delta=1.5)


class Stages(unittest.TestCase):
    """Measuring, placing and building stay apart, and no shape comes from a number that somebody guessed."""
    HERE = Path(__file__).resolve().parent

    def tree(self, name):
        import ast
        return ast.parse((self.HERE/SOURCES.get(name,name)).read_text(encoding="utf8"))

    def imported(self, name):
        import ast
        out = set()
        for n in ast.walk(self.tree(name)):
            if isinstance(n,ast.Import): out |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n,ast.ImportFrom): out.add((n.module or "").split(".")[0])
        return out

    def test_stage_record(self):
        from make import run, current
        def fail(work):
            raise RuntimeError("interrupted")
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            (work/"inferred").mkdir()
            (work/"placed").mkdir()
            run(work,"inferred","abc",lambda w: (w/"inferred/items.json").write_text("[]"))
            run(work,"placed",current(work,"inferred"),lambda w: (w/"placed/items.json").write_text("[]"))
            self.assertEqual(current(work,"placed"),"abc")
            (work/"placed/items.json").write_text("[1]")
            with self.assertRaisesRegex(SystemExit,"placed changed: items.json"):
                current(work,"placed")
            with self.assertRaisesRegex(RuntimeError,"interrupted"):
                run(work,"placed",current(work,"inferred"),fail)
            self.assertFalse((work/"placed/inputs.json").exists())

    def test_every_stage_reads_only_what_the_one_before_it_wrote(self):
        """Stages hand over files, not functions: none imports a script of another one, also not inside of a function. What several of them need lies in the shared scripts.
        The measurement does not read the answers of the agent. Only the inference knows the pictures and which part every pixel shows. Neither the placement nor the generation reads them, and the placement makes no surface."""
        import ast
        stages = dict(measure="measure draft figures landmarks sam3_words tags",infer="infer agent sheet gauge joints relate",place="settle place body parts rim",build="build color",check="review"); stage = {n:k for k,q in stages.items() for n in q.split()}
        allowed = {("review","infer")} # The check reads the drawing again.
        bad = [f"{n} ({k}) imports {m} ({stage[m]})" for n,k in stage.items() for m in sorted(self.imported(n+".py")) if m in stage and stage[m]!=k and (n,m) not in allowed]
        def named(name): q = [*ast.walk(self.tree(name))]; return {n.attr for n in q if isinstance(n,ast.Attribute)}|{k for n in q if isinstance(n,ast.Constant) and isinstance(n.value,str) for k in n.value.split("/")}|self.imported(name) # A name inside of a sentence does not count.
        pixels = {"owner","image","regions.npz","pieces.npz","PIL"}
        for k,closed in dict(measure={"parts.json","relations.json"},place=pixels,build=pixels).items(): bad += [f"{n} ({k}) reads {q}" for n in stages[k].split() for q in sorted(named(n+".py")&closed)]
        self.assertEqual(bad,[])

    def test_inference_reports_missing_and_conflicting_relations_together(self):
        import infer.pipeline as infer
        note = dict(undecided=[("cape","sash")],contradicting=[("belt","coat")],unfixed=[])
        with self.assertRaises(SystemExit) as got: infer.check_answers([],note,[])
        self.assertIn("cape and sash is in front",str(got.exception))
        self.assertIn("belt in front of coat contradicts",str(got.exception))

    def test_two_answers_do_not_hide_a_missing_answer(self):
        import infer.pipeline as infer
        asked = []
        parts,seen,points = Describe().figure("coat")
        said = dict(stocking=dict(in_front_of=["pin"],next_to=["pin"],reason="x"))
        _,note = relate.describe(parts,seen,points,said,report=asked.append)
        with self.assertRaises(SystemExit) as got: infer.check_answers(asked,note,[])
        self.assertIn("two things about stocking and pin",str(got.exception))
        self.assertIn("coat and sleeve is in front",str(got.exception))

    def test_inference_checks_its_own_output(self):
        self.assertIn("schema.inferred(",(self.HERE/SOURCES["infer.py"]).read_text(encoding="utf8"))
        self.assertNotIn("schema.inferred(",(self.HERE/SOURCES["settle.py"]).read_text(encoding="utf8"))

    def test_nothing_moves_or_removes_placed_splats(self):
        import ast
        names = {n.name for n in ast.walk(self.tree("build.py")) if isinstance(n,ast.FunctionDef)}
        self.assertFalse(names&{"in_front","across_front","part_open","unseen"})

    def written(self, read, data, field):
        """An agent names parts and relations. A number, also one inside a text, is refused with the name of its field."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"agent.json"; path.write_text(json.dumps(data),encoding="utf8")
            if field is None: return read(path)
            with self.assertRaisesRegex(ValueError,field): read(path)

    def test_parts_hold_no_numbers(self):
        import infer.agent as agent
        good = dict(id="sash",name="sash",shape="strand",regions=dict(front=["r3"],back=["r9"]),reason="long and thin, fixed at one end")
        self.written(agent.read_parts,dict(parts=[good]),None)
        for key,value in (("width",12),("center",[3,4]),("ratio",.4)):
            self.written(agent.read_parts,dict(parts=[{**good,key:value}]),key)
        self.written(agent.read_parts,dict(parts=[{**good,"covers":["dress"]}]),"covers") # Placement is decided later.

    def test_a_far_limb_is_named_by_its_regions(self):
        """The far arm or leg in the side view is one of the regions of its part, and only a part with a right and a left has one."""
        import infer.agent as agent
        good = dict(id="sleeve",name="sleeve",shape="tube",regions=dict(front=["r3"],side=["r11","r24"]),far=dict(side=["r24"]),reason="around both arms")
        self.written(agent.read_parts,dict(parts=[good]),None); self.written(agent.read_parts,dict(parts=[{**good,"far":dict(side=["r11","r24"])}]),None)
        for wrong in (dict(far=dict(side=["r3"])),dict(far=dict(front=["r3"])),dict(far=dict(side="r24")),dict(far=dict(side=[24])),dict(far=["r24"]),dict(shape="wrap")): self.written(agent.read_parts,dict(parts=[{**good,**wrong}]),"sleeve: far")

    def test_relations_hold_no_numbers(self):
        import infer.agent as agent
        good = dict(attached_to="belt",unit="belt",in_front_of=["dress"],reason="its knot lies on the belt")
        self.written(agent.read_relations,dict(sash=good),None)
        for side in ("R","L"): self.written(agent.read_relations,dict(sash=dict(good,host_side=side)),None)
        for side in ("right","",1): self.written(agent.read_relations,dict(sash=dict(good,host_side=side)),"host_side")
        self.written(agent.read_relations,dict(sash={**good,"depth":3}),"depth")
        self.written(agent.read_relations,dict(sash={**good,"covers":["dress"]}),"covers") # That is what in_front_of says.
        self.written(agent.read_relations,dict(sash={**good,"attached_to":7}),"attached_to")

    def test_every_drawn_pixel_gets_a_region(self):
        """A thing the models did not name is a region of its own, and does not melt into its neighbour."""
        import measure.draft as draft
        solid = np.zeros((60,40),bool); solid[5:55,5:35] = True
        coat,knot = np.zeros_like(solid),np.zeros_like(solid); coat[5:40,5:35] = True; knot[20:26,15:25] = True
        rows = [dict(word="coat",score=.9),dict(word="robe",score=.8),dict(word="knot",score=.7),dict(word="hat",score=.3)]
        owner,got = draft.regions(rows,np.array([coat,coat,knot,solid]),solid,2)
        self.assertTrue((owner[solid]>0).all() and (owner[~solid]==0).all())
        self.assertEqual([sorted(q["words"]) for q in got],[["coat","robe"],["knot"],[]])
        self.assertEqual(len({owner[10,10],owner[22,20],owner[50,20]}),3)

    def test_a_vague_answer_makes_no_region(self):
        """An answer that changes with the model's limit is no thing. Two pieces of one answer can be named apart."""
        import measure.draft as draft
        solid = np.zeros((80,60),bool); solid[5:75,5:55] = True; ends = np.zeros_like(solid); ends[5:25,5:55] = ends[55:75,5:55] = True; band = np.zeros_like(solid); band[25:55,5:55] = True
        dots = solid&(np.indices(solid.shape).sum(0)%3==0)
        owner,got = draft.regions([dict(word="standing",score=.99,stable=.0),dict(word="coat",score=.9,stable=.95),dict(word="belt",score=.8,stable=.9)],np.array([dots,ends,band]),solid,2)
        self.assertEqual(sorted(sorted(q["words"]) for q in got),[["belt"],["coat"],["coat"]]); self.assertEqual(len({owner[15,30],owner[40,30],owner[65,30]}),3)

    def test_the_corner_of_a_trim_belongs_to_the_cloth(self):
        """A bright corner that no part got goes to the part beside it. The dark line around the figure stays outside."""
        import common.assign as assign
        o = np.zeros((40,40),int); o[10:30,10:30] = 1; a = np.full((40,40,3),255.); a[9:31,9:31] = 20; a[10:30,10:30] = (40,100,120); o[24:30,10:16] = 0; a[24:30,10:16] = (230,190,110)
        solid_ = np.zeros((40,40),bool); solid_[10:30,10:30] = True; got = assign.owners(a,o,solid_,1,3.)[0]; self.assertTrue((got[25:29,11:15]==1).all()); self.assertFalse(got[:10].any() or got[:,:10].any() or got[30:].any() or got[:,30:].any())

    def test_skin_between_strands_is_not_hair(self):
        """Skin and paper that show between strands go to the face and the paper. A shine and a dark line stay hair."""
        import common.assign as assign
        o = np.zeros((60,60),int); o[5:40,10:50] = 1; o[40:55,10:50] = 2; a = np.full((60,60,3),255.); a[o==1] = (190,100,75); a[o==2] = (250,225,200)
        a[25:40,20:23] = (250,225,200); a[5:15,40:43] = 255; a[10:14,15:25] = (236,168,132); a[5:40,30] = (60,35,35); o[30:36,50:54] = 3; a[30:36,50:54] = (190,100,75); o[36:55,50:58] = 3; a[36:55,50:58] = (60,50,90); a[20:22,34:36] = (250,225,200); got = assign.owners(a,o,a.sum(-1)<765,3,3.)[0]
        self.assertTrue((got[25:40,20:23]==2).all()); self.assertTrue((got[5:15,40:43]==0).all()); self.assertTrue((got[10:14,15:25]==1).all()); self.assertTrue((got[5:40,30]==1).all()); self.assertTrue((got[20:22,34:36]==1).all()); self.assertTrue((got[30:36,50:54]==1).all()); self.assertTrue((got[36:55,51:58]==3).all())

    def one_figure(self, view, image, regions, parts):
        """What infer.py makes of one figure of a sheet. regions: its regions, numbered from 1 on. parts: as in parts.json."""
        import measure.draft as draft
        import infer.pipeline as infer
        import measure.pipeline as measure
        h,w = regions.shape; ids = [f"r{i}" for i in range(1,regions.max()+1)]; cell = draft.cell_of((w,h)); paint = (image<250).any(-1); solid = paint; piece,rows = draft.pieces(image,regions,solid,cell,ids)
        offsets,profiles = measure.profiles(image,measure.line_width(paint,image))
        return infer.figure_of(dict(offsets=offsets,profiles=profiles,region=regions,piece=piece,drawn=paint,solid=solid,image=image),dict(cell=cell,pieces=rows),ids,dict(crop=[0,0,w,h],box=[0,0,w,h]),view,parts,parts,{q["id"]:q["id"] for q in parts},h,h)

    def test_the_number_of_a_piece_counts_more_than_that_of_its_region(self):
        """One answer of SAM 3 covers a coat and the sash on it. The region goes to the coat, and the piece with the color of the sash to the sash."""
        r = np.zeros((120,120),int); r[20:100,20:100] = 1; a = np.full((120,120,3),255,np.uint8); a[r==1] = (60,90,160); a[50:64,20:100] = (210,70,70)
        o = self.one_figure("front",a,r,[dict(id="coat",shape="wrap",regions=dict(front=["r1"])),dict(id="sash",shape="band",regions=dict(front=["r1.3"]))])["owner"] # The coat above the sash and below it is larger.
        self.assertTrue((o[52:62,22:98]==2).all()); self.assertTrue((o[22:48,22:98]==1).all()); self.assertTrue((o[66:98,22:98]==1).all())

    def test_all_regions_without_an_answer_are_named_together(self):
        """A region without a part stops everything, unless parts name all of its pieces. Pieces that are left are named one by one."""
        import infer.pipeline as infer
        pieces = dict(front=["r1.1","r2.1","r2.2","r3.1","r3.2"],side=["r1.1"]); parts = [dict(id="coat",regions=dict(front=["r1","r2.1"])),dict(id="belt",regions=dict(front=["r3.1","r3.2"]))]
        with self.assertRaises(SystemExit) as got: infer.stop(infer.unnamed(parts,dict(front=["r1","r2","r3","r4"],side=["r1"]),pieces))
        rows = str(got.exception).split("\n"); self.assertEqual([[k in q for k in ("r2 in front","r2.2","r2.1","r4 in front","r1 in side")] for q in rows],[[True,True,False,False,False],[False,False,False,True,False],[False,False,False,False,True]])
        infer.stop(infer.unnamed(parts,dict(front=["r1","r3"]),pieces))

    def test_the_far_limb_is_what_the_agent_says(self):
        """A drawn line divides a sleeve in two. The smaller piece is a far sleeve only if parts.json says so, and then that piece alone, up to the line. A shoe of which only the far one shows is far as a whole."""
        r = np.zeros((120,120),int); r[20:80,20:60] = 1; r[20:60,60:80] = 2; r[90:110,30:70] = 3; a = np.full((120,120,3),255,np.uint8); a[r>0] = (90,120,190); a[r==3] = (90,60,50); a[20:60,59:61] = (30,20,30)
        def far(**said):
            q = [dict(id=n,shape="tube",regions=dict(side=rs),**{k:dict(side=v) for k,v in (("far",said[n]),)} if n in said else {}) for n,rs in (("sleeve",["r1","r2"]),("shoe",["r3"]))]; got = self.one_figure("side",a,r,q); return got["far"],got["owner"]
        self.assertFalse(far()[0].any())
        q,_ = far(sleeve=["r2"]); self.assertTrue(q[20:60,61:80].all()); self.assertFalse(q[:,:59].any() or q[60:].any())
        q,o = far(shoe=["r3"]); np.testing.assert_array_equal(q,o==2); self.assertTrue(q[91:109,31:69].all())

    def test_paper_within_a_loop_of_hair_stays_paper(self):
        """Through a part that is parted, what lies behind it shows. In the middle of any other shape the color of the paper belongs to it, as in the white of an eye."""
        import contracts.shapes as shapes
        r = np.zeros((120,120),int); r[30:90,30:90] = 1; r[50:70,50:70] = 0; a = np.full((120,120,3),255,np.uint8); a[r==1] = (190,100,75)
        for shape in shapes.SHAPES:
            with self.subTest(shape=shape):
                o = self.one_figure("front",a,r,[dict(id="p",shape=shape,regions=dict(front=["r1"]))])["owner"]; self.assertTrue((o[50:70,50:70]==(shape not in shapes.PARTED)).all()); self.assertTrue((o[31:49,31:89]==1).all()); self.assertFalse(o[:29].any())

    def test_the_inside_of_the_far_half_is_not_the_near_half(self):
        """Between sleeve and trunk the inside of the back of a cape shows. The cape beside the neck, which ends the same columns, is no such place."""
        import place.clothing as place
        from infer.sheet import Sheet
        o = np.zeros((80,80),int); o[10:40,10:70] = 1; o[40:60,10:20] = 2; o[40:75,34:70] = 2; o[45:60,20:34] = 1; o[40:45,20:34] = 2; o[5:14,30:40] = 3; o[2:5,30:36] = 1
        b = place.Placer.__new__(place.Placer); b.line = 1.; b.sheet = Sheet({"front":np.zeros((80,80,3))},{"front":o},["cape","dress","neck"],{"front":dict(origin=40)},np.array([[0,1,1],[0,0,0],[0,0,0]],bool))
        import infer.gauge as gauge; q = gauge.other_half(b.sheet,"front","cape",1.); self.assertTrue(q[48:58,22:32].all()); self.assertFalse(q[:42].any())

    def test_the_rim_runs_through_the_drawn_lines(self):
        """Level, leaning and bent plates that front and back show, where a head hides the middle of the upper line. At every place that a view tells, the rim has the height that is drawn there. The half whose end lies higher in the side view is the upper line."""
        import place.rim as rim
        u = np.arange(-150,150)+.5; plan = (0.,150.,-10.,120.,-140.); line = 2.
        for lean,bend in ((0,0),(-35,10),(60,60),(-60,60)):
            f = lambda x,z: 100-lean*z/130+bend*(x/150)**2; deep = np.sqrt(1-(u/150)**2); near,far = f(u,-10+130*deep),f(u,-10-130*deep); up,down = np.minimum(near,far),np.maximum(near,far); front = u,np.where(abs(u)<50,np.nan,up),down; back = u,up,np.where(abs(u)<50,np.nan,down)
            got = rim.closed(plan,[front,back],(f(-150,-10),f(150,-10)),(f(0,120),f(0,-140)),line,720); half = got[:360],got[360:]; self.assertEqual(got.shape,(720,3)); self.assertLessEqual(abs(got[:,0]).max(),150.); self.assertLessEqual(half[0][:,2].min(),half[0][:,2].max()); self.assertAlmostEqual(got[:,2].max(),120.,delta=1.); self.assertAlmostEqual(got[:,2].min(),-140.,delta=1.)
            for q,want in zip(half,(near,far)): q = q[np.argsort(q[:,0])]; on = abs(q[:,0])<140; self.assertLess(abs(q[:,1]-np.interp(q[:,0],u,want))[on].max(),line,(lean,bend))

    def test_a_shape_goes_on_under_what_hides_it(self):
        """A shape with a star on its lower edge and a brim below it is one strip. The tip that hangs beside it over the paper is a second one."""
        import place.clothing as place; import infer.gauge as gauge
        from infer.sheet import Sheet
        o = np.zeros((70,90),int); o[10:40,20:50] = 1; o[10:15,50:70] = 1; o[15:30,62:70] = 1; o[25:42,30:38] = 2; o[40:50,10:60] = 3; o[42:50,30:38] = 3; names = ["hat","star","brim"]
        from place.body import Plans
        b = Plans.__new__(Plans); b.gap = 1.; b.line = 1.; b.sheet = Sheet({"front":np.zeros((70,90,3))},{"front":o},names,{"front":dict(origin=0)},np.array([[0,0,0],[1,0,1],[0,0,0]],bool))
        b.tables = {"front/strips/hat":gauge.strips(b.sheet,"front",["hat"],45)}; q = sorted(b.strips("front","hat",np.arange(10,46)),key=lambda k:-k[1]); self.assertEqual(len(q),2); a,e,l,r = q[0]; self.assertGreaterEqual(e,45); self.assertAlmostEqual(l[25],20,delta=1.5); self.assertAlmostEqual(r[25],50,delta=1.5); self.assertEqual(q[1][1],29)

    def test_a_hidden_column_tells_no_end(self):
        """Where an ornament hides a band from its upper to its lower edge, the band neither begins nor ends."""
        import infer.gauge as gauge
        from infer.sheet import Sheet
        o = np.zeros((40,40),int); o[10:20,5:35] = 1; o[5:25,15:20] = 2; s = Sheet({"front":np.zeros((40,40,3))},{"front":o},["band","star"],{"front":dict(origin=0)},np.array([[0,0],[1,0]],bool))
        q = gauge.lines(s,"front","band"); x = np.array(q["x"]); self.assertFalse(((x>15)&(x<20)).any()); self.assertTrue((np.array(q["end"])==20).all())

    def test_a_pair_has_its_pieces_on_both_sides(self):
        """Buttons on two boots are a pair, whatever their sizes. A clasp in the middle and a button on one side are none."""
        def of(*boxes):
            m = np.zeros((40,40),bool)
            for a,b in boxes: m[10:20,a:b] = True
            return relate.two_sided(m,20.)
        self.assertTrue(of((4,6),(25,38))); self.assertFalse(of((15,25))); self.assertFalse(of((4,10))); self.assertFalse(of((4,6),(15,38)))

    def test_right_and_left_go_by_the_nearer_limb(self):
        """Trousers that are one piece at the hip divide between the legs, also when both legs stand on one side of the middle of the picture."""
        pts = {k+"_"+s:[x+dx,y,1.] for s,dx in (("right",-8),("left",8)) for k,x,y in (("shoulder",20,5),("elbow",20,12),("wrist",20,18),("hip",20,20),("knee",20,40),("ankle",20,58),("ear",20,0),("eye",20,0))}
        o = np.zeros((60,60),int); o[20:30,25:56] = 1; o[30:58,28:36] = 1; o[30:58,44:52] = 1
        q,names = relate.split({"front":o},["trousers"],dict(trousers=dict(paired=True,on="leg")),{"front":joints.left_of(o.shape,pts,20.,1)},-1); self.assertEqual(names,["trousers_R","trousers_L"]); self.assertTrue((q["front"][40,28:36]==1).all()); self.assertTrue((q["front"][40,44:52]==2).all()); self.assertTrue((q["front"][25,41:56]==2).all())

    def test_an_end_is_counted_by_what_lies_beyond_it(self):
        """A small thing on the edge says nothing: what goes on behind it counts. A column that ends far from the last row does not."""
        import infer.gauge as gauge
        from infer.sheet import Sheet
        o = np.zeros((60,40),int); o[0:20,5:30] = 1; o[20:50,5:30] = 2; o[16:20,10:16] = 3; o[40:50,25:30] = 0
        s = Sheet({"front":np.zeros((60,40,3))},{"front":o},["cape","dress","pin"],{"front":dict(origin=20.)},np.zeros((3,3),bool)); q = gauge.beyond(s,3.,["pin"])
        self.assertEqual(q["front","dress","top"],(20,{"cape":25})); self.assertEqual(q["front","dress","bottom"],(49,{"":20})); self.assertEqual(q["front","cape","top"],(0,{"":25}))

    def test_the_eyes_lie_where_both_views_show_them(self):
        """Both ends of an eye and of its iris, seen from in front and from the side, are places of the face. Without a side view nothing is bent."""
        import infer.gauge as gauge
        import place.body as body
        im = np.full((20,40,3),240.); im[:,14:24] = 60; self.assertEqual(gauge.iris(im,[4,2,36,18]),[14,24])
        b = body.Body.__new__(body.Body); b.notes = {}; ys = np.arange(100); c = lambda v: np.full(100,float(v))
        front = [dict(y=50,rows=[40,60],eye=e,iris=i) for e,i in (([10,40],[18,32]),([-40,-10],[-32,-18]))]; side = [dict(y=50,rows=[40,60],eye=[30,56],iris=[45,54])]
        b.marks = dict(front=dict(span=front),side=dict(span=side)); u,w,rows = b.sockets(ys,c(0),c(50),c(60),c(0),c(2)); self.assertEqual(rows,[40,60])
        for x,z in ((10,56),(18,54),(32,45),(40,30)): self.assertAlmostEqual(60*np.sqrt(1-np.interp(x/50,u,w)**2),z,places=6)
        b.marks = dict(front=dict(span=front)); u,w,_ = b.sockets(ys,c(0),c(50),c(60),c(0),c(2)); np.testing.assert_array_equal(u,w)

    def test_a_part_ends_at_the_line_around_it(self):
        """A strip on the far side of the drawn line goes to the part that runs along there. A trim that only ends at another part of its color stays."""
        import common.assign as assign
        im = np.full((60,60,3),250.); im[5:55,5:55] = 20; im[6:30,6:54] = (40,100,110); im[31:54,6:54] = (230,210,190)
        im[14:17,6:40] = (220,170,80); im[13,6:40] = im[17,6:40] = 20; im[10:21,40:50] = (225,165,70)
        o = np.zeros((60,60),int); o[5:33,5:55] = 1; o[33:55,5:55] = 2; o[10:21,40:50] = 3; q = assign.owners(im,o,im[...,0]<250,3,3.)[0]
        self.assertTrue((q[31:33,8:52]==2).all()); self.assertTrue((q[14:17,8:38]==1).all()); self.assertTrue((q[6:29,8:12]==1).all())

    def test_what_shows_between_two_parts_is_what_lies_under_them(self):
        """Between the hem of a cape and a belt shows a dark strip of the dress. It is wider than a line, and the dress goes on below the belt."""
        import common.assign as assign
        im = np.full((70,60,3),250.); im[5:65,5:55] = 15; im[6:28,6:54] = (220,170,80); im[29:33,6:54] = (55,45,85); im[34:44,6:54] = (150,80,50); im[45:64,6:54] = (60,50,95)
        o = np.zeros((70,60),int); o[5:31,5:55] = 1; o[31:44,5:55] = 2; o[44:65,5:55] = 3; q = assign.owners(im,o,im[...,0]<250,3,3.)[0] # Its two halves went to its two neighbours.
        self.assertTrue((q[29:33,10:50]==3).all()); self.assertTrue((q[6:28,8:52]==1).all()); self.assertTrue((q[35:43,8:52]==2).all())

    def test_what_sits_on_the_inside_shows_in_the_opening(self):
        """A buckle on the dress shows in the open front of a cape. The cape goes on behind it as behind the dress. A brooch on the cape is no opening."""
        o = np.zeros((60,60),int); o[5:55,5:55] = 1; o[15:55,20:40] = 2; o[40:48,26:34] = 3; o[6:12,26:34] = 4
        roles = {"cape":dict(shape="wrap",layer=7),"dress":dict(shape="wrap",layer=3),"buckle":dict(shape="attached",layer=5),"brooch":dict(shape="attached",layer=8)}; names = list(roles)
        hides = np.zeros((4,4),bool); hides[0,1] = hides[0,2] = hides[2,1] = hides[3,0] = True
        sheet = SimpleNamespace(owner=dict(front=o),names=names,id={n:i+1 for i,n in enumerate(names)},hides=dict(front=hides),views=lambda:["front"],seen=lambda v,n:True)
        import infer.gauge as gauge; q = gauge.opening(sheet,"front","cape",["dress"],["buckle","brooch"],1.,False); self.assertTrue((q[42:46,28:32]>0).all()); self.assertTrue((q[7:11,28:32]<0).all())

    def test_measured_profiles_respect_ownership(self):
        import measure.pipeline as measure
        import infer.sheet as sheet
        im = np.full((40,60,3),(135,70,45),np.uint8)
        im[:,30:] = (65,45,85)
        im[:,29] = im[:,10] = (18,10,21)
        im[:,31:33] = (235,180,80)
        off,score = measure.profiles(im,2)
        o = np.ones(im.shape[:2],int)
        alien = np.zeros_like(o,bool)
        match = lambda: sheet.match_profiles(o,im,off,score,alien)
        self.assertFalse(match()[...,3].any())
        o[:,30:] = 2
        samples = match()
        self.assertTrue((samples[:,29,3]>0).all())
        np.testing.assert_array_equal(samples[:,29,:3],im[:,26])
        self.assertFalse(samples[:,10,3].any())
        self.assertFalse(samples[:,31:33,3].any())
        alien[:,26:29] = True
        self.assertFalse(match()[:,29,3].any())

    def test_smooth_shading_and_narrow_parts(self):
        import measure.pipeline as measure
        import infer.sheet as sheet
        im = np.broadcast_to(np.arange(60)[None,:,None],(40,60,3)).copy()
        o = np.ones(im.shape[:2],int)
        o[:,30:] = 2
        match = lambda: sheet.match_profiles(o,im,*measure.profiles(im,2),np.zeros_like(o,bool))
        self.assertFalse(match()[:,25:35,3].any())
        o[:,29] = 3
        im[:,29] = 0
        self.assertFalse(match()[:,29,3].any())

    def test_a_bright_trim_along_an_edge_keeps_its_color(self):
        """A cloth with a golden trim as wide as the margin that is kept clear of the drawn line. The trim is not taken for the line."""
        from infer.sheet import Sheet
        im = np.full((60,80,3),(230.,170.,150.)); o = np.ones((60,80),int); o[:,30:] = 2; im[:,30:] = (50,90,110); im[:,30:32] = 30.; im[:,32:36] = (225,170,80)
        s = Sheet(dict(front=im),dict(front=o),["neck","cape"],dict(front=dict(origin=40.)),np.zeros((2,2),bool)); box,full,_ = s.ink("front","cape",2.)
        x = 33-box[1].start; self.assertLess(abs(full[20:40,x:x+2]-(225,170,80)).max(),40.)

    def test_the_forehead_before_the_far_side_of_a_brim_is_an_edge(self):
        """From the side the far half of the brim shows before the forehead, with hair above it and the nose below it. The forehead is no hidden edge."""
        import common.solid as solid
        from infer.sheet import Sheet
        o = np.zeros((60,60),int); o[5:15,5:55] = 3; o[15:20,20:45] = 2; o[20:50,24:45] = 1; o[15:30,5:20] = 3; o[20:30,20:24] = 3; o[32:36,18:24] = 1
        h = np.zeros((3,3),bool); h[2,0] = h[2,1] = h[1,0] = True; s = Sheet(dict(side=np.zeros((60,60,3))),dict(side=o),["face","hair","brim"],dict(side=dict(origin=30.,facing=-1)),h); s.flares = ["brim"]
        self.assertTrue(np.isfinite(solid.edge(s,("side",),"face",np.arange(21,29),1)).all())

    def test_a_thin_strand_keeps_its_tip(self):
        """A slanting strand two pixels wide goes on without a gap after its edge was evened."""
        import common.solid as solid; from scipy import ndimage as nd
        y,x = np.mgrid[:60,:60]; m = (abs(x-10-y*.6)<=1.)&(y>5)&(y<50); f = solid.evened(m,3.); lab,n = nd.label(f>0,np.ones((3,3))); self.assertEqual(n,1); self.assertLess(abs(np.flatnonzero((f>0).any(1))[[0,-1]]-[6,49]).max(),3)

    def test_the_wrist_lies_on_the_drawn_hand(self):
        """The pose model puts the wrist beside the hand. It is moved across onto the hand, and not along the arm."""
        y,x = np.mgrid[:100,:100]; o = np.where((abs(x-40)<8)&(y<50),1,np.where((abs(x-40)<6)&(y<80),2,0)); at = dict(shoulder=(9,-20),elbow=(9,20),wrist=(5,52),hip=(8,60),knee=(8,120),ankle=(8,180),ear=(5,-50),eye=(3,-50)); p = {f"{k}_{s}":[w*a,float(b),.9] for k,(a,b) in at.items() for s,w in (("right",-1),("left",1))}; joints.drawn_wrists(o,["sleeve","hand"],dict(sleeve="tube",hand="hand"),p,50.)
        self.assertLess(abs(p["wrist_right"][0]+9.5),1.); self.assertLess(abs(p["wrist_right"][1]-52),1.)

    def test_an_upright_figure_gets_an_upright_skeleton(self):
        """Left and right differ by one step of the raster of the pose model: that is its error. A raised arm is not."""
        from place.skeleton import MAIN
        rows = dict(shoulder=(60,270),elbow=(94,370),wrist=(131,448),hip=(45,448),knee=(45,613),ankle=(52,793)); p = {k:[(-1 if k.endswith("_right") else 1)*rows[k.split("_")[0]][0],float(rows[k.split("_")[0]][1]),.8] for k in MAIN}
        q = {k:list(v) for k,v in p.items()}; q["shoulder_left"][1] += 7.5; q["hip_right"][0] -= 7.5; q["wrist_left"][1] = 200.; lean = joints.upright(q,7.5)
        self.assertEqual(q["shoulder_left"][1],q["shoulder_right"][1]); self.assertEqual(q["hip_left"][0],-q["hip_right"][0]); self.assertGreater(q["wrist_right"][1]-q["wrist_left"][1],200); self.assertEqual(list(lean),["wrist"])

    def test_what_the_front_shows_has_the_color_of_the_front(self):
        """A slanting surface that shows in front is painted from the front view. One that faces the side is painted from the side view."""
        import common.solid as solid
        from infer.sheet import Sheet
        o = np.ones((40,40),int); im = {v:np.full((40,40,3),q) for v,q in (("front",200.),("side",50.))}; s = Sheet(im,{v:o for v in im},["coat"],dict(front=dict(origin=20.),side=dict(origin=20.,facing=-1)),np.zeros((1,1),bool)); a = np.radians([0,55,88]); n = np.stack([np.sin(a),0*a,np.cos(a)],1)
        c = solid.paint(s,"coat",np.zeros((3,3))+[0,20,0],n,3.)[:,0]; self.assertGreater(c[1],150); self.assertLess(c[2],60)

    def test_a_slanting_edge_has_no_steps(self):
        """An outline that slants over the pixels is read as one straight line, and a tip two pixels wide is not lost."""
        from infer.sheet import Sheet
        y,x = np.mgrid[:80,:80]; o = ((y>20+x*.37)|(abs(x-60)<1.5)&(y>14)).astype(int); s = Sheet(dict(front=np.zeros((80,80,3))),dict(front=o),["coat"],dict(front=dict(origin=0.)),np.zeros((1,1),bool)); s.line = 2.
        f = s.field("front","coat"); rows = []
        for i in range(8,50): q = f[:,i]; j = int(np.flatnonzero(q>0)[0]); rows.append(j-q[j]/(q[j]-q[j-1]))
        off = np.array(rows)-np.polyval(np.polyfit(np.arange(8,50),rows,1),np.arange(8,50)); self.assertLess(abs(off).max(),.2); self.assertGreater(f[20:34,60].min(),0)

    def test_the_tip_of_a_strand_is_no_skin(self):
        """A tip that reaches into the skin goes to the hair, a gap that shows skin goes to the skin. An eye that touches the hair and a mole stay."""
        import infer.gauge as gauge
        o = np.ones((40,60),int); o[:15] = 2; a = np.where((o==2)[...,None],(190.,100.,75.),(250.,225.,200.)); keep = np.zeros(o.shape,bool)
        a[15:22,10:12] = (120,60,40); a[8:15,30:33] = (250,225,200); a[15:25,40:50] = (60,30,20); keep[17:23,42:48] = True; a[30:33,20:23] = (120,60,40)
        q = gauge.hair_and_skin(a,o,1,2,keep,2.); self.assertTrue((q[15:22,10:12]==2).all()); self.assertTrue((q[8:15,30:33]==1).all()); self.assertTrue((q[15:25,40:50]==1).all()); self.assertTrue((q[30:33,20:23]==1).all())

    def test_a_brow_is_followed_through_the_hair(self):
        """Strands from top to bottom cross the brow. It is found on its rows, although the points of the detector are off."""
        import infer.gauge as gauge
        im = np.full((60,90,3),220.); im[:,30:50] = (150,80,60)
        for x in (30,49): im[:,x-1:x+1] = 40.
        x = np.arange(15,70); y = np.round(30-6*np.sin((x-15)/55*np.pi)).astype(int)
        for d in (0,1): im[y+d,x] = 70.
        q = np.array(gauge.follow(im,np.ones((60,90),bool),[(17,32),(42,27),(67,32)],2.,6.)); self.assertLessEqual(abs(q[:,1]-.5-y[q[:,0]-15]).max(),1.5)

    def test_a_mouth_is_all_of_its_line(self):
        """Only the corners are dark enough to be found. The mouth is the way between them, and neither of the two."""
        import infer.gauge as gauge
        a,b = dict(box=[10,20,13,22],at=[11.,21.],area=5,ink=50.),dict(box=[30,20,33,22],at=[32.,21.],area=5,ink=60.)
        self.assertEqual(gauge.one_feature([a,a,None,b])["at"],[21.5,21.]); self.assertIs(gauge.one_feature([None,a,a]),a); self.assertIsNone(gauge.one_feature([None]))

    def test_a_drawn_line_is_no_part_of_the_neck(self):
        import common.assign as assign
        o = np.zeros((80,60),int); o[5:50,10:50] = 1; o[50:70,22:38] = 2; o[20:50,10] = 2; o[49,10:50] = 2; im = np.full((80,60,3),255.); im[5:50,10:50] = (190,100,75); im[50:70,22:38] = (250,225,200); im[20:50,10] = im[49,10:50] = 30
        got = assign.owners(im,o,o>0,2,3.)[0]; self.assertFalse((got[:47]==2).any()); self.assertTrue((got[52:69,24:36]==2).all()); self.assertTrue(((got>0)==(o>0)).all())

    def test_missing_joints_are_estimated(self):
        """A joint nobody found comes from the other side, or from the proportions of a body at the size of this one."""
        import place.skeleton as skeleton
        t = skeleton.template("female")["joints"]; got = {}
        for size in (300.,450.):
            y = [q[1] for q in t.values()]; full = {k:[size*t[k][0],size*(t[k][1]-min(y)),.9] for k in skeleton.MAIN}; o = np.zeros((int(size*np.ptp(y))+1,9),int); o[:] = 1
            one = {k:v for k,v in full.items() if k!="wrist_left"}; made = joints.complete(one,o,["coat"],0.,"female"); self.assertIn("wrist_left",made)
            np.testing.assert_allclose(one["wrist_left"][:2],[-full["wrist_right"][0],full["wrist_right"][1]],atol=1e-6)
            none = {k:v for k,v in full.items() if not k.startswith("knee")}; joints.complete(none,o,["coat"],0.,"female"); np.testing.assert_allclose(none["knee_left"][:2],full["knee_left"][:2],atol=size/50); got[size] = none["knee_left"][1]
        self.assertAlmostEqual(got[450.]/got[300.],1.5,1)

    def test_words_come_from_the_tags(self):
        import measure.draft as draft
        got = draft.words(dict(a={"red_scarf":.8,"smile":.1},b={"obi":.6},c={"lantern":.9}),dict(front="a",back="b"),["c"])
        self.assertTrue({"red scarf","obi","face","hand"}<=set(got["a"]) and got["a"]==got["b"]); self.assertEqual(got["c"],["lantern"])
        self.assertNotIn("smile",got["a"])

    def test_a_measurement_that_was_not_made_is_an_estimate(self):
        import place.pipeline as settle
        told = lambda q: settle.origin_of("pin",dict(host="coat",view="front",depth_measured=q))
        self.assertEqual(told(False),dict(origin="estimated",estimated=["depth"])); self.assertEqual(told(True),dict(origin="measured",estimated=[]))

    def test_round_ends_change_with_their_sections(self):
        import place.body as body
        old = dict(w=[4.,5.,6.],d=[8.,5.,3.],cap=[2.,3.]); self.assertEqual(body.round_ends(dict(w=[2.,5.,6.],d=[8.,5.,4.]),old),[1.,4.])

    def test_no_guessed_numbers(self):
        """Every number in these scripts is listed in assets/numbers.json with the reason why it is no size, ratio or angle of a shape."""
        import ast
        known = json.loads((self.HERE.parent/"assets/numbers.json").read_text(encoding="utf8")); left = []
        for name in ("draft.py","gauge.py","relate.py","parts.py","body.py","place.py","build.py","solid.py","mesh.py","make.py","form.py","joints.py","label.py","assign.py","rim.py","branch.py","review.py","sam3_words.py","measure.py","infer.py","settle.py","sheet.py","names.py"):
            tree = self.tree(name); index = {id(k) for n in ast.walk(tree) if isinstance(n,ast.Subscript) for k in ast.walk(n.slice)}
            for n in ast.walk(tree):
                if isinstance(n,ast.Constant) and type(n.value) in (int,float) and n.value not in (0,1,2) and id(n) not in index:
                    if not known.get(name,{}).get(repr(n.value)): left.append(f"{name}:{n.lineno} {n.value}")
        self.assertEqual(left,[])

    def test_every_condition_has_a_reason(self):
        """How a part is made follows from its shape and its material. A new comparison by size needs a reason in assets/conditions.json, and one that is gone leaves the list."""
        import tests.branches as branches
        q = json.loads((self.HERE.parent/"assets/conditions.json").read_text(encoding="utf8")); self.assertEqual(set(q["conditions"]),set(q["reasons"]))
        known = {(f,w,c) for d in q["conditions"].values() for f,e in d.items() for w,v in e.items() for c in v}
        found = {(f+".py",w,c) for f in "draft gauge label joints assign relate parts body place form rim branch solid mesh build make review measure infer settle sheet names".split() for w,c in branches.conditions(self.HERE/SOURCES.get(f+".py",f+".py"))}
        self.assertEqual((sorted(found-known),sorted(known-found)),([],[]))

    def test_no_list_of_garments(self):
        """The skill knows how to build a shape, not what a hat or a brooch is."""
        import infer.agent as agent
        self.assertFalse((self.HERE.parent/"assets/roles.json").exists())
        part = dict(id="p1",name="a thing nobody named before",shape="band",regions=dict(front=["r1"]),reason="it runs around the waist")
        self.written(agent.read_parts,dict(parts=[part]),None)
        self.written(agent.read_parts,dict(parts=[{**part,"shape":"brooch"}]),"shape")
        self.written(agent.read_parts,dict(parts=[{**part,"shape":"hanging"}]),"shape") # That names what a thing does, not how it is formed.



class Whole(unittest.TestCase):
    """Two known figures go through the current point-based pipeline."""
    @classmethod
    def setUpClass(cls):
        import make
        cls.tmp = tempfile.TemporaryDirectory()
        cls.work = {n:Path(cls.tmp.name)/n for n in ("a","b")}
        for name,size in (("a",(380,1,1)),("b",(330,1.25,.85))):
            w = cls.work[name]
            drawn(w,*size)
            make.infer.infer(w)
            make.place_stage(w)
            make.lay(w,w/"out",None)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def faces(self, name):
        d = self.work[name]; parts = json.loads((d/"placed/placement.json").read_text(encoding="utf8"))["parts"]
        floor = json.loads((d/"placed/placement.json").read_text(encoding="utf8"))["floor"]
        made = {}
        for file in (d/"out/units").glob("*/unit.json"):
            for n,f in json.loads(file.read_text(encoding="utf8"))["files"].items():
                with np.load(file.parent/f) as z:
                    a = z["data"]
                made[n] = dict(p=np.c_[100*a[:,0],floor-100*a[:,2],-100*a[:,1]])
        self.assertEqual(set(made),set(parts))
        return parts,made

    def test_the_table_is_that_of_the_figure(self):
        """Which part lies over which, what it is fixed to, what is a pair, and what it goes around: all as the figure was put together."""
        for name in ("a","b"):
            d = self.work[name]; t = json.loads((d/"inferred/described.json").read_text(encoding="utf8"))["table"]; true = json.loads((d/"truth/truth.json").read_text(encoding="utf8")); wrong = []
            wrong += [f"{a} is not over {b}" for a,b in true["over"] if t[a]["layer"]<=t[b]["layer"]]
            wrong += [f"{n} is fixed to {t[n].get('host') or t[n].get('with')}, not to {h}" for n,h in true["host"].items() if (t[n].get("host") or t[n].get("with"))!=h]
            self.assertEqual(json.loads((d/"inferred/described.json").read_text(encoding="utf8"))["note"]["undecided"],[]); t["head"] = t["face"]
            pairs = sorted(n for n,q in t.items() if q.get("paired")); wrong += [f"pairs {pairs}"] if pairs!=sorted(true["pairs"]) else []
            wrong += [f"{n} goes around {t[n]['limbs']}, not {c}" for n,c in true["limbs"].items() if sorted(set(t[n]["limbs"])-{"arm"} if n=="coat" else t[n]["limbs"])!=sorted(c)] # The arms leave the coat at its shoulders: an eighth of the sleeve lies in it.
            self.assertEqual(wrong,[],name)

    def test_every_value_says_where_it_comes_from(self):
        for name in ("a","b"):
            q = json.loads((self.work[name]/"placed/placement.json").read_text(encoding="utf8"))
            for n,r in q["parts"].items():
                self.assertIn(r["origin"],("measured","estimated"),n)
                if r["origin"]=="estimated": self.assertTrue(r["estimated"],n+" does not say what was estimated")

    def test_later_stages_do_not_need_the_drawing(self):
        """Without the drawing and all that was read from it the surfaces and the splats come out of placed/."""
        import shutil
        import subprocess
        import sys
        w = Path(self.tmp.name)/"blind"; shutil.copytree(self.work["a"]/"placed",w/"placed"); run = lambda c: subprocess.run([sys.executable,"-B","-c","import sys,make; from pathlib import Path; w = Path(sys.argv[1]); "+c,str(w)],capture_output=True,text=True,encoding="utf8",errors="replace")
        got = run("make.lay(w,w/'out',None)"); self.assertEqual(got.returncode,0,got.stderr[-800:])
        self.assertEqual((w/"out/full/static.ply").read_bytes(),(self.work["a"]/"out/full/static.ply").read_bytes())

    def test_a_cord_starts_at_what_it_hangs_from(self):
        """The upper end of a strand touches its host, and further down it runs outside of the coat."""
        from scipy.spatial import cKDTree
        parts,f = self.faces("b"); n = next(k for k in parts if k=="cord"); p = f[n]["p"]; top = p[p[:,1]<p[:,1].min()+5]
        self.assertLess(cKDTree(f[parts[n]["host"]]["p"]).query(top)[0].min(),4.)

    def test_no_ledge_around_the_root_of_the_neck(self):
        """From the neck to the shoulders the body gets wider at every height. It never stops doing so and starts again."""
        import place.body as body
        t = np.linspace(0,1,20).tolist(); neck = dict(a=[0.,0.,0.],b=[0.,50.,0.],t=t,w=[13.]*20,d=[12.]*20,cu=[0.]*20,cv=[0.]*20); trunk = dict(a=[0.,50.,0.],b=[0.,200.,0.],t=t,w=np.interp(np.linspace(0,150,20),[0,20,150],[22,40,36]).tolist(),d=np.interp(np.linspace(0,150,20),[0,30,150],[20,34,34]).tolist(),cu=[0.]*20,cv=[0.]*20)
        s = dict(neck=dict(own=[neck],near=[],shows=36.),torso=dict(own=[trunk],near=[])); body.root_of_neck(s); n,b = s["neck"]["own"][0],s["torso"]["own"][0]
        y = np.r_[np.arange(38.,50.),np.arange(50.,64.)]; w = np.where(y<50,np.interp(y/50,n["t"],n["w"]),np.interp((y-50)/150,b["t"],b["w"])); rise = np.diff(w); self.assertGreater(rise[2:].min(),.3*np.median(rise))

    def test_limbs_of_the_body_hang_together(self):
        """Where the surface of a limb ends, that of its neighbour goes on."""
        from scipy.spatial import cKDTree
        for name in ("a","b"):
            _,m = self.faces(name); legs = [n for n in m if n.startswith("body_") and any(k in n for k in ("hips","thigh","shin","foot"))]; self.assertEqual(len(legs),7)
            for side in "RL":
                chain = ["body_hips",*["body_"+part+"_"+side for part in ("thigh","shin","foot")]]
                for a,b in zip(chain,chain[1:]):
                    gap = cKDTree(m[a]["p"]).query(m[b]["p"],distance_upper_bound=1.5)[0]
                    self.assertTrue(np.isfinite(gap).any(),f"{name}: gap between {a} and {b}")

    def test_thighs_meet_at_the_crotch(self):
        """The flesh at the root of a thigh belongs to it. Read without that, the pelvis ends in a flat floor between two thin legs."""
        for kind,b in json.loads((Path(__file__).resolve().parent.parent/"assets/body.json").read_text(encoding="utf8"))["builds"].items():
            for s in "RL": t = b["limbs"]["thigh_"+s]; self.assertLess(abs(t["a"][0]+t["cu"][0])-t["w"][0],abs(t["a"][0])/8,kind)

    def test_sleeves_hold_their_arms(self):
        for name in ("a","b"):
            d = json.loads((self.work[name]/"placed/placement.json").read_text(encoding="utf8"))
            self.assertEqual([q for q in d["problems"] if "arm" in q and "comes out" in q],[],name)

    def test_assembly_moves_no_splat(self):
        from shared.ply_io import read_ply
        out = self.work["a"]/"out"; xyz = lambda f: (lambda t: np.stack([t[c] for c in "xyz"],1))(read_ply(f)[0])
        units = np.vstack([xyz(f) for f in (out/"units").glob("*/static.ply")]); full = xyz(out/"full/static.ply"); order = lambda q: q[np.lexsort(q.T)]
        self.assertTrue(np.array_equal(order(units),order(full)))

    def test_only_what_the_views_of_the_figure_show_is_compared(self):
        """The staff is drawn in the hand of the figure. A second one has a picture of its own, and no view of the figure tells anything about it."""
        import shutil
        from unittest import mock
        import review.pipeline as review
        w = Path(self.tmp.name)/"apart"; [shutil.copytree(self.work["a"]/k,w/k) for k in ("placed","out")]; cfg = json.loads((w/"placed/placement.json").read_text(encoding="utf8"))
        cfg["parts"]["spare"] = cfg["parts"]["staff"]; cfg["table"]["spare"] = cfg["table"]["staff"]; (w/"placed/placement.json").write_text(json.dumps(cfg),encoding="utf8")
        from contracts.schema import keep,kept
        path = w/"placed/values.npz"
        values = kept(path)
        values["spare"] = values["staff"]
        sampling = w/"placed/sampling.json"
        spacing = json.loads(sampling.read_text(encoding="utf8"))
        spacing["spare"] = spacing["staff"]
        sampling.write_text(json.dumps(spacing),encoding="utf8")
        keep(path,values)
        f = w/"out/units"/cfg["parts"]["staff"]["unit"]/"unit.json"; unit = json.loads(f.read_text(encoding="utf8")); unit["files"]["spare"] = unit["files"]["staff"]; f.write_text(json.dumps(unit),encoding="utf8"); got = {}
        def seen(sheet, parts, builder, *more): got.update(parts=set(parts),shown={n for v in sheet.views() for n in np.array(["",*builder.parts])[np.unique(review.shown(sheet,builder,v)[0])]}); return []
        with mock.patch.object(review,"compare",seen),mock.patch.object(review,"from_above"),mock.patch.object(review,"bare_head"),mock.patch.object(review,"beside") as beside: review.check(w,w/"out")
        for q in got.values(): self.assertIn("staff",q); self.assertNotIn("spare",q)
        self.assertEqual({tuple(q.args[-1]) for q in beside.call_args_list},{("spare",)})

if __name__=="__main__": unittest.main()
