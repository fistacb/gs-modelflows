import unittest
from pathlib import Path
import tempfile
import json
import numpy as np
import contextlib
import io
import flow as f

def obs(l,r,b,z,ys):
    return dict(visible=dict(front=[[y,l,r] for y in ys],side=[[y,b,z] for y in ys]),
                side_axis=[0,1],lit=dict(front="d98654"),rows=[[0,-999,999,-999,999]])

def spec(n,bone,layer):
    return dict(id=n,meaning=n,bone=bone,layer=layer,structure="continuous supported surface")

def fixture():
    cfg=dict(frame=[50,100,100],step=1.5,measurements="parts.json",
        parts=[spec("head","head","base"),spec("torso","chest","base"),
               spec("waist","pelvis","base"),spec("shirt","chest","outer")],
        wardrobe=dict(top=dict(order=1,parts=["shirt"],slots=["top"],covers=dict(shirt=["torso"]))))
    cfg["parts"][1].update(estimate=dict(guide="chest_guide",reason="fully covered chest",basis=["shirt"],color_from="head"))
    table=dict(head=obs(41,59,-9,9,range(4,25)),waist=obs(41,59,-9,9,range(67,71)),
               shirt=obs(37,63,-13,13,range(27,67)))
    guides=dict(chest_guide=obs(41,59,-9,9,range(28,61)))
    return cfg,table,guides

class Checks(unittest.TestCase):
    def test_fragment(self):
        raw=obs(7,8,-1,1,range(1,4))
        d=f.evidence({"piece":raw})["piece"]
        a=dict(spec={"id":"piece"},d=d,guide={},record={})
        f.estimate(a,{})
        self.assertEqual(a["rows"][1][:2],[7,8])
        self.assertNotIn("rows",d)
    def test_no_closed_seam(self):
        p=dict(id="coat",rows=[[y,0,15,-5,5] for y in range(1,4)],opening=True)
        a=dict(p=p,spec=dict(estimate=dict(between="opening")),rows={r[0]:r[1:] for r in p["rows"]},
               proof={y:dict(visible=[(7,8)]) for y in range(1,4)})
        with self.assertRaisesRegex(ValueError,"opening endpoint"): f.opening(a)
    def test_measured_priority(self):
        cfg,t,g=fixture()
        g["chest_guide"]=obs(30,70,-15,15,range(28,61))
        design,trace=f.layout(cfg,t,g,{}, {},Path.cwd())
        # The hidden support keeps the gap and half a pixel of reading error.
        self.assertEqual(design["parts"][1]["rows"][0][1:3],[39.,61.])
        self.assertEqual(design["parts"][3]["rows"][1],[28,37,63,-16.5,16.5])
        self.assertEqual(t["shirt"]["visible"]["side"][1],[28,-13,13])
    def test_depth_not_extrapolated(self):
        cfg,t,g=fixture()
        t["shirt"]["visible"]["side"].pop()
        with self.assertRaisesRegex(ValueError,"depth"): f.layout(cfg,t,g,{}, {},Path.cwd())
    def test_pair(self):
        cfg,t,g=fixture()
        cfg["parts"][0]["pair"]="waist"
        cfg["parts"][2]["source"]="head"
        cfg["excluded"]={"waist":"fixture"}
        with self.assertRaisesRegex(ValueError,"both sides"): f.collect(cfg,t,g)
    def test_anatomy(self):
        p=dict(id="support",rows=[[h,0,20,-10,10] for h in range(10)])
        f.anatomy(p,dict(relief_marks=["mark"]),{"mark":obs(9,12,11,13,[4,5,6])},{},{})
        self.assertAlmostEqual(f.tools.profile(p).front(f.np.array([10.]),f.np.array([5.]))[0],12)
    def test_anchor_inference(self):
        a=dict(spec=dict(id="limb",estimate=dict(anchors=["joint","cuff"])),d={},guide={},record={})
        f.estimate(a,dict(joint=obs(0,20,-10,10,[2]),cuff=obs(4,16,-6,6,[6])))
        self.assertEqual(a["rows"][4],[2,18,-8,8])
        self.assertEqual(a["proof"][4]["fixed"],[False,False])
    def test_unrelated_face_obstruction(self):
        cfg,t,g=fixture()
        t["shirt"]=obs(37,63,-13,13,range(15,55))
        with self.assertRaisesRegex(ValueError,"hide visible head"):
            f.layout(cfg,t,g,{}, {},Path.cwd())
    def test_panel_margins(self):
        work={}
        for side,z in [("front",5),("back",-5)]:
            p=dict(id=side,kind="panel",bone="root",side=side,thickness=1,
                   samples=[[x,y,z] for y in range(3) for x in (-5,-4,4,5)])
            work[side]=dict(p=p,record=dict(source="fabric"),spec={},under=[],gap=1)
        f.join_panels(work,{"unit":dict(parts=list(work))},1)
        walls=work["front"]["p"]["side_walls"]
        self.assertEqual({x for x,y,z,i in walls},{-5,5})
        import numpy as np
        np.testing.assert_allclose(sorted({z for x,y,z,i in walls}),range(-5,6),atol=16*np.finfo(float).eps)
        self.assertTrue(all(abs(i)==4 for x,y,z,i in walls))
        work["inner"]=dict(p=dict(id="inner",rows=[[y,-6,6,-3,3] for y in range(3)]))
        work["front"]["under"]=["inner"]
        with self.assertRaisesRegex(ValueError,"cross support"):
            f.join_panels(work,{"unit":dict(parts=["front","back"])},1)

    def test_inside_and_visibility(self):
        import numpy as np
        p=dict(id="base",layer="base",rows=[[h,-2,2,-3,3] for h in range(3)],
               paint=dict(observed_runs=dict(front=[[1,0,1]])))
        xyz=np.array([[0.,0.,0.],[0.,-5.,0.],[1.,0.,0.],[0.,0.,2.]])
        frame=[0,1,2]
        self.assertEqual(f.wardrobe.inside_profile(xyz,p,frame).tolist(),[True,False,False,False])
        bare=f.wardrobe.drawn_bare(dict(parts=[p]),dict(frame=frame,parts=dict(base=dict(start=0,stop=4))))
        normal=np.array([[0,-1,0],[0,1,0],[0,-1,0],[0,-1,0]])
        self.assertEqual(bare(xyz,normal).tolist(),[True,False,False,False])

    def test_build(self):
        cfg,t,g=fixture()
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp)
            marks=root/"marks.json"
            marks.write_text(json.dumps(dict(frame=cfg["frame"])))
            for file,data in [("parts.json",t),("guides.json",g)]:
                f.save(root/file,data)
                f.tools.record(root/file,marks,marks)
            cfg["legacy_strokes"]=True
            cfg["guides"]="guides.json"
            f.save(root/"intent.json",cfg)
            f.plan(root/"intent.json",root/"runs",None)
            folder=root/"runs/v1"
            from unittest.mock import patch
            with patch.object(f.sys,"argv",["flow","build",str(folder)]):
                f.main()
            self.assertTrue((folder/"full/preview.png").is_file())
            with patch.object(f.sys,"argv",["flow","dress",str(folder),str(root/"look"),"top"]):
                f.main()
            self.assertTrue((root/"look/dressed/wardrobe.json").is_file())
            findings=root/"findings.json"
            f.save(findings,{key:"fixture" for key in ("front","side","back","quarter","face","outfit","bare","collisions","cause","evidence")})
            with patch.object(f.sys,"argv",["flow","review",str(folder),str(findings)]):
                f.main()
            self.assertEqual(f.tools.read(folder/"review.json")["remaining"],2)
            f.plan(root/"intent.json",root/"runs","test review")
            self.assertTrue((root/"runs/v2/design.json").exists())
            (root/"runs/v3").mkdir()
            with self.assertRaisesRegex(ValueError,"two corrections"):
                f.plan(root/"intent.json",root/"runs","over limit")


    def test_mask_pipeline(self):
        import regions as r
        import numpy as np
        from PIL import Image
        from unittest.mock import patch
        cfg,t,g=fixture()
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp)
            sheet=root/"sheet.png"
            data=np.full((100,200,3),255,np.uint8)
            views=dict(frame=cfg["frame"],sheet=sheet.name,background="ffffff",
                front=dict(crop=[0,0,100,100]),side=dict(crop=[100,0,200,100],facing=1))
            views.pop("frame"); marks=root/"views.json"
            f.save(root/"draft.json",views)
            candidates=[]
            for v,offset in (("front",0),("side",150)):
                items=[]
                for entry in t.values():
                    mask=np.zeros((100,100),bool)
                    for y,l,h in entry["visible"][v]:
                        data[y,l+offset:h+offset]=[217,134,84]
                        mask[y,l+offset%100:h+offset%100]=True
                    items.append((mask,int(mask.sum()),{}))
                candidates.append(items)
            Image.fromarray(data).save(sheet)
            r.views(root/"draft.json",marks)
            cfg["frame"]=r.read(marks)["frame"]
            with patch.object(r,"sessions",return_value=[]),patch.object(r,"propose",side_effect=candidates):
                r.segment(marks,root/"pool",root,1)
            file=root/"pool/assignment.json"
            spec=r.read(file)
            with self.assertRaisesRegex(ValueError,"unassigned"):
                r.measure(file,root/"partial")
            spec["views"]["front"]=[dict(id="part",take=[1,1],meaning="duplicate")]
            file.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,"reused candidate"):
                r.measure(file,root/"duplicate")
            for v in spec["views"]:
                spec["views"][v]=[dict(id=n,take=[i],meaning=n) for i,n in enumerate(t,1)]
            file.write_text(json.dumps(spec))
            with patch.object(f.sys,"argv",["flow","measure",str(file),str(root/"measured")]):
                f.main()
            cfg.update(measurements="measured/parts.json",guides="guides.json")
            f.save(root/"guides.json",g)
            f.tools.record(root/"guides.json",marks,sheet)
            f.save(root/"intent.json",cfg)
            source=root/"guides.source.json"
            drawn=r.read(source)
            made=json.loads(json.dumps(drawn))
            import skeleton
            made["inputs"][str(skeleton.ASSET)]=f.tools.digest(skeleton.ASSET)
            source.write_text(json.dumps(made))
            with self.assertRaisesRegex(ValueError,"inspect mask"):
                f.plan(root/"intent.json",root/"run",None)
            review=root/"measured/inspection.json"
            decision=r.read(review)
            decision.update(accepted=True,identity="fixture",views=dict(front="matched",side="matched"))
            review.write_text(json.dumps(decision))
            source.write_text(json.dumps(drawn))
            with self.assertRaisesRegex(ValueError,"body command"): f.plan(root/"intent.json",root/"run",None)
            source.write_text(json.dumps(made))
            f.plan(root/"intent.json",root/"run",None)
            folder=root/"run/v1"
            design=r.read(folder/"design.json")
            self.assertEqual(design["parts"][-1]["paint"]["observed_runs"]["front"],t["shirt"]["visible"]["front"])
            self.assertEqual(design["parts"][-1]["rows"][0],[27,37,63,-13,13])
            with patch.object(f.sys,"argv",["flow","build",str(folder)]):
                f.main()
            with patch.object(f.sys,"argv",["flow","dress",str(folder),str(root/"look"),"top"]):
                f.main()
            self.assertTrue((root/"look/dressed/wardrobe.json").is_file())
            review.write_text("{}")
            with self.assertRaisesRegex(ValueError,"changed"):
                f.wardrobe.unit_plan(folder)

    def test_frame(self):
        """Axes come from the silhouettes, for an uneven figure too, and typed values are refused."""
        import regions as r
        from PIL import Image
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp)
            data=np.full((120,330,3),255,np.uint8)
            front=np.zeros((120,110),bool)
            front[10:110,40:70]=True; front[40:50,20:90]=True; front[12:18,70:84]=True
            data[:,:110][front]=0
            data[:,220:330][front[:,::-1]]=0
            data[10:110,150:180]=0
            Image.fromarray(data).save(root/"sheet.png")
            draft=dict(sheet="sheet.png",background="ffffff",front=dict(crop=[0,0,110,120]),
                       side=dict(crop=[110,0,220,120],facing=1),back=dict(crop=[220,0,330,120]))
            f.save(root/"draft.json",draft)
            r.views(root/"draft.json",root/"views.json")
            got=r.read(root/"views.json")
            self.assertEqual(got["frame"],[55,110,100])
            self.assertEqual([got[v]["origin"] for v in r.VIEWS],[55,165,275])
            with self.assertRaisesRegex(ValueError,"not entered"): r.views(root/"views.json",root/"again.json")
            got["side"]["origin"]+=1
            f.save(root/"typed.json",got)
            with self.assertRaisesRegex(ValueError,"differ from the drawing"): r.segment(root/"typed.json",root/"pool",root,1)

    def test_one_run(self):
        """Files of another folder, drawing or measurement never enter a plan."""
        root=Path(tempfile.gettempdir())/"run"
        img=str(root/"sheet.png")
        good=dict(image=img,inputs={img:"a",str(root/"measure/parts.json"):"m"})
        f.one_run(root,dict(body=good),"a","m")
        for bad,why in ((dict(inputs={str(root.parent/"old/parts.json"):"m"}),"outside"),
                        (dict(image=img,inputs={img:"b"}),"another drawing"),
                        (dict(inputs={str(root/"measure/parts.json"):"old"}),"another measurement")):
            with self.assertRaisesRegex(ValueError,why): f.one_run(root,dict(guides=bad),"a","m")

    def test_region_rules(self):
        """Cut, filling, short hidden edges, foreign colors and swapped sides."""
        import regions as r
        from PIL import Image
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp)
            data=np.full((100,200,3),255,np.uint8)
            for x in (0,100): data[10:90,x+20:x+80]=[200,150,120]
            data[10:50,20:50]=[40,60,160]                     # sleeve color inside the right arm
            for a,b in ((52,54),(60,62),(70,72)): data[a:b,75:80]=[90,90,90]
            Image.fromarray(data).save(root/"sheet.png")
            f.save(root/"draft.json",dict(sheet="sheet.png",background="ffffff",front=dict(crop=[0,0,100,100]),back=dict(crop=[100,0,200,100])))
            r.views(root/"draft.json",root/"views.json")
            body=np.zeros((100,100),bool); body[10:90,20:80]=True
            hole=body.copy(); hole[30:33,30:33]=False
            tag=np.zeros((100,100),bool); tag[60:62,75:80]=True
            sets=[[(m,int(m.sum()),{}) for m in q] for q in ((hole,tag),(body,))]
            with patch.object(r,"sessions",return_value=[]),patch.object(r,"propose",side_effect=sets):
                r.segment(root/"views.json",root/"pool",root,1)
            file=root/"pool/assignment.json"; spec=r.read(file)
            cut=lambda x,keep:dict(line=[[x,0],[x,100]],keep=[keep,50])
            half=lambda n,x,keep,i:dict(id=n,meaning=n,take=[i],cut=cut(x,keep))
            spec["views"]=dict(front=[dict(id="tag",meaning="tag",take=[2]),half("arm_R",50,30,1),half("arm_L",50,70,1)],
                               back=[half("arm_R",150,170,1),half("arm_L",150,130,1)])
            spec["complete"]="nearest"
            file.write_text(json.dumps(spec))
            r.measure(file,root/"good")
            got=r.read(root/"good/parts.json")
            self.assertEqual(got["arm_R"]["visible"]["front"][0],[10,20,50])
            self.assertEqual(got["arm_R"]["inferred_runs"]["front"],[[y,30,33] for y in (30,31,32)])
            self.assertIn(dict(side="right",y=[60,61],by="tag"),got["arm_L"]["hidden"]["front"])
            spec["views"]["back"]=[half("arm_R",150,130,1),half("arm_L",150,170,1)]
            file.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,"swapped"): r.measure(file,root/"swapped")

    def test_filled_edge(self):
        """Filled pixels never move the measured edge toward a neighbour, but the outline against the background stays."""
        import regions as r
        own=np.zeros((3,10),bool); own[:,2:8]=True
        inferred=np.zeros_like(own); inferred[:,[2,7]]=True
        got=r.observed(own,inferred,[dict(side="right",y=[0,1],by="other")])
        self.assertEqual([[int(np.flatnonzero(q).min()),int(np.flatnonzero(q).max())] for q in got],[[2,6],[2,6],[2,7]])

    def test_line(self):
        """A brow is followed along its curve and across a crossing strand. A dot stays a dot."""
        import regions as r
        a=np.full((60,60,3),220,np.uint8)
        curve=lambda x:int(round(30-6*np.sin(np.pi*(x-10)/40)))
        for x in range(10,51): a[curve(x),x]=60
        a[10:50,33]=120; a[50,20]=120
        got=r.stroke(a,[[10,30],[50,30]])
        self.assertTrue(all(got[curve(x),x] for x in range(10,51)))
        self.assertLess(got.sum(),3*41)
        self.assertLess(r.stroke(a,[[20.5,50.5]]).sum(),10)

    def test_solid(self):
        """A thread along an ornament's outline is not part of the belt."""
        import regions as r
        from PIL import Image
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp)
            data=np.full((60,60,3),255,np.uint8); data[10:50,10:50]=[120,70,40]
            Image.fromarray(data).save(root/"sheet.png")
            f.save(root/"draft.json",dict(sheet="sheet.png",background="ffffff",front=dict(crop=[0,0,60,60])))
            r.views(root/"draft.json",root/"views.json")
            belt=np.zeros((60,60),bool); belt[30:40,10:50]=True; belt[20:30,30]=True
            rest=np.zeros((60,60),bool); rest[10:50,10:50]=True
            with patch.object(r,"sessions",return_value=[]),patch.object(r,"propose",return_value=[(m,int(m.sum()),{}) for m in (belt,rest)]):
                r.segment(root/"views.json",root/"pool",root,1)
            file=root/"pool/assignment.json"; spec=r.read(file)
            spec["views"]=dict(front=[dict(id="belt",meaning="belt",take=[1],solid=True),dict(id="dress",meaning="dress",take=[2])])
            file.write_text(json.dumps(spec)); r.measure(file,root/"out")
            self.assertEqual(r.read(root/"out/parts.json")["belt"]["visible"]["front"][0],[30,10,50])

    def limb(self,a,b,w=6.):
        k=[0.,.5,1.]
        return dict(a=a,b=b,t=k,w=[w]*3,d=[w]*3,cu=[0.]*3,cv=[0.]*3)

    def test_limb_cloth(self):
        """A sleeve on a slanted arm keeps its seen width, holds the arm and needs no neckline or waist."""
        from shared.bones import field,rings
        arm=self.limb([50.,20.,0.],[80.,80.,0.])
        seen=[]
        for y in range(45,75):
            x=50+(y-20)/2; seen.append([y,int(x-11),int(x+11)])
        a=dict(p=dict(id="sleeve"),spec=dict(estimate=dict(around=["arm"],from_joint=True)),d=dict(visible=dict(front=seen)),pad=1.,record={})
        f.sleeve(a,dict(arm=dict(guide=dict(bones=dict(own=[arm],blend=1.)))),{},1.)
        self.assertNotIn("clip",a["p"]["bones"])
        cloth=a["p"]["bones"]["own"][0]
        q=rings(arm,1.,caps=False); s=(q-np.array(arm["a"]))@np.subtract(arm["b"],arm["a"])/4500
        self.assertTrue((field(cloth,q[(s>.01)&(s<cloth["t"][-1])])<0).all())
        self.assertLess(abs(np.interp(.7,cloth["t"],cloth["w"])-22/2*np.cos(np.arctan(.5))),1.)
        self.assertLess(cloth["w"][0],8)

    def test_turned_foot(self):
        """A boot of fixed width goes around the real points of a turned foot, not around an oval of its width."""
        foot=self.limb([50.,10.,0.],[62.,10.,50.],8.)
        work=dict(foot=dict(p=dict(id="foot",kind="bones",bones=dict(own=[foot],blend=1.))))
        ys=range(4,17)
        boot=dict(p=dict(id="boot",rows=[[y,38,74,-12,62] for y in ys]),rows={y:[38,74,-12,62] for y in ys},gap=1,pad=1,band=None,
                  under=["foot"],limits={},proof={y:dict(fixed=[True,True],depth_fixed=[False,False],visible=[]) for y in ys})
        self.assertEqual(f.surround(boot,work),{"foot"})
        host=f.tools.profile(boot["p"]); q=f.skin(work["foot"],list(ys),1.)
        for y,v in zip(ys,q):
            v=v[np.isfinite(v[:,0])]
            if not len(v): continue
            self.assertTrue((v[:,1]<=host.front(v[:,0],np.full(len(v),float(y)))+1).all(),y)
            self.assertEqual(boot["rows"][y][:2],[38,74])
            self.assertLess(boot["rows"][y][3]-boot["rows"][y][2],160)

    def test_curved_hem(self):
        """Rows below the widest one are the curve of the hem. They must not close the skirt like a bag."""
        runs=[[y,30-y,31+y] for y in range(10,26)]+[[26,10,50],[27,15,45],[28,22,38]]
        d=dict(visible=dict(front=runs))
        rows={y:[l,r,-20,20] for y,l,r in runs}
        a=dict(p=dict(id="skirt",kind="cloth",rows=[[y,*q] for y,q in rows.items()]),d=d,rows=rows,record={},proof={y:dict(visible=[tuple(q[:2])]) for y,q in rows.items()})
        f.hem(a); a["p"]["rows"]=[[y,*q] for y,q in a["rows"].items()]; f.hem_curve(a)
        self.assertEqual(max(a["rows"]),25)
        drop=dict((round(t),v) for t,v in a["p"]["hem"])
        self.assertEqual(drop[0],3); self.assertLessEqual(drop[90],1)

    def test_cloth_not_body(self):
        """A skirt whose hidden waist follows the hips is still a skirt, not a second pair of hips."""
        cfg,t,g=fixture()
        g["hips"]=dict(obs(30,70,-15,15,range(28,61)),bones=dict(own=[self.limb([50.,28.,0.],[50.,60.,0.],20.)],blend=1.))
        key=next(p for p in cfg["parts"] if p["layer"] not in ("base","face") and p.get("kind","profile")=="profile")
        key["estimate"]=dict(basis=[next(iter(t))],reason="hidden waist",guide="hips",between="continuous")
        g={k:f.evidence({k:v})[k] if "bones" in v else v for k,v in g.items()}
        design,_=f.layout(cfg,t,g,{},{},Path.cwd())
        self.assertNotIn("bones",next(p for p in design["parts"] if p["id"]==key["id"]))

    def test_surround(self):
        """Unseen edges make room for the body. Edges seen in the drawing never move."""
        ys=range(20)
        host=dict(id="leg",rows=[[y,40,60,-10,10] for y in ys])
        def cloth(seen):
            return dict(p=dict(id="hose",rows=[[y,37,63,-13,13] for y in ys]),rows={y:[37,63,-13,13] for y in ys},gap=1,pad=1,band=None,
                        under=["leg"],limits={},proof={y:dict(fixed=[seen,seen],depth_fixed=[False,False],visible=[]) for y in ys})
        host["exponent"]=4.
        work=dict(leg=dict(p=host,rows={y:[40,60,-10,10] for y in ys}))
        for seen in (False,True):
            a=cloth(seen); f.surround(a,work)
            f.tools.enclose(a["p"],host,1)
            if seen: self.assertTrue(all(q[:2]==[37,63] for q in a["rows"].values()))
        a=cloth(True)
        for y in ys: a["rows"][y][:]=[41,59,-13,13]
        a["p"]["rows"]=[[y,*q] for y,q in a["rows"].items()]
        f.surround(a,work)
        self.assertEqual(a["rows"][5][:2],[41,59])
        with self.assertRaises(f.tools.ClearanceError): f.tools.enclose(a["p"],host,1)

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

    def test_pose_axis(self):
        a=dict(spec=dict(id="limb",estimate=dict(axis_points=["top","end"])),guide=True,
               proof={h:dict(visible=[]) for h in range(9)},record={},
               rows={h:[0,4,-2,2] for h in range(9)})
        a["proof"][4]["visible"]=[[0,4]]
        points=dict(top=[4,0,1],end=[4,8,1])
        f.landmarks.refine(a,points)
        for h in (0,4,8): self.assertEqual(a["rows"][h],[0,4,-2,2])
        self.assertEqual(a["rows"][2],[2,6,-2,2])
        points["end"][2]=0
        with self.assertRaisesRegex(ValueError,"unreliable"):
            f.landmarks.refine(a,points)

    def test_jaw_lock(self):
        names=list("abcde")
        points=dict(zip(names,[[0,0,1],[1,2,1],[4,4,1],[7,2,1],[8,0,1]]))
        a=dict(spec=dict(id="chin",estimate=dict(jaw_points=names)),guide=True,record={},
            proof={y:dict(visible=[[0,7]],fixed=[True,False]) for y in range(5)},
            rows={y:[0,10,-3,2] for y in range(5)})
        f.landmarks.refine(a,points)
        self.assertEqual(a["rows"][3],[0,7,-3,2])
        self.assertEqual(a["rows"][4],[0,10,-3,2])

    def test_shared_joint(self):
        points=dict(hip=[2,0,1],knee=[5,4,1],ankle=[2,8,1])
        for keys,first in [(["hip","knee"],0),(["knee","ankle"],4)]:
            a=dict(spec=dict(id="leg",estimate=dict(axis_points=keys)),guide=True,record={},
                   rows={y:[0,4,-1,2] for y in range(first,first+5)},
                   proof={y:dict(visible=[]) for y in range(first,first+5)})
            f.landmarks.refine(a,points,shared={"knee"})
            self.assertEqual(a["rows"][4],[3,7,-1,2])
            self.assertEqual(a["rows"][8 if first else 0],[0,4,-1,2])

    def test_grip(self):
        hand=dict(p=dict(kind="hand",direction=[-1,0,0]),record={},
                  spec=dict(estimate=dict(wrist_point="wrist",forearm="fore")),
                  d=dict(visible=dict(front=[[3,2,8],[9,2,4]])))
        work=dict(fore=dict(p=dict(id="fore",kind="tube_x",x=[7,14],r=3,y=6,z=12)))
        f.landmarks.wrist(hand,work,dict(wrist=[8,7,1]))
        self.assertEqual(hand["p"]["wrist"],[8,7,12])
        self.assertEqual(hand["p"]["width"],6)
        with self.assertRaisesRegex(ValueError,"outside forearm"):
            f.landmarks.wrist(hand,work,dict(wrist=[8,12,1]))

def figure(scale=500.):
    """A clothed figure whose skeleton is known, read the way a drawing is."""
    import numpy as np
    import skeleton as k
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
        girth={"shin_"+s:dict(id="tights_"+s,layers=["tights_"+s]) for s in "RL"},
        inside=dict(torso=["dress"],hips=["dress"],**{part+s:[c+s] for s in "RL" for part,c in
            (("upper_arm_","sleeve_"),("forearm_","sleeve_"),("thigh_","tights_"),("shin_","tights_"))}))
    return cfg,table,points,j

class Skeleton(unittest.TestCase):
    def test_known_body(self):
        import numpy as np
        import skeleton as k
        cfg,table,points,truth=figure()
        rows,shapes,report,problems=k.fit(cfg,table,points)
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
    def test_waist_places_the_seat(self):
        import numpy as np
        import skeleton as k
        depth=[]
        for shift in (0,20):
            cfg,table,points,j=figure()
            y=round(j["waist"][1]); d=table["dress"]["visible"]
            band=dict(front=[[h,a+13,b-13] for h,a,b in d["front"] if y-5<=h<=y+5],side=[[h,a+13+shift,b-13+shift] for h,a,b in d["side"] if y-5<=h<=y+5])
            table["belt"]=dict(side_axis=[0,1],visible=band)
            # Only the belt may say where the seat is, so everything else hangs loose in the side view.
            for n in ("dress","tights_R","tights_L","shoe_R","shoe_L"):
                v=table[n]["visible"]; v["side"]=[[h,a-30,b+30] for h,a,b in v["side"]]
            cfg["waist"]=dict(id="belt",y=[y-5,y+5],layers=["belt"],side=dict(id="belt",y=[y-5,y+5]))
            *_,report,problems=k.fit(cfg,table,points)
            self.assertEqual(problems,[])
            depth.append(np.mean([report["joints"]["hip_"+s]["final"][2] for s in k.SIDES.values()]))
        self.assertGreater(depth[1]-depth[0],10)
    def test_feet_match(self):
        """Short boots shorten both feet, also the one the side view does not show."""
        import skeleton as k
        cfg,table,points,_=figure()
        side=table["shoe_L"]["visible"]["side"]
        toe=max(b for _,_,b in side); heel=min(a for _,a,_ in side); end=heel+.75*(toe-heel)
        table["shoe_L"]["visible"]["side"]=[[y,a,min(b,end)] for y,a,b in side]
        del table["shoe_R"]["visible"]["side"]
        *_,report,problems=k.fit(cfg,table,points)
        self.assertEqual(problems,[])
        long={n:q["length"] for n,q in report["feet"].items()}
        self.assertLess(long["foot_L"],.9)
        self.assertLess(abs(long["foot_R"]-long["foot_L"]),.1)
    def test_silhouette(self):
        """An arm the side view does not show still stays inside the figure."""
        import skeleton as k
        cfg,table,points,_=figure()
        del table["sleeve_R"]["visible"]["side"]
        front,side=k.bounds(table,["sleeve_R"])
        y=sorted(side)[len(side)//2]
        self.assertEqual(side[y][0],min(k.span_of(d,y)[0] for d in table.values() if k.span_of(d,y)))
        rows,*_,problems=k.fit(cfg,table,points)
        self.assertEqual(problems,[])
        for h,(_,_,b,f) in rows["forearm_R"].items():
            if h in side: self.assertTrue(b>=side[h][0]-4 and f<=side[h][1]+4,h)
    def test_wrong_knee(self):
        import skeleton as k
        cfg,table,points,_=figure()
        points["knee_right"][0]+=110
        *_,problems=k.fit(cfg,table,points)
        self.assertRegex(" ".join(problems),"joints disagree|leaves the clothes")
    def test_tight_clothes(self):
        import skeleton as k
        cfg,table,points,_=figure()
        for v in table["dress"]["visible"].values():
            for q in v:
                c=(q[1]+q[2])/2; q[1:]=[c-20,c+20]
        *_,problems=k.fit(cfg,table,points)
        self.assertRegex(" ".join(problems),"leaves the clothes")
    def test_missing_joint(self):
        import skeleton as k
        cfg,table,points,_=figure()
        points["hip_left"][2]=0
        with self.assertRaisesRegex(ValueError,"hip_left"): k.fit(cfg,table,points)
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

if __name__=="__main__": unittest.main()
