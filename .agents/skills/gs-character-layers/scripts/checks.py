from types import SimpleNamespace
import unittest
from pathlib import Path
import tempfile
import json
import numpy as np
import joints
import relate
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

class Gauge(unittest.TestCase):
    """Numbers come from the pixels: known shapes are drawn, and have to be read back."""
    def disc(self, x, y, a, b):
        j,i = np.indices((120,100)); return ((i+.5-x)/a)**2+((j+.5-y)/b)**2<=1

    def test_the_far_half_does_not_tell_which_part_is_in_front(self):
        """A cloak shows its inside below its hem, behind the body, and a boot the far side of its rim, behind the leg. Neither says that the cloak or the boot lies behind."""
        import gauge
        o = np.zeros((90,80),int); o[10:40,15:65] = 1; o[40:44,20:60] = 2; o[44:58,20:60] = 1; o[44:80,30:50] = 2 # A cloak over a body with arms. Its inside shows below the arms.
        said = gauge.overlaps(o,1.,round_=[1])["front"][1,2]; self.assertTrue(said is None or said>.5,said)
        o = np.zeros((90,80),int); o[45:80,20:60] = 2; o[10:50,30:50] = 1 # A leg in a boot, with the far rim on both sides of the leg.
        said = gauge.overlaps(o,1.,round_=[2])["front"][1,2]; self.assertTrue(said is None or said<.5,said)
        self.assertGreater(gauge.overlaps(o,1.)["front"][1,2],.5) # Without knowing that it goes around, the leg looks as if it lay in front.

    def test_what_hangs_before_a_leg_says_nothing_about_the_hem_above(self):
        """A cord hangs from a coat down before one leg. It looks like something that comes out of the stocking. The coat still ends in front of both."""
        import gauge
        o = np.zeros((110,100),int); o[50:110,24:44] = o[50:110,56:76] = 2; o[10:60,10:90] = 1; o[20:80,31:37] = 3
        said = gauge.overlaps(o,1.,round_=[1,2])["front"][1,2]; self.assertTrue(said is not None and said>.5,said)
        o = np.zeros((110,100),int); o[50:110,24:76] = 2; o[10:60,10:90] = 1; o[15:45,14:50] = 3 # And an arm before the coat.
        said = gauge.overlaps(o,1.,round_=[1,2])["front"][1,2]; self.assertTrue(said is not None and said>.5,said)

    def test_front_is_the_outline_that_runs_on(self):
        import gauge
        for order in ((1,2),(2,1)):
            o = np.zeros((120,100),int); shape = {1:np.s_[20:70,20:80],2:np.s_[50:110,35:65]}
            for k in order: o[shape[k]] = k
            share = gauge.front(o,1.)[1,2]
            self.assertTrue(share>.5 if order[-1]==1 else share<.5,(order,share))
            self.assertGreater(gauge.contacts(o)[1,2][0],0)

    def test_enclosed_part_is_told_apart(self):
        import gauge
        o = np.zeros((120,100),int); o[20:100,20:80] = 1; o[50:60,45:55] = 2
        self.assertEqual(gauge.around(o),[(2,1)]); self.assertIsNone(gauge.front(o,1.)[1,2])

    def test_face_outline_is_that_of_the_pixels(self):
        import gauge,solid
        face = self.disc(50,60,25,35); hair = np.zeros_like(face); hair[:70,:40] = True; hair &= self.disc(50,50,40,45)
        o = np.where(hair,2,np.where(face,1,0)); pic = np.zeros((*o.shape,3))
        sheet = solid.Sheet(dict(front=pic),dict(front=o),["face","hair"],dict(front=dict(origin=50.)),np.array([[False,False],[True,False]]))
        got = gauge.face_lines(sheet); whole = {int(y):np.flatnonzero(face[y]) for y in np.flatnonzero(face.any(1))}
        self.assertEqual(got["chin"],max(whole))
        for y,l,r in got["front"]:
            if len(whole[y])<2: continue
            self.assertEqual(r,whole[y][-1]+1-50)
            if y>=70: self.assertEqual(l,whole[y][0]-50)
        self.assertTrue(all(l is None for y,l,r in got["front"] if 40<y<69))

    def test_lines_between_strands_are_read(self):
        import gauge
        own = np.zeros((90,120),bool); own[10:80,10:110] = True; pic = np.full((90,120,3),160.); pic[10:80,43:45] = pic[10:80,76:78] = 60; pic[40:42,20:23] = 60
        k = gauge.grooves(pic,own,1.); self.assertTrue(k[20:70,43:45].any(1).all() and k[20:70,76:78].any(1).all()); self.assertFalse(k[20:70,14:38].any() or k[20:70,50:70].any())

    def test_marks_do_not_move_with_the_guess(self):
        import gauge
        face = self.disc(50,60,30,40); pic = np.full((120,100,3),(240,210,190),float); pic[55:61,35:43] = (60,30,30); pic[80:82,46:54] = (150,60,60)
        found = gauge.marks(pic,face,1.); self.assertEqual(len(found),2)
        for dx in (-3,0,4): self.assertEqual(gauge.nearest(found,(39+dx,58+dx),5)["box"],[35,55,43,61])
        self.assertIsNone(gauge.nearest(found,(70,30),5))


class Describe(unittest.TestCase):
    """The table build.py works with comes from the drawing: turn the drawing round, and the table turns round."""
    def figure(self, first):
        import gauge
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
        return parts,dict(front=gauge.overlaps(o,1.,gauge.hosts([o],[3,6]))),p

    def test_table_follows_the_drawing(self):
        import place
        parts,seen,p = self.figure("coat"); t,note = relate.describe(parts,seen,p)
        self.assertEqual({n:r["on"] for n,r in t.items()},dict(head="head",coat="torso",belt="torso",sleeve="arm",stocking="leg",pin="torso"))
        self.assertIn("torso",t["coat"]["covers"]); self.assertEqual(t["sleeve"]["covers"],["arm"]); self.assertTrue(t["sleeve"]["limb"])
        self.assertGreater(t["coat"]["layer"],t["sleeve"]["layer"]); self.assertGreater(t["pin"]["layer"],t["coat"]["layer"])
        self.assertEqual((t["pin"]["host"],t["pin"]["unit"],t["belt"]["unit"]),("coat","coat","coat"))
        parts,seen,p = self.figure("sleeve"); t,_ = relate.describe(parts,seen,p); self.assertGreater(t["sleeve"]["layer"],t["coat"]["layer"])

    def test_an_arm_that_hangs_before_a_coat_is_not_inside_of_it(self):
        """The coat gets wide below the waist, and the forearms hang in front of it. It goes around the trunk and the upper arms at most."""
        import gauge
        import place
        parts,seen,p = self.figure("coat"); o = seen["front"]["owner"].copy(); o[170:230,30:170] = 2; o[150:200,35:75] = o[150:200,125:165] = 4
        t,_ = relate.describe(parts,dict(front=gauge.overlaps(o,1.,gauge.hosts([o],[3,6]))),p)
        self.assertEqual({"forearm_R","forearm_L"}&set(t["coat"]["beside"]),{"forearm_R","forearm_L"}); self.assertIn("torso",t["coat"]["covers"])

    def test_a_hat_goes_over_the_hair(self):
        """Hair is seen before the far half of the brim, and the brim parts the crown from the hair. Neither turns the order round."""
        import gauge
        import place
        parts,seen,p = self.figure("coat"); o = seen["front"]["owner"].copy(); j,i = np.indices(o.shape); top = 5
        o[(i-100)**2/85**2+(j-32)**2/22**2<1] = 8; o[((i-100)**2+(j-40)**2<36**2)&(j>26)] = 9; o[(i-100)**2+(j-44)**2<24**2] = 1; o[top:16,80:120] = 7; o[16:20,75:125] = 10
        parts += [dict(id=n,shape=s) for n,s in (("hat","closed"),("brim","flare"),("hair","strand"),("ribbon","band"))]; flares = [8]
        host = gauge.hosts([o],[3,6,10],[3,10],flares); self.assertEqual(host[10],7) # A band has nothing to run around in a brim.
        t,_ = relate.describe(parts,dict(front=gauge.overlaps(o,1.,host)),p)
        for n in ("hat","brim"): self.assertGreater(t[n]["layer"],t["hair"]["layer"],n)
        self.assertEqual(t["ribbon"]["host"],"hat"); self.assertGreater(t["ribbon"]["layer"],t["hat"]["layer"])

    def test_a_seam_ends_the_wrap(self):
        """Where nothing tells whether a wrap or a tube is in front, they are joined. The wrap does not go around the limb in the tube."""
        import place
        parts,seen,p = self.figure("coat"); key = next(k for k in seen["front"]["front"] if set(k)=={2,4}); coat = {n:r["covers"] for n,r in relate.describe(parts,seen,{**p,"elbow_right":[70,110],"elbow_left":[130,110]})[0].items()}["coat"]
        self.assertIn("arm",coat); seen["front"]["front"][key] = .5
        t,_ = relate.describe(parts,seen,{**p,"elbow_right":[70,110],"elbow_left":[130,110]}); self.assertIn("sleeve",t["coat"]["unsure"]); self.assertNotIn("arm",t["coat"]["covers"])

    def test_the_agent_says_which_of_two_touching_parts_is_in_front(self):
        """What the agent says wins over the outlines, and the disagreement is kept. Of parts that do not touch it says nothing, and it cannot say both ways."""
        import place
        parts,seen,p = self.figure("coat"); t,note = relate.describe(parts,seen,p,dict(sleeve=dict(in_front_of=["coat"],reason="x")))
        self.assertGreater(t["sleeve"]["layer"],t["coat"]["layer"]); self.assertEqual(note["source"]["sleeve"]["in_front_of"]["coat"],"agent, against the outlines")
        same,note = relate.describe(parts,seen,p,dict(coat=dict(in_front_of=["sleeve"],reason="x"))); self.assertEqual(note["source"]["coat"]["in_front_of"]["sleeve"],"agent")
        plain,_ = relate.describe(parts,seen,p); far,note = relate.describe(parts,seen,p,dict(stocking=dict(in_front_of=["pin"],reason="x")))
        self.assertEqual(note["unused"],[("stocking","pin")]); self.assertEqual({n:q["layer"] for n,q in far.items()},{n:q["layer"] for n,q in plain.items()})
        with self.assertRaises(ValueError): relate.describe(parts,seen,p,dict(sleeve=dict(in_front_of=["coat"],reason="x"),coat=dict(in_front_of=["sleeve"],reason="x")))


class Ends(unittest.TestCase):
    """Where a surface begins and ends, all the way around."""
    def pipe(self, **more):
        import form
        ys = np.arange(0.,101.); n = 360; x = np.arange(-40.,41.); flat = (x,np.full(81,80.))
        return dict(ys=ys,cx=np.zeros(101),cz=np.zeros(101),radius=np.full((101,n),30.),half=np.full(101,30.),blur=4.,begin=dict(front=(x,np.zeros(81)),back=(x,np.zeros(81))),end=dict(front=flat,back=flat),**more)

    def test_a_narrow_place_is_not_the_end(self):
        """Wide, narrow, and wide again, like a boot with a cuff. In the outer columns paper shows between the two wide places."""
        import gauge
        import solid
        o = np.zeros((100,60),int); o[10:40,10:50] = 1; o[40:70,20:40] = 1; o[70:90,10:50] = 1
        s = solid.Sheet({"front":np.zeros((100,60,3))},{"front":o},["boot"],{"front":dict(origin=30.)},np.zeros((1,1),bool)); q = gauge.lines(s,"front","boot")
        self.assertTrue((np.array(q["end"])==90).all())

    def test_a_rounded_outline_is_not_where_the_sides_end(self):
        import form
        f = self.pipe(); x = np.arange(-40.,41.); f["end"]["front"] = f["end"]["back"] = (x,80-20.*(abs(x)>27)) # In front the outline turns away at its two sides. The part goes on to 80 all around.
        self.assertTrue((form.line_at(f,"end",np.array([[30.,60.,0.],[0.,60.,30.],[-30.,60.,0.]]))>78).all())
        slant = (x,80-x/2); f["end"]["front"] = f["end"]["back"] = slant; self.assertTrue(np.allclose(form.line_at(f,"end",np.array([[-20.,60.,20.],[20.,60.,20.]])),[90,70])) # A real slant stays.

    def test_what_is_held_between_two_parts_ends_with_the_one_it_is_wound_around(self):
        import form
        t = np.linspace(0,2*np.pi,2000,endpoint=False); host = np.concatenate([np.c_[30*np.sin(t),h*(60-20*np.cos(t)),30*np.cos(t)] for h in np.linspace(0,1,60)]) # Its lower edge is slanted.
        f = self.pipe(); f["within"] = form.extent(host,f["ys"],f["cx"],f["cz"],360); p = form.around(f)["p"]
        for z,low in ((30,40),(-30,80)): self.assertAlmostEqual(p[abs(p[:,2]-z)<.3][:,1].max(),low,delta=1.5)


class Stages(unittest.TestCase):
    """Measuring, placing and building stay apart, and no shape comes from a number that somebody guessed."""
    HERE = Path(__file__).resolve().parent

    def tree(self, name):
        import ast
        return ast.parse((self.HERE/name).read_text(encoding="utf8"))

    def imported(self, name):
        import ast
        out = set()
        for n in ast.walk(self.tree(name)):
            if isinstance(n,ast.Import): out |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n,ast.ImportFrom): out.add((n.module or "").split(".")[0])
        return out

    def test_build_reads_only_the_placement(self):
        self.assertFalse(self.imported("build.py")&{"label","gauge","relate","place","figures","regions","landmarks","flow","skeleton"})

    def test_placement_does_not_open_the_drawing(self):
        self.assertFalse(self.imported("place.py")&{"PIL","figures","label","build"})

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
        import agent
        good = dict(id="sash",name="sash",word="sash",shape="strand",regions=dict(front=["r3"],back=["r9"]),reason="long and thin, fixed at one end")
        self.written(agent.read_parts,dict(parts=[good]),None)
        for key,value in (("width",12),("center",[3,4]),("ratio",.4)):
            self.written(agent.read_parts,dict(parts=[{**good,key:value}]),key)
        self.written(agent.read_parts,dict(parts=[{**good,"covers":["dress"]}]),"covers") # Placement is decided later.

    def test_relations_hold_no_numbers(self):
        import agent
        good = dict(covers=["dress"],attached_to="belt",unit="belt",in_front_of=["dress"],reason="its knot lies on the belt")
        self.written(agent.read_relations,dict(sash=good),None)
        self.written(agent.read_relations,dict(sash={**good,"depth":3}),"depth")
        self.written(agent.read_relations,dict(sash={**good,"attached_to":7}),"attached_to")

    def test_every_drawn_pixel_gets_a_region(self):
        """A thing the models did not name is a region of its own, and does not melt into its neighbour."""
        import draft
        solid = np.zeros((60,40),bool); solid[5:55,5:35] = True
        coat,knot = np.zeros_like(solid),np.zeros_like(solid); coat[5:40,5:35] = True; knot[20:26,15:25] = True
        rows = [dict(word="coat",score=.9),dict(word="robe",score=.8),dict(word="knot",score=.7),dict(word="hat",score=.3)]
        owner,got = draft.regions(rows,np.array([coat,coat,knot,solid]),solid,2)
        self.assertTrue((owner[solid]>0).all() and (owner[~solid]==0).all())
        self.assertEqual([sorted(q["words"]) for q in got],[["coat","robe"],["knot"],[]])
        self.assertEqual(len({owner[10,10],owner[22,20],owner[50,20]}),3)

    def test_a_vague_answer_makes_no_region(self):
        """An answer that changes with the model's limit is no thing. Two pieces of one answer can be named apart."""
        import draft
        solid = np.zeros((80,60),bool); solid[5:75,5:55] = True; ends = np.zeros_like(solid); ends[5:25,5:55] = ends[55:75,5:55] = True; band = np.zeros_like(solid); band[25:55,5:55] = True
        dots = solid&(np.indices(solid.shape).sum(0)%3==0)
        owner,got = draft.regions([dict(word="standing",score=.99,stable=.0),dict(word="coat",score=.9,stable=.95),dict(word="belt",score=.8,stable=.9)],np.array([dots,ends,band]),solid,2)
        self.assertEqual(sorted(sorted(q["words"]) for q in got),[["belt"],["coat"],["coat"]]); self.assertEqual(len({owner[15,30],owner[40,30],owner[65,30]}),3)

    def test_the_corner_of_a_trim_belongs_to_the_cloth(self):
        """A bright corner that no part got goes to the part beside it. The dark line around the figure stays outside."""
        import assign
        o = np.zeros((40,40),int); o[10:30,10:30] = 1; a = np.full((40,40,3),255.); a[9:31,9:31] = 20; a[10:30,10:30] = (40,100,120); o[24:30,10:16] = 0; a[24:30,10:16] = (230,190,110)
        solid_ = np.zeros((40,40),bool); solid_[10:30,10:30] = True; got = assign.owners(a,o,solid_,1,3.)[0]; self.assertTrue((got[25:29,11:15]==1).all()); self.assertFalse(got[:10].any() or got[:,:10].any() or got[30:].any() or got[:,30:].any())

    def test_skin_between_strands_is_not_hair(self):
        """Skin and paper that show between strands go to the face and the paper. A shine and a dark line stay hair."""
        import assign
        o = np.zeros((60,60),int); o[5:40,10:50] = 1; o[40:55,10:50] = 2; a = np.full((60,60,3),255.); a[o==1] = (190,100,75); a[o==2] = (250,225,200)
        a[25:40,20:23] = (250,225,200); a[5:15,40:43] = 255; a[10:14,15:25] = (236,168,132); a[5:40,30] = (60,35,35); o[30:36,50:54] = 3; a[30:36,50:54] = (190,100,75); o[36:55,50:58] = 3; a[36:55,50:58] = (60,50,90); a[20:22,34:36] = (250,225,200); got = assign.owners(a,o,a.sum(-1)<765,3,3.)[0]
        self.assertTrue((got[25:40,20:23]==2).all()); self.assertTrue((got[5:15,40:43]==0).all()); self.assertTrue((got[10:14,15:25]==1).all()); self.assertTrue((got[5:40,30]==1).all()); self.assertTrue((got[20:22,34:36]==1).all()); self.assertTrue((got[30:36,50:54]==1).all()); self.assertTrue((got[36:55,51:58]==3).all())

    def test_an_ornament_that_juts_over_a_neighbour_lies_in_front(self):
        """A star on a hat whose tip crosses the edge of the brim is drawn over the brim. One whose tip the brim cuts off is not."""
        import gauge
        o = np.zeros((80,80),int); o[10:40,10:70] = 1; o[40:60,2:78] = 2; y,x = np.mgrid[:80,:80]; star = abs(x-40)+abs(y-34)<=14
        a = np.where(star,3,o); self.assertEqual(gauge.overlaps(a,1.,{3:1},[3])["front"].get((2,3)),0.)
        a = np.where(star&(o==1),3,o); self.assertNotIn((2,3),gauge.overlaps(a,1.,{3:1},[3])["front"])

    def test_the_inside_of_the_far_half_is_not_the_near_half(self):
        """Between sleeve and trunk the inside of the back of a cape shows. The cape beside the neck, which ends the same columns, is no such place."""
        import place
        import solid
        o = np.zeros((80,80),int); o[10:40,10:70] = 1; o[40:60,10:20] = 2; o[40:75,34:70] = 2; o[45:60,20:34] = 1; o[40:45,20:34] = 2; o[5:14,30:40] = 3; o[2:5,30:36] = 1
        b = place.Placer.__new__(place.Placer); b.line = 1.; b.sheet = solid.Sheet({"front":np.zeros((80,80,3))},{"front":o},["cape","dress","neck"],{"front":dict(origin=40)},np.array([[0,1,1],[0,0,0],[0,0,0]],bool))
        import gauge; q = gauge.other_half(b.sheet,"front","cape",1.); self.assertTrue(q[48:58,22:32].all()); self.assertFalse(q[:42].any())

    def test_a_plate_gets_the_rim_that_all_views_show(self):
        """Level, leaning and bent plates with a head in the middle: the same calculation finds each of them, whether the head hides the plate or the plate the head."""
        import rim
        h = np.linspace(-np.pi,np.pi,721)[:-1]; root = np.stack([50*np.cos(h),0*h+70,50*np.sin(h)],-1); t = np.arange(720)*np.pi/360
        for lean,bend in ((0,0),(-35,10),(60,60)):
            plan = (0.,150.,-10.,120.,-140.); root[:,1] = 70-lean*root[:,2]/130; plate = rim.Plate(plan,root,np.zeros(3),-1); f = lambda x,z: 100-lean*z/130+bend*(x/150)**2; x,z = rim.place(t,plan); c = np.linalg.lstsq(rim.waves(t),f(x,z),rcond=None)[0]; seen = {}
            for v,a,b in (("front",-149,149),("side",-139,119),("back",-149,149)):
                u = np.arange(a,b+1.); q = plate.shown(v,u,c); y = plate.rest+plate.A@c; rows = [(i,y[q[0][i]],rim.UPPER) for i in np.flatnonzero(abs(u)>52)]+[(i,y[q[1][i]],rim.LOWER) for i in np.flatnonzero(abs(u)>60)]+[(i,y[q[2][i]],k) for i in np.flatnonzero(abs(u)<=60) for k in (rim.REACH,rim.CLEAR)]; seen[v] = u,np.array(rows)
            p,g = rim.solve(seen,0.,150.,120.,-140.,root,np.zeros(3),-1); x,z = rim.place(t,p); self.assertLess(abs(rim.waves(t)@g-f(x,z)).mean(),2,(lean,bend))

    def test_a_shape_goes_on_under_what_hides_it(self):
        """A shape with a star on its lower edge and a brim below it is one strip. The tip that hangs beside it over the paper is a second one."""
        import solid,place,gauge
        o = np.zeros((70,90),int); o[10:40,20:50] = 1; o[10:15,50:70] = 1; o[15:30,62:70] = 1; o[25:42,30:38] = 2; o[40:50,10:60] = 3; o[42:50,30:38] = 3; names = ["hat","star","brim"]
        b = place.Placer.__new__(place.Placer); b.gap = 1.; b.line = 1.; b.sheet = solid.Sheet({"front":np.zeros((70,90,3))},{"front":o},names,{"front":dict(origin=0)},np.array([[0,0,0],[1,0,1],[0,0,0]],bool))
        b.tables = {"front/strips/hat":gauge.strips(b.sheet,"front",["hat"],45)}; q = sorted(b.strips("front","hat",np.arange(10,46)),key=lambda k:-k[1]); self.assertEqual(len(q),2); a,e,l,r = q[0]; self.assertGreaterEqual(e,45); self.assertAlmostEqual(l[25],20,delta=1.5); self.assertAlmostEqual(r[25],50,delta=1.5); self.assertEqual(q[1][1],29)

    def test_a_hidden_column_tells_no_end(self):
        """Where an ornament hides a band from its upper to its lower edge, the band neither begins nor ends."""
        import solid,gauge
        o = np.zeros((40,40),int); o[10:20,5:35] = 1; o[5:25,15:20] = 2; s = solid.Sheet({"front":np.zeros((40,40,3))},{"front":o},["band","star"],{"front":dict(origin=0)},np.array([[0,0],[1,0]],bool))
        q = gauge.lines(s,"front","band"); x = np.array(q["x"]); self.assertFalse(((x>15)&(x<20)).any()); self.assertTrue((np.array(q["end"])==20).all())

    def test_a_pair_has_its_pieces_on_both_sides(self):
        """Buttons on two boots are a pair, whatever their sizes. A clasp in the middle and a button on one side are none."""
        import place
        def of(*boxes):
            m = np.zeros((40,40),bool)
            for a,b in boxes: m[10:20,a:b] = True
            return relate.two_sided(m,20.)
        self.assertTrue(of((4,6),(25,38))); self.assertFalse(of((15,25))); self.assertFalse(of((4,10))); self.assertFalse(of((4,6),(15,38)))

    def test_the_placement_does_not_measure_the_joints(self):
        """Joints, sides and wrists come out of measured/."""
        src = (self.HERE/"place.py").read_text(encoding="utf8") if hasattr(self,"HERE") else open("place.py",encoding="utf8").read()
        for n in ("complete","raster","upright","drawn_wrists","origins","nearer"): self.assertNotIn(f"def {n}(",src)

    def test_the_placement_does_not_divide_the_regions(self):
        """Right and left, the heights of the near arm and what lies beyond an end are measured once, before the placement."""
        import inspect
        import make
        import place
        for n in ("split(","level_arm(","describe(","beyond("): self.assertNotIn(n.replace("split(","relate.split("),inspect.getsource(make.settle)); self.assertNotIn("."+n if n!="split(" else "= split(",inspect.getsource(place.Placer))

    def test_right_and_left_go_by_the_nearer_limb(self):
        """Trousers that are one piece at the hip divide between the legs, also when both legs stand on one side of the middle of the picture."""
        import place
        pts = {k+"_"+s:[x+dx,y,1.] for s,dx in (("right",-8),("left",8)) for k,x,y in (("shoulder",20,5),("elbow",20,12),("wrist",20,18),("hip",20,20),("knee",20,40),("ankle",20,58),("ear",20,0),("eye",20,0))}
        o = np.zeros((60,60),int); o[20:30,25:56] = 1; o[30:58,28:36] = 1; o[30:58,44:52] = 1
        q,names = relate.split({"front":o},["trousers"],dict(trousers=dict(limb=True,on="leg")),{"front":joints.left_of(o.shape,pts,20.,1)},-1); self.assertEqual(names,["trousers_R","trousers_L"]); self.assertTrue((q["front"][40,28:36]==1).all()); self.assertTrue((q["front"][40,44:52]==2).all()); self.assertTrue((q["front"][25,41:56]==2).all())

    def test_an_end_is_counted_by_what_lies_beyond_it(self):
        """A small thing on the edge says nothing: what goes on behind it counts. A column that ends far from the last row does not."""
        import gauge
        import solid
        o = np.zeros((60,40),int); o[0:20,5:30] = 1; o[20:50,5:30] = 2; o[16:20,10:16] = 3; o[40:50,25:30] = 0
        s = solid.Sheet({"front":np.zeros((60,40,3))},{"front":o},["cape","dress","pin"],{"front":dict(origin=20.)},np.zeros((3,3),bool)); q = gauge.beyond(s,3.,["pin"])
        self.assertEqual(q["front","dress","top"],(20,{"cape":25})); self.assertEqual(q["front","dress","bottom"],(49,{"":20})); self.assertEqual(q["front","cape","top"],(0,{"":25}))

    def test_the_eyes_lie_where_both_views_show_them(self):
        """Both ends of an eye and of its iris, seen from in front and from the side, are places of the face. Without a side view nothing is bent."""
        import gauge
        import place
        im = np.full((20,40,3),240.); im[:,14:24] = 60; self.assertEqual(gauge.iris(im,[4,2,36,18]),[14,24])
        b = place.Placer.__new__(place.Placer); b.notes = {}; ys = np.arange(100); c = lambda v: np.full(100,float(v))
        front = [dict(y=50,rows=[40,60],eye=e,iris=i) for e,i in (([10,40],[18,32]),([-40,-10],[-32,-18]))]; side = [dict(y=50,rows=[40,60],eye=[30,56],iris=[45,54])]
        b.marks = dict(front=dict(span=front),side=dict(span=side)); u,w,rows = b.sockets(ys,c(0),c(50),c(60),c(0),c(2)); self.assertEqual(rows,[40,60])
        for x,z in ((10,56),(18,54),(32,45),(40,30)): self.assertAlmostEqual(60*np.sqrt(1-np.interp(x/50,u,w)**2),z,places=6)
        b.marks = dict(front=dict(span=front)); self.assertIsNone(b.sockets(ys,c(0),c(50),c(60),c(0),c(2)))

    def test_a_part_ends_at_the_line_around_it(self):
        """A strip on the far side of the drawn line goes to the part that runs along there. A trim that only ends at another part of its color stays."""
        import assign
        im = np.full((60,60,3),250.); im[5:55,5:55] = 20; im[6:30,6:54] = (40,100,110); im[31:54,6:54] = (230,210,190)
        im[14:17,6:40] = (220,170,80); im[13,6:40] = im[17,6:40] = 20; im[10:21,40:50] = (225,165,70)
        o = np.zeros((60,60),int); o[5:33,5:55] = 1; o[33:55,5:55] = 2; o[10:21,40:50] = 3; q = assign.owners(im,o,im[...,0]<250,3,3.)[0]
        self.assertTrue((q[31:33,8:52]==2).all()); self.assertTrue((q[14:17,8:38]==1).all()); self.assertTrue((q[6:29,8:12]==1).all())

    def test_what_shows_between_two_parts_is_what_lies_under_them(self):
        """Between the hem of a cape and a belt shows a dark strip of the dress. It is wider than a line, and the dress goes on below the belt."""
        import assign
        im = np.full((70,60,3),250.); im[5:65,5:55] = 15; im[6:28,6:54] = (220,170,80); im[29:33,6:54] = (55,45,85); im[34:44,6:54] = (150,80,50); im[45:64,6:54] = (60,50,95)
        o = np.zeros((70,60),int); o[5:31,5:55] = 1; o[31:44,5:55] = 2; o[44:65,5:55] = 3; q = assign.owners(im,o,im[...,0]<250,3,3.)[0] # Its two halves went to its two neighbours.
        self.assertTrue((q[29:33,10:50]==3).all()); self.assertTrue((q[6:28,8:52]==1).all()); self.assertTrue((q[35:43,8:52]==2).all())

    def test_what_sits_on_the_inside_shows_in_the_opening(self):
        """A buckle on the dress shows in the open front of a cape. The cape goes on behind it as behind the dress. A brooch on the cape is no opening."""
        import place
        o = np.zeros((60,60),int); o[5:55,5:55] = 1; o[15:55,20:40] = 2; o[40:48,26:34] = 3; o[6:12,26:34] = 4
        roles = {"cape":dict(shape="wrap",layer=7),"dress":dict(shape="wrap",layer=3),"buckle":dict(shape="attached",layer=5),"brooch":dict(shape="attached",layer=8)}; names = list(roles)
        hides = np.zeros((4,4),bool); hides[0,1] = hides[0,2] = hides[2,1] = hides[3,0] = True
        b = place.Placer.__new__(place.Placer); b.line = 1.; b.sheet = SimpleNamespace(owner=dict(front=o),names=names,id={n:i+1 for i,n in enumerate(names)},hides=dict(front=hides),views=lambda:["front"],seen=lambda v,n:True)
        import gauge; b.tables = {"front/opening/cape":gauge.opening(b.sheet,"front","cape",["dress"],["buckle","brooch"],1.,False)}; b.sideways = lambda n:None; q = b.openings("cape")["front"]; self.assertTrue((q[42:46,28:32]>0).all()); self.assertTrue((q[7:11,28:32]<0).all())

    def test_what_a_cape_hides_stays_inside_of_it(self):
        """In the upper rows the cape hides all of the dress. The dress has no more room there than the cape has, less its cloth."""
        import place
        o = np.zeros((60,80),int); o[5:30,20:60] = 1; o[30:55,30:50] = 2; names = ["cape","dress"]
        sheet = SimpleNamespace(owner=dict(front=o),names=names,id=dict(cape=1,dress=2),hides=dict(front=np.array([[False,True],[False,False]])),seen=lambda v,n:True,views=lambda:["front"],place=lambda v,p:(p[:,0]+40,p[:,1]),across=lambda v,x:np.asarray(x,float)-40)
        b = place.Placer.__new__(place.Placer); b.sheet = sheet; b.sideways = lambda n:None; b.gap_of = lambda n:3.; b.tables = {"front/shape/cape":o==1,"front/shape/dress":o==2}; b.allowed = lambda v,n:o>0; b.may = lambda v,n:np.where(o>0,1.,-1.); b.layers_over = lambda n,v:np.where(o==1,3.,0.)
        ys = np.arange(5,55.); left,right,_,_ = b.free("dress",ys,0*ys,0*ys); self.assertEqual((left[5],right[5],right[45]),(17.,17.,10.))

    def test_a_bright_trim_along_an_edge_keeps_its_color(self):
        """A cloth with a golden trim as wide as the margin that is kept clear of the drawn line. The trim is not taken for the line."""
        import solid
        im = np.full((60,80,3),(230.,170.,150.)); o = np.ones((60,80),int); o[:,30:] = 2; im[:,30:] = (50,90,110); im[:,30:32] = 30.; im[:,32:36] = (225,170,80)
        s = solid.Sheet(dict(front=im),dict(front=o),["neck","cape"],dict(front=dict(origin=40.)),np.zeros((2,2),bool)); box,full,_ = s.ink("front","cape",2.)
        x = 33-box[1].start; self.assertLess(abs(full[20:40,x:x+2]-(225,170,80)).max(),40.)

    def test_the_forehead_before_the_far_side_of_a_brim_is_an_edge(self):
        """From the side the far half of the brim shows before the forehead, with hair above it and the nose below it. The forehead is no hidden edge."""
        import solid
        o = np.zeros((60,60),int); o[5:15,5:55] = 3; o[15:20,20:45] = 2; o[20:50,24:45] = 1; o[15:30,5:20] = 3; o[20:30,20:24] = 3; o[32:36,18:24] = 1
        h = np.zeros((3,3),bool); h[2,0] = h[2,1] = h[1,0] = True; s = solid.Sheet(dict(side=np.zeros((60,60,3))),dict(side=o),["face","hair","brim"],dict(side=dict(origin=30.,facing=-1)),h); s.flares = ["brim"]
        self.assertTrue(np.isfinite(solid.edge(s,("side",),"face",np.arange(21,29),1)).all())

    def test_a_thin_strand_keeps_its_tip(self):
        """A slanting strand two pixels wide goes on without a gap after its edge was evened."""
        import solid; from scipy import ndimage as nd
        y,x = np.mgrid[:60,:60]; m = (abs(x-10-y*.6)<=1.)&(y>5)&(y<50); f = solid.evened(m,3.); lab,n = nd.label(f>0,np.ones((3,3))); self.assertEqual(n,1); self.assertLess(abs(np.flatnonzero((f>0).any(1))[[0,-1]]-[6,49]).max(),3)

    def test_the_wrist_lies_on_the_drawn_hand(self):
        """The pose model puts the wrist beside the hand. It is moved across onto the hand, and not along the arm."""
        import place
        y,x = np.mgrid[:100,:100]; o = np.where((abs(x-40)<8)&(y<50),1,np.where((abs(x-40)<6)&(y<80),2,0)); at = dict(shoulder=(9,-20),elbow=(9,20),wrist=(5,52),hip=(8,60),knee=(8,120),ankle=(8,180),ear=(5,-50),eye=(3,-50)); p = {f"{k}_{s}":[w*a,float(b),.9] for k,(a,b) in at.items() for s,w in (("right",-1),("left",1))}; joints.drawn_wrists(o,["sleeve","hand"],dict(sleeve="tube",hand="hand"),p,50.)
        self.assertLess(abs(p["wrist_right"][0]+9.5),1.); self.assertLess(abs(p["wrist_right"][1]-52),1.)

    def test_an_upright_figure_gets_an_upright_skeleton(self):
        """Left and right differ by one step of the raster of the pose model: that is its error. A raised arm is not."""
        import place; from skeleton import MAIN
        rows = dict(shoulder=(60,270),elbow=(94,370),wrist=(131,448),hip=(45,448),knee=(45,613),ankle=(52,793)); p = {k:[(-1 if k.endswith("_right") else 1)*rows[k.split("_")[0]][0],float(rows[k.split("_")[0]][1]),.8] for k in MAIN}
        q = {k:list(v) for k,v in p.items()}; q["shoulder_left"][1] += 7.5; q["hip_right"][0] -= 7.5; q["wrist_left"][1] = 200.; lean = joints.upright(q,7.5)
        self.assertEqual(q["shoulder_left"][1],q["shoulder_right"][1]); self.assertEqual(q["hip_left"][0],-q["hip_right"][0]); self.assertGreater(q["wrist_right"][1]-q["wrist_left"][1],200); self.assertEqual(list(lean),["wrist"])

    def test_what_the_front_shows_has_the_color_of_the_front(self):
        """A slanting surface that shows in front is painted from the front view. One that faces the side is painted from the side view."""
        import solid
        o = np.ones((40,40),int); im = {v:np.full((40,40,3),q) for v,q in (("front",200.),("side",50.))}; s = solid.Sheet(im,{v:o for v in im},["coat"],dict(front=dict(origin=20.),side=dict(origin=20.,facing=-1)),np.zeros((1,1),bool)); a = np.radians([0,55,88]); n = np.stack([np.sin(a),0*a,np.cos(a)],1)
        c = solid.paint(s,"coat",np.zeros((3,3))+[0,20,0],n,3.)[:,0]; self.assertGreater(c[1],150); self.assertLess(c[2],60)

    def test_a_slanting_edge_has_no_steps(self):
        """An outline that slants over the pixels is read as one straight line, and a tip two pixels wide is not lost."""
        import solid
        y,x = np.mgrid[:80,:80]; o = ((y>20+x*.37)|(abs(x-60)<1.5)&(y>14)).astype(int); s = solid.Sheet(dict(front=np.zeros((80,80,3))),dict(front=o),["coat"],dict(front=dict(origin=0.)),np.zeros((1,1),bool)); s.line = 2.
        f = s.field("front","coat"); rows = []
        for i in range(8,50): q = f[:,i]; j = int(np.flatnonzero(q>0)[0]); rows.append(j-q[j]/(q[j]-q[j-1]))
        off = np.array(rows)-np.polyval(np.polyfit(np.arange(8,50),rows,1),np.arange(8,50)); self.assertLess(abs(off).max(),.2); self.assertGreater(f[20:34,60].min(),0)

    def test_the_tip_of_a_strand_is_no_skin(self):
        """A tip that reaches into the skin goes to the hair, a gap that shows skin goes to the skin. An eye that touches the hair and a mole stay."""
        import gauge
        o = np.ones((40,60),int); o[:15] = 2; a = np.where((o==2)[...,None],(190.,100.,75.),(250.,225.,200.)); keep = np.zeros(o.shape,bool)
        a[15:22,10:12] = (120,60,40); a[8:15,30:33] = (250,225,200); a[15:25,40:50] = (60,30,20); keep[17:23,42:48] = True; a[30:33,20:23] = (120,60,40)
        q = gauge.hair_and_skin(a,o,1,2,keep,2.); self.assertTrue((q[15:22,10:12]==2).all()); self.assertTrue((q[8:15,30:33]==1).all()); self.assertTrue((q[15:25,40:50]==1).all()); self.assertTrue((q[30:33,20:23]==1).all())

    def test_a_brow_is_followed_through_the_hair(self):
        """Strands from top to bottom cross the brow. It is found on its rows, although the points of the detector are off."""
        import gauge
        im = np.full((60,90,3),220.); im[:,30:50] = (150,80,60)
        for x in (30,49): im[:,x-1:x+1] = 40.
        x = np.arange(15,70); y = np.round(30-6*np.sin((x-15)/55*np.pi)).astype(int)
        for d in (0,1): im[y+d,x] = 70.
        q = np.array(gauge.follow(im,np.ones((60,90),bool),[(17,32),(42,27),(67,32)],2.,6.)); self.assertLessEqual(abs(q[:,1]-.5-y[q[:,0]-15]).max(),1.5)

    def test_a_drawn_line_beside_an_opening_is_no_gap(self):
        """The room of a cape goes on behind the sleeve. A line between the two must not cut it from front to back, a real gap does."""
        import place
        import solid
        b = place.Placer.__new__(place.Placer); b.line = 2.; m = np.ones((40,60),bool); m[10:,20:22] = False; m[10:,40:52] = False
        q = b.no_slits(solid.signed(m))>0; self.assertTrue(q[14:36,18:24].all()); self.assertFalse(q[14:36,43:49].any())

    def test_the_placement_cannot_read_the_drawing(self):
        """It gets measured tables and a container that has neither the picture nor the regions, and nothing in it works on pixels of the drawing."""
        import solid,stages,inspect,make
        v = solid.Views({"front":dict(origin=0)},["coat"],{},{"front":{"coat"}},1.,{},{}); self.assertTrue(v.seen("front","coat"))
        for k in ("owner","image","alien","drawn"): self.assertFalse(hasattr(v,k))
        self.assertEqual(stages.left(self.HERE/"place.py"),{}); self.assertEqual(stages.mixed(self.HERE/"place.py"),{}); src = inspect.getsource(make.settle); self.assertNotIn("solid.Sheet",src); self.assertNotIn('"/owner"',src)

    def test_a_mouth_is_all_of_its_line(self):
        """Only the corners are dark enough to be found. The mouth is the way between them, and neither of the two."""
        import gauge
        a,b = dict(box=[10,20,13,22],at=[11.,21.],area=5,ink=50.),dict(box=[30,20,33,22],at=[32.,21.],area=5,ink=60.)
        self.assertEqual(gauge.one_feature([a,a,None,b])["at"],[21.5,21.]); self.assertIs(gauge.one_feature([None,a,a]),a); self.assertIsNone(gauge.one_feature([None]))

    def test_a_drawn_line_is_no_part_of_the_neck(self):
        import assign
        o = np.zeros((80,60),int); o[5:50,10:50] = 1; o[50:70,22:38] = 2; o[20:50,10] = 2; o[49,10:50] = 2; im = np.full((80,60,3),255.); im[5:50,10:50] = (190,100,75); im[50:70,22:38] = (250,225,200); im[20:50,10] = im[49,10:50] = 30
        got = assign.owners(im,o,o>0,2,3.)[0]; self.assertFalse((got[:47]==2).any()); self.assertTrue((got[52:69,24:36]==2).all()); self.assertTrue(((got>0)==(o>0)).all())

    def test_missing_joints_are_estimated(self):
        """A joint nobody found comes from the other side, or from the proportions of a body at the size of this one."""
        import place
        import skeleton
        t = skeleton.template("female")["joints"]; got = {}
        for size in (300.,450.):
            y = [q[1] for q in t.values()]; full = {k:[size*t[k][0],size*(t[k][1]-min(y)),.9] for k in skeleton.MAIN}; o = np.zeros((int(size*np.ptp(y))+1,9),int); o[:] = 1
            one = {k:v for k,v in full.items() if k!="wrist_left"}; made = joints.complete(one,o,["coat"],0.,"female"); self.assertIn("wrist_left",made)
            np.testing.assert_allclose(one["wrist_left"][:2],[-full["wrist_right"][0],full["wrist_right"][1]],atol=1e-6)
            none = {k:v for k,v in full.items() if not k.startswith("knee")}; joints.complete(none,o,["coat"],0.,"female"); np.testing.assert_allclose(none["knee_left"][:2],full["knee_left"][:2],atol=size/50); got[size] = none["knee_left"][1]
        self.assertAlmostEqual(got[450.]/got[300.],1.5,1)

    def test_words_come_from_the_tags(self):
        import draft
        got = draft.words(dict(a={"red_scarf":.8,"smile":.1},b={"obi":.6},c={"lantern":.9}),dict(front="a",back="b"),["c"])
        self.assertTrue({"red scarf","obi","face","hand"}<=set(got["a"]) and got["a"]==got["b"]); self.assertEqual(got["c"],["lantern"])
        self.assertNotIn("smile",got["a"])

    def test_no_guessed_numbers(self):
        """Every number in these scripts is listed in assets/numbers.json with the reason why it is no size, ratio or angle of a shape."""
        import ast
        known = json.loads((self.HERE.parent/"assets/numbers.json").read_text(encoding="utf8")); left = []
        for name in ("draft.py","gauge.py","relate.py","place.py","build.py","solid.py","mesh.py","make.py","form.py","joints.py","label.py","assign.py","rim.py","branch.py","review.py","sam3_words.py"):
            tree = self.tree(name); index = {id(k) for n in ast.walk(tree) if isinstance(n,ast.Subscript) for k in ast.walk(n.slice)}
            for n in ast.walk(tree):
                if isinstance(n,ast.Constant) and type(n.value) in (int,float) and n.value not in (0,1,2) and id(n) not in index:
                    if not known.get(name,{}).get(repr(n.value)): left.append(f"{name}:{n.lineno} {n.value}")
        self.assertEqual(left,[])

    def test_every_condition_has_a_reason(self):
        """How a part is made follows from its shape and its material. A new comparison by size needs a reason in assets/conditions.json, and one that is gone leaves the list."""
        import branches
        q = json.loads((self.HERE.parent/"assets/conditions.json").read_text(encoding="utf8")); self.assertEqual(set(q["conditions"]),set(q["reasons"]))
        known = {(f,w,c) for d in q["conditions"].values() for f,e in d.items() for w,v in e.items() for c in v}
        found = {(f+".py",w,c) for f in "draft gauge label joints assign relate place form rim branch solid mesh build make review".split() for w,c in branches.conditions(self.HERE/(f+".py"))}
        self.assertEqual((sorted(found-known),sorted(known-found)),([],[]))

    def test_no_list_of_garments(self):
        """The skill knows how to build a shape, not what a hat or a brooch is."""
        import agent
        self.assertFalse((self.HERE.parent/"assets/roles.json").exists())
        part = dict(id="p1",name="a thing nobody named before",word="thing",shape="band",regions=dict(front=["r1"]),reason="it runs around the waist")
        self.written(agent.read_parts,dict(parts=[part]),None)
        self.written(agent.read_parts,dict(parts=[{**part,"shape":"brooch"}]),"shape")
        self.written(agent.read_parts,dict(parts=[{**part,"shape":"hanging"}]),"shape") # That names what a thing does, not how it is formed.



class Whole(unittest.TestCase):
    """A figure whose true form is known goes through every stage, and its clothes go to its own and to another body."""
    @classmethod
    def setUpClass(cls):
        import subprocess
        import sys
        cls.tmp = tempfile.TemporaryDirectory(); root = Path(cls.tmp.name); cls.work = {n:root/n for n in ("a","b","same","other")}
        def together(*jobs): # Each in a process of its own, since they do not depend on each other.
            run = [subprocess.Popen([sys.executable,"-B","-c","import sys,drawing,make; from pathlib import Path; w = lambda n: Path(sys.argv[1])/n; "+j,str(root)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,encoding="utf8",errors="replace") for j in jobs]
            for p in run:
                said = p.communicate()[1]
                if p.returncode: raise RuntimeError(said[-2000:])
        figure = lambda n,size: f"drawing.draw(w('{n}'),{size}); make.measure(w('{n}')); make.settle(w('{n}'))"
        together(figure("a","380,1,1")+"; make.build(w('a'),w('a')/'out',None)",figure("b","330,1.25,.85"))
        together(*(f"make.fit(w('a'),w('{b}'),w('{n}'),[],[])" for n,b in (("same","a"),("other","b"))))

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def faces(self, name):
        d = self.work[name]/"placed"; parts = json.loads((d/"placement.json").read_text(encoding="utf8"))["parts"]
        with np.load(d/"surfaces.npz") as z: return parts,{n:{k:z[f"{n}/{k}"] for k in ("p","n","f","rgb")} for n in parts}

    def test_every_value_says_where_it_comes_from(self):
        for name in ("a","b"):
            q = json.loads((self.work[name]/"placed/placement.json").read_text(encoding="utf8"))
            for n,r in q["parts"].items():
                self.assertIn(r["origin"],("measured","estimated"),n)
                if r["origin"]=="estimated": self.assertTrue(r["estimated"],n+" does not say what was estimated")

    def test_later_stages_do_not_need_the_drawing(self):
        """Without the drawing the placement comes out of measured/, and the splats out of placed/."""
        import shutil
        import subprocess
        import sys
        w = Path(self.tmp.name)/"blind"; shutil.copytree(self.work["a"]/"placed",w/"placed"); run = lambda c: subprocess.run([sys.executable,"-B","-c","import sys,make; from pathlib import Path; w = Path(sys.argv[1]); "+c,str(w)],capture_output=True,text=True,encoding="utf8",errors="replace")
        got = run("make.build(w,w/'out',None)"); self.assertEqual(got.returncode,0,got.stderr[-800:])
        self.assertEqual((w/"out/full/static.ply").read_bytes(),(self.work["a"]/"out/full/static.ply").read_bytes())
        shutil.rmtree(w); shutil.copytree(self.work["a"]/"measured",w/"measured"); got = run("make.settle(w)"); self.assertEqual(got.returncode,0,got.stderr[-800:])

    def test_a_cord_starts_at_what_it_hangs_from(self):
        """The upper end of a strand touches its host, and further down it runs outside of the coat."""
        from scipy.spatial import cKDTree
        parts,f = self.faces("b"); n = next(k for k in parts if k.split(".")[0]=="cord"); p = f[n]["p"]; top = p[p[:,1]<p[:,1].min()+5]
        self.assertLess(cKDTree(f[parts[n]["host"]]["p"]).query(top)[0].min(),4.)

    def test_no_ledge_around_the_root_of_the_neck(self):
        """From the neck to the shoulders the body gets wider at every height. It never stops doing so and starts again."""
        import place
        t = np.linspace(0,1,20).tolist(); neck = dict(a=[0.,0.,0.],b=[0.,50.,0.],t=t,w=[13.]*20,d=[12.]*20,cu=[0.]*20,cv=[0.]*20); trunk = dict(a=[0.,50.,0.],b=[0.,200.,0.],t=t,w=np.interp(np.linspace(0,150,20),[0,20,150],[22,40,36]).tolist(),d=np.interp(np.linspace(0,150,20),[0,30,150],[20,34,34]).tolist(),cu=[0.]*20,cv=[0.]*20)
        s = dict(neck=dict(own=[neck],near=[],shows=36.),torso=dict(own=[trunk],near=[])); place.root_of_neck(s); n,b = s["neck"]["own"][0],s["torso"]["own"][0]
        y = np.r_[np.arange(38.,50.),np.arange(50.,64.)]; w = np.where(y<50,np.interp(y/50,n["t"],n["w"]),np.interp((y-50)/150,b["t"],b["w"])); rise = np.diff(w); self.assertGreater(rise[2:].min(),.3*np.median(rise))

    def test_limbs_of_the_body_hang_together(self):
        """Where the surface of a limb ends, that of its neighbour goes on."""
        from scipy.spatial import cKDTree
        for name in ("a","b"):
            _,m = self.faces(name); legs = [n for n in m if n.startswith("body_") and any(k in n for k in ("hips","thigh","shin","foot"))]; self.assertEqual(len(legs),7)
            for n in legs:
                f = m[n]["f"]; e,k = np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),1),axis=0,return_counts=True); rim = m[n]["p"][np.unique(e[k==1])]; shut = np.zeros(len(rim),bool)
                for q in m: # An end lies on a neighbour, or is buried in it. Anything else is a hole.
                    if q.startswith("body_") and q!=n: d,i = cKDTree(m[q]["p"]).query(rim); shut |= (d<1.5)|(d<8)&(((rim-m[q]["p"][i])*m[q]["n"][i]).sum(1)<0)
                self.assertTrue(shut.all(),f"{name} {n}: {(~shut).sum()} open")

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

    def test_clothes_go_to_another_body(self):
        from scipy.spatial import cKDTree
        _,a = self.faces("a")
        for name,wearer in dict(same="a",other="b").items():
            parts,m = self.faces(name); _,own = self.faces(wearer)
            for n,q in parts.items():
                if q["unit"]=="body":
                    for k in ("p","f","rgb"): self.assertTrue(np.array_equal(m[n][k],own[n][k]),n) # The wearer stays as it is.
                elif name=="same": self.assertLess(cKDTree(a[n]["p"]).query(m[n]["p"])[0].max(),1.,n) # The same body gives the same clothes.
        ends = lambda p: (p[p[:,1].argmin()],p[p[:,1].argmax()])
        for n in ("staff","cord.1"): # A held thing keeps its form, and a long piece hangs on without a kink.
            def bend(p): u,v = ends(p); t = (p[:,1]-u[1])/(v[1]-u[1]); return np.linalg.norm(p-u-t[:,None]*(v-u),axis=1).max()/np.ptp(p[:,1])
            self.assertLess(bend(m[n]["p"]),bend(a[n]["p"])*(1.02 if n=="staff" else 1.5),n)

    def test_nothing_comes_through_on_another_body(self):
        """What lay outside of the things under it on its own body lies outside of them on the new one."""
        import mesh
        (pa,a),(pb,b) = self.faces("a"),self.faces("other"); seen = 0
        def out(parts, m, n, p):
            under = [k for k,q in parts.items() if k in parts[n]["covers"] and (q["unit"]=="body" or q["layer"]<parts[n]["layer"] and q["host"] is None and q["shape"] not in ("attached","separate"))]
            size = parts[n]["spacing"]; return mesh.Under([mesh.filled(m[k]["p"].astype(float),size) for k in under],p,size)(p)[0] # Measured as finely as its splats lie.
        for n,q in pa.items():
            if q["unit"]=="body" or q["host"] or not q["covers"] or q["shape"]=="separate": continue
            p = a[n]["p"].astype(float); was = out(pa,a,n,p); now = out(pb,b,n,b[n]["p"][:len(p)].astype(float)); seen += 1
            self.assertGreaterEqual(now[was>=0].min(),-.1,n) # A tenth of the distance between two splats.
        self.assertGreater(seen,5)

if __name__=="__main__": unittest.main()
