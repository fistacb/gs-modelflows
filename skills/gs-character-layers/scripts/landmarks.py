"""Infer front landmarks separately from observed masks. No model imports at plan time."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw
import measured_design as md

def detect(path,out,runtime,device):
    import torch
    from anime_pose.inference import PosePipeline, COCO17_NAMES
    from anime_face_detector import LandmarkDetector
    cfg=md.read(path)
    ref=cfg.get("reference",cfg)
    sheet=(path.parent/ref["sheet"]).resolve()
    crop=ref["front"]["crop"]
    l,t,r,b=crop
    im=Image.open(sheet).convert("RGB").crop(crop)
    weights=[runtime/(n+".safetensors") for n in ("anime_pose_head","character_bg_seg","hrnetv2","yolov3")]
    pose=PosePipeline(str(weights[0]),str(weights[1]),device,False)
    prediction=pose.estimate(im)
    del pose
    if device.startswith("cuda"): torch.cuda.empty_cache()
    face=LandmarkDetector(weights[2],"yolov3",weights[3],device=device)
    faces=face(np.asarray(im)[:,:,::-1].copy())
    draw=ImageDraw.Draw(im)
    points={}
    def mark(name,xy,score):
        x,y=map(float,xy)
        points[name]=[x+l,y+t,float(score)]
        if score>0:
            draw.ellipse((x-4,y-4,x+4,y+4),fill="cyan",outline="black")
            if not name.startswith("face"):
                draw.text((x,y),name,stroke_width=2,stroke_fill="black",fill="white")
    for name,xy,score in zip(COCO17_NAMES,prediction["keypoints_xy"],prediction["scores"]):
        mark(name,xy,score)
    for i,result in enumerate(faces):
        for j,(x,y,score) in enumerate(result["keypoints"]):
            mark(f"face{i}_{j}",(x,y),score)
    out.mkdir(parents=True)
    im.save(out/"landmarks.png")
    data=dict(origin="inferred",sheet=str(sheet),sha256=md.digest(sheet),crop=crop,frame=cfg["frame"],
              weights={p.name:md.digest(p) for p in weights},points=points)
    (out/"landmarks.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    print(len(faces),"faces",sum(score>0 for score in prediction["scores"]),"joints")


def bind(cfg,root,proof,sources):
    file=(root/cfg["landmarks"]).resolve()
    data=md.read(file)
    if (not cfg.get("landmark_review","").strip() or data["origin"]!="inferred"
        or data["sha256"]!=proof["inputs"][proof["image"]] or data["frame"]!=cfg["frame"]
        or data["crop"]!=md.read(Path(proof["marks"]))["front"]["crop"]):
        raise ValueError("review landmarks against the same sheet, crop and frame")
    sources["landmarks"]=dict(inputs={str(file):md.digest(file)},weights=data["weights"])
    return data["points"]

def refine(a,points,scale=1.,shared=()):
    """Deform only the inferred guide. Keep endpoints at attachments and observed pixels fixed."""
    spec=a["spec"]
    why=spec.get("estimate",{})
    axis,jaw=why.get("axis_points"),why.get("jaw_points")
    if not axis and not jaw: return
    names=axis or jaw
    if not a["guide"] or bool(axis)==bool(jaw) or len(names)!=(2 if axis else 5) or len(set(names))!=len(names):
        raise ValueError("choose a guide and distinct ordered landmarks")
    if not all(k in points for k in names):
        raise ValueError("missing landmark; review detector output")
    values=np.asarray([points[k] for k in names],float)
    if not np.isfinite(values).all() or np.any(values[:,2]<=0):
        raise ValueError("unreliable landmarks")
    x,y,_=values.T
    rows=a["rows"]
    lo,hi=min(rows),max(rows)
    if axis and (y[0]>=y[1] or min(hi,y[1])<=max(lo,y[0])):
        raise ValueError("use descending limb anchors overlapping guide")
    if jaw and (not np.all(np.diff(x)>0) or not y[0]<y[1]<y[2]>y[3]>y[4]):
        raise ValueError("invalid jaw order")
    if axis:
        # Fixed measured intervals split the deformable guide into independent spans.
        joint0,joint1=[n in shared for n in names]
        low=lo if joint0 else max(lo,y[0])
        high=hi if joint1 else min(hi,y[1])
        pins=np.unique([low,high,*[h for h in rows if a["proof"][h]["visible"]]])
    count=0
    for h,row in rows.items():
        e=a["proof"][h]
        l,r=row[:2]
        if axis:
            if e["visible"] or h<low or h>high: continue
            center=np.interp(h,y,x)
            # Pin observed rows and unshared attachments.
            j=min(len(pins)-1,max(1,np.searchsorted(pins,h)))
            start,end=pins[j-1],pins[j]
            if start==end: continue
            u=(h-start)/(end-start)
            # Adjacent segments share a movable joint, not two fixed endpoints.
            a0=joint0 and start==lo and not a["proof"][lo]["visible"]
            a1=joint1 and end==hi and not a["proof"][hi]["visible"]
            w=1 if a0 and a1 else (1-u*u if a0 else u*(2-u) if a1 else 4*u*(1-u))
            shift=scale*w*(center-(l+r)/2)
            row[:2]=[float(l+shift),float(r+shift)]
        else:
            for i,order in enumerate(([0,1,2],[4,3,2])):
                if e["fixed"][i] or not y[order[0]]<=h<y[2]: continue
                target=float(np.interp(h,y[order],x[order]))
                if e["visible"]:
                    target=(min if i==0 else max)(target,(min if i==0 else max)(run[i] for run in e["visible"]))
                row[i]=target
            if row[0]>=row[1]: raise ValueError("jaw crosses guide")
        if row[:2]!=[l,r]:
            e["landmark_proposal"]=row[:2].copy()
            count+=1
    if not count: raise ValueError(spec["id"]+": no inferred rows for landmarks")
    a["record"]["landmarks"]=dict(origin="inferred",points=names,rows=count,scale=scale)

def wrist(a,work,points):
    p=a["p"]
    opts=a["spec"].get("estimate",{})
    if "wrist_point" not in opts: return
    key=opts["wrist_point"]
    fore=work[opts["forearm"]]["p"]
    if "bones" in work[opts["forearm"]].get("guide",{}) and p.get("kind")=="hand":
        # The hand continues the skeleton forearm. Its seen extent in both views gives the length.
        limb=work[opts["forearm"]]["guide"]
        limb=limb["bones"]["own"][0]
        a0,a1=np.asarray(limb["a"]),np.asarray(limb["b"])
        way=(a1-a0)/np.linalg.norm(a1-a0)
        reach=np.zeros(3)
        for view,i in (("front",0),("side",2)):
            runs=a["d"]["visible"].get(view,[])
            if not runs: continue
            v=np.asarray(runs,float)[:,1:]
            if i==0:
                h=np.asarray(runs,float)[:,0]
                reach[1]=max(((h.max() if way[1]>0 else h.min())-a1[1])*np.sign(way[1]),0)
            if i==2:
                origin,sign=a["d"]["side_axis"]
                v=sign*(v-origin)
            far=v.max() if way[i]>0 else v.min()
            reach[i]=max((far-a1[i])*np.sign(way[i]),0)
        length=float(reach@abs(way))
        if length<=0: raise ValueError("hand is not seen beyond its forearm")
        p.update(direction=way.tolist(),wrist=a1.tolist(),length=length,width=2*float(np.interp(1,limb["t"],limb["w"])))
        a["record"]["wrist"]=dict(point=key,origin="inferred",forearm=fore["id"])
        return
    if fore.get("kind")!="tube_x" or p.get("kind")!="hand":
        raise ValueError("wrist requires a hand and horizontal forearm")
    x,y,score=points[key]
    if not np.isfinite([x,y,score]).all() or score<=0 or not fore["x"][0]<=x<=fore["x"][1] or abs(y-fore["y"])>fore["r"]:
        raise ValueError("wrist outside forearm")
    side=p["direction"][0]
    far=(max if side>0 else min)(run[2 if side>0 else 1] for run in a["d"]["visible"]["front"])
    if (far-x)*side<=0: raise ValueError("hand points away from fingers")
    p.update(wrist=[x,y,fore["z"]],width=2*fore["r"],length=abs(far-x))
    a["record"]["wrist"]=dict(point=key,origin="inferred",forearm=fore["id"])
