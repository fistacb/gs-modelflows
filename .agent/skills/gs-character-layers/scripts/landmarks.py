"""Infer front landmarks separately from observed masks. No model imports at plan time."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw

def engine():
    """The repository with shared and skills: named by GS_MODELFLOWS, or the one this script lies in."""
    named = os.environ.get("GS_MODELFLOWS")
    for folder in [Path(named)] if named else Path(__file__).resolve().parents:
        if (folder/"shared/bones.py").is_file() and (folder/"skills/gs-character-modeling/scripts").is_dir(): return folder
    raise SystemExit("set GS_MODELFLOWS to the repository that holds shared and skills")

ROOT = engine()
MODEL = ROOT/"skills/gs-character-modeling/scripts"
sys.path[:0] = [str(ROOT),str(MODEL),str(ROOT/"skills/gs-character-rig/scripts")]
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

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("path",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--runtime",type=Path,required=True)
    cli.add_argument("--device",choices=("cpu","cuda"),required=True)
    a=cli.parse_args()
    detect(a.path.resolve(),a.out.resolve(),a.runtime.resolve(),a.device)
