"""The first stage: everything that the drawing and the local models tell before any part has a name. From WORK/sheet.png to WORK/measured. No answer of the agent is read here."""
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import measure.draft as draft
import measure.figures as figures
import common.label as label
from contracts.schema import read,save

HERE = Path(__file__).resolve().parent


def call(python, script, *args, paths=()):
    env = dict(os.environ,PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=os.pathsep.join(filter(None,[*map(str,paths),os.environ.get("PYTHONPATH")])))
    subprocess.run([str(python),str(HERE/script),*map(str,args)],check=True,env=env)


def measure(work, comfy, python, pose, device):
    """Asks the local models about the drawing, numbers the regions they tell, and cuts these into pieces."""
    extra = sorted({q.name for q in work.iterdir()}-{"sheet.png","measured"})
    if extra: raise SystemExit("WORK may hold nothing but sheet.png before it is measured. Found: "+", ".join(extra))
    out = work/"measured"; out.mkdir(exist_ok=True); sheet = out/"sheet.png"
    def once(name, make):
        """A model is asked once. What is there already stays."""
        if not (out/name).exists(): make()
    once("sheet.png",lambda: sheet.write_bytes((work/"sheet.png").read_bytes()))
    if sheet.read_bytes()!=(work/"sheet.png").read_bytes(): raise SystemExit("the drawing changed. Start in a new folder")
    def tag():
        model = sorted(comfy.glob("custom_nodes/*[Tt]agger*/models"))
        if not model: raise SystemExit("no WD14 tagger model below "+str(comfy))
        call(python,"tags.py",out/"figures.json",out/"tags.json","--model",model[0])
    once("figures.json",lambda: figures.draft(sheet,out/"figures.json")); once("tags.json",tag)
    tags = read(out/"tags.json"); cfg = read(out/"figures.json"); views,items = label.name_views(tags); f = cfg[views["front"]]
    once("words.json",lambda: save(out/"words.json",{k:dict(whole=w,zooms=[]) for k,w in draft.words(tags,views,items).items()}))
    save(out/"views.json",dict(sheet="sheet.png",frame=[(f["box"][0]+f["box"][2])/2,f["box"][3],f["box"][3]-f["box"][1]],front=dict(crop=f["crop"])))
    once("points/landmarks.json",lambda: call(sys.executable,"landmarks.py",out/"views.json",out/"points","--runtime",pose/"vision_runtime","--device",device,paths=[pose/n for n in ("vision_runtime","pose_lib","face_lib")]))
    once("found/found.json",lambda: call(python,"sam3_words.py",out/"figures.json",out/"words.json",out/"found","--comfy",comfy,"--device",device))
    im = Image.open(sheet).convert("RGB"); fg,_,_ = figures.foreground(im); table = {}
    for k in cfg["figures"]:
        l,t,r,b = cfg[k]["crop"]; rows,bits = label.masks_of(out/"found",k)
        owner,table[k] = draft.regions(rows,np.unpackbits(bits,axis=2,count=r-l).astype(bool),fg[t:b,l:r],draft.cell_of((r-l,b-t))); np.savez_compressed(out/f"{k}.npz",owner=owner)
    save(out/"regions.json",dict(views=views,items=items,regions=table))
    divide(out)


def line_width(mask, image):
    # Read the first rise from the outer ink to the surface on the front figure.
    depth = nd.distance_transform_edt(mask)
    gray = np.asarray(image).mean(-1)
    bands = [gray[(depth>k)&(depth<=k+1)] for k in range(8)]
    if not all(map(len,bands)):
        return 1.
    level = np.array([np.median(band) for band in bands])
    past = np.flatnonzero(level>(np.median(level[5:])+level[:4].min())/2)
    return float(max(1,[*past[past>=level[:4].argmin()],3][0]))


def profiles(image, line):
    """Four cross sections per pixel. Store the offsets into the RGB table and
    the evidence for a dark stroke or a mixture, independent of part names."""
    rgb = np.asarray(image,np.float32)
    radius = int(np.ceil(line))+1
    diag = int(np.rint(radius/np.sqrt(2)))
    offsets = np.array([(0,radius),(radius,0),(diag,diag),(diag,-diag)])
    scores = []
    for dy,dx in offsets:
        left,right = (nd.shift(rgb,(k*dy,k*dx,0),order=0,mode='nearest') for k in (-1,1))
        low = np.minimum(left.mean(-1),right.mean(-1))
        dark = np.clip((low-rgb.mean(-1))/np.maximum(low,1),0,1)
        # A colored trim deviates from both a neutral dark stroke and a mixture.
        spread = np.ptp(rgb,axis=-1)
        stroke = dark*np.clip(1-spread/np.maximum(low,1),0,1)
        way = right-left
        t = np.clip(((rgb-left)*way).sum(-1)/np.maximum((way*way).sum(-1),1),0,1)
        residual = np.linalg.norm(rgb-left-way*t[...,None],axis=-1)
        mix = 4*t*(1-t)*np.exp(-residual/np.maximum(np.linalg.norm(way,axis=-1)/10,1))
        # A gradual change continues beyond both endpoints. A mixed edge stops there.
        a,b = (nd.shift(rgb,(k*dy,k*dx,0),order=0,mode='nearest') for k in (-2,2))
        drift = np.linalg.norm(left-a,axis=-1)+np.linalg.norm(right-b,axis=-1)
        mix *= np.clip(1-drift/np.maximum(np.linalg.norm(way,axis=-1),1),0,1)
        scores.append(np.maximum(stroke,mix))
    return offsets,np.rint(np.stack(scores,-1)*255).astype(np.uint8)


def divide(out):
    """Cuts the regions of every figure into pieces of one color and measures these. Writes pieces.npz, pieces.json, and the pictures the agent looks at: one of every figure with its regions, and one of every region with its pieces."""
    im = Image.open(out/"sheet.png").convert("RGB"); fg,_,_ = figures.foreground(im); cfg,info = read(out/"figures.json"),read(out/"regions.json"); told,tables = {},{}
    l,t,r,b = cfg[info["views"]["front"]]["crop"]
    line = line_width(fg[t:b,l:r],im.crop((l,t,r,b)))
    for k in cfg["figures"]:
        l,t,r,b = cfg[k]["crop"]; pic = im.crop((l,t,r,b)); drawn = fg[t:b,l:r]; cell = draft.cell_of(pic.size); solid = drawn; ids = [q["id"] for q in info["regions"][k]]
        with np.load(out/f"{k}.npz") as z: owner = z["owner"]
        piece,rows = draft.pieces(pic,owner,solid,cell,ids); told[k] = dict(cell=cell,pieces=rows); tables.update({f"{k}/{n}":q for n,q in dict(region=owner,piece=piece,drawn=drawn,solid=solid,image=np.asarray(pic)).items()})
        tables[k+"/offsets"],tables[k+"/profiles"] = profiles(pic,line)
        draft.picture(pic,owner,ids,out/f"{k}.png")
        for i,s in enumerate(nd.find_objects(owner,len(ids))):
            part = np.where(owner[s]==i+1,piece[s],0); have = np.unique(part[part>0]); back = np.zeros(len(rows)+1,int); back[have] = np.arange(len(have))+1
            draft.picture(pic.crop((s[1].start,s[0].start,s[1].stop,s[0].stop)),back[part],[rows[j-1]["id"] for j in have],out/f"{k}_{ids[i]}.png")
    save(out/"pieces.json",dict(height=im.height,figures=told,line=line)); np.savez_compressed(out/"pieces.npz",**tables)
