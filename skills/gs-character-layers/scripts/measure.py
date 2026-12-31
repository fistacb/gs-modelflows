"""The first stage: everything that the drawing and the local models tell before any part has a name. From WORK/sheet.png to WORK/measured. No answer of the agent is read here."""
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import draft
import figures
import label
from schema import read,save

HERE = Path(__file__).resolve().parent


def call(python, script, *args, paths=()):
    env = dict(os.environ,PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=os.pathsep.join(filter(None,[*map(str,paths),os.environ.get("PYTHONPATH")])))
    subprocess.run([str(python),str(HERE/script),*map(str,args)],check=True,env=env)


def closed(solid_, cell):
    """A glint as light as the paper is no gap. What the figure encloses and is thinner than one answer of SAM 3 is drawn."""
    lab,c = nd.label(np.pad(~solid_,1,constant_values=True)); deep = nd.maximum(nd.distance_transform_edt(np.pad(lab>0,1))[1:-1,1:-1],lab,np.arange(c+1)); thin = deep<cell/2; thin[[0,lab[0,0]]] = False; return solid_|thin[lab][1:-1,1:-1]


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


def divide(out):
    """Cuts the regions of every figure into pieces of one color and measures these. Writes pieces.npz, pieces.json, and the pictures the agent looks at: one of every figure with its regions, and one of every region with its pieces."""
    im = Image.open(out/"sheet.png").convert("RGB"); fg,_,_ = figures.foreground(im); cfg,info = read(out/"figures.json"),read(out/"regions.json"); told,tables = {},{}
    for k in cfg["figures"]:
        l,t,r,b = cfg[k]["crop"]; pic = im.crop((l,t,r,b)); drawn = fg[t:b,l:r]; cell = draft.cell_of(pic.size); solid = closed(drawn,cell); ids = [q["id"] for q in info["regions"][k]]
        with np.load(out/f"{k}.npz") as z: owner = z["owner"]
        piece,rows = draft.pieces(pic,owner,solid,cell,ids); told[k] = dict(cell=cell,pieces=rows); tables.update({f"{k}/{n}":q for n,q in dict(region=owner,piece=piece,drawn=drawn,solid=solid,image=np.asarray(pic)).items()})
        draft.picture(pic,owner,ids,out/f"{k}.png")
        for i,s in enumerate(nd.find_objects(owner,len(ids))):
            part = np.where(owner[s]==i+1,piece[s],0); have = np.unique(part[part>0]); back = np.zeros(len(rows)+1,int); back[have] = np.arange(len(have))+1
            draft.picture(pic.crop((s[1].start,s[0].start,s[1].stop,s[0].stop)),back[part],[rows[j-1]["id"] for j in have],out/f"{k}_{ids[i]}.png")
    save(out/"pieces.json",dict(height=im.height,figures=told)); np.savez_compressed(out/"pieces.npz",**tables)
