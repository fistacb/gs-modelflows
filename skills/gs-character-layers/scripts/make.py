"""From one design drawing to a character whose clothes come off: measure, place, build, check.

python make.py measure WORK      WORK holds nothing but sheet.png. Local models do all of it, on the CPU by default.
python make.py build WORK OUT    Places and builds every part, draws it and checks it against the drawing.
python make.py dress OUT FILE UNIT...   Puts the body and the chosen units into one file.

Folders of the models: --comfy or GS_COMFYUI_DIR, --comfy-python or GS_COMFYUI_PYTHON, --pose or GS_POSE_DIR.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]),str(HERE),str(HERE.parents[1]/"gs-character-modeling/scripts")]
import figures
import label
import place

read = label.read
def save(p, d): Path(p).write_text(json.dumps(d,indent=1,default=lambda v:v.tolist()),encoding="utf8")


def call(python, script, *args, paths=()):
    env = dict(os.environ,PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1")
    if paths: env["PYTHONPATH"] = os.pathsep.join(map(str,paths))
    subprocess.run([str(python),str(HERE/script),*map(str,args)],check=True,env=env)


def measure(work, comfy, python, pose, device):
    """Every step leaves a file and is skipped when it is there, so an interrupted run goes on where it stopped."""
    sheet = work/"sheet.png"
    if not (work/"figures.json").exists(): figures.draft(sheet,work/"figures.json")
    if not (work/"tags.json").exists():
        model = sorted(comfy.glob("custom_nodes/*[Tt]agger*/models"))
        if not model: raise SystemExit("no WD14 tagger model below "+str(comfy))
        call(python,"tags.py",work/"figures.json",work/"tags.json","--model",model[0])
    tags = read(work/"tags.json"); cfg = read(work/"figures.json")
    if not (work/"words.json").exists(): label.plan_words(tags,work/"words.json")
    if not (work/"points/landmarks.json").exists():
        views,_ = label.name_views(tags); f = cfg[views["front"]]
        frame = [(f["box"][0]+f["box"][2])/2,f["box"][3],f["box"][3]-f["box"][1]]
        save(work/"views.json",dict(sheet="sheet.png",frame=frame,front=dict(crop=f["crop"])))
        call(sys.executable,"flow.py","detect",work/"views.json",work/"points","--runtime",pose/"vision_runtime","--device",device,
             paths=[pose/n for n in ("vision_runtime","pose_lib","face_lib")])
    if not (work/"found/found.json").exists():
        call(python,"sam3_words.py",work/"figures.json",work/"words.json",work/"found","--comfy",comfy,"--device",device)
    if not (work/"measurements.json").exists(): gauge(work)


def owners(work):
    """One owner per pixel for every figure, saved with a picture of it."""
    cfg = read(work/"figures.json"); tags = read(work/"tags.json"); views,items = label.name_views(tags); table = label.roles(tags)
    im = Image.open(work/cfg["sheet"]).convert("RGB"); fg,_,_ = figures.foreground(im)
    of = {v:k for k,v in views.items()}
    floor = cfg[views["front"]]["box"][3]
    out = {}; skin = None
    for k in sorted(cfg["figures"],key=lambda k:of.get(k)!="front"):
        item = k in items
        names = [n for n,r in table.items() if r["shape"]!="mark" and (r["on"]=="prop")==item]
        l,t,r,b = cfg[k]["crop"]; pic,solid = im.crop((l,t,r,b)),fg[t:b,l:r]
        rows,bits = label.masks_of(work/"found",k); m = np.unpackbits(bits,axis=2,count=r-l).astype(bool)
        cell = max(pic.size)/288 # SAM 3 answers with 288 cells along a picture.
        if of.get(k)=="front":
            face = [z for q,z in zip(rows,m) if q["word"] in table["face"]["words"] and q["score"]>=label.SURE]
            if not face: raise SystemExit("the front view shows no face")
            skin = np.median(np.asarray(pic,float)[np.logical_or.reduce(face)],axis=0)
        found = [q for q in label.claims(rows,m,table,solid,pic,skin,of.get(k) in ("front","back")) if q[0] in names and (of.get(k)!="back" or table[q[0]].get("behind",True))]
        if of.get(k) in ("front","back"): found = label.pair_up(found,table,pic,solid)
        own = label.snap(pic,label.settle(found,names,solid.shape,[] if item or of.get(k)=="back" else [z&solid for q,z in zip(rows,m) if q["word"]=="eye" and q["score"]>=label.SURE]),solid,None,names,cell)
        if not item: own = label.tips(pic,own,names,table,[z&solid for q,z in zip(rows,m) if q["word"]=="eye" and q["score"]>=label.SURE],cell)
        kept = label.drop_crumbs(own,cell); alien = label.foreign(own,kept)
        own = label.close_holes(kept,cell)
        far = label.far_limbs(found,table,own,names) if of.get(k)=="side" else np.zeros(own.shape,bool)
        eyes = []
        for q,z in zip(rows,m):
            if q["word"]=="eye" and q["score"]>=label.SURE:
                y,x = np.nonzero(z); eyes.append([float(x.mean()+.5),float(y.mean()+.5),int(z.sum())])
        # Rows are counted from the same place in every view: the floor.
        lift = floor-cfg[k]["box"][3] if not item else 0; H = im.height
        shift = lambda q,fill: np.stack([q[y-t-lift] if 0<=y-t-lift<len(q) else np.full_like(q[0],fill) for y in range(H)])
        out[of.get(k,k)] = dict(owner=shift(own,0),far=shift(far,False),alien=shift(alien,False),image=shift(np.asarray(pic),255),names=names,eyes=[[x,y+t+lift,s] for x,y,s in eyes],left=l)
    first = out["front"]; out = {k:out[k] for k in (*[v for v in ("front","side","back") if v in out],*items)}
    label.picture({v:Image.fromarray(q["image"]) for v,q in out.items() if v in views},{v:q["owner"] for v,q in out.items() if v in views},first["names"],work/"owners.png")
    return out,[k for k in items],table,floor,tags


def aligned(work):
    """The views on common axes, arms and legs split into left and right."""
    data,items,table,floor,tags = owners(work); views = [v for v in ("front","side","back") if v in data]
    names = data["front"]["names"]; left = data["front"]["left"]
    pts = {k:[p[0]-left,p[1],p[2]] for k,p in read(work/"points/landmarks.json")["points"].items()}
    axes = place.origins({v:data[v]["owner"]>0 for v in views})
    o = axes["front"]["origin"]; pts = {k:[p[0]-o,p[1],p[2]] for k,p in pts.items()}
    if "side" in axes:
        # The face looks away from the back of the head.
        m = data["side"]["owner"]==names.index("face")+1; h = data["side"]["owner"]==names.index("hair")+1
        axes["side"]["facing"] = -1 if np.nonzero(m)[1].mean()<np.nonzero(h)[1].mean() else 1
    owner,new = place.split({v:data[v]["owner"] for v in views},names,table,views,{v:axes[v]["origin"] for v in views},axes.get("side",{}).get("facing",-1),data["side"]["far"] if "side" in data else None)
    if "side" in owner: owner["side"],data["side"]["straight"],data["side"]["alien"] = place.level_arm(owner,data["side"]["image"],data["side"]["alien"],new,table,-1 if axes["side"]["facing"]<0 else 1)
    marks = {v:dict(eye=[[(x-axes[v]["origin"])*(axes[v].get("facing",1)),y] for x,y,_ in data[v]["eyes"]]) for v in views if v!="back"}
    return data,items,table,floor,tags,owner,new,axes,pts,marks


def sheet_of(data, owner, names, axes, table):
    import solid
    return solid.Sheet({v:data[v].get("straight",data[v]["image"]) for v in owner},owner,names,axes,place.hiding(names,table),{v:data[v]["alien"] for v in owner})


def gauge(work):
    """The last step of measuring: all numbers that the drawing shows, in one file."""
    import gauge as tool
    data,items,table,floor,tags,owner,names,axes,pts,marks = aligned(work); sheet = sheet_of(data,owner,names,axes,table)
    got = tool.take(sheet,table,place.base,pts,marks,line_width(sheet))
    save(work/"measurements.json",dict(axes=axes,floor=floor,**got)); return got


def placed(work, step):
    data,items,table,floor,tags,owner,new,axes,pts,marks = aligned(work)
    girl = max(q.get("1girl",0) for q in tags.values()); boy = max(q.get("1boy",0) for q in tags.values())
    build = "female" if girl>=.35 and girl>boy else "male" if boy>=.35 else "neutral"
    cfg,shapes,report,problems = place.fit_body(owner,new,table,pts,axes,[0,floor,floor],step,build)
    joints = {k:np.asarray(q["final"]) for k,q in report["joints"].items()}
    joints["chin"] = pts["face0_2"]; n = shapes["neck"]["own"][0]; joints["neck"] = n["b"]; joints["skull"] = n["a"]
    joints["waist"] = shapes["torso"]["own"][0]["b"]
    joints["hip"] = (joints["hip_right"]+joints["hip_left"])/2
    return data,items,table,floor,owner,new,axes,cfg,shapes,report,problems,joints,marks


def rows_of(q, floor, step):
    """Splats in the 17 columns every tool of this repository reads. The figure stands on height 0, 100 pixels are 1 unit."""
    p,n,rgb = q["p"],q["n"],q["rgb"]; out = np.zeros((len(p),17),np.float32)
    out[:,:3] = np.c_[p[:,0],-p[:,2],floor-p[:,1]]/100; out[:,3:6] = np.c_[n[:,0],-n[:,2],-n[:,1]]
    out[:,6:9] = (rgb/255-.5)/.28209479; out[:,9] = 4.; out[:,10:13] = np.log(step*.8/100); out[:,13] = 1
    return out


def build(work, out, step):
    from build import Builder,item
    import solid,review
    from shared.gaussian_preview import preview
    from shared.ply_io import splat_ply_bytes
    out.mkdir(parents=True)
    data,items,table,floor,owner,names,axes,cfg,shapes,report,problems,joints,marks = placed(work,step)
    save(out/"placement.json",dict(axes=axes,body=cfg,report=report,problems=problems,marks=marks))
    # A joint is a guess of the model, often under clothes. That the body fits the drawn clothes is checked for itself.
    guess = [q for q in problems if q.startswith("joints disagree")]; problems = [q for q in problems if q not in guess]
    for q in guess: print("NOTE",q)
    # Leaving the clothes by a little is judged with the finished model. A body that is not one human is not built at all.
    if any(not q.startswith("body leaves") for q in problems):
        save(out/"check.json",problems); raise SystemExit("NOT BUILT: the body does not fit the drawing\n"+"\n".join(problems))
    sheet = sheet_of(data,owner,names,axes,table)
    sheet.drawn = {v:data[v]["image"] for v in owner}
    b = Builder(sheet,table,shapes,joints,marks,step,line_width(sheet)); b.items = {}
    save(out/"placement.json",dict(axes=axes,parts=b.plan(),body=cfg,report=report,problems=problems,marks=marks))
    parts = b.run(); units = {}
    for n,q in parts.items(): units.setdefault(b.unit_of(n),[]).append(n)
    # An item stands on the floor beside the hand that takes it.
    for k in items:
        d = data[k]; got = item(d["owner"],d["image"],d["names"],step,b.line)
        low = max(q["p"][:,1].max() for q in got.values()); wide = max(abs(q["p"][:,0]).max() for q in got.values())
        hand = parts["hand_R"]["p"]
        for n,q in got.items():
            q["p"] = q["p"]+[hand[:,0].min()-wide*.5,floor-low,hand[:,2].mean()]; parts[n] = q; units.setdefault("prop",[]).append(n)
    (out/"units").mkdir()
    save(out/"units.json",units); save(out/"notes.json",b.notes)
    table_ = {u:np.vstack([rows_of(parts[n],floor,parts[n].get("step",step)) for n in ns]) for u,ns in units.items()}
    for u,q in table_.items(): (out/"units"/f"{u}.ply").write_bytes(splat_ply_bytes(q))
    full = np.vstack(list(table_.values())); (out/"character.ply").write_bytes(splat_ply_bytes(full))
    np.savez_compressed(out/"parts.npz",**{f"{n}/{k}":parts[n][k].astype(np.float32) for n in parts for k in ("p","n","rgb")})
    preview(full,out/"preview.png",angles=(0,45,90,180))
    alone = [n for n in parts if n in units.get("prop",[])]; chin = float(joints["chin"][1]); crown = float(min(q["p"][:,1].min() for n,q in parts.items() if n not in alone))
    review.beside(sheet,parts,out/"compare.png",None,2.,step,alone)
    review.beside(sheet,parts,out/"compare_head.png",(max(0,crown-5),chin+.35*(chin-crown)),4.,step,alone)
    preview(np.vstack([table_[u] for u in table_ if u=="body"]),out/"body.png",angles=(0,45,90,180))
    print({u:len(q) for u,q in table_.items()})
    bad = problems+review.compare(sheet,parts,b,out,step)
    save(out/"check.json",bad)
    if bad: raise SystemExit("NOT ACCEPTED\n"+"\n".join(bad))


def line_width(sheet):
    """How wide the dark outline is: from the figure's border inward until the color is that of the surface."""
    from scipy import ndimage as nd
    o = sheet.owner["front"]>0; d = nd.distance_transform_edt(o); g = sheet.image["front"].mean(-1)
    level = [np.median(g[(d>k)&(d<=k+1)]) for k in range(8)]; calm = np.median(level[5:]); dark = min(level[:4])
    return float(next((k for k in range(int(np.argmin(level[:4])),8) if level[k]>calm-.25*(calm-dark)),3))


def dress(folder, file, chosen):
    have = read(folder/"units.json"); wrong = [u for u in chosen if u not in have]
    if wrong: raise SystemExit(f"unknown units {wrong}; there are {sorted(have)}")
    from shared.ply_io import read_ply,splat_ply_bytes
    rows = []
    for u in ["body",*[u for u in chosen if u!="body"]]:
        q,_ = read_ply(folder/"units"/f"{u}.ply"); rows.append(np.stack([q[k] for k in q.dtype.names],1))
    file.write_bytes(splat_ply_bytes(np.vstack(rows)))
    from shared.gaussian_preview import preview
    preview(np.vstack(rows).astype(np.float32),file.with_suffix(".png"),angles=(0,45,90,180))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="cmd",required=True); env = os.environ.get
    p = sub.add_parser("measure"); p.add_argument("work",type=Path); p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--comfy",type=Path,default=env("GS_COMFYUI_DIR")); p.add_argument("--comfy-python",default=env("GS_COMFYUI_PYTHON")); p.add_argument("--pose",type=Path,default=env("GS_POSE_DIR"))
    p = sub.add_parser("build"); p.add_argument("work",type=Path); p.add_argument("out",type=Path); p.add_argument("--step",type=float,default=1.25,help="pixels between splats")
    p = sub.add_parser("dress"); p.add_argument("folder",type=Path); p.add_argument("file",type=Path); p.add_argument("units",nargs="*")
    a = cli.parse_args()
    if a.cmd=="measure":
        if not (a.comfy and a.comfy_python and a.pose): raise SystemExit("give --comfy, --comfy-python and --pose")
        measure(a.work.resolve(),Path(a.comfy).resolve(),a.comfy_python,Path(a.pose).resolve(),a.device)
    elif a.cmd=="build": build(a.work.resolve(),a.out.resolve(),a.step)
    else: dress(a.folder.resolve(),a.file.resolve(),a.units)
