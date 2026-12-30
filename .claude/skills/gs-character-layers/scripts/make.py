"""From one design drawing to a character whose clothes come off: measure, place, build, check.

python make.py draft WORK        First regions of every figure, for the agent who writes WORK/parts.json.
python make.py find WORK         Looks once more for the parts that parts.json places inside a larger region.
python make.py measure WORK      Reads WORK/draft, WORK/parts.json and WORK/relations.json, writes WORK/measured.
python make.py place WORK        Reads WORK/measured and WORK/relations.json, writes WORK/placed.
python make.py build WORK OUT    Lays the splats on WORK/placed, assembles them and draws them beside the drawing.
python make.py fit SOURCE WEARER OUT   Makes the clothes of one WORK for the body of another and builds them.
Clothes are changed with gs-character-rig: wardrobe.py dress, on OUT/set.

Folders of the models: --comfy or GS_COMFYUI_DIR, --comfy-python or GS_COMFYUI_PYTHON, --pose or GS_POSE_DIR.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]),str(HERE),str(HERE.parents[1]/"gs-character-modeling/scripts"),str(HERE.parents[1]/"gs-character-rig/scripts")]
import draft as drafts
import figures
import label
import place
import relate
import joints

read = label.read
def save(p, d): Path(p).write_text(json.dumps(d,indent=1,default=lambda v:v.tolist()),encoding="utf8")


def digest(paths):
    """{name: SHA-256} of every file below these paths."""
    files = [f for p in paths for f in (sorted(p.rglob("*")) if p.is_dir() else [p]) if f.is_file() and f.name!="inputs.json" and f.suffix!=".png"]
    return {f.relative_to(paths[0].parent).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def made_of(step, paths):
    """What a result hangs on: the inputs, the scripts, and that nobody wrote into the result itself."""
    here = Path(__file__).parent; own = [q for q in sorted(step.rglob("*")) if q.is_file() and q.name!="inputs.json" and q.suffix!=".png"]
    return {**digest(paths),**{"result/"+q.relative_to(step).as_posix():hashlib.sha256(q.read_bytes()).hexdigest() for q in own},**{"script/"+q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in [*sorted(here.glob("*.py")),*sorted((here.parent/"assets").glob("*.json"))]}}


def stale(step, paths):
    """What changed among the inputs since a step was run. Empty when its result still fits."""
    f = step/"inputs.json"
    if not f.exists(): return ["no record"]
    old,new = read(f),made_of(step,paths); return sorted(k for k in {*old,*new} if old.get(k)!=new.get(k))


def inputs_of(work, step):
    """The files a step reads, all of them results of the step before it or answers of the agent."""
    said = [q for q in [work/"relations.json"] if q.exists()]; return [work/"draft",work/"parts.json",*said] if step=="measured" else [work/"measured",*said]


def current(work, *steps):
    """Run again every step whose inputs are no longer those it was run with."""
    a,b = (np.asarray(Image.open(p).convert("RGB")) for p in (work/"sheet.png",work/"draft/sheet.png"))
    if not np.array_equal(a,b): raise SystemExit("sheet.png is not the drawing the draft was made from. Start a new folder")
    for step in steps:
        why = stale(work/step,inputs_of(work,step))
        if why: print(f"{step}: run again, changed: {', '.join(why[:3])}"); (measure if step=="measured" else settle)(work); save(work/step/"inputs.json",made_of(work/step,inputs_of(work,step)))


def attempt(work, out):
    """Which generation of this drawing it is. The count goes by the drawing, not by the folder."""
    log = work.parent/"attempts.json"; rows = read(log) if log.exists() else []; sheet = hashlib.sha256((work/"sheet.png").read_bytes()).hexdigest()
    n = 1+sum(q["sheet"]==sheet for q in rows); rows.append(dict(sheet=sheet,number=n,work=work.name,out=str(out))); save(log,rows); save(out/"attempt.json",rows[-1]); print("generation",n,"of this drawing"); return n


def call(python, script, *args, paths=()):
    env = dict(os.environ,PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1")
    if paths: env["PYTHONPATH"] = os.pathsep.join(map(str,paths))
    subprocess.run([str(python),str(HERE/script),*map(str,args)],check=True,env=env)


# What build.py calls the parts of the body. All other parts keep the id the agent gave them.
BODY = dict(head="face",neck="neck",hand="hand",ear="ear")


def named(parts):
    """{id: name inside the scripts}, and the parts that own pixels. A pattern belongs to its part, an eye to the face."""
    kind = {q["id"]:q.get("shape") for q in parts}; to = {n:BODY.get(k,n) for n,k in kind.items()}
    for q in parts:
        if "pattern_of" in q: to[q["id"]] = to[q["pattern_of"]]
        elif kind[q["id"]]=="eye": to[q["id"]] = "face"
    own = [q for q in parts if "pattern_of" not in q and q["shape"]!="eye"]; names = [to[q["id"]] for q in own]
    if len(set(names))<len(names): raise SystemExit("parts.json: head, neck, hand and ear are one part each, with the regions of both sides")
    if "face" not in names: raise SystemExit("parts.json: no part has the shape head")
    return to,[dict(q,id=to[q["id"]]) for q in own]


def regions_of(info, cfg, views):
    of = {k:v for v,k in views.items()}; out = {}
    for k in cfg["figures"]: out.setdefault(of.get(k,"item"),[]).extend(q["id"] for q in info["regions"][k])
    return out,of


def find(work, comfy, python, device):
    """Looks once more, enlarged, for what the draft left inside a larger region: the parts with the field inside."""
    import agent
    src = work/"draft"; info = read(src/"regions.json"); cfg = read(src/"figures.json"); regions,of = regions_of(info,cfg,info["views"])
    if (src/"again/found.json").exists(): raise SystemExit("this was looked for already. It is done once")
    parts = [q for q in agent.read_parts(work/"parts.json",regions) if q.get("inside")]; plan = {}
    for k in cfg["figures"]:
        v = of.get(k,"item"); groups = {}
        with np.load(src/f"{k}.npz") as z: owner = z["owner"]
        for q in parts:
            if q["inside"].get(v): groups.setdefault(tuple(sorted(q["inside"][v])),set()).add(q["word"])
        zooms = []
        for rs,words in groups.items():
            # Things on two boots are looked for on each of them, as large as possible.
            for r in rs:
                y,x = np.nonzero(owner==1+[q["id"] for q in info["regions"][k]].index(r)); edge = round(.1*max(np.ptp(x),np.ptp(y)))
                zooms.append(dict(box=[max(0,int(x.min())-edge),max(0,int(y.min())-edge),min(owner.shape[1],int(x.max())+1+edge),min(owner.shape[0],int(y.max())+1+edge)],around=[r],words=sorted(words)))
        plan[k] = dict(whole=[],zooms=zooms)
    save(src/"again.json",plan); call(python,"sam3_words.py",src/"figures.json",src/"again.json",src/"again","--comfy",comfy,"--device",device)


def found_inside(src, k, v, parts, got, solid_):
    """{part: mask} of what the second search found. An answer that is only the thing around it does not count."""
    if not (src/"again/found.json").exists(): return {}
    rows,bits = label.masks_of(src/"again",k); masks = np.unpackbits(bits,axis=2,count=solid_.shape[1]).astype(bool); out = {}
    for q in parts:
        for r in q.get("inside",{}).get(v,[]):
            i = [i for i,w in enumerate(rows) if w["scope"]==r]; m = [masks[j]&solid_ for j in i]
            for k_ in label.named([rows[j] for j in i],m,[q["word"]],got[r]): out[q["id"]] = out.get(q["id"],False)|(m[k_]&got[r] if q.get("shape","attached")!="attached" else m[k_])
    return out


def measure(work):
    """From the draft and the parts the agent named to measured/: one owner per pixel, and every number the pixels show."""
    import agent
    import assign
    import gauge as tool
    import solid
    src = work/"draft"; out = work/"measured"; out.mkdir(exist_ok=True)
    info = read(src/"regions.json"); cfg = read(src/"figures.json"); views,items = info["views"],info["items"]; regions,of = regions_of(info,cfg,views)
    parts = agent.read_parts(work/"parts.json",regions); to,own = named(parts)
    # A region nobody named is drawn all the same: it becomes a part that lies on what it touches.
    used = {(v,r) for q in parts for v,rs in q["regions"].items() for r in rs}; loose = {}
    for v,rs in regions.items():
        for r in rs:
            if (v,r) not in used: n = f"unnamed_{v}_{r}"; loose[v,r] = n; own.append(dict(id=n,name=n,shape="separate" if v=="item" else "attached",regions={v:[r]},reason="no part names this region"))
    names = [q["id"] for q in own]; kind = {q["id"]:q["shape"] for q in own}
    of_region = {(v,r):to[q["id"]] for q in parts for v,rs in q["regions"].items() for r in rs}|loose; eye = {(v,r) for q in parts if q.get("shape")=="eye" for v,rs in q["regions"].items() for r in rs}
    look = {n:dict(shape=kind[n],skin=kind[n] in ("ear","neck","hand","skin"),limb=kind[n] in ("tube","hand","ear")) for n in names}
    im = Image.open(src/"sheet.png").convert("RGB"); fg,_,_ = figures.foreground(im); floor = cfg[views["front"]]["box"][3]
    def divided(k):
        """One figure of the sheet: its pixels, each with the part it shows."""
        v = of.get(k,"item"); l,t,r,b = cfg[k]["crop"]; pic,solid_ = im.crop((l,t,r,b)),fg[t:b,l:r]; cell = max(pic.size)/288
        # A glint as light as the paper is no gap. What the figure encloses and is thinner than one answer of SAM 3 is drawn.
        solid_ = solid_.copy(); lab,c = nd.label(~solid_); rim = set(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]].tolist())
        for i,box in enumerate(nd.find_objects(lab),1):
            if i not in rim and nd.distance_transform_edt(np.pad(lab[box]==i,1)).max()<cell/2: solid_[box] |= lab[box]==i
        with np.load(src/f"{k}.npz") as z: first = z["owner"]
        got = {q["id"]:first==i+1 for i,q in enumerate(info["regions"][k])}; o = np.zeros(first.shape,int); found = []; eyes = []
        for r_,m in got.items():
            n = of_region[v,r_]; o[m] = names.index(n)+1
            if (v,r_) in eye: eyes.append(m)
            else: found.append((n,m,None))
        # The smaller of two lies in front: a star on a band on a hat.
        for n,m in sorted(found_inside(src,k,v,parts,got,solid_).items(),key=lambda q:-q[1].sum()): o[m&solid_] = names.index(to[n])+1; found.append((to[n],m&solid_,None))
        # A thin rest of the larger region along what was found in it is the edge of what was found.
        for q in own:
            for r_ in q.get("inside",{}).get(v,[]):
                host = names.index(of_region[v,r_])+1; rest = (o==host)&got[r_]; mine = [names.index(k["id"])+1 for k in own if r_ in k.get("inside",{}).get(v,[])]
                lab,c = nd.label(rest,np.ones((3,3))); size = np.bincount(lab.ravel()); size[0] = 0
                bits = [m for i in range(1,c+1) if i!=size.argmax() for m in [lab==i] if nd.distance_transform_edt(np.pad(m,1)).max()<2*cell]
                # The drawn outline may still hang together with the larger region. There it is thinner than one answer of SAM 3.
                body = lab==size.argmax(); lab,c = nd.label(body&~solid.opened(body,cell),np.ones((3,3))); bits += [lab==i for i in range(1,c+1)] if solid.opened(body,cell).any() else []
                for m in bits:
                    rim = o[nd.binary_dilation(m,np.ones((3,3)))&~m]; rim = rim[rim>0]
                    if np.isin(rim,mine).sum()>(rim==host).sum(): o[m] = np.bincount(rim[np.isin(rim,mine)]).argmax()
        o,alien = assign.owners(pic,o,solid_,len(names),cell)
        far = label.far_limbs(found,look,o,names) if v=="side" else np.zeros(o.shape,bool)
        # Rows are counted from the same place in every view: the floor.
        lift = floor-cfg[k]["box"][3] if v!="item" else 0
        shift = lambda q,fill: np.stack([q[y-t-lift] if 0<=y-t-lift<len(q) else np.full_like(q[0],fill) for y in range(im.height)])
        return k if v=="item" else v,dict(cell=cell,owner=shift(o,0),far=shift(far,False),alien=shift(alien,False),eye=shift(np.any([np.zeros(o.shape,bool),*eyes],0),False),image=shift(np.asarray(pic),255),left=l,
                                          eyes=[[float(np.nonzero(m)[1].mean()+.5),float(np.nonzero(m)[0].mean()+.5+t+lift)] for m in eyes])
    with ThreadPoolExecutor() as many: data = dict(many.map(divided,cfg["figures"])) # The figures do not depend on each other.
    seen = [v for v in ("front","side","back") if v in data]; left = data["front"]["left"]
    pts = {k:[p[0]-left,p[1],p[2]] for k,p in read(src/"points/landmarks.json")["points"].items()}; axes = joints.origins({v:data[v]["owner"]>0 for v in seen})
    if "side" in axes:
        # The face looks away from the middle of the head.
        m = data["side"]["owner"]==names.index("face")+1; rows_ = m.any(1); axes["side"]["facing"] = -1 if np.nonzero(m)[1].mean()<np.nonzero((data["side"]["owner"]>0)&rows_[:,None])[1].mean() else 1
    flat = solid.Sheet({v:data[v]["image"] for v in seen},{v:data[v]["owner"] for v in seen},names,axes,np.zeros((len(names),)*2,bool)); line = line_width(flat)
    # Where a brow runs is read first: it is drawn through hair and skin alike, and is no strand.
    reach = max(data["front"]["image"].shape[:2])/288; front = data["front"]; bare = np.isin(front["owner"],[names.index(n)+1 for n in names if n=="face" or kind[n]=="strand"])
    brows = {k:tool.follow(front["image"],bare,[pts[f"face0_{i}"][:2] for i in tool.FACE[k] if f"face0_{i}" in pts],line,2*reach) for k in ("brow_right","brow_left")}
    path = np.zeros(bare.shape,bool)
    for q in brows.values():
        for x,y in q or []: path[y,x] = True
    path = nd.binary_dilation(path,iterations=int(np.ceil(line/2)))
    for n in names:
        if kind[n]=="strand" and "face" in names: front["owner"] = np.where(path,front["owner"],tool.hair_and_skin(front["image"],np.where(path,0,front["owner"]),names.index("face")+1,names.index(n)+1,front["eye"],line))
    flat = solid.Sheet(flat.image,{v:data[v]["owner"] for v in seen},names,axes,np.zeros((len(names),)*2,bool))
    flat.line = line
    of = lambda *k: [i+1 for i,n in enumerate(names) if kind[n] in k]
    rest = [i+1 for i,n in enumerate(names) if kind[n] in ("band","attached")]; host = tool.hosts([data[v]["owner"] for v in seen],rest,*([i+1 for i,n in enumerate(names) if kind[n]==k] for k in ("band","flare"))); edges = {v:tool.overlaps(data[v]["owner"],line,host,[i+1 for i,n in enumerate(names) if kind[n]=="attached"],[i+1 for i,n in enumerate(names) if kind[n] in ("wrap","tube")]) for v in seen}
    # Only what the drawing shows to lie in front hides an edge here. All other borders count as edges.
    tally = np.zeros((len(names),)*2)
    direct = {(a,b) for q in edges.values() for a,b in q["front"] if (a,b) in q["contacts"] and {a,b}&set(q["host"])}
    for q in edges.values():
        for a,b in q["host"].items(): tally[a-1,b-1] += 1; tally[b-1,a-1] -= 1 # What rests on something lies over it.
        for (a,b),n in q["contacts"].items():
            i,j = q["host"].get(a,a),q["host"].get(b,b); f = q["front"].get((min(i,j),max(i,j))) if i!=j else None
            if f is not None and i>j: f = 1-f
            if (a,b) in direct: f = q["front"].get((a,b))
            if f is not None: tally[a-1,b-1] += (2*f-1)*n[0]; tally[b-1,a-1] -= (2*f-1)*n[0]
    # Which of two parts lies in front takes knowing how things are worn. The agent who saw the drawing says so. The outlines decide only what it left open.
    said = agent.read_relations(work/"relations.json",names,{k:v for k,v in to.items() if k!=v}) if (work/"relations.json").exists() else {}
    for a,b in relate.in_front(said,names,{k for q in edges.values() for k in q["contacts"]})[0]: i,j = names.index(a),names.index(b); tally[i,j],tally[j,i] = 1,-1
    flat = solid.Sheet(flat.image,flat.owner,names,axes,tally>0,{v:data[v]["alien"] for v in seen}); flat.line = line
    drawn = {}
    for v in ("front","side"):
        if v in seen and flat.seen(v,"face"): drawn[v] = tool.marks(data[v]["image"],flat.owner[v]==flat.id["face"],line)
    near = lambda ids: tool.one_feature([tool.nearest(drawn.get("front",[]),pts[f"face0_{i}"][:2],2*reach) for i in ids if f"face0_{i}" in pts])
    clear = {}
    for v in seen:
        for i,q in tool.clearance(data[v]["owner"],edges[v]["front"],line).items(): clear[names[i-1]] = min(q,clear.get(names[i-1],q))
    skin = [i+1 for i,n in enumerate(names) if n=="face"]; hairy = [i+1 for i,n in enumerate(names) if kind[n]=="strand"]
    halves = {(v,n):tool.other_half(flat,v,n,line) for v in seen if v!="side" for n in names if kind[n]=="wrap" and flat.seen(v,n)}
    numbers = dict(line=line,clearance=clear,hairline={v:tool.border(data[v]["owner"],hairy,skin) for v in seen},floor=floor,axes=axes,face=tool.face_lines(flat),marks=drawn,features={k:near(ids) for k,ids in tool.FACE.items() if k!="outline" and k not in brows},brows=brows,
                   parts={n:{v:dict(rows=tool.rows(flat,v,n),ends=tool.ends(flat,v,n),color=tool.color(flat,v,n,line),lines=tool.lines(flat,v,n,halves.get((v,n)))) for v in seen if flat.seen(v,n)} for n in names})
    for v,qs in drawn.items():
        for q in qs: q["iris"] = tool.iris(data[v]["image"],q["box"])
    # The joints: those the pose model did not find are estimated, both sides are brought to the posture it can really tell, and the wrists to the drawn hands.
    o_ = axes["front"]["origin"]; body = {k:list(q) for k,q in pts.items()}; tags = read(src/"tags.json").values(); girl,boy = (max(q.get(k,0) for q in tags) for k in ("1girl","1boy")); sex = "female" if girl>=drafts.SAID and girl>boy else "male" if boy>=drafts.SAID else "neutral"
    unit_ = joints.raster(body); added = joints.complete(body,flat.owner["front"],names,o_,sex); body = {k:[q[0]-o_,*q[1:]] for k,q in body.items()}; lean = joints.upright(body,unit_); moved = joints.drawn_wrists(flat.owner["front"],names,kind,body,o_)
    left_ = {v:joints.left_of(data[v]["owner"].shape,body,axes[v]["origin"],-1 if v=="back" else 1) for v in seen if v!="side"}
    save(out/"joints.json",dict(points=body,raster=unit_,build=sex,estimated=added,lean=lean,wrists=moved))
    numbers.update(missing=tool.missing(flat,numbers["parts"]),back_differs=tool.differs(numbers["parts"]))
    save(out/"measurements.json",numbers); save(out/"parts.json",own); save(out/"called.json",{k:v for k,v in to.items() if k!=v})
    save(out/"inferred.json",dict(points=pts,eyes={v:data[v]["eyes"] for v in seen},tags=read(src/"tags.json")))
    save(out/"overlaps.json",{v:dict(contacts=[[*k,*q] for k,q in e["contacts"].items()],front=[[*k,q] for k,q in e["front"].items()],around=e["around"],host=[[a,b] for a,b in e["host"].items()]) for v,e in edges.items()})
    strands = {f"{v}/groove/{n}":tool.grooves(data[v]["image"],flat.owner[v]==flat.id[n],line) for v in seen for n in names if kind[n] in ("strand","hand") and flat.seen(v,n)}
    np.savez_compressed(out/"regions.npz",**{f"{v}/{k}":q[k] for v,q in data.items() for k in ("owner","far","alien","image")},**strands,**{f"{v}/half/{n}":q for (v,n),q in halves.items() if q is not None},**{f"{v}/left/{k}":q for v,d in left_.items() for k,q in d.items()})
    label.picture({v:Image.fromarray(data[v]["image"]) for v in data},{v:data[v]["owner"] for v in data},names,out/"owners.png")
    lost = [(q["id"],v) for q in parts for v in q.get("inside",{}) if not any(q2==to[q["id"]] and v in numbers["parts"][q2] for q2 in names)]
    save(out/"open.json",dict(not_found=[f"{n} was not found in the {v} view" for n,v in lost],unnamed=[f"{n} has no name in parts.json" for n in sorted(loose.values())]))
    if lost: print("NOTE not found, name their region or ask before leaving them out:",lost)
    if loose: print("NOTE regions no part names:",", ".join(sorted(loose.values())))
    divide(work)
    print({n:sorted(numbers["parts"][n]) for n in names})


def draft(work, comfy, python, pose, device):
    """Everything the local models say about the drawing, and the numbered regions an agent looks at. No garment is known here."""
    extra = sorted(q.name for q in work.iterdir() if q.name not in ("sheet.png","draft"))
    if extra: raise SystemExit("WORK may hold nothing but sheet.png before the draft. Found: "+", ".join(extra))
    out = work/"draft"; out.mkdir(exist_ok=True); sheet = out/"sheet.png"
    if not sheet.exists(): sheet.write_bytes((work/"sheet.png").read_bytes())
    if sheet.read_bytes()!=(work/"sheet.png").read_bytes(): raise SystemExit("the drawing changed. Start in a new folder")
    if not (out/"figures.json").exists(): figures.draft(sheet,out/"figures.json")
    if not (out/"tags.json").exists():
        model = sorted(comfy.glob("custom_nodes/*[Tt]agger*/models"))
        if not model: raise SystemExit("no WD14 tagger model below "+str(comfy))
        call(python,"tags.py",out/"figures.json",out/"tags.json","--model",model[0])
    tags = read(out/"tags.json"); cfg = read(out/"figures.json"); views,items = label.name_views(tags)
    if not (out/"words.json").exists():
        said = drafts.words(tags,views,items)
        save(out/"words.json",{k:dict(whole=w,zooms=[]) for k,w in said.items()})
    if not (out/"points/landmarks.json").exists():
        f = cfg[views["front"]]; frame = [(f["box"][0]+f["box"][2])/2,f["box"][3],f["box"][3]-f["box"][1]]
        save(out/"views.json",dict(sheet="sheet.png",frame=frame,front=dict(crop=f["crop"])))
        call(sys.executable,"flow.py","detect",out/"views.json",out/"points","--runtime",pose/"vision_runtime","--device",device,
             paths=[pose/n for n in ("vision_runtime","pose_lib","face_lib")])
    if not (out/"found/found.json").exists():
        call(python,"sam3_words.py",out/"figures.json",out/"words.json",out/"found","--comfy",comfy,"--device",device)
    im = Image.open(sheet).convert("RGB"); fg,_,_ = figures.foreground(im); table = {}
    for k in cfg["figures"]:
        l,t,r,b = cfg[k]["crop"]; pic = im.crop((l,t,r,b)); rows,bits = label.masks_of(out/"found",k)
        owner,table[k] = drafts.regions(rows,np.unpackbits(bits,axis=2,count=r-l).astype(bool),fg[t:b,l:r],max(pic.size)/288) # SAM 3 answers with 288 cells along a picture.
        np.savez_compressed(out/f"{k}.npz",owner=owner); drafts.picture(pic,owner,table[k],out/f"{k}.png")
    save(out/"regions.json",dict(views=views,items=items,regions=table))


def line_width(sheet):
    """How wide the dark outline is: from the figure's border inward until the color is halfway between the line and the surface."""
    from scipy import ndimage as nd
    o = sheet.owner["front"]>0; d = nd.distance_transform_edt(o); g = sheet.image["front"].mean(-1)
    level = [np.median(g[(d>k)&(d<=k+1)]) for k in range(8)]; calm = np.median(level[5:]); dark = min(level[:4])
    return float(next((k for k in range(int(np.argmin(level[:4])),8) if level[k]>(calm+dark)/2),3))


def closed_hand(owner, names):
    """The hand that holds something is closed: of the two that are drawn, the one that fills most of a disc."""
    import solid
    best = ["hand_R",0.]
    for n in ("hand_R","hand_L"):
        m = owner["front"]==names.index(n)+1 if n in names else np.zeros((1,1),bool)
        if m.any() and solid.radius(m)[0].max()**2/m.sum()>best[1]: best = [n,solid.radius(m)[0].max()**2/m.sum()]
    return best[0]


def divide(work):
    """The last step of measuring: arms and legs become a right and a left part, the rows of the near arm at the side get the heights of the
    front view, and what lies beyond the ends of every part is counted. Which limb a part belongs to comes from the joints and the borders."""
    import agent
    import gauge as tool
    import solid
    src = work/"measured"; num,guess,parts = (read(src/f) for f in ("measurements.json","inferred.json","parts.json"))
    names = [q["id"] for q in parts]; axes,floor,line,pts = num["axes"],num["floor"],num["line"],guess["points"]
    with np.load(src/"regions.npz") as z: data = {}; strands = {(k.split("/")[0],k.split("/")[2]):z[k] for k in z.files if "/groove/" in k}; halves = {(k.split("/")[0],k.split("/")[2]):z[k] for k in z.files if "/half/" in k}; left = {}; [left.setdefault(k.split("/")[0],{}).__setitem__(k.split("/")[2],z[k]) for k in z.files if "/left/" in k]; [data.setdefault(k.split("/")[0],{}).__setitem__(k.split("/")[1],z[k]) for k in z.files if "/groove/" not in k and "/half/" not in k and "/left/" not in k]; found = read(src/"joints.json")
    views = [v for v in ("front","side","back") if v in data]; items = [v for v in data if v not in views]
    seen = {v:dict(owner=data[v]["owner"],contacts={(a,b):q for a,b,*q in e["contacts"]},front={(a,b):q for a,b,q in e["front"]},around=[tuple(q) for q in e["around"]],host=dict(e["host"])) for v,e in read(src/"overlaps.json").items()}
    said = agent.read_relations(work/"relations.json",names,read(src/"called.json")) if (work/"relations.json").exists() else {}
    o = axes["front"]["origin"]; pts,raster,sex,added,lean,moved = (found[k] for k in ("points","raster","build","estimated","lean","wrists"))
    table,note = relate.describe(parts,seen,{k:[p[0]+o,*p[1:]] for k,p in pts.items()},said)
    apart = {n for v in items for i,n in enumerate(names) if (data[v]["owner"]==i+1).any()}
    # An item that has no picture of its own is built where the figure holds it.
    figure = [n for n in names if table[n]["on"]!="prop" or n not in apart and any((data[v]["owner"]==names.index(n)+1).any() for v in views)]; back = np.array([0]+[figure.index(n)+1 if n in figure else 0 for n in names])
    owner,new = relate.split({v:back[data[v]["owner"]] for v in views},figure,table,left,axes.get("side",{}).get("facing",-1),data["side"]["far"] if "side" in data else None)
    drawn = {v:data[v]["image"] for v in views}; image = dict(drawn); alien = {v:data[v]["alien"] for v in views}
    if "side" in owner: owner["side"],image["side"],alien["side"] = relate.level_arm(owner,image["side"],alien["side"],new,table,-1 if axes["side"]["facing"]<0 else 1)
    hides = {v:relate.hiding(new,table,v,axes[v].get("facing",1)) for v in views}; sheet = solid.Sheet(image,owner,new,axes,hides,alien); relate.brims(sheet,table); sheet.skin = [n for n in new if table[relate.base(n)].get("skin") or n=="face"]
    shown = [(v,n) for v in views for n in new if sheet.seen(v,n)]
    with ThreadPoolExecutor() as many: tints = dict(zip(shown,many.map(lambda q: sheet.ink(*q,line),shown)))
    ends = tool.beyond(sheet,line,[n for n in new if table[relate.base(n)]["shape"]=="attached"])
    closed_ = [n for n in new if table[relate.base(n)]["shape"]=="closed"]; groups = [[n] for n in new]+[[n,*b] for n in closed_ for b in [relate.bands_of(new,table,n)] if b]
    rims = {n:tool.under_plate(sheet,n,[k for k in sheet.flares if table[relate.base(k)].get("host") in (relate.base(n),None)]) for n in closed_ if "front" in owner}
    boxes = [q["box"] for q in num["features"].values() if q]; tables = tool.tables(sheet,lambda n: table[relate.base(n)]["shape"],line,boxes,num["brows"],
                         {n:[k for k in new if (k in relate.inside(n,new,table) or table[relate.base(k)].get("skin") or k=="face") and (table[relate.base(k)]["layer"]<table[relate.base(n)]["layer"] or table[relate.base(k)].get("skin"))] for n in new if table[relate.base(n)].get("open") or table[relate.base(n)]["shape"]=="closed"},sheet.skin,{(v,n):q for (v,k),q in strands.items() for n in new if relate.base(n)==k})
    for n in closed_:
        whole = [n,*relate.bands_of(new,table,n)]; there = [v for v in views if any(sheet.seen(v,k) for k in whole)]; low = max(int(np.flatnonzero(np.isin(owner[v],[sheet.id[k] for k in whole]).any(1))[-1]) for v in there)
        for v in there: tables[f"{v}/strips/{n}"] = tool.strips(sheet,v,whole,low)
    for v in items:
        # Something drawn once, on its own.
        o = data[v]["owner"]; alone = solid.Sheet({"front":data[v]["image"]},{"front":o},names,{"front":dict(origin=float(np.nonzero(o)[1].mean()))},np.zeros((len(names),)*2,bool)); tables[f"{v}/origin/all"] = np.array(alone.axes["front"]["origin"])
        for n in names:
            if alone.seen("front",n): own = o==alone.id[n]; tables[f"{v}/shape/{n}"],tables[f"{v}/round/{n}"] = own,solid.swell(own); tints[v,n] = alone.ink("front",n,line)
    save(src/"described.json",dict(runs=relate.table_of(owner,new,table,axes),closed_hand=closed_hand(owner,new),table=table,note=note,said=said,names=new,rims=rims,chin_tip=tool.tip(owner["front"]==sheet.id["face"]),ends=[[*k,row,met] for k,(row,met) in ends.items()]))
    np.savez_compressed(src/"tables.npz",**tables)
    # For the last check only: the drawing and the regions that the finished figure is compared with.
    np.savez_compressed(src/"views.npz",names=np.array(new),**{f"{v}/{k}":q for v in views for k,q in (("owner",owner[v]),("image",image[v]),("drawn",drawn[v]),("alien",alien[v]),("hides",hides[v]))})
    np.savez_compressed(src/"figure.npz",**{f"{v}/tint/{n}":q[1].astype(np.float32) for (v,n),q in tints.items()},**{f"{v}/corner/{n}":np.array([q[0][0].start,q[0][1].start]) for (v,n),q in tints.items()},
                        **{f"{v}/border/{n}":solid.borders(sheet,v,n) for v in views for n in new if sheet.seen(v,n)},
                        **{f"{v}/columns/{'+'.join(g)}":tool.columns(sheet,v,g) for v in views for g in groups if any(sheet.seen(v,n) for n in g)})


def settle(work):
    """From measured/ to placed/: what every part is to the others, the whole body, and the surface of every part."""
    import gauge as tool
    import solid
    from scipy.spatial import cKDTree
    src,out = work/"measured",work/"placed"; out.mkdir(exist_ok=True); num,guess,parts = (read(src/f) for f in ("measurements.json","inferred.json","parts.json"))
    names = [q["id"] for q in parts]; axes,floor,line = num["axes"],num["floor"],num["line"]; found,told = read(src/"joints.json"),read(src/"described.json"); table,note,said,new = (told[k] for k in ("table","note","said","names"))
    pts,raster,sex,added,lean,moved = (found[k] for k in ("points","raster","build","estimated","lean","wrists"))
    split = lambda z,mark: {(k.split("/")[0],k.split("/")[2]):z[k] for k in z.files if f"/{mark}/" in k}
    with np.load(src/"tables.npz") as z: tables = {k:z[k] for k in z.files}
    views = [v for v in ("front","side","back") if f"{v}/figure/all" in tables]; items = [k.split("/")[0] for k in tables if k.endswith("/origin/all")]
    with np.load(src/"figure.npz") as z: borders,columns,tints,corners = (split(z,k) for k in ("border","columns","tint","corner"))
    marks = {}
    for v in views:
        hit = [tool.nearest(num["marks"].get(v,[]),e,line+1) for e in guess["eyes"][v]]
        marks[v] = dict(eye=[[(q["at"][0]-axes[v]["origin"])*axes[v].get("facing",1),q["at"][1]] for q in hit if q])
        # Both ends of every eye and of its iris.
        marks[v]["span"] = [dict(y=q["at"][1],rows=[q["box"][1],q["box"][3]],**{k:sorted((x-axes[v]["origin"])*axes[v].get("facing",1) for x in e) if e else None for k,e in (("eye",[q["box"][0],q["box"][2]]),("iris",q.get("iris")))}) for q in hit if q]
        marks[v]["marks"] = [dict(rows=[q["box"][1],q["box"][3]],z=sorted((x-axes[v]["origin"])*axes[v].get("facing",1) for x in (q["box"][0],q["box"][2]))) for q in num["marks"].get(v,[])]
    body,shapes,report,problems = place.fit_body(told["runs"],new,table,pts,axes,[0,floor,floor],1.,sex,raster)
    at_ = {k:np.asarray(q["final"]) for k,q in report["joints"].items()}; neck = shapes["neck"]["own"][0]
    at_.update(chin=[0.,num["face"]["chin"]],neck=neck["b"],skull=neck["a"],waist=shapes["torso"]["own"][0]["b"]); at_["hip"] = (at_["hip_right"]+at_["hip_left"])/2
    hides = {v:relate.hiding(new,table,v,axes[v].get("facing",1)) for v in views}; inks = {}
    for (v,n),q in tints.items(): r,c = corners[v,n]; inks[v,n] = (slice(r,r+q.shape[0]),slice(c,c+q.shape[1])),q.astype(float),None
    sheet = solid.Views({v:axes[v] for v in views},new,hides,{v:{n for n in new if f"{v}/shape/{n}" in tables} for v in views},line,inks,borders,[n for n in new if table[relate.base(n)].get("skin") or n=="face"])
    b = place.Placer(sheet,table,shapes,at_,marks,1.,line,{n:min(1.,q["start"]*q["slimmest"]/q["final"]) for n,q in report["girth"].items()},{n:num["clearance"][relate.base(n)] for n in new if relate.base(n) in num["clearance"]},num["features"],tables); b.ends = {(v,n,key):(row,met) for v,n,key,row,met in told["ends"]}; b.columns,b.rims = columns,told["rims"]; b.chin_tip = told["chin_tip"]; b.brows = num["brows"]; b.lines = {n:{v:q["lines"] for v,q in num["parts"][relate.base(n)].items()} for n in new}; made = b.run(); save(out/"outlines.json",b.outlines()); unit = {n:b.unit_of(n) for n in made}
    layer = {n:0 if unit[n]=="body" else b.role(n)["layer"] for n in made}
    crossing = [f"{a} comes out of {b} by up to {d} px, over {s:.1%} of it" for a,b,s,d in b.crossing()]; problems = problems+crossing+[f"{n} could not be made: {why}" for n,why in b.failed.items()]
    if added: note["joints"] = "estimated: "+", ".join(added)
    note["posture"] = {k:f"{q} px more than the pose model can tell apart" for k,q in lean.items()} or "upright: left and right differ by less than the pose model can tell apart"
    if moved: note["wrists"] = {k:f"moved {q} px onto the line of the drawn hand" for k,q in moved.items()}
    for v in items:
        # An item stands on the floor beside the hand that takes it.
        got = place.item(tables,inks,v,names,1.,line)
        there = {relate.base(k.split(".")[0]) for k in made}; worn = sorted(set(got)&there); got = {n:k for n,k in got.items() if n not in there} # What the figure wears is built from the figure.
        if worn: b.notes.setdefault("items",{})[v] = "also worn on the figure, built from there: "+", ".join(worn)
        if not got: continue
        low = max(k["p"][:,1].max() for k in got.values()); wide = max(abs(k["p"][:,0]).max() for k in got.values()); said_ = [table[n]["hand"] for n in got if table[n].get("hand")]; which = said_[0] if said_ else told["closed_hand"]; hand = made.get(which,made.get("body_"+which))["p"]
        if not said_: note["undecided"] += [(n,"hand_R or hand_L") for n in got]
        for n in got: b.notes.setdefault(n,{})["hand"] = which+(": agent" if said_ else ": estimated, the hand that is drawn more closed")
        for n,k in got.items(): k["p"] = k["p"]+[(hand[:,0].min()-wide if which=="hand_R" else hand[:,0].max()+wide),floor-low,hand[:,2].mean()]; made[n] = k; unit[n] = table[n]["unit"]; layer[n] = max(layer.values())+1; k["bone"] = which
    bone = lambda n: dict(face="head",body_torso="chest",body_hips="pelvis",body_neck="neck").get(n) or ("head" if relate.base(n.removeprefix("body_"))=="ear" else n.removeprefix("body_"))
    bodies = [n for n in made if unit[n]=="body"]; tree = cKDTree(np.vstack([made[n]["p"] for n in bodies])); whose = np.repeat(np.arange(len(bodies)),[len(made[n]["p"]) for n in bodies])
    rows = {}
    for n,q in made.items():
        if unit[n]=="body": rows[n] = dict(shape="body",unit="body",bone=bone(n),layer=0,covers=[],host=None,spacing=q.get("step",1.)); continue
        # It moves with the bone that most of it lies next to, and covers the parts of the body it goes around.
        near = np.bincount(whose[tree.query(q["p"][::1+len(q["p"])//2000])[1]],minlength=len(bodies)); under = [k for k in b.within(n) if k in made and unit[k]!=unit[n]] if n in b.solids or table[relate.base(n.split(".")[0])]["shape"]=="flare" else []
        # It is one of those of the limb the part is worn on: an arm that hangs beside a skirt does not carry it.
        limb = dict(head=("head",),torso=("chest","pelvis","neck"),arm=("upper_arm","forearm","hand"),leg=("thigh","shin","foot")).get(table.get(relate.base(n.split(".")[0]),{}).get("on")); near = near if limb is None else np.where([bone(k).startswith(limb) for k in bodies],near,-1)
        grown = b.root_of(n) if table.get(relate.base(n.split(".")[0]),{}).get("shape")=="flare" else None # A plate goes along with what it grows from.
        rows[n] = dict(shape=table[relate.base(n.split(".")[0])]["shape"],unit=unit[n],bone=q.get("bone") or bone(bodies[int(near.argmax())]),layer=int(layer[n]),covers=under,host=q.get("host"),grows=grown if grown in made and grown!=n else None,spacing=q.get("step",1.),gap=float(b.gap_of(n)) if relate.base(n.split(".")[0]) in table and table[relate.base(n.split(".")[0])]["shape"]!="separate" else 0.)
    for n in rows:
        # Measured is what a view shows. What was mirrored, or has a place, a depth or a form that no view tells, is estimated in that respect; the notes say which.
        said_ = [str(v) for v in b.notes.get(n,{}).values()]; guessed = any("estimated" in v or "mirror image" in v for v in said_); told = any(v.startswith("measured") for v in said_)
        rows[n]["origin"] = "estimated" if guessed or n.startswith("body_") and not told else "measured"; rows[n]["estimated"] = sorted(k for k,v in b.notes.get(n,{}).items() if "estimated" in str(v) or "mirror image" in str(v)) or (["shape"] if n.startswith("body_") and not told else [])
    save(out/"placement.json",dict(floor=floor,parts=rows,axes=axes,table=table,decided=note,said=said,plan=b.plan(),joints=at_,body=body,report=report,problems=problems,notes=b.notes,line=line))
    np.savez(out/"surfaces.npz",**{f"{n}/{k}":made[n][k].astype(np.float32 if k!="f" else np.int32) for n in made for k in ("p","n","f","rgb")})
    for f in ("open.json","owners.png","views.npz"): (out/f).write_bytes((work/"measured"/f).read_bytes()) # The last check reads nothing older than this folder.
    for q in problems: print("NOTE",q)
    print("undecided:",note["undecided"]); print("said, but against the outlines:",[(a,b) for a,q in note["source"].items() for b,w in (q.get("in_front_of") or {}).items() if w=="agent, against the outlines"]," said of parts that do not touch, not used:",note["unused"]); print({n:(q["unit"],q["bone"],len(made[n]["p"])) for n,q in rows.items()})


def build(work, out, step):
    import build as splats
    print(splats.build(work/"placed",out,step))


def fit(source, wearer, out, units, keep):
    """The clothes of one character on the body of another. shared/fit.py gives them the size and the place for that body. Then they
    are layered again on it, from the inside out, so that nothing comes through. Only then splats are laid on them. The body of the wearer stays as it is. source, wearer: WORK folders that were placed."""
    import mesh
    from shared.fit import Body,Fit
    a,b = (read(w/"placed/placement.json") for w in (source,wearer)); faces = []
    for w,cfg in ((source,a),(wearer,b)):
        with np.load(w/"placed/surfaces.npz") as z: faces.append({n:{k:z[f"{n}/{k}"] for k in ("p","n","f","rgb")} for n in cfg["parts"]})
    def body(cfg, face):
        rows,at,q = {},0,[]
        for n,p in cfg["parts"].items():
            if p["unit"]!="body": continue
            k = mesh.lay({**{k:v.astype(float) for k,v in face[n].items() if k!="f"},"f":face[n]["f"].astype(int)},1.)[0]; rows[n] = dict(bone=p["bone"],start=at,stop=at+len(k)); at += len(k); q.append(k)
        q = np.vstack(q); return Body(np.c_[q[:,0],-q[:,2],cfg["floor"]-q[:,1]]/100,[0,cfg["floor"],100],rows)
    move = Fit(body(a,faces[0]),body(b,faces[1])); have = {q["unit"] for q in a["parts"].values()}-{"body"}; units = set(units) if units else have
    if units-have: raise SystemExit(f"{source.name} has no unit {', '.join(sorted(units-have))}. It has: {', '.join(sorted(have))}")
    own = {q["unit"] for q in b["parts"].values()}-{"body"}
    if set(keep)-own: raise SystemExit(f"{wearer.name} has no unit {', '.join(sorted(set(keep)-own))}. It has: {', '.join(sorted(own))}")
    parts = {n:q for n,q in b["parts"].items() if q["unit"] in {"body",*keep}}; got = {n:faces[1][n] for n in parts}; top = max(q["layer"] for q in parts.values())
    taken = {*parts,*(q["unit"] for q in parts.values())}; new = lambda n: n+"_"+source.name if n in taken else n; mine = {n for n,q in a["parts"].items() if q["unit"] in units}
    skin = [{n:face[n] for n,q in cfg["parts"].items() if q["unit"]=="body"} for cfg,face in ((a,faces[0]),(b,faces[1]))]; went = {}; problems = []
    def below(n):
        """The garments under this one: those further in that go around the same limb."""
        q = a["parts"][n]; inner = [k for k in mine if a["parts"][k]["layer"]<q["layer"] and a["parts"][k]["shape"]!="separate" and a["parts"][k]["host"] is None and (k in q["covers"] or set(a["parts"][k]["covers"])&set(q["covers"]))]
        return inner+[k for k in mine if a["parts"][k]["host"] in inner and a["parts"][k]["layer"]<q["layer"]] # What is fixed to a garment below lies below too.
    ready = {}
    def solid(which, k, size):
        """One thing that is worn or the part of a body, filled, on the body of the source or on the new one."""
        if (which,k,size) not in ready: ready[which,k,size] = mesh.filled((faces[0] if which=="own" else got)[k]["p"].astype(float),size)
        return ready[which,k,size]
    kept = [n for n,q in b["parts"].items() if q["unit"] in keep and q["shape"]!="separate"]
    for n in sorted(mine,key=lambda n:(a["parts"][n]["layer"],n)):
        q = a["parts"][n]; m = {k:v.astype(float if k!="f" else int) for k,v in faces[0][n].items()}
        # What is fixed to another part goes where that part goes, whichever limb is nearest to it.
        k = q; seen = {n}
        while k["host"] in a["parts"] and k["host"] not in seen: seen.add(k["host"]); k = a["parts"][k["host"]]
        chain = move.chain(k["bone"])
        if q["shape"]=="separate":
            # A thing that is held does not bend with the body. The place where it is held moves, and it keeps its form around that.
            hand = faces[0]["body_"+q["bone"]]["p"] if "body_"+q["bone"] in faces[0] else m["p"]; at = m["p"][np.linalg.norm(m["p"]-hand.mean(0),axis=1).argmin()]
            m["p"] = move.points(chain,at)[0]+(m["p"]-at)*move.scale(chain)
        else: m["p"] = move.points(chain,m["p"])
        m["n"] = mesh.facing(m["p"],m["f"]); home = next((k for k in (q["host"],q.get("grows")) if k in went),None)
        if home:
            # What is fixed to a garment goes along with it.
            from scipy.spatial import cKDTree
            at,shift = went[home]; m["p"] = m["p"]+shift[cKDTree(at).query(m["p"],k=8)[1]].mean(1)
        if q["covers"] and q["shape"]!="separate":
            # It keeps the room it had on its own body, up to the gap of its cloth. On the same body nothing moves.
            inner = below(n); first = m["p"]; size = q["spacing"]; home_ = faces[0][n]["p"].astype(float)
            def under(which, names, places): return mesh.Under([solid(which,k,size) for k in names],places,size)
            worn = [k for k in kept if set(b["parts"][k]["covers"])&set(q["covers"])]
            had = under("own",[k for k in skin[0] if k in q["covers"]]+inner,home_)(home_)[0]
            m,shift,left = mesh.over(m,had,under("new",[k for k in skin[1] if k in q["covers"]]+[new(k) for k in inner]+worn,first),max(q["gap"],size),move.scale(chain),size); went[n] = first,shift
            main = [k for k in inner if k in q["covers"] and a["parts"][k]["host"] is None and a["parts"][k]["shape"]!="attached"]
            if len(main)<len(inner):
                # A place that lay inside an ornament or a neighbour was not outside of everything. It still has to stay outside of what the garment goes around.
                rest = main; had = under("own",[k for k in skin[0] if k in q["covers"]]+rest,home_)(home_)[0]
                m,more,left_ = mesh.over(m,had,under("new",[k for k in skin[1] if k in q["covers"]]+[new(k) for k in rest]+worn,m["p"]),max(q["gap"],size),move.scale(chain),size); left = max(left,left_); went[n] = first,shift+more
            if left>size/2: problems.append(f"{new(n)}: something below still comes out by {left:.1f} px")
        m = mesh.refine(m,q["spacing"])
        there = lambda k: new(k) if k in mine else k
        parts[new(n)] = {**q,"unit":new(q["unit"]),"layer":q["layer"]+top,"covers":[there(k) for k in q["covers"] if there(k) in parts or k in mine],"host":there(q["host"]) if q["host"] and (q["host"] in mine or q["host"] in parts) else None,"origin":"estimated"}; got[new(n)] = m
    d = out/"placed"; d.mkdir(parents=True); save(d/"placement.json",dict(floor=b["floor"],parts=parts,fitted=dict(source=source.name,wearer=wearer.name,units=sorted(units),keep=sorted(keep)),problems=problems))
    np.savez(d/"surfaces.npz",**{f"{n}/{k}":got[n][k].astype(np.float32 if k!="f" else np.int32) for n in got for k in ("p","n","f","rgb")})
    build(out,out/"out",None)
    from shared.gaussian_preview import preview
    from shared.ply_io import read_ply
    raw = read_ply(out/"out/full/static.ply")[0]; preview(np.stack([raw[k] for k in raw.dtype.names],1).astype(np.float32),out/"out/preview.png",angles=(0,45,90,180))


def check(work, out):
    """The finished figure beside the drawing. It is read back from the files that were written."""
    import review
    import solid
    from shared.gaussian_preview import preview
    from shared.ply_io import read_ply
    cfg = read(work/"placed/placement.json"); floor = cfg["floor"]
    with np.load(work/"placed/views.npz") as z:
        new = z["names"].tolist(); views = [v for v in ("front","side","back") if f"{v}/owner" in z.files]; get = lambda k: {v:z[f"{v}/{k}"] for v in views}
        sheet = solid.Sheet(get("image"),get("owner"),new,cfg["axes"],get("hides"),get("alien")); sheet.drawn = get("drawn")
    made = {}
    for u in sorted({q["unit"] for q in cfg["parts"].values()}):
        for n,f in read(out/"units"/u/"unit.json")["files"].items():
            with np.load(out/"units"/u/f) as z: d = z["data"]
            made[n] = dict(p=np.c_[d[:,0]*100,floor-d[:,2]*100,-d[:,1]*100],n=np.c_[d[:,3],-d[:,5],-d[:,4]],rgb=np.clip((d[:,6:9]*.28209479+.5)*255,0,255),step=float(np.exp(d[0,10])*100/.8),host=cfg["parts"][n]["host"])
    b = place.Placer.__new__(place.Placer); b.sheet,b.roles,b.parts,b.line,b.step = sheet,cfg["table"],made,cfg["line"],1.; b.tables = {f"{v}/figure/all":sheet.owner[v]>0 for v in views}
    alone = [n for n in made if n in cfg["table"] and cfg["table"][n]["on"]=="prop"]; crown = min(q["p"][:,1].min() for n,q in made.items() if n not in alone); chin = cfg["joints"]["chin"][1]
    review.beside(sheet,made,out/"compare.png",None,2.,1.,alone); review.beside(sheet,made,out/"compare_head.png",(max(0,crown-5),chin+.35*(chin-crown)),4.,1.,alone)
    skull = made["face"]["p"][:,1]; review.bare_head([q for n,q in made.items() if cfg["parts"][n]["unit"]=="body"],(skull.min()-5,skull.max()+.35*np.ptp(skull)),out/"bare_head.png")
    raw = lambda f: (lambda q:np.stack([q[k] for k in q.dtype.names],1).astype(np.float32))(read_ply(f)[0])
    preview(raw(out/"full/static.ply"),out/"preview.png",angles=(0,45,90,180)); preview(raw(out/"units/body/static.ply"),out/"body.png",angles=(0,45,90,180))
    (out/"parts.png").write_bytes((work/"placed/owners.png").read_bytes()) # Which part every pixel was given to, those without a name as well.
    bad = cfg["problems"]+sum(read(work/"placed/open.json").values(),[])+review.compare(sheet,{n:q for n,q in made.items() if n not in alone},b,out,1.); tone = review.colors(sheet,{n:q for n,q in made.items() if n not in alone},b,out); save(out/"colors.json",tone)
    bad += [f"{v}: the color of {n} is off, {s:.0%} of it is plainly another color" for v,e in tone.items() for n,(_,_,s) in e.items() if s>review.SHARE]
    with np.load(work/"placed/surfaces.npz") as z: away = review.on_surface(made,{n:z[f"{n}/p"] for n in made})
    bad += [f"the splats of {n} lie up to {d:.1f} px off its surface" for n,d in away.items() if d>cfg["parts"][n]["spacing"]]; save(out/"check.json",bad); print("\n".join(["DIFFERENCES",*bad]) if bad else "no differences found")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="cmd",required=True); env = os.environ.get
    p = sub.add_parser("measure"); p.add_argument("work",type=Path)
    for name in ("draft","find"):
        p = sub.add_parser(name); p.add_argument("work",type=Path); p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
        p.add_argument("--comfy",type=Path,default=env("GS_COMFYUI_DIR")); p.add_argument("--comfy-python",default=env("GS_COMFYUI_PYTHON")); p.add_argument("--pose",type=Path,default=env("GS_POSE_DIR"))
    p = sub.add_parser("build"); p.add_argument("work",type=Path); p.add_argument("out",type=Path); p.add_argument("--step",type=float,help="lay at most one splat per cell of this many pixels. Without it every settled place gets one")
    p = sub.add_parser("place"); p.add_argument("work",type=Path)
    p = sub.add_parser("fit"); p.add_argument("source",type=Path,help="WORK of the character whose clothes are taken"); p.add_argument("wearer",type=Path,help="WORK of the character that puts them on"); p.add_argument("out",type=Path)
    p.add_argument("--units",nargs="*",default=[],help="which units to take. Without it all"); p.add_argument("--keep",nargs="*",default=[],help="which units of the wearer stay on, such as the hair")
    a = cli.parse_args()
    if a.cmd in ("draft","find"):
        if not (a.comfy and a.comfy_python and a.pose): raise SystemExit("give --comfy, --comfy-python and --pose")
        if a.cmd=="find": find(a.work.resolve(),Path(a.comfy).resolve(),a.comfy_python,a.device)
        else: draft(a.work.resolve(),Path(a.comfy).resolve(),a.comfy_python,Path(a.pose).resolve(),a.device)
    elif a.cmd=="fit": fit(a.source.resolve(),a.wearer.resolve(),a.out.resolve(),a.units,a.keep)
    elif a.cmd=="measure": current(a.work.resolve()); measure(a.work.resolve()); save(a.work.resolve()/"measured/inputs.json",made_of(a.work.resolve()/"measured",inputs_of(a.work.resolve(),"measured")))
    elif a.cmd=="place": current(a.work.resolve(),"measured"); settle(a.work.resolve()); save(a.work.resolve()/"placed/inputs.json",made_of(a.work.resolve()/"placed",inputs_of(a.work.resolve(),"placed")))
    else: current(a.work.resolve(),"measured","placed"); build(a.work.resolve(),a.out.resolve(),a.step); attempt(a.work.resolve(),a.out.resolve()); check(a.work.resolve(),a.out.resolve())
