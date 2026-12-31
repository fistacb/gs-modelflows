"""Everything that is measured: from the drawing, the answers of the local models and those of the agent to WORK/measured. Nothing is placed here."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import agent
import assign
import draft as drafts
import figures
import gauge as tool
import joints
import label
import relate
import shapes
import sheet as drawn_sheet
import solid
from names import bands_of,base,brims,further_in,gaps,inside
from schema import read,save,stored
from solid import VIEWS

HERE = Path(__file__).resolve().parent
EIGHT = np.ones((3,3)) # Pixels that touch at a corner hang together.
BODY = dict(head="face",neck="neck",hand="hand",ear="ear",eye="face") # What the scripts call the parts of the body. An eye belongs to the face. All other parts keep the id the agent gave them.


def lumps(mask, touching=None):
    """The connected pieces of a mask: a number for every pixel, and per piece its size and the radius of the largest disc inside it. Number 0 is what lies outside."""
    lab,c = nd.label(mask,touching); return lab,np.bincount(lab[mask],minlength=c+1),nd.maximum(nd.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1],lab,np.arange(c+1))


def named(parts):
    """{id: name inside the scripts}, and the parts that own pixels. A pattern belongs to its part, an eye to the face."""
    to = {q["id"]:BODY.get(q.get("shape"),q["id"]) for q in parts}; to.update({q["id"]:to[q["pattern_of"]] for q in parts if "pattern_of" in q})
    own = [dict(q,id=to[q["id"]]) for q in parts if "pattern_of" not in q and q["shape"]!="eye"]; names = [q["id"] for q in own]
    if len(set(names))<len(names): raise SystemExit("parts.json: head, neck, hand and ear are one part each, with the regions of both sides")
    if "face" not in names: raise SystemExit("parts.json: no part has the shape head")
    return to,own


def regions_of(info, cfg):
    """{view: its regions}, and the view that every figure of the sheet shows."""
    of = {k:"item" for k in cfg["figures"]}|{k:v for v,k in info["views"].items()}; out = {}
    for k in cfg["figures"]: out.setdefault(of[k],[]).extend(q["id"] for q in info["regions"][k])
    return out,of


def call(python, script, *args, paths=()):
    env = dict(os.environ,PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=os.pathsep.join(filter(None,[*map(str,paths),os.environ.get("PYTHONPATH")])))
    subprocess.run([str(python),str(HERE/script),*map(str,args)],check=True,env=env)


def find(work, comfy, python, device):
    """Looks once more, enlarged, for what the draft left inside a larger region: the parts with the field inside."""
    src = work/"draft"; info = read(src/"regions.json"); cfg = read(src/"figures.json"); regions,of = regions_of(info,cfg)
    if (src/"again/found.json").exists(): raise SystemExit("this was looked for already. It is done once")
    parts = agent.read_parts(work/"parts.json",regions); plan = {}
    for k in cfg["figures"]:
        groups = {}; zooms = []; ids = [q["id"] for q in info["regions"][k]]
        with np.load(src/f"{k}.npz") as z: owner = z["owner"]
        for q in parts: groups.setdefault(tuple(sorted(q.get("inside",{}).get(of[k],()))),set()).add(q.get("word"))
        for r,words in ((r,words) for rs,words in groups.items() for r in rs): # Things on two boots are looked for on each of them, as large as possible.
            y,x = np.nonzero(owner==1+ids.index(r)); edge = round(.1*max(np.ptp(x),np.ptp(y)))
            zooms.append(dict(box=[max(0,int(x.min())-edge),max(0,int(y.min())-edge),min(owner.shape[1],int(x.max())+1+edge),min(owner.shape[0],int(y.max())+1+edge)],around=[r],words=sorted(words)))
        plan[k] = dict(whole=[],zooms=zooms)
    save(src/"again.json",plan); call(python,"sam3_words.py",src/"figures.json",src/"again.json",src/"again","--comfy",comfy,"--device",device)


def found_inside(src, k, v, parts, got, solid_):
    """{part: mask} of what the second search found. An answer that is only the thing around it does not count."""
    if not (src/"again/found.json").exists(): return {}
    rows,bits = label.masks_of(src/"again",k); masks = np.unpackbits(bits,axis=2,count=solid_.shape[1]).astype(bool)&solid_; out = {}
    for q,r in ((q,r) for q in parts for r in q.get("inside",{}).get(v,[])):
        i = np.flatnonzero([w["scope"]==r for w in rows]); past = got[r]|(q.get("shape","attached")=="attached") # What is attached may reach past the larger thing.
        for j in label.named([rows[j] for j in i],masks[i],[q["word"]],got[r]): out[q["id"]] = out.get(q["id"],False)|masks[i[j]]&past
    return out


def closed(solid_, cell):
    """A glint as light as the paper is no gap. What the figure encloses and is thinner than one answer of SAM 3 is drawn."""
    lab,_,deep = lumps(np.pad(~solid_,1,constant_values=True)); thin = deep<cell/2; thin[[0,lab[0,0]]] = False; return solid_|thin[lab][1:-1,1:-1]


def edges_inside(o, body, host, mine, cell):
    """A thin rest of the larger region along what was found in it is the edge of what was found. o is changed: every such piece goes to what surrounds it most, the larger region or one of the parts in it."""
    lab,size,deep = lumps((o==host)&body,EIGHT); main = (lab==size.argmax())&(lab>0); small = np.setdiff1d(np.flatnonzero((deep<2*cell)&(size>0)),size.argmax())
    # The drawn outline may still hang together with the larger region. There it is thinner than one answer of SAM 3.
    core = solid.opened(main,cell); rim,_ = nd.label(main&~core,EIGHT); beside = np.unique(rim[nd.binary_dilation(core,EIGHT)&(rim>0)]); who = np.array([host,*mine])
    for m in [*(lab==i for i in small),*(rim==i for i in beside)]: o[m] = who[np.bincount(o[nd.binary_dilation(m,EIGHT)&~m],minlength=who.max()+1)[who].argmax()]


def figure_of(k, src, im, fg, cfg, info, view, parts, own, to, of_region, floor):
    """One figure of the sheet: its pixels, each with the part it shows. Rows are counted from the same place in every view: the floor."""
    names = [q["id"] for q in own]; number = {n:i+1 for i,n in enumerate(names)}; v = view[k]; l,t,r,b = cfg[k]["crop"]; pic = im.crop((l,t,r,b)); cell = max(pic.size)/288; solid_ = closed(fg[t:b,l:r],cell)
    with np.load(src/f"{k}.npz") as z: first = z["owner"]
    got = {q["id"]:first==i+1 for i,q in enumerate(info["regions"][k])}; again = sorted(found_inside(src,k,v,parts,got,solid_).items(),key=lambda q:-q[1].sum()); found = [(of_region[v,q],m,None) for q,m in got.items() if (v,q) in of_region]+[(to[n],m,None) for n,m in again]; o = np.zeros(first.shape,int)
    drawn = np.zeros((len(names)+1,*o.shape),bool)
    for n,m,_ in found: o[m] = number[n]; drawn[number[n]] |= m # The smaller of two lies in front: a star on a band on a hat.
    held = {}
    for n,r_ in ((q["id"],r_) for q in own for r_ in q.get("inside",{}).get(v,[]) if (v,r_) in of_region): held.setdefault(r_,[]).append(number[n])
    for r_,mine in held.items(): edges_inside(o,got[r_],number[of_region[v,r_]],mine,cell)
    o,alien = assign.owners(pic,o,solid_,len(names),cell,np.flatnonzero([False,*(q["shape"] in shapes.PARTED for q in own)])); far = np.zeros(o.shape,bool); eyes = [got[r_] for q in parts for r_ in q["regions"].get(v,[]) if q.get("shape")=="eye"]
    if v=="side":
        said = {number[q["id"]]:np.any([far,*(got[r_] for r_ in rs)],0) for q in own for rs in q.get("far",{}).values()} # What was found inside of a larger region is not far.
        far = label.far_limbs({i:(m,drawn[i]&~m) for i,m in said.items()},o,assign.ink(pic,solid_)>.5)
    lift = t+dict(item=cfg[k]["box"][3]).get(v,floor)-cfg[k]["box"][3]; y = np.arange(im.height)-lift; ok = (y>=0)&(y<len(o))
    def shift(q, fill): out = np.full((im.height,*q.shape[1:]),fill,q.dtype); out[ok] = q[y[ok]]; return out
    return dict(item=k).get(v,v),dict(owner=shift(o,0),far=shift(far,False),alien=shift(alien,False),eye=shift(np.any([np.zeros(o.shape,bool),*eyes],0),False),image=shift(np.asarray(pic),255),left=l,
                                      eyes=[[float(x.mean()+.5),float(q.mean()+.5+lift)] for q,x in map(np.nonzero,eyes)])


def measure(work):
    """From the draft and the parts the agent named to measured/: one owner per pixel, and every number the pixels show."""
    src = work/"draft"; out = work/"measured"; out.mkdir(exist_ok=True); info,cfg = read(src/"regions.json"),read(src/"figures.json"); regions,view = regions_of(info,cfg)
    parts = agent.read_parts(work/"parts.json",regions); to,own = named(parts); of_region = {(v,r):to[q["id"]] for q in parts for v,rs in q["regions"].items() for r in rs}
    unnamed = [(v,r) for v,rs in regions.items() for r in rs if (v,r) not in of_region] # The agent is asked for these: see divide.
    names = [q["id"] for q in own]; kind = {q["id"]:q["shape"] for q in own}; ids = lambda group: [i+1 for i,n in enumerate(names) if kind[n] in group]
    im = Image.open(src/"sheet.png").convert("RGB"); fg,_,_ = figures.foreground(im); floor = cfg[info["views"]["front"]]["box"][3]
    with ThreadPoolExecutor() as many: data = dict(many.map(lambda k: figure_of(k,src,im,fg,cfg,info,view,parts,own,to,of_region,floor),cfg["figures"])) # The figures do not depend on each other.
    seen = [v for v in VIEWS if v in data]; front = data["front"]; image = {v:data[v]["image"] for v in seen}; axes = joints.origins({v:data[v]["owner"]>0 for v in seen}); pts = {k:[p[0]-front["left"],p[1],p[2]] for k,p in read(src/"points/landmarks.json")["points"].items()}
    for v in {"side"}&axes.keys():
        # The face looks away from the middle of the head.
        o = data[v]["owner"]; m = o==names.index("face")+1; axes[v]["facing"] = int(np.copysign(1,np.nonzero(m)[1].mean()-np.nonzero((o>0)&m.any(1)[:,None])[1].mean()))
    sheet = lambda: drawn_sheet.Sheet(image,{v:data[v]["owner"] for v in seen},names,axes,np.zeros((len(names),)*2,bool)); line = line_width(sheet()); reach = 2*max(front["image"].shape[:2])/288; hair = ids({"strand"}); skin = ids({"head"})
    face_points = lambda q: [pts[k][:2] for k in (f"face0_{i}" for i in q) if k in pts]
    # Where a brow runs is read first: it is drawn through hair and skin alike, and is no strand.
    brows = {k:tool.follow(front["image"],np.isin(front["owner"],hair+skin),face_points(tool.FACE[k]),line,reach) for k in ("brow_right","brow_left")}; path = np.zeros(front["owner"].shape,bool)
    for q in filter(None,brows.values()): x,y = np.array(q).T; path[y,x] = True
    path = nd.binary_dilation(path,iterations=int(np.ceil(line/2)))
    for i in hair: front["owner"] = np.where(path,front["owner"],tool.hair_and_skin(front["image"],np.where(path,0,front["owner"]),skin[0],i,front["eye"],line))
    flat = sheet(); flat.line = line; owner = flat.owner; edges = {v:tool.overlaps(o) for v,o in owner.items()}
    drawn = {v:tool.marks(image[v],owner[v]==skin[0],line) for v in seen if flat.seen(v,"face")}
    for v,q in ((v,q) for v,qs in drawn.items() for q in qs): q["iris"] = tool.iris(image[v],q["box"])
    features = {k:tool.one_feature([tool.nearest(drawn["front"],p,reach) for p in face_points(tool.FACE[k])]) for k in ("eye_right","eye_left","nose","mouth")}
    # The joints: those the pose model did not find are estimated, both sides are brought to the posture it can really tell, and the wrists to the drawn hands.
    middle = axes["front"]["origin"]; tags = read(src/"tags.json"); said = dict(male=max(q.get("1boy",0) for q in tags.values()),female=max(q.get("1girl",0) for q in tags.values()),neutral=drafts.SAID); sex = max(said,key=said.get)
    body = {k:list(q) for k,q in pts.items()}; unit = joints.raster(body); added = joints.complete(body,owner["front"],names,middle,sex); body = {k:[q[0]-middle,*q[1:]] for k,q in body.items()}; lean = joints.upright(body,unit); moved = joints.drawn_wrists(owner["front"],names,kind,body,middle)
    left = {f"{v}/left/{k}":q for v,turn in dict(front=1,back=-1).items() if v in seen for k,q in joints.left_of(owner[v].shape,body,axes[v]["origin"],turn).items()}
    save(out/"joints.json",dict(points=body,raster=unit,build=sex,estimated=added,lean=lean,wrists=moved))
    save(out/"measurements.json",dict(line=line,hairline={v:tool.border(o,hair,skin) for v,o in owner.items()},floor=floor,axes=axes,marks=drawn,features=features,brows=brows))
    save(out/"parts.json",own); save(out/"called.json",{k:v for k,v in to.items() if k!=v}); save(out/"inferred.json",dict(points=pts,eyes={v:data[v]["eyes"] for v in seen},tags=tags))
    save(out/"overlaps.json",{v:dict(contacts=[[*k,*q] for k,q in e["contacts"].items()],around=e["around"]) for v,e in edges.items()})
    np.savez_compressed(out/"regions.npz",**{f"{v}/{k}":q[k] for v,q in data.items() for k in ("owner","far","alien","image")},**left,
                        **{f"{v}/groove/{n}":tool.grooves(image[v],owner[v]==flat.id[n],line) for v in seen for n in names if kind[n] in shapes.GROOVES and flat.seen(v,n)})
    label.picture({v:Image.fromarray(q["image"]) for v,q in data.items()},{v:q["owner"] for v,q in data.items()},names,out/"owners.png")
    left_open = dict(not_found=[f"{q['id']} was not found in the {v} view" for q in parts for v in q.get("inside",{}) if not flat.seen(v,to[q["id"]])]); save(out/"open.json",left_open)
    for q in sum(left_open.values(),[]): print("NOTE",q+". Name the region, or ask before leaving it out")
    divide(work,unnamed); print({n:sorted(v for v in seen if flat.seen(v,n)) for n in names})


def draft(work, comfy, python, pose, device):
    """Everything the local models say about the drawing, and the numbered regions an agent looks at. No garment is known here."""
    extra = sorted({q.name for q in work.iterdir()}-{"sheet.png","draft"})
    if extra: raise SystemExit("WORK may hold nothing but sheet.png before the draft. Found: "+", ".join(extra))
    out = work/"draft"; out.mkdir(exist_ok=True); sheet = out/"sheet.png"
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
    once("words.json",lambda: save(out/"words.json",{k:dict(whole=w,zooms=[]) for k,w in drafts.words(tags,views,items).items()}))
    save(out/"views.json",dict(sheet="sheet.png",frame=[(f["box"][0]+f["box"][2])/2,f["box"][3],f["box"][3]-f["box"][1]],front=dict(crop=f["crop"])))
    once("points/landmarks.json",lambda: call(sys.executable,"landmarks.py",out/"views.json",out/"points","--runtime",pose/"vision_runtime","--device",device,paths=[pose/n for n in ("vision_runtime","pose_lib","face_lib")]))
    once("found/found.json",lambda: call(python,"sam3_words.py",out/"figures.json",out/"words.json",out/"found","--comfy",comfy,"--device",device))
    im = Image.open(sheet).convert("RGB"); fg,_,_ = figures.foreground(im); table = {}
    for k in cfg["figures"]:
        l,t,r,b = cfg[k]["crop"]; pic = im.crop((l,t,r,b)); rows,bits = label.masks_of(out/"found",k)
        owner,table[k] = drafts.regions(rows,np.unpackbits(bits,axis=2,count=r-l).astype(bool),fg[t:b,l:r],max(pic.size)/288) # SAM 3 answers with 288 cells along a picture.
        np.savez_compressed(out/f"{k}.npz",owner=owner); drafts.picture(pic,owner,table[k],out/f"{k}.png")
    save(out/"regions.json",dict(views=views,items=items,regions=table))


def line_width(sheet):
    """How wide the dark outline is: from the figure's border inward until the color is halfway between the line and the surface."""
    o = sheet.owner["front"]>0; d = nd.distance_transform_edt(o); g = sheet.image["front"].mean(-1); level = np.array([np.median(g[(d>k)&(d<=k+1)]) for k in range(8)])
    past = np.flatnonzero(level>(np.median(level[5:])+level[:4].min())/2); return float([*past[past>=level[:4].argmin()],3][0])


def marks_of(drawn, eyes, axes, line, views):
    """Where the pose model and the drawing agree on an eye, and every mark in the face, in the coordinates of the body."""
    marks = {}
    for v in views:
        across = lambda xs: sorted((x-axes[v]["origin"])*axes[v].get("facing",1) for x in xs); of = drawn.get(v,[]); hit = [*filter(None,(tool.nearest(of,e,line+1) for e in eyes[v]))]
        marks[v] = dict(eye=[[*across([q["at"][0]]),q["at"][1]] for q in hit],marks=[dict(rows=q["box"][1::2],z=across(q["box"][::2])) for q in of],
                        span=[dict(y=q["at"][1],rows=q["box"][1::2],eye=across(q["box"][::2]),iris=across(q["iris"]) if q["iris"] else None) for q in hit]) # Both ends of every eye and of its iris.
    return marks


def divide(work, unnamed):
    """The last step of measuring: arms and legs become a right and a left part, the rows of the near arm at the side get the heights of the
    front view, and what lies beyond the ends of every part is counted. Which limb a part belongs to comes from the joints and the borders.
    unnamed: (view, region) of the draft that no part names. For these, and for every other answer that is missing, it stops once and names them all."""
    src = work/"measured"; num,parts,found = (read(src/f) for f in ("measurements.json","parts.json","joints.json")); names = [q["id"] for q in parts]; axes,line = num["axes"],num["line"]
    data = stored(src/"regions.npz"); by_view = lambda kind,names: {v:data[kind][v,""] for v in names}; views = [v for v in VIEWS if (v,"") in data["owner"]]; items = [v for v,_ in data["owner"] if v not in VIEWS]; facing = axes.get("side",{}).get("facing",-1)
    pixels,drawn,alien = (by_view(k,views) for k in ("owner","image","alien")); left = {}
    for (v,k),q in data["left"].items(): left.setdefault(v,{})[k] = q
    seen = {v:dict(owner=pixels[v],contacts={(a,b):q for a,b,*q in e["contacts"]},around=[tuple(q) for q in e["around"]]) for v,e in read(src/"overlaps.json").items()}; said = {}
    if (work/"relations.json").exists(): said = agent.read_relations(work/"relations.json",names,read(src/"called.json"))
    table,note = relate.describe(parts,seen,{k:[p[0]+axes["front"]["origin"],*p[1:]] for k,p in found["points"].items()},said); row = lambda n: table[base(n)]; hides = lambda names: {v:relate.hiding(names,table,v,axes[v].get("facing",1)) for v in views}
    for a,b in note["undecided"]: print(f"NOTE look at the drawing and write in relations.json whether {a} or {b} is in front (in_front_of), or that neither is (next_to)")
    # What the figure holds needs a hand: every separate thing, and what is drawn only beside the figure and nothing is said of.
    drawn_in = lambda pictures: {names[i-1] for o in pictures for i in np.unique(o) if i}; alone = drawn_in(data["owner"][v,""] for v in items)-drawn_in(pixels.values()); loose = [n for n in names if table[n]["shape"]=="separate" and not table[n]["hand"] or n in alone and n not in note["unfixed"] and not said.get(n,{}).get("attached_to")]
    asked = [*(f"parts.json: no part names the region {r} in {v}. Write it into regions of the part that it shows" for v,r in unnamed),*(f"relations.json: write in attached_to of {n} the id of the part that it is fixed to" for n in note["unfixed"]),
             *(f"relations.json: write in attached_to of {n} the hand that holds it, hand_R or hand_L" for n in loose)]
    if asked: raise SystemExit("\n".join(asked))
    over_ = {(names.index(a)+1,names.index(b)+1) for a in names for b in {*table[a]["meets"]}&{*further_in(a,table)}}; num["clearance"] = {}
    for i,q in (k for v in views for k in tool.clearance(pixels[v],over_,line).items()): num["clearance"][names[i-1]] = min(q,num["clearance"].get(names[i-1],q))
    # Where a part begins and ends depends on what hides it, so it is measured with the one order of the parts that also places them.
    flat = drawn_sheet.Sheet(drawn,pixels,names,axes,hides(names),alien); flat.line = line; brims(flat,table); each = {n:{} for n in names}; shown = [(v,n) for v in views for n in names if flat.seen(v,n)]; halves = {(v,n):tool.other_half(flat,v,n,line) for v,n in shown if table[n]["shape"]=="wrap"}
    for v,n in shown: each[n][v] = dict(rows=tool.rows(flat,v,n),ends=tool.ends(flat,v,n),color=tool.color(flat,v,n,line),lines=tool.lines(flat,v,n,halves.get((v,n))))
    num.update(face=tool.face_lines(flat),parts=each,missing=tool.missing(flat,each),back_differs=tool.differs(each)); save(src/"measurements.json",num)
    # An item that has no picture of its own is built where the figure holds it.
    apart = {names[i-1] for v in items for i in np.unique(data["owner"][v,""]) if i}; gone = {n for n in names if table[n]["on"]=="prop"}&(apart|{*names}-{n for _,n in shown})
    figure = [n for n in names if n not in gone]; back = np.zeros(len(names)+1,int); back[[names.index(n)+1 for n in figure]] = np.arange(len(figure))+1
    owner,new = relate.split({v:back[o] for v,o in pixels.items()},figure,table,left,facing,data["far"].get(("side",""))); image = dict(drawn)
    for v in {"side"}&owner.keys(): owner[v],image[v],alien[v] = relate.level(owner,image[v],alien[v],new,table,facing)
    behind = hides(new); sheet = drawn_sheet.Sheet(image,owner,new,axes,behind,alien); brims(sheet,table); bare = {n for n in new if row(n).get("skin")}; sheet.skin = [n for n in new if n in bare|{"face"}]; shape = lambda n: row(n)["shape"]
    shown = [(v,n) for v in views for n in new if sheet.seen(v,n)]
    with ThreadPoolExecutor() as many: tints = dict(zip(shown,many.map(lambda q: sheet.ink(*q,line),shown)))
    groups = {n:[n,*bands_of(new,table,n)] for n in new if shape(n)=="closed"} # A closed shape is read together with the bands around it.
    def inner(n): further = further_in(base(n),table); ok = bare|{k for k in {*inside(n,new,table),"face"} if base(k) in further}; return [k for k in new if k in ok]
    tables = tool.tables(sheet,shape,line,[q["box"] for q in num["features"].values() if q],num["brows"],{n:inner(n) for n in new if row(n).get("open") or n in groups},sheet.skin,{(v,n):q for (v,k),q in data.get("groove",{}).items() for n in new if base(n)==k})
    for n,whole in groups.items():
        rows = {v:np.flatnonzero(np.isin(o,[sheet.id[k] for k in whole]).any(1)) for v,o in owner.items()}; low = max(int(y) for q in rows.values() for y in q[-1:]); tables.update({f"{v}/strips/{n}":tool.strips(sheet,v,whole,low) for v,q in rows.items() if len(q)})
    # Every step in an outline is the cloth and the air under it. The least of them comes closest to the cloth alone. Where the drawing shows no cloth edge over what it covers: the thinnest thing it shows, its line. It is no less than a pixel.
    gap = max(min((num["clearance"][base(n)] for n in new if base(n) in num["clearance"]),default=line),1.); around = np.array([np.isin(new,inside(n,new,table)) for n in new]); most = {n:max(q,key=lambda q:tables[f"{q[0]}/shape/{q[1]}"].sum()) for n in new for q in [solid.views_of(sheet,n)] if q} # The view that shows most pixels of a part, of views that show as many the first.
    tables.update({f"{v}/over/{n}":tool.layers_over(sheet,v,n,around,gaps(new,table,gap),{k:row(k)["layer"] for k in new}) for v,n in shown})
    told = {v:[n for n in new if sheet.seen(v,n)] for v in views} # Which parts every view shows.
    for v in items:
        # Something drawn once, on its own.
        o = data["owner"][v,""]; alone = drawn_sheet.Sheet({"front":data["image"][v,""]},{"front":o},names,{"front":dict(origin=float(np.nonzero(o)[1].mean()))},np.zeros((len(names),)*2,bool)); tables[f"{v}/origin/all"] = np.array(alone.axes["front"]["origin"])
        told[v] = [n for n in names if alone.seen("front",n)]
        for n in told[v]: own = o==alone.id[n]; tables[f"{v}/shape/{n}"],tables[f"{v}/round/{n}"] = own,solid.swell(own); tints[v,n] = alone.ink("front",n,line)
    save(src/"described.json",dict(runs=relate.table_of(owner,new,table,axes),table=table,note=note,said=said,names=new,shown=told,hides=behind,holds=relate.holds(new,table,sheet.grown),hosts=relate.hosts(sheet,table),most=most,gap=gap,marks=marks_of(num["marks"],read(src/"inferred.json")["eyes"],axes,line,views),chin_tip=tool.tip(owner["front"]==sheet.id["face"]),ends=[[*k,y,met] for k,(y,met) in tool.beyond(sheet,line,[n for n in new if shape(n)=="attached"]).items()]))
    np.savez_compressed(src/"tables.npz",**tables)
    # For the last check only: the drawing and the regions that the finished figure is compared with.
    np.savez_compressed(src/"views.npz",names=np.array(new),**{f"{v}/{k}":q[v] for k,q in dict(owner=owner,image=image,drawn=drawn,alien=alien,hides=behind).items() for v in views})
    np.savez_compressed(src/"figure.npz",**{f"{v}/{k}/{n}":a for (v,n),(box,full,sure) in tints.items() for k,a in dict(tint=full.astype(np.float32),sure=sure.astype(np.float32),corner=np.array([q.start for q in box])).items()},
                        **{f"{v}/border/{n}":drawn_sheet.borders(sheet,v,n) for v,n in shown},**{f"{v}/columns/{'+'.join(g)}":tool.columns(sheet,v,g) for g in [*([n] for n in new),*groups.values()] for v in views if any(sheet.seen(v,n) for n in g)})
