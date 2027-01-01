"""The second stage: from the pieces of measured/ and the answers of the agent to WORK/inferred: which part every pixel shows, every size of every part, what the parts are to each other, and the whole body, also where nothing shows of it.

The drawing itself is not opened here. The agent only chooses names and relations; the rules for all the rest are the same for every drawing. An answer that is missing is never guessed: all of them are named together, and nothing goes on."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import agent
import assign
import body as body_
import gauge as tool
import joints
import label
import relate
import shapes
import sheet as drawn_sheet
import solid
from names import bands_of,base,brims,further_in,gaps,inside
import schema
from schema import read,save,stop,stored
from solid import VIEWS

BODY = dict(head="face",neck="neck",hand="hand",ear="ear",eye="face") # What the scripts call the parts of the body. An eye belongs to the face. All other parts keep the id the agent gave them.


def named(parts):
    """{id: name inside the scripts}, and the parts that own pixels. A pattern belongs to its part, an eye to the face."""
    to = {q["id"]:BODY.get(q.get("shape"),q["id"]) for q in parts}; to.update({q["id"]:to[q["pattern_of"]] for q in parts if "pattern_of" in q})
    own = [dict(q,id=to[q["id"]]) for q in parts if "pattern_of" not in q and q["shape"]!="eye"]; names = [q["id"] for q in own]
    if len(set(names))<len(names): raise SystemExit("parts.json: head, neck, hand and ear are one part each, with the regions of both sides")
    if "face" not in names: raise SystemExit("parts.json: no part has the shape head")
    return to,own


def names_in(info, told, cfg):
    """{view: its regions}, {view: its pieces}, and the view that every figure of the sheet shows."""
    of = {k:"item" for k in cfg["figures"]}|{k:v for v,k in info["views"].items()}; regions,pieces = {},{}
    for k in cfg["figures"]: regions.setdefault(of[k],[]).extend(q["id"] for q in info["regions"][k]); pieces.setdefault(of[k],[]).extend(q["id"] for q in told["figures"][k]["pieces"])
    return regions,pieces,of


def unnamed(parts, regions, pieces):
    """A question for every region that no part names, with those of its pieces that no part names either. Where parts name all of its pieces, nothing is left to ask."""
    named = {(v,r) for q in parts for v,rs in q["regions"].items() for r in rs}; out = []
    for v,r in ((v,r) for v,rs in regions.items() for r in rs if (v,r) not in named):
        own = [p for p in pieces[v] if p.split(".")[0]==r]; left = [p for p in own if (v,p) not in named]
        if left or not own: out.append(f"parts.json: no part names the region {r} in {v}"+f". Left of it: {', '.join(left)}"*bool(left)+". Write the region, or each of these pieces, into regions of the part that it shows")
    return out


def check_answers(asked,note,loose):
    stop([*asked,
          *(f"relations.json: specify which of {a} and {b} is in front (in_front_of), or that neither is (next_to)" for a,b in note["undecided"]),
          *(f"relations.json: {a} in front of {b} contradicts the other relations. Correct the order" for a,b in note["contradicting"]),
          *(f"relations.json: write in attached_to of {n} the id of the part that it is fixed to" for n in note["unfixed"]),
          *(f"relations.json: write in attached_to of {n} the hand that holds it, hand_R or hand_L" for n in loose)])


def figure_of(q, told, ids, cfg, v, parts, own, to, floor, height):
    """One figure of the sheet: its pixels, each with the part it shows. Rows are counted from the same place in every view: the floor.
    q: the tables of the figure in pieces.npz. told: its pieces, with their sizes. ids: its regions. v: the view it shows. height: of the whole sheet.
    What an answer names by the number of a piece, and every piece that is larger than the error of SAM 3, shows what the answer says. The rest is decided by place and color."""
    number = {n["id"]:i+1 for i,n in enumerate(own)}; region,piece,solid_,pic = (q[k] for k in ("region","piece","solid","image")); cell = told["cell"]; cut = [p["id"] for p in told["pieces"]]; row = {r:i+1 for i,p in enumerate(parts) for r in p["regions"].get(v,[])}
    by_region,by_piece = (np.array([0,*(row.get(r,0) for r in k)]) for k in (ids,cut)); wide = np.array([0.,*(p["radius"] for p in told["pieces"])])>cell
    said = np.where(by_piece[piece]>0,by_piece[piece],by_region[region])
    for r in np.unique(region[by_piece[piece]>0]):
        m = (region==r)&(piece>0)
        if m.any(): j,i = nd.distance_transform_edt(~m,return_indices=True)[1]; fill = (region==r)&(piece==0); said[fill] = said[j[fill],i[fill]]
    first = np.array([0,*(number[to[p["id"]]] for p in parts)])[said]
    held = ((by_piece>0)|wide)[piece]&(piece>0)&(first>0); at = lambda rs: np.isin(region,[i+1 for i,r in enumerate(ids) if r in rs])|np.isin(piece,[i+1 for i,p in enumerate(cut) if p in rs]) # Which pixels these numbers name.
    parted = np.flatnonzero([False,*(p["shape"] in shapes.PARTED for p in own)]); o,alien = assign.owners(pic,first,solid_,len(own),cell,parted,held); far = np.zeros(o.shape,bool)
    alien = alien|solid_&~q["drawn"]&np.isin(o,parted) # Through a parted shape the paper shows, and the paper has no color of the part.
    eyes = [m for i,p in enumerate(parts) if p.get("shape")=="eye" for r in p["regions"].get(v,[]) for m in [at([r])&(said==i+1)] if m.any()]
    if v=="side":
        ends = {number[p["id"]]:at([r for rs in p.get("far",{}).values() for r in rs])&(first==number[p["id"]]) for p in own if p.get("far")}
        far = label.far_limbs({i:(m,(first==i)&~m) for i,m in ends.items()},o,assign.ink(pic,solid_)>.5)
    lift = cfg["crop"][1]+dict(item=cfg["box"][3]).get(v,floor)-cfg["box"][3]; y = np.arange(height)-lift; ok = (y>=0)&(y<len(o))
    def shift(k, fill): out = np.full((height,*k.shape[1:]),fill,k.dtype); out[ok] = k[y[ok]]; return out
    return dict(owner=shift(o,0),far=shift(far,False),alien=shift(alien,False),held=shift(held,False),eye=shift(np.any([np.zeros(o.shape,bool),*eyes],0),False),profiles=shift(q["profiles"],0),offsets=q["offsets"],image=shift(pic,255),left=cfg["crop"][0],
                eyes=[[float(x.mean()+.5),float(k.mean()+.5+lift)] for k,x in map(np.nonzero,eyes)])


def marks_of(drawn, eyes, axes, line, views):
    """Where the pose model and the drawing agree on an eye, and every mark in the face, in the coordinates of the body."""
    marks = {}
    for v in views:
        across = lambda xs: sorted((x-axes[v]["origin"])*axes[v].get("facing",1) for x in xs); of = drawn.get(v,[]); hit = [*{id(q):q for q in (tool.nearest(of,e,line+1) for e in eyes[v]) if q}.values()] # Several pieces of one eye meet the same mark.
        marks[v] = dict(eye=[[*across([q["at"][0]]),q["at"][1]] for q in hit],marks=[dict(rows=q["box"][1::2],z=across(q["box"][::2])) for q in of],
                        span=[dict(y=q["at"][1],rows=q["box"][1::2],eye=across(q["box"][::2]),iris=across(q["iris"]) if q["iris"] else None) for q in hit]) # Both ends of every eye and of its iris.
    return marks


def infer(work):
    """From measured/, parts.json and relations.json to inferred/: one owner per pixel, and every number the pixels show."""
    src,out = work/"measured",work/"inferred"; out.mkdir(exist_ok=True); info,cfg,told = (read(src/f) for f in ("regions.json","figures.json","pieces.json")); regions,pieces,view = names_in(info,told,cfg)
    if "line" not in told: raise SystemExit("Missing measured color profiles. Run measure again.")
    parts = agent.read_parts(work/"parts.json",{v:[*rs,*pieces[v]] for v,rs in regions.items()}); to,own = named(parts); asked = unnamed(parts,regions,pieces); tables = stored(src/"pieces.npz")
    names = [q["id"] for q in own]; kind = {q["id"]:q["shape"] for q in own}; ids = lambda group: [i+1 for i,n in enumerate(names) if kind[n] in group]
    floor = cfg[info["views"]["front"]]["box"][3]; called = {k:dict(item=k).get(v,v) for k,v in view.items()} # Every item keeps a name of its own.
    one = lambda k: (called[k],figure_of({n:q[k,""] for n,q in tables.items()},told["figures"][k],[q["id"] for q in info["regions"][k]],cfg[k],view[k],parts,own,to,floor,told["height"]))
    with ThreadPoolExecutor() as many: data = dict(many.map(one,cfg["figures"])) # The figures do not depend on each other.
    seen = [v for v in VIEWS if v in data]; front = data["front"]; image = {v:data[v]["image"] for v in seen}; axes = joints.origins({v:data[v]["owner"]>0 for v in seen}); pts = {k:[p[0]-front["left"],p[1],p[2]] for k,p in read(src/"points/landmarks.json")["points"].items()}
    for v in {"side"}&axes.keys():
        # The face looks away from the middle of the head.
        o = data[v]["owner"]; m = o==names.index("face")+1; axes[v]["facing"] = int(np.copysign(1,np.nonzero(m)[1].mean()-np.nonzero((o>0)&m.any(1)[:,None])[1].mean()))
    sheet = lambda: drawn_sheet.Sheet(image,{v:data[v]["owner"] for v in seen},names,axes,np.zeros((len(names),)*2,bool)); line = told["line"]; reach = 2*max(front["image"].shape[:2])/288; hair = ids({"strand"}); skin = ids({"head"})
    face_points = lambda q: [pts[k][:2] for k in (f"face0_{i}" for i in q) if k in pts]
    # Where a brow runs is read first: it is drawn through hair and skin alike, and is no strand.
    brows = {k:tool.follow(front["image"],np.isin(front["owner"],hair+skin),face_points(tool.FACE[k]),line,reach) for k in ("brow_right","brow_left")}; path = np.zeros(front["owner"].shape,bool)
    for q in filter(None,brows.values()): x,y = np.array(q).T; path[y,x] = True
    path = nd.binary_dilation(path,iterations=int(np.ceil(line/2)))
    for i in hair: front["owner"] = np.where(path|front["held"],front["owner"],tool.hair_and_skin(front["image"],np.where(path,0,front["owner"]),skin[0],i,front["eye"],line))
    asked += [f"parts.json: {q['id']} has no pixel left in {v}. Look at its regions there again: name them by their pieces, or give them to the part that they show" for q in parts for v,rs in q["regions"].items() if rs and not any((data[called[k]]["owner"]==names.index(to[q["id"]])+1).any() for k in view if view[k]==v)]
    flat = sheet(); flat.line = line; owner = flat.owner; edges = {v:tool.overlaps(o) for v,o in owner.items()}
    drawn = {v:tool.marks(image[v],owner[v]==skin[0],line) for v in seen if flat.seen(v,"face")}
    for v,q in ((v,q) for v,qs in drawn.items() for q in qs): q["iris"] = tool.iris(image[v],q["box"])
    features = {k:tool.one_feature([tool.nearest(drawn["front"],p,reach) for p in face_points(tool.FACE[k])]) for k in ("eye_right","eye_left","nose","mouth")}
    # The joints: those the pose model did not find are estimated, both sides are brought to the posture it can really tell, and the wrists to the drawn hands.
    middle = axes["front"]["origin"]; tags = read(src/"tags.json"); said = dict(male=max(q.get("1boy",0) for q in tags.values()),female=max(q.get("1girl",0) for q in tags.values()),neutral=label.SAID); sex = max(said,key=said.get)
    body = {k:list(q) for k,q in pts.items()}; unit = joints.raster(body); added = joints.complete(body,owner["front"],names,middle,sex); body = {k:[q[0]-middle,*q[1:]] for k,q in body.items()}; lean = joints.upright(body,unit); moved = joints.drawn_wrists(owner["front"],names,kind,body,middle)
    left = {f"{v}/left/{k}":q for v,turn in dict(front=1,back=-1).items() if v in seen for k,q in joints.left_of(owner[v].shape,body,axes[v]["origin"],turn).items()}
    save(out/"joints.json",dict(points=body,raster=unit,build=sex,estimated=added,lean=lean,wrists=moved))
    save(out/"measurements.json",dict(line=line,hairline={v:tool.border(o,hair,skin) for v,o in owner.items()},floor=floor,axes=axes,marks=drawn,features=features,brows=brows))
    save(out/"parts.json",own); save(out/"called.json",{k:v for k,v in to.items() if k!=v}); save(out/"eyes.json",{v:data[v]["eyes"] for v in seen})
    save(out/"overlaps.json",{v:dict(contacts=[[*k,*q] for k,q in e["contacts"].items()],around=e["around"]) for v,e in edges.items()})
    np.savez_compressed(out/"regions.npz",**{f"{v}/{k}":q[k] for v,q in data.items() for k in ("owner","far","alien","image","profiles","offsets")},**left,
                        **{f"{v}/groove/{n}":tool.grooves(image[v],owner[v]==flat.id[n],line) for v in seen for n in names if kind[n] in shapes.GROOVES and flat.seen(v,n)})
    label.picture({v:Image.fromarray(q["image"]) for v,q in data.items()},{v:q["owner"] for v,q in data.items()},names,out/"owners.png")
    divide(work,asked); print({n:sorted(v for v in seen if flat.seen(v,n)) for n in names})


def divide(work, asked):
    """Arms and legs become a right and a left part, the rows of the near arm at the side get the heights of the
    front view, and what lies beyond the ends of every part is counted. Which limb a part belongs to comes from the joints and the borders. With all of that the body is made, see body.estimate.
    asked: what is known to be missing in parts.json. With this, and every other answer that is missing, it stops once and names them all."""
    src = work/"inferred"; num,parts,found = (read(src/f) for f in ("measurements.json","parts.json","joints.json")); names = [q["id"] for q in parts]; axes,line = num["axes"],num["line"]
    data = stored(src/"regions.npz"); by_view = lambda kind,names: {v:data[kind][v,""] for v in names}; views = [v for v in VIEWS if (v,"") in data["owner"]]; items = [v for v,_ in data["owner"] if v not in VIEWS]; facing = axes.get("side",{}).get("facing",-1)
    pixels,drawn,alien = (by_view(k,views) for k in ("owner","image","alien")); left = {}
    for (v,k),q in data["left"].items(): left.setdefault(v,{})[k] = q
    seen = {v:dict(owner=pixels[v],contacts={(a,b):q for a,b,*q in e["contacts"]},around=[tuple(q) for q in e["around"]]) for v,e in read(src/"overlaps.json").items()}; said = {}
    if (work/"relations.json").exists(): said = agent.read_relations(work/"relations.json",names,read(src/"called.json"))
    table,note = relate.describe(parts,seen,{k:[p[0]+axes["front"]["origin"],*p[1:]] for k,p in found["points"].items()},said,report=asked.append); note.update(joints.told(found)); row = lambda n: table[base(n)]; hides = lambda names: {v:relate.hiding(names,table,v,axes[v].get("facing",1)) for v in views}
    # What the figure holds needs a hand: every separate thing, and what is drawn only beside the figure and nothing is said of.
    drawn_in = lambda pictures: {names[i-1] for o in pictures for i in np.unique(o) if i}; alone = drawn_in(data["owner"][v,""] for v in items)-drawn_in(pixels.values()); loose = [n for n in names if table[n]["shape"]=="separate" and not table[n]["hand"] or n in alone and n not in note["unfixed"] and not said.get(n,{}).get("attached_to")]
    check_answers(asked,note,loose)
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
    def colors(v,o):
        return drawn_sheet.match_profiles(o,data["image"][v,""],data["offsets"][v,""],data["profiles"][v,""],data["alien"][v,""])
    samples = {v:colors(v,o) for v,o in owner.items()}
    for v in {"side"}&owner.keys():
        # Carry the sample and its reliability through exactly the same row map.
        packed = np.dstack((image[v],samples[v]))
        owner[v],packed,alien[v] = relate.level(owner,packed,alien[v],new,table,facing)
        image[v],samples[v] = packed[...,:3].astype(image[v].dtype),packed[...,3:]
    behind = hides(new); sheet = drawn_sheet.Sheet(image,owner,new,axes,behind,alien,samples)
    hosts = relate.hosts(sheet,table,said)
    brims(sheet,table); bare = {n for n in new if row(n).get("skin")}; sheet.skin = [n for n in new if n in bare|{"face"}]; shape = lambda n: row(n)["shape"]
    shown = [(v,n) for v in views for n in new if sheet.seen(v,n)]
    with ThreadPoolExecutor() as many: tints = dict(zip(shown,many.map(lambda q: sheet.ink(*q,line),shown)))
    groups = {n:[n,*bands_of(new,table,n)] for n in new if shape(n)=="closed"} # A closed shape is read together with the bands around it.
    def inner(n): further = further_in(base(n),table); ok = bare|{k for k in {*inside(n,new,table),"face"} if base(k) in further}; return [k for k in new if k in ok]
    tables = tool.tables(sheet,shape,line,[q["box"] for q in num["features"].values() if q],num["brows"],{n:inner(n) for n in new if row(n).get("open") or n in groups},sheet.skin,{(v,n):q for (v,k),q in data.get("groove",{}).items() for n in new if base(n)==k})
    for n,whole in groups.items():
        rows = {v:np.flatnonzero(np.isin(o,[sheet.id[k] for k in whole]).any(1)) for v,o in owner.items()}; low = max(int(y) for q in rows.values() for y in q[-1:]); tables.update({f"{v}/strips/{n}":tool.strips(sheet,v,whole,low) for v,q in rows.items() if len(q)})
    # Every step in an outline is the cloth and the air under it. The least of them comes closest to the cloth alone. Where the drawing shows no cloth edge over what it covers: the thinnest thing it shows, its line. It is no less than a pixel.
    gap = max(min((num["clearance"][base(n)] for n in new if base(n) in num["clearance"]),default=line),1.); around = np.array([np.isin(new,inside(n,new,table)) for n in new]); most = {n:q for n in new for q in [tool.faces(sheet,n,hosts.get(n))] if q}
    tables.update({f"{v}/over/{n}":tool.layers_over(sheet,v,n,around,gaps(new,table,gap),{k:row(k)["layer"] for k in new}) for v,n in shown})
    told = {v:[n for n in new if sheet.seen(v,n)] for v in views} # Which parts every view shows.
    for v in items:
        # Something drawn once, on its own.
        o = data["owner"][v,""]; alone = drawn_sheet.Sheet({"front":data["image"][v,""]},{"front":o},names,{"front":dict(origin=float(np.nonzero(o)[1].mean()))},np.zeros((len(names),)*2,bool)); tables[f"{v}/origin/all"] = np.array(alone.axes["front"]["origin"])
        told[v] = [n for n in names if alone.seen("front",n)]
        alone.samples["front"] = colors(v,o)
        for n in told[v]: own = o==alone.id[n]; tables[f"{v}/shape/{n}"],tables[f"{v}/round/{n}"] = own,solid.swell(own); tints[v,n] = alone.ink("front",n,line)
    save(src/"described.json",dict(runs=relate.table_of(owner,new,table,axes),table=table,note=note,said=said,names=new,shown=told,hides=behind,holds=relate.holds(new,table,sheet.grown),hosts=hosts,most=most,gap=gap,marks=marks_of(num["marks"],read(src/"eyes.json"),axes,line,views),chin_tip=tool.tip(owner["front"]==sheet.id["face"]),ends=[[*k,y,met] for k,(y,met) in tool.beyond(sheet,line,[n for n in new if shape(n)=="attached"]).items()]))
    # For the last check only: the drawing and the regions that the finished figure is compared with.
    np.savez_compressed(src/"views.npz",names=np.array(new),**{f"{v}/{k}":q[v] for k,q in dict(owner=owner,image=image,drawn=drawn,alien=alien,hides=behind).items() for v in views})
    np.savez_compressed(src/"figure.npz",**{f"{v}/{k}/{n}":a for (v,n),(box,full,sure) in tints.items() for k,a in dict(tint=full.astype(np.float32),sure=sure.astype(np.float32),corner=np.array([q.start for q in box])).items()},
                        **{f"{v}/border/{n}":drawn_sheet.borders(sheet,v,n) for v,n in shown},**{f"{v}/columns/{'+'.join(g)}":tool.columns(sheet,v,g) for g in [*([n] for n in new),*groups.values()] for v in views if any(sheet.seen(v,n) for n in g)})
    np.savez_compressed(src/"tables.npz",**body_.estimate(src,tables)) # The body comes last: it needs all of the above, and the room for what lies over it needs the head.
    schema.inferred(src)
