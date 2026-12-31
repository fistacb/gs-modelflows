"""The placement: from WORK/measured to WORK/placed. It reads the measured values and never the drawing."""
import numpy as np
from scipy.spatial import cKDTree
import place
import schema
import shapes
import solid
from names import base
from schema import keep,read,save,stored,there
from solid import VIEWS

BONE = dict(face="head",ear="head",ear_R="head",ear_L="head",torso="chest",hips="pelvis") # The bone of a piece of the body, where it has another name.


def origin_of(name, notes):
    """What of a part is estimated: what its notes say so of, every measurement that they say was not made, and the shape of a piece of the body of which they tell no measured value."""
    what = sorted(k.removesuffix("_measured") for k,q in notes.items() if q is False or "estimated" in str(q) or "mirror image" in str(q)) or ["shape"]*(name.startswith("body_") and not any(str(q).startswith("measured") for q in notes.values()))
    return dict(origin=("measured","estimated")[bool(what)],estimated=what)


def settle(work):
    """From measured/ to placed/: what every part is to the others, the whole body, and the values that the surface of every part is made of."""
    schema.measured(work/"measured"); src,out = work/"measured",work/"placed"; out.mkdir(exist_ok=True)
    num,found,told = (read(src/f) for f in ("measurements.json","joints.json","described.json")); names = [q["id"] for q in read(src/"parts.json")]; axes,floor,line = num["axes"],num["floor"],num["line"]; table,note,new = (told[k] for k in ("table","note","names")); row = lambda n: table[base(n)]
    with np.load(src/"tables.npz") as z: tables = {k:z[k] for k in z.files}
    views = [v for v in VIEWS if v in told["shown"]]; items = [v for v in told["shown"] if v not in VIEWS]; got = stored(src/"figure.npz"); by_view = lambda kind,shown: {v:{n:q for (k,n),q in got[kind].items() if k==v} for v in shown}
    body,limbs,report,problems = place.fit_body(told["runs"],new,table,found["points"],axes,[0,floor,floor],1.,found["build"],found["raster"])
    at = {k:np.asarray(q["final"]) for k,q in report["joints"].items()}; neck = limbs["neck"]["own"][0]; at.update(chin=[0.,num["face"]["chin"]],neck=neck["b"],skull=neck["a"],waist=limbs["torso"]["own"][0]["b"],hip=(at["hip_right"]+at["hip_left"])/2)
    ink = dict(figure=dict(axes={v:axes[v] for v in views},names=new,hides={v:np.array(told["hides"][v],bool) for v in views},shown={v:told["shown"][v] for v in views},line=line,skin=[n for n in new if row(n).get("skin") or n=="face"],**{k:by_view(k,views) for k in ("corner","tint","sure","border")})); sheet = solid.views_from(ink["figure"])
    b = place.Placer(sheet,table,limbs,at,told["marks"],1.,line,{n:min(1.,q["start"]*q["slimmest"]/q["final"]) for n,q in report["girth"].items()},{n:num["clearance"][base(n)] for n in new if base(n) in num["clearance"]},num["features"],tables)
    b.ends = {(v,n,key):(y,met) for v,n,key,y,met in told["ends"]}; b.columns,b.chin_tip,b.brows = got["columns"],told["chin_tip"],num["brows"]; b.lines = {n:{v:q["lines"] for v,q in num["parts"][base(n)].items()} for n in new}; b.run(); save(out/"outlines.json",b.outlines())
    kept,places,given = b.kept("figure",[0.,0.,0.]),{**b.places},{**b.given}; unit = {n:b.unit_of(n) for n in places}; layer = {n:int(b.role(n)["layer"]) for n in places if unit[n]!="body"}
    note["posture"] = "upright: left and right differ by less than the pose model can tell apart"
    note.update({k:q for k,some,q in (("joints",found["estimated"],"estimated: "+", ".join(found["estimated"])),("posture",found["lean"],{k:f"{q} px more than the pose model can tell apart" for k,q in found["lean"].items()}),
                                      ("wrists",found["wrists"],{k:f"moved {q} px onto the line of the drawn hand" for k,q in found["wrists"].items()})) if some})
    for v in items:
        # An item stands on the floor beside the hand that takes it. What the figure wears is built from the figure.
        one,drawn = place.item(tables,{k:by_view(k,[v]) for k in ("corner","tint","sure")},v,told["shown"][v],names,1.,line); worn = sorted({*one.places}&{base(k) for k in places}); held = {n:k for n,k in one.places.items() if n not in worn}
        if worn: b.notes.setdefault("items",{})[v] = "also worn on the figure, built from there: "+", ".join(worn)
        if not held: continue
        which = [table[n]["hand"] for n in held if table[n].get("hand")][0]
        p = np.vstack([*held.values()]); hand = places.get(which,places.get("body_"+which)); side = dict(hand_R=-1,hand_L=1)[which]; way = [side*((side*hand[:,0]).max()+abs(p[:,0]).max()),floor-p[:,1].max(),hand[:,2].mean()]; ink[v] = drawn; kept.update({n:q for n,q in one.kept(v,way).items() if n in held})
        for n,k in held.items(): b.notes.setdefault(n,{})["hand"] = f"{which}: agent"; places[n] = k+way; given[n] = dict(bone=which); unit[n] = table[n]["unit"]; layer[n] = max(layer.values())+1
    bone = lambda n: BONE.get(n.removeprefix("body_"),n.removeprefix("body_")); bodies = [n for n in places if unit[n]=="body"]; worn = [n for n in places if unit[n]!="body"]; tree = cKDTree(np.vstack([places[n] for n in bodies])); whose = np.repeat(np.arange(len(bodies)),[len(places[n]) for n in bodies]); every = tuple(q for k in shapes.RIG.values() for q in k)
    rows = {n:dict(shape="body",unit=unit[n],bone=bone(n),layer=0,around=[],host=None,spacing=kept[n]["size"],origin="measured",estimated=[]) for n in places}
    for n in worn:
        # It moves with the bone that most of it lies next to, one of those of the limb it is worn on: an arm that hangs beside a skirt does not carry it.
        q,p = given.get(n,{}),places[n]; near = np.bincount(whose[tree.query(p[::1+len(p)//2000])[1]],minlength=len(bodies)); near = np.where([bone(k).startswith(shapes.RIG.get(row(n).get("on"),every)) for k in bodies],near,-1)
        rows[n].update(shape=row(n)["shape"],bone=q.get("bone",bone(bodies[int(near.argmax())])),layer=layer[n],host=q.get("host"),grows=None,gap=0.)
    for n in [n for n in worn if n in b.values or row(n)["shape"]=="flare"]: rows[n]["around"] = [k for k in b.within(n) if k in places and unit[k]!=unit[n]] # The parts of the body it goes around, and what is worn below.
    for n in [n for n in worn if row(n)["shape"]=="flare"]: rows[n]["grows"] = there(b.root_of(n),places.keys()-{n}) # A plate goes along with what it grows from.
    for n in [n for n in worn if row(n)["shape"]!="separate"]: rows[n]["gap"] = float(b.gap_of(n))
    # Measured is what a view shows. What was mirrored, or has a place, a depth or a form that no view tells, is estimated in that respect; the notes say which.
    for n,q in rows.items(): q.update(origin_of(n,b.notes.get(n,{})))
    save(out/"placement.json",dict(floor=floor,parts=rows,axes=axes,table=table,decided=note,said=told["said"],plan=b.plan(),joints=at,body=body,report=report,problems=problems,notes=b.notes,line=line)); keep(out/"values.npz",kept); keep(out/"ink.npz",ink)
    for f in ("open.json","owners.png","views.npz"): (out/f).write_bytes((src/f).read_bytes()) # The last check reads nothing older than this folder.
    for q in problems: print("NOTE",q)
    print("undecided:",note["undecided"]); print("answers that contradict each other:",note["contradicting"]," said of parts that do not touch, not used:",note["unused"]); print({n:(q["unit"],q["bone"],len(places[n])) for n,q in rows.items()})
