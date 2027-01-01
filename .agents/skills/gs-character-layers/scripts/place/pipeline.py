"""The placement: from WORK/inferred to WORK/placed. It reads values and never the drawing."""
import numpy as np
from scipy.spatial import cKDTree
import place.parts as parts
from place.body import construct
from contracts.stages import PlacementInput, Placed
import place.clothing as place
import contracts.shapes as shapes
import common.solid as solid
from common.names import base
from contracts.schema import keep,save,there
from common.solid import VIEWS

BONE = dict(face="head",ear="head",ear_R="head",ear_L="head",torso="chest",hips="pelvis") # The bone of a piece of the body, where it has another name.


def origin_of(name, notes):
    """What of a part is estimated: what its notes say so of, every measurement that they say was not made, and the shape of a piece of the body of which they tell no measured value."""
    what = sorted(k.removesuffix("_measured") for k,q in notes.items() if q is False or "estimated" in str(q) or "mirror image" in str(q)) or ["shape"]*(name.startswith("body_") and not any(str(q).startswith("measured") for q in notes.values()))
    return dict(origin=("measured","estimated")[bool(what)],estimated=what)


def settle(work):
    """From inferred/ to placed/: what is worn and held, laid over the body, and the values that the surface of every part is made of."""
    src,out = work/"inferred",work/"placed"; out.mkdir(exist_ok=True)
    inputs = PlacementInput.load(src)
    plan,num,told,found = inputs.plan,inputs.measurements,inputs.description,inputs.joints
    names,tables,got = inputs.names,inputs.tables,inputs.appearance
    axes,floor,line = num["axes"],num["floor"],num["line"]; table,note = told["table"],told["note"]; row = lambda n: table[base(n)]
    items = [v for v in told["shown"] if v not in VIEWS]; ink = dict(figure=parts.figure(num,told,got))
    ink["figure"]["edges"] = plan.edges
    body,values,plans,tables = construct(num,found,told,tables,ink["figure"],plan)
    lines = {n:{v:q["lines"] for v,q in num["parts"][base(n)].items()} for n in told["names"]}
    b = place.Placer(solid.views_from(ink["figure"]),table,body,values,1.,line,told["gap"],tables,told["most"],told["holds"],plans,lines); b.run()
    kept_,places,given = b.kept("figure",[0.,0.,0.]),{**b.places},{**b.given}; unit = {n:b.unit_of(n) for n in places}; layer = {n:int(b.role(n)["layer"]) for n in places if unit[n]!="body"}
    for v in items:
        # An item stands on the floor beside the hand that takes it. What the figure wears is built from the figure.
        one,drawn = place.item(tables,{k:parts.by_view(got,k,[v]) for k in ("corner","tint","sure")},v,told["shown"][v],names,1.,line); worn = sorted({*one.places}&{base(k) for k in places}); held = {n:k for n,k in one.places.items() if n not in worn}
        if worn: b.notes.setdefault("items",{})[v] = "also worn on the figure, built from there: "+", ".join(worn)
        if not held: continue
        which = [table[n]["hand"] for n in held if table[n].get("hand")][0]
        p = np.vstack([*held.values()]); hand = places.get(which,places.get("body_"+which)); side = dict(hand_R=-1,hand_L=1)[which]; way = [side*((side*hand[:,0]).max()+abs(p[:,0]).max()),floor-p[:,1].max(),hand[:,2].mean()]; ink[v] = drawn; kept_.update({n:q for n,q in one.kept(v,way).items() if n in held})
        for n,k in held.items(): b.notes.setdefault(n,{})["hand"] = f"{which}: agent"; places[n] = k+way; given[n] = dict(bone=which); unit[n] = table[n]["unit"]; layer[n] = max(layer.values())+1
    bone = lambda n: BONE.get(n.removeprefix("body_"),n.removeprefix("body_")); bodies = [n for n in places if unit[n]=="body"]; worn = [n for n in places if unit[n]!="body"]; tree = cKDTree(np.vstack([places[n] for n in bodies])); whose = np.repeat(np.arange(len(bodies)),[len(places[n]) for n in bodies]); every = tuple(q for k in shapes.RIG.values() for q in k)
    rows = {n:dict(shape="body",unit=unit[n],bone=bone(n),layer=0,around=[],host=None,spacing=kept_[n]["size"],origin="measured",estimated=[]) for n in places}
    for n in worn:
        # It moves with the bone that most of it lies next to, one of those of the limb it is worn on: an arm that hangs beside a skirt does not carry it.
        q,p = given.get(n,{}),places[n]; near = np.bincount(whose[tree.query(p[::1+len(p)//2000])[1]],minlength=len(bodies)); near = np.where([bone(k).startswith(shapes.RIG.get(row(n).get("on"),every)) for k in bodies],near,-1)
        rows[n].update(shape=row(n)["shape"],bone=q.get("bone",bone(bodies[int(near.argmax())])),layer=layer[n],host=q.get("host"),grows=None,gap=0.)
    for n in [n for n in worn if n in b.values or row(n)["shape"]=="flare"]: rows[n]["around"] = [k for k in b.within(n) if k in places and unit[k]!=unit[n]] # The parts of the body it goes around, and what is worn below.
    for n in [n for n in worn if row(n)["shape"]=="flare"]: rows[n]["grows"] = there(b.root_of(n),places.keys()-{n}) # A plate goes along with what it grows from.
    for n in [n for n in worn if row(n)["shape"]!="separate"]: rows[n]["gap"] = float(b.gap_of(n))
    # Measured is what a view shows. What was mirrored, or has a place, a depth or a form that no view tells, is estimated in that respect; the notes say which.
    for n,q in rows.items(): q.update(origin_of(n,b.notes.get(n,{})))
    ink["figure"].pop("edges")
    sampling = {n:q.pop("spacing") for n,q in rows.items()}
    for part in kept_.values():
        part.pop("size")
    save(out/"sampling.json",sampling)
    save(out/"placement.json",dict(floor=floor,parts=rows,axes=axes,table=table,decided=note,said=told["said"],plan=b.plan(),joints=body["joints"],body=body["body"],report=body["report"],problems=body["problems"],notes=b.notes,line=line)); keep(out/"values.npz",kept_); keep(out/"ink.npz",ink)
    Placed.validate(rows,kept_,sampling)
    for q in body["problems"]: print("NOTE",q)
    print({n:(q["unit"],q["bone"],len(places[n])) for n,q in rows.items()})
