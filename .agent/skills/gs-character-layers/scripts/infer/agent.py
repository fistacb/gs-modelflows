"""The two files an agent writes after looking at the drawing: what the parts are, and how they relate.

It may name things and point at the regions and pieces of measured/. Sizes, places and ratios are measured or estimated by the scripts,
so any number, any unknown field and any unknown way of building is refused by name.
"""
import json
from pathlib import Path

from common.names import SIDES
import contracts.schema as schema
import contracts.shapes as shapes

# Ways to build a shape. references/procedure.md describes them. None of them says what kind of garment it is for.
SHAPES = ("wrap","tube","closed","flare","band","strand","cord","attached","separate")
BODY = ("head","ear","eye","neck","hand","skin") # What shows of the body itself. It is always built as a whole.
HANDS = ("hand_R","hand_L") # The right and the left hand of the figure.
VIEWS = ("front","side","back","item")
PART = dict(id=str,name=str,shape=str,regions=dict,far=dict,pattern_of=str,reason=str)
RELATION = dict(attached_to=str,host_side=str,unit=str,in_front_of=list,next_to=list,reason=str)


def _check(where, row, fields, needed):
    if not isinstance(row,dict): raise ValueError(f"{where}: an object with named fields is needed")
    for k,v in row.items():
        if k not in fields: raise ValueError(f"{where}: {k} is not a field an agent writes. Allowed: {', '.join(fields)}")
        if not isinstance(v,fields[k]) or isinstance(v,list) and not all(isinstance(q,str) for q in v):
            raise ValueError(f"{where}: {k} has to be {'text' if fields[k] is str else 'a list of names' if fields[k] is list else 'an object'}, not a number")
    for k in needed:
        if not row.get(k): raise ValueError(f"{where}: {k} is missing")


def read_parts(path, regions=None):
    """regions: {view: names of its regions, as r14, and of its pieces, as r14.3}. Everything named must be one of them, and belong to one part only. A piece may belong to another part than its region."""
    data = json.loads(Path(path).read_text(encoding="utf8"),object_pairs_hook=schema.pairs(Path(path).name))
    if set(data)!={"parts"} or not isinstance(data["parts"],list): raise ValueError("parts.json holds one list: parts")
    ids,used = [],{}
    for i,row in enumerate(data["parts"]):
        where = f"parts[{i}]" if not isinstance(row,dict) or not isinstance(row.get("id"),str) else row["id"]
        pattern = isinstance(row,dict) and "pattern_of" in row
        _check(where,row,PART,("id","name","reason","regions")+(() if pattern else ("shape",)))
        if not pattern and row["shape"] not in SHAPES+BODY: raise ValueError(f"{where}: shape {row['shape']} is no way of building. Known: {', '.join(SHAPES+BODY)}")
        if row["id"] in ids: raise ValueError(f"{where}: id is used twice")
        if row["id"][-2:] in ("_R","_L"): raise ValueError(f"{where}: an id does not end with _R or _L. The scripts add these when they tell the right from the left")
        if "." in row["id"] or "/" in row["id"] or row["id"].startswith("body_") or row["id"]=="body": raise ValueError(f"{where}: an id has no . or / in it and does not begin with body_. The scripts use these for files and for the body")
        ids.append(row["id"])
        for v,names in row["regions"].items():
            if v not in VIEWS: raise ValueError(f"{where}: regions names an unknown view {v}")
            if not isinstance(names,list) or not all(isinstance(q,str) for q in names): raise ValueError(f"{where}: regions lists the names of regions in {v}")
            schema.once(names,f"{where}: regions in {v}")
            for q in names:
                if regions is not None and q not in regions.get(v,()): raise ValueError(f"{where}: regions names {q}, which is not there in {v}")
                if used.setdefault((v,q),row["id"])!=row["id"]: raise ValueError(f"{where}: regions names {q} in {v}, which {used[v,q]} already has")
    whose = lambda v,q: used.get((v,q),used.get((v,q.split(".")[0]))) # The part of a piece, or else that of its region.
    for row in data["parts"]:
        for v,names in row.get("far",{}).items():
            if v!="side" or row.get("shape") not in shapes.LIMB or not isinstance(names,list) or not all(isinstance(q,str) and whose(v,q)==row["id"] and (regions is None or q in regions.get(v,())) for q in names): raise ValueError(f"{row['id']}: far lists those of its regions, or pieces of them, in side that show the far arm or leg. Only a part of the shape {', '.join(sorted(shapes.LIMB))} has them")
    for row in data["parts"]:
        if "pattern_of" in row and (row["pattern_of"] not in ids or row["pattern_of"]==row["id"]): raise ValueError(f"{row['id']}: pattern_of names no other part")
    return data["parts"]


def read_relations(path, ids=None, called=None):
    """called: {id in parts.json: id inside the scripts}, where the two differ."""
    data = json.loads(Path(path).read_text(encoding="utf8"),object_pairs_hook=schema.pairs(Path(path).name))
    if not isinstance(data,dict): raise ValueError("relations.json holds one object per part")
    now = lambda q: (called or {}).get(q,q) if isinstance(q,str) else q
    data = {now(n):{k:now(v) if k=="attached_to" else [now(q) for q in v] if isinstance(v,list) else v for k,v in row.items()} if isinstance(row,dict) else row for n,row in data.items()}
    for n,row in data.items():
        _check(n,row,RELATION,("reason",))
        if "host_side" in row and row["host_side"] not in SIDES: raise ValueError(f"{n}: host_side must be R or L")
        if row.get("unit")=="body": raise ValueError(f"{n}: the unit body is the bare figure. What is worn needs another name")
        for k in ("in_front_of","next_to"): schema.once(row.get(k,[]),f"{n}: {k}")
        for k in ("attached_to","in_front_of","next_to"):
            for q in ([row[k]] if isinstance(row.get(k),str) else row.get(k,[])):
                if k=="attached_to" and q in HANDS: continue # What the figure carries.
                if ids is not None and (q not in ids or q==n): raise ValueError(f"{n}: {k} names {q}, which is no other part")
        if ids is not None and n not in ids: raise ValueError(f"{n} is no part")
    return data
