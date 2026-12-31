"""What the files between the stages hold, how they are read and written, and what has to be unique in them. This is checked before a stage runs."""
import json
from pathlib import Path

import numpy as np

import shapes

ANY = frozenset(shapes.SHAPES)
# kind of table: the shapes that need it in every view that shows them.
NEEDED = dict(rows=ANY,seen=ANY,room=shapes.CLOTH,reach=frozenset(("strand",)),span=shapes.SWELLS,locks=shapes.LOCKS,strips=shapes.PIECES,beside=shapes.CLOTH,clear=frozenset(("skin",)))
EVERY = ("shape","round","opening") # One table for every part in every view, whether that view shows it or not.
WHOLE = ("figure","bare","skin") # One table per view, for the figure as a whole.


SURFACE = dict(p=np.float32,n=np.float32,f=np.int32,rgb=np.float32) # A surface: places, directions, triangles, colors.


class Broken(ValueError): pass


def stop(asked):
    """Every answer that is missing is asked for at once."""
    if asked: raise SystemExit("\n".join(asked))


def read(p): return json.loads(Path(p).read_text(encoding="utf8"))


def save(p, d): Path(p).write_text(json.dumps(d,indent=1,default=lambda v:v.tolist()),encoding="utf8")


def stored(path):
    """What a file of tables holds, by kind: {kind: {(view, part): table}}. The part is "" where a table is about the whole view."""
    out = {}
    with np.load(path) as z:
        for k in z.files: v,kind,n = (k+"//").split("/")[:3]; out.setdefault(kind,{})[v,n] = z[k]
    return out


def keep(path, tree):
    """Writes dicts, lists and tables that lie in one another, as they are. The names in a dict are texts."""
    tables = []
    def put(q): tables.append(np.asarray(q)); return {"":len(tables)-1}
    told = json.dumps(tree,default=put); np.savez(path,told=np.array(told),**{str(i):q for i,q in enumerate(tables)})


def kept(path):
    """What keep has written."""
    with np.load(path) as z: return json.loads(str(z["told"]),object_hook=lambda q: z[str(q[""])][()] if {*q}=={""} else q)


def there(name, names):
    """This name if there is such a part, or else None."""
    return next(iter({name}&{*names}),None)


def once(rows, where):
    """No name twice."""
    rows = list(rows); twice = sorted({str(q) for q in rows if rows.count(q)>1})
    if twice: raise Broken(f"{where}: used twice: {', '.join(twice)}")


def pairs(where):
    """For json.loads. A name that is written twice in one object is refused. Without this the last one would count, without a word."""
    def hook(rows): once([k for k,_ in rows],where); return dict(rows)
    return hook


def inferred(folder):
    """Before the placement: the names and the order of the parts are unique, every part has the tables that its shape needs, and the body is there."""
    folder = Path(folder); told = json.loads((folder/"described.json").read_text(encoding="utf8"),object_pairs_hook=pairs("described.json")); names,table = told["names"],told["table"]; bad = [f for f in ("body.npz","body.json","plans.npz") if not (folder/f).exists()]
    once(names,"described.json: names"); stem = lambda n: n[:-2] if n[-2:] in ("_R","_L") else n
    once([q["layer"] for n,q in table.items() if q["shape"] not in shapes.BODY and q["shape"]!="flare"],"described.json: layer") # A brim is one thing with what it grows from.
    with np.load(folder/"views.npz") as z, np.load(folder/"tables.npz") as t:
        have = set(t.files); once(z["names"].tolist(),"views.npz: names")
        if z["names"].tolist()!=names: bad.append("views.npz and described.json name different parts")
        for v in sorted({k.split("/")[0] for k in z.files if k.endswith("/owner")}):
            bad += [f"{v}/{k}/all" for k in WHOLE if f"{v}/{k}/all" not in have]+[f"{v}/{k}/{n}" for k in EVERY for n in names if f"{v}/{k}/{n}" not in have]
            bad += [f"{k}/skull/all" for k in {v}&{"front","back"} if f"{k}/skull/all" not in have]
            for i in np.unique(z[f"{v}/owner"]):
                if i==0: continue
                n = names[int(i)-1]; bad += [f"{v}/{k}/{n}" for k,need in NEEDED.items() if table[stem(n)]["shape"] in need and f"{v}/{k}/{n}" not in have]
    if bad: raise Broken("inferred/ is not complete: "+", ".join(bad))
