"""What is left to separate. Measuring reads the drawing, the placement works with the measured values, surfaces are made of the placed values.

    python stages.py        lists every function that still does the work of another stage"""
import ast
from pathlib import Path

PIXELS = {"owner","image","alien","drawn"}  # The regions and pictures of a drawing.
READS = {"field","allowed","pixels","behind","stray","solid"}  # What reads them for its caller.
SURFACE = {"put","stack","limb","grid","oval","wrap","refine","ends","fill"}  # What fills a solid or reads a surface off it.
MAKES = {"put":"the one place where the values of a part become its surface","narrowed":"the clothes go around the solid of the body, and what stands out of them is seen on that solid","closed":"its foot is the plane along the lower edge of the solid it is stacked from"}  # Functions of the placement that may touch a solid, and why.


def left(path):
    """{function: (what it reads of the drawing, whether it also makes a surface, comparisons by size that are not in an if)}"""
    out = {}
    for f in ast.walk(ast.parse(Path(path).read_text(encoding="utf8"))):
        if not isinstance(f,ast.FunctionDef): continue
        sheet = lambda q: ast.unparse(q).split(".")[-1]=="sheet"
        got = {q.attr for q in ast.walk(f) if isinstance(q,ast.Attribute) and sheet(q.value) and q.attr in PIXELS|READS}
        got |= {ast.unparse(q.func) for q in ast.walk(f) if isinstance(q,ast.Call) and ast.unparse(q.func) in ("solid.swell","solid.tint","solid.borders","solid.Sheet")} # These work on the pixels themselves.
        made = any(isinstance(q,ast.Call) and ast.unparse(q.func).split(".")[-1] in SURFACE for q in ast.walk(f))
        size = sum(isinstance(q,ast.Compare) and any(isinstance(o,(ast.Lt,ast.LtE,ast.Gt,ast.GtE)) for o in q.ops) for q in ast.walk(f))
        if got: out[f.name] = sorted(got),made,size
    return out


def mixed(path):
    """Functions that fill solids or make surfaces themselves, instead of only giving the values to Placer.put."""
    out = {}
    for f in ast.walk(ast.parse(Path(path).read_text(encoding="utf8"))):
        if not isinstance(f,ast.FunctionDef): continue
        got = {ast.unparse(q.func) for q in ast.walk(f) if isinstance(q,ast.Call)}
        got = {q for q in got if q.split(".")[-1] in SURFACE-{"put"} and (q.startswith(("form.","mesh.","solid.")) or q in SURFACE) or q in ("fill","worn","Volume","solid.Volume")}
        if got and f.name not in MAKES: out[f.name] = sorted(got)
    return out


if __name__=="__main__":
    rows = left(Path(__file__).with_name("place.py"))
    for n,(got,made,size) in rows.items(): print(n.ljust(16),"reads",",".join(got).ljust(34),"and makes a surface" if made else "")
    print(len(rows),"functions of the placement read the drawing,",sum(q[1] for q in rows.values()),"of them make a surface as well")
    print("functions that mix deciding and making:",mixed(Path(__file__).with_name("place.py")) or 0,"| allowed:",", ".join(MAKES))
