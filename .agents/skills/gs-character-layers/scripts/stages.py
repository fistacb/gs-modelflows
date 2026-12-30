"""What is left to separate. Measuring reads the drawing, the placement works with the measured values, surfaces are made of the placed values.

    python stages.py        lists every function that still does the work of another stage"""
import ast
from pathlib import Path

PIXELS = {"owner","image","alien","drawn","skull"}  # The regions and pictures of a drawing.
READS = {"look","field","allowed","ink","pixels","behind","stray"}  # What reads them for its caller.
SURFACE = {"grid","oval","swell","make","finish","wrap"}  # What makes a surface.


def left(path):
    """{function: (what it reads of the drawing, whether it also makes a surface, comparisons by size that are not in an if)}"""
    out = {}
    for f in ast.walk(ast.parse(Path(path).read_text(encoding="utf8"))):
        if not isinstance(f,ast.FunctionDef): continue
        sheet = lambda q: ast.unparse(q).split(".")[-1]=="sheet"
        got = {q.attr for q in ast.walk(f) if isinstance(q,ast.Attribute) and sheet(q.value) and q.attr in PIXELS|READS}
        made = any(isinstance(q,ast.Call) and ast.unparse(q.func).split(".")[-1] in SURFACE for q in ast.walk(f))
        size = sum(isinstance(q,ast.Compare) and any(isinstance(o,(ast.Lt,ast.LtE,ast.Gt,ast.GtE)) for o in q.ops) for q in ast.walk(f))
        if got: out[f.name] = sorted(got),made,size
    return out


if __name__=="__main__":
    rows = left(Path(__file__).with_name("place.py"))
    for n,(got,made,size) in rows.items(): print(n.ljust(16),"reads",",".join(got).ljust(34),"and makes a surface" if made else "")
    print(len(rows),"functions of the placement read the drawing,",sum(q[1] for q in rows.values()),"of them make a surface as well")
