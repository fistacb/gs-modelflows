"""Every place where the size of a value decides which way the program goes. Each needs a reason in assets/conditions.json."""
from __future__ import annotations
import ast
from pathlib import Path


def conditions(path):
    """{(function, comparison)} of all comparisons by size inside of if, while and the filters of loops."""
    out = set()
    def compare(test, where):
        for q in ast.walk(test):
            if isinstance(q,ast.Compare) and any(isinstance(o,(ast.Lt,ast.LtE,ast.Gt,ast.GtE)) for o in q.ops): out.add((where,ast.unparse(q)))
    def walk(node, where):
        for q in ast.iter_child_nodes(node):
            here = q.name if isinstance(q,(ast.FunctionDef,ast.ClassDef)) else where
            if isinstance(q,(ast.If,ast.While,ast.IfExp)): compare(q.test,here)
            if isinstance(q,ast.comprehension): [compare(t,here) for t in q.ifs]
            walk(q,here)
    walk(ast.parse(Path(path).read_text(encoding="utf8")),""); return out
