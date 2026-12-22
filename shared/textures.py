"""Make seamless texture tiles for the "texture" surface.

    python textures.py draw recipe.json OUT [--name KEY]   # formulas -> OUT-height.png, OUT-tint.png, OUT-color.png
    python textures.py crop image.png L T R B OUT    # clean pattern area of a drawing -> OUT-color.png, OUT-tint.png

texture_recipes.json beside this file holds samples: pick one with --name or adapt it.
recipe.json: {"size":[256,256], "let":{"row":"floor(y*4)"}, "height":"...", "tint":"...", "color":["...","...","..."]}
Formulas use x (right) and y (down) in 0..1 and return 0..1. One tile must repeat, so use whole numbers of waves.
"""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def noise(x, y, cells=8, seed=0):
    """Smooth random bumps in 0..1 that repeat at the tile edge."""
    n = int(cells)
    if not 1 <= n <= 256:
        raise ValueError("noise cells must be 1..256")
    grid = np.random.default_rng(int(seed)).random((n, n))
    u, v = np.broadcast_arrays(np.asarray(x, float)*n, np.asarray(y, float)*n)
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u-i, v-j
    a, b = a*a*(3-2*a), b*b*(3-2*b)
    top = grid[j % n, i % n]*(1-a)+grid[j % n, (i+1) % n]*a
    low = grid[(j+1) % n, i % n]*(1-a)+grid[(j+1) % n, (i+1) % n]*a
    return top*(1-b)+low*b


def cells(x, y, count=20, seed=0):
    """Distance to cell borders: 0 at the border, about 1 inside. Pebbled leather, cracks, stone."""
    count = int(count)
    if not 2 <= count <= 2000:
        raise ValueError("cells count must be 2..2000")
    p = np.random.default_rng(int(seed)).random((count, 2))
    p = np.vstack([p+[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    u, v = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    d = cKDTree(p).query(np.c_[u.ravel(), v.ravel()], k=2)[0]
    return np.clip((d[:, 1]-d[:, 0])*np.sqrt(count)*1.5, 0, 1).reshape(u.shape)


FUNCTIONS = dict(sin=np.sin, cos=np.cos, abs=np.abs, sqrt=lambda v: np.sqrt(np.maximum(v, 0)), exp=np.exp,
                 floor=np.floor, min=np.minimum, max=np.maximum, clip=np.clip, where=np.where, hypot=np.hypot,
                 noise=noise, cells=cells)
ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.Name, ast.Load, ast.Constant,
           ast.operator, ast.unaryop, ast.cmpop)


def evaluate(formula, names):
    """Arithmetic on known names only. No attributes, indexing or other Python."""
    tree = ast.parse(formula, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED):
            raise ValueError(f"Not allowed in a formula: {type(node).__name__}")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS
                                           or node.keywords):
            raise ValueError("Call only "+", ".join(FUNCTIONS))
        if isinstance(node, ast.Name) and node.id not in names and node.id not in FUNCTIONS:
            raise ValueError("Unknown name "+node.id)
        if isinstance(node, ast.Constant) and type(node.value) not in (int, float):
            raise ValueError("Numbers only")
    with np.errstate(all="ignore"):
        return eval(compile(tree, "formula", "eval"), {"__builtins__": {}}, {**FUNCTIONS, **names})


def seam(image):
    """Jump across the tile edge compared with the strongest jumps inside. Above 1.5 the edge will show."""
    a = np.asarray(image, float)
    a = a.reshape(*a.shape[:2], -1)
    worst = 0
    for axis in (0, 1):
        inner = np.abs(np.diff(a, axis=axis)).mean((1-axis, 2))
        edge = np.abs(np.take(a, 0, axis)-np.take(a, -1, axis)).mean()
        worst = max(worst, (edge+1)/(inner.max()+1))
    return float(worst)


def draw(recipe):
    unknown = set(recipe)-{"size", "let", "height", "tint", "color"}
    if unknown:
        raise ValueError(f"Unknown recipe fields: {sorted(unknown)}")
    w, h = recipe.get("size", [256, 256])
    if not (16 <= w <= 2048 and 16 <= h <= 2048):
        raise ValueError("size must be 16..2048")
    x, y = np.meshgrid((np.arange(w)+.5)/w, (np.arange(h)+.5)/h)
    names = dict(x=x, y=y, pi=np.pi)
    for key, formula in recipe.get("let", {}).items():
        if key in FUNCTIONS or not key.isidentifier():
            raise ValueError("Choose another name: "+key)
        names[key] = evaluate(formula, names)

    def plane(formula):
        v = np.broadcast_to(np.asarray(evaluate(formula, names), float), x.shape)
        if not np.isfinite(v).all():
            raise ValueError("Formula is not finite: "+formula)
        return np.rint(v.clip(0, 1)*255).astype(np.uint8)

    out = {}
    for key in ("height", "tint", "color"):
        if key in recipe:
            f = recipe[key]
            out[key] = np.stack([plane(c) for c in f], 2) if isinstance(f, list) else plane(f)
            if out[key].ndim == 3 and (key == "height" or out[key].shape[2] != 3):
                raise ValueError(key+" needs "+("one formula" if key == "height" else "one or three formulas"))
    if not out:
        raise ValueError("Give height, tint or color")
    for key, image in out.items():
        if seam(image) > 1.5:
            raise ValueError(f"{key} does not repeat at the tile edge. Use whole numbers of waves or rows.")
    return out


def crop(image, box, blend=.2):
    """Cross-fade opposite edges of a drawing sample so that it repeats."""
    left, top, right, bottom = box
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        raise ValueError("Crop lies outside the image")
    a = np.asarray(image.convert("RGB").crop(box), float)
    for axis in (0, 1):
        n = a.shape[axis]
        k = max(2, round(n*blend))
        if n < 16:
            raise ValueError("Crop at least 16 pixels each way")
        a = np.moveaxis(a, axis, 0)
        t = ((np.arange(k)+.5)/k)[:, None, None]
        # The end of the sample fades into its own start.
        head = a[n-k:]*(1-t)+a[:k]*t
        a = np.moveaxis(np.concatenate((head, a[k:n-k])), 0, axis)
    return a.clip(0, 255).astype(np.uint8)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="op", required=True)
    p = sub.add_parser("draw")
    p.add_argument("recipe", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--name", help="Entry to use when the file holds several recipes")
    p = sub.add_parser("crop")
    p.add_argument("image", type=Path)
    p.add_argument("box", type=int, nargs=4)
    p.add_argument("out", type=Path)
    args = cli.parse_args()
    if args.op == "draw":
        recipe = json.loads(args.recipe.read_text(encoding="utf-8-sig"))
        if args.name and args.name not in recipe:
            cli.error("Choose --name from "+", ".join(recipe))
        tiles = draw(recipe[args.name] if args.name else recipe)
    else:
        with Image.open(args.image) as im:
            color = crop(im, args.box)
        tiles = dict(color=color, tint=color)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for key, image in tiles.items():
        Image.fromarray(image).save(f"{args.out}-{key}.png")
    # A 3 x 3 repeat shows seams that a single tile hides.
    show = tiles.get("color", tiles.get("tint", tiles.get("height")))
    Image.fromarray(np.tile(show, (3, 3)+(1,)*(show.ndim-2))).save(f"{args.out}-repeat.png")
    print(json.dumps({k: f"{args.out}-{k}.png" for k in (*tiles, "repeat")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
