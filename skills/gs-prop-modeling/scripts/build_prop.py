"""Build a static Gaussian prop from a JSON recipe on CPU."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

skill = Path(__file__).resolve().parents[1]
for root in (skill, skill.parent.parent, skill.parent.parent.parent):
    if (root / "shared/primitives.py").is_file():
        sys.path.insert(0, str(root))
        break
else:
    raise ImportError("Install gs-prop-modeling using install_skills.py")

from shared.primitives import sample_part, transform
from shared.materials import pigment
from shared.ply_io import splat_ply_bytes

SH = .28209479177


def build(recipe, limit):
    blocks, ranges, seen = [], [], set()
    start = 0
    for part in recipe["parts"]:
        key = part["id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Each part needs a unique string id")
        seen.add(key)
        seed = f"{recipe.get('seed', 0)}:{key}".encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed).digest()[:8], "big"))
        step = part.get("step", recipe["step"])
        p, n = sample_part(part, step, limit-start)
        color = pigment(p, recipe["materials"][part["material"]], rng)
        data = np.zeros((len(p), 17), np.float32)
        data[:, :3], data[:, 3:6] = transform(p, n, part)
        data[:, 6:9] = (color-.5)/SH
        data[:, 9] = 4
        data[:, 10:13] = np.log(.68*step)
        data[:, 13] = 1
        blocks.append(data)
        ranges.append(dict(id=key, material=part["material"], start=start, stop=start+len(p)))
        start += len(p)
    if not blocks:
        raise ValueError("Empty prop")
    cloud = np.vstack(blocks)
    xyz = cloud[:, :3]
    pivot = (xyz.min(0)+xyz.max(0))/2
    pivot[2] = xyz[:, 2].min()
    xyz -= pivot
    if not np.isfinite(cloud).all():
        raise ValueError("Nonfinite splats")
    lo, hi = xyz.min(0).tolist(), xyz.max(0).tolist()
    radius = float(np.linalg.norm(xyz[:, :2], axis=1).max())
    meta = dict(schema_version="1.0", mode="static_prop", name=recipe["name"],
                category=recipe.get("category", "prop"), pivot="bottom_center",
                convention="Z-up, -Y-forward, pivot=bottom_center, units=meters",
                splat_count=start, input_splat_count=start, target_height_m=hi[2],
                dimensions_m={k:b-a for k,a,b in zip("xyz",lo,hi)},
                bbox_min_m=lo, bbox_max_m=hi, footprint_radius_m=radius,
                collision_cylinder=dict(radius_m=radius, height_m=hi[2]),
                parts=ranges, files=dict(ply="prop.ply", preview="preview.png", recipe="recipe.json"))
    return cloud, meta


def preview(data):
    # Orthographic depth-sorted surfels for inspection, with temporary key lighting.
    xyz = data[:, :3]
    rgb = (data[:, 6:9]*SH+.5)*255
    light = .60 + .53*np.maximum(0, data[:, 3:6] @ [-.42, -.58, .69])
    colors = np.clip(rgb*light[:, None], 0, 255).astype(np.uint8)
    sheet = Image.new("RGB", (2048,512), "#242631")
    draw = ImageDraw.Draw(sheet)
    scale = 438/max(np.ptp(xyz[:,2]), np.linalg.norm(np.ptp(xyz[:,:2],axis=0)))
    radii = np.maximum(1, np.exp(data[:,10])*scale*1.32)
    for i, angle in enumerate([0, 35, 90, 155]):
        a, b = np.radians([angle, 14])
        right = np.array([np.cos(a), np.sin(a), 0])
        eye = np.array([np.sin(a)*np.cos(b), -np.cos(a)*np.cos(b), np.sin(b)])
        xy = xyz @ np.stack([right, np.cross(right, eye)]).T
        xy = (xy-(xy.min(0)+xy.max(0))/2)*scale + [256+512*i,256]
        for j in np.argsort(xyz @ eye):
            x,y = xy[j]
            r = radii[j]
            draw.ellipse((x-r,y-r,x+r,y+r), tuple(colors[j]))
    return sheet.resize((1024,256), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-splats", type=int, default=300000)
    args = parser.parse_args()
    out = args.output / "v1_prop"
    if out.exists():
        parser.error(f"Choose a fresh output: {out} exists")
    source = args.recipe.read_bytes()
    data, meta = build(json.loads(source), args.max_splats)
    ply = splat_ply_bytes(data)
    image = preview(data)
    out.mkdir(parents=True)
    (out / "prop.ply").write_bytes(ply)
    (out / "recipe.json").write_bytes(source)
    image.save(out / "preview.png")
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(out, len(data), "splats")


if __name__ == "__main__":
    main()
