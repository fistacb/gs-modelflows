"""Build measured human layers using the shared geometry and PLY helpers."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Locate the bundled package, canonical checkout, or repository agent mirror.
_skill = Path(__file__).resolve().parents[1]
for _root in (_skill, _skill.parent.parent, _skill.parent.parent.parent):
    if (_root / "shared" / "geometry.py").is_file():
        sys.path.insert(0, str(_root))
        break
else:
    raise ImportError("Missing shared geometry. Install this skill with install_skills.py --target codex --only gs-character-modeling.")

from shared.geometry import Profile
from shared.texture_sampling import rgb, sample
from shared.ply_io import splat_ply_bytes


def sections(rows):
    """Convert aligned y, left, right, rear, front limits to Profile sections."""
    r = np.asarray(rows, float)
    if r.ndim != 2 or r.shape[1] != 5 or len(r) < 3 or not np.isfinite(r).all():
        raise ValueError("expected at least three finite five-column sections")
    y, left, right, rear, front = r.T
    if (np.diff(y) <= 0).any() or (right < left).any() or (front < rear).any():
        raise ValueError("check row order and silhouette limits")
    return np.column_stack([y, (left + right)/2, (right - left)/2, front, rear])


def measure(front, side, heights, origin, facing=-1):
    """L masks on aligned grids. Do not join separate silhouettes."""
    if facing not in (-1, 1):
        raise ValueError("facing must be -1 or 1")
    rows = []
    for y in heights:
        spans = []
        for mask in (front, side):
            if mask.ndim != 2 or not 0 <= y < len(mask):
                raise ValueError(f"bad mask or height {y}")
            xs = np.flatnonzero(mask[y])
            if not len(xs) or np.any(np.diff(xs) > 1):
                raise ValueError(f"empty or disconnected row {y}, split or repair mask")
            spans.append(xs[[0, -1]])
        depth = sorted(facing * (spans[1] - origin))
        rows.append([y, *spans[0], *depth])
    return np.asarray(rows, float).tolist()


def build(config, output):
    cfg = json.loads(config.read_text(encoding="utf-8-sig"))
    cx, floor, unit = cfg["frame"]
    if not np.isfinite(cfg["frame"]).all() or unit <= 0:
        raise ValueError("invalid frame")
    parts, layers, blocks, start = {}, {}, [], 0

    def load(name, mode):
        with Image.open(config.parent / name) as im:
            return np.array(im.convert(mode))

    for item in cfg["parts"]:
        name = item["id"]
        if not name or name in parts:
            raise ValueError(f"empty or duplicate part {name}")
        if "masks" in item:
            if "rows" in item:
                raise ValueError("choose rows or masks")
            front, side = [load(f, "L") > 127 for f in item["masks"]]
            rows = measure(front, side, item["heights"], item["origin"], item["facing"])
        else:
            rows = item["rows"]
        profile = Profile(dict(item, sections=sections(rows)))
        step = item.get("step", cfg["step"])
        if not np.isfinite(step) or step <= 0:
            raise ValueError("invalid sampling step")
        seed = hashlib.sha256(json.dumps([cfg.get("seed", 0), name]).encode()).digest()
        q, front = profile.rings(step, np.random.default_rng(int.from_bytes(seed[:8], "big")))
        x, y, z = q.T
        colors = np.tile(rgb(item["color"]), (len(q), 1))
        for key, mask, u in (("front", front, x), ("back", ~front, 2*cx-x)):
            if key in item:
                img = load(item[key], "RGBA")
                tex = sample(img, u, y)
                valid = mask & (u >= 0) & (u < img.shape[1]) & (y >= 0) & (y < len(img))
                alpha = (tex[:, 3] / 255 * valid)[:, None]
                colors += (tex[:, :3] - colors) * alpha
        data = np.zeros((len(q), 17), "<f4")
        data[:, :3] = np.column_stack([x-cx, -z, floor-y]) / unit
        data[:, 6:9] = (colors/255 - .5) / .28209479
        data[:, 9] = np.log(49)
        data[:, 10:13] = np.log(.77 * step / unit)
        data[:, 13] = 1
        if not len(data) or not np.isfinite(data).all():
            raise ValueError(name)
        index = len(parts)
        layers.setdefault(item["layer"], []).append(index)
        parts[name] = dict(index=index, start=start, stop=start+len(data), bone=item["bone"],
                           hash=hashlib.sha256(data.tobytes()).hexdigest(), rows=rows)
        blocks.append(data)
        start += len(data)
    payload = splat_ply_bytes(np.vstack(blocks))
    output.mkdir(parents=True, exist_ok=False)
    (output / "static.ply").write_bytes(payload)
    (output / "parts.json").write_text(json.dumps(dict(frame=cfg["frame"], parts=parts,
        layers=layers), ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.config, args.output)
