"""Inspect actual splat rows and weights without executing a model's runtime."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(root):
    def load(name):
        return json.loads((root / name).read_text(encoding="utf-8-sig"))

    static = (root / "parts.json").exists() and not (root / "master.ply").exists()
    info = load("parts.json" if static else "expressions.json")
    layers = info["layers"] if static else load("layers.json")
    blob = (root / ("static.ply" if static else "master.ply")).read_bytes()
    header, sep, raw = blob.partition(b"end_header\n")
    if not sep or b"format binary_little_endian" not in header or header.count(b"property float ") != 17:
        raise ValueError("expected 17-float binary GS PLY")
    data = np.frombuffer(raw, "<f4").reshape(-1, 17)
    if f"element vertex {len(data)}\n".encode() not in header or not np.isfinite(data).all():
        raise ValueError("bad PLY size or nonfinite values")
    n = len(data)
    bones = {}
    if not static:
        if digest(blob) != info["sha256"]:
            raise ValueError("master does not match expressions")
        bones = load("rig_skeleton.json")["bones"]
        with np.load(root / "skin_weights.npz", allow_pickle=False) as weights:
            w = weights["weights"]
            if weights["bone_names"].tolist() != list(bones) or w.shape != (n, len(bones)):
                raise ValueError("bone order or weight shape mismatch")
        if np.min(w) < 0 or not np.allclose(w.sum(1), 1, atol=1e-5):
            raise ValueError("invalid weights")
        seen = set()
        for name, bone in bones.items():
            if bone["parent"] not in (seen if seen else {None}):
                raise ValueError(f"bad hierarchy at {name}")
            seen.add(name)
        for name, key in info.get("keys", {}).items():
            f = Path(key["file"])
            if f.name != str(f):
                raise ValueError("expected local key filename")
            rows = np.fromfile(root / f, dtype=[("id", "<u4"), ("delta", "<f4", 3)])
            if (len(rows) != key["records"] or rows.nbytes != (root / f).stat().st_size
                    or (rows["id"] >= n).any() or not np.isfinite(rows["delta"]).all()):
                raise ValueError(f"invalid key {name}")
    start, result = 0, {}
    for name, part in sorted(info["parts"].items(), key=lambda item: item[1]["start"]):
        stop = part["stop"]
        if part["start"] != start or part["index"] != len(result) or not start < stop <= n:
            raise ValueError(f"bad part span at {name}")
        tags = sorted(k for k, ids in layers.items() if part["index"] in ids)
        result[name] = (digest(data[start:stop]), part.get("bone") if static else digest(
            np.ascontiguousarray(w[start:stop])), tags)
        start = stop
    if start != n or any(not 0 <= i < len(result) for ids in layers.values() for i in ids):
        raise ValueError("missing parts or invalid layer")
    return result, bones


def compare(before, after, allow):
    old, skeleton = before
    new, current = after
    if skeleton != current or list(skeleton) != list(current):
        raise ValueError("skeleton changed")
    if set(allow) - (old.keys() | new.keys()):
        raise ValueError("unknown allowed part")
    changed = {p for p in old.keys() | new.keys() if old.get(p) != new.get(p)}
    if changed - set(allow):
        raise ValueError(f"unexpected edits: {sorted(changed - set(allow))}")
    return sorted(changed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--before", type=Path)
    p.add_argument("--allow", nargs="+", default=[])
    args = p.parse_args()
    state = read(args.model)
    if args.before:
        print("Changed:", compare(read(args.before), state, args.allow))
    print(len(state[0]), "parts,", len(state[1]), "bones")
