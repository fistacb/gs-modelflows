"""Select part splat IDs from a v3 NPZ using box, 2D polygon, depth, color, 3D CC, and exclusions.

With --out (.npy / .json / .txt), saves all matching IDs and prints only a compact JSON summary.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def load_id_file(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, allow_pickle=False).astype(np.int64).ravel()
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(raw, dict) and "ids" in raw:
            raw = raw["ids"]
        return np.asarray(raw, dtype=np.int64).ravel()
    if suffix == ".txt":
        tokens = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                tokens.extend(tok for tok in line.replace(",", " ").split() if tok)
        return np.array([int(t) for t in tokens], dtype=np.int64)
    raise ValueError(f"Unsupported ID file: {path}")


def point_in_poly(xy: np.ndarray, poly_pts: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon (no matplotlib dependency)."""
    x, y = xy[:, 0], xy[:, 1]
    inside = np.zeros(len(xy), dtype=bool)
    n = len(poly_pts)
    x1, y1 = poly_pts[-1]
    for i in range(n):
        x2, y2 = poly_pts[i]
        cond = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1)
        inside ^= cond
        x1, y1 = x2, y2
    return inside


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cloud", type=Path, help="v3 stage .npz (xyz, rgb, opacity)")
    ap.add_argument("--box", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    ap.add_argument("--poly", type=float, nargs="+", help="2D polygon x0 y0 x1 y1 ... (front pixels)")
    ap.add_argument("--z-range", type=float, nargs=2, metavar=("Z0", "Z1"))
    ap.add_argument("--rgb-min", type=float, nargs=3, metavar=("R", "G", "B"))
    ap.add_argument("--rgb-max", type=float, nargs=3, metavar=("R", "G", "B"))
    ap.add_argument("--min-r-minus-b", type=float, default=None, help="Select warm/reddish splats (R - B >= val)")
    ap.add_argument("--opacity", type=float, default=0.0, help="Minimum opacity (default 0.0 to include soft edges)")
    ap.add_argument("--exclude", type=Path, action="append", default=[], help="Exclude IDs from file(s)")
    ap.add_argument("--cc-radius", type=float, default=None, help="Keep largest 3D connected component within radius")
    ap.add_argument("--limit", type=int, default=5, help="Sample ID count in summary (or full limit without --out)")
    ap.add_argument("--out", type=Path, help="Save all matching IDs (.npy, .json, or .txt)")
    args = ap.parse_args()

    data = np.load(args.cloud, allow_pickle=False)
    p, rgb, op = data["xyz"], data["rgb"], data["opacity"]
    mask = op >= args.opacity

    if args.box is not None:
        b = args.box
        mask &= ((p >= b[:3]) & (p <= b[3:])).all(axis=1)
    if args.poly is not None:
        if len(args.poly) < 6 or len(args.poly) % 2 != 0:
            ap.error("--poly needs at least 3 (x, y) pairs")
        poly = np.array(args.poly, float).reshape(-1, 2)
        mask &= point_in_poly(p[:, :2], poly)
    if args.z_range is not None:
        mask &= (p[:, 2] >= args.z_range[0]) & (p[:, 2] <= args.z_range[1])
    if args.rgb_min is not None:
        mask &= (rgb >= np.array(args.rgb_min, float)).all(axis=1)
    if args.rgb_max is not None:
        mask &= (rgb <= np.array(args.rgb_max, float)).all(axis=1)
    if args.min_r_minus_b is not None:
        mask &= (rgb[:, 0] - rgb[:, 2]) >= args.min_r_minus_b
    for ex_path in args.exclude:
        ex_ids = load_id_file(ex_path)
        ex_ids = ex_ids[(ex_ids >= 0) & (ex_ids < len(p))]
        mask[ex_ids] = False

    ids = np.where(mask)[0].astype(np.int64)
    if args.cc_radius is not None and len(ids) > 1:
        tree = cKDTree(p[ids])
        pairs = tree.query_pairs(r=args.cc_radius, output_type="ndarray")
        if len(pairs):
            n = len(ids)
            adj = csr_matrix(
                (np.ones(len(pairs) * 2), (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
                shape=(n, n),
            )
            _, labels = connected_components(adj, directed=False)
            largest = int(np.argmax(np.bincount(labels)))
            ids = ids[labels == largest]

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        suffix = args.out.suffix.lower()
        if suffix == ".npy":
            np.save(args.out, ids)
        elif suffix == ".json":
            args.out.write_text(json.dumps(ids.tolist()), encoding="utf-8")
        elif suffix == ".txt":
            args.out.write_text("\n".join(map(str, ids.tolist())) + ("\n" if len(ids) else ""), encoding="utf-8")
        else:
            ap.error("--out must end with .npy, .json, or .txt")
        summary = dict(
            total=int(len(ids)),
            out=str(args.out),
            sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
            sample_ids=ids[:args.limit].tolist(),
        )
        if len(ids):
            summary.update(
                xyz_min=p[ids].min(axis=0).round(2).tolist(),
                xyz_max=p[ids].max(axis=0).round(2).tolist(),
                rgb_mean=rgb[ids].mean(axis=0).round(3).tolist(),
            )
        print(json.dumps(summary))
    else:
        take = ids[:args.limit]
        print(json.dumps(dict(total=int(len(ids)), ids=take.tolist(), xyz=p[take].round(2).tolist(),
                              rgb=rgb[take].round(3).tolist())))


if __name__ == "__main__":
    main()
