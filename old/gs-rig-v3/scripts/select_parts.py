"""Select part splat IDs from a v3 NPZ using box, 2D polygon, depth, color, 3D CC, and exclusions.

With --out (.npy / .json / .txt), saves all matching IDs and prints only a compact JSON summary.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Fast vectorized sRGB [0,1] -> CIE Lab (D65) with zero extra dependencies."""
    c = np.clip(rgb, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = lin @ M.T
    xyz /= np.array([0.95047, 1.0, 1.08883])
    eps, kappa = 216.0 / 24389.0, 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16.0) / 116.0)
    L = 116.0 * f[:, 1] - 16.0
    a = 500.0 * (f[:, 0] - f[:, 1])
    b = 200.0 * (f[:, 1] - f[:, 2])
    return np.column_stack([L, a, b])


def eval_selector(p: np.ndarray, rgb: np.ndarray, op: np.ndarray, spec: dict, valid_mask: np.ndarray) -> np.ndarray:
    m = valid_mask & (op >= float(spec.get("opacity", 0.0)))
    if "box" in spec:
        b = spec["box"]
        m &= ((p >= b[:3]) & (p <= b[3:])).all(axis=1)
    if "poly" in spec:
        m &= point_in_poly(p[:, :2], np.asarray(spec["poly"], float).reshape(-1, 2))
    if "z_range" in spec:
        z0, z1 = spec["z_range"]
        m &= (p[:, 2] >= z0) & (p[:, 2] <= z1)
    if "rgb_min" in spec:
        m &= (rgb >= np.asarray(spec["rgb_min"], float)).all(axis=1)
    if "rgb_max" in spec:
        m &= (rgb <= np.asarray(spec["rgb_max"], float)).all(axis=1)
    if "min_r_minus_b" in spec:
        m &= (rgb[:, 0] - rgb[:, 2]) >= float(spec["min_r_minus_b"])
    if "max_lum" in spec:
        lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        m &= lum <= float(spec["max_lum"])
    if "min_lum" in spec:
        lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        m &= lum >= float(spec["min_lum"])
    return np.where(m)[0]


def run_segment(p: np.ndarray, rgb: np.ndarray, op: np.ndarray, seg_path: Path, out_dir: Path, exclude_paths: list):
    """Multi-seed color-weighted 3D geodesic segmentation (exclusive, color-barriered part IDs)."""
    cfg = json.loads(seg_path.read_text(encoding="utf-8-sig"))
    k_nn = int(cfg.get("k", 10))
    color_weight = float(cfg.get("color_weight", 4.0))
    color_scale = float(cfg.get("color_scale", 14.0))
    max_edge = float(cfg.get("max_edge", 18.0))

    valid = np.ones(len(p), dtype=bool)
    for ex in exclude_paths:
        ex_ids = load_id_file(ex)
        ex_ids = ex_ids[(ex_ids >= 0) & (ex_ids < len(p))]
        valid[ex_ids] = False
    for ex_rel in cfg.get("exclude", []):
        ex_ids = load_id_file((seg_path.parent / ex_rel).resolve())
        ex_ids = ex_ids[(ex_ids >= 0) & (ex_ids < len(p))]
        valid[ex_ids] = False

    sub_idx = np.where(valid)[0]
    p_sub = p[sub_idx]
    lab_sub = rgb_to_lab(rgb[sub_idx])
    n_sub = len(sub_idx)
    if n_sub < 2:
        raise ValueError("too few points for segmentation")

    # Build symmetric color-weighted 3D kNN graph
    k_eff = min(k_nn + 1, n_sub)
    tree = cKDTree(p_sub)
    d3, nbr = tree.query(p_sub, k=k_eff)
    src = np.repeat(np.arange(n_sub), k_eff - 1)
    dst = nbr[:, 1:].ravel()
    dist3 = d3[:, 1:].ravel()
    ok = (dist3 > 0.0) & (dist3 <= max_edge)
    src, dst, dist3 = src[ok], dst[ok], dist3[ok]
    d_lab = np.linalg.norm(lab_sub[src] - lab_sub[dst], axis=1)
    w = dist3 * (1.0 + color_weight * (d_lab / color_scale) ** 2)
    # Symmetrize by adding reverse edges
    graph = csr_matrix((np.r_[w, w], (np.r_[src, dst], np.r_[dst, src])), shape=(n_sub, n_sub))

    # Map global index -> sub index
    g2s = np.full(len(p), -1, dtype=np.int64)
    g2s[sub_idx] = np.arange(n_sub, dtype=np.int64)

    seeds_cfg = cfg["seeds"]
    names = list(seeds_cfg.keys())
    dist_mat = np.full((len(names), n_sub), np.inf, dtype=float)
    seed_counts = {}
    for ci, name in enumerate(names):
        g_seeds = eval_selector(p, rgb, op, seeds_cfg[name], valid)
        s_seeds = g2s[g_seeds]
        s_seeds = s_seeds[s_seeds >= 0]
        if len(s_seeds) == 0:
            raise ValueError(f"segment seed {name!r} matched 0 points")
        seed_counts[name] = int(len(s_seeds))
        dist_mat[ci] = dijkstra(graph, directed=False, indices=s_seeds, min_only=True)

    best_c = np.argmin(dist_mat, axis=0)
    best_d = dist_mat[best_c, np.arange(n_sub)]
    reachable = np.isfinite(best_d)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for ci, name in enumerate(names):
        sel_sub = np.where(reachable & (best_c == ci))[0]
        g_ids = np.sort(sub_idx[sel_sub].astype(np.int64))
        out_p = out_dir / f"{name}.npy"
        np.save(out_p, g_ids)
        entry = dict(
            seeds=seed_counts[name],
            total=int(len(g_ids)),
            out=str(out_p),
            sha256=hashlib.sha256(out_p.read_bytes()).hexdigest(),
        )
        if len(g_ids):
            entry["rgb_mean"] = rgb[g_ids].mean(axis=0).round(3).tolist()
        summary[name] = entry
    print(json.dumps(summary, indent=2))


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
    ap.add_argument("--segment", type=Path, help="Multi-seed color+3D geodesic segmentation JSON")
    ap.add_argument("--out-dir", type=Path, help="Output directory for --segment .npy files")
    args = ap.parse_args()

    data = np.load(args.cloud, allow_pickle=False)
    p, rgb, op = data["xyz"], data["rgb"], data["opacity"]
    if args.segment is not None:
        if args.out_dir is None:
            ap.error("--segment requires --out-dir")
        run_segment(p, rgb, op, args.segment, args.out_dir, args.exclude)
        return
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
