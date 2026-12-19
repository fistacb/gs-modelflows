"""Fit pitch (and optional roll), scale, and XZ offset of a detached 3DGS part to 2D design landmarks.

Detached parts (head, hands, ornaments) normalized with `step1_normalize.py --no-pitch`
lack a sole plane and often retain TripoSplat camera elevation pitch bias. This script
samples front-surface 3D points at rendered landmark pixels, minimizes weighted XZ
projection residuals against 2D design landmarks via `scipy.optimize.least_squares`,
and transforms the Gaussians with full covariance preservation (`transform_gaussians`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ply_io import read_ply, write_ply
from splat_ops import transform_gaussians, xyz_of


def load_pairs(pairs_path: Path):
    cfg = json.loads(pairs_path.read_text(encoding="utf-8"))
    pairs = cfg.get("pairs")
    if not pairs or len(pairs) < 3:
        raise ValueError("pairs-json must contain at least 3 landmark pairs under 'pairs'.")

    src_pts = np.array([p["source_px"] for p in pairs], dtype=np.float64)
    if "source_origin_px" in cfg and "source_height_px" in cfg:
        ox, oy = map(float, cfg["source_origin_px"])
        sh = float(cfg["source_height_px"])
    else:
        ox = float(0.5 * (src_pts[:, 0].min() + src_pts[:, 0].max()))
        oy = float(src_pts[:, 1].max())
        sh = max(float(src_pts[:, 1].max() - src_pts[:, 1].min()), 1.0)
    return pairs, (ox, oy), sh


def main():
    parser = argparse.ArgumentParser(
        description="Optimize pitch/scale/XZ of a detached 3DGS part against 2D design landmarks."
    )
    parser.add_argument("--ply", type=Path, required=True, help="Normalized part PLY (--no-pitch).")
    parser.add_argument("--views-json", type=Path, required=True, help="render_views.py metadata JSON.")
    parser.add_argument("--pairs-json", type=Path, required=True, help="Landmark pairs JSON.")
    parser.add_argument("--out-ply", type=Path, required=True, help="Output fitted PLY path.")
    parser.add_argument("--out-json", type=Path, default=None, help="Output fit report JSON path.")
    parser.add_argument("--view-key", type=str, default="full", help="Framing key in views-json (default: full).")
    parser.add_argument("--k-near", type=int, default=18, help="Neighbors for surface depth sampling (default: 18).")
    parser.add_argument("--depth-quantile", type=float, default=0.15, help="Front surface Y quantile (default: 0.15).")
    parser.add_argument("--pitch-bounds", type=float, nargs=2, default=[-35.0, 40.0], help="Pitch bounds in deg.")
    parser.add_argument("--scale-bounds", type=float, nargs=2, default=[0.70, 1.30], help="Scale bounds.")
    parser.add_argument("--allow-roll", action="store_true", help="Also optimize small roll angle around Y (-15..15 deg).")
    args = parser.parse_args()

    data, _ = read_ply(args.ply)
    xyz = xyz_of(data)
    views = json.loads(args.views_json.read_text(encoding="utf-8"))
    frame = views["framing"][args.view_key]
    unit = float(views["units_per_px"][args.view_key])
    cx, bz, _ = frame["target"]
    mid = float(views["size"]) / 2.0

    pairs, (ox, oy), sh = load_pairs(args.pairs_json)
    active = np.flatnonzero(data["opacity"] > 0.0)
    if len(active) < args.k_near:
        active = np.arange(len(data))

    sampled, reference, weights = [], [], []
    evidence = {}
    for entry in pairs:
        name = str(entry["name"])
        mx, my = map(float, entry["model_px"])
        sx, sy = map(float, entry["source_px"])
        w = float(entry.get("weight", 1.0))

        x = float(cx + (mx - mid) * unit)
        z = float(-bz + (mid - my) * unit)
        d2 = (xyz[active, 0] - x) ** 2 + (xyz[active, 2] - z) ** 2
        k = min(args.k_near, len(active))
        near = active[np.argpartition(d2, k - 1)[:k]]
        y = float(np.quantile(xyz[near, 1], args.depth_quantile))

        sampled.append([x, y, z])
        reference.append([(sx - ox) / sh, (oy - sy) / sh])
        weights.append(w)
        evidence[name] = {
            "candidate_pixel": [mx, my],
            "source_pixel": [sx, sy],
            "weight": w,
            "xyz_probe": [x, y, z],
        }

    p = np.asarray(sampled, dtype=np.float64)
    src_ref = np.asarray(reference, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)

    def apply_xform(q, pitch_deg, roll_deg, scale, tx, tz):
        rot = Rotation.from_euler("xy", [pitch_deg, roll_deg], degrees=True)
        return rot.apply(q) * scale + np.array([tx, 0.0, tz], dtype=np.float64)

    def residual_no_rot(par):
        s, tx, tz = par
        return ((apply_xform(p, 0.0, 0.0, s, tx, tz)[:, [0, 2]] - src_ref) * w_arr[:, None]).ravel()

    base_fit = least_squares(residual_no_rot, x0=[1.0, 0.0, 0.0])
    s0, tx0, tz0 = base_fit.x

    if args.allow_roll:
        def residual_full(par):
            pitch, roll, s, tx, tz = par
            return ((apply_xform(p, pitch, roll, s, tx, tz)[:, [0, 2]] - src_ref) * w_arr[:, None]).ravel()

        x0 = [10.0, 0.0, s0, tx0, tz0]
        lo = [args.pitch_bounds[0], -15.0, args.scale_bounds[0], -0.4, -0.4]
        hi = [args.pitch_bounds[1], 15.0, args.scale_bounds[1], 0.4, 0.4]
        fit = least_squares(residual_full, x0=x0, bounds=(lo, hi))
        pitch_deg, roll_deg, scale, tx, tz = [float(v) for v in fit.x]
    else:
        def residual_full(par):
            pitch, s, tx, tz = par
            return ((apply_xform(p, pitch, 0.0, s, tx, tz)[:, [0, 2]] - src_ref) * w_arr[:, None]).ravel()

        x0 = [10.0, s0, tx0, tz0]
        lo = [args.pitch_bounds[0], args.scale_bounds[0], -0.4, -0.4]
        hi = [args.pitch_bounds[1], args.scale_bounds[1], 0.4, 0.4]
        fit = least_squares(residual_full, x0=x0, bounds=(lo, hi))
        pitch_deg, scale, tx, tz = [float(v) for v in fit.x]
        roll_deg = 0.0

    rms_base = float(np.sqrt(np.mean(base_fit.fun ** 2)))
    rms_fit = float(np.sqrt(np.mean(fit.fun ** 2)))
    base_xz = apply_xform(p, 0.0, 0.0, s0, tx0, tz0)[:, [0, 2]]
    fit_xz = apply_xform(p, pitch_deg, roll_deg, scale, tx, tz)[:, [0, 2]]

    for i, entry in enumerate(pairs):
        name = str(entry["name"])
        evidence[name]["initial_fit_error_xz"] = (base_xz[i] - src_ref[i]).tolist()
        evidence[name]["fitted_error_xz"] = (fit_xz[i] - src_ref[i]).tolist()

    out_data, cov_metrics = transform_gaussians(
        data,
        lambda q: apply_xform(q, pitch_deg, roll_deg, scale, tx, tz),
    )
    args.out_ply.parent.mkdir(parents=True, exist_ok=True)
    write_ply(args.out_ply, out_data)

    report = {
        "source_ply": str(args.ply),
        "output_ply": str(args.out_ply),
        "source_origin_px": [ox, oy],
        "source_height_px": sh,
        "pitch_deg": pitch_deg,
        "roll_deg": roll_deg,
        "scale": scale,
        "offset_xz": [tx, tz],
        "weighted_baseline_rms": rms_base,
        "weighted_fit_rms": rms_fit,
        "covariance": cov_metrics,
        "features": evidence,
    }
    out_json = args.out_json or args.out_ply.with_suffix(".fit.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "pitch_deg": round(pitch_deg, 3),
        "roll_deg": round(roll_deg, 3),
        "scale": round(scale, 4),
        "weighted_baseline_rms": round(rms_base, 5),
        "weighted_fit_rms": round(rms_fit, 5),
        "det_min": cov_metrics["det_min"],
        "out_ply": str(args.out_ply),
    }, indent=2))


if __name__ == "__main__":
    main()
