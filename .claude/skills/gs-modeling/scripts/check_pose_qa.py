"""Generic structural & twist QA checker for posed 3DGS characters (with optional prop/weapon).

Checks:
  1. Finite attributes (NaN/Inf == 0) and body floater ratio.
  2. Per-bone local rotation & axial twist warnings from pose JSON (catches hip/shoulder candy-wrapper).
  3. Rest-vs-posed per-bone surface stretch ratio (p95, p99, torn > 1.8x) via kNN spacing.
  4. Optional weapon/prop penetration check against non-hand body splats.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ply_io import read_ply
from splat_ops import sigmoid, xyz_of


def main():
    parser = argparse.ArgumentParser(description="Run structural, twist, stretch, and penetration QA on a posed 3DGS model.")
    parser.add_argument("--rest-ply", type=Path, required=True, help="Neutral rest-pose PLY matching skin_weights.npz order.")
    parser.add_argument("--posed-ply", type=Path, required=True, help="Posed body PLY (same leading vertex order as rest-ply).")
    parser.add_argument("--skin-weights", type=Path, required=True, help="skin_weights.npz with 'weights' and 'bone_names'.")
    parser.add_argument("--pose-json", type=Path, default=None, help="Optional pose JSON with rotation_matrices and grip_positions.")
    parser.add_argument("--prop-ply", type=Path, default=None, help="Optional posed weapon/prop PLY for penetration check.")
    parser.add_argument("--grip-radius", type=float, default=0.09, help="Radius around grip_positions excluded from prop penetration check.")
    parser.add_argument("--twist-warn-deg", type=float, default=35.0, help="Warn when thigh/upper_arm Z-twist exceeds this angle.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output JSON report path.")
    args = parser.parse_args()

    rest, _ = read_ply(args.rest_ply)
    posed, _ = read_ply(args.posed_ply)
    bind = np.load(args.skin_weights)
    w = bind["weights"]
    names = bind["bone_names"].tolist()
    n = len(w)

    nan_inf = int(sum((~np.isfinite(posed[k])).sum() for k in posed.dtype.names))
    r_xyz = xyz_of(rest[:n])
    p_xyz = xyz_of(posed[:n])
    vis = sigmoid(posed[:n]["opacity"]) > 0.25

    d_rest, _ = cKDTree(r_xyz[vis]).query(r_xyz[vis], k=7)
    d_pose, _ = cKDTree(p_xyz[vis]).query(p_xyz[vis], k=7)
    pose_mean = d_pose[:, 1:].mean(axis=1)
    ratio = pose_mean / np.maximum(d_rest[:, 1:].mean(axis=1), 1e-6)

    med = float(np.median(pose_mean))
    iqr = float(np.percentile(pose_mean, 75) - np.percentile(pose_mean, 25))
    floaters = int((pose_mean > med + 8.0 * iqr).sum())

    dom = np.argmax(w[vis], axis=1)
    stretch_by_bone = {}
    warnings = []
    for i, bn in enumerate(names):
        m = dom == i
        if m.sum() < 20:
            continue
        r_sub = ratio[m]
        p99 = float(np.percentile(r_sub, 99))
        torn = int((r_sub > 1.8).sum())
        stretch_by_bone[bn] = {
            "pts": int(m.sum()),
            "stretch_p95": round(float(np.percentile(r_sub, 95)), 3),
            "stretch_p99": round(p99, 3),
            "torn_gt_1_8x": torn,
        }
        if p99 > 1.75 or torn > 150:
            warnings.append(f"HIGH_STRETCH:{bn} (p99={p99:.3f}, torn={torn})")

    twist_report = {}
    meta = {}
    if args.pose_json is not None and args.pose_json.exists():
        meta = json.loads(args.pose_json.read_text(encoding="utf-8"))
        rot_mats = meta.get("rotation_matrices", {})
        for bn, mat in rot_mats.items():
            eul = Rotation.from_matrix(np.asarray(mat)).as_euler("xyz", degrees=True)
            twist_report[bn] = [round(float(v), 2) for v in eul]
            if bn.startswith("thigh_") and abs(eul[2]) > args.twist_warn_deg:
                warnings.append(f"EXCESS_TWIST:{bn} (z={eul[2]:.1f} deg > {args.twist_warn_deg} deg)")
            elif bn.startswith("upper_arm_") and abs(eul[0]) > args.twist_warn_deg:
                warnings.append(f"EXCESS_TWIST:{bn} (x={eul[0]:.1f} deg > {args.twist_warn_deg} deg)")

    prop_report = None
    if args.prop_ply is not None and args.prop_ply.exists():
        prop, _ = read_ply(args.prop_ply)
        s_xyz = xyz_of(prop)[sigmoid(prop["opacity"]) > 0.25]
        b_vis = xyz_of(posed)[sigmoid(posed["opacity"]) > 0.25]
        mask = np.ones(len(b_vis), dtype=bool)
        for gp in meta.get("grip_positions", {}).values():
            mask &= np.linalg.norm(b_vis - np.asarray(gp), axis=1) > args.grip_radius
        d_sp, _ = cKDTree(s_xyz).query(b_vis[mask], k=1)
        min_mm = float(d_sp.min()) * 1000.0
        pen_pts = int((d_sp < 0.005).sum())
        prop_report = {
            "min_dist_non_hand_mm": round(min_mm, 2),
            "penetrating_pts_lt_5mm": pen_pts,
        }
        if pen_pts > 0:
            warnings.append(f"PROP_PENETRATION:{pen_pts} pts < 5mm (min={min_mm:.2f} mm)")

    report = {
        "status": "PASS" if (nan_inf == 0 and len(warnings) == 0) else "WARN",
        "nan_inf": nan_inf,
        "floater_pct": round(100.0 * floaters / max(int(vis.sum()), 1), 4),
        "warnings": warnings,
        "stretch_by_bone": stretch_by_bone,
        "euler_xyz_deg": twist_report,
        "prop_clearance": prop_report,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
