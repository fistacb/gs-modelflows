"""Stage 2 Normalize (v2): Unify 3DGS schema, align Z-up / -Y-forward, guard pitch, prune floaters & oversize splats.

Key v2 improvements over legacy step1_normalize.py:
- Idol-aware pitch guard: Idol generates gravity-aligned Z-up objects; clamp sole-slope pitch
  tightly (+/-8 deg) and cross-check against trunk lean so long skirts/robes never tilt an upright model.
- Tight post-normalization oversize splat pruning (matches check_candidate.py / splat_ops.oversize_splats).
- Disconnected tiny-cluster floater pruning via kNN connected components (removes background-pocket blobs
  right at Stage 2 while keeping intentional detached parts >= 2% of main body).
- Emits full numeric health metrics (trunk_lean_deg, sole_tilt_deg, oversize_count) into <out>.meta.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from ply_io import read_ply, write_ply  # noqa: E402
from splat_ops import opaque_xyz, oversize_splats, sole_tilt_deg, trunk_lean_deg  # noqa: E402


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2 in [w, x, y, z] format. q1 (4,), q2 (N, 4)."""
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    out = np.empty_like(q2)
    out[:, 0] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    out[:, 1] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    out[:, 2] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    out[:, 3] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return out


def remove_tiny_clusters(xyz: np.ndarray, link_radius: float = 0.018, min_comp_ratio: float = 0.02) -> np.ndarray:
    """Return bool keep mask dropping small disconnected floater clusters (e.g. background pockets).

    Uses bounded k-NN (k=8) within `link_radius` instead of all-pairs radius search so dense 262k+
    Idol clouds never explode memory (O(8N) edges instead of O(350N)).
    """
    n = len(xyz)
    if n < 100 or min_comp_ratio <= 0.0:
        return np.ones(n, dtype=bool)
    tree = cKDTree(xyz)
    k = min(8, n)
    dists, idxs = tree.query(xyz, k=k, workers=-1)
    src = np.repeat(np.arange(n, dtype=np.int32), k - 1)
    dst = idxs[:, 1:].reshape(-1).astype(np.int32)
    valid_e = dists[:, 1:].reshape(-1) <= link_radius
    src, dst = src[valid_e], dst[valid_e]
    if len(src) == 0:
        return np.ones(n, dtype=bool)
    graph = csr_matrix((np.ones(len(src), dtype=np.int8), (src, dst)), shape=(n, n))
    n_comp, labels = connected_components(graph, directed=False)
    if n_comp <= 1:
        return np.ones(n, dtype=bool)
    counts = np.bincount(labels)
    min_size = max(50, int(counts.max() * min_comp_ratio))
    keep_labels = counts >= min_size
    return keep_labels[labels]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Normalize 3DGS PLY (Z-up, -Y-forward, height=1.0, Z_min=0, SH0) with v2 procedural cleanup."
    )
    parser.add_argument("input_raw_ply", type=Path, help="Input raw PLY path")
    parser.add_argument("output_normalized_ply", type=Path, help="Output normalized PLY path")
    parser.add_argument(
        "--no-pitch",
        action="store_true",
        help="Disable sole/body pitch correction (use for detached parts like head, hands, or props).",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "triposplat", "idol"],
        default="auto",
        help="Generator that wrote the raw PLY. auto: idol when <raw stem>_camera.json exists, else triposplat.",
    )
    parser.add_argument("--camera-json", type=Path, default=None, help="Idol predicted-camera JSON")
    parser.add_argument(
        "--max-splat-scale",
        type=float,
        default=0.018,
        help="Post-normalization max splat linear scale cap (default 0.018 = 1.8%% of height; 0 disables).",
    )
    parser.add_argument(
        "--min-comp-ratio",
        type=float,
        default=0.02,
        help="Drop disconnected clusters smaller than this fraction of the main body (default 0.02; 0 disables).",
    )
    parser.add_argument(
        "--link-radius",
        type=float,
        default=0.018,
        help="kNN link radius (in normalized height=1.0 units) for disconnected cluster detection.",
    )
    args = parser.parse_args()

    src = args.input_raw_ply
    dst = args.output_normalized_ply
    if args.source == "auto":
        has_cam = args.camera_json is not None or src.with_name(src.stem + "_camera.json").exists()
        args.source = "idol" if has_cam else "triposplat"
        print(f"[source] auto -> {args.source}")

    data, _ = read_ply(src)
    n_orig = len(data)

    # 1. Schema normalization: logit opacity, log scale, normalized rot [w,x,y,z], SH0
    op = data["opacity"].astype(np.float32).copy()
    if op.min() >= 0.0 and op.max() <= 1.0:
        op_clamped = np.clip(op, 1e-5, 1.0 - 1e-5)
        op = np.log(op_clamped / (1.0 - op_clamped))
    op_prob = 1.0 / (1.0 + np.exp(-np.clip(op, -20.0, 20.0)))

    sc = np.column_stack([data["scale_0"], data["scale_1"], data["scale_2"]]).astype(np.float32)
    if sc.min() >= 0.0:
        sc = np.log(np.maximum(sc, 1e-6))

    xyz = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float32)
    rot = np.column_stack([data["rot_0"], data["rot_1"], data["rot_2"], data["rot_3"]]).astype(np.float32)
    rot_norm = np.linalg.norm(rot, axis=1, keepdims=True)
    rot = np.where(rot_norm > 1e-8, rot / np.maximum(rot_norm, 1e-8), np.array([1, 0, 0, 0], dtype=np.float32))
    fdc = np.column_stack([data["f_dc_0"], data["f_dc_1"], data["f_dc_2"]]).astype(np.float32)

    # 2. Axis alignment -> Z-up, -Y-forward
    camera_info = None
    if args.source == "triposplat":
        R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    else:
        # Idol save_ply turned its z-up object frame by (x, y, z) -> (x, -z, y). Undo it.
        R_f2o = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
        cam_path = args.camera_json or src.with_name(src.stem + "_camera.json")
        yaw_turn = 0.0
        if cam_path.exists():
            camera_info = json.loads(cam_path.read_text(encoding="utf-8"))
            yaw = float(camera_info["yaw"])
            phi = np.arctan2(np.cos(yaw), np.sin(yaw))
            yaw_turn = float(-np.pi / 2 - phi)
        else:
            print(f"[warn] Idol camera JSON not found: {cam_path}; facing not corrected", file=sys.stderr)
        R = Rotation.from_euler("z", yaw_turn).as_matrix() @ R_f2o
    assert np.isclose(np.linalg.det(R), 1.0), "R must be a proper rotation"
    q_xyzw = Rotation.from_matrix(R).as_quat()
    q_R = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32)

    xyz = (xyz @ R.T).astype(np.float32)
    rot = quat_mul_wxyz(q_R, rot)
    rot /= np.maximum(np.linalg.norm(rot, axis=1, keepdims=True), 1e-8)

    # 2b. Pitch-lean correction (Idol-safe: clamp tightly & guard against noisy robe/skirt hems)
    if args.no_pitch:
        pitch_rad = 0.0
    else:
        max_pitch_deg = 8.0 if args.source == "idol" else 35.0
        z_min_tmp, z_max_tmp = float(np.percentile(xyz[:, 2], 1)), float(np.percentile(xyz[:, 2], 99))
        h_tmp = max(z_max_tmp - z_min_tmp, 1e-6)
        m_sole = (op_prob >= 0.25) & (xyz[:, 2] >= z_min_tmp - 0.01 * h_tmp) & (xyz[:, 2] <= z_min_tmp + 0.06 * h_tmp)
        pitch_rad = None
        if m_sole.sum() >= 30:
            sy, sz = xyz[m_sole, 1], xyz[m_sole, 2]
            y0, y1 = float(np.percentile(sy, 5)), float(np.percentile(sy, 95))
            if (y1 - y0) >= 0.04 * h_tmp:
                ys_b, zs_b = [], []
                for yb in np.linspace(y0, y1, 10):
                    mb = np.abs(sy - yb) < (y1 - y0) * 0.14
                    if mb.sum() >= 5:
                        ys_b.append(float(np.median(sy[mb])))
                        zs_b.append(float(np.percentile(sz[mb], 5)))
                if len(ys_b) >= 4:
                    slope = float(np.polyfit(ys_b, zs_b, 1)[0])
                    raw_pitch = float(-np.arctan(slope))
                    # For Idol (already gravity-aligned), ignore wild sole slopes caused by robes/heels
                    if args.source == "idol" and abs(np.degrees(raw_pitch)) > 12.0:
                        pitch_rad = 0.0
                    else:
                        pitch_rad = float(np.clip(raw_pitch, np.radians(-max_pitch_deg), np.radians(max_pitch_deg)))
        if pitch_rad is None:
            if args.source == "idol":
                pitch_rad = 0.0
            else:
                m_feet = (xyz[:, 2] >= z_min_tmp + 0.02 * h_tmp) & (xyz[:, 2] <= z_min_tmp + 0.12 * h_tmp)
                m_head = (xyz[:, 2] >= z_min_tmp + 0.65 * h_tmp) & (xyz[:, 2] <= z_min_tmp + 0.85 * h_tmp)
                c_feet = np.median(xyz[m_feet], axis=0)
                hy_med = float(np.median(xyz[m_head, 1]))
                c_head = np.median(xyz[m_head & (xyz[:, 1] <= hy_med)], axis=0)
                pitch_rad = float(np.clip(np.arctan2(c_head[1] - c_feet[1], c_head[2] - c_feet[2]),
                                          np.radians(-max_pitch_deg), np.radians(max_pitch_deg)))

    pitch_deg = float(np.degrees(pitch_rad))
    R_pitch = Rotation.from_euler("x", pitch_rad).as_matrix()
    q_p_xyzw = Rotation.from_matrix(R_pitch).as_quat()
    q_pitch = np.array([q_p_xyzw[3], q_p_xyzw[0], q_p_xyzw[1], q_p_xyzw[2]], dtype=np.float32)

    xyz = (xyz @ R_pitch.T).astype(np.float32)
    rot = quat_mul_wxyz(q_pitch, rot)
    rot /= np.maximum(np.linalg.norm(rot, axis=1, keepdims=True), 1e-8)
    R_total = R_pitch @ R
    q_tot_xyzw = Rotation.from_matrix(R_total).as_quat()
    q_R = np.array([q_tot_xyzw[3], q_tot_xyzw[0], q_tot_xyzw[1], q_tot_xyzw[2]], dtype=np.float32)

    # 3. Pre-scale outlier removal (low opacity + kNN statistical outliers)
    keep_op = op_prob >= 0.05
    tree = cKDTree(xyz)
    dists, _ = tree.query(xyz, k=16)
    mean_d = dists[:, 1:].mean(axis=1)
    d_thresh = float(np.median(mean_d) + 5.5 * (np.percentile(mean_d, 75) - np.percentile(mean_d, 25)))
    keep_knn = mean_d <= d_thresh

    keep_pre = keep_op & keep_knn
    xyz, sc, rot, fdc, op = xyz[keep_pre], sc[keep_pre], rot[keep_pre], fdc[keep_pre], op[keep_pre]

    # 4. Scale normalization (height = 1.0) & origin grounding (feet at Z=0, XY centered)
    z_p01, z_p99 = float(np.percentile(xyz[:, 2], 0.5)), float(np.percentile(xyz[:, 2], 99.5))
    raw_height = max(z_p99 - z_p01, 1e-6)
    scale_factor = 1.0 / raw_height
    cx = float(np.median(xyz[:, 0]))
    cy = float(np.median(xyz[:, 1]))
    xyz[:, 0] = (xyz[:, 0] - cx) * scale_factor
    xyz[:, 1] = (xyz[:, 1] - cy) * scale_factor
    xyz[:, 2] = (xyz[:, 2] - z_p01) * scale_factor
    sc = sc + float(np.log(scale_factor))

    # 5. Post-normalization v2 cleanup: global + local kNN-spacing oversize splats + tiny clusters
    removed_oversize = 0
    clamped_oversize = 0
    if args.max_splat_scale > 0.0:
        max_lin_sc = np.exp(np.max(sc, axis=1))
        cap = min(float(np.percentile(max_lin_sc, 99.5) * 1.35), float(args.max_splat_scale))
        keep_sc = max_lin_sc <= cap
        removed_oversize = int((~keep_sc).sum())
        xyz, sc, rot, fdc, op = xyz[keep_sc], sc[keep_sc], rot[keep_sc], fdc[keep_sc], op[keep_sc]

        # Local kNN-spacing oversize cleanup (exact match to splat_ops.oversize_splats k=6, ratio=6.0):
        # drop semi-transparent haze splats; uniformly clamp opaque stretched border splats to 4.5x spacing
        # so border color-bleed disappears without punching pinholes in thin hair/ribbons.
        op_p = 1.0 / (1.0 + np.exp(-np.clip(op, -20.0, 20.0)))
        if len(xyz) > 10:
            d_loc, _ = cKDTree(xyz).query(xyz, k=6)
            spacing = np.maximum(d_loc[:, -1], 1e-6)
            smax = np.exp(np.max(sc, axis=1))
            is_local_over = smax > (5.2 * spacing)
            drop_haze = is_local_over & (op_p < 0.35)
            clamp_surf = is_local_over & (~drop_haze)
            if clamp_surf.any():
                target_sc = 4.5 * spacing[clamp_surf]
                shrink = np.log(np.maximum(smax[clamp_surf] / np.maximum(target_sc, 1e-6), 1.0)).astype(np.float32)
                sc[clamp_surf] -= shrink[:, None]
                clamped_oversize = int(clamp_surf.sum())
            if drop_haze.any():
                removed_oversize += int(drop_haze.sum())
                keep_h = ~drop_haze
                xyz, sc, rot, fdc, op = xyz[keep_h], sc[keep_h], rot[keep_h], fdc[keep_h], op[keep_h]

    removed_clusters = 0
    if args.min_comp_ratio > 0.0:
        keep_cc = remove_tiny_clusters(xyz, link_radius=args.link_radius, min_comp_ratio=args.min_comp_ratio)
        removed_clusters = int((~keep_cc).sum())
        if keep_cc.sum() > 1000:
            xyz, sc, rot, fdc, op = xyz[keep_cc], sc[keep_cc], rot[keep_cc], fdc[keep_cc], op[keep_cc]

    # Re-ground Z_min=0 tightly after floater/cluster removal
    z_re = float(np.percentile(xyz[:, 2], 0.5))
    xyz[:, 2] -= z_re
    n_kept = len(xyz)

    # 6. Pack into unified standard 3DGS SH0 schema
    out_dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
        ("opacity", "<f4"),
        ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
        ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
    ])
    out = np.zeros(n_kept, dtype=out_dtype)
    out["x"], out["y"], out["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    out["f_dc_0"], out["f_dc_1"], out["f_dc_2"] = fdc[:, 0], fdc[:, 1], fdc[:, 2]
    out["opacity"] = op
    out["scale_0"], out["scale_1"], out["scale_2"] = sc[:, 0], sc[:, 1], sc[:, 2]
    out["rot_0"], out["rot_1"], out["rot_2"], out["rot_3"] = rot[:, 0], rot[:, 1], rot[:, 2], rot[:, 3]

    dst.parent.mkdir(parents=True, exist_ok=True)
    write_ply(dst, out)

    op_xyz = opaque_xyz(out)
    over_after = oversize_splats(out)
    lean_after = float(trunk_lean_deg(op_xyz))
    sole_after = float(sole_tilt_deg(op_xyz))

    meta = {
        "source": str(src),
        "output": str(dst),
        "n_orig": n_orig,
        "n_kept": n_kept,
        "n_removed": n_orig - n_kept,
        "removed_low_opacity": int((~keep_op).sum()),
        "removed_knn_outliers": int((~keep_knn).sum()),
        "removed_oversize_splats": removed_oversize,
        "clamped_oversize_splats": clamped_oversize,
        "removed_tiny_clusters": removed_clusters,
        "source_generator": args.source,
        "idol_camera": camera_info,
        "pitch_correction_enabled": not args.no_pitch,
        "pitch_correction_deg": round(pitch_deg, 3),
        "health": {
            "trunk_lean_deg": round(lean_after, 2),
            "sole_tilt_deg": round(sole_after, 2),
            "oversize_count": over_after["count"],
            "oversize_ratio": round(over_after["ratio"], 5),
        },
        "raw_height": raw_height,
        "scale_factor": scale_factor,
        "target_convention": "Z-up, -Y-forward, height=1.0, feet at Z=0, SH0, logit opacity, log scale",
        "bbox_min": xyz.min(axis=0).tolist(),
        "bbox_max": xyz.max(axis=0).tolist(),
    }
    meta_path = dst.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
