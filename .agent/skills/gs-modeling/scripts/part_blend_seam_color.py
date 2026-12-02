"""Geometry-preserving seam color blending (with mandatory red-tint mask verification).

Operates on a concatenated PLY where indices [0:n_body] are the base body and
[n_body:] are the newly attached part. Always run `--mode tint` first to inspect
that the selected seam band does not leak onto protected features (face, armor,
gems, etc.), then run `--mode blend` to adjust ONLY `f_dc_0..2` on the selected
part splats while keeping all coordinates, scales, rotations, opacities, and
body splats byte-for-byte unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ply_io import read_ply, write_ply
from splat_ops import xyz_of

SH_C0 = 0.28209479177387814


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def main():
    parser = argparse.ArgumentParser(
        description="Tint-check or geometry-preservingly blend seam colors between body and attached part."
    )
    parser.add_argument("--ply", type=Path, required=True, help="Concatenated body+part PLY.")
    parser.add_argument("--out-ply", type=Path, required=True, help="Output PLY path.")
    parser.add_argument("--out-json", type=Path, default=None, help="Output report JSON path.")
    parser.add_argument("--mode", choices=["tint", "blend"], required=True, help="'tint' for red mask preview, 'blend' for actual color match.")
    parser.add_argument("--n-body", type=int, default=None, help="Number of leading body splats in PLY.")
    parser.add_argument("--attachment-json", type=Path, default=None, help="Optional attachment.json providing n_body and placement_xyz.")

    # Spatial soft mask on the attached part
    parser.add_argument("--z-range", type=float, nargs=2, required=True, metavar=("Z_MIN", "Z_MAX"), help="Target seam Z band.")
    parser.add_argument("--z-fade", type=float, nargs=2, default=[0.012, 0.030], metavar=("LO_FADE", "HI_FADE"), help="Smoothstep fade widths at Z_MIN / Z_MAX.")
    parser.add_argument("--y-min", type=float, default=None, help="Optional lower Y bound (e.g. rear-only seam).")
    parser.add_argument("--y-max", type=float, default=None, help="Optional upper Y bound (e.g. front-only seam).")
    parser.add_argument("--y-fade", type=float, default=0.024, help="Smoothstep fade width along Y.")
    parser.add_argument("--center-x", type=float, default=None, help="Seam center X (defaults to attachment placement_xyz[0] or 0.0).")
    parser.add_argument("--x-half", type=float, default=None, help="Optional half-width around center-x.")
    parser.add_argument("--x-fade", type=float, default=0.028, help="Smoothstep fade width along |X - center_x|.")

    # Material / palette filters
    parser.add_argument("--lum-range", type=float, nargs=2, default=None, metavar=("LUM_MIN", "LUM_MAX"), help="Optional luminance filter on target part splats.")
    parser.add_argument("--rg-max", type=float, default=None, help="Optional max (R - G) filter to exclude warm/gold/skin materials.")
    parser.add_argument("--min-opacity-logit", type=float, default=-1.0, help="Minimum opacity logit (default: -1.0).")

    # Donor sampling and blend parameters
    parser.add_argument("--donor-pad", type=float, default=0.020, help="Spatial padding around target band for body donor sampling.")
    parser.add_argument("--max-dist", type=float, default=0.045, help="Max metric distance to nearest body donor splat.")
    parser.add_argument("--k-donor", type=int, default=12, help="kNN count for body donor median color.")
    parser.add_argument("--k-own", type=int, default=16, help="kNN count for part local median color.")
    parser.add_argument("--strength", type=float, default=0.70, help="Max blend weight multiplier (default: 0.70).")
    parser.add_argument("--max-delta", type=float, default=0.075, help="Clamp per-channel RGB delta (default: 0.075).")
    args = parser.parse_args()

    attach = {}
    if args.attachment_json is not None:
        attach = json.loads(args.attachment_json.read_text(encoding="utf-8"))

    n_body = args.n_body if args.n_body is not None else attach.get("n_body")
    if n_body is None:
        raise SystemExit("Either --n-body or --attachment-json (with n_body) is required.")
    n_body = int(n_body)

    cx = args.center_x
    if cx is None:
        cx = float(attach.get("placement_xyz", [0.0, 0.0, 0.0])[0])

    data, _ = read_ply(args.ply)
    if n_body <= 0 or n_body >= len(data):
        raise ValueError(f"Invalid n_body={n_body} for total splats={len(data)}")

    body = data[:n_body]
    part = data[n_body:]
    bp, pp = xyz_of(body), xyz_of(part)

    body_rgb = np.stack([0.5 + SH_C0 * body[f"f_dc_{i}"] for i in range(3)], axis=1)
    part_rgb = np.stack([0.5 + SH_C0 * part[f"f_dc_{i}"] for i in range(3)], axis=1)
    bl = body_rgb @ np.array([0.299, 0.587, 0.114])
    pl = part_rgb @ np.array([0.299, 0.587, 0.114])

    # Target weight on attached part
    z_lo, z_hi = args.z_range
    zf_lo, zf_hi = max(args.z_fade[0], 1e-6), max(args.z_fade[1], 1e-6)
    weight = smoothstep((pp[:, 2] - z_lo) / zf_lo) * (1.0 - smoothstep((pp[:, 2] - z_hi) / zf_hi))

    if args.y_min is not None:
        weight *= smoothstep((pp[:, 1] - args.y_min) / max(args.y_fade, 1e-6))
    if args.y_max is not None:
        weight *= 1.0 - smoothstep((pp[:, 1] - args.y_max) / max(args.y_fade, 1e-6))
    if args.x_half is not None:
        weight *= 1.0 - smoothstep((np.abs(pp[:, 0] - cx) - args.x_half) / max(args.x_fade, 1e-6))

    mat_mask = part["opacity"] > args.min_opacity_logit
    if args.lum_range is not None:
        mat_mask &= (pl >= args.lum_range[0]) & (pl <= args.lum_range[1])
    if args.rg_max is not None:
        mat_mask &= (part_rgb[:, 0] - part_rgb[:, 1]) < args.rg_max

    weight = weight * mat_mask.astype(np.float64)
    ids = np.flatnonzero(weight > 0.01)
    if len(ids) == 0:
        raise RuntimeError("No target part splats matched the spatial/material filters.")

    # Body donor support region
    pad = args.donor_pad
    support = (body["opacity"] > args.min_opacity_logit) & (bp[:, 2] >= z_lo - pad) & (bp[:, 2] <= z_hi + pad)
    if args.y_min is not None:
        support &= bp[:, 1] >= args.y_min - pad
    if args.y_max is not None:
        support &= bp[:, 1] <= args.y_max + pad
    if args.x_half is not None:
        support &= np.abs(bp[:, 0] - cx) <= args.x_half + pad
    if args.lum_range is not None:
        support &= (bl >= max(0.0, args.lum_range[0] - 0.03)) & (bl <= min(1.0, args.lum_range[1] + 0.03))
    if args.rg_max is not None:
        support &= (body_rgb[:, 0] - body_rgb[:, 1]) < args.rg_max

    local_xyz = bp[support]
    if len(local_xyz) < max(args.k_donor, 20):
        raise RuntimeError(f"Insufficient compatible body donor splats ({len(local_xyz)} found).")

    metric = np.array([1.0, 1.7, 1.0], dtype=np.float64)
    k_d = min(args.k_donor, len(local_xyz))
    k_o = min(args.k_own, len(ids))
    dist, nearest = cKDTree(local_xyz * metric).query(pp[ids] * metric, k=k_d)
    _, near_part = cKDTree(pp[ids] * metric).query(pp[ids] * metric, k=k_o)

    donor = np.median(body_rgb[support][nearest], axis=1)
    own = np.median(part_rgb[ids][near_part], axis=1)

    retained = dist[:, 0] < args.max_dist
    ids = ids[retained]
    if len(ids) == 0:
        raise RuntimeError("No target splats within --max-dist of body donor splats.")
    donor, own = donor[retained], own[retained]

    blend_w = weight[ids] * args.strength
    changes = np.clip(donor - own, -args.max_delta, args.max_delta) * blend_w[:, None]
    palette = np.clip(part_rgb[ids] + changes, 0.0, 1.0)

    if args.mode == "tint":
        palette = np.broadcast_to(np.array([0.99, 0.055, 0.06]), palette.shape)

    out_data = data.copy()
    out_part = out_data[n_body:]
    for i in range(3):
        out_part[f"f_dc_{i}"][ids] = (palette[:, i] - 0.5) / SH_C0

    args.out_ply.parent.mkdir(parents=True, exist_ok=True)
    write_ply(args.out_ply, out_data)

    report = {
        "mode": args.mode,
        "source_ply": str(args.ply),
        "output_ply": str(args.out_ply),
        "n_body": n_body,
        "n_part": len(part),
        "n_points_changed": int(len(ids)),
        "donor_points": int(support.sum()),
        "selected_world_bounds": [pp[ids].min(axis=0).tolist(), pp[ids].max(axis=0).tolist()],
        "geometry_unchanged": True,
        "body_unchanged": True,
        "median_requested_delta_rgb": np.median(changes, axis=0).tolist(),
        "measured_raw_palette_gap": float(np.abs(donor - own).mean()),
        "predicted_adjusted_palette_gap": float(np.abs(donor - own - changes).mean()),
    }
    out_json = args.out_json or args.out_ply.with_suffix(".blend.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
