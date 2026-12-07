#!/usr/bin/env python3
"""Correct frontal face contour (both vertical eye-to-chin length Z and independent L/R cheek/jaw edges X)
on a 3DGS PLY to match 2D design art.

Complements `correct_face_depth.py` (which adjusts Y-depth only):
  1. Measures 2D design face L/R skin edges across the entire row (immune to mouth lines / nose shadow
     interrupting center-out scans, and guarded against foreground bangs pinching k > 0.70).
  2. Measures actual 3D chin Z vs 2D `(eye-to-chin) / D_eye` aspect ratio and smoothly adjusts Z below
     eye level to eliminate overly long/stretched faces (面長).
  3. Independently fits left (+X) and right (-X) cheek/jaw half-widths to the 2D target edges so both
     narrow/pinched jaws AND left-right facial asymmetry are corrected together.

Usage:
    python scripts/correct_face_contour.py --ply 03_body/body.ply \
        --design 01_input/front_raw.png --design-landmarks 01_input/landmarks.json \
        --out-ply 04_face/body_contour.ply [--out-json qa/face_contour_correction.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ply_io import read_ply, write_ply  # noqa: E402

SH_C0 = 0.28209479177387814


def smoothstep(e0: float, e1: float, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def measure_2d_skin_width_profile(design_path: Path, lm_full: dict, ks: np.ndarray) -> tuple[np.ndarray, float]:
    """Measure 2D face skin width / (eye-to-chin span) at each vertical fraction k in [0..1].

    Scans the full face window per row (jumping across mouth lines / nose shadows) and enforces
    upper-cheek monotonicity so hair locks overhanging the temples (k > 0.70) never shrink the width.
    """
    lm_marks = lm_full["marks"]
    im_pil = Image.open(design_path).convert("RGB")
    H_im, W_im = im_pil.height, im_pil.width
    src_w = float(lm_full.get("image_w") or lm_full.get("width") or 0)
    src_h = float(lm_full.get("image_h") or lm_full.get("height") or 0)
    if (src_w <= 0 or src_h <= 0) and lm_full.get("source"):
        p_src = Path(lm_full["source"])
        if not p_src.exists():
            p_src = design_path.parent / p_src.name
        if p_src.exists():
            im_pil = Image.open(p_src).convert("RGB")
            H_im, W_im = im_pil.height, im_pil.width
            src_w, src_h = float(W_im), float(H_im)
    sx_im = (W_im / src_w) if src_w > 0 else 1.0
    sy_im = (H_im / src_h) if src_h > 0 else 1.0

    im = np.asarray(im_pil, dtype=np.float32) / 255.0
    el_x, el_y = float(lm_marks["eye_l"]["x_px"]) * sx_im, float(lm_marks["eye_l"]["y_px"]) * sy_im
    er_x, er_y = float(lm_marks["eye_r"]["x_px"]) * sx_im, float(lm_marks["eye_r"]["y_px"]) * sy_im
    cx_px = 0.5 * (el_x + er_x)
    y_eye_px = 0.5 * (el_y + er_y)
    y_chin_px = float(lm_marks["chin"]["y_px"]) * sy_im
    S_px = max(y_chin_px - y_eye_px, 12.0)
    d_eye_px = max(abs(er_x - el_x), 8.0)

    # Sample seed skin color on mid-cheek / nose bridge
    sy0, sy1 = max(0, int(y_eye_px + 0.25 * S_px)), min(H_im, int(y_eye_px + 0.58 * S_px))
    sx0, sx1 = max(0, int(cx_px - 0.35 * S_px)), min(W_im, int(cx_px + 0.35 * S_px))
    patch = im[sy0:sy1, sx0:sx1]
    lum_p = 0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]
    ok_p = lum_p > max(float(np.percentile(lum_p, 25)), 0.18)
    skin_2d = np.median(patch[ok_p], axis=0) if ok_p.any() else np.median(patch.reshape(-1, 3), axis=0)

    widths = []
    max_half = max(S_px * 0.78, d_eye_px * 1.15)
    for kv in ks:
        yy = int(round(y_chin_px - float(kv) * S_px))
        if yy < 0 or yy >= H_im:
            widths.append(np.nan)
            continue
        row_rgb = im[max(0, yy - 1):min(H_im, yy + 2)].mean(axis=0)
        dist = np.linalg.norm(row_rgb - skin_2d[None, :], axis=1)
        lum_row = 0.299 * row_rgb[:, 0] + 0.587 * row_rgb[:, 1] + 0.114 * row_rgb[:, 2]
        # Skin pixels strictly distinct from dark jaw outline & white/neutral background
        is_sk = (dist < 0.19) & (row_rgb[:, 0] > row_rgb[:, 2] + 0.03)
        # On the mouth row (k ~ 0.25..0.42), start scan slightly off-center (past the mouth corners) if center hits lip line
        cx_i = int(round(cx_px))
        scan_lim = int(round(max_half))
        # Walk left & right from center: allow crossing a thin mouth line near center (|x - cx| < 0.28*S_px),
        # but stop immediately at the dark jaw outline / background / hair border outside!
        def _walk(step: int) -> int:
            last_sk = cx_i
            miss = 0
            for d_px in range(1, scan_lim):
                x = cx_i + step * d_px
                if x < 0 or x >= W_im:
                    break
                if is_sk[x]:
                    last_sk = x
                    miss = 0
                else:
                    # Near center (mouth/nose line), tolerate thin dark strokes up to 4px; at jaw edge stop at 2px
                    tol = 4 if (d_px < int(0.24 * S_px) and lum_row[x] > 0.25) else 2
                    miss += 1
                    if miss >= tol:
                        break
            return last_sk
        lx = _walk(-1)
        rx = _walk(+1)
        w = float(rx - lx)
        widths.append(w / S_px if w > 4.0 else np.nan)

    w_arr = np.asarray(widths, dtype=np.float64)
    # Guard upper-cheek/temple bands (k >= 0.72) against side bangs artificially shrinking the width
    for i in range(1, len(ks)):
        if ks[i] >= 0.72 and np.isfinite(w_arr[i]) and np.isfinite(w_arr[i - 1]):
            if w_arr[i] < w_arr[i - 1] * 0.92:
                w_arr[i] = w_arr[i - 1]
    return w_arr, float(S_px / d_eye_px)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ply", required=True)
    ap.add_argument("--design", required=True, help="2D front design image (front_raw.png / front_rgba.png)")
    ap.add_argument("--design-landmarks", required=True)
    ap.add_argument("--strength", type=float, default=0.65, help="Blend toward 2D face contour profile (0..1)")
    ap.add_argument("--max-scale", type=float, default=1.22, help="Safety upper clamp on horizontal width scale")
    ap.add_argument("--min-scale", type=float, default=0.85, help="Safety lower clamp on horizontal width scale")
    ap.add_argument("--no-z-fix", action="store_true", help="Disable vertical eye-to-chin length (Z) correction")
    ap.add_argument("--check-only", action="store_true", help="Measure contour drift only; do not write warped PLY")
    ap.add_argument("--force", action="store_true", help="Apply warp even when 3D face contour is already within tolerance")
    ap.add_argument("--out-ply", required=True)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    d, _ = read_ply(args.ply)
    lm_full = json.loads(Path(args.design_landmarks).read_text(encoding="utf-8"))
    lm_marks = lm_full["marks"]
    xyz = np.column_stack([d["x"], d["y"], d["z"]]).astype(np.float32)
    fdc = np.column_stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]]).astype(np.float32)
    rgb = np.clip(0.5 + SH_C0 * fdc, 0.0, 1.0)
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    op = 1.0 / (1.0 + np.exp(-np.clip(d["opacity"].astype(np.float32), -20.0, 20.0)))

    op_vis = op > 0.25
    zmin = float(np.percentile(xyz[op_vis, 2], 0.5)) if op_vis.any() else float(xyz[:, 2].min())
    zmax = float(np.percentile(xyz[op_vis, 2], 99.5)) if op_vis.any() else float(xyz[:, 2].max())
    H = max(zmax - zmin, 1e-4)
    xc_med = float(np.median(xyz[op_vis, 0])) if op_vis.any() else float(np.median(xyz[:, 0]))
    t_eye = 0.5 * (float(lm_marks["eye_l"]["t"]) + float(lm_marks["eye_r"]["t"]))
    t_chin = float(lm_marks["chin"]["t"])
    z_eye = zmin + t_eye * H
    z_chin_lm = zmin + t_chin * H
    S_lm = max(z_eye - z_chin_lm, 0.02 * H)
    face_cx_init = xc_med + 0.5 * (float(lm_marks["eye_l"]["x"]) + float(lm_marks["eye_r"]["x"])) * H
    d_eye = max(abs(float(lm_marks["eye_r"]["x"]) - float(lm_marks["eye_l"]["x"])) * H, 0.015 * H)

    # Sample 3D front cheek skin color & front plane Y (data-driven across any skin tone)
    m_zone = (
        (op > 0.30)
        & (np.abs(xyz[:, 0] - face_cx_init) < d_eye * 0.85)
        & (xyz[:, 2] >= z_chin_lm + 0.20 * S_lm)
        & (xyz[:, 2] <= z_eye - 0.18 * S_lm)
    )
    if int(m_zone.sum()) < 20:
        write_ply(args.out_ply, d)
        print(json.dumps({"changed": False, "reason": "insufficient 3D skin samples"}))
        return 0
    lum_lo = float(np.percentile(lum[m_zone], 20))
    lum_hi = float(np.percentile(lum[m_zone], 98))
    m_seed = m_zone & (lum >= lum_lo) & (lum <= lum_hi)
    if int(m_seed.sum()) < 20:
        m_seed = m_zone

    face_y = float(np.percentile(xyz[m_seed, 1], 15))
    m_seed_front = m_seed & (xyz[:, 1] <= face_y + 0.30 * S_lm)
    if int(m_seed_front.sum()) >= 15:
        skin_3d = np.median(rgb[m_seed_front], axis=0).astype(np.float32)
        face_cx = float(np.median(xyz[m_seed_front, 0]))
    else:
        skin_3d = np.median(rgb[m_seed], axis=0).astype(np.float32)
        face_cx = face_cx_init
    # Chromaticity-tolerant skin mask so shaded jawline/outer cheeks are NOT clipped off as non-skin
    drgb = rgb - skin_3d[None, :]
    d_lum = np.abs(0.299 * drgb[:, 0] + 0.587 * drgb[:, 1] + 0.114 * drgb[:, 2])
    d_chr = np.linalg.norm(drgb - (0.299 * drgb[:, 0] + 0.587 * drgb[:, 1] + 0.114 * drgb[:, 2])[:, None], axis=1)
    is_sk3 = (
        (op > 0.25)
        & (d_chr < 0.14)
        & (d_lum < 0.28)
        & (xyz[:, 1] <= face_y + 0.50 * S_lm)
        & (np.abs(xyz[:, 0] - face_cx) < S_lm * 0.95)
    )

    ks = np.array([0.16, 0.32, 0.48, 0.65, 0.80], dtype=np.float64)
    w2d, s_over_deye_2d = measure_2d_skin_width_profile(Path(args.design), lm_full, ks)

    out = d.copy()
    z_cur = xyz[:, 2].astype(np.float64).copy()

    # 1. Vertical (Z) eye-to-chin length correction (include true chin behind nose tip, exclude recessed neck)
    m_chin_pts = (
        is_sk3
        & (xyz[:, 1] <= face_y + 0.42 * S_lm)
        & (np.abs(xyz[:, 0] - face_cx) < d_eye * 0.45)
        & (xyz[:, 2] <= z_eye - 0.35 * S_lm)
        & (xyz[:, 2] >= z_chin_lm - 0.12 * S_lm)
    )
    z_chin_raw = float(np.percentile(xyz[m_chin_pts, 2], 3.0)) if int(m_chin_pts.sum()) >= 15 else z_chin_lm
    z_chin_3d = float(np.clip(z_chin_raw, z_chin_lm - 0.12 * S_lm, z_chin_lm + 0.12 * S_lm))
    S_3d = max(z_eye - z_chin_3d, 0.015 * H)
    S_target = d_eye * s_over_deye_2d
    z_ratio_err = abs(S_target / S_3d - 1.0)
    scale_z = 1.0
    z_changed = False
    if not args.no_z_fix and z_ratio_err > 0.04 and (not args.check_only):
        scale_z = float(np.clip(1.0 + (args.strength * 0.78) * (S_target / S_3d - 1.0), 0.86, 1.12))
        # Positive downward coordinate below eyes: u=0 at eyes, u=1 at chin, u>1 on neck
        # (avoids inverted smoothstep e0 > e1 cliff bugs that caused double-chins!).
        u_below = (z_eye - z_cur) / max(S_3d, 1e-4)
        # Smooth upward/downward displacement profile:
        #   u <= 0.12 (eyes & above): 0
        #   0.12 < u <= 1.0 (nose -> chin): linear compression reaching full delta at chin
        #   1.0 < u < 1.55 (neck -> collar): smooth taper back to 0 so neck meets chin with ZERO double-chin!
        w_face = smoothstep(0.12, 0.32, u_below) * np.clip((u_below - 0.12) / 0.88, 0.0, 1.0)
        w_neck_taper = 1.0 - smoothstep(1.00, 1.55, u_below)
        disp_profile = np.where(u_below <= 1.0, w_face, w_neck_taper)
        # Move full jaw/chin depth together (only taper behind ears/back-hair) so jaw underside never lags behind!
        w_depth_z = 1.0 - smoothstep(face_y + 1.10 * S_3d, face_y + 1.75 * S_3d, xyz[:, 1])
        w_lat_z = 1.0 - smoothstep(S_3d * 0.95, S_3d * 1.45, np.abs(xyz[:, 0] - face_cx))
        delta_chin = S_3d * (1.0 - scale_z)  # >0 lifts chin UP to shorten elongated face
        z_shift = delta_chin * disp_profile * w_depth_z * w_lat_z
        z_cur = z_cur + z_shift
        out["z"] = z_cur.astype(d["z"].dtype)
        z_changed = True

    # Recompute effective chin Z & span S after Z adjustment
    z_chin_eff = z_eye - S_3d * scale_z
    S = max(z_eye - z_chin_eff, 0.015 * H)

    # 2. Measure independent Left (+X) and Right (-X) 3D cheek/jaw half-widths at each band k
    l3d, r3d = [], []
    for kv in ks:
        zk = z_chin_eff + float(kv) * S
        m_row = is_sk3 & (np.abs(z_cur - zk) <= 0.07 * S)
        if int(m_row.sum()) >= 10:
            dx_r = xyz[m_row, 0] - face_cx
            x_hi = float(np.percentile(dx_r, 96))
            x_lo = float(-np.percentile(dx_r, 4))
            l3d.append(x_hi / S if x_hi > 0.08 * S else np.nan)
            r3d.append(x_lo / S if x_lo > 0.08 * S else np.nan)
        else:
            l3d.append(np.nan)
            r3d.append(np.nan)
    l3d_arr = np.asarray(l3d, dtype=np.float64)
    r3d_arr = np.asarray(r3d, dtype=np.float64)
    half_2d = 0.5 * w2d

    ok_l = np.isfinite(half_2d) & np.isfinite(l3d_arr) & (l3d_arr > 0.08)
    ok_r = np.isfinite(half_2d) & np.isfinite(r3d_arr) & (r3d_arr > 0.08)
    if int(ok_l.sum()) < 2 or int(ok_r.sum()) < 2:
        if not args.check_only:
            write_ply(args.out_ply, out)
        print(json.dumps({"changed": False, "scale_z": round(scale_z, 3), "reason": "insufficient L/R width bands"}))
        return 0

    raw_l = np.where(ok_l, half_2d / np.maximum(l3d_arr, 1e-4), 1.0)
    raw_r = np.where(ok_r, half_2d / np.maximum(r3d_arr, 1e-4), 1.0)
    med_x_err = float(np.median(np.concatenate([np.abs(raw_l[ok_l] - 1.0), np.abs(raw_r[ok_r] - 1.0)])))
    if args.check_only or ((not args.force) and (not z_changed) and z_ratio_err <= 0.05 and med_x_err <= 0.14):
        if not args.check_only:
            write_ply(args.out_ply, out if z_changed else d)
        rep = {
            "changed": bool(z_changed) and (not args.check_only),
            "reason": "check_only" if args.check_only else "contour already within tolerance (no warp needed)",
            "scale_z": round(scale_z, 3),
            "s_over_deye_2d": round(s_over_deye_2d, 3),
            "s_over_deye_3d_before": round(S_3d / d_eye, 3),
            "z_ratio_err": round(z_ratio_err, 3),
            "median_width_err": round(med_x_err, 3),
            "ks": [round(float(v), 2) for v in ks],
            "w2d_over_S": [None if not np.isfinite(v) else round(float(v), 3) for v in w2d],
            "l3d_over_S": [None if not np.isfinite(v) else round(float(v), 3) for v in l3d_arr],
            "r3d_over_S": [None if not np.isfinite(v) else round(float(v), 3) for v in r3d_arr],
        }
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0
    if (not args.force) and med_x_err <= 0.14:
        # Z-length was corrected cleanly, and X-width is already within tolerance -> skip unnecessary X-warp
        write_ply(args.out_ply, out)
        rep = {
            "changed": True,
            "reason": "z_length_corrected_only (x_width within tolerance)",
            "scale_z": round(scale_z, 3),
            "s_over_deye_2d": round(s_over_deye_2d, 3),
            "s_over_deye_3d_before": round(S_3d / d_eye, 3),
            "z_ratio_err": round(z_ratio_err, 3),
            "median_width_err": round(med_x_err, 3),
        }
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0
    tgt_l = np.clip(1.0 + args.strength * (raw_l - 1.0), args.min_scale, args.max_scale)
    tgt_r = np.clip(1.0 + args.strength * (raw_r - 1.0), args.min_scale, args.max_scale)
    scales_l = np.interp(ks, ks[ok_l], tgt_l[ok_l])
    scales_r = np.interp(ks, ks[ok_r], tgt_r[ok_r])

    # Apply independent Left (+X) and Right (-X) smooth horizontal scaling to fix width AND L/R asymmetry
    k_all = (z_cur - z_chin_eff) / S
    dx_all = xyz[:, 0].astype(np.float64) - face_cx
    sc_l_all = np.interp(k_all, ks, scales_l, left=scales_l[0], right=1.0)
    sc_r_all = np.interp(k_all, ks, scales_r, left=scales_r[0], right=1.0)
    # Smooth blend across midline x=0 so there is zero seam at the nose/chin center
    w_side = smoothstep(-0.08 * S, 0.08 * S, dx_all)
    scale_x_k = sc_r_all * (1.0 - w_side) + sc_l_all * w_side

    w_z = smoothstep(-0.15, 0.08, k_all) * (1.0 - smoothstep(0.74, 0.96, k_all))
    w_y = 1.0 - smoothstep(face_y + 0.55 * S, face_y + 1.05 * S, xyz[:, 1])
    w_x = 1.0 - smoothstep(S * 0.85, S * 1.35, np.abs(dx_all))
    w_tot = w_z * w_y * w_x

    eff_scale_x = 1.0 + (scale_x_k - 1.0) * w_tot
    out["x"] = (face_cx + dx_all * eff_scale_x).astype(d["x"].dtype)
    write_ply(args.out_ply, out)

    rep = {
        "changed": True,
        "s_over_deye_2d": round(s_over_deye_2d, 3),
        "s_over_deye_3d_before": round(S_3d / d_eye, 3),
        "scale_z": round(scale_z, 3),
        "ks": [round(float(v), 2) for v in ks],
        "w2d_over_S": [None if not np.isfinite(v) else round(float(v), 3) for v in w2d],
        "l3d_over_S": [None if not np.isfinite(v) else round(float(v), 3) for v in l3d_arr],
        "r3d_over_S": [None if not np.isfinite(v) else round(float(v), 3) for v in r3d_arr],
        "applied_scale_L": [round(float(v), 3) for v in scales_l],
        "applied_scale_R": [round(float(v), 3) for v in scales_r],
        "moved_splats_x": int((np.abs(eff_scale_x - 1.0) > 1e-4).sum()),
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
