#!/usr/bin/env python3
"""Gently correct frontal face contour width/aspect (X-only cheek/jaw taper) on a 3DGS PLY to match 2D design art.

Complements `correct_face_depth.py` (which adjusts Y-depth only):
  - Measures the 2D design face skin width-to-height profile w_2d(k) / S_2d from `front_raw.png` + `landmarks.json`
    at multiple vertical bands between chin (k=0) and eyes (k=1).
  - Measures the 3DGS front skin width profile w_3d(k) / S_3d on the PLY.
  - Applies a smooth, clamped horizontal scale field `scale_x(k)` (default clamp [0.88, 1.18]) across the
    lower/mid face (below eyes down to chin, tapering cleanly into the neck and side hair) so overly narrow
    or pinched jaws recover the character's true design-art proportions without distorting the eyes or body.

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
    """Measure 2D face skin width / (eye-to-chin span) at each vertical fraction k in [0..1]."""
    lm_marks = lm_full["marks"]
    # Prefer the exact source image referenced by landmarks.json if dimensions mismatch --design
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

    # Sample seed skin color on nose/mid-cheek
    sy0, sy1 = max(0, int(y_eye_px + 0.30 * S_px)), min(H_im, int(y_eye_px + 0.60 * S_px))
    sx0, sx1 = max(0, int(cx_px - 0.25 * S_px)), min(W_im, int(cx_px + 0.25 * S_px))
    patch = im[sy0:sy1, sx0:sx1]
    lum_p = 0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]
    ok_p = lum_p > 0.55
    skin_2d = np.median(patch[ok_p], axis=0) if ok_p.any() else np.median(patch.reshape(-1, 3), axis=0)

    widths = []
    max_scan = int(max(S_px * 0.95, 16))
    for kv in ks:
        yy = int(round(y_chin_px - float(kv) * S_px))
        if yy < 0 or yy >= H_im:
            widths.append(np.nan)
            continue
        row = im[max(0, yy - 1):min(H_im, yy + 2)].mean(axis=0)
        dist = np.linalg.norm(row - skin_2d[None, :], axis=1)
        is_sk = dist < 0.19
        cx_i = int(round(cx_px))
        # Walk outward left & right from center until leaving skin for >=2 consecutive pixels
        lx = cx_i
        miss = 0
        for x in range(cx_i, max(0, cx_i - max_scan), -1):
            if is_sk[x]:
                lx = x
                miss = 0
            else:
                miss += 1
                if miss >= 2:
                    break
        rx = cx_i
        miss = 0
        for x in range(cx_i, min(W_im - 1, cx_i + max_scan)):
            if is_sk[x]:
                rx = x
                miss = 0
            else:
                miss += 1
                if miss >= 2:
                    break
        w = max(rx - lx, 0)
        widths.append(w / S_px if w > 4 else np.nan)
    return np.asarray(widths, dtype=np.float64), float(S_px)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ply", required=True)
    ap.add_argument("--design", required=True, help="2D front design image (front_raw.png / front_rgba.png)")
    ap.add_argument("--design-landmarks", required=True)
    ap.add_argument("--strength", type=float, default=0.75, help="Blend toward 2D face width profile (0..1)")
    ap.add_argument("--max-scale", type=float, default=1.18, help="Safety upper clamp on horizontal width scale")
    ap.add_argument("--min-scale", type=float, default=0.88, help="Safety lower clamp on horizontal width scale")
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

    zmin, zmax = float(xyz[:, 2].min()), float(xyz[:, 2].max())
    H = max(zmax - zmin, 1e-4)
    xc_med = float(np.median(xyz[:, 0]))
    t_eye = 0.5 * (float(lm_marks["eye_l"]["t"]) + float(lm_marks["eye_r"]["t"]))
    t_chin = float(lm_marks["chin"]["t"])
    z_eye = zmin + t_eye * H
    z_chin = zmin + t_chin * H
    S = max(z_eye - z_chin, 0.02)
    face_cx = xc_med + 0.5 * (float(lm_marks["eye_l"]["x"]) + float(lm_marks["eye_r"]["x"])) * H
    d_eye = max(abs(float(lm_marks["eye_r"]["x"]) - float(lm_marks["eye_l"]["x"])) * H, 0.015)

    # Sample 3D front cheek skin color & front plane Y
    m_seed = (
        (op > 0.30)
        & (np.abs(xyz[:, 0] - face_cx) < d_eye * 0.75)
        & (xyz[:, 2] >= z_chin + 0.25 * S)
        & (xyz[:, 2] <= z_eye - 0.20 * S)
        & (lum > 0.60)
        & (rgb[:, 0] >= rgb[:, 2] + 0.03)
    )
    if m_seed.sum() < 20:
        write_ply(args.out_ply, d)
        print(json.dumps({"changed": False, "reason": "insufficient 3D skin samples"}))
        return 0

    skin_3d = np.median(rgb[m_seed], axis=0).astype(np.float32)
    face_y = float(np.percentile(xyz[m_seed, 1], 15))
    is_sk3 = (
        (op > 0.25)
        & (np.linalg.norm(rgb - skin_3d[None, :], axis=1) < 0.18)
        & (xyz[:, 1] <= face_y + 0.55 * S)
        & (np.abs(xyz[:, 0] - face_cx) < S * 0.95)
    )

    ks = np.array([0.18, 0.32, 0.48, 0.65, 0.82], dtype=np.float64)
    w2d, _ = measure_2d_skin_width_profile(Path(args.design), lm_full, ks)

    w3d = []
    for kv in ks:
        zk = z_chin + float(kv) * S
        m_row = is_sk3 & (np.abs(xyz[:, 2] - zk) <= 0.07 * S)
        if m_row.sum() >= 10:
            xs = xyz[m_row, 0]
            w3d.append(float(np.percentile(xs, 96) - np.percentile(xs, 4)) / S)
        else:
            w3d.append(np.nan)
    w3d = np.asarray(w3d, dtype=np.float64)

    ok = np.isfinite(w2d) & np.isfinite(w3d) & (w3d > 0.15)
    if ok.sum() < 2:
        write_ply(args.out_ply, d)
        print(json.dumps({"changed": False, "reason": "insufficient width bands"}))
        return 0

    raw_ratios = np.where(ok, w2d / np.maximum(w3d, 1e-4), 1.0)
    target_ratios = np.clip(1.0 + args.strength * (raw_ratios - 1.0), args.min_scale, args.max_scale)
    # Fill any missing band by nearest valid
    valid_ks, valid_rs = ks[ok], target_ratios[ok]
    band_scales = np.interp(ks, valid_ks, valid_rs)

    # Apply smooth X-scaling strictly to the face/jaw volume (fading cleanly to 1.0 above eyes, below chin, and behind ears)
    k_all = (xyz[:, 2] - z_chin) / S
    dx_all = xyz[:, 0] - face_cx
    scale_k = np.interp(k_all, ks, band_scales, left=band_scales[0], right=1.0)
    # Vertical envelope: full on jaw/cheeks (k in [0.05..0.75]), fades smoothly to 1.0 at eyes (k=0.95) and neck (k=-0.15)
    w_z = smoothstep(-0.15, 0.12, k_all) * (1.0 - smoothstep(0.72, 0.96, k_all))
    # Depth envelope: front face & cheeks (fades smoothly behind ears so rear hair/neck stay untouched)
    w_y = 1.0 - smoothstep(face_y + 0.55 * S, face_y + 1.05 * S, xyz[:, 1])
    # Horizontal envelope: inside head width
    w_x = 1.0 - smoothstep(S * 0.85, S * 1.35, np.abs(dx_all))

    w_tot = w_z * w_y * w_x
    eff_scale = 1.0 + (scale_k - 1.0) * w_tot

    out = d.copy()
    out["x"] = (face_cx + dx_all * eff_scale).astype(d["x"].dtype)
    write_ply(args.out_ply, out)

    rep = {
        "changed": True,
        "ks": [round(float(v), 2) for v in ks],
        "w2d_over_S": [None if not np.isfinite(v) else round(float(v), 3) for v in w2d],
        "w3d_over_S": [None if not np.isfinite(v) else round(float(v), 3) for v in w3d],
        "applied_scale_x": [round(float(v), 3) for v in band_scales],
        "moved_splats": int((np.abs(eff_scale - 1.0) > 1e-4).sum()),
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
