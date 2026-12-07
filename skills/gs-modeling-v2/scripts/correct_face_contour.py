#!/usr/bin/env python3
"""Same-space 2D-render vs 2D-design 1:1 frontal face contour alignment for 3DGS PLY models.

Instead of comparing 2D pixels against noisy 3D point-cloud masks (which clip shaded jaw edges
and cause false +22% jaw inflation), this script:
  1. Renders an orthographic-equivalent (telephoto 3 deg FOV) 0-deg frontal image of the 3DGS
     PLY via `vork` and registers the 2D reference image (`front_rgba.png`) 1:1 onto the exact
     same 512x512 pixel grid by eye midpoint and eye-to-chin span.
  2. Extracts the visible face-skin connected component from BOTH images with the exact same
     algorithm (flood-fill from face center, stopping cleanly at hair/outlines/background while
     preserving shaded jawline edges) across 24 dense vertical bands (k in [0.08, 0.78]).
  3. Fits a smooth, low-degree, conservatively clamped Z-length + L/R X-contour warp and applies
     it via `splat_ops.transform_gaussians` (updating Gaussian rotations & scales with Jacobian
     det_min >= 0.45 so cheeks stay glass-smooth and zero double-chin occurs).
  4. Re-renders 0-deg after warping to verify real 2D contour error reduction and optionally
     writes a 4-panel 1:1 contour QA overlay PNG (`--out-qa`).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter1d, label

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ply_io import read_ply, write_ply  # noqa: E402
from splat_ops import transform_gaussians  # noqa: E402
from vork_render import orbit_camera_pos, render_batch_vork  # noqa: E402

SH_C0 = 0.28209479177387814


def smoothstep(e0, e1, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / np.maximum(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _render_ortho_face(
    ply_path: Path,
    face_cx: float,
    y_face: float,
    z_mid: float,
    view_h: float,
    size: int = 512,
    mask_neck_data: tuple[np.ndarray, float, float] | None = None,
) -> np.ndarray:
    """Render a telephoto (3 deg FOV, <0.1% perspective) 0-deg front RGBA image of the face via vork.

    When `mask_neck_data = (ply_data, z_eye, S_lm)` is provided, recessed neck/collar splats
    behind the front jaw plane are temporarily hidden in the measurement render so the 2D jawline
    contour NEVER leaks down onto the neck!
    """
    fov_deg = 3.0
    dist = view_h / (2.0 * math.tan(math.radians(fov_deg * 0.5)))
    target_yup = [float(face_cx), float(z_mid), float(-y_face)]
    tmp_dir = Path(tempfile.mkdtemp(prefix="gs_contour_vork_"))
    try:
        render_ply = ply_path
        if mask_neck_data is not None:
            d_orig, z_eye_m, S_m = mask_neck_data
            d_tmp = d_orig.copy()
            # Hide recessed neck/collar splats behind the front jaw plane (below mid-cheek)
            is_recessed_neck = (d_tmp["z"] < z_eye_m - 0.55 * S_m) & (d_tmp["y"] > y_face + 0.28 * S_m)
            # Also hide deep torso/collar well below chin
            is_below_neck = d_tmp["z"] < z_eye_m - 1.25 * S_m
            d_tmp["opacity"][is_recessed_neck | is_below_neck] = -15.0
            render_ply = tmp_dir / "front_jaw_only.ply"
            write_ply(render_ply, d_tmp)
        shots = [{
            "name": "front_000",
            "plys": [str(render_ply)],
            "target": target_yup,
            "distance": float(dist),
            "yaw": 0.0,
            "pitch": 0.0,
            "fov": fov_deg,
        }]
        out_paths = render_batch_vork(
            tmp_dir, shots, width=size, height=size, background="transparent", profile="std/draft",
        )
        res0 = out_paths[0]
        img_p = res0["color"] if isinstance(res0, dict) else res0
        im = Image.open(img_p).convert("RGBA")
        return np.asarray(im, dtype=np.float32) / 255.0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _register_2d_design(design_path: Path, lm_full: dict, view_h_world: float, S_lm: float, size: int = 512) -> np.ndarray:
    """Crop and resample 2D design RGBA 1:1 onto the exact same 512x512 pixel grid as the 3D ortho render."""
    im = Image.open(design_path).convert("RGBA")
    W, H_img = im.size
    marks = lm_full["marks"]
    ex = 0.5 * (float(marks["eye_l"]["x_px"]) + float(marks["eye_r"]["x_px"]))
    ey = 0.5 * (float(marks["eye_l"]["y_px"]) + float(marks["eye_r"]["y_px"]))
    cy = float(marks["chin"]["y_px"])
    S_px = max(cy - ey, 8.0)
    z_mid_y_px = 0.5 * (ey + cy)
    view_h_px = S_px * (view_h_world / max(S_lm, 1e-6))
    half_px = 0.5 * view_h_px

    # Affine transform mapping output pixel (ox, oy) -> source pixel (sx, sy)
    scale = view_h_px / float(size)
    x0 = ex - half_px
    y0 = z_mid_y_px - half_px
    # PIL AFFINE uses inverse coefficients (a, b, c, d, e, f): sx = a*ox + b*oy + c, sy = d*ox + e*oy + f
    reg = im.transform(
        (size, size),
        Image.Transform.AFFINE,
        (scale, 0.0, x0, 0.0, scale, y0),
        resample=Image.Resampling.BICUBIC,
    )
    return np.asarray(reg, dtype=np.float32) / 255.0


def _extract_face_contour_2d(
    rgba: np.ndarray,
    ey_px: float,
    cy_px: float,
    cx_px: float,
    ks: np.ndarray,
    is_render: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Extract dense L/R face contour edges and chin Y from a 512x512 RGBA face image via center flood-fill.

    Returns:
      x_l_px: (len(ks),) right-side (+X world -> +px) distance from cx_px
      x_r_px: (len(ks),) left-side  (-X world -> -px) distance from cx_px
      chin_y_px: detected chin bottom Y pixel
      face_mask: (H, W) bool mask of extracted face skin component
    """
    H_im, W_im, _ = rgba.shape
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]
    S_px = max(cy_px - ey_px, 10.0)

    # Sample core cheek skin color from clean mid-face zone (below eyes, above mouth/chin)
    yy, xx = np.mgrid[0:H_im, 0:W_im]
    seed_box = (
        (alpha > 0.70)
        & (np.abs(xx - cx_px) <= 0.35 * S_px)
        & (yy >= ey_px + 0.20 * S_px)
        & (yy <= ey_px + 0.62 * S_px)
    )
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    if int(seed_box.sum()) < 40:
        return np.full(len(ks), np.nan), np.full(len(ks), np.nan), cy_px, np.zeros((H_im, W_im), dtype=bool)
    l_lo, l_hi = np.percentile(lum[seed_box], [35.0, 95.0])
    seed_clean = seed_box & (lum >= l_lo) & (lum <= l_hi)
    sk = np.median(rgb[seed_clean if int(seed_clean.sum()) >= 20 else seed_box], axis=0)
    sk_lum = float(0.299 * sk[0] + 0.587 * sk[1] + 0.114 * sk[2])

    # Chromaticity-tolerant skin mask (keeps shaded jawline skin while stopping cleanly at dark hair/outlines)
    dr = rgb - sk[None, None, :]
    d_l = 0.299 * dr[:, :, 0] + 0.587 * dr[:, :, 1] + 0.114 * dr[:, :, 2]
    d_c = np.linalg.norm(dr - d_l[:, :, None], axis=2)

    # Slight extra luminance tolerance on shaded 3D render edges so jawline shadow is not clipped
    lum_tol = 0.26 if is_render else 0.24
    chr_tol = 0.14 if is_render else 0.13
    # Reject dark neck-under-chin shadow below chin region (prevents flood-fill leaking down the neck!)
    raw_skin = (
        (alpha > 0.50)
        & (d_c < chr_tol)
        & (np.abs(d_l) < lum_tol)
        & (lum > sk_lum * 0.62)
        & (yy >= ey_px - 0.15 * S_px)
        & (yy <= cy_px + 0.25 * S_px)
        & (np.abs(xx - cx_px) <= 1.05 * S_px)
    )
    # Close tiny horizontal gaps (e.g. faint mouth line) without bridging across hair
    closed = binary_closing(raw_skin, structure=np.ones((3, 5), dtype=bool))
    closed = binary_fill_holes(closed)

    # Keep ONLY the connected component containing the mid-face center
    labeled, n_cc = label(closed)
    seed_y = int(np.clip(round(ey_px + 0.42 * S_px), 0, H_im - 1))
    seed_x = int(np.clip(round(cx_px), 0, W_im - 1))
    cc_id = int(labeled[seed_y, seed_x])
    if cc_id == 0:
        # Search small neighborhood around mid-face center
        patch = labeled[max(0, seed_y - 8):min(H_im, seed_y + 9), max(0, seed_x - 8):min(W_im, seed_x + 9)]
        nz = patch[patch > 0]
        if len(nz) == 0:
            return np.full(len(ks), np.nan), np.full(len(ks), np.nan), cy_px, np.zeros((H_im, W_im), dtype=bool)
        vals, cnts = np.unique(nz, return_counts=True)
        cc_id = int(vals[np.argmax(cnts)])
    face_mask = labeled == cc_id

    # Detect chin Y cleanly: find the minimum-width neck pinch OR bottom of bright face skin
    # Scan downward from ey_px + 0.65*S_px to cy_px + 0.22*S_px; detect chin tip by luminance drop or width pinch
    y_scan_lo = int(max(0, round(ey_px + 0.65 * S_px)))
    y_scan_hi = int(min(H_im - 1, round(cy_px + 0.22 * S_px)))
    chin_y_det = cy_px
    mid_lums = []
    mid_ys = []
    for yi in range(y_scan_lo, y_scan_hi + 1):
        row_m = face_mask[yi] & (np.abs(np.arange(W_im) - cx_px) <= 0.20 * S_px)
        if int(row_m.sum()) >= 3:
            mid_lums.append(float(np.median(lum[yi, row_m])))
            mid_ys.append(yi)
        else:
            break
    if mid_ys:
        # Chin tip is either the last row of the face mask or where neck-shadow drops brightness sharply
        chin_y_det = float(mid_ys[-1])
        if len(mid_lums) >= 8:
            l_arr = np.asarray(mid_lums, dtype=np.float64)
            # Detect sharp chin-to-neck shadow drop (>5% luminance drop below cheek brightness)
            bright_ref = float(np.percentile(l_arr[:max(4, len(l_arr) // 3)], 60))
            below_drop = np.where(l_arr < bright_ref - 0.055)[0]
            if len(below_drop) > 0 and below_drop[0] >= 3:
                chin_y_det = float(mid_ys[int(below_drop[0])])

    # Measure L/R contour distances from cx_px at each dense band k (k=0 at chin_y_det, k=1 at ey_px)
    S_eff = max(chin_y_det - ey_px, 10.0)
    x_l = np.full(len(ks), np.nan, dtype=np.float64)
    x_r = np.full(len(ks), np.nan, dtype=np.float64)
    for i, kv in enumerate(ks):
        yi = int(np.clip(round(chin_y_det - float(kv) * S_eff), 0, H_im - 1))
        # Scan outward from cx_px to left and right within face_mask
        xs_on = np.where(face_mask[yi])[0]
        if len(xs_on) < 6:
            continue
        # Only use contiguous run containing cx_px so stray cheek fragments don't jump
        cx_i = int(round(cx_px))
        if not face_mask[yi, np.clip(cx_i, 0, W_im - 1)]:
            continue
        # Walk right (+px = character's Left +X)
        xr_pos = cx_i
        while xr_pos + 1 < W_im and face_mask[yi, xr_pos + 1]:
            xr_pos += 1
        # Walk left (-px = character's Right -X)
        xl_pos = cx_i
        while xl_pos - 1 >= 0 and face_mask[yi, xl_pos - 1]:
            xl_pos -= 1
        dl_v = float(xr_pos - cx_px)
        dr_v = float(cx_px - xl_pos)
        if dl_v > 0.06 * S_eff:
            x_l[i] = dl_v
        if dr_v > 0.06 * S_eff:
            x_r[i] = dr_v

    return x_l, x_r, chin_y_det, face_mask


def _draw_contour_qa(
    img_2d: np.ndarray,
    img_before: np.ndarray,
    img_after: np.ndarray,
    ey_px: float,
    cx_px: float,
    ks: np.ndarray,
    xl_2d: np.ndarray,
    xr_2d: np.ndarray,
    cy_2d: float,
    xl_bef: np.ndarray,
    xr_bef: np.ndarray,
    cy_bef: float,
    xl_aft: np.ndarray,
    xr_aft: np.ndarray,
    cy_aft: float,
    out_path: Path,
):
    """Save a 4-panel 1:1 visual QA overlay: Ref | Before + Contours | After + Contours | 50/50 Overlay."""
    def to_rgb_pil(arr: np.ndarray) -> Image.Image:
        bg = np.array([0.11, 0.11, 0.13], dtype=np.float32)
        comp = arr[:, :, :3] * arr[:, :, 3:4] + bg[None, None, :] * (1.0 - arr[:, :, 3:4])
        return Image.fromarray(np.clip(comp * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    p_ref = to_rgb_pil(img_2d)
    p_bef = to_rgb_pil(img_before)
    p_aft = to_rgb_pil(img_after)
    ov_arr = 0.5 * np.asarray(p_ref, dtype=np.float32) + 0.5 * np.asarray(p_aft, dtype=np.float32)
    p_ov = Image.fromarray(np.clip(ov_arr, 0, 255).astype(np.uint8), mode="RGB")

    def plot_curve(im: Image.Image, xl: np.ndarray, xr: np.ndarray, cy: float, color: tuple[int, int, int]):
        dr = ImageDraw.Draw(im)
        S_e = max(cy - ey_px, 10.0)
        pts_l, pts_r = [], []
        for i, kv in enumerate(ks):
            y = cy - float(kv) * S_e
            if np.isfinite(xl[i]):
                pts_l.append((cx_px + float(xl[i]), y))
            if np.isfinite(xr[i]):
                pts_r.append((cx_px - float(xr[i]), y))
        if len(pts_l) >= 2:
            dr.line(pts_l, fill=color, width=2)
        if len(pts_r) >= 2:
            dr.line(pts_r, fill=color, width=2)
        dr.ellipse((cx_px - 3, cy - 3, cx_px + 3, cy + 3), fill=color)

    plot_curve(p_ref, xl_2d, xr_2d, cy_2d, (60, 240, 120))
    plot_curve(p_bef, xl_2d, xr_2d, cy_2d, (60, 240, 120))
    plot_curve(p_bef, xl_bef, xr_bef, cy_bef, (255, 80, 80))
    plot_curve(p_aft, xl_2d, xr_2d, cy_2d, (60, 240, 120))
    plot_curve(p_aft, xl_aft, xr_aft, cy_aft, (80, 220, 255))

    tw, th = 360, 360
    pad, hdr = 10, 28
    panels = [
        ("1. REF 2D (Green=Target)", p_ref),
        ("2. BEFORE 3D (Red=3D, Green=Ref)", p_bef),
        ("3. AFTER 3D (Cyan=3D, Green=Ref)", p_aft),
        ("4. 50/50 OVERLAY (Ref vs After)", p_ov),
    ]
    canvas = Image.new("RGB", (pad + len(panels) * (tw + pad), pad + hdr + th + pad), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for i, (title, im) in enumerate(panels):
        x0 = pad + i * (tw + pad)
        draw.text((x0 + 4, pad + 6), title, fill=(235, 235, 240))
        canvas.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (x0, pad + hdr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ply", required=True)
    ap.add_argument("--design", required=True, help="2D design RGBA PNG (01_input/front_rgba.png)")
    ap.add_argument("--design-landmarks", required=True, help="01_input/landmarks.json")
    ap.add_argument("--strength", type=float, default=0.75, help="Blend factor toward 2D target contour (0..1)")
    ap.add_argument("--max-scale", type=float, default=1.12, help="Conservative max horizontal scale per band")
    ap.add_argument("--min-scale", type=float, default=0.88, help="Conservative min horizontal scale per band")
    ap.add_argument("--no-z-fix", action="store_true", help="Disable vertical eye-to-chin length correction")
    ap.add_argument("--check-only", action="store_true", help="Measure 1:1 2D contour error without modifying PLY")
    ap.add_argument("--force", action="store_true", help="Apply warp even when contour is within tolerance")
    ap.add_argument("--out-ply", required=True)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-qa", default=None, help="Optional 4-panel 1:1 contour QA overlay PNG")
    args = ap.parse_args()

    d, _ = read_ply(args.ply)
    lm_full = json.loads(Path(args.design_landmarks).read_text(encoding="utf-8"))
    lm = lm_full["marks"]

    xyz = np.column_stack([d["x"], d["y"], d["z"]]).astype(np.float64)
    op = 1.0 / (1.0 + np.exp(-np.clip(d["opacity"], -20, 20)))

    z_lo = float(np.percentile(xyz[op > 0.25, 2], 0.2))
    z_hi = float(np.percentile(xyz[op > 0.25, 2], 99.8))
    H = max(z_hi - z_lo, 1e-4)

    t_eye = 0.5 * (float(lm["eye_l"]["t"]) + float(lm["eye_r"]["t"]))
    t_chin = float(lm["chin"]["t"])
    S_lm = max((t_eye - t_chin) * H, 0.015 * H)
    z_eye = z_lo + t_eye * H
    z_chin_lm = z_lo + t_chin * H
    z_mid = 0.5 * (z_eye + z_chin_lm)

    # Estimate face center X and front surface Y from visible head splats
    m_head = (op > 0.30) & (xyz[:, 2] >= z_chin_lm - 0.1 * S_lm) & (xyz[:, 2] <= z_eye + 0.15 * S_lm) & (np.abs(xyz[:, 0]) < S_lm * 1.1)
    if int(m_head.sum()) < 30:
        if not args.check_only:
            write_ply(args.out_ply, d)
        print(json.dumps({"changed": False, "reason": "insufficient head splats"}))
        return 0
    face_y = float(np.percentile(xyz[m_head, 1], 12.0))
    m_front = m_head & (xyz[:, 1] <= face_y + 0.35 * S_lm)
    face_cx = float(np.median(xyz[m_front, 0])) if int(m_front.sum()) >= 20 else 0.0

    # 1. Render 0-deg orthographic face via vork & register 2D design 1:1 on the exact same 512x512 grid
    size = 512
    view_h = 3.2 * S_lm
    u_per_px = view_h / float(size)
    ey_px = 0.5 * size - (z_eye - z_mid) / u_per_px
    cy_px_lm = 0.5 * size - (z_chin_lm - z_mid) / u_per_px
    cx_px = 0.5 * size

    img_3d_bef = _render_ortho_face(Path(args.ply), face_cx, face_y, z_mid, view_h, size=size)
    img_3d_bef_jaw = _render_ortho_face(
        Path(args.ply), face_cx, face_y, z_mid, view_h, size=size, mask_neck_data=(d, z_eye, S_lm),
    )
    img_2d = _register_2d_design(Path(args.design), lm_full, view_h, S_lm, size=size)

    # 2. Extract dense 24-band L/R contours on BOTH images in the exact same 2D pixel space
    #    (3D uses neck-masked render so jawline NEVER leaks down onto the neck!)
    ks = np.linspace(0.08, 0.78, 24)
    xl_2d, xr_2d, cy_2d, _ = _extract_face_contour_2d(img_2d, ey_px, cy_px_lm, cx_px, ks, is_render=False)
    xl_3d, xr_3d, cy_3d, _ = _extract_face_contour_2d(img_3d_bef_jaw, ey_px, cy_px_lm, cx_px, ks, is_render=True)

    # Measure vertical chin error in same 2D pixel space
    S_2d_px = max(cy_2d - ey_px, 10.0)
    S_3d_px = max(cy_3d - ey_px, 10.0)
    S_3d = S_3d_px * u_per_px
    z_ratio = S_2d_px / S_3d_px
    z_ratio_err = abs(z_ratio - 1.0)

    ok_l = np.isfinite(xl_2d) & np.isfinite(xl_3d) & (xl_3d > 4.0)
    ok_r = np.isfinite(xr_2d) & np.isfinite(xr_3d) & (xr_3d > 4.0)
    if int(ok_l.sum()) < 6 or int(ok_r.sum()) < 6:
        if not args.check_only:
            write_ply(args.out_ply, d)
        rep = {"changed": False, "reason": "insufficient same-space contour bands", "ok_l": int(ok_l.sum()), "ok_r": int(ok_r.sum())}
        print(json.dumps(rep, indent=2))
        return 0

    raw_l = np.where(ok_l, xl_2d / np.maximum(xl_3d, 1.0), 1.0)
    raw_r = np.where(ok_r, xr_2d / np.maximum(xr_3d, 1.0), 1.0)
    err_before_pct = round(100.0 * float(np.median(np.concatenate([np.abs(raw_l[ok_l] - 1.0), np.abs(raw_r[ok_r] - 1.0)]))), 2)

    if args.check_only or ((not args.force) and z_ratio_err <= 0.04 and err_before_pct <= 4.5):
        if not args.check_only:
            write_ply(args.out_ply, d)
        rep = {
            "mode": "same_space_2d_render",
            "changed": False,
            "reason": "check_only" if args.check_only else "contour already matches 2D design within tolerance",
            "z_ratio_2d_over_3d": round(z_ratio, 4),
            "z_ratio_err_pct": round(z_ratio_err * 100.0, 2),
            "width_err_before_pct": err_before_pct,
        }
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        if args.out_qa:
            _draw_contour_qa(img_2d, img_3d_bef, img_3d_bef, ey_px, cx_px, ks, xl_2d, xr_2d, cy_2d, xl_3d, xr_3d, cy_3d, xl_3d, xr_3d, cy_3d, Path(args.out_qa))
        print(json.dumps(rep, indent=2))
        return 0

    # 3. Build smooth, low-degree, conservatively clamped Z-length + L/R X-contour warp
    scale_z = 1.0
    z_changed = False
    delta_chin = 0.0
    if (not args.no_z_fix) and z_ratio_err > 0.03:
        scale_z = float(np.clip(1.0 + args.strength * (z_ratio - 1.0), 0.90, 1.08))
        delta_chin = S_3d * (1.0 - scale_z)
        z_changed = True

    # Fit a smooth linear taper (a + b*k) to L/R ratios instead of a wavy per-row curve:
    # mathematically guarantees a smooth, dent-free V-jaw / oval cheek contour!
    def _smooth_linear_scale(ok_mask: np.ndarray, raw_vals: np.ndarray) -> np.ndarray:
        kv = ks[ok_mask]
        rv = np.clip(raw_vals[ok_mask], 0.78, 1.22)
        if len(kv) >= 3:
            A = np.column_stack([np.ones_like(kv), kv])
            c, *_ = np.linalg.lstsq(A, rv, rcond=None)
            fit = c[0] + c[1] * ks
        else:
            fit = np.full_like(ks, float(np.median(rv)))
        return np.clip(1.0 + args.strength * (fit - 1.0), args.min_scale, args.max_scale)

    scales_l = _smooth_linear_scale(ok_l, raw_l)
    scales_r = _smooth_linear_scale(ok_r, raw_r)

    z_chin_eff = z_eye - S_3d * scale_z
    S_eff = max(z_eye - z_chin_eff, 0.015 * H)

    def _contour_transform(pts: np.ndarray) -> np.ndarray:
        out_p = pts.copy()
        # Smooth Z-length correction (full jaw depth, tapered cleanly into neck -> zero double-chin!)
        if z_changed:
            u_below = (z_eye - pts[:, 2]) / max(S_3d, 1e-4)
            w_face = smoothstep(0.12, 0.34, u_below) * np.clip((u_below - 0.12) / 0.88, 0.0, 1.0)
            w_neck_taper = 1.0 - smoothstep(1.00, 1.55, u_below)
            disp_prof = np.where(u_below <= 1.0, w_face, w_neck_taper)
            w_depth_z = 1.0 - smoothstep(face_y + 1.10 * S_3d, face_y + 1.75 * S_3d, pts[:, 1])
            w_lat_z = 1.0 - smoothstep(S_3d * 0.95, S_3d * 1.45, np.abs(pts[:, 0] - face_cx))
            out_p[:, 2] = pts[:, 2] + delta_chin * disp_prof * w_depth_z * w_lat_z

        # Smooth L/R horizontal contour alignment
        k_p = (out_p[:, 2] - z_chin_eff) / S_eff
        dx_p = out_p[:, 0] - face_cx
        sc_l_p = np.interp(k_p, ks, scales_l, left=scales_l[0], right=1.0)
        sc_r_p = np.interp(k_p, ks, scales_r, left=scales_r[0], right=1.0)
        w_side = smoothstep(-0.10 * S_eff, 0.10 * S_eff, dx_p)
        scale_x_k = sc_r_p * (1.0 - w_side) + sc_l_p * w_side
        w_z = smoothstep(-0.12, 0.08, k_p) * (1.0 - smoothstep(0.72, 0.94, k_p))
        w_y = 1.0 - smoothstep(face_y + 0.65 * S_eff, face_y + 1.25 * S_eff, out_p[:, 1])
        w_x = 1.0 - smoothstep(S_eff * 0.90, S_eff * 1.45, np.abs(dx_p))
        eff_sx = 1.0 + (scale_x_k - 1.0) * (w_z * w_y * w_x)
        out_p[:, 0] = face_cx + dx_p * eff_sx
        return out_p

    out, jac_rep = transform_gaussians(d, _contour_transform, min_det=0.45)
    write_ply(args.out_ply, out)

    # 4. Re-render 0-deg AFTER warp to verify real 2D contour improvement!
    img_3d_aft = _render_ortho_face(Path(args.out_ply), face_cx, face_y, z_mid, view_h, size=size)
    img_3d_aft_jaw = _render_ortho_face(
        Path(args.out_ply), face_cx, face_y, z_mid, view_h, size=size, mask_neck_data=(out, z_eye, S_lm),
    )
    xl_aft, xr_aft, cy_aft, _ = _extract_face_contour_2d(img_3d_aft_jaw, ey_px, cy_px_lm, cx_px, ks, is_render=True)
    ok_la = np.isfinite(xl_2d) & np.isfinite(xl_aft) & (xl_aft > 4.0)
    ok_ra = np.isfinite(xr_2d) & np.isfinite(xr_aft) & (xr_aft > 4.0)
    err_after_pct = round(
        100.0 * float(np.median(np.concatenate([
            np.abs(xl_2d[ok_la] / np.maximum(xl_aft[ok_la], 1.0) - 1.0),
            np.abs(xr_2d[ok_ra] / np.maximum(xr_aft[ok_ra], 1.0) - 1.0),
        ]))), 2
    ) if (ok_la.any() and ok_ra.any()) else err_before_pct
    z_err_after_pct = round(abs(S_2d_px / max(cy_aft - ey_px, 10.0) - 1.0) * 100.0, 2)

    if args.out_qa:
        _draw_contour_qa(
            img_2d, img_3d_bef, img_3d_aft, ey_px, cx_px, ks,
            xl_2d, xr_2d, cy_2d, xl_3d, xr_3d, cy_3d, xl_aft, xr_aft, cy_aft,
            Path(args.out_qa),
        )

    rep = {
        "mode": "same_space_2d_render",
        "changed": True,
        "scale_z": round(scale_z, 4),
        "z_ratio_err_before_pct": round(z_ratio_err * 100.0, 2),
        "z_ratio_err_after_pct": z_err_after_pct,
        "width_err_before_pct": err_before_pct,
        "width_err_after_pct": err_after_pct,
        "applied_scale_L_range": [round(float(scales_l.min()), 3), round(float(scales_l.max()), 3)],
        "applied_scale_R_range": [round(float(scales_r.min()), 3), round(float(scales_r.max()), 3)],
        "jacobian": jac_rep,
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
