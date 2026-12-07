#!/usr/bin/env python3
"""Unified measurement-only face contour & 3D depth diagnostics for 3DGS PLY models.

Design principles (3DGS-native, SSoT):
  1. Measurement ONLY — never pushes/pulls splats like a polygon mesh.
  2. Data-driven CIE Lab skin model — uses Stage 1 `character_config.json`
     (`derived_skin_2d.median_lab` / `std_lab`) when available, falling back to
     robust Lab median/MAD cheek sampling. Works for any skin tone (no bright/warm
     RGB hardcodes).
  3. Real-image-to-real-image frontal contour comparison:
     - Compares `01_input/front_rgba.png` directly against an actual 0-deg 3DGS
       render (`--render-front`, e.g. `render_views.py` `full_000.png`) using the
       exact same Lab connected-component flood-fill on both images (never sparse
       point-cloud Z-buffering or temporary opacity-hack renders).
  4. 3D facial convexity & depth sanity (cheek wrap, midline nose prominence,
     front-to-back skin depth span) directly from the 3DGS PLY without forcing
     a rigid E-line template.

Usage:
    python scripts/face_metrics.py --ply 02_gen/chosen.ply \
        --design 01_input/front_rgba.png \
        --render-front qa/views/stage3/full_000.png \
        --design-landmarks 01_input/landmarks.json \
        --config character_config.json \
        --out-json qa/face_metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_fill_holes, label

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ply_io import read_ply  # noqa: E402

SH_C0 = 0.28209479177387814
DEFAULT_CONTOUR_BANDS = (0.20, 0.35, 0.50, 0.65)


def rgb_to_lab(rgb01: np.ndarray) -> np.ndarray:
    """Convert sRGB float array in [0, 1] (..., 3) to D65 CIE Lab."""
    f = np.clip(rgb01, 0.0, 1.0).astype(np.float32)
    lin = np.where(f > 0.04045, ((f + 0.055) / 1.055) ** 2.4, f / 12.92)
    X = (lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375) / 0.95047
    Y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
    Z = (lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041) / 1.08883
    eps = 0.008856
    fx = np.where(X > eps, np.cbrt(X), 7.787 * X + 16.0 / 116.0)
    fy = np.where(Y > eps, np.cbrt(Y), 7.787 * Y + 16.0 / 116.0)
    fz = np.where(Z > eps, np.cbrt(Z), 7.787 * Z + 16.0 / 116.0)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def resolve_skin_lab_model(
    cfg: dict | None = None,
    fallback_rgb: np.ndarray | None = None,
) -> dict:
    """Return a character-specific CIE Lab skin model from Stage 1 config or fallback samples."""
    derived = (cfg or {}).get("derived_skin_2d")
    if isinstance(derived, dict) and "median_lab" in derived:
        med_lab = np.asarray(derived["median_lab"], dtype=np.float32)
        std_lab = np.asarray(derived.get("std_lab", [4.0, 2.5, 2.5]), dtype=np.float32)
        med_rgb = np.asarray(derived["median_rgb"], dtype=np.float32) if "median_rgb" in derived else None
        ab_std = float(np.hypot(std_lab[1], std_lab[2]))
        l_tol = float(np.clip(4.0 * float(std_lab[0]), 16.0, 34.0))
        ab_tol = float(np.clip(3.5 * ab_std, 9.0, 22.0))
        return {
            "median_lab": med_lab,
            "median_rgb": med_rgb,
            "l_tol": l_tol,
            "ab_tol": ab_tol,
            "source": "character_config.derived_skin_2d",
        }

    if fallback_rgb is not None and len(fallback_rgb) >= 12:
        pts = np.asarray(fallback_rgb, dtype=np.float32)
        lab = rgb_to_lab(pts)
        med_lab = np.median(lab, axis=0)
        d_lab = np.linalg.norm(lab - med_lab[None, :], axis=1)
        mad = max(float(np.median(d_lab)), 2.5)
        inliers = d_lab <= max(2.2 * mad, 10.0)
        if int(inliers.sum()) >= 12:
            pts, lab = pts[inliers], lab[inliers]
        med_lab = np.median(lab, axis=0).astype(np.float32)
        med_rgb = np.median(pts, axis=0).astype(np.float32)
        std_lab = np.std(lab, axis=0).astype(np.float32)
        ab_std = float(np.hypot(std_lab[1], std_lab[2]))
        l_tol = float(np.clip(4.0 * float(std_lab[0]), 16.0, 34.0))
        ab_tol = float(np.clip(3.5 * ab_std, 9.0, 22.0))
        return {
            "median_lab": med_lab,
            "median_rgb": med_rgb,
            "l_tol": l_tol,
            "ab_tol": ab_tol,
            "source": "cheek_lab_fallback",
        }

    raise ValueError("Cannot resolve skin Lab model: provide character_config.derived_skin_2d or cheek samples.")


def lab_skin_mask(
    lab: np.ndarray,
    skin_model: dict,
    *,
    l_scale: float = 1.0,
    ab_scale: float = 1.0,
) -> np.ndarray:
    """Boolean mask of pixels/splats matching the character's CIE Lab skin model."""
    med = skin_model["median_lab"]
    dL = np.abs(lab[..., 0] - med[0])
    dAB = np.hypot(lab[..., 1] - med[1], lab[..., 2] - med[2])
    return (dL <= skin_model["l_tol"] * l_scale) & (dAB <= skin_model["ab_tol"] * ab_scale)


def _load_rgb_and_fg(img_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load an RGBA or solid-background RGB image as float32 RGB in [0,1] and boolean fg mask."""
    im = Image.open(img_path)
    if im.mode in ("RGBA", "LA") or ("transparency" in im.info):
        arr = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
        if int((arr[:, :, 3] <= 0.1).sum()) >= 100:
            return arr[:, :, :3], arr[:, :, 3] > 0.35
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    corners = np.concatenate([
        arr[2:14, 2:14].reshape(-1, 3),
        arr[2:14, w - 14:w - 2].reshape(-1, 3),
    ], axis=0)
    bg = np.median(corners, axis=0)
    fg = np.linalg.norm(arr - bg[None, None, :], axis=-1) > 0.06
    return arr, fg


def _measure_image_face_widths(
    img_path: Path,
    lm_full: dict,
    cfg: dict | None = None,
    *,
    ks: tuple[float, ...] = DEFAULT_CONTOUR_BANDS,
    use_design_px: bool = False,
    l_scale: float = 1.20,
    ab_scale: float = 1.20,
) -> tuple[np.ndarray, list[float], dict | None]:
    """Extract Lab connected-component face widths (w / S) and L/R asymmetry from a 2D frontal image."""
    rgb, fg = _load_rgb_and_fg(img_path)
    H_im, W_im = rgb.shape[:2]
    marks = lm_full.get("marks", {})

    if use_design_px and "x_px" in marks["eye_l"] and "y_px" in marks["chin"]:
        cx_px = 0.5 * (float(marks["eye_l"]["x_px"]) + float(marks["eye_r"]["x_px"]))
        ey_px = 0.5 * (float(marks["eye_l"]["y_px"]) + float(marks["eye_r"]["y_px"]))
        cy_px = float(marks["chin"]["y_px"])
    else:
        ys_fg, xs_fg = np.where(fg)
        if len(ys_fg) < 50:
            return np.full(len(ks), np.nan, dtype=np.float64), [], None
        y_top, y_bot = float(ys_fg.min()), float(ys_fg.max())
        H_fg = max(y_bot - y_top, 20.0)
        t_eye = 0.5 * (float(marks["eye_l"]["t"]) + float(marks["eye_r"]["t"]))
        t_chin = float(marks["chin"]["t"])
        ey_px = y_bot - t_eye * H_fg
        cy_px = y_bot - t_chin * H_fg
        # Horizontal center from the head band (top to chin) so asymmetric weapons/arms don't shift cx
        head_fg = fg[int(max(0, y_top)):int(min(H_im, round(cy_px + 2))), :]
        _, hxs = np.where(head_fg)
        cx_px = float(np.median(hxs)) if len(hxs) >= 20 else float(np.median(xs_fg))

    S_px = max(cy_px - ey_px, 8.0)
    yy, xx = np.mgrid[0:H_im, 0:W_im]
    seed_box = (
        fg
        & (np.abs(xx - cx_px) <= 0.35 * S_px)
        & (yy >= ey_px + 0.22 * S_px)
        & (yy <= ey_px + 0.65 * S_px)
    )
    try:
        # For the 2D design image, prefer Stage 1 derived_skin_2d; for 3D renders, sample its own cheek Lab
        # so slight exposure/tone differences between 2D art and 3D render never break segmentation.
        skin_model = resolve_skin_lab_model(
            cfg if use_design_px else None,
            rgb[seed_box] if int(seed_box.sum()) >= 12 else None,
        )
    except ValueError:
        return np.full(len(ks), np.nan, dtype=np.float64), [], None

    lab = rgb_to_lab(rgb)
    raw_skin = (
        fg
        & lab_skin_mask(lab, skin_model, l_scale=l_scale, ab_scale=ab_scale)
        & (yy >= ey_px - 0.15 * S_px)
        & (yy <= cy_px + 0.15 * S_px)
        & (np.abs(xx - cx_px) <= 1.25 * S_px)
    )
    closed = binary_fill_holes(binary_closing(raw_skin, structure=np.ones((3, 5), dtype=bool)))
    labeled, _ = label(closed)
    sx = int(np.clip(round(cx_px), 0, W_im - 1))
    sy = int(np.clip(round(ey_px + 0.42 * S_px), 0, H_im - 1))
    cc_id = int(labeled[sy, sx])
    if cc_id == 0:
        r = max(4, int(round(0.20 * S_px)))
        patch = labeled[max(0, sy - r):min(H_im, sy + r + 1), max(0, sx - r):min(W_im, sx + r + 1)]
        nz = patch[patch > 0]
        if len(nz) > 0:
            vals, cnts = np.unique(nz, return_counts=True)
            cc_id = int(vals[np.argmax(cnts)])
    face_mask = (labeled == cc_id) if cc_id > 0 else np.zeros((H_im, W_im), dtype=bool)

    # Re-center sx on the face component's mid-cheek median X so L/R asymmetry isn't skewed by bbox center
    mid_rows = face_mask[int(max(0, round(ey_px + 0.25 * S_px))):int(min(H_im, round(ey_px + 0.70 * S_px))), :]
    _, mxs = np.where(mid_rows)
    if len(mxs) >= 15:
        sx = int(np.clip(round(float(np.median(mxs))), 0, W_im - 1))

    widths = []
    lr_asyms = []
    for kv in ks:
        yi = int(np.clip(round(cy_px - float(kv) * S_px), 0, H_im - 1))
        if not face_mask[yi, sx]:
            widths.append(np.nan)
            continue
        xr = sx
        while xr + 1 < W_im and face_mask[yi, xr + 1]:
            xr += 1
        xl = sx
        while xl - 1 >= 0 and face_mask[yi, xl - 1]:
            xl -= 1
        dl = float(xr - sx)
        dr = float(sx - xl)
        w = (dl + dr) / S_px
        if w > 0.15:
            widths.append(w)
            if dl > 0.05 * S_px and dr > 0.05 * S_px:
                lr_asyms.append(abs(dl - dr) / max(0.5 * (dl + dr), 1e-6) * 100.0)
        else:
            widths.append(np.nan)

    return np.asarray(widths, dtype=np.float64), lr_asyms, skin_model


def evaluate_face_geometry(
    data: np.ndarray,
    design_path: Path,
    landmarks_path: Path,
    cfg: dict | None = None,
    *,
    render_front_path: Path | None = None,
    ks: tuple[float, ...] = DEFAULT_CONTOUR_BANDS,
    max_contour_err_pct: float = 16.0,
    max_lr_asym_pct: float = 25.0,
    min_cheek_wrap_pct: float = 3.0,
    min_depth_span_pct: float = 15.0,
) -> tuple[dict, list[str]]:
    """Measure 3D depth sanity on the PLY and (when render_front_path is given) 2D-vs-render frontal contour.

    Returns (stats_dict, failures_list).
    """
    lm_full = json.loads(landmarks_path.read_text(encoding="utf-8"))
    lm_marks = lm_full.get("marks", {})
    if not all(k in lm_marks for k in ("eye_l", "eye_r", "chin")):
        return {"skipped": "landmarks missing eye_l/eye_r/chin"}, []

    xyz = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)
    fdc = np.column_stack([data["f_dc_0"], data["f_dc_1"], data["f_dc_2"]]).astype(np.float32)
    rgb = np.clip(0.5 + SH_C0 * fdc, 0.0, 1.0)
    op = 1.0 / (1.0 + np.exp(-np.clip(data["opacity"].astype(np.float64), -20.0, 20.0)))

    op_mask = op > 0.25
    if int(op_mask.sum()) < 100:
        return {"skipped": "insufficient opaque splats"}, []
    zmin = float(np.percentile(xyz[op_mask, 2], 0.2))
    zmax = float(np.percentile(xyz[op_mask, 2], 99.8))
    H = max(zmax - zmin, 1e-4)
    xc_med = float(np.median(xyz[op_mask, 0]))

    t_eye = 0.5 * (float(lm_marks["eye_l"]["t"]) + float(lm_marks["eye_r"]["t"]))
    t_chin = float(lm_marks["chin"]["t"])
    z_eye = zmin + t_eye * H
    z_chin = zmin + t_chin * H
    S = max(z_eye - z_chin, 0.015 * H)
    d_eye = max(abs(float(lm_marks["eye_r"]["x"]) - float(lm_marks["eye_l"]["x"])) * H, 0.015 * H)
    eye_x_lm = xc_med + 0.5 * (float(lm_marks["eye_l"]["x"]) + float(lm_marks["eye_r"]["x"])) * H
    half_w = max(d_eye * 1.15, S * 0.72)

    in_box = (
        op_mask
        & (xyz[:, 2] >= z_chin - 0.15 * S)
        & (xyz[:, 2] <= z_eye + 0.35 * S)
        & (np.abs(xyz[:, 0] - eye_x_lm) <= max(half_w * 1.35, 1.40 * S))
    )
    idx_box = np.nonzero(in_box)[0]
    if len(idx_box) < 40:
        return {"skipped": "insufficient splats in head box"}, []

    xyz_b = xyz[idx_box]
    rgb_b = rgb[idx_box]
    lab_b = rgb_to_lab(rgb_b)
    y_front_ref = float(np.percentile(xyz_b[:, 1], 12.0))

    cheek_seed = (
        (xyz_b[:, 1] <= y_front_ref + 0.35 * S)
        & (xyz_b[:, 2] >= z_chin + 0.25 * S)
        & (xyz_b[:, 2] <= z_eye - 0.20 * S)
        & (np.abs(xyz_b[:, 0] - eye_x_lm) <= d_eye * 0.75)
    )
    try:
        skin_model_3d = resolve_skin_lab_model(cfg, rgb_b[cheek_seed] if int(cheek_seed.sum()) >= 12 else rgb_b)
    except ValueError:
        return {"skipped": "could not resolve Lab skin model"}, []

    is_skin_3d = lab_skin_mask(lab_b, skin_model_3d, l_scale=1.35, ab_scale=1.25) & (xyz_b[:, 1] <= y_front_ref + 0.55 * S)
    if int(is_skin_3d.sum()) < 30:
        return {"skipped": "insufficient 3D front facial skin splats", "skin_model_source": skin_model_3d["source"]}, []

    m_cx = is_skin_3d & (xyz_b[:, 2] >= z_chin + 0.25 * S) & (xyz_b[:, 2] <= z_eye - 0.15 * S)
    face_cx = float(np.median(xyz_b[m_cx, 0])) if int(m_cx.sum()) >= 20 else eye_x_lm

    # 1. 3D depth & convexity sanity (is the face genuinely 3D, not a flat billboard?)
    k_b = (xyz_b[:, 2] - z_chin) / S
    u_b = (xyz_b[:, 0] - face_cx) / half_w
    m_mid_band = is_skin_3d & (k_b >= 0.25) & (k_b <= 0.78)
    m_center = m_mid_band & (np.abs(u_b) <= 0.25)
    m_outer = m_mid_band & (np.abs(u_b) >= 0.55) & (np.abs(u_b) <= 0.95)
    cheek_wrap_pct = None
    if int(m_center.sum()) >= 8 and int(m_outer.sum()) >= 8:
        y_center = float(np.percentile(xyz_b[m_center, 1], 25.0))
        y_outer = float(np.percentile(xyz_b[m_outer, 1], 35.0))
        cheek_wrap_pct = round(100.0 * (y_outer - y_center) / S, 2)

    m_nose = is_skin_3d & (k_b >= 0.42) & (k_b <= 0.80) & (np.abs(u_b) <= 0.18)
    m_cheek_adj = is_skin_3d & (k_b >= 0.42) & (k_b <= 0.80) & (np.abs(u_b) >= 0.30) & (np.abs(u_b) <= 0.58)
    nose_prom_pct = None
    if int(m_nose.sum()) >= 5 and int(m_cheek_adj.sum()) >= 8:
        y_nose = float(np.percentile(xyz_b[m_nose, 1], 10.0))
        y_cheek = float(np.percentile(xyz_b[m_cheek_adj, 1], 25.0))
        nose_prom_pct = round(100.0 * (y_cheek - y_nose) / S, 2)

    y_skin = xyz_b[is_skin_3d, 1]
    depth_span_pct = round(100.0 * float(np.percentile(y_skin, 90.0) - np.percentile(y_skin, 5.0)) / S, 2)

    failures = []
    # Trigger flat-face failure only when BOTH cheek wrap and total face depth span are collapsed
    if (cheek_wrap_pct is not None and cheek_wrap_pct < min_cheek_wrap_pct) and depth_span_pct < min_depth_span_pct:
        failures.append(
            f"Gate 1 face appears flat/collapsed (cheek_wrap={cheek_wrap_pct:.1f}% < {min_cheek_wrap_pct:.1f}%, "
            f"depth_span={depth_span_pct:.1f}% < {min_depth_span_pct:.1f}% — re-select Stage 2 seed instead of mesh-like push/pull)"
        )
    elif depth_span_pct < 0.5 * min_depth_span_pct:
        failures.append(
            f"Gate 1 face depth span collapsed ({depth_span_pct:.1f}% < {0.5 * min_depth_span_pct:.1f}% of eye-chin span)"
        )

    # 2. Real 2D-design vs 2D-render frontal contour diagnostic (advisory — hair/fur can occlude cheeks)
    warnings: list[str] = []
    contour_stats: dict = {"status": "skipped (pass --render-front for 2D-vs-render contour comparison)"}
    if render_front_path is not None and Path(render_front_path).exists():
        w2d_arr, _, _ = _measure_image_face_widths(design_path, lm_full, cfg=cfg, ks=ks, use_design_px=True)
        wren_arr, lr_asyms, _ = _measure_image_face_widths(Path(render_front_path), lm_full, cfg=None, ks=ks, use_design_px=False)
        ok_bands = np.isfinite(w2d_arr) & np.isfinite(wren_arr) & (w2d_arr > 0.15)
        band_errs = np.where(ok_bands, (wren_arr - w2d_arr) / np.maximum(w2d_arr, 1e-4) * 100.0, np.nan)
        median_err = float(np.nanmedian(np.abs(band_errs))) if np.any(ok_bands) else 0.0
        max_err = float(np.nanmax(np.abs(band_errs))) if np.any(ok_bands) else 0.0
        median_asym = float(np.median(lr_asyms)) if lr_asyms else 0.0
        contour_stats = {
            "status": "evaluated",
            "render_front": str(render_front_path),
            "contour_ks": [round(float(v), 2) for v in ks],
            "design_widths_over_S": [None if not np.isfinite(w) else round(float(w), 4) for w in w2d_arr],
            "render_widths_over_S": [None if not np.isfinite(w) else round(float(w), 4) for w in wren_arr],
            "contour_err_pct_per_band": [None if not np.isfinite(v) else round(float(v), 1) for v in band_errs],
            "median_contour_width_err_pct": round(median_err, 1),
            "max_contour_width_err_pct": round(max_err, 1),
            "median_lr_asymmetry_pct": round(median_asym, 1),
        }
        if np.any(ok_bands) and median_err > max_contour_err_pct:
            warnings.append(
                f"Advisory: frontal skin-mask width diff median={median_err:.1f}% (> {max_contour_err_pct:.1f}%) — "
                "verify on 1:1 0-deg overlay (may be caused by side hair, pastel hair, or fur)"
            )
        if median_asym > max_lr_asym_pct:
            warnings.append(
                f"Advisory: frontal skin-mask L/R asymmetry median={median_asym:.1f}% (> {max_lr_asym_pct:.1f}%) — "
                "verify on 1:1 0-deg overlay (may be caused by asymmetric bangs/side hair)"
            )

    stats = {
        "skin_model_source": skin_model_3d["source"],
        "skin_median_lab": [round(float(v), 2) for v in skin_model_3d["median_lab"]],
        "cheek_wrap_pct": cheek_wrap_pct,
        "nose_prominence_pct": nose_prom_pct,
        "face_depth_span_pct": depth_span_pct,
        "front_skin_splats": int(is_skin_3d.sum()),
        "frontal_contour": contour_stats,
        "warnings": warnings,
    }
    return stats, failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ply", required=True)
    ap.add_argument("--design", required=True, help="01_input/front_rgba.png")
    ap.add_argument("--render-front", default=None, help="Optional 0-deg full-body render (e.g. full_000.png) for 2D-vs-render contour comparison")
    ap.add_argument("--design-landmarks", required=True, help="01_input/landmarks.json")
    ap.add_argument("--config", default=None, help="Optional character_config.json (reads derived_skin_2d)")
    ap.add_argument("--max-contour-err-pct", type=float, default=16.0)
    ap.add_argument("--max-lr-asym-pct", type=float, default=25.0)
    ap.add_argument("--min-cheek-wrap-pct", type=float, default=3.0)
    ap.add_argument("--min-depth-span-pct", type=float, default=15.0)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    data, _ = read_ply(args.ply)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config and Path(args.config).exists() else None
    stats, failures = evaluate_face_geometry(
        data,
        Path(args.design),
        Path(args.design_landmarks),
        cfg=cfg,
        render_front_path=Path(args.render_front) if args.render_front else None,
        max_contour_err_pct=args.max_contour_err_pct,
        max_lr_asym_pct=args.max_lr_asym_pct,
        min_cheek_wrap_pct=args.min_cheek_wrap_pct,
        min_depth_span_pct=args.min_depth_span_pct,
    )
    report = {
        "ply": str(args.ply),
        "design": str(args.design),
        "metrics": stats,
        "failures": failures,
        "status": "OK" if not failures else "FAIL",
    }
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
