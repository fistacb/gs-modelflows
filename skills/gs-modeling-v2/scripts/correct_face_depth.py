#!/usr/bin/env python3
"""Continuous analytic 3D face depth & nose-bridge alignment for 3DGS PLY models.

Replaces coarse grid-blurred Y-shifts (which either created grid bumps or melted slender noses)
with a C-infinity continuous analytic surface fit:
  Phase 1 (Skin-Only Extraction): Isolates front-facing face skin splats via adaptive chromaticity/
    luminance skin modeling so foreground bangs, hair, and neck never pollute the depth fit.
  Phase 2 (Smooth Current-Surface Fit): Fits a smooth low-order analytic polynomial surface
    y_cur(u, k) to the front face skin splats (captures drooping/flat noses without grid noise).
  Phase 3 (Continuous Parametric Target & Analytic Shift): Evaluates the anatomical face relief
    (glabella -> slender nose bridge & tip -> philtrum -> lips -> mentolabial crease -> chin ->
    cheek wrap) continuously at each splat's exact (x, z) coordinate, computing
    dy(u, k) = strength * (y_target(u, k) - y_cur(u, k)) with zero grid blur and a fold-free
    depth fade.
  Phase 4 (Health & Smoothness Report): Reports before/after midline E-line profile, nose
    prominence, and displacement stats.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ply_io import read_ply, write_ply  # noqa: E402

SH_C0 = 0.28209479177387814


def smoothstep(e0, e1, v):
    t = np.clip((v - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def infer_deform_from_head_ratio(t_chin: float) -> float:
    """Estimate stylization level in [0.0=realistic, 0.35=anime, 0.72=chibi/doll]."""
    head_frac = max(0.08, 1.0 - float(t_chin))
    return float(np.clip((head_frac - 0.10) / 0.24, 0.0, 0.75))


def eval_parametric_face_relief(u: np.ndarray, k: np.ndarray, deform: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate continuous analytic face depth relief (in units of eye-to-chin span S).

    Negative values protrude forward (-Y toward camera); positive values recess (+Y).
    Coordinates:
      k = (z - z_chin) / S   (0.0 = chin, ~0.30 = lips, ~0.58 = nose tip, 1.0 = eyes)
      u = (x - eye_x) / half_w  (0.0 = midline, +/-1.0 = face edge)
    """
    abs_u = np.abs(u)
    d = float(np.clip(deform, 0.0, 1.0))
    relief_scale = 1.15 * (1.0 - d) + 0.62 * d
    wrap_k = 0.42 * (1.0 - d) + 0.30 * d
    eye_dep = 0.055 * (1.0 - d) + 0.018 * d
    nose_tip_k = 0.56 * (1.0 - d) + 0.60 * d

    k_c = np.clip(k, 0.0, 1.35)
    chin_w = 0.40 + 0.14 * d
    u_lim = np.where(
        k_c < 0.70,
        chin_w + (1.0 - chin_w) * np.sqrt(np.clip(k_c / 0.70, 0.0, 1.0)),
        1.0 - 0.16 * np.clip((k_c - 0.70) / 0.65, 0.0, 1.0) ** 2,
    )
    inside = (k >= -0.04) & (k <= 1.28) & (abs_u <= u_lim)

    # 1. Base facial dome & cheek wrap
    y_wrap = wrap_k * (abs_u / np.maximum(u_lim, 0.35)) ** 2.0
    y_plane = (
        0.09 * np.clip(1.0 - k / 0.65, 0.0, 1.0) ** 1.25
        + 0.035 * np.clip((k - 1.12) / 0.25, 0.0, 1.0) ** 2
    )

    # 2a. Nasion dip between eyes (k~0.96)
    nasion_dip = (0.038 * relief_scale) * np.exp(-0.5 * ((k - 0.96) / 0.075) ** 2) * np.exp(-0.5 * (abs_u / 0.22) ** 2)

    # 2b. Slender, crisp straight nose bridge rising from nasion to nose_tip_k, clean drop underneath
    nose_rise = smoothstep(0.98, nose_tip_k + 0.01, k)
    nose_under = smoothstep(nose_tip_k - 0.075, nose_tip_k - 0.005, k)
    nose_z = (nose_rise ** 1.10) * nose_under
    # Narrow triangular bridge width (never bulbous!)
    nose_w = (0.088 + 0.016 * d) + 0.014 * np.exp(-((k - (nose_tip_k - 0.005)) / 0.055) ** 2)
    nose_x = np.exp(-0.5 * (abs_u / nose_w) ** 2)
    nose_amp = 0.165 * (1.0 - d) + 0.105 * d  # crisp anime/chibi nose prominence
    y_nose = -nose_amp * nose_z * nose_x

    # 2c. Philtrum recess below nose tip
    philtrum = (0.026 * relief_scale) * np.exp(-0.5 * ((k - (nose_tip_k - 0.12)) / 0.045) ** 2) * np.exp(-0.5 * (abs_u / 0.20) ** 2)

    # 2d. Lips & mentolabial crease & chin
    lip_x = np.exp(-0.5 * (abs_u / 0.25) ** 2)
    y_upper_lip = -(0.050 * relief_scale) * np.exp(-0.5 * ((k - 0.35) / 0.042) ** 2) * lip_x
    y_lip_seam = (0.020 * relief_scale) * np.exp(-0.5 * ((k - 0.285) / 0.025) ** 2) * np.exp(-0.5 * (abs_u / 0.23) ** 2)
    y_lower_lip = -(0.044 * relief_scale) * np.exp(-0.5 * ((k - 0.225) / 0.042) ** 2) * np.exp(-0.5 * (abs_u / 0.23) ** 2)
    y_crease = (0.032 * relief_scale) * np.exp(-0.5 * ((k - 0.135) / 0.042) ** 2) * np.exp(-0.5 * (abs_u / 0.22) ** 2)
    y_chin = -(0.044 * relief_scale) * np.exp(-0.5 * ((k - 0.04) / 0.055) ** 2) * np.exp(-0.5 * (abs_u / 0.25) ** 2)

    # 3. Subtle eye-socket recess & cheek mound
    y_eyes = eye_dep * np.exp(-0.5 * ((k - 1.00) / 0.11) ** 2) * np.exp(-0.5 * ((abs_u - 0.42) / 0.17) ** 2)
    cheek_mound = -(0.020 * (0.7 + 0.5 * d)) * np.exp(-0.5 * ((k - 0.68) / 0.16) ** 2) * np.exp(-0.5 * ((abs_u - 0.48) / 0.22) ** 2)

    y_rel = (
        y_plane + y_wrap + nasion_dip + y_nose + philtrum
        + y_upper_lip + y_lip_seam + y_lower_lip + y_crease + y_chin
        + y_eyes + cheek_mound
    )
    return y_rel, inside


def _cheek_basis(u: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Smooth low-order polynomial basis for the cheek dome (no high-frequency ripples)."""
    return np.column_stack([
        np.ones_like(u),
        u, k,
        u * u, u * k, k * k,
        (u * u) * k, u * (k * k), k ** 3,
    ])


def _midline_basis(k: np.ndarray) -> np.ndarray:
    """Smooth polynomial basis along the midline k in [0, 1.1] to measure current nose/E-line."""
    return np.column_stack([np.ones_like(k), k, k ** 2, k ** 3, k ** 4, k ** 5])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ply", required=True)
    ap.add_argument("--design-landmarks", required=True, help="eye_l, eye_r, chin marks")
    ap.add_argument("--prior", default=None, help="(Accepted for CLI compatibility; analytic mode is default)")
    ap.add_argument("--profile-style", choices=["auto", "anime", "doll", "realistic"], default="auto")
    ap.add_argument("--deform", type=float, default=None, help="Override stylization in [0.0..1.0]")
    ap.add_argument("--design-2d", default=None)
    ap.add_argument("--strength", type=float, default=0.80, help="Correction strength (0..1)")
    ap.add_argument("--anchor-x", type=float, default=0.45)
    ap.add_argument("--feather", type=float, default=0.22)
    ap.add_argument("--band", type=float, default=0.16)
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--off-face", type=float, default=0.6)
    ap.add_argument("--max-step", type=float, default=0.20)
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--hit-alpha", type=float, default=0.5)
    ap.add_argument("--min-opacity", type=float, default=0.25)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-ply")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()
    if not a.check_only and not a.out_ply:
        ap.error("--out-ply is required unless --check-only")

    d, _ = read_ply(a.ply)
    lm_full = json.loads(Path(a.design_landmarks).read_text(encoding="utf-8"))
    lm = lm_full["marks"]

    zmin = float(np.percentile(d["z"], 0.2))
    zmax = float(np.percentile(d["z"], 99.8))
    H = zmax - zmin
    xc = float(np.median(d["x"]))

    t_eye = 0.5 * (float(lm["eye_l"]["t"]) + float(lm["eye_r"]["t"]))
    t_chin = float(lm["chin"]["t"])
    S = max((t_eye - t_chin) * H, 1e-4)
    z_chin = zmin + t_chin * H
    z_eye = zmin + t_eye * H
    eye_x_lm = 0.5 * (float(lm["eye_l"]["x"]) + float(lm["eye_r"]["x"])) * H
    d_eye_m = max(abs(float(lm["eye_l"]["x"]) - float(lm["eye_r"]["x"])) * H, 0.02 * H)
    half_w = max(d_eye_m * 1.12, S * 0.68)

    style_to_deform = {"realistic": 0.0, "anime": 0.35, "doll": 0.72}
    if a.deform is not None:
        deform_val = float(np.clip(a.deform, 0.0, 1.0))
    elif a.profile_style in style_to_deform:
        deform_val = style_to_deform[a.profile_style]
    else:
        deform_val = infer_deform_from_head_ratio(t_chin)

    x_all = d["x"].astype(np.float64) - xc
    y_all = d["y"].astype(np.float64)
    z_all = d["z"].astype(np.float64)
    op_all = 1.0 / (1.0 + np.exp(-np.clip(d["opacity"].astype(np.float64), -20, 20)))

    # Phase 1: Adaptive front-face skin extraction (excludes dark bangs, hair, and deep interior)
    box = (
        (z_all >= z_chin - 0.12 * S)
        & (z_all <= z_eye + 0.38 * S)
        & (np.abs(x_all - eye_x_lm) <= half_w * 1.25)
    )
    idx = np.nonzero(box)[0]
    if len(idx) < 40:
        if not a.check_only:
            write_ply(a.out_ply, d)
        rep = {"changed": False, "reason": "insufficient splats in face box"}
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep))
        return 0

    rgb_b = np.clip(
        0.5 + SH_C0 * np.column_stack([d["f_dc_0"][idx], d["f_dc_1"][idx], d["f_dc_2"][idx]]).astype(np.float64),
        0.0, 1.0,
    )
    lum_b = 0.299 * rgb_b[:, 0] + 0.587 * rgb_b[:, 1] + 0.114 * rgb_b[:, 2]
    k_b = (z_all[idx] - z_chin) / S
    u_b_init = (x_all[idx] - eye_x_lm) / half_w

    m_seed = (op_all[idx] >= a.min_opacity) & (k_b >= 0.22) & (k_b <= 0.78) & (np.abs(u_b_init) <= 0.68)
    if int(m_seed.sum()) < 25:
        m_seed = op_all[idx] >= a.min_opacity
    y_seed_p20 = float(np.percentile(y_all[idx[m_seed]], 20.0))
    m_seed_front = m_seed & (y_all[idx] <= y_seed_p20 + 0.38 * S)
    if int(m_seed_front.sum()) >= 20:
        m_seed = m_seed_front
    l_lo, l_hi = np.percentile(lum_b[m_seed], [28.0, 94.0])
    m_seed_clean = m_seed & (lum_b >= l_lo) & (lum_b <= l_hi)
    skin_ref = np.median(rgb_b[m_seed_clean if int(m_seed_clean.sum()) >= 12 else m_seed], axis=0)
    dr = rgb_b - skin_ref[None, :]
    dl = np.abs(0.299 * dr[:, 0] + 0.587 * dr[:, 1] + 0.114 * dr[:, 2])
    dc = np.linalg.norm(dr - (0.299 * dr[:, 0] + 0.587 * dr[:, 1] + 0.114 * dr[:, 2])[:, None], axis=1)
    is_skin = (op_all[idx] >= a.min_opacity) & (dc < 0.16) & (dl < 0.30) & (y_all[idx] <= y_seed_p20 + 0.52 * S)

    # Refine face horizontal center eye_x from actual 3D front skin symmetry
    m_cx = is_skin & (k_b >= 0.25) & (k_b <= 0.78)
    eye_x = float(np.median(x_all[idx[m_cx]])) if int(m_cx.sum()) >= 30 else eye_x_lm
    u_b = (x_all[idx] - eye_x) / half_w

    # Keep only the frontmost skin shell per (u, k) bin so interior back-face splats don't bias the fit
    m_front_skin = is_skin & (k_b >= 0.02) & (k_b <= 1.12) & (np.abs(u_b) <= 0.88)
    if int(m_front_skin.sum()) < 40:
        if not a.check_only:
            write_ply(a.out_ply, d)
        rep = {"changed": False, "reason": "insufficient front skin splats"}
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep))
        return 0

    # Phase 2: Fit smooth analytic cheek dome y_cheek_base(u, k) EXCLUDING the narrow nose strip
    # so the existing nose shape does not bias the cheek reference surface.
    m_cheek = m_front_skin & ~((np.abs(u_b) < 0.18) & (k_b > 0.38) & (k_b < 0.92))
    if int(m_cheek.sum()) < 30:
        m_cheek = m_front_skin
    # Robust 2-pass IRLS fit to frontmost cheek surface
    A_ch = _cheek_basis(u_b[m_cheek], k_b[m_cheek])
    y_ch = y_all[idx[m_cheek]]
    coef_ch, *_ = np.linalg.lstsq(A_ch, y_ch, rcond=None)
    res_ch = y_ch - A_ch @ coef_ch
    # Keep front half of residual distribution so interior splats behind skin don't pull base backward
    w_rob = np.where(res_ch <= np.percentile(res_ch, 55.0), 1.0, 0.12)
    coef_ch, *_ = np.linalg.lstsq(A_ch * np.sqrt(w_rob)[:, None], y_ch * np.sqrt(w_rob), rcond=None)

    # Evaluate parametric target relief & align its cheek dome offset y0 to the actual cheek dome
    t_rel_b, inside_b = eval_parametric_face_relief(u_b, k_b, deform=deform_val)
    y_cheek_pred = _cheek_basis(u_b, k_b) @ coef_ch
    m_anchor = m_cheek & inside_b & (np.abs(u_b) >= 0.25) & (k_b >= 0.15) & (k_b <= 0.88)
    y0 = float(np.median(y_cheek_pred[m_anchor] - t_rel_b[m_anchor] * S)) if int(m_anchor.sum()) >= 15 else float(np.median(y_ch - t_rel_b[m_cheek] * S))
    y_target_b = y0 + t_rel_b * S

    # Measure current actual midline profile (k in [0.15, 0.92]) smoothly vs target midline profile
    m_mid = m_front_skin & (np.abs(u_b) <= 0.16) & (k_b >= 0.10) & (k_b <= 0.96)
    nose_tip_k = 0.56 * (1.0 - deform_val) + 0.60 * deform_val
    m_mid_nose = m_mid & (k_b >= nose_tip_k - 0.18) & (k_b <= nose_tip_k + 0.28)
    if int(m_mid.sum()) >= 18:
        k_m = k_b[m_mid]
        y_m = y_all[idx[m_mid]]
        # Take frontmost 45% in each small k-bin for clean front-surface midline measurement
        A_m = _midline_basis(k_m)
        coef_m, *_ = np.linalg.lstsq(A_m, y_m, rcond=None)
        res_m = y_m - A_m @ coef_m
        wm = np.where(res_m <= np.percentile(res_m, 45.0), 1.0, 0.10)
        coef_m, *_ = np.linalg.lstsq(A_m * np.sqrt(wm)[:, None], y_m * np.sqrt(wm), rcond=None)
        y_mid_cur_b = _midline_basis(np.clip(k_b, 0.0, 1.05)) @ coef_m
        # Smooth continuous current surface = cheek dome + current midline residual (tapered smoothly in u)
        w_mid_u = np.exp(-0.5 * (u_b / 0.18) ** 2) * smoothstep(0.05, 0.18, k_b) * (1.0 - smoothstep(0.88, 1.02, k_b))
        y_cur_smooth = y_cheek_pred + w_mid_u * (y_mid_cur_b - y_cheek_pred)
    else:
        y_cur_smooth = y_cheek_pred

    # Measure nose prominence BEFORE (negative = protruding forward from cheek dome)
    k_eval = np.array([0.95, 0.80, 0.68, nose_tip_k, 0.45, 0.30, 0.15, 0.04], dtype=np.float64)
    t_eval, _ = eval_parametric_face_relief(np.zeros_like(k_eval), k_eval, deform=deform_val)
    y_tgt_eval = y0 + t_eval * S
    y_ch_eval = _cheek_basis(np.zeros_like(k_eval), k_eval) @ coef_ch
    y_cur_eval = (_midline_basis(np.clip(k_eval, 0.0, 1.05)) @ coef_m) if int(m_mid.sum()) >= 18 else y_ch_eval
    nose_err_pct = round(100.0 * float(np.mean(np.abs(y_cur_eval[1:5] - y_tgt_eval[1:5]))) / S, 2)
    nose_prom_before_pct = round(100.0 * float(y_ch_eval[3] - y_cur_eval[3]) / S, 2)
    nose_prom_target_pct = round(100.0 * float(y_ch_eval[3] - y_tgt_eval[3]) / S, 2)

    # Phase 3: Compute C-infinity analytic displacement dy(u, k) directly at each splat's exact (x, z)
    # Focus strongly on the midline anatomical E-line (nose bridge/tip, lips, chin) and gently on
    # cheek wrap so cheeks stay glass-smooth while the nose ridge stands out crisply!
    k_c = np.clip(k_b, 0.0, 1.35)
    chin_w = 0.40 + 0.14 * deform_val
    u_lim = np.where(
        k_c < 0.70,
        chin_w + (1.0 - chin_w) * np.sqrt(np.clip(k_c / 0.70, 0.0, 1.0)),
        1.0 - 0.16 * np.clip((k_c - 0.70) / 0.65, 0.0, 1.0) ** 2,
    )
    w_k = smoothstep(-0.02, 0.10, k_b) * (1.0 - smoothstep(0.92, 1.12, k_b))
    w_u = 1.0 - smoothstep(0.68 * u_lim, 0.98 * u_lim, np.abs(u_b))
    w_spatial = w_k * w_u

    # Continuous analytic shift: full strength along midline nose/E-line, gentle (35%) on outer cheeks
    w_mid_boost = 0.35 + 0.65 * np.exp(-0.5 * (u_b / 0.24) ** 2)
    raw_dy = a.strength * w_mid_boost * (y_target_b - y_cur_smooth)
    max_move = 0.22 * S
    dy_surf = np.clip(raw_dy, -max_move, max_move) * w_spatial

    # Fold-free depth fade behind the front surface (and zero movement on foreground bangs well in front)
    beh = y_all[idx] - y_cur_smooth
    fade_b = np.maximum(a.band * S, 2.6 * np.abs(dy_surf) + 0.10 * S)
    w_depth = (1.0 - smoothstep(0.0, fade_b, beh)) * smoothstep(-0.35 * S, -0.06 * S, beh)
    # Protect dark foreground bangs/eyebrows from being warped by face depth
    w_skin_protect = np.where(is_skin, 1.0, 0.25 * smoothstep(0.0, 0.08 * S, beh))
    dy_final = dy_surf * w_depth * w_skin_protect

    # Generic parametric face-depth template is opt-in (--force) only, so healthy IDOL/doll/beast
    # faces are never crushed or inverted by a one-size-fits-all template.
    skip_warp = not a.force
    out = d.copy()
    if (not a.check_only) and (not skip_warp):
        out["y"][idx] = (y_all[idx] + dy_final).astype(d["y"].dtype)
        write_ply(a.out_ply, out)
    elif (not a.check_only) and a.out_ply:
        write_ply(a.out_ply, d)

    moved = np.abs(dy_final) > 1e-6 if (not a.check_only and not skip_warp) else np.zeros_like(dy_final, dtype=bool)
    prof = [
        {
            "k": round(float(kv), 2),
            "target_pct": round(100.0 * float(y_tgt_eval[i] - y0) / S, 1),
            "before_pct": round(100.0 * float(y_cur_eval[i] - y0) / S, 1),
        }
        for i, kv in enumerate(k_eval)
    ]
    rep = {
        "mode": "analytic_continuous",
        "ply": a.ply,
        "out_ply": a.out_ply,
        "profile_style": a.profile_style,
        "deform": round(deform_val, 3),
        "strength": a.strength,
        "span_units": round(S, 5),
        "changed": bool((not a.check_only) and (not skip_warp)),
        "nose_err_pct": nose_err_pct,
        "nose_prom_before_pct": nose_prom_before_pct,
        "nose_prom_target_pct": nose_prom_target_pct,
        "moved_splats": int(moved.sum()),
        "max_move_pct_span": round(100.0 * float(np.max(np.abs(dy_final))) / S, 1) if moved.any() else 0.0,
        "centre_profile": prof,
    }
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("mode", "changed", "nose_err_pct", "nose_prom_before_pct", "nose_prom_target_pct", "moved_splats", "max_move_pct_span")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
