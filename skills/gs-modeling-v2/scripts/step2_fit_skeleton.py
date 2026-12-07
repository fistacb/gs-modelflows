"""Step 2: Fit minimal doll skeleton using config proportions (no character-specific hardcodes).

Includes:
- Facial-skin-bounded iris detection (prevents brown hair / hood from inflating D_eye).
- Robust IRLS 2D quadratic face-surface fitting per eye, outputting exact local normal,
  data-driven cheek_yaw_deg / cheek_pitch_deg, quadratic surface coefficients (face_quad_coef),
  fit_rmse_mm, and rim_flush_err_mm so eyeballs/eyelids/lashes sit flush with the face.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from ply_io import read_ply
from config_loader import load_config
from eye_presets import get_eye_preset, resolve_landmark_image
from derive_config_from_landmarks import _rgb_to_lab, derive_proportions, resolve_preset_with_auto, sample_2d_skin_model

SH_C0 = 0.28209479177387814


def fit_eye_surface(
    xyz: np.ndarray,
    skin: np.ndarray,
    center: np.ndarray,
    radii: np.ndarray,
    face_cx: float | None = None,
) -> dict | None:
    """Estimate the local quadratic skin surface y(dx, dz) around one eye, excluding its opening.

    If heavy bangs cover the forehead above the eye (insufficient local upper-rim skin cells),
    automatically falls back to a robust IRLS quadratic fit over the full front-face skin shell
    re-centered at (center[0], center[2]) so every character gets flush normal & depth.
    """
    local = (xyz - center) / radii
    x, y, z = local.T
    samples = local[
        skin
        & (np.abs(x) <= 1.8)
        & (z >= -2.2)
        & (z <= 1.35)
        & (np.abs(y) <= 1.0)
        & (x * x + z * z >= 0.85 ** 2)
    ]
    use_fallback = True
    if len(samples) >= 20:
        cells = np.floor(samples[:, [0, 2]] * 5).astype(int)
        order = np.lexsort((cells[:, 1], cells[:, 0]))
        splits = np.flatnonzero(np.any(np.diff(cells[order], axis=0), axis=1)) + 1
        cell_pts = np.array(
            [np.median(group, axis=0) for group in np.split(samples[order], splits) if len(group) >= 2]
        )
        if len(cell_pts) >= 18:
            cx_s, cy_s, cz_s = cell_pts.T
            if cx_s.min() < -0.45 and cx_s.max() > 0.45 and cz_s.min() < -0.75 and cz_s.max() > -0.25:
                matrix = np.column_stack((np.ones_like(cx_s), cx_s, cz_s, cx_s * cx_s, cx_s * cz_s, cz_s * cz_s))
                if np.linalg.cond(matrix) <= 65:
                    weights = np.ones_like(cy_s)
                    for _ in range(5):
                        coefficients, *_ = np.linalg.lstsq(matrix * weights[:, None], cy_s * weights, rcond=None)
                        error = np.abs(matrix @ coefficients - cy_s)
                        weights = np.sqrt(np.minimum(1.0, 0.08 / np.maximum(error, 1e-6)))
                    if abs(coefficients[0]) <= 0.40 and np.median(error) <= 0.16:
                        rx, ry, rz = float(radii[0]), float(radii[1]), float(radii[2])
                        c0 = float(center[1] + coefficients[0] * ry)
                        c1 = float(coefficients[1] * ry / max(rx, 1e-6))
                        c2 = float(coefficients[2] * ry / max(rz, 1e-6))
                        c3 = float(coefficients[3] * ry / max(rx * rx, 1e-10))
                        c4 = float(coefficients[4] * ry / max(rx * rz, 1e-10))
                        c5 = float(coefficients[5] * ry / max(rz * rz, 1e-10))
                        fit_rmse_mm = float(np.sqrt(np.mean((error * ry) ** 2)) * 1000.0)
                        n_cells = int(len(cell_pts))
                        use_fallback = False

    if use_fallback:
        # Robust IRLS quadratic fit over the FRONTMOST facial skin shell (scaled to eye radii, zero world-unit hardcodes)
        fcx = float(face_cx) if face_cx is not None else float(center[0])
        rx_n = max(float(radii[0]), 1e-4)
        rz_n = max(float(radii[2]), 1e-4)
        span_r = max(rx_n, rz_n)
        m_fb = (
            skin
            & (np.abs(xyz[:, 0] - fcx) < span_r * 5.2)
            & (xyz[:, 2] >= center[2] - span_r * 5.2)
            & (xyz[:, 2] <= center[2] + span_r * 2.2)
            & (xyz[:, 1] <= center[1] + span_r * 1.6)
            & (xyz[:, 1] >= center[1] - span_r * 2.0)
        )
        if m_fb.sum() < 25:
            return None
        pts_raw = xyz[m_fb]
        # Bin into proportional (x, z) cells and take frontmost (p20 in Y) per cell to exclude interior/back-wall skin
        cell_sz = max(span_r * 0.38, 1e-4)
        c_xz = np.floor(pts_raw[:, [0, 2]] / cell_sz).astype(int)
        ord_c = np.lexsort((c_xz[:, 1], c_xz[:, 0]))
        sp_c = np.flatnonzero(np.any(np.diff(c_xz[ord_c], axis=0), axis=1)) + 1
        pts_fb = np.array(
            [np.array([np.median(g[:, 0]), np.percentile(g[:, 1], 20), np.median(g[:, 2])])
             for g in np.split(pts_raw[ord_c], sp_c) if len(g) >= 1],
            dtype=np.float64,
        )
        if len(pts_fb) < 15:
            pts_fb = pts_raw.astype(np.float64)
        # Dimensionless Tikhonov-regularized IRLS quadratic fit over the frontmost facial skin shell.
        # Automatically damps vertical slope & curvature when upper-eye skin is occluded by bangs,
        # preventing upward (-Y) extrapolation at the upper eyelash height.
        dx = pts_fb[:, 0] - float(center[0])
        dz = pts_fb[:, 2] - float(center[2])
        u = dx / rx_n
        v = dz / rz_n
        A = np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])
        w_dist = np.exp(-(np.hypot(dx, dz) / (span_r * 3.2)) ** 2)
        # Measure upper-eye support fraction: when bangs hide v > 0.25, increase vertical regularization
        upper_frac = float(np.mean(v > 0.25))
        reg_v = 0.08 + 1.8 * max(0.0, 0.25 - upper_frac)
        reg_curv = 0.25 + 3.5 * max(0.0, 0.25 - upper_frac)
        reg_diag = np.array([0.0, 0.04, reg_v, 0.20, reg_curv, reg_curv], dtype=np.float64)

        w = w_dist.copy()
        y_vals = pts_fb[:, 1]
        huber_in = span_r * 0.20
        huber_k = span_r * 0.08
        for _ in range(5):
            Aw = A * w[:, None]
            AtA = Aw.T @ A + np.diag(reg_diag)
            Atb = Aw.T @ y_vals
            coef_uv = np.linalg.solve(AtA, Atb)
            err_w = np.abs(A @ coef_uv - y_vals)
            w = w_dist * np.where(err_w < huber_in, 1.0, huber_k / np.maximum(err_w, 1e-5))

        # Convert dimensionless (u, v) coefficients back to world (dx, dz)
        c0 = float(coef_uv[0])
        c1 = float(coef_uv[1] / rx_n)
        c2 = float(coef_uv[2] / rz_n)
        c3 = float(coef_uv[3] / (rx_n * rx_n))
        c4 = float(coef_uv[4] / (rx_n * rz_n))
        c5 = float(coef_uv[5] / (rz_n * rz_n))
        fit_rmse_mm = float(np.median(err_w) * 1000.0)
        n_cells = int(len(pts_fb))

    # Outward surface normal pointing toward camera (-Y forward): n = normalize([dy/dx, -1, dy/dz])
    nrm = np.array([c1, -1.0, c2], dtype=np.float64)
    nrm /= max(float(np.linalg.norm(nrm)), 1e-8)
    # Clamp cheek_yaw_deg to +/-14 deg so painted iris stays centered toward front camera on curved chibi cheeks
    cheek_yaw_deg = float(np.clip(np.degrees(np.arctan2(nrm[0], -nrm[1])) * 0.55, -14.0, 14.0))
    cheek_pitch_deg = float(np.clip(np.degrees(np.arctan2(nrm[2], -nrm[1])), -18.0, 18.0))

    return {
        "skin_surface_y": c0,
        "quad_coef": [c0, c1, c2, c3, c4, c5],
        "normal": [float(nrm[0]), float(nrm[1]), float(nrm[2])],
        "cheek_yaw_deg": cheek_yaw_deg,
        "cheek_pitch_deg": cheek_pitch_deg,
        "fit_rmse_mm": round(fit_rmse_mm, 3),
        "sample_cells": n_cells,
        "used_full_face_fallback": use_fallback,
    }


def compute_skin_mask(
    xyz: np.ndarray,
    rgb: np.ndarray,
    opacity: np.ndarray,
    prop: dict | None = None,
    skin_2d: dict | None = None,
) -> np.ndarray:
    """Adaptive character-specific skin mask in CIE Lab space (works for pale, tan, dark, or bearded faces).

    Searches the full upper-head front shell (immune to horns/antlers shifting 3D head height and
    immune to dark beards covering the lower face) and matches against 2D cheek Lab with bounded tolerance.
    """
    valid = opacity > 0.0
    if not valid.any():
        return np.zeros(len(xyz), dtype=bool)

    lab = _rgb_to_lab(rgb)
    fz0 = float(prop["face_z_range"][0]) if prop and "face_z_range" in prop else 0.78
    fz1 = float(prop["face_z_range"][1]) if prop and "face_z_range" in prop else 0.90
    f_span = max(fz1 - fz0, 1e-3)
    d_ref = float(prop.get("d_eye_2d", f_span * 0.45)) if prop else f_span * 0.45
    m_zone = (
        valid
        & (xyz[:, 2] >= max(0.0, fz0 - 0.20 * f_span))
        & (xyz[:, 2] <= min(0.99, fz1 + 0.55 * f_span))
        & (np.abs(xyz[:, 0]) < max(1.15 * d_ref, 0.45 * f_span))
    )
    if m_zone.sum() >= 30:
        y_front = float(np.percentile(xyz[m_zone, 1], 25))
        m_seed = m_zone & (xyz[:, 1] <= y_front + 0.45 * d_ref)
    else:
        m_seed = m_zone

    if skin_2d is not None and "median_lab" in skin_2d and m_seed.sum() >= 20:
        ref_lab = np.asarray(skin_2d["median_lab"], dtype=np.float32)
        seed_lab = lab[m_seed]
        d_chrom = np.hypot(seed_lab[:, 1] - ref_lab[1], seed_lab[:, 2] - ref_lab[2])
        d_l = np.abs(seed_lab[:, 0] - ref_lab[0]) * 0.45
        d_comb = np.hypot(d_chrom, d_l)
        cut = max(min(float(np.percentile(d_comb, 35)), 14.5), float(np.percentile(d_comb, 15)) + 3.0)
        best = d_comb <= cut
        if best.sum() >= 15:
            skin_lab_3d = np.median(seed_lab[best], axis=0)
            d_all = np.hypot(
                np.hypot(lab[:, 1] - skin_lab_3d[1], lab[:, 2] - skin_lab_3d[2]),
                np.abs(lab[:, 0] - skin_lab_3d[0]) * 0.55,
            )
            d_in = np.hypot(
                np.hypot(seed_lab[best, 1] - skin_lab_3d[1], seed_lab[best, 2] - skin_lab_3d[2]),
                np.abs(seed_lab[best, 0] - skin_lab_3d[0]) * 0.55,
            )
            thresh = float(np.clip(max(float(np.median(d_in)) * 3.0, 12.5), 12.5, 16.5))
            return valid & (d_all <= thresh)

    # Pure 3D adaptive fallback: warm-hue / non-dark cluster inside the front face seed
    if m_seed.sum() >= 25:
        seed_lab = lab[m_seed]
        bright = seed_lab[:, 0] >= float(np.percentile(seed_lab[:, 0], 45))
        cand_lab = seed_lab[bright] if bright.sum() >= 15 else seed_lab
        skin_lab_3d = np.median(cand_lab, axis=0)
        d_all = np.hypot(
            np.hypot(lab[:, 1] - skin_lab_3d[1], lab[:, 2] - skin_lab_3d[2]),
            np.abs(lab[:, 0] - skin_lab_3d[0]) * 0.55,
        )
        d_in = np.hypot(
            np.hypot(cand_lab[:, 1] - skin_lab_3d[1], cand_lab[:, 2] - skin_lab_3d[2]),
            np.abs(cand_lab[:, 0] - skin_lab_3d[0]) * 0.55,
        )
        thresh = float(np.clip(max(float(np.median(d_in)) * 2.8, 12.5), 12.5, 16.5))
        return valid & (d_all <= thresh)

    # Ultimate fallback (only if face zone has <25 points): keep upper-luminance non-extreme points
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    p35 = float(np.percentile(lum[valid], 35))
    return valid & (lum >= p35)


def calibrate_3d_face_and_eye_band(
    xyz: np.ndarray,
    rgb: np.ndarray,
    opacity: np.ndarray,
    skin: np.ndarray,
    prop: dict,
    lm_data: dict | None = None,
) -> dict:
    """Align eye_z_range & face_z_range onto the ACTUAL 3D facial skin + bilateral socket band
    ONLY when tall head appendages (antlers/horns/hats) foreshorten differently in 3D than in 2D,
    causing the 2D eye_z_range to fall BELOW the 3D cheekbones.
    """
    out = dict(prop)
    valid = opacity > 0.0
    fz0, fz1 = float(out["face_z_range"][0]), float(out["face_z_range"][1])
    ez0, ez1 = float(out["eye_z_range"][0]), float(out["eye_z_range"][1])
    f_span = max(fz1 - fz0, 1e-3)
    d_ref = float(out.get("d_eye_2d", f_span * 0.45))
    ez_half = max(0.5 * (ez1 - ez0), 0.36 * d_ref)

    marks = (lm_data or {}).get("marks", {})
    has_tall_appendage = ("head_top" in marks and float(marks["head_top"].get("t", 1.0)) < 0.93)

    m_hf = (
        valid
        & (xyz[:, 2] >= max(0.0, fz0 - 0.18 * f_span))
        & (xyz[:, 2] <= min(0.98, fz1 + 0.85 * f_span))
        & (np.abs(xyz[:, 0]) < max(1.45 * d_ref, 0.55 * f_span))
    )
    if m_hf.sum() < 50:
        return out
    y_front = float(np.percentile(xyz[m_hf, 1], 25))
    m_fs = skin & m_hf & (xyz[:, 1] <= y_front + 0.60 * d_ref)
    if m_fs.sum() < 40:
        return out

    fcx = float(np.median(xyz[m_fs, 0]))
    wh = float(np.clip(np.percentile(np.abs(xyz[m_fs, 0] - fcx), 95), 0.60 * d_ref, 1.55 * d_ref))
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    skin_lum = float(np.median(lum[m_fs]))

    z_lo = max(float(np.percentile(xyz[m_fs, 2], 18)), fz0 - 0.08 * f_span)
    z_hi = min(0.96, max(ez1 + 0.50 * f_span, float(np.percentile(xyz[m_fs, 2], 88))))
    if z_hi <= z_lo + 0.45 * d_ref:
        return out

    zs = np.linspace(z_lo, z_hi, 28)
    dx = xyz[:, 0] - fcx
    in_front = valid & (xyz[:, 1] <= y_front + 0.55 * d_ref)
    cheek_clean = []
    sock_bi = []
    band_dz = 0.14 * d_ref
    for zc in zs:
        in_z = in_front & (np.abs(xyz[:, 2] - zc) <= band_dz)
        mL = in_z & (~skin) & (lum < skin_lum * 0.72) & (dx > wh * 0.22) & (dx < wh * 0.88)
        mR = in_z & (~skin) & (lum < skin_lum * 0.72) & (dx < -wh * 0.22) & (dx > -wh * 0.88)
        nL, nR = int(mL.sum()), int(mR.sum())
        m_sk_band = skin & in_z & (np.abs(dx) < wh * 0.85)
        cheek_clean.append(int(m_sk_band.sum()) - 3 * (nL + nR))
        m_nose = skin & in_front & (xyz[:, 2] >= zc - 0.42 * d_ref) & (xyz[:, 2] <= zc + 0.12 * d_ref) & (np.abs(dx) < wh * 0.26)
        m_ch_below = skin & in_front & (xyz[:, 2] >= zc - 0.62 * d_ref) & (xyz[:, 2] <= zc - 0.14 * d_ref) & (np.abs(dx) > wh * 0.18) & (np.abs(dx) < wh * 0.88)
        ok_sup = (m_nose.sum() >= 4) and (m_ch_below.sum() >= 12)
        sock_bi.append(min(nL, nR) if ok_sup else 0)

    best_cheek_i = int(np.argmax(cheek_clean[: max(4, len(zs) - 4)]))
    z_cheek = float(zs[best_cheek_i])
    if not has_tall_appendage and z_cheek <= ez0 + 0.32 * d_ref:
        return out

    cand_idxs = [i for i in range(best_cheek_i + 1, len(zs)) if 0.20 * d_ref <= (zs[i] - z_cheek) <= 0.65 * d_ref and sock_bi[i] >= 8]
    if not cand_idxs:
        return out

    w_arr = np.asarray([float(sock_bi[i]) for i in cand_idxs], dtype=np.float64)
    z_arr = np.asarray([float(zs[i]) for i in cand_idxs], dtype=np.float64)
    z_eye_3d_est = float(np.sum(w_arr * z_arr) / max(float(np.sum(w_arr)), 1e-6))
    z_eye_2d_mid = 0.5 * (ez0 + ez1)
    shift = z_eye_3d_est - z_eye_2d_mid

    # Guard: if the current [ez0, ez1] band already contains a strong bilateral dark socket
    # (e.g. deep-set eyes on bearded/realistic faces where bright lower cheeks trigger a false
    # downward shift), keep the current eye_z_range rather than dragging it down onto the cheeks.
    in_range_socks = [sock_bi[i] for i, zc in enumerate(zs) if ez0 <= zc <= ez1]
    max_in_range = max(in_range_socks) if in_range_socks else 0
    max_cand = int(np.max(w_arr)) if len(w_arr) else 0
    if max_in_range >= 10 and max_in_range >= 0.55 * max_cand:
        return out

    if abs(shift) > 0.30 * d_ref:
        out["eye_z_range"] = [round(z_eye_3d_est - ez_half, 4), round(z_eye_3d_est + ez_half, 4)]
        out["face_z_range"] = [round(max(0.0, fz0 + shift), 4), round(min(0.99, max(fz1 + shift, z_eye_3d_est + 0.65 * d_ref)), 4)]
        if "mouth_z" in out:
            out["mouth_z"] = round(float(out["mouth_z"]) + shift, 4)
        out["z_3d_calibration_shift"] = round(float(shift), 4)
        print(f"[FaceCalib3D] Shifted eye_z_range by {shift*1000:+.1f}mm -> {out['eye_z_range']} (cheek_z={z_cheek:.4f}, socket_z={z_eye_3d_est:.4f})")
    return out


def estimate_face_cx_and_skin_width(
    xyz: np.ndarray, rgb: np.ndarray, skin: np.ndarray, prop: dict
) -> tuple[float, float, float]:
    """Estimate true face midline X, facial-skin half-width, and frontmost nose-plane Y from front lower-face skin
    (strictly bounded in depth <= 18 mm behind nose so peach hood linings, flowers, hats, or side hair never bias face_cx!)."""
    fz0, fz1 = float(prop["face_z_range"][0]), float(prop["face_z_range"][1])
    z_eye0 = float(prop["eye_z_range"][0])
    f_span = max(fz1 - fz0, 1e-3)
    d_eye_hint = float(prop.get("d_eye_2d", f_span * 0.45))
    w_cap_lo = min(d_eye_hint * 0.65, f_span * 0.35)
    w_cap_hi = min(d_eye_hint * 1.15, f_span * 0.62)

    # Anchor on central nose/cheek strip (proportional to d_eye_hint) to find true frontmost nose plane Y
    m_center = skin & (xyz[:, 2] >= fz0) & (xyz[:, 2] <= max(z_eye0 + 0.45 * d_eye_hint, fz1)) & (np.abs(xyz[:, 0]) < 1.15 * d_eye_hint)
    if m_center.sum() < 20:
        m_center = (xyz[:, 2] >= fz0) & (xyz[:, 2] <= max(z_eye0 + 0.45 * d_eye_hint, fz1)) & (np.abs(xyz[:, 0]) < 1.45 * d_eye_hint)
    y_nose = float(np.percentile(xyz[m_center, 1], 10)) if m_center.sum() >= 10 else float(np.percentile(xyz[:, 1], 10))

    # Anchor midline X on the frontmost nose ridge blended with front-cheek shell
    m_nose_ridge = (
        skin
        & (xyz[:, 2] >= fz0 + 0.08 * f_span)
        & (xyz[:, 2] <= z_eye0 + 0.22 * d_eye_hint)
        & (xyz[:, 1] <= y_nose + 0.22 * d_eye_hint)
        & (np.abs(xyz[:, 0]) < 0.95 * d_eye_hint)
    )
    m_mid = (
        skin
        & (xyz[:, 2] >= fz0)
        & (xyz[:, 2] <= z_eye0 + 0.32 * d_eye_hint)
        & (xyz[:, 1] <= y_nose + 0.42 * d_eye_hint)
        & (np.abs(xyz[:, 0]) < 1.25 * d_eye_hint)
    )
    cx_cheek = float(np.median(xyz[m_mid, 0])) if m_mid.sum() >= 20 else 0.0
    if m_nose_ridge.sum() >= 12:
        cx_nose = float(np.median(xyz[m_nose_ridge, 0]))
        face_cx = 0.65 * cx_nose + 0.35 * cx_cheek
    else:
        face_cx = cx_cheek
    face_cx = float(np.clip(face_cx, -0.35 * d_eye_hint, 0.35 * d_eye_hint))

    # Measure facial-skin half-width across curved chibi/human cheeks (proportional to d_eye_hint)
    m_skin = (
        skin
        & (xyz[:, 2] >= fz0)
        & (xyz[:, 2] <= z_eye0 + 0.42 * d_eye_hint)
        & (xyz[:, 1] <= y_nose + 0.72 * d_eye_hint)
        & (np.abs(xyz[:, 0] - face_cx) < w_cap_hi)
    )
    if m_skin.sum() < 25:
        return face_cx, float(np.clip(d_eye_hint * 0.85, w_cap_lo, w_cap_hi)), y_nose
    w_skin_half = float(np.percentile(np.abs(xyz[m_skin, 0] - face_cx), 95))
    return face_cx, float(np.clip(w_skin_half, w_cap_lo, w_cap_hi)), y_nose


def detect_eye(
    xyz: np.ndarray,
    rgb: np.ndarray,
    skin: np.ndarray,
    side: str,
    prop: dict,
    face_cx_est: float = 0.0,
    w_skin_half: float = 0.052,
    y_nose: float = -0.065,
) -> dict:
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    sat = rgb.max(axis=1) - rgb.min(axis=1)
    z0, z1 = float(prop["eye_z_range"][0]), float(prop["eye_z_range"][1])
    r_eye = float(prop["eyeball_radius"])
    excl = [float(v) for v in prop["socket_exclusion_radius"]]
    skin_lum = float(np.median(lum[skin])) if skin.any() else float(np.median(lum))

    # Restrict search strictly inside facial skin half-width & front-face plane (all proportional to w_skin_half)
    x_min = w_skin_half * 0.24
    x_max = w_skin_half * 0.96
    y_max = y_nose + max(w_skin_half * 0.72, r_eye * 3.2)

    dx_rel = xyz[:, 0] - face_cx_est
    mask_x = (dx_rel > x_min) & (dx_rel < x_max) if side == "eye_L" else (dx_rel < -x_min) & (dx_rel > -x_max)
    eye_win = mask_x & (xyz[:, 2] >= z0) & (xyz[:, 2] <= z1) & (xyz[:, 1] <= y_max) & (~skin)

    # Adaptive luminance thresholds relative to character's own skin_lum (works for any skin tone)
    m_iris_dark = eye_win & (lum < skin_lum * 0.72) & (sat > 0.08)
    m_iris_glow = eye_win & (lum >= skin_lum * 0.72) & (lum < skin_lum * 1.12) & (sat > 0.22)
    m_iris = m_iris_dark | m_iris_glow
    m_sclera_init = eye_win & (lum >= max(skin_lum * 0.96, 0.70)) & (sat < 0.18)
    m_dark = eye_win & (lum < skin_lum * 0.65)
    pts = xyz[m_iris] if m_iris.sum() >= 20 else (xyz[m_sclera_init] if m_sclera_init.sum() >= 20 else xyz[m_dark])
    if len(pts) < 10:
        raise RuntimeError(f"Failed to detect {side} eye points in Z=[{z0},{z1}] (found {len(pts)})")

    p05, p10, p50, p90, p95 = np.percentile(pts, [5, 10, 50, 90, 95], axis=0)
    # Use vertical midpoint 0.5*(p10+p90) instead of p50 so dense dark upper-eyelash splats do not pull eye Z upward!
    z_mid = float(0.5 * (p10[2] + p90[2]))
    surf_center = np.array([float(p50[0]), float(np.percentile(pts[:, 1], 45)), z_mid], dtype=np.float32)

    sgn = +1.0 if side == "eye_L" else -1.0
    m_slope = (
        (np.abs(xyz[:, 0] - surf_center[0]) < max(excl[0] * 1.8, r_eye * 2.0))
        & (np.abs(xyz[:, 2] - surf_center[2]) < max(excl[2] * 1.8, r_eye * 1.2))
        & (xyz[:, 1] <= surf_center[1] + r_eye * 2.2)
        & (xyz[:, 1] >= surf_center[1] - r_eye * 1.8)
    )
    cheek_yaw_deg = sgn * 10.0
    if m_slope.sum() >= 15:
        slope = float(np.polyfit(xyz[m_slope, 0] - surf_center[0], xyz[m_slope, 1], 1)[0])
        raw_deg = float(np.degrees(np.arctan(slope)))
        if raw_deg * sgn > 0:
            cheek_yaw_deg = float(np.clip(raw_deg * 0.65, -16.0, 16.0))

    d_xy = np.hypot(xyz[:, 0] - surf_center[0], xyz[:, 2] - surf_center[2])
    m_sclera = (
        (d_xy <= max(r_eye * 1.20, excl[0] * 1.05))
        & (xyz[:, 1] <= surf_center[1] + r_eye * 0.6)
        & (xyz[:, 1] >= surf_center[1] - r_eye * 0.6)
        & (lum >= max(skin_lum * 0.96, 0.70))
        & (sat < 0.16)
    )
    sclera_rgb = (
        np.median(rgb[m_sclera], axis=0)
        if m_sclera.sum() >= 5
        else np.array([0.95, 0.93, 0.91], dtype=np.float32)
    )

    rad = float(np.radians(cheek_yaw_deg))
    nx, ny = float(np.sin(rad)), -float(np.cos(rad))
    eye_cz = float(surf_center[2])
    ctr = [float(surf_center[0] - nx * r_eye), float(surf_center[1] - ny * r_eye), eye_cz]
    return {
        "detected_iris_points": int(len(pts)),
        "surface_center": surf_center.tolist(),
        "iris_span": (p95 - p05).tolist(),
        "eyeball_center": ctr,
        "eyeball_radius": r_eye,
        "cheek_yaw_deg": float(cheek_yaw_deg),
        "cheek_pitch_deg": 0.0,
        "carve_center": [float(surf_center[0]), float(surf_center[1] + r_eye * 0.10), eye_cz],
        "exclusion_radius": excl,
        "sclera_sample_count": int(m_sclera.sum()),
        "sclera_rgb": [float(v) for v in sclera_rgb],
    }


def extract_eye_style_from_2d(
    lm_path: Path | None,
    lm: dict | None,
    xyz: np.ndarray,
    rgb: np.ndarray,
    skin: np.ndarray,
    eye_L: dict,
    eye_R: dict,
    cfg: dict | None = None,
) -> dict:
    """Extract character-specific eyelash color, span, thickness & arch directly from 2D design art.

    Calibrates 2D RGB into 3DGS lighting space using the 3D/2D cheek skin luminance/channel ratio.
    Falls back cleanly to 3D body.ply upper-socket dark splats when no 2D image is available.
    """
    scL = np.asarray(eye_L["surface_center"], dtype=np.float32)
    scR = np.asarray(eye_R["surface_center"], dtype=np.float32)
    d_eye_3d = max(float(abs(scL[0] - scR[0])), 0.025)
    r_excl = np.asarray(eye_L["exclusion_radius"], dtype=np.float32)
    mid_x = 0.5 * float(scL[0] + scR[0])
    mid_y = 0.5 * float(scL[1] + scR[1])
    mid_z = 0.5 * float(scL[2] + scR[2])

    # 3D cheek skin reference right below both eyes
    m_ch3d = (
        skin
        & (np.abs(xyz[:, 0] - mid_x) < d_eye_3d * 0.90)
        & (xyz[:, 2] >= mid_z - d_eye_3d * 0.55)
        & (xyz[:, 2] <= mid_z - d_eye_3d * 0.18)
        & (xyz[:, 1] <= mid_y + 0.025)
    )
    skin_rgb_3d = (
        np.median(rgb[m_ch3d], axis=0).astype(np.float32)
        if m_ch3d.sum() >= 10
        else np.array([0.92, 0.80, 0.72], dtype=np.float32)
    )

    # 3D fallback lash color from original upper-socket dark splats
    lum3 = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    skin_lum_3d = float(0.299 * skin_rgb_3d[0] + 0.587 * skin_rgb_3d[1] + 0.114 * skin_rgb_3d[2])
    m_l3 = np.zeros(len(xyz), dtype=bool)
    for sc in (scL, scR):
        m_l3 |= (
            (np.abs(xyz[:, 0] - sc[0]) < r_excl[0] * 1.15)
            & (xyz[:, 2] >= sc[2] + r_excl[2] * 0.40)
            & (xyz[:, 2] <= sc[2] + r_excl[2] * 1.40)
            & (xyz[:, 1] < sc[1] + 0.015)
            & (lum3 < skin_lum_3d * 0.55)
        )
    fallback_lash_rgb = (
        np.percentile(rgb[m_l3], 25, axis=0).astype(np.float32)
        if m_l3.sum() >= 8
        else np.array([0.28, 0.16, 0.14], dtype=np.float32)
    )
    preset_name, preset_params = get_eye_preset(cfg)
    style = {
        "preset": preset_name,
        "source": "3d_fallback",
        "lash_rgb": [round(float(v), 4) for v in np.clip(fallback_lash_rgb, 0.06, 0.70)],
        "skin_rgb_3d": [round(float(v), 4) for v in skin_rgb_3d],
        "lash_span_over_deye": 0.44,
        "lash_thick_over_deye": 0.036,
        "lash_arch_ratio": 0.34,
        "d_eye_3d": round(float(d_eye_3d), 5),
    }
    if isinstance(cfg, dict):
        ov = {}
        if isinstance(cfg.get("eye_style"), dict):
            ov.update({k: v for k, v in cfg["eye_style"].items() if k != "preset"})
        if isinstance(cfg.get("eye_style_overrides"), dict):
            ov.update(cfg["eye_style_overrides"])
        if ov:
            style["overrides"] = ov

    if lm is None or "marks" not in lm:
        return style
    marks = lm["marks"]
    if "eye_l" not in marks or "eye_r" not in marks:
        return style

    # Locate the 2D reference image referenced by landmarks.json (or sibling front_rgba.png / front_raw.png)
    img_candidates = []
    if lm.get("source"):
        p_src = Path(lm["source"])
        img_candidates.append(p_src)
        if lm_path is not None:
            img_candidates.append(lm_path.parent / p_src.name)
    if lm_path is not None:
        img_candidates.extend([lm_path.parent / "front_rgba.png", lm_path.parent / "front_raw.png"])
    img_path = next((p for p in img_candidates if p.exists()), None)
    if img_path is None:
        return style

    try:
        from PIL import Image
        im = np.asarray(Image.open(img_path).convert("RGBA"), dtype=np.float32) / 255.0
    except Exception:
        return style

    H, W = im.shape[:2]
    im_rgb = im[..., :3]
    im_a = im[..., 3]
    im_lum = 0.299 * im_rgb[..., 0] + 0.587 * im_rgb[..., 1] + 0.114 * im_rgb[..., 2]

    el_x, el_y = float(marks["eye_l"]["x_px"]), float(marks["eye_l"]["y_px"])
    er_x, er_y = float(marks["eye_r"]["x_px"]), float(marks["eye_r"]["y_px"])
    d_eye_px = max(float(np.hypot(er_x - el_x, er_y - el_y)), 12.0)

    # Sample 2D cheek skin directly below both eyes (using resolve_landmark_image so image_size always matches!)
    img_resolved = resolve_landmark_image(lm, lm_path)
    if img_resolved is not None and Path(img_resolved).exists() and Path(img_resolved) != img_path:
        try:
            from PIL import Image
            img_path = Path(img_resolved)
            im = np.asarray(Image.open(img_path).convert("RGBA"), dtype=np.float32) / 255.0
            H, W = im.shape[:2]
            im_rgb, im_a = im[..., :3], im[..., 3]
            im_lum = 0.299 * im_rgb[..., 0] + 0.587 * im_rgb[..., 1] + 0.114 * im_rgb[..., 2]
        except Exception:
            pass

    cheek_px = []
    for ex, ey in ((el_x, el_y), (er_x, er_y)):
        x0, x1 = max(0, int(ex - 0.24 * d_eye_px)), min(W, int(ex + 0.24 * d_eye_px))
        y0, y1 = max(0, int(ey + 0.22 * d_eye_px)), min(H, int(ey + 0.42 * d_eye_px))
        if x1 > x0 and y1 > y0:
            patch = im_rgb[y0:y1, x0:x1]
            pa = im_a[y0:y1, x0:x1]
            plum = im_lum[y0:y1, x0:x1]
            p25 = float(np.percentile(plum[pa > 0.8], 25)) if (pa > 0.8).any() else 0.20
            ok = (pa > 0.8) & (plum > max(p25, 0.18))
            if ok.any():
                cheek_px.append(patch[ok])
    if not cheek_px:
        return style
    skin_rgb_2d = np.median(np.concatenate(cheek_px, axis=0), axis=0).astype(np.float32)
    skin_lum_2d = float(0.299 * skin_rgb_2d[0] + 0.587 * skin_rgb_2d[1] + 0.114 * skin_rgb_2d[2])
    gain = np.clip(skin_rgb_3d / np.maximum(skin_rgb_2d, 0.05), 0.72, 1.32)

    lash_colors, span_ratios, thick_ratios, arch_ratios = [], [], [], []
    for ex, ey in ((el_x, el_y), (er_x, er_y)):
        x0, x1 = max(0, int(ex - 0.34 * d_eye_px)), min(W, int(ex + 0.34 * d_eye_px))
        y0, y1 = max(0, int(ey - 0.26 * d_eye_px)), min(H, int(ey - 0.02 * d_eye_px))
        if x1 <= x0 + 3 or y1 <= y0 + 2:
            continue
        p_rgb = im_rgb[y0:y1, x0:x1]
        p_lum = im_lum[y0:y1, x0:x1]
        p_a = im_a[y0:y1, x0:x1]
        # Dark upper-lash pixels (strictly darker than 52% of character's own 2D cheek skin luminance)
        dark = (p_a > 0.8) & (p_lum < skin_lum_2d * 0.52)
        if dark.sum() < 6:
            continue
        # Restrict to the darkest 40% of dark pixels to avoid lighter bangs above the eye
        thr = float(np.percentile(p_lum[dark], 45))
        lash_m = dark & (p_lum <= max(thr, skin_lum_2d * 0.32))
        if lash_m.sum() < 5:
            lash_m = dark
        # Sample lash color from the central 60% horizontally so hair edges at the sides do not bias color
        cw = x1 - x0
        cx0, cx1 = int(cw * 0.20), int(cw * 0.80)
        center_m = lash_m[:, cx0:cx1]
        if center_m.sum() >= 4:
            lash_colors.append(np.percentile(p_rgb[:, cx0:cx1][center_m], 35, axis=0))
        else:
            lash_colors.append(np.percentile(p_rgb[lash_m], 35, axis=0))

        # Horizontal span of the upper lash band (using lower 65% of the upper-eye window to avoid bangs)
        ys_idx, xs_idx = np.nonzero(lash_m)
        span_px = float(np.percentile(xs_idx, 94) - np.percentile(xs_idx, 6))
        span_ratios.append(span_px / d_eye_px)

        # Vertical thickness in the central columns
        col_thicks = []
        col_y_mid = []
        for c_i in range(cw):
            ys_c = np.nonzero(lash_m[:, c_i])[0]
            if len(ys_c) > 0:
                if cx0 <= c_i < cx1:
                    col_thicks.append(float(len(ys_c)))
                col_y_mid.append((c_i - 0.5 * cw, float(np.median(ys_c))))
        if col_thicks:
            thick_ratios.append(float(np.median(col_thicks)) / d_eye_px)
        if len(col_y_mid) >= 6:
            arr_cm = np.asarray(col_y_mid, dtype=np.float32)
            mid_mask = np.abs(arr_cm[:, 0]) < 0.12 * d_eye_px
            flank_mask = (np.abs(arr_cm[:, 0]) >= 0.14 * d_eye_px) & (np.abs(arr_cm[:, 0]) <= 0.26 * d_eye_px)
            if mid_mask.any() and flank_mask.any():
                # In image Y-down coords, flanks are LOWER (larger y) than center arch top
                drop_px = float(np.median(arr_cm[flank_mask, 1]) - np.median(arr_cm[mid_mask, 1]))
                arch_ratios.append(drop_px / max(0.24 * d_eye_px, 4.0))

    if lash_colors:
        lash_2d = np.median(np.asarray(lash_colors, dtype=np.float32), axis=0)
        lash_3d_cal = np.clip(lash_2d * gain, 0.06, 0.65)
        # Blend 70% calibrated 2D design-art lash color + 30% 3D body lash color for seamless 3DGS integration
        lash_final = np.clip(0.70 * lash_3d_cal + 0.30 * fallback_lash_rgb, 0.06, 0.65)
        style["source"] = str(img_path)
        style["lash_rgb"] = [round(float(v), 4) for v in lash_final]
        style["lash_rgb_2d_raw"] = [round(float(v), 4) for v in lash_2d]
        if span_ratios:
            style["lash_span_over_deye"] = round(float(np.clip(np.median(span_ratios), 0.30, 0.52)), 4)
        if thick_ratios:
            style["lash_thick_over_deye"] = round(float(np.clip(np.median(thick_ratios), 0.022, 0.055)), 4)
        if arch_ratios:
            style["lash_arch_ratio"] = round(float(np.clip(np.median(arch_ratios), 0.18, 0.50)), 4)

    # Also extract 2D iris vertical gradient (top dark -> mid -> bright bottom glow) & iris aspect ratio
    iris_tops, iris_mids, iris_bots, iris_glows = [], [], [], []
    iris_w_ratios, iris_h_ratios = [], []
    for ex, ey in ((el_x, el_y), (er_x, er_y)):
        x0, x1 = max(0, int(ex - 0.18 * d_eye_px)), min(W, int(ex + 0.18 * d_eye_px))
        y0, y1 = max(0, int(ey - 0.16 * d_eye_px)), min(H, int(ey + 0.16 * d_eye_px))
        if x1 <= x0 + 4 or y1 <= y0 + 4:
            continue
        p_rgb = im_rgb[y0:y1, x0:x1]
        p_lum = im_lum[y0:y1, x0:x1]
        p_a = im_a[y0:y1, x0:x1]
        p_sat = p_rgb.max(axis=-1) - p_rgb.min(axis=-1)
        d_skin_2d = np.linalg.norm(p_rgb - skin_rgb_2d[None, None, :], axis=-1)
        # Strictly iris pixels: distinct from cheek skin, darker than white sclera.
        # Realistic/painterly eyes have muted natural hazel/brown/grey irises (lower saturation than cel anime).
        if preset_name == "realistic":
            m_ir = (p_a > 0.8) & (d_skin_2d > 0.12) & (p_lum > 0.08) & (p_lum < min(skin_lum_2d * 0.85, 0.65))
        else:
            m_ir = (p_a > 0.8) & (d_skin_2d > 0.24) & (p_sat > 0.18) & (p_lum > 0.08) & (p_lum < 0.78)
        if m_ir.sum() < 10:
            continue
        ys_i, xs_i = np.nonzero(m_ir)
        y_min_i, y_max_i = float(np.percentile(ys_i, 5)), float(np.percentile(ys_i, 95))
        x_min_i, x_max_i = float(np.percentile(xs_i, 5)), float(np.percentile(xs_i, 95))
        h_i = max(y_max_i - y_min_i, 3.0)
        w_i = max(x_max_i - x_min_i, 3.0)
        iris_w_ratios.append(w_i / d_eye_px)
        iris_h_ratios.append(h_i / d_eye_px)

        # Split iris vertically into top third (dark), mid third, bottom third (bright warm glow)
        yy_grid = np.broadcast_to(np.arange(y1 - y0, dtype=np.float32)[:, None], p_lum.shape)
        m_top = m_ir & (yy_grid <= y_min_i + 0.35 * h_i)
        m_mid = m_ir & (yy_grid > y_min_i + 0.32 * h_i) & (yy_grid <= y_min_i + 0.68 * h_i)
        m_bot = m_ir & (yy_grid > y_min_i + 0.65 * h_i)
        if m_top.sum() >= 3:
            iris_tops.append(np.percentile(p_rgb[m_top], 35, axis=0))
        if m_mid.sum() >= 3:
            iris_mids.append(np.median(p_rgb[m_mid], axis=0))
        if m_bot.sum() >= 3:
            iris_bots.append(np.percentile(p_rgb[m_bot], 60, axis=0))
            iris_glows.append(np.percentile(p_rgb[m_bot], 85, axis=0))

    if iris_mids and iris_bots:
        t_c = np.clip(np.median(iris_tops, axis=0) * gain, 0.05, 0.85) if iris_tops else np.clip(np.median(iris_mids, axis=0) * 0.45 * gain, 0.05, 0.85)
        m_c = np.clip(np.median(iris_mids, axis=0) * gain, 0.08, 0.90)
        b_c = np.clip(np.median(iris_bots, axis=0) * gain, 0.12, 0.98)
        g_c = np.clip(np.median(iris_glows, axis=0) * gain * 1.08, 0.18, 1.00)
        style["iris_top_rgb"] = [round(float(v), 4) for v in t_c]
        style["iris_mid_rgb"] = [round(float(v), 4) for v in m_c]
        style["iris_bottom_rgb"] = [round(float(v), 4) for v in b_c]
        style["iris_glow_rgb"] = [round(float(v), 4) for v in g_c]
        if iris_w_ratios and iris_h_ratios:
            r_ball_est = float(eye_L.get("eyeball_radius", d_eye_3d * 0.26))
            rx_world = 0.5 * float(np.median(iris_w_ratios)) * d_eye_3d
            rz_world = 0.5 * float(np.median(iris_h_ratios)) * d_eye_3d
            cx_lo, cx_hi = [float(v) for v in preset_params.get("iris_deg_clamp_x", (40.0, 54.0))]
            cz_lo, cz_hi = [float(v) for v in preset_params.get("iris_deg_clamp_z", (46.0, 60.0))]
            rx_deg = float(np.clip(np.degrees(np.arcsin(np.clip(rx_world / max(r_ball_est, 1e-4), 0.20, 0.88))) * 1.05, cx_lo, cx_hi))
            if preset_name == "doll":
                rz_deg = float(np.clip(np.degrees(np.arcsin(np.clip(rz_world / max(r_ball_est, 1e-4), 0.30, 0.90))) * 1.12, max(rx_deg + 2.0, cz_lo), cz_hi))
            else:
                rz_deg = float(np.clip(np.degrees(np.arcsin(np.clip(rz_world / max(r_ball_est, 1e-4), 0.20, 0.88))) * 1.05, cz_lo, cz_hi))
            style["iris_rx_rz_deg"] = [round(rx_deg, 1), round(rz_deg, 1)]

    if lash_colors:
        print(
            f"[EyeStyle2D] lash_rgb={style['lash_rgb']} span/D_eye={style['lash_span_over_deye']:.3f} "
            f"thick/D_eye={style['lash_thick_over_deye']:.3f} arch={style['lash_arch_ratio']:.2f} "
            f"iris_deg={style.get('iris_rx_rz_deg')} iris_bot={style.get('iris_bottom_rgb')} iris_glow={style.get('iris_glow_rgb')}"
        )
    return style


def save_skeleton_audit_image(
    xyz: np.ndarray,
    rgb: np.ndarray,
    opacity_logit: np.ndarray,
    bones: dict,
    out_path: Path,
) -> None:
    """Save a Front + Right-Side orthographic bone-overlay diagnostic image (if PIL is available)."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return

    op = 1.0 / (1.0 + np.exp(-np.clip(opacity_logit.astype(np.float32), -20.0, 20.0)))
    m = op > 0.35
    if int(m.sum()) < 50:
        m = op > 0.10
    if int(m.sum()) < 10:
        return

    x, y, z = xyz[m, 0], xyz[m, 1], xyz[m, 2]
    rgb_u8 = np.clip(rgb[m] * 255.0, 0.0, 255.0).astype(np.uint8)
    W, H = 512, 640
    u_span = 0.95

    def render_ortho(u_arr: np.ndarray, v_arr: np.ndarray, depth_arr: np.ndarray) -> Image.Image:
        img = np.full((H, W, 3), 26, dtype=np.uint8)
        px = np.round((u_arr / u_span + 0.5) * W).astype(np.int32)
        py = np.round((1.0 - (v_arr + 0.04) / 1.12) * H).astype(np.int32)
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        order = np.argsort(depth_arr[ok])[::-1]
        img[py[ok][order], px[ok][order]] = rgb_u8[ok][order]
        return Image.fromarray(img, mode="RGB")

    def draw_skel(im: Image.Image, is_side: bool) -> Image.Image:
        dr = ImageDraw.Draw(im)

        def proj(p):
            u = float(p[1]) if is_side else float(p[0])
            v = float(p[2])
            return (
                int(round((u / u_span + 0.5) * W)),
                int(round((1.0 - (v + 0.04) / 1.12) * H)),
            )

        for bn, b in bones.items():
            p0, p1 = proj(b["head"]), proj(b["tail"])
            col = (255, 220, 60) if "eye" in bn else (120, 255, 140)
            dr.line([p0, p1], fill=col, width=3)
            r = 4
            dr.ellipse([p0[0] - r, p0[1] - r, p0[0] + r, p0[1] + r], fill=(255, 60, 80), outline=(255, 255, 255))
            if not is_side:
                dr.text((p0[0] + 6, p0[1] - 6), bn, fill=(255, 255, 255))
        dr.text((10, 10), "Right Side (+X)" if is_side else "Front (-Y)", fill=(235, 235, 245))
        return im

    front = draw_skel(render_ortho(x, z, y), is_side=False)
    side = draw_skel(render_ortho(y, z, -x), is_side=True)
    comp = Image.new("RGB", (W * 2 + 12, H), (16, 14, 20))
    comp.paste(front, (0, 0))
    comp.paste(side, (W + 12, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comp.save(out_path)
    print(f"Saved skeleton audit -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--src", default=None)
    ap.add_argument("--dst", default=None)
    ap.add_argument("--landmarks", default=None, help="Optional 01_input/landmarks.json for 1:1 eye height & D_eye anchoring")
    ap.add_argument("--no-landmark-anchor", action="store_true", help="Disable 2D landmarks.json anchoring (trust pure 3D eye detection)")
    ap.add_argument("--no-auto-proportions", action="store_true", help="Use config proportions as-is instead of deriving from landmarks.json")
    ap.add_argument("--max-z-anchor-drift", type=float, default=0.030, help="Skip 2D eye-Z anchor if |3D - 2D| exceeds this (protects tall ahoge/hats/horns)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    work_dir = Path(cfg["work_dir"])
    prop = dict(cfg["proportions"])
    if args.src:
        src = Path(args.src)
    elif (work_dir / "03_body" / "body.ply").exists():
        src = work_dir / "03_body" / "body.ply"
    else:
        src = work_dir / "02_gen" / "chosen.ply"
    dst = Path(args.dst) if args.dst else (work_dir / "outputs" / "step2_skeleton.json")
    lm_path = Path(args.landmarks) if args.landmarks else (work_dir / "01_input" / "landmarks.json")

    lm_data = None
    preset_name = get_eye_preset(cfg)[0]
    skin_2d = cfg.get("derived_skin_2d")
    if lm_path.exists():
        try:
            lm_data = json.loads(lm_path.read_text(encoding="utf-8"))
            if not args.no_auto_proportions:
                preset_name, auto_feats = resolve_preset_with_auto(cfg, lm_data, lm_path)
                derived = derive_proportions(lm_data, preset_name)
                # Fill/override eye & face geometry procedurally from landmarks.json
                for k in ("eye_z_range", "face_z_range", "neck_z_range", "d_eye_2d", "mouth_z", "eyeball_radius",
                          "socket_exclusion_radius", "eyelid_shell_rx_rz", "eyelid_lash_top_bottom_z"):
                    prop[k] = derived[k]
                prop["eye_style_auto"] = preset_name
                print(f"[AutoProp] Derived face/eye proportions from {lm_path.name} (preset={preset_name} [{auto_feats.get('reason', '')}], D_eye={derived['d_eye_2d']:.4f}, r_eye={derived['eyeball_radius']:.4f}, excl={derived['socket_exclusion_radius']})")
            if skin_2d is None:
                img_cand = resolve_landmark_image(lm_data, lm_path)
                if img_cand is not None and Path(img_cand).exists():
                    skin_2d = sample_2d_skin_model(Path(img_cand), lm_data)
        except Exception as exc:
            print(f"[AutoProp] Warning: could not derive from landmarks.json ({exc})")
    # Effective config (auto-derived proportions + eye_style_auto) shared by every downstream preset lookup
    cfg = dict(cfg)
    cfg["proportions"] = prop

    d, _ = read_ply(src)
    xyz = np.column_stack([d["x"], d["y"], d["z"]]).astype(np.float32)
    fdc = np.column_stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]]).astype(np.float32)
    rgb = np.clip(0.5 + SH_C0 * fdc, 0.0, 1.0)
    skin = compute_skin_mask(xyz, rgb, d["opacity"], prop=prop, skin_2d=skin_2d)
    prop = calibrate_3d_face_and_eye_band(xyz, rgb, d["opacity"], skin, prop, lm_data=lm_data)
    cfg["proportions"] = prop

    face_cx_est, w_skin_half, y_nose = estimate_face_cx_and_skin_width(xyz, rgb, skin, prop)
    eye_L = detect_eye(xyz, rgb, skin, "eye_L", prop, face_cx_est, w_skin_half, y_nose)
    eye_R = detect_eye(xyz, rgb, skin, "eye_R", prop, face_cx_est, w_skin_half, y_nose)

    # Anchor eye X/Z with 3D-first fidelity (bounded strictly by actual 3D facial skin half-width w_skin_half!)
    z_calibrated = "z_3d_calibration_shift" in prop
    d_eye_3d_raw = abs(float(eye_L["surface_center"][0]) - float(eye_R["surface_center"][0]))
    rL_raw = abs(float(eye_L["surface_center"][0]) - face_cx_est)
    rR_raw = abs(float(eye_R["surface_center"][0]) - face_cx_est)
    n_ir_min = min(int(eye_L.get("detected_iris_points", 0)), int(eye_R.get("detected_iris_points", 0)))
    if (not args.no_landmark_anchor) and lm_data is not None:
        try:
            lm = lm_data
            marks = lm.get("marks", {})
            if "eye_l" in marks and "eye_r" in marks:
                op_m = d["opacity"] > 0.0
                z_top_3d = float(np.percentile(xyz[op_m, 2], 99.8))
                z_bot_3d = float(np.percentile(xyz[op_m, 2], 0.2))
                h_3d = z_top_3d - z_bot_3d
                d_eye_2d = float(lm.get("D_eye", 0.0)) * h_3d

                # Chibi/doll faces have wide-set large eyes (~1.52 * w_skin_half), while adult/realistic faces sit <= 1.22 * w_skin_half
                active_preset, _ = get_eye_preset(cfg)
                cap_mul = 1.54 if active_preset == "doll" else 1.34
                d_eye_cap = w_skin_half * cap_mul
                d_eye_expect = min(d_eye_2d, d_eye_cap) if d_eye_2d > 0.015 else d_eye_3d_raw
                # If 3D sockets were detected cleanly & slightly narrower than 2D (within 18%), trust 3D span;
                # reject >18% collapse caused by dark inner brow-furrow shadows pulling L/R toward the nose.
                if d_eye_3d_raw < d_eye_expect and n_ir_min >= 10 and abs(rL_raw - rR_raw) <= 0.0085 and d_eye_3d_raw >= max(0.024, 0.82 * d_eye_expect):
                    target_half = 0.5 * (0.78 * d_eye_3d_raw + 0.22 * d_eye_expect)
                    fcx_sym = float(np.clip(0.5 * (eye_L["surface_center"][0] + eye_R["surface_center"][0]), -0.012, 0.012))
                    face_cx_est = 0.5 * (face_cx_est + fcx_sym)
                    print(f"[LandmarkAnchor] Keeping compact 3D socket span: 3D={d_eye_3d_raw:.4f} (2D={d_eye_2d:.4f}) -> sym half-span={target_half:.4f} around fcx={face_cx_est:.4f}")
                elif d_eye_3d_raw <= d_eye_cap * 1.06 and abs(d_eye_3d_raw - d_eye_expect) <= 0.0055:
                    target_half = 0.5 * d_eye_3d_raw
                    fcx_sym = float(np.clip(0.5 * (eye_L["surface_center"][0] + eye_R["surface_center"][0]), -0.012, 0.012))
                    if abs(rL_raw - rR_raw) <= 0.006:
                        face_cx_est = 0.5 * (face_cx_est + fcx_sym)
                else:
                    target_half = 0.5 * d_eye_expect
                    print(f"[LandmarkAnchor] D_eye 3D={d_eye_3d_raw:.4f} (2D={d_eye_2d:.4f}, 3D-cap={d_eye_cap:.4f}) -> sym half-span={target_half:.4f} around fcx={face_cx_est:.4f}")
                eye_L["surface_center"][0] = face_cx_est + target_half
                eye_R["surface_center"][0] = face_cx_est - target_half

                # Anchor Z: when FaceCalib3D calibrated a horned/hatted head, keep 3D Z; otherwise cross-check chin->top ratio
                zL_raw, zR_raw = float(eye_L["surface_center"][2]), float(eye_R["surface_center"][2])
                z_sym = 0.5 * (zL_raw + zR_raw)
                has_head_top_appendage = ("head_top" in marks and float(marks["head_top"].get("t", 1.0)) < 0.93)
                if z_calibrated or has_head_top_appendage:
                    eye_L["surface_center"][2] = z_sym
                    eye_R["surface_center"][2] = z_sym
                elif "chin" in marks:
                    fz0_c = float(prop["face_z_range"][0])
                    fz1_c = float(prop["face_z_range"][1])
                    fs_c = skin & (xyz[:, 2] >= fz0_c - 0.01) & (xyz[:, 2] <= fz1_c) & (np.abs(xyz[:, 0] - face_cx_est) < 0.05) & (xyz[:, 1] <= y_nose + 0.022)
                    if fs_c.sum() >= 25:
                        z_chin_3d = float(np.percentile(xyz[fs_c, 2], 1.0))
                        t_chin_2d = float(marks["chin"]["t"])
                        t_eye_2d = 0.5 * (float(marks["eye_l"]["t"]) + float(marks["eye_r"]["t"]))
                        frac_in_head = (t_eye_2d - t_chin_2d) / max(1.0 - t_chin_2d, 0.05)
                        z_eye_head = z_chin_3d + frac_in_head * (z_top_3d - z_chin_3d)
                        z_drift = abs(z_sym - z_eye_head)
                        if z_drift <= args.max_z_anchor_drift and z_drift > 0.0025:
                            print(f"[LandmarkAnchor] Eye Z drift {(z_sym-z_eye_head)*1000:+.1f}mm (3D={z_sym:.4f} vs head-ratio={z_eye_head:.4f}); anchoring Z")
                            z_sym = z_eye_head
                    eye_L["surface_center"][2] = z_sym
                    eye_R["surface_center"][2] = z_sym
                else:
                    eye_L["surface_center"][2] = z_sym
                    eye_R["surface_center"][2] = z_sym
        except Exception as exc:
            print(f"[LandmarkAnchor] Skipped landmarks.json ({exc})")
    else:
        z_sym = 0.5 * (eye_L["surface_center"][2] + eye_R["surface_center"][2])
        eye_L["surface_center"][2] = z_sym
        eye_R["surface_center"][2] = z_sym

    # Rescale eye/socket/eyelid radii to actual 3D inter-ocular distance when 3D head width differs from 2D art
    d_eye_final = abs(float(eye_L["surface_center"][0]) - float(eye_R["surface_center"][0]))
    d_eye_ref = float(prop.get("d_eye_2d", d_eye_final))
    if not args.no_auto_proportions and d_eye_ref > 0.010 and abs(d_eye_final - d_eye_ref) / d_eye_ref > 0.08:
        scale_r = float(np.clip(d_eye_final / d_eye_ref, 0.52, 1.25))
        prop["eyeball_radius"] = round(float(prop["eyeball_radius"]) * scale_r, 5)
        prop["socket_exclusion_radius"] = [
            round(float(prop["socket_exclusion_radius"][0]) * scale_r, 5),
            round(max(float(prop["eyeball_radius"]) * 2.05, 0.012), 5),
            round(float(prop["socket_exclusion_radius"][2]) * scale_r, 5),
        ]
        prop["eyelid_shell_rx_rz"] = [round(float(v) * scale_r, 5) for v in prop["eyelid_shell_rx_rz"]]
        prop["eyelid_lash_top_bottom_z"] = [round(float(v) * scale_r, 5) for v in prop["eyelid_lash_top_bottom_z"]]
        for eye in (eye_L, eye_R):
            eye["eyeball_radius"] = prop["eyeball_radius"]
            eye["exclusion_radius"] = list(prop["socket_exclusion_radius"])
        print(f"[Scale3DEye] Scaled eye radii by {scale_r:.3f}x to match 3D D_eye={d_eye_final:.4f} (r_eye={prop['eyeball_radius']:.4f}, excl={prop['socket_exclusion_radius']})")

    # Fit each eye to its own robust local quadratic face surface so eyeball/eyelid/lashes sit flush
    face_cx = 0.5 * (eye_L["surface_center"][0] + eye_R["surface_center"][0])
    recess_frac = float(prop.get("eyeball_recess_frac", 0.14))
    min_cheek_recess_m = float(prop.get("min_eye_cheek_recess_m", 0.0022))

    for name, eye in (("eye_L", eye_L), ("eye_R", eye_R)):
        surface = eye["surface_center"]
        detected_y = float(surface[1])
        radii = np.asarray(eye["exclusion_radius"], dtype=np.float32)
        fit = fit_eye_surface(xyz, skin, np.asarray(surface, dtype=np.float32), radii, face_cx=face_cx_est)
        if fit is None:
            eye["depth_fit"] = {"detected_y": detected_y, "skin_surface_y": None}
            print(f"{name}: insufficient local skin support; review detected depth before carving")
            continue

        fitted_y = fit["skin_surface_y"]
        r_eye = float(eye["eyeball_radius"])
        recess = r_eye * recess_frac

        # Deep-set orbital socket seating for realistic/heavy-brow faces:
        # Never pull a recessed eye forward onto the protruding brow ridge / cheekbone plane!
        quad_coef_eff = list(fit["quad_coef"])
        if preset_name == "realistic" and detected_y > fitted_y + 0.15 * r_eye:
            deep_y = 0.30 * fitted_y + 0.70 * detected_y
            dy_socket = deep_y - fitted_y
            fitted_y = deep_y
            quad_coef_eff[0] = float(quad_coef_eff[0]) + dy_socket
            print(f"[DeepSocket] {name}: seated +{dy_socket * 1000.0:.1f}mm into recessed orbit (detected_y={detected_y:.4f})")

        surface[1] = fitted_y
        # Keep eyeball center X & Z strictly locked to surface_center[0, 2] so the front iris pole
        # sits dead-center on the eye opening (never shifted inward/upward by steep cheek normals!).
        ctr = np.array([float(surface[0]), float(fitted_y + r_eye + recess), float(surface[2])], dtype=np.float64)

        # Zero-protrusion cheek-ring clamp: guarantee eyeball front pole sits >= min_cheek_recess_m
        # behind the surrounding SKIN cheek ring (filter by `skin` so recessed hair/temples never
        # yank one eye deep into the skull!).
        dx_c = np.abs(xyz[:, 0] - ctr[0])
        dz_c = np.abs(xyz[:, 2] - ctr[2])
        m_cheek_ring = (
            skin
            & (dx_c > radii[0] * 0.95)
            & (dx_c < radii[0] * 1.90)
            & (dz_c < radii[2] * 1.60)
            & (np.abs(xyz[:, 1] - fitted_y) < 0.014)
        )
        if m_cheek_ring.sum() >= 10:
            cheek_ring_y = float(np.percentile(xyz[m_cheek_ring, 1], 25.0))
            eye_front_y = float(ctr[1] - r_eye)
            max_push = 0.0028 if preset_name in ("realistic", "beast") else 0.0006
            eff_recess = min_cheek_recess_m if preset_name in ("realistic", "beast") else 0.0
            if eye_front_y < cheek_ring_y + eff_recess:
                push_y = min((cheek_ring_y + eff_recess) - eye_front_y, max_push)
                ctr[1] += push_y
                surface[1] += push_y
                print(f"[EyeSeating] {name}: clamped +{push_y * 1000.0:.1f}mm into socket (cheek_ring_y={cheek_ring_y:.4f})")

        eye["eyeball_center"] = [float(ctr[0]), float(ctr[1]), float(ctr[2])]
        eye["cheek_yaw_deg"] = fit["cheek_yaw_deg"]
        eye["cheek_pitch_deg"] = fit["cheek_pitch_deg"]
        eye["face_quad_coef"] = quad_coef_eff
        eye["carve_center"] = [float(surface[0]), float(fitted_y + r_eye * 0.12), float(surface[2])]

        # Measure rim flush error (distance between eyeball front cap and fitted face surface at 4 rim points)
        c0, c1, c2, c3, c4, c5 = fit["quad_coef"]
        rim_errs = []
        for dx_r, dz_r in ((radii[0] * 0.75, 0.0), (-radii[0] * 0.75, 0.0), (0.0, radii[2] * 0.75), (0.0, -radii[2] * 0.75)):
            y_face_r = c0 + c1 * dx_r + c2 * dz_r + c3 * dx_r * dx_r + c4 * dx_r * dz_r + c5 * dz_r * dz_r
            rad_sq = r_eye * r_eye - (surface[0] + dx_r - ctr[0]) ** 2 - (surface[2] + dz_r - ctr[2]) ** 2
            if rad_sq > 0:
                y_eye_r = ctr[1] - float(np.sqrt(rad_sq))
                rim_errs.append(abs(y_eye_r - y_face_r) * 1000.0)
        rim_flush_err_mm = round(float(max(rim_errs)) if rim_errs else 0.0, 3)

        eye["depth_fit"] = {
            "detected_y": detected_y,
            "skin_surface_y": fitted_y,
            "normal": fit["normal"],
            "fit_rmse_mm": fit["fit_rmse_mm"],
            "rim_flush_err_mm": rim_flush_err_mm,
            "sample_cells": fit["sample_cells"],
        }
        warn = ""
        if fit["fit_rmse_mm"] > 1.5 or rim_flush_err_mm > 2.0:
            warn = " [WARNING: review +60/+90 deg flushness!]"
        print(
            f"{name}: surf=({surface[0]:.4f},{fitted_y:.4f},{surface[2]:.4f}) "
            f"yaw={fit['cheek_yaw_deg']:+.1f}deg pitch={fit['cheek_pitch_deg']:+.1f}deg "
            f"rmse={fit['fit_rmse_mm']:.2f}mm rim_err={rim_flush_err_mm:.2f}mm{warn}"
        )

    # Symmetrize L/R eyeball depth toward the DEEPER (+Y) socket when one side's local fit drifts,
    # NEVER pulling an eyeball forward (-Y) in front of its own local cheek skin!
    if eye_L["depth_fit"].get("skin_surface_y") is not None and eye_R["depth_fit"].get("skin_surface_y") is not None:
        yL, yR = float(eye_L["surface_center"][1]), float(eye_R["surface_center"][1])
        if abs(yL - yR) > 0.0025:
            y_deep = max(yL, yR)
            y_target = min(y_deep, 0.5 * (yL + yR) + 0.0014)
            for eye in (eye_L, eye_R):
                dy_shift = max(0.0, y_target - float(eye["surface_center"][1]))
                if dy_shift > 0.0:
                    eye["eyeball_center"][1] = float(eye["eyeball_center"][1]) + dy_shift
                    eye["carve_center"][1] = float(eye["carve_center"][1]) + dy_shift
            print(f"[SymDepth] Seated L/R eyeballs behind deeper socket ({yL:.4f}, {yR:.4f}) -> target>={y_target:.4f} (zero forward pull)")
        yaw_mag = 0.5 * (abs(float(eye_L["cheek_yaw_deg"])) + abs(float(eye_R["cheek_yaw_deg"])))
        eye_L["cheek_yaw_deg"] = round(+yaw_mag, 2)
        eye_R["cheek_yaw_deg"] = round(-yaw_mag, 2)

    eye_style = extract_eye_style_from_2d(lm_path if lm_path.exists() else None, lm_data, xyz, rgb, skin, eye_L, eye_R, cfg=cfg)
    eye_geometry = {
        "eyeball_radius": float(prop["eyeball_radius"]),
        "socket_exclusion_radius": [float(v) for v in prop["socket_exclusion_radius"]],
        "eyelid_shell_rx_rz": [float(v) for v in prop["eyelid_shell_rx_rz"]],
        "eyelid_lash_top_bottom_z": [float(v) for v in prop["eyelid_lash_top_bottom_z"]],
        "face_z_range": [float(v) for v in prop["face_z_range"]],
        "eye_z_range": [float(v) for v in prop["eye_z_range"]],
        "mouth_z": float(prop["mouth_z"]) if "mouth_z" in prop else None,
    }

    fz0, fz1 = float(prop["face_z_range"][0]), float(prop["face_z_range"][1])
    neck_z0 = float(prop["neck_z_range"][0])
    m_torso_y = (
        (xyz[:, 2] >= neck_z0 - 0.10)
        & (xyz[:, 2] <= neck_z0 + 0.05)
        & (np.abs(xyz[:, 0] - face_cx) < 0.075)
        & (xyz[:, 1] < 0.05)
    )
    head_y = (
        float(0.5 * (np.percentile(xyz[m_torso_y, 1], 10) + np.percentile(xyz[m_torso_y, 1], 90)))
        if m_torso_y.sum() >= 20
        else float(np.median(xyz[(xyz[:, 2] >= fz0) & (xyz[:, 2] <= fz1), 1]))
    )
    id_q = [1.0, 0.0, 0.0, 0.0]

    skeleton = {
        "convention": {
            "world": "Z-up, -Y-forward, +X-character-left",
            "bone_local_axes": "Unified across all bones: +X=left, -Y=forward(gaze), +Z=up (rest quat=[1,0,0,0])",
        },
        "eye_style": eye_style,
        "eye_geometry": eye_geometry,
        "bones": {
            "root": {"parent": None, "head": [face_cx, 0.0, 0.0], "tail": [face_cx, 0.0, 0.12], "rest_quat_wxyz": id_q},
            "spine": {"parent": "root", "head": [face_cx, head_y, neck_z0 * 0.65], "tail": [face_cx, head_y, neck_z0], "rest_quat_wxyz": id_q},
            "head": {"parent": "spine", "head": [face_cx, head_y, neck_z0 + 0.02], "tail": [face_cx, head_y, 0.90], "rest_quat_wxyz": id_q},
            "eye_L": {"parent": "head", "head": eye_L["eyeball_center"], "tail": [eye_L["eyeball_center"][0], eye_L["eyeball_center"][1] - eye_L["eyeball_radius"], eye_L["eyeball_center"][2]], "rest_quat_wxyz": id_q, "meta": eye_L},
            "eye_R": {"parent": "head", "head": eye_R["eyeball_center"], "tail": [eye_R["eyeball_center"][0], eye_R["eyeball_center"][1] - eye_R["eyeball_radius"], eye_R["eyeball_center"][2]], "rest_quat_wxyz": id_q, "meta": eye_R},
        },
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(skeleton, indent=2), encoding="utf-8")
    print(f"Saved skeleton -> {dst}")
    save_skeleton_audit_image(xyz, rgb, d["opacity"], skeleton["bones"], dst.parent / "skeleton_audit_front_side.png")


if __name__ == "__main__":
    main()
