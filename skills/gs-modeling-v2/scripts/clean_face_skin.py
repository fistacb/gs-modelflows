#!/usr/bin/env python3
"""Clean facial skin blemishes, mottled tone noise, and dark 2D-lineart jawline/cheek stains on a 3DGS PLY.

Works directly from `01_input/landmarks.json` (and optional `step2_skeleton.json`) with zero hardcoded
character dimensions:
  1. Samples clean cheek skin reference (`skin_ref`) and fits a smooth local face surface `y_face(x, z)`.
  2. Protects eyes (eyeballs/eyelashes), eyebrows, and foreground/side hair (by depth & dark-cluster checks).
  3. Neutralizes dark 2D-lineart stains baked onto the jaw/chin/lower-cheek edge (which look like muddy
     brown/black beard streaks at +/-35..90 deg oblique views) into clean soft-shaded skin tone.
  4. Homogenizes mottled/speckled facial skin splats toward local clean skin + gentle luminance shading,
     leaving a crisp, clean anime/illustrative complexion.

Usage:
    python scripts/clean_face_skin.py --ply 04_face/body_facedepth.ply \
        --design-landmarks 01_input/landmarks.json \
        [--skeleton outputs/step2_skeleton.json] \
        --out-ply 04_face/body_clean_skin.ply
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ply_io import read_ply, write_ply  # noqa: E402

SH_C0 = 0.28209479177387814


def clean_face_skin(
    d: np.ndarray,
    lm_marks: dict,
    skel: dict | None = None,
    *,
    skin_smooth_strength: float = 0.72,
    jaw_stain_strength: float = 0.88,
    nose_shade_strength: float = 0.42,
    defringe_face: bool = True,
) -> tuple[np.ndarray, dict]:
    """Return a copy of structured PLY array `d` with cleaned facial skin & jawline stains."""
    out = d.copy()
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
    S = max(z_eye - z_chin, 0.02 * H)  # eye-to-chin span

    if skel and "bones" in skel and "eye_L" in skel["bones"] and "eye_R" in skel["bones"]:
        scL = np.asarray(skel["bones"]["eye_L"]["meta"]["surface_center"], dtype=np.float32)
        scR = np.asarray(skel["bones"]["eye_R"]["meta"]["surface_center"], dtype=np.float32)
        face_cx = float(0.5 * (scL[0] + scR[0]))
        face_y = float(0.5 * (scL[1] + scR[1]))
        z_eye = float(0.5 * (scL[2] + scR[2]))
        d_eye = max(float(abs(scL[0] - scR[0])), 0.015 * H)
        r_eye = float(skel["bones"]["eye_L"]["meta"].get("eyeball_radius", d_eye * 0.25))
    else:
        face_cx = xc_med + 0.5 * (float(lm_marks["eye_l"]["x"]) + float(lm_marks["eye_r"]["x"])) * H
        d_eye = max(abs(float(lm_marks["eye_r"]["x"]) - float(lm_marks["eye_l"]["x"])) * H, 0.015 * H)
        r_eye = d_eye * 0.25
        m_ny = (op > 0.3) & (np.abs(xyz[:, 0] - face_cx) < d_eye * 0.5) & (xyz[:, 2] > z_chin + 0.3 * S) & (xyz[:, 2] < z_eye)
        face_y = float(np.percentile(xyz[m_ny, 1], 15)) if m_ny.sum() >= 10 else float(np.percentile(xyz[:, 1], 10))
        scL = np.array([face_cx + 0.5 * d_eye, face_y, z_eye], dtype=np.float32)
        scR = np.array([face_cx - 0.5 * d_eye, face_y, z_eye], dtype=np.float32)

    S = max(z_eye - z_chin, 0.02 * H)
    half_w = max(d_eye * 1.15, S * 0.72)

    # 1. Sample clean cheek skin reference (data-driven across any skin tone, excluding dark shadows/hair)
    m_cheek_zone = (
        (op > 0.30)
        & (np.abs(xyz[:, 0] - face_cx) < d_eye * 0.85)
        & (xyz[:, 2] >= z_chin + 0.25 * S)
        & (xyz[:, 2] <= z_eye - 0.22 * S)
        & (xyz[:, 1] <= face_y + 0.35 * S)
    )
    if m_cheek_zone.sum() < 20:
        return out, {"changed": False, "reason": "insufficient cheek skin samples"}
    lum_lo = float(np.percentile(lum[m_cheek_zone], 20))
    lum_hi = float(np.percentile(lum[m_cheek_zone], 98))
    m_cheek_seed = m_cheek_zone & (lum >= lum_lo) & (lum <= lum_hi)
    if m_cheek_seed.sum() < 20:
        m_cheek_seed = m_cheek_zone

    skin_ref = np.median(rgb[m_cheek_seed], axis=0).astype(np.float32)
    skin_lum = float(0.299 * skin_ref[0] + 0.587 * skin_ref[1] + 0.114 * skin_ref[2])

    # Build tapered face-oval mask (narrower near chin so side hair/neck/collar are excluded)
    dx = xyz[:, 0] - face_cx
    k = (xyz[:, 2] - z_chin) / S
    u_lim = np.where(
        k < 0.72,
        0.46 + 0.54 * np.sqrt(np.clip(k / 0.72, 0.0, 1.0)),
        1.0,
    )
    in_face_xz = (k >= -0.08) & (k <= 1.25) & (np.abs(dx) <= half_w * u_lim * 1.18)
    in_face_y = (xyz[:, 1] >= face_y - 0.40 * S) & (xyz[:, 1] <= face_y + 1.05 * S)
    in_face = (op > 0.08) & in_face_xz & in_face_y

    # Protect eyes (eyeballs, lashes, eyelids) and eyebrows strictly
    d_eye_L = np.hypot((xyz[:, 0] - scL[0]) / max(d_eye * 0.42, 0.25 * d_eye), (xyz[:, 2] - scL[2]) / max(S * 0.22, 0.12 * S))
    d_eye_R = np.hypot((xyz[:, 0] - scR[0]) / max(d_eye * 0.42, 0.25 * d_eye), (xyz[:, 2] - scR[2]) / max(S * 0.22, 0.12 * S))
    in_eye_or_brow = (
        (d_eye_L < 1.05)
        | (d_eye_R < 1.05)
        | ((k >= 0.90) & (k <= 1.28) & (np.abs(dx) < d_eye * 0.95) & (lum < skin_lum * 0.72))
    )

    # Identify clean skin points inside the face to form a 3D skin-neighborhood reference
    col_dist_all = np.linalg.norm(rgb - skin_ref[None, :], axis=1)
    is_clean_skin = in_face & (~in_eye_or_brow) & (col_dist_all < 0.16) & (lum > skin_lum * 0.78)
    if is_clean_skin.sum() < 30:
        return out, {"changed": False, "reason": "insufficient face skin shell"}

    skin_tree = cKDTree(xyz[is_clean_skin])
    skin_pts_rgb = rgb[is_clean_skin]

    rgb_new = rgb.copy()
    n_jaw_cleaned = 0
    n_mottle_cleaned = 0

    # 2. Clean dark 2D-lineart stains baked along jawline / chin / lower cheek edge
    #    Targets dark/muddy splats below eye level that sit RIGHT ON the skin surface (close to clean skin),
    #    while sparing genuine hair locks that hang further away from the cheek skin surface.
    in_lower_face = (
        in_face
        & (~in_eye_or_brow)
        & (k >= -0.08)
        & (k <= 0.72)
        & (xyz[:, 1] <= face_y + 0.98 * S)
    )
    cand_jaw = np.where(in_lower_face & ((lum < skin_lum * 0.80) | (col_dist_all > 0.14)))[0]
    if len(cand_jaw) > 0:
        dists_j, idx_j = skin_tree.query(xyz[cand_jaw], k=min(8, len(skin_pts_rgb)))
        if dists_j.ndim == 1:
            dists_j = dists_j[:, None]
            idx_j = idx_j[:, None]
        d_nearest = dists_j[:, 0]
        # Must sit right on/adjacent to the cheek/jaw skin shell (within 0.19*S)
        on_skin_shell = d_nearest < (0.19 * S)
        c_idx = cand_jaw[on_skin_shell]
        if len(c_idx) > 0:
            k_c = k[c_idx]
            u_c = np.abs(dx[c_idx]) / np.maximum(half_w * u_lim[c_idx], 1e-4)
            shade = np.clip(1.0 - 0.08 * np.clip(u_c - 0.55, 0.0, 1.0) - 0.06 * np.clip(0.25 - k_c, 0.0, 1.0), 0.86, 1.0)
            target_col = np.clip(skin_ref[None, :] * shade[:, None], 0.0, 1.0)
            w_prox = 1.0 - np.clip(d_nearest[on_skin_shell] / (0.19 * S), 0.0, 1.0)
            w_blend = np.clip(jaw_stain_strength * (0.72 + 0.28 * w_prox), 0.0, 0.97)
            rgb_new[c_idx] = rgb_new[c_idx] * (1.0 - w_blend[:, None]) + target_col * w_blend[:, None]
            n_jaw_cleaned = int(len(c_idx))

    # 3. Homogenize mottled / speckled skin noise across the entire face (cheeks, nose, forehead, chin)
    #    Uses soft local skin averaging + gentle pull toward clean skin_ref while preserving subtle 3D shading.
    in_skin_polish = (
        in_face
        & (~in_eye_or_brow)
        & (
            (col_dist_all < 0.24)
            | ((k < 0.80) & (lum > skin_lum * 0.55))
        )
        & (lum > skin_lum * 0.45)
    )
    pol_idx = np.where(in_skin_polish)[0]
    if len(pol_idx) > 0:
        dists_p, idx_p = skin_tree.query(xyz[pol_idx], k=min(12, len(skin_pts_rgb)))
        if dists_p.ndim == 1:
            dists_p = dists_p[:, None]
            idx_p = idx_p[:, None]
        w_idw = 1.0 / np.maximum(dists_p, 1e-4)
        w_idw /= w_idw.sum(axis=1, keepdims=True)
        local_skin = np.sum(w_idw[:, :, None] * skin_pts_rgb[idx_p], axis=1).astype(np.float32)

        # Preserve a tiny fraction of natural luminance variation so the nose/cheeks keep gentle 3D form,
        # while eliminating chromatic blotches (reddish/greyish/muddy speckles).
        cur_rgb = rgb_new[pol_idx]
        cur_lum = (0.299 * cur_rgb[:, 0] + 0.587 * cur_rgb[:, 1] + 0.114 * cur_rgb[:, 2])[:, None]
        loc_lum = np.maximum((0.299 * local_skin[:, 0] + 0.587 * local_skin[:, 1] + 0.114 * local_skin[:, 2])[:, None], 1e-4)
        lum_ratio = np.clip(cur_lum / loc_lum, 0.92, 1.04)
        clean_target = np.clip((0.55 * skin_ref[None, :] + 0.45 * local_skin) * (0.65 + 0.35 * lum_ratio), 0.0, 1.0)

        # Stronger cleanup where color deviates noticeably from clean skin
        dev = np.linalg.norm(cur_rgb - clean_target, axis=1)
        w_pol = np.clip(skin_smooth_strength * (0.55 + 0.45 * np.clip(dev / 0.08, 0.0, 1.0)), 0.0, 0.92)
        rgb_new[pol_idx] = cur_rgb * (1.0 - w_pol[:, None]) + clean_target * w_pol[:, None]
        n_mottle_cleaned = int(len(pol_idx))

    # 4. Restore subtle, crisp anime nose shading (bridge side shade + small under-tip shadow)
    #    so the front face keeps clean 3D nose definition instead of looking flat after skin smoothing.
    n_nose_shaded = 0
    if nose_shade_strength > 0.01 and len(pol_idx) > 0:
        px_n = dx[pol_idx] / max(half_w, 1e-4)
        pk_n = k[pol_idx]
        py_n = xyz[pol_idx, 1]
        # Frontmost nose surface only (exclude deep interior splats)
        is_front_nose = py_n <= (face_y + 0.20 * S)
        # Subtle side-of-bridge shadow (gentle warm shading along one side of the nose bridge)
        w_bridge = (
            np.exp(-0.5 * ((px_n - 0.065) / 0.048) ** 2)
            * np.exp(-0.5 * ((pk_n - 0.70) / 0.14) ** 2)
            * 0.50
        )
        # Crisp little shadow right under the nose tip (gives clear frontal nose anchor!)
        w_tip_sh = (
            np.exp(-0.5 * (px_n / 0.075) ** 2)
            * np.exp(-0.5 * ((pk_n - 0.51) / 0.038) ** 2)
            * 1.00
        )
        w_nose = np.where(is_front_nose, np.clip((w_bridge + w_tip_sh) * nose_shade_strength, 0.0, 0.52), 0.0)
        m_ns = w_nose > 0.005
        if np.any(m_ns):
            # Warm anime skin shadow tint (clearly readable frontal nose definition without muddy grey)
            shadow_tint = np.array([0.80, 0.60, 0.52], dtype=np.float32)
            sh_col = np.clip(skin_ref * shadow_tint, 0.0, 1.0)
            t_idx = pol_idx[m_ns]
            wn = w_nose[m_ns][:, None]
            rgb_new[t_idx] = rgb_new[t_idx] * (1.0 - wn) + sh_col[None, :] * wn
            n_nose_shaded = int(m_ns.sum())

    # 5. Lightly suppress low-opacity edge dust around the lower face/jawline to eliminate side-profile stippling
    n_defringed = 0
    if defringe_face:
        m_fringe = in_face & (~in_eye_or_brow) & (k < 0.85) & (op < 0.18) & (op > 0.01)
        if np.any(m_fringe):
            out["opacity"][m_fringe] = -12.0
            n_defringed = int(m_fringe.sum())

    fdc_new = (np.clip(rgb_new, 0.0, 1.0) - 0.5) / SH_C0
    out["f_dc_0"], out["f_dc_1"], out["f_dc_2"] = fdc_new[:, 0], fdc_new[:, 1], fdc_new[:, 2]
    report = {
        "changed": True,
        "skin_ref_rgb": [round(float(v), 4) for v in skin_ref],
        "jaw_stain_cleaned": n_jaw_cleaned,
        "skin_splats_polished": n_mottle_cleaned,
        "nose_shaded": n_nose_shaded,
        "edge_fringe_removed": n_defringed,
    }
    return out, report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ply", required=True)
    ap.add_argument("--design-landmarks", required=True)
    ap.add_argument("--skeleton", default=None, help="Optional step2_skeleton.json for exact eye protection")
    ap.add_argument("--skin-strength", type=float, default=0.72, help="Face skin mottle smoothing strength (0..1)")
    ap.add_argument("--jaw-strength", type=float, default=0.88, help="Jawline/cheek dark-stain cleanup strength (0..1)")
    ap.add_argument("--nose-shade", type=float, default=0.42, help="Subtle anime nose bridge/under-tip shading strength (0..0.6)")
    ap.add_argument("--no-defringe", action="store_true", help="Disable low-opacity jawline dust suppression")
    ap.add_argument("--out-ply", required=True)
    args = ap.parse_args()

    d, _ = read_ply(args.ply)
    lm_marks = json.loads(Path(args.design_landmarks).read_text(encoding="utf-8"))["marks"]
    skel = json.loads(Path(args.skeleton).read_text(encoding="utf-8")) if args.skeleton and Path(args.skeleton).exists() else None

    out, rep = clean_face_skin(
        d, lm_marks, skel,
        skin_smooth_strength=args.skin_strength,
        jaw_stain_strength=args.jaw_strength,
        nose_shade_strength=args.nose_shade,
        defringe_face=not args.no_defringe,
    )
    write_ply(args.out_ply, out)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
