#!/usr/bin/env python3
"""Clean facial skin blemishes, mottled chromatic noise, and baked dark 2D-lineart jawline stains on a 3DGS PLY.

Strictly color-only (`f_dc_0..2` only — geometry `x/y/z`, covariance `rot/scale`, and `opacity` are NEVER touched).
Uses the character's CIE Lab skin model from Stage 1 `character_config.json` (`derived_skin_2d`)
with automatic cheek Lab fallback, so it works across any skin tone without hardcoded RGB thresholds.

Usage:
    python scripts/clean_face_skin.py --ply 02_gen/chosen.ply \
        --design-landmarks 01_input/landmarks.json \
        [--config character_config.json] \
        [--skeleton outputs/step2_skeleton.json] \
        --out-ply 03_body/body.ply
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_metrics import lab_skin_mask, resolve_skin_lab_model, rgb_to_lab  # noqa: E402
from ply_io import read_ply, write_ply  # noqa: E402

SH_C0 = 0.28209479177387814


def clean_face_skin(
    d: np.ndarray,
    lm_marks: dict,
    skel: dict | None = None,
    cfg: dict | None = None,
    *,
    skin_smooth_strength: float = 0.65,
    jaw_stain_strength: float = 0.80,
) -> tuple[np.ndarray, dict]:
    """Return a copy of structured PLY array `d` with cleaned facial skin & jawline stains (color-only)."""
    out = d.copy()
    xyz = np.column_stack([d["x"], d["y"], d["z"]]).astype(np.float32)
    fdc = np.column_stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]]).astype(np.float32)
    rgb = np.clip(0.5 + SH_C0 * fdc, 0.0, 1.0)
    op = 1.0 / (1.0 + np.exp(-np.clip(d["opacity"].astype(np.float32), -20.0, 20.0)))

    op_mask = op > 0.25
    if int(op_mask.sum()) < 100:
        return out, {"changed": False, "reason": "insufficient opaque splats"}

    zmin = float(np.percentile(xyz[op_mask, 2], 0.2))
    zmax = float(np.percentile(xyz[op_mask, 2], 99.8))
    H = max(zmax - zmin, 1e-4)
    xc_med = float(np.median(xyz[op_mask, 0]))

    t_eye = 0.5 * (float(lm_marks["eye_l"]["t"]) + float(lm_marks["eye_r"]["t"]))
    t_chin = float(lm_marks["chin"]["t"])
    z_eye = zmin + t_eye * H
    z_chin = zmin + t_chin * H
    S = max(z_eye - z_chin, 0.02 * H)

    if skel and "bones" in skel and "eye_L" in skel["bones"] and "eye_R" in skel["bones"]:
        scL = np.asarray(skel["bones"]["eye_L"]["meta"]["surface_center"], dtype=np.float32)
        scR = np.asarray(skel["bones"]["eye_R"]["meta"]["surface_center"], dtype=np.float32)
        face_cx = float(0.5 * (scL[0] + scR[0]))
        face_y = float(0.5 * (scL[1] + scR[1]))
        z_eye = float(0.5 * (scL[2] + scR[2]))
        d_eye = max(float(abs(scL[0] - scR[0])), 0.015 * H)
    else:
        face_cx = xc_med + 0.5 * (float(lm_marks["eye_l"]["x"]) + float(lm_marks["eye_r"]["x"])) * H
        d_eye = max(abs(float(lm_marks["eye_r"]["x"]) - float(lm_marks["eye_l"]["x"])) * H, 0.015 * H)
        m_ny = (
            (op > 0.30)
            & (np.abs(xyz[:, 0] - face_cx) < d_eye * 0.50)
            & (xyz[:, 2] > z_chin + 0.30 * S)
            & (xyz[:, 2] < z_eye)
        )
        face_y = float(np.percentile(xyz[m_ny, 1], 15)) if int(m_ny.sum()) >= 10 else float(np.percentile(xyz[:, 1], 10))
        scL = np.array([face_cx + 0.5 * d_eye, face_y, z_eye], dtype=np.float32)
        scR = np.array([face_cx - 0.5 * d_eye, face_y, z_eye], dtype=np.float32)

    S = max(z_eye - z_chin, 0.02 * H)
    half_w = max(d_eye * 1.15, S * 0.72)

    # 1. Resolve character-specific CIE Lab skin model (Stage 1 config preferred, cheek Lab fallback)
    m_cheek_zone = (
        (op > 0.30)
        & (np.abs(xyz[:, 0] - face_cx) < d_eye * 0.85)
        & (xyz[:, 2] >= z_chin + 0.25 * S)
        & (xyz[:, 2] <= z_eye - 0.22 * S)
        & (xyz[:, 1] <= face_y + 0.35 * S)
    )
    if int(m_cheek_zone.sum()) < 20:
        return out, {"changed": False, "reason": "insufficient cheek skin samples"}

    skin_model = resolve_skin_lab_model(cfg, rgb[m_cheek_zone])
    skin_lab = skin_model["median_lab"]
    skin_ref = (
        skin_model["median_rgb"].astype(np.float32)
        if skin_model["median_rgb"] is not None
        else np.median(rgb[m_cheek_zone], axis=0).astype(np.float32)
    )

    # Tapered face-oval region (narrower near chin so side hair/neck/collar are excluded)
    dx = xyz[:, 0] - face_cx
    k = (xyz[:, 2] - z_chin) / S
    u_lim = np.where(
        k < 0.72,
        0.46 + 0.54 * np.sqrt(np.clip(k / 0.72, 0.0, 1.0)),
        1.0,
    )
    in_face_xz = (k >= -0.05) & (k <= 1.25) & (np.abs(dx) <= half_w * u_lim * 1.15)
    in_face_y = (xyz[:, 1] >= face_y - 0.40 * S) & (xyz[:, 1] <= face_y + 0.95 * S)
    in_face = (op > 0.15) & in_face_xz & in_face_y
    face_idx = np.nonzero(in_face)[0]
    if len(face_idx) < 30:
        return out, {"changed": False, "reason": "insufficient splats in face region"}

    lab_face = rgb_to_lab(rgb[face_idx])
    dL_face = lab_face[:, 0] - skin_lab[0]
    dAB_face = np.hypot(lab_face[:, 1] - skin_lab[1], lab_face[:, 2] - skin_lab[2])

    # Protect eyes (eyeballs, lashes, eyelids) and eyebrows strictly
    d_eye_L = np.hypot((xyz[face_idx, 0] - scL[0]) / max(d_eye * 0.42, 1e-4), (xyz[face_idx, 2] - scL[2]) / max(S * 0.22, 1e-4))
    d_eye_R = np.hypot((xyz[face_idx, 0] - scR[0]) / max(d_eye * 0.42, 1e-4), (xyz[face_idx, 2] - scR[2]) / max(S * 0.22, 1e-4))
    in_eye_or_brow = (
        (d_eye_L < 1.05)
        | (d_eye_R < 1.05)
        | ((k[face_idx] >= 0.90) & (k[face_idx] <= 1.28) & (np.abs(dx[face_idx]) < d_eye * 0.95) & (dL_face < -skin_model["l_tol"] * 0.75))
    )

    # Identify clean facial skin splats in CIE Lab space to build a local 3D skin-shell reference
    is_clean_local = (~in_eye_or_brow) & lab_skin_mask(lab_face, skin_model, l_scale=0.95, ab_scale=0.95)
    if int(is_clean_local.sum()) < 30:
        return out, {"changed": False, "reason": "insufficient clean Lab face skin shell"}

    clean_idx = face_idx[is_clean_local]
    skin_tree = cKDTree(xyz[clean_idx])
    skin_pts_rgb = rgb[clean_idx]

    rgb_new = rgb.copy()
    n_jaw_cleaned = 0
    n_mottle_cleaned = 0

    # 2. Clean dark 2D-lineart stains baked onto cheek/jaw edges (preserving chin-to-neck shadow: k >= 0.06)
    if jaw_stain_strength > 0.01:
        in_lower = (
            (~in_eye_or_brow)
            & (k[face_idx] >= 0.06)
            & (k[face_idx] <= 0.70)
            & (xyz[face_idx, 1] <= face_y + 0.85 * S)
        )
        is_stain = in_lower & ((dL_face < -skin_model["l_tol"] * 0.85) | (dAB_face > skin_model["ab_tol"] * 1.15))
        cand_jaw = face_idx[is_stain]
        if len(cand_jaw) > 0:
            dists_j, idx_j = skin_tree.query(xyz[cand_jaw], k=min(8, len(skin_pts_rgb)))
            if dists_j.ndim == 1:
                dists_j = dists_j[:, None]
                idx_j = idx_j[:, None]
            d_nearest = dists_j[:, 0]
            on_skin_shell = d_nearest < (0.14 * S)
            c_idx = cand_jaw[on_skin_shell]
            if len(c_idx) > 0:
                w_idw = 1.0 / np.maximum(dists_j[on_skin_shell], 1e-4)
                w_idw /= w_idw.sum(axis=1, keepdims=True)
                local_clean = np.sum(w_idw[:, :, None] * skin_pts_rgb[idx_j[on_skin_shell]], axis=1).astype(np.float32)
                w_prox = 1.0 - np.clip(d_nearest[on_skin_shell] / (0.14 * S), 0.0, 1.0)
                w_blend = np.clip(jaw_stain_strength * (0.45 + 0.35 * w_prox), 0.0, 0.70)
                rgb_new[c_idx] = rgb_new[c_idx] * (1.0 - w_blend[:, None]) + local_clean * w_blend[:, None]
                n_jaw_cleaned = int(len(c_idx))

    # 3. Luminance-preserving chromatic mottle cleanup (preserves natural 3D nose/cheek/jaw shading)
    if skin_smooth_strength > 0.01:
        is_polish_local = (~in_eye_or_brow) & lab_skin_mask(lab_face, skin_model, l_scale=1.45, ab_scale=1.45)
        pol_idx = face_idx[is_polish_local]
        if len(pol_idx) > 0:
            dists_p, idx_p = skin_tree.query(xyz[pol_idx], k=min(12, len(skin_pts_rgb)))
            if dists_p.ndim == 1:
                dists_p = dists_p[:, None]
                idx_p = idx_p[:, None]
            w_idw = 1.0 / np.maximum(dists_p, 1e-4)
            w_idw /= w_idw.sum(axis=1, keepdims=True)
            local_skin = np.sum(w_idw[:, :, None] * skin_pts_rgb[idx_p], axis=1).astype(np.float32)

            cur_rgb = rgb_new[pol_idx]
            cur_lum = (0.299 * cur_rgb[:, 0] + 0.587 * cur_rgb[:, 1] + 0.114 * cur_rgb[:, 2])[:, None]
            loc_lum = np.maximum((0.299 * local_skin[:, 0] + 0.587 * local_skin[:, 1] + 0.114 * local_skin[:, 2])[:, None], 1e-4)
            # Keep 85% of natural luminance variation so 3D shading is never flattened
            lum_ratio = np.clip(cur_lum / loc_lum, 0.78, 1.12)
            clean_target = np.clip((0.25 * skin_ref[None, :] + 0.75 * local_skin) * (0.15 + 0.85 * lum_ratio), 0.0, 1.0)

            dev = np.linalg.norm(cur_rgb - clean_target, axis=1)
            w_pol = np.clip(skin_smooth_strength * np.clip(dev / 0.09, 0.0, 1.0), 0.0, 0.65)
            rgb_new[pol_idx] = cur_rgb * (1.0 - w_pol[:, None]) + clean_target * w_pol[:, None]
            n_mottle_cleaned = int(len(pol_idx))

    fdc_new = (np.clip(rgb_new, 0.0, 1.0) - 0.5) / SH_C0
    out["f_dc_0"], out["f_dc_1"], out["f_dc_2"] = fdc_new[:, 0], fdc_new[:, 1], fdc_new[:, 2]
    report = {
        "changed": True,
        "skin_model_source": skin_model["source"],
        "skin_median_lab": [round(float(v), 2) for v in skin_lab],
        "jaw_stain_cleaned": n_jaw_cleaned,
        "skin_splats_polished": n_mottle_cleaned,
    }
    return out, report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ply", required=True)
    ap.add_argument("--design-landmarks", required=True)
    ap.add_argument("--config", default=None, help="Optional character_config.json (reads derived_skin_2d)")
    ap.add_argument("--skeleton", default=None, help="Optional step2_skeleton.json for exact eye protection")
    ap.add_argument("--skin-strength", type=float, default=0.65, help="Face skin mottle smoothing strength (0..1)")
    ap.add_argument("--jaw-strength", type=float, default=0.80, help="Jawline/cheek dark-stain cleanup strength (0..1)")
    ap.add_argument("--out-ply", required=True)
    args = ap.parse_args()

    d, _ = read_ply(args.ply)
    lm_marks = json.loads(Path(args.design_landmarks).read_text(encoding="utf-8"))["marks"]
    skel = json.loads(Path(args.skeleton).read_text(encoding="utf-8")) if args.skeleton and Path(args.skeleton).exists() else None
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config and Path(args.config).exists() else None

    out, rep = clean_face_skin(
        d, lm_marks, skel, cfg,
        skin_smooth_strength=args.skin_strength,
        jaw_stain_strength=args.jaw_strength,
    )
    write_ply(args.out_ply, out)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
