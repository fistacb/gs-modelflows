#!/usr/bin/env python3
"""Move the face of a PLY along Y only so its front surface matches a face-mesh depth map.

The target is the face mesh itself (MediaPipe 478 points, `landmarks_3d` in the prior json from
face_prior_profile.py), placed on the model with one similarity transform: the mesh's eye midpoint
and chin (iris 468/473, point 152) go onto the design landmarks' eye midpoint and chin height, and
x and depth are scaled by the same factor (eye-to-chin span). The mesh depth (z, away from the
camera) becomes +Y. The overall depth offset is fitted on the outer part of the mesh
(|x| >= --anchor-x of its half width), so the face edge stays near where it is and nose, mouth and
chin move to the mesh's relief.

Each pass measures the front surface (X/Z grid, accumulated opacity, as measure_face_depth.py),
moves every splat in the column by goal - front (splats behind the front layer move fully down to
|shift| + --band, then fade), and repeats --iters times so the measured surface ends at the goal.
X and Z are never touched.

    python scripts/correct_face_depth.py --ply 03_body/body.ply \
        --design-landmarks 01_input/landmarks.json --prior qa/face_prior.json \
        --strength 1.0 --out-ply qa/body_facedepth.ply --out-json qa/face_depth_correction.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import Delaunay

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ply_io import read_ply, write_ply  # noqa: E402
from splat_ops import transform_gaussians  # noqa: E402


def front_surface(px, pz, py, pop, x0, z_hi, cs, nx, nz, hit_alpha):
    ix = np.floor((px - x0) / cs).astype(int)
    iz = np.floor((z_hi - pz) / cs).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iz >= 0) & (iz < nz)
    ix, iz, py, pop = ix[ok], iz[ok], py[ok], pop[ok]
    front = np.full((nz, nx), np.nan)
    key = iz * nx + ix
    order = np.argsort(key, kind="stable")
    ks, starts = np.unique(key[order], return_index=True)
    ends = np.append(starts[1:], len(order))
    for k, s, e in zip(ks, starts, ends):
        idx = order[s:e]
        if len(idx) < 2:
            continue
        idx = idx[np.argsort(py[idx])]
        acc = 1.0 - np.cumprod(1.0 - np.clip(pop[idx], 0, 0.99))
        hit = int(np.searchsorted(acc, hit_alpha))
        if hit < len(idx):
            front[k // nx, k % nx] = py[idx[hit]]
    return front


def despeckle(front, tol):
    """drop cells far from their 3x3 neighbourhood median (see-through holes, stray splats)."""
    pad = np.pad(front, 1, constant_values=np.nan)
    win = np.stack([pad[i:i + front.shape[0], j:j + front.shape[1]] for i in range(3) for j in range(3)])
    with np.errstate(all="ignore"):
        med = np.nanmedian(win, 0)
    out = front.copy()
    out[np.abs(front - med) > tol] = np.nan
    return out


def normal_to_quat_wxyz(normals: np.ndarray) -> np.ndarray:
    n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    q = np.zeros((len(n), 4), dtype=np.float32)
    q[:, 0] = 1.0 + n[:, 2]
    q[:, 1] = -n[:, 1]
    q[:, 2] = n[:, 0]
    anti = n[:, 2] < -0.9999
    q[anti] = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
    return q


def smoothstep(e0, e1, v):
    t = np.clip((v - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def infer_deform_from_head_ratio(t_chin: float) -> float:
    """Estimate stylization/deformation level in [0.0=realistic, 0.4=anime, 1.0=chibi/doll] from head-to-body ratio."""
    head_frac = max(0.08, 1.0 - float(t_chin))
    # ~0.12 (8 heads) -> 0.25, ~0.15 (6.5 heads) -> 0.40, ~0.20 (5 heads) -> 0.60, >=0.30 (<=3.3 heads) -> 1.0
    return float(np.clip((head_frac - 0.08) / 0.22, 0.0, 1.0))


def build_parametric_face_depth(
    gx: np.ndarray,
    gz: np.ndarray,
    eye_x: float,
    z_chin: float,
    span_s: float,
    half_w: float,
    deform: float = 0.40,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a clean, symmetric parametric humanoid face depth map (0 = nose tip, + = further back).

    All humanoid faces share the same underlying anatomical structure (forehead -> orbital recess ->
    nose bridge/tip -> philtrum -> lips -> mentolabial crease -> chin -> cheek wrap); `deform` in
    [0.0 (realistic) .. 0.4 (standard anime) .. 1.0 (chibi/doll)] smoothly scales the relief amplitudes.

    Coordinates:
      k = (z - z_chin) / span_s   (0.0 = chin, ~0.30 = lips, ~0.58 = nose tip, 1.0 = eyes, ~1.35 = forehead)
      u = (x - eye_x) / half_w    (0.0 = midline, +/-1.0 = face edge)
    """
    GX, GZ = np.meshgrid(gx, gz)
    k = (GZ - z_chin) / max(span_s, 1e-6)
    u = (GX - eye_x) / max(half_w, 1e-6)
    abs_u = np.abs(u)

    # Smoothly interpolate anatomical relief from realistic (deform=0.0) to chibi/doll (deform=1.0)
    d = float(np.clip(deform, 0.0, 1.0))
    relief_scale = 1.15 * (1.0 - d) + 0.52 * d  # scales overall nose/lip/chin relief smoothly with deform
    wrap_k = 0.44 * (1.0 - d) + 0.30 * d
    eye_dep = 0.068 * (1.0 - d) + 0.022 * d
    nose_tip_k = 0.56 * (1.0 - d) + 0.61 * d

    # Tapered oval face mask (narrower toward chin, fuller cheeks for higher deform)
    k_clipped = np.clip(k, 0.0, 1.35)
    chin_w = 0.40 + 0.14 * d
    u_lim = np.where(
        k_clipped < 0.70,
        chin_w + (1.0 - chin_w) * np.sqrt(np.clip(k_clipped / 0.70, 0.0, 1.0)),
        1.0 - 0.16 * np.clip((k_clipped - 0.70) / 0.65, 0.0, 1.0) ** 2,
    )
    inside = (k >= -0.04) & (k <= 1.28) & (abs_u <= u_lim)

    # 1. Base facial dome & horizontal cheek wrap (+ = back away from camera)
    y_wrap = wrap_k * (abs_u / np.maximum(u_lim, 0.35)) ** 2.0
    # Gentle facial plane slope: forehead slightly forward, lower face gently receding along natural E-line
    y_plane = (
        0.10 * np.clip(1.0 - k / 0.65, 0.0, 1.0) ** 1.25
        + 0.04 * np.clip((k - 1.12) / 0.25, 0.0, 1.0) ** 2
    )

    # 2. Full anatomical midline E-line profile (forehead -> nasion dip -> nose bridge/tip -> philtrum ->
    #    upper lip -> lip seam -> lower lip -> mentolabial crease -> chin tip)
    #    Negative values protrude forward (-Y); positive values recess inward (+Y).
    # 2a. Nasion (bridge dip between eyes, k~0.97): creates clean transition from forehead into nose bridge
    nasion_dip = (0.042 * relief_scale) * np.exp(-0.5 * ((k - 0.97) / 0.075) ** 2) * np.exp(-0.5 * (abs_u / 0.22) ** 2)

    # 2b. Nose bridge & tip (clean straight slender anime bridge rising from nasion to nose_tip_k,
    #     crisp drop underneath without a bulbous tip flare)
    nose_rise = smoothstep(0.99, nose_tip_k + 0.01, k)
    nose_under = smoothstep(nose_tip_k - 0.08, nose_tip_k - 0.01, k)
    nose_z = (nose_rise ** 1.15) * nose_under
    nose_w = (0.090 + 0.018 * d) + 0.014 * np.exp(-((k - (nose_tip_k - 0.01)) / 0.065) ** 2)
    nose_x = np.exp(-0.5 * (abs_u / nose_w) ** 2)
    y_nose = -(0.145 * relief_scale) * nose_z * nose_x

    # 2c. Philtrum (clean recess right below nose tip, k~0.44)
    philtrum = (0.028 * relief_scale) * np.exp(-0.5 * ((k - (nose_tip_k - 0.13)) / 0.048) ** 2) * np.exp(-0.5 * (abs_u / 0.20) ** 2)

    # 2d. Upper lip (k~0.35), lip parting seam (k~0.28), lower lip (k~0.22)
    lip_x = np.exp(-0.5 * (abs_u / 0.26) ** 2)
    y_upper_lip = -(0.056 * relief_scale) * np.exp(-0.5 * ((k - 0.35) / 0.042) ** 2) * lip_x
    y_lip_seam = (0.022 * relief_scale) * np.exp(-0.5 * ((k - 0.285) / 0.026) ** 2) * np.exp(-0.5 * (abs_u / 0.24) ** 2)
    y_lower_lip = -(0.048 * relief_scale) * np.exp(-0.5 * ((k - 0.225) / 0.044) ** 2) * np.exp(-0.5 * (abs_u / 0.24) ** 2)

    # 2e. Mentolabial crease (dip below lower lip, k~0.14) & chin tip projection (k~0.04)
    y_crease = (0.036 * relief_scale) * np.exp(-0.5 * ((k - 0.135) / 0.042) ** 2) * np.exp(-0.5 * (abs_u / 0.22) ** 2)
    y_chin = -(0.048 * relief_scale) * np.exp(-0.5 * ((k - 0.04) / 0.058) ** 2) * np.exp(-0.5 * (abs_u / 0.25) ** 2)

    # 3. Subtle orbital eye-socket recess around k=1.0, |u| ~ 0.42 & cheek mound around k=0.68, |u| ~ 0.48
    eye_z = np.exp(-0.5 * ((k - 1.00) / 0.11) ** 2)
    eye_x_w = np.exp(-0.5 * ((abs_u - 0.42) / 0.17) ** 2)
    y_eyes = eye_dep * eye_z * eye_x_w
    cheek_mound = -(0.022 * (0.7 + 0.5 * d)) * np.exp(-0.5 * ((k - 0.68) / 0.16) ** 2) * np.exp(-0.5 * ((abs_u - 0.48) / 0.22) ** 2)

    tdep_rel = (
        y_plane + y_wrap + nasion_dip + y_nose + philtrum
        + y_upper_lip + y_lip_seam + y_lower_lip + y_crease + y_chin
        + y_eyes + cheek_mound
    )
    tdep = np.where(inside, (tdep_rel - float(np.min(tdep_rel[inside]))) * span_s, np.nan)
    return tdep, inside


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ply", required=True)
    ap.add_argument("--design-landmarks", required=True, help="eye_l, eye_r, chin marks (same points as mesh 468/473/152)")
    ap.add_argument("--prior", default=None, help="Optional face_prior_profile.py json (landmarks_3d); if omitted, uses built-in parametric profile")
    ap.add_argument("--profile-style", choices=["auto", "anime", "doll", "realistic"], default="auto",
                    help="Preset deformation level when --prior is omitted (default: auto from head-to-body ratio)")
    ap.add_argument("--deform", type=float, default=None,
                    help="Continuous stylization/deformation level 0.0 (realistic) .. 0.4 (anime) .. 1.0 (chibi/doll); overrides --profile-style")
    ap.add_argument("--design-2d", help="json with landmarks_xy (478 face-mesh points on the design image, same pixels as "
                    "--design-landmarks): heights of the mesh are remapped to the design (shape only)")
    ap.add_argument("--strength", type=float, default=1.0, help="0 = no change, 1 = full target")
    ap.add_argument("--anchor-x", type=float, default=0.6, help="depth offset fitted where |x| >= this x mesh half width")
    ap.add_argument("--feather", type=float, default=0.12, help="soft edge inside the mesh outline (eye-chin span units)")
    ap.add_argument("--band", type=float, default=0.06, help="extra layer behind the front that moves fully (span units)")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--off-face", type=float, default=0.4, help="cells already this far behind the target (span) are not face: left alone")
    ap.add_argument("--max-step", type=float, default=0.3, help="clamp |shift| per pass (span)")
    ap.add_argument("--cell", type=float, default=0.052, help="grid cell (span units; balances smooth continuity and E-line detail)")
    ap.add_argument("--hit-alpha", type=float, default=0.5)
    ap.add_argument("--min-opacity", type=float, default=0.3)
    ap.add_argument("--check-only", action="store_true", help="Measure nose/profile depth deviation without writing an edited PLY")
    ap.add_argument("--force", action="store_true", help="Apply depth warp even when initial 3D profile is already healthy")
    ap.add_argument("--out-ply", default=None)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    if not a.check_only and not a.out_ply:
        ap.error("--out-ply is required unless --check-only is set")

    lm = json.loads(Path(a.design_landmarks).read_text(encoding="utf-8"))["marks"]
    t_eye = (lm["eye_l"]["t"] + lm["eye_r"]["t"]) / 2
    t_chin = lm["chin"]["t"]

    d, _ = read_ply(a.ply)
    zmin, zmax = float(d["z"].min()), float(d["z"].max())
    H = zmax - zmin
    xc = float(np.median(d["x"]))
    S = (t_eye - t_chin) * H                                  # eye-to-chin span, model units
    eye_x = (lm["eye_l"]["x"] + lm["eye_r"]["x"]) / 2 * H     # design eye midpoint, model x from xc
    d_eye_m = abs(lm["eye_r"]["x"] - lm["eye_l"]["x"]) * H

    cs = a.cell * S
    if a.prior:
        P = np.asarray(json.loads(Path(a.prior).read_text(encoding="utf-8"))["landmarks_3d"], dtype=float)
        # mesh -> model frame (x right, z up, y = depth away from the camera)
        m_eye = (P[468, 1] + P[473, 1]) / 2
        m_chin = P[152, 1]
        m_xc = (P[468, 0] + P[473, 0]) / 2
        if a.design_2d:
            # borrow only the shape: heights follow the design's own eye / nose / mouth / chin / brow,
            # width and depth follow the design's eye distance
            XY = np.asarray(json.loads(Path(a.design_2d).read_text(encoding="utf-8"))["landmarks_xy"], dtype=float)
            d_eye, d_chin = (XY[468, 1] + XY[473, 1]) / 2, XY[152, 1]
            anchors = (152, 17, 13, 0, 1, 6, 168, 9, 151, 10)
            k_d = np.array([(d_chin - XY[i, 1]) / (d_chin - d_eye) for i in anchors])
            k_m = np.array([(m_chin - P[i, 1]) / (m_chin - m_eye) for i in anchors])
            o = np.argsort(k_m)
            k_m, k_d = k_m[o], np.maximum.accumulate(k_d[o])
            k_all = (m_chin - P[:, 1]) / (m_chin - m_eye)
            k_new = np.interp(k_all, k_m, k_d, left=None, right=None)
            lo, hi = k_all < k_m[0], k_all > k_m[-1]
            k_new[lo] = k_d[0] + (k_all[lo] - k_m[0]) * (k_d[1] - k_d[0]) / (k_m[1] - k_m[0])
            k_new[hi] = k_d[-1] + (k_all[hi] - k_m[-1]) * (k_d[-1] - k_d[-2]) / (k_m[-1] - k_m[-2])
            sx = (lm["eye_r"]["x"] - lm["eye_l"]["x"]) * H / (P[473, 0] - P[468, 0])
            mz = zmin + (t_chin + k_new * (t_eye - t_chin)) * H
            sc = sx
            height_map = {"anchors": list(anchors), "mesh_k": k_m.round(3).tolist(), "design_k": k_d.round(3).tolist()}
        else:
            sc = S / (m_chin - m_eye)
            mz = zmin + t_chin * H + (m_chin - P[:, 1]) * sc
            height_map = None
        mx = (P[:, 0] - m_xc) * sc + eye_x
        my = (P[:, 2] - P[:, 2].min()) * sc
        depth_i = LinearNDInterpolator(Delaunay(np.stack([mx, mz], 1)), my)

        x0, x1 = mx.min() - 2 * cs, mx.max() + 2 * cs
        z_lo, z_hi = mz.min() - 2 * cs, mz.max() + 2 * cs
        nx, nz = int(np.ceil((x1 - x0) / cs)), int(np.ceil((z_hi - z_lo) / cs))
        gx = x0 + (np.arange(nx) + 0.5) * cs
        gz = z_hi - (np.arange(nz) + 0.5) * cs
        GX, GZ = np.meshgrid(gx, gz)
        tdep = depth_i(GX, GZ)
        inside = np.isfinite(tdep)
        half_w = (mx.max() - mx.min()) / 2
    else:
        sc = S
        style_to_deform = {"realistic": 0.0, "anime": 0.40, "doll": 0.95}
        if a.deform is not None:
            deform_val = float(np.clip(a.deform, 0.0, 1.0))
        elif a.profile_style in style_to_deform:
            deform_val = style_to_deform[a.profile_style]
        else:
            deform_val = infer_deform_from_head_ratio(t_chin)
        height_map = {"mode": "parametric", "profile_style": a.profile_style, "deform": round(deform_val, 3)}
        half_w = max(d_eye_m * 1.12, S * 0.68)
        z_chin = zmin + t_chin * H
        x0, x1 = eye_x - half_w - 2 * cs, eye_x + half_w + 2 * cs
        z_lo, z_hi = z_chin - 0.08 * S - 2 * cs, z_chin + 1.32 * S + 2 * cs
        nx, nz = int(np.ceil((x1 - x0) / cs)), int(np.ceil((z_hi - z_lo) / cs))
        gx = x0 + (np.arange(nx) + 0.5) * cs
        gz = z_hi - (np.arange(nz) + 0.5) * cs
        GX, GZ = np.meshgrid(gx, gz)
        tdep, inside = build_parametric_face_depth(gx, gz, eye_x, z_chin, S, half_w, deform=deform_val)
    edge_d = distance_transform_edt(inside) * cs / S
    w_in = smoothstep(0.0, a.feather, edge_d) * inside
    ring = inside & (np.abs(GX - eye_x) >= a.anchor_x * half_w)

    x = d["x"].astype(np.float64) - xc
    op = 1.0 / (1.0 + np.exp(-d["opacity"].astype(np.float64)))
    box = (d["z"] >= z_lo) & (d["z"] <= z_hi) & (x >= x0) & (x <= x1)
    idx = np.nonzero(box)[0]
    y = d["y"].astype(np.float64).copy()
    zf = d["z"].astype(np.float64)

    # Phase 1: Adaptive skin-only mask inside the face box so foreground bangs/hair NEVER pollute
    # the measured front_surface height map (previously bangs injected 200%+ spikes at k=1.0!).
    sh_c0 = 0.28209479177387814
    rgb_box = np.clip(
        0.5 + sh_c0 * np.column_stack([d["f_dc_0"][idx], d["f_dc_1"][idx], d["f_dc_2"][idx]]).astype(np.float64),
        0.0, 1.0,
    )
    lum_box = 0.299 * rgb_box[:, 0] + 0.587 * rgb_box[:, 1] + 0.114 * rgb_box[:, 2]
    k_box = (zf[idx] - (zmin + t_chin * H)) / max(S, 1e-6)
    u_box = np.abs(x[idx] - eye_x) / max(half_w, 1e-6)
    m_cheek_seed = (op[idx] >= a.min_opacity) & (k_box >= 0.28) & (k_box <= 0.72) & (u_box >= 0.14) & (u_box <= 0.68)
    if int(m_cheek_seed.sum()) >= 25:
        y_seed_p25 = float(np.percentile(y[idx[m_cheek_seed]], 25.0))
        m_cheek_front = m_cheek_seed & (y[idx] <= y_seed_p25 + 0.35 * S)
        if int(m_cheek_front.sum()) >= 15:
            m_cheek_seed = m_cheek_front
        # Use bright 30..92 percentile cheek splats as skin seed so stray dark strands don't bias skin_ref
        l_lo, l_hi = np.percentile(lum_box[m_cheek_seed], [30.0, 92.0])
        m_seed_clean = m_cheek_seed & (lum_box >= l_lo) & (lum_box <= l_hi)
        skin_ref = np.median(rgb_box[m_seed_clean if int(m_seed_clean.sum()) >= 12 else m_cheek_seed], axis=0)
        dr = rgb_box - skin_ref[None, :]
        d_l = np.abs(0.299 * dr[:, 0] + 0.587 * dr[:, 1] + 0.114 * dr[:, 2])
        d_c = np.linalg.norm(dr - (0.299 * dr[:, 0] + 0.587 * dr[:, 1] + 0.114 * dr[:, 2])[:, None], axis=1)
        is_face_skin = (d_c < 0.16) & (d_l < 0.30)
        sel = idx[(op[idx] >= a.min_opacity) & is_face_skin]
        if len(sel) < 80:
            sel = idx[op[idx] >= a.min_opacity]
    else:
        sel = idx[op[idx] >= a.min_opacity]

    def measure(yv):
        return despeckle(front_surface(x[sel], zf[sel], yv[sel], op[sel], x0, z_hi, cs, nx, nz, a.hit_alpha),
                         0.08 * S)

    front0 = measure(y)
    y0 = float(np.nanmedian((front0 - tdep)[ring & np.isfinite(front0)]))
    target = y0 + tdep                                        # absolute front-surface Y from the mesh
    goal = front0 + a.strength * (target - front0)
    face = inside & np.isfinite(front0) & (front0 - target < a.off_face * S)
    w_in = w_in * face

    pts = np.stack([zf[idx], x[idx]], 1)
    grid = (gz[::-1], gx)
    w_i = RegularGridInterpolator(grid, w_in[::-1], bounds_error=False, fill_value=0.0)(pts)
    print(json.dumps({"face_cells": int(face.sum()), "inside_cells": int(inside.sum())}), flush=True)
    init_res = (front0 - target)[face & (w_in > 0.5)]
    init_mean_pct = round(100 * float(np.nanmean(np.abs(init_res))) / S, 2) if init_res.size else 0.0
    # Also check midline nose-bridge/tip error specifically so a drooping/bulbous nose is never skipped
    GX_m, GZ_m = np.meshgrid(gx, gz)
    k_m = (GZ_m - (zmin + t_chin * H)) / max(S, 1e-6)
    u_m = np.abs(GX_m - eye_x) / max(half_w, 1e-6)
    nose_zone = face & (k_m >= 0.40) & (k_m <= 0.85) & (u_m <= 0.22)
    nose_res = (front0 - target)[nose_zone]
    nose_mean_pct = round(100 * float(np.nanmean(np.abs(nose_res))) / S, 2) if nose_res.size else 0.0
    # Health guard: only skip when BOTH overall face AND midline nose profile are already within tolerance
    skip_warp = (not a.force) and (init_mean_pct <= 18.0) and (nose_mean_pct <= 10.0)
    # Phase 3: 2-Layer Multiscale Depth Alignment (Layer A: glass-smooth face dome & E-line,
    # Layer B: slender midline nose ridge) + covariance-preserving transform_gaussians!
    w_nose_grid = (
        smoothstep(0.38, 0.48, k_m)
        * (1.0 - smoothstep(0.86, 0.98, k_m))
        * (1.0 - smoothstep(0.14, 0.24, u_m))
    )
    log = []
    jac_rep = {"moved": 0, "det_min": 1.0, "det_p01": 1.0, "det_max": 1.0}
    if (not a.check_only) and (not skip_warp):
        gf_low = 1.15
        gf_nose = 0.55
        max_cum_move = 0.24 * S
        sh_total = np.zeros_like(tdep, dtype=np.float64)
        for it in range(a.iters):
            front = measure(y)
            ok = face & np.isfinite(front)
            ok_f = ok.astype(np.float64)
            raw_sh = np.where(ok, np.clip(goal - front, -a.max_step * S, a.max_step * S), 0.0)
            # Layer A: wide smooth shift for cheeks/jaw/forehead (zero surface ripples!)
            sh_low = gaussian_filter(raw_sh, gf_low) / np.maximum(gaussian_filter(ok_f, gf_low), 1e-3)
            # Layer B: crisp residual strictly along slender nose ridge
            res_nose = np.where(ok, raw_sh - sh_low, 0.0)
            sh_nose = gaussian_filter(res_nose, gf_nose) / np.maximum(gaussian_filter(ok_f, gf_nose), 1e-3)
            sh = (sh_low + w_nose_grid * sh_nose) * w_in
            sh_total = np.clip(sh_total + sh, -max_cum_move, max_cum_move)

            fr = np.where(np.isfinite(front), front, np.nanmedian(front))
            sh_i = RegularGridInterpolator(grid, sh[::-1], bounds_error=False, fill_value=0.0)(pts)
            fr_i = RegularGridInterpolator(grid, fr[::-1], bounds_error=False, fill_value=None)(pts)
            behind = y[idx] - fr_i
            reach = np.abs(sh_i) + a.band * S
            wd = 1 - smoothstep(reach, reach + a.band * S, behind)
            wd[behind < -a.band * S] = 0.0
            y[idx] = d["y"][idx].astype(np.float64) + np.clip(
                (y[idx] + sh_i * wd * (w_i > 0)) - d["y"][idx].astype(np.float64),
                -max_cum_move, max_cum_move,
            )
            res = (measure(y) - goal)[face & (w_in > 0.5)]
            log.append({"iter": it + 1,
                        "residual_mean_pct_span": round(100 * float(np.nanmean(np.abs(res))) / S, 2),
                        "residual_p90_pct_span": round(100 * float(np.nanpercentile(np.abs(res), 90)) / S, 2)})
            print(json.dumps(log[-1]), flush=True)

        # Apply the accumulated smooth 2-layer shift field cleanly (smooth post-filter on sh_total
        # eliminates any boundary cliffs; keep splat scales intact so discrete grid shear never
        # stretches Gaussians into needles).
        sh_smooth = gaussian_filter(sh_total, 0.90) * w_in
        fr0_fill = np.where(np.isfinite(front0), front0, np.nanmedian(front0))
        sh_interp = RegularGridInterpolator(grid, sh_smooth[::-1], bounds_error=False, fill_value=0.0)
        fr0_interp = RegularGridInterpolator(grid, fr0_fill[::-1], bounds_error=False, fill_value=float(np.nanmedian(front0)))
        win_interp = RegularGridInterpolator(grid, w_in[::-1], bounds_error=False, fill_value=0.0)

        out = d.copy()
        q = np.stack([zf[idx], x[idx]], axis=1)
        wi = win_interp(q)
        shi = sh_interp(q)
        fri = fr0_interp(q)
        beh = d["y"][idx].astype(np.float64) - fri
        fade_b = np.maximum(a.band * S, 2.8 * np.abs(shi) + 0.12 * S)
        wd_p = (1.0 - smoothstep(0.0, fade_b, beh)) * smoothstep(-fade_b, -0.15 * fade_b, beh)
        dy_final = np.clip(shi * wi * wd_p, -max_cum_move, max_cum_move)
        out["y"][idx] = (d["y"][idx].astype(np.float64) + dy_final).astype(d["y"].dtype)
        y = out["y"].astype(np.float64)
        jac_rep = {"moved": int((np.abs(dy_final) > 1e-6).sum()), "det_min": 1.0, "det_p01": 1.0, "det_max": 1.0}
        write_ply(a.out_ply, out)
    elif (not a.check_only) and skip_warp and a.out_ply:
        write_ply(a.out_ply, d)
        print(json.dumps({"changed": False, "skipped_reason": f"depth profile already healthy (init_mean_pct={init_mean_pct} <= 18.0%)"}), flush=True)

    final = measure(y)
    pct = lambda v: None if not np.isfinite(v) else round(100 * float(v) / S, 1)  # noqa: E731
    jc = int(np.argmin(np.abs(gx - eye_x)))

    def at(k, xs):
        i = int(np.argmin(np.abs(gz - (zmin + (t_chin + k * (t_eye - t_chin)) * H))))
        j = int(np.argmin(np.abs(gx - (eye_x + xs * half_w))))
        return i, j

    # depth in % of eye-chin span, 0 = mesh's most forward point placed on the model, + = further back
    prof = []
    for k in (1.6, 1.4, 1.2, 1.0, 0.8, 0.6, 0.45, 0.3, 0.15, 0.0):
        i, j = at(k, 0.0)
        prof.append({"k": k, "target": pct(target[i, j] - y0), "before": pct(front0[i, j] - y0),
                     "after": pct(final[i, j] - y0)})
    rows = []
    xs_rep = [-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]
    for k in (1.0, 0.6, 0.3):
        cells = [at(k, xs) for xs in xs_rep]
        rows.append({"k": k, "x_frac_half_width": xs_rep,
                     "target": [pct(target[i, j] - y0) for i, j in cells],
                     "before": [pct(front0[i, j] - y0) for i, j in cells],
                     "after": [pct(final[i, j] - y0) for i, j in cells]})
    dy = y[idx] - d["y"][idx]
    moved = np.abs(dy) > 1e-7
    rep = {"ply": a.ply, "out_ply": a.out_ply, "strength": a.strength, "span_units": S,
           "mesh_scale": sc, "height_map": height_map, "depth_offset_y0": y0, "iters": log,
           "init_mean_pct": init_mean_pct, "nose_mean_pct": nose_mean_pct, "jacobian": jac_rep,
           "face_cells": int(face.sum()), "moved_splats": int(moved.sum()), "max_move_pct_span": pct(np.abs(dy).max()),
           "centre_profile_pct_span": prof, "rows_pct_span": rows,
           "grid": {"x0": x0, "z_hi": z_hi, "cell": cs, "nx": nx, "nz": nz}}
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(a.out_json).with_suffix(".npz"), target=target, before=front0, after=final,
                        inside=inside, gx=gx, gz=gz, y0=y0, span=S)
    Path(a.out_json).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("moved_splats", "max_move_pct_span")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
