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
    nose_h = 0.195 * (1.0 - d) + 0.095 * d
    wrap_k = 0.44 * (1.0 - d) + 0.30 * d
    mouth_h = 0.042 * (1.0 - d) + 0.020 * d
    chin_rec = 0.16 * (1.0 - d) + 0.11 * d
    eye_dep = 0.065 * (1.0 - d) + 0.020 * d
    nose_tip_k = 0.57 * (1.0 - d) + 0.62 * d  # chibi noses sit slightly higher & softer

    # Tapered oval face mask (narrower toward chin, fuller cheeks for higher deform)
    k_clipped = np.clip(k, 0.0, 1.35)
    chin_w = 0.40 + 0.14 * d
    u_lim = np.where(
        k_clipped < 0.70,
        chin_w + (1.0 - chin_w) * np.sqrt(np.clip(k_clipped / 0.70, 0.0, 1.0)),
        1.0 - 0.16 * np.clip((k_clipped - 0.70) / 0.65, 0.0, 1.0) ** 2,
    )
    inside = (k >= -0.04) & (k <= 1.28) & (abs_u <= u_lim)

    # 1. Base vertical & horizontal facial curvature (+ = back away from camera)
    y_vert = chin_rec * np.clip(1.0 - k / 0.55, 0.0, 1.0) ** 1.6 + 0.06 * np.clip((k - 1.05) / 0.30, 0.0, 1.0) ** 2
    y_wrap = wrap_k * (abs_u / np.maximum(u_lim, 0.35)) ** 2.0

    # 2. Clean nose bridge & tip ridge (glabella k~1.02 -> tip -> sharp drop into philtrum)
    nose_rise = smoothstep(1.04, nose_tip_k + 0.02, k)
    nose_under = smoothstep(nose_tip_k - 0.12, nose_tip_k, k)
    nose_z = nose_rise * nose_under
    nose_w = (0.125 + 0.025 * d) + 0.05 * np.exp(-((k - nose_tip_k) / 0.09) ** 2)
    nose_x = np.exp(-0.5 * (abs_u / nose_w) ** 2)
    y_nose = -nose_h * nose_z * nose_x

    # 3. Subtle upper/lower lip mound + slight mentolabial crease + chin tip (E-line)
    lip_z = np.exp(-0.5 * ((k - 0.30) / 0.085) ** 2)
    lip_x = np.exp(-0.5 * (abs_u / 0.28) ** 2)
    y_lips = -mouth_h * lip_z * lip_x
    crease_z = np.exp(-0.5 * ((k - 0.16) / 0.055) ** 2)
    y_crease = (0.020 * (1.0 - 0.5 * d)) * crease_z * np.exp(-0.5 * (abs_u / 0.22) ** 2)
    chin_tip = (-0.024 * (1.0 - 0.4 * d)) * np.exp(-0.5 * ((k - 0.04) / 0.065) ** 2) * np.exp(-0.5 * (abs_u / 0.24) ** 2)

    # 4. Subtle orbital eye-socket recess around k=1.0, |u| ~ 0.42
    eye_z = np.exp(-0.5 * ((k - 1.00) / 0.12) ** 2)
    eye_x_w = np.exp(-0.5 * ((abs_u - 0.42) / 0.18) ** 2)
    y_eyes = eye_dep * eye_z * eye_x_w

    tdep_rel = y_vert + y_wrap + y_nose + y_lips + y_crease + chin_tip + y_eyes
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
    ap.add_argument("--cell", type=float, default=0.07, help="grid cell (span units)")
    ap.add_argument("--hit-alpha", type=float, default=0.5)
    ap.add_argument("--min-opacity", type=float, default=0.3)
    ap.add_argument("--check-only", action="store_true", help="Measure nose/profile depth deviation without writing an edited PLY")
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
    sel = idx[op[idx] >= a.min_opacity]
    y = d["y"].astype(np.float64).copy()
    zf = d["z"].astype(np.float64)

    def measure(yv):
        return despeckle(front_surface(x[sel], zf[sel], yv[sel], op[sel], x0, z_hi, cs, nx, nz, a.hit_alpha),
                         0.15 * S)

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
    log = []
    if not a.check_only:
        for it in range(a.iters):
            front = measure(y)
            ok = face & np.isfinite(front)
            sh = np.where(ok, np.clip(goal - front, -a.max_step * S, a.max_step * S), 0.0)
            sh = gaussian_filter(sh, 0.6) / np.maximum(gaussian_filter(ok.astype(float), 0.6), 1e-3) * w_in
            fr = np.where(np.isfinite(front), front, np.nanmedian(front))
            sh_i = RegularGridInterpolator(grid, sh[::-1], bounds_error=False, fill_value=0.0)(pts)
            fr_i = RegularGridInterpolator(grid, fr[::-1], bounds_error=False, fill_value=None)(pts)
            behind = y[idx] - fr_i
            reach = np.abs(sh_i) + a.band * S
            wd = 1 - smoothstep(reach, reach + a.band * S, behind)
            wd[behind < -a.band * S] = 0.0                         # floaters well in front stay
            y[idx] += sh_i * wd * (w_i > 0)
            res = (measure(y) - goal)[face & (w_in > 0.5)]
            log.append({"iter": it + 1,
                        "residual_mean_pct_span": round(100 * float(np.nanmean(np.abs(res))) / S, 2),
                        "residual_p90_pct_span": round(100 * float(np.nanpercentile(np.abs(res), 90)) / S, 2)})
            print(json.dumps(log[-1]), flush=True)

        out = d.copy()
        out["y"] = y.astype(d["y"].dtype)
        write_ply(a.out_ply, out)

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
