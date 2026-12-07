"""Procedural anime/humanoid nose bridge & tip refinement for 3DGS faces.

Refines two common full-body 3DGS nose defects without distorting cheeks/eyes/mouth:
  1. Geometry: Gently sculpts a crisp nose bridge (k in [0.58, 0.86]) and lifts a low/drooping
     nose tip toward the anatomically balanced anime/humanoid nose height (~0.56 * eye-to-chin),
     keeping full-depth continuity with zero seam.
  2. Subtle shading: Adds a delicate, skin-adaptive warm micro-shadow on the underside of the
     nose tip and inner side of the bridge so the nose reads clearly at 0 deg and +35 deg
     instead of vanishing into a flat peach plane.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from ply_io import read_ply, write_ply

SH_C0 = 0.28209479177387814


def smoothstep(e0, e1, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / np.maximum(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def main() -> int:
    ap = argparse.ArgumentParser(description="Procedural nose bridge/tip geometry and subtle shading refinement.")
    ap.add_argument("--ply", required=True, help="Input body PLY (after contour correction)")
    ap.add_argument("--skeleton", required=True, help="Path to step2_skeleton.json")
    ap.add_argument("--landmarks", default=None, help="Optional landmarks.json to derive nose height from eye/mouth/nose marks")
    ap.add_argument("--out-ply", required=True, help="Output refined PLY")
    ap.add_argument("--bridge-pull", type=float, default=0.075, help="Nose bridge forward (-Y) pull in D_eye units")
    ap.add_argument("--tip-lift", type=float, default=0.055, help="Upward (+Z) lift on low/drooping nose tip in D_eye units")
    ap.add_argument("--shade-strength", type=float, default=0.14, help="Subtle warm nose shadow strength (0..0.30)")
    args = ap.parse_args()

    d, _ = read_ply(args.ply)
    skel = json.loads(Path(args.skeleton).read_text(encoding="utf-8"))

    surf_L = np.asarray(skel["bones"]["eye_L"]["meta"]["surface_center"], dtype=np.float64)
    surf_R = np.asarray(skel["bones"]["eye_R"]["meta"]["surface_center"], dtype=np.float64)
    D_eye = float(np.linalg.norm(surf_L[[0, 2]] - surf_R[[0, 2]]))
    face_cx = float(0.5 * (surf_L[0] + surf_R[0]))
    z_eye = float(0.5 * (surf_L[2] + surf_R[2]))
    y_eye = float(0.5 * (surf_L[1] + surf_R[1]))

    xyz = np.column_stack([d["x"], d["y"], d["z"]]).astype(np.float64)
    fdc = np.column_stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]]).astype(np.float64)
    rgb = np.clip(0.5 + SH_C0 * fdc, 0.0, 1.0)
    op = 1.0 / (1.0 + np.exp(-np.clip(d["opacity"], -20, 20)))

    # Locate actual front face surface along the nose midline (dx in [-0.18, 0.18]*D_eye, z below eyes)
    dx = xyz[:, 0] - face_cx
    dz = xyz[:, 2] - z_eye  # negative below eyes
    m_mid = (
        (op > 0.30)
        & (np.abs(dx) < 0.22 * D_eye)
        & (dz <= -0.15 * D_eye)
        & (dz >= -0.82 * D_eye)
        & (xyz[:, 1] <= y_eye + 0.35 * D_eye)
    )
    if int(m_mid.sum()) < 20:
        write_ply(args.out_ply, d)
        print(json.dumps({"changed": False, "reason": "insufficient nose midline splats"}))
        return 0

    # Find current nose-tip Z (most protruding -Y point along midline)
    mid_idx = np.where(m_mid)[0]
    y_min_p05 = float(np.percentile(xyz[mid_idx, 1], 5.0))
    tip_cand = mid_idx[xyz[mid_idx, 1] <= y_min_p05 + 0.04 * D_eye]
    z_tip_cur = float(np.median(xyz[tip_cand, 2])) if len(tip_cand) else (z_eye - 0.52 * D_eye)
    # Derive target nose tip height from landmarks (nose mark if present, else eye-to-mouth proportion)
    z_tip_target = z_eye - 0.50 * D_eye
    if args.landmarks and Path(args.landmarks).exists():
        lm = json.loads(Path(args.landmarks).read_text(encoding="utf-8"))
        marks = lm.get("marks", {})
        if "eye_l" in marks and "eye_r" in marks:
            t_eye = 0.5 * (float(marks["eye_l"]["t"]) + float(marks["eye_r"]["t"]))
            d_eye_lm = max(float(lm.get("D_eye", 0.03)), 1e-4)
            if "nose" in marks:
                z_tip_target = z_eye - ((t_eye - float(marks["nose"]["t"])) / d_eye_lm) * D_eye
            elif "mouth" in marks:
                # Nose tip sits ~56% of the eye-to-mouth span below eye level
                z_tip_target = z_eye - 0.56 * ((t_eye - float(marks["mouth"]["t"])) / d_eye_lm) * D_eye
    z_tip_eff = min(z_tip_target, z_tip_cur + args.tip_lift * D_eye)

    # Local front shell mask so we never affect back of head or interior
    w_front = 1.0 - smoothstep(y_eye + 0.18 * D_eye, y_eye + 0.45 * D_eye, xyz[:, 1])

    # 1. Geometry refinement: crisp narrow nose bridge + gently lifted/tightened nose tip
    # Horizontal narrow Gaussian ridge along nose bridge (sigma_x = 0.145 * D_eye)
    g_x = np.exp(-0.5 * (dx / (0.145 * D_eye)) ** 2)
    # Vertical bridge envelope: starts smoothly at glabella/eye level (-0.08*D_eye), peaks at tip, tapers cleanly above mouth
    z_norm = (z_eye - xyz[:, 2]) / max(D_eye, 1e-4)  # 0 at eyes, ~0.46 at tip, ~0.90 at mouth
    g_bridge = smoothstep(0.06, 0.22, z_norm) * (1.0 - smoothstep(0.46, 0.64, z_norm))
    # Pull bridge forward (-Y) so +35/+60 profile has a straight, defined bridge instead of a recessed gap
    dy_bridge = -(args.bridge_pull * D_eye) * g_x * g_bridge * w_front

    # Gently tuck & lift a low/drooping nose tip upward (+Z) and slightly inward (+Y) right under the tip
    tip_drop = max(0.0, z_tip_target - z_tip_cur)
    lift_amt = min(tip_drop * 0.75, args.tip_lift * D_eye)
    g_tip_x = np.exp(-0.5 * (dx / (0.17 * D_eye)) ** 2)
    g_tip_z = np.exp(-0.5 * ((xyz[:, 2] - z_tip_cur) / (0.11 * D_eye)) ** 2)
    dz_tip = lift_amt * g_tip_x * g_tip_z * w_front
    # Subtle underside tuck right below target tip (z_norm in [0.52, 0.72]) so tip looks crisp, not blobby
    g_under = np.exp(-0.5 * (dx / (0.15 * D_eye)) ** 2) * smoothstep(0.48, 0.56, z_norm) * (1.0 - smoothstep(0.64, 0.76, z_norm))
    dy_under = (0.045 * D_eye) * g_under * w_front

    out = d.copy()
    out["y"] = (xyz[:, 1] + dy_bridge + dy_under).astype(d["y"].dtype)
    out["z"] = (xyz[:, 2] + dz_tip).astype(d["z"].dtype)

    # 2. Delicate, skin-adaptive anime nose shading (underside of tip + soft side-bridge accent)
    # Only shade skin-toned front splats (never darken bangs/eyebrows/lips!)
    z_after = out["z"].astype(np.float64)
    y_after = out["y"].astype(np.float64)
    if args.shade_strength > 1e-4:
        # Estimate local cheek skin luminance for safety guard
        m_ch = (op > 0.35) & (np.abs(dx) > 0.22 * D_eye) & (np.abs(dx) < 0.65 * D_eye) & (z_norm > 0.25) & (z_norm < 0.75) & (y_after <= y_eye + 0.30 * D_eye)
        lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        sk_lum = float(np.median(lum[m_ch])) if int(m_ch.sum()) >= 15 else 0.70
        is_bright_skin = (op > 0.25) & (lum >= sk_lum * 0.78) & (y_after <= y_eye + 0.22 * D_eye)

        # Delicate underside tip shadow (tiny crescent right below z_tip_eff)
        w_tip_sh = (
            np.exp(-0.5 * (dx / (0.095 * D_eye)) ** 2)
            * np.exp(-0.5 * ((z_after - (z_tip_eff - 0.045 * D_eye)) / (0.048 * D_eye)) ** 2)
        )
        # Subtle anime right-side bridge shadow (viewer's left / -X side of nose bridge, like cel-anime key light from +X)
        w_side_sh = (
            np.exp(-0.5 * ((dx + 0.068 * D_eye) / (0.048 * D_eye)) ** 2)
            * smoothstep(0.14, 0.26, z_norm) * (1.0 - smoothstep(0.42, 0.54, z_norm))
        ) * 0.68
        w_sh = np.clip(np.maximum(w_tip_sh, w_side_sh), 0.0, 1.0) * is_bright_skin.astype(np.float64) * args.shade_strength
        # Warm peach-shadow tint (slightly warmer R than G/B, never muddy gray!)
        shade_mul = np.stack([1.0 - 0.65 * w_sh, 1.0 - 1.05 * w_sh, 1.0 - 1.25 * w_sh], axis=1)
        rgb_new = np.clip(rgb * shade_mul, 0.0, 1.0)
        fdc_new = (rgb_new - 0.5) / SH_C0
        out["f_dc_0"] = fdc_new[:, 0].astype(d["f_dc_0"].dtype)
        out["f_dc_1"] = fdc_new[:, 1].astype(d["f_dc_1"].dtype)
        out["f_dc_2"] = fdc_new[:, 2].astype(d["f_dc_2"].dtype)
        n_shaded = int((w_sh > 0.015).sum())
    else:
        n_shaded = 0

    write_ply(args.out_ply, out)
    rep = {
        "changed": True,
        "D_eye": round(D_eye, 5),
        "z_tip_before": round(z_tip_cur, 5),
        "z_tip_target": round(z_tip_target, 5),
        "lift_mm": round(lift_amt * 1000.0, 2),
        "bridge_pull_mm": round(args.bridge_pull * D_eye * 1000.0, 2),
        "n_shaded": n_shaded,
    }
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
