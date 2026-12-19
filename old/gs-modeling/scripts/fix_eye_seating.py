"""General Eye-Seating Audit & Auto-Fix for any rigged v1/ 3DGS package (gs-modeling).

Detects oblique/side-view eye protrusion by comparing each eyeball's front pole Y
against the surrounding cheek-ring skin surface Y (`p35`). When `eye_front_y < cheek_y + target_recess`,
shifts both eyeball splats (and any proud eyelid/lash splats immediately in front of the eye)
plus `rig_skeleton.json` (`head`, `tail`, `eyeball_center`) cleanly deeper (`+Y`) into the socket
so the eyes sit flush from -70° to +70° without ever floating!
"""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np

from ply_io import read_ply, write_ply


def measure_and_fix_v1_eyes(
    v1_dir: Path,
    *,
    target_recess_mm: float = 2.2,
    lens_depth_ratio: float = 0.40,
    dry_run: bool = False,
) -> dict:
    ply_path = v1_dir / "master.ply"
    skel_path = v1_dir / "rig_skeleton.json"
    d, hdr = read_ply(ply_path)
    skel = json.loads(skel_path.read_text(encoding="utf-8"))
    bones = skel["bones"]
    is_list = isinstance(bones, list)
    bmap = {b["name"]: b for b in bones} if is_list else bones

    xyz = np.column_stack([d["x"], d["y"], d["z"]]).astype(np.float32)
    op = d["opacity"].astype(np.float32)

    shifts = {}
    masks_ball = {}
    masks_lid = {}
    report = {}

    for k in ("eye_L", "eye_R"):
        if k not in bmap or "meta" not in bmap[k]:
            continue
        meta = bmap[k]["meta"]
        ctr = np.array(meta["eyeball_center"], dtype=np.float32)
        r = float(meta["eyeball_radius"])
        rx, _, rz = meta.get("exclusion_radius", [r * 0.95, r * 1.2, r * 0.85])

        dist = np.linalg.norm(xyz - ctr[None, :], axis=1)
        m_ball = (np.abs(dist - r) < 0.0018) & (np.abs(op - 7.5) < 0.5)
        if m_ball.sum() < 50:
            continue

        # Surrounding cheek ring (outside eye opening, excluding eyeball splats)
        dx = np.abs(xyz[:, 0] - ctr[0])
        dz = np.abs(xyz[:, 2] - ctr[2])
        m_ring = (
            (~m_ball)
            & (dx > rx * 0.95)
            & (dx < rx * 1.90)
            & (dz < rz * 1.60)
            & (np.abs(xyz[:, 1] - (ctr[1] - r)) < 0.030)
        )
        if m_ring.sum() < 10:
            continue

        cheek_y = float(np.percentile(xyz[m_ring, 1], 35.0))
        eye_front_y = float(xyz[m_ball, 1].min())
        protrusion_mm = (cheek_y - eye_front_y) * 1000.0

        # Also identify proud eyelid/eyelash splats sitting directly in front of the eye opening
        m_lid = (
            (~m_ball)
            & (dx < rx * 1.15)
            & (dz < rz * 1.25)
            & (xyz[:, 1] < cheek_y + 0.001)
            & (xyz[:, 1] > eye_front_y - 0.012)
        )

        needed_shift = max(0.0, (cheek_y + target_recess_mm / 1000.0) - eye_front_y)
        shifts[k] = needed_shift
        masks_ball[k] = m_ball
        masks_lid[k] = m_lid
        report[k] = {
            "ball_splats": int(m_ball.sum()),
            "lid_splats": int(m_lid.sum()),
            "protrusion_before_mm": round(protrusion_mm, 2),
            "needed_shift_mm": round(needed_shift * 1000.0, 2),
        }

    if not shifts:
        return {"changed": False, "report": report}

    max_shift = max(shifts.values())
    sym_shift = 0.0
    if max_shift >= 0.0008:
        sym_shift = float(np.mean(list(shifts.values()))) if len(shifts) == 2 else max_shift
        sym_shift = max(sym_shift, max_shift * 0.92)

    do_flatten = (0.15 <= lens_depth_ratio < 0.95)
    if sym_shift < 0.0008 and not do_flatten:
        return {"changed": False, "report": report}

    if not dry_run:
        d_new = d.copy()
        for k in shifts:
            b = bmap[k]
            meta = b["meta"]
            ctr = np.array(meta["eyeball_center"], dtype=np.float32)

            if do_flatten:
                # Flatten spherical marble dome into a sleek anime lens + follow cheek_yaw_deg
                y_vals = d_new["y"][masks_ball[k]].copy()
                y_rim = float(np.percentile(y_vals, 85.0))
                bulge_before = (y_rim - float(y_vals.min())) * 1000.0
                if bulge_before > 8.5:  # only flatten if still a thick sphere (>8.5mm dome)
                    y_flat = y_rim + (y_vals - y_rim) * float(lens_depth_ratio)
                    cyaw = float(meta.get("cheek_yaw_deg", 10.0 if k == "eye_L" else -10.0))
                    dx_b = d_new["x"][masks_ball[k]] - ctr[0]
                    y_flat = y_flat + dx_b * float(np.tan(np.radians(cyaw * 0.65)))
                    d_new["y"][masks_ball[k]] = y_flat
                    report[k]["dome_bulge_mm"] = f"{bulge_before:.1f} -> {(y_rim - float(y_flat.min())) * 1000.0:.1f}"

            if sym_shift >= 0.0008:
                d_new["y"][masks_ball[k]] += sym_shift
                if masks_lid[k].sum() > 0:
                    d_new["y"][masks_lid[k]] += sym_shift * 0.82
                if "head" in b:
                    b["head"][1] = float(b["head"][1]) + sym_shift
                if "tail" in b:
                    b["tail"][1] = float(b["tail"][1]) + sym_shift
                meta["eyeball_center"][1] = float(meta["eyeball_center"][1]) + sym_shift
                if "surface_center" in meta:
                    meta["surface_center"][1] = float(meta["surface_center"][1]) + sym_shift
                report[k]["applied_shift_mm"] = round(sym_shift * 1000.0, 2)
                report[k]["protrusion_after_mm"] = round(report[k]["protrusion_before_mm"] - sym_shift * 1000.0, 2)

        write_ply(ply_path, d_new)
        skel_path.write_text(json.dumps(skel, indent=2), encoding="utf-8")

    return {"changed": True, "applied_shift_mm": round(sym_shift * 1000.0, 2), "report": report}


def polish_face_and_mouth_bumps(v1_dir: Path, *, max_bump_mm: float = 2.2) -> dict:
    """Smooth protruding TripoSplat cheek/mouth/chin spikes & floating outer eyelash tips on an existing v1/ package.

    Fits a smooth quadratic anime lower-face surface `y_face(dx, dz)` to the front face skin splats
    (excluding eyes, hair, and the tiny center nose tip) and pulls any protruding cheek/mouth/chin spikes
    cleanly onto the smooth anime face curve, plus tucks floating outer eyelash splats flush onto the eye.
    """
    ply_path = v1_dir / "master.ply"
    skel_path = v1_dir / "rig_skeleton.json"
    d, _ = read_ply(ply_path)
    skel = json.loads(skel_path.read_text(encoding="utf-8"))
    bones = skel["bones"]
    bmap = {b["name"]: b for b in bones} if isinstance(bones, list) else bones

    xyz = np.column_stack([d["x"], d["y"], d["z"]]).astype(np.float32)
    op = d["opacity"].astype(np.float32)
    fdc = np.column_stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]]).astype(np.float32)
    rgb = np.clip(0.5 + 0.28209479 * fdc, 0.0, 1.0)
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]

    el = np.array(bmap["eye_L"]["meta"]["eyeball_center"], dtype=np.float32)
    er = np.array(bmap["eye_R"]["meta"]["eyeball_center"], dtype=np.float32)
    r_eye = float(bmap["eye_L"]["meta"]["eyeball_radius"])
    fcx = 0.5 * (el[0] + er[0])
    fcy = 0.5 * (el[1] + er[1]) - r_eye * 0.45
    fcz = 0.5 * (el[2] + er[2])
    d_eye = max(float(abs(el[0] - er[0])), 0.05)

    d_new = d.copy()
    n_lash_tucked = 0
    n_face_smoothed = 0

    # 1. Tuck any floating dark outer eyelash splats sitting proud in front of each flattened eyeball
    for k in ("eye_L", "eye_R"):
        meta = bmap[k]["meta"]
        ctr = np.array(meta["eyeball_center"], dtype=np.float32)
        rx, _, rz = meta.get("exclusion_radius", [r_eye * 0.95, r_eye * 1.2, r_eye * 0.85])
        dx = xyz[:, 0] - ctr[0]
        dz = xyz[:, 2] - ctr[2]
        m_ball_box = (np.abs(dx) < rx * 1.05) & (np.abs(dz) < rz * 1.05) & (np.abs(op - 7.5) < 0.5)
        if m_ball_box.sum() < 50:
            continue
        eye_y_front = float(np.percentile(xyz[m_ball_box, 1], 5.0))
        cyaw = float(meta.get("cheek_yaw_deg", 10.0 if k == "eye_L" else -10.0))
        # Outer/side lash zone (dark splats near eye corners)
        m_lash = (
            (~m_ball_box)
            & (np.abs(dx) < rx * 1.45)
            & (np.abs(dz) < rz * 1.35)
            & (lum < 0.44)
            & (xyz[:, 1] < eye_y_front + 0.015)
        )
        if m_lash.sum() > 0:
            # Expected cheek-curved eye front surface at each lash splat's dx
            y_curve = eye_y_front + dx[m_lash] * float(np.tan(np.radians(cyaw * 0.70))) + (dx[m_lash] ** 2) * 3.5
            # Allow 1.6mm proud at center, tapering to 0.3mm at outer corners!
            u_corner = np.clip(np.abs(dx[m_lash]) / max(rx, 1e-4), 0.0, 1.2)
            allow = 0.0016 * (1.0 - 0.80 * np.clip((u_corner - 0.45) / 0.55, 0.0, 1.0))
            y_cur = d_new["y"][m_lash]
            y_clamped = np.maximum(y_cur, y_curve - allow)
            n_lash_tucked += int((y_clamped > y_cur + 0.0002).sum())
            d_new["y"][m_lash] = y_clamped

    # 2. Smooth protruding cheek/mouth/chin spikes on lower face (below eyes down to chin!)
    # Fit smooth quadratic anime cheek surface y(dx, dz) = c0 + c1*dx^2 + c2*dz + c3*dz^2
    m_lface = (
        (np.abs(xyz[:, 0] - fcx) < d_eye * 0.92)
        & (xyz[:, 2] < fcz - r_eye * 0.35)
        & (xyz[:, 2] > fcz - d_eye * 1.05)
        & (xyz[:, 1] < fcy + 0.035)
        & (xyz[:, 1] > fcy - 0.045)
        & (lum > 0.45)  # skin/face tone (excludes dark neck/collar shadows)
    )
    if m_lface.sum() >= 80:
        pts = xyz[m_lface]
        dx_f = pts[:, 0] - fcx
        dz_f = pts[:, 2] - (fcz - d_eye * 0.45)
        # Robust fit using middle-front 20..70% splats (ignores outlier spikes!)
        y_lo, y_hi = np.percentile(pts[:, 1], [22.0, 72.0])
        m_fit = (pts[:, 1] >= y_lo) & (pts[:, 1] <= y_hi)
        if m_fit.sum() >= 30:
            A = np.column_stack([np.ones(m_fit.sum()), dx_f[m_fit] ** 2, dz_f[m_fit], dz_f[m_fit] ** 2])
            coef, *_ = np.linalg.lstsq(A, pts[m_fit, 1], rcond=None)
            y_pred = coef[0] + coef[1] * (dx_f ** 2) + coef[2] * dz_f + coef[3] * (dz_f ** 2)

            # Preserve tiny center nose tip (|dx| < 0.008 and just below eyes)
            is_nose = (np.abs(dx_f) < 0.009) & (pts[:, 2] > fcz - d_eye * 0.38)
            bump = y_pred - pts[:, 1]  # positive means sticking OUT forward (-Y) past smooth cheek!
            thr = max_bump_mm / 1000.0
            m_spike = (bump > thr) & (~is_nose)
            if m_spike.sum() > 0:
                idx_all = np.where(m_lface)[0][m_spike]
                # Pull spikes 78% back toward smooth anime cheek curve (keeps natural softness, removes sharp bumps!)
                d_new["y"][idx_all] = pts[m_spike, 1] + (bump[m_spike] - thr * 0.4) * 0.78
                n_face_smoothed = int(m_spike.sum())

    if n_lash_tucked > 0 or n_face_smoothed > 0:
        write_ply(ply_path, d_new)
    return {"lash_tucked": n_lash_tucked, "face_bumps_smoothed": n_face_smoothed}


def denoise_eye_rim_and_mouth_skin(v1_dir: Path) -> dict:
    """Clean muddy leftover socket-carving splats around eyes & speckled skin noise around the mouth."""
    SH_C0 = 0.28209479177387814
    ply_path = v1_dir / "master.ply"
    skel_path = v1_dir / "rig_skeleton.json"
    d, _ = read_ply(ply_path)
    skel = json.loads(skel_path.read_text(encoding="utf-8"))
    bones = skel["bones"]
    bmap = {b["name"]: b for b in bones} if isinstance(bones, list) else bones

    xyz = np.column_stack([d["x"], d["y"], d["z"]]).astype(np.float32)
    op = d["opacity"].astype(np.float32)
    fdc = np.column_stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]]).astype(np.float32)
    rgb = np.clip(0.5 + SH_C0 * fdc, 0.0, 1.0)
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]

    el = np.array(bmap["eye_L"]["meta"]["eyeball_center"], dtype=np.float32)
    er = np.array(bmap["eye_R"]["meta"]["eyeball_center"], dtype=np.float32)
    r_eye = float(bmap["eye_L"]["meta"]["eyeball_radius"])
    fcx, fcy, fcz = 0.5 * (el[0] + er[0]), 0.5 * (el[1] + er[1]) - r_eye * 0.45, 0.5 * (el[2] + er[2])
    d_eye = max(float(abs(el[0] - er[0])), 0.05)

    m_cheek = (
        (np.abs(xyz[:, 0] - fcx) < d_eye * 0.65)
        & (xyz[:, 2] < fcz - r_eye * 0.65)
        & (xyz[:, 2] > fcz - d_eye * 0.65)
        & (xyz[:, 1] < fcy + 0.015)
        & (xyz[:, 1] > fcy - 0.030)
        & (lum > 0.62)
        & (lum < 0.96)
    )
    skin_ref = np.median(rgb[m_cheek], axis=0) if m_cheek.sum() > 20 else np.array([0.92, 0.84, 0.80], dtype=np.float32)
    skin_lum = float(0.299 * skin_ref[0] + 0.587 * skin_ref[1] + 0.114 * skin_ref[2])

    rgb_new = rgb.copy()
    n_eye_clean, n_mouth_clean = 0, 0

    for k in ("eye_L", "eye_R"):
        meta = bmap[k]["meta"]
        ctr = np.array(meta["eyeball_center"], dtype=np.float32)
        rx, _, rz = meta.get("exclusion_radius", [r_eye * 0.95, r_eye * 1.2, r_eye * 0.85])
        dx = xyz[:, 0] - ctr[0]
        dz = xyz[:, 2] - ctr[2]
        m_ball = (np.abs(dx) < rx * 1.05) & (np.abs(dz) < rz * 1.05) & (np.abs(op - 7.5) < 0.5)
        m_upper_lash = (np.abs(dx) < rx * 1.10) & (dz > rz * 0.18) & (dz < rz * 1.05) & (lum < 0.36)
        m_rim = (
            (~m_ball)
            & (~m_upper_lash)
            & (np.abs(dx) < rx * 1.45)
            & (np.abs(dz) < rz * 1.25)
            & (dz < rz * 0.45)
            & (xyz[:, 1] < ctr[1] + 0.005)
            & (xyz[:, 1] > ctr[1] - r_eye * 1.35)
        )
        col_dist = np.linalg.norm(rgb - skin_ref[None, :], axis=1)
        m_dirty = m_rim & ((lum < skin_lum - 0.10) | (col_dist > 0.13))
        if m_dirty.sum() > 0:
            rgb_new[m_dirty] = rgb[m_dirty] * 0.18 + skin_ref[None, :] * 0.82
            n_eye_clean += int(m_dirty.sum())

    m_mouth_zone = (
        (np.abs(xyz[:, 0] - fcx) < d_eye * 0.62)
        & (xyz[:, 2] < fcz - r_eye * 0.55)
        & (xyz[:, 2] > fcz - d_eye * 0.92)
        & (xyz[:, 1] < fcy + 0.020)
        & (xyz[:, 1] > fcy - 0.032)
        & (lum > 0.44)
    )
    if m_mouth_zone.sum() > 0:
        col_dist = np.linalg.norm(rgb_new - skin_ref[None, :], axis=1)
        m_noisy = m_mouth_zone & (col_dist > 0.055)
        if m_noisy.sum() > 0:
            rgb_new[m_noisy] = rgb_new[m_noisy] * 0.45 + skin_ref[None, :] * 0.55
            n_mouth_clean += int(m_noisy.sum())

    if n_eye_clean > 0 or n_mouth_clean > 0:
        d_out = d.copy()
        fdc_new = (np.clip(rgb_new, 0.0, 1.0) - 0.5) / SH_C0
        d_out["f_dc_0"], d_out["f_dc_1"], d_out["f_dc_2"] = fdc_new[:, 0], fdc_new[:, 1], fdc_new[:, 2]
        write_ply(ply_path, d_out)
    return {"eye_rim_denoised": n_eye_clean, "mouth_skin_denoised": n_mouth_clean}


def main():
    ap = argparse.ArgumentParser(description="Check and fix oblique-view eye protrusion, lens flattening, face/mouth bumps, and socket-rim skin noise on a rigged v1/ 3DGS package.")
    ap.add_argument("--v1-dir", required=True, help="Path to rigged v1/ directory (containing master.ply & rig_skeleton.json)")
    ap.add_argument("--target-recess-mm", type=float, default=2.2, help="Target recess behind cheek surface in mm (default 2.2)")
    ap.add_argument("--lens-depth-ratio", type=float, default=0.40, help="Flatten eyeball dome depth ratio (default 0.40)")
    ap.add_argument("--polish-face", action="store_true", help="Also smooth protruding cheek/mouth/chin spikes & floating outer lashes")
    ap.add_argument("--denoise-face", action="store_true", help="Also clean muddy socket-rim remnants & speckled mouth-zone skin noise")
    ap.add_argument("--dry-run", action="store_true", help="Measure protrusion without modifying files")
    args = ap.parse_args()

    res = measure_and_fix_v1_eyes(
        Path(args.v1_dir),
        target_recess_mm=args.target_recess_mm,
        lens_depth_ratio=args.lens_depth_ratio,
        dry_run=args.dry_run,
    )
    if args.polish_face and not args.dry_run:
        res["face_polish"] = polish_face_and_mouth_bumps(Path(args.v1_dir))
    if args.denoise_face and not args.dry_run:
        res["face_denoise"] = denoise_eye_rim_and_mouth_skin(Path(args.v1_dir))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
