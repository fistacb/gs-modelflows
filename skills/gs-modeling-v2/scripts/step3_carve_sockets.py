"""Step 3: Carve eye sockets from normalized base PLY using ellipsoid exclusion around eye_L and eye_R."""
import json
import sys
from pathlib import Path
import numpy as np
from ply_io import read_ply, write_ply
from eye_presets import get_eye_preset


def main():
    if len(sys.argv) < 4:
        raise SystemExit("Usage: python step3_carve_sockets.py <normalized.ply> <skeleton.json> <out_carved.ply>")
    src = Path(sys.argv[1])
    skel_path = Path(sys.argv[2])
    dst = Path(sys.argv[3])

    data, _ = read_ply(src)
    skel = json.loads(skel_path.read_text(encoding="utf-8"))
    xyz = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float32)
    fdc = np.column_stack([data["f_dc_0"], data["f_dc_1"], data["f_dc_2"]]).astype(np.float32)
    rgb = np.clip(0.5 + 0.28209479177387814 * fdc, 0.0, 1.0)
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    skin_rgb_ref = np.asarray(skel.get("eye_style", {}).get("skin_rgb_3d", [0.85, 0.72, 0.64]), dtype=np.float32)
    skin_lum_ref = float(0.299 * skin_rgb_ref[0] + 0.587 * skin_rgb_ref[1] + 0.114 * skin_rgb_ref[2])
    is_reddish_dark = (lum < skin_lum_ref * 0.78) & ((rgb[:, 0] - rgb[:, 2]) > 0.07)

    preset_name, preset_params = get_eye_preset(None, skel.get("eye_style", {}))
    opening_aspect_z = float(preset_params.get("opening_aspect_z", 1.0))
    open_mask_preset = bool(preset_params.get("open_eyelid_mask", False))

    exclude = np.zeros(len(data), dtype=bool)
    counts = {}
    for eye_name in ("eye_L", "eye_R"):
        meta = skel["bones"][eye_name]["meta"]
        c = np.array(meta["carve_center"], dtype=np.float32)
        r = np.array(meta["exclusion_radius"], dtype=np.float32).copy()
        # Avoid over-carving vertically on sleek/narrow eye styles when exclusion_radius wasn't already narrowed
        if opening_aspect_z < 0.99 and r[2] > r[0] * 0.65:
            r[2] = max(r[2] * opening_aspect_z, r[0] * 0.42)
        norm_dist2 = np.sum(((xyz - c[None, :]) / r[None, :]) ** 2, axis=1)
        # Protect original thick upper eyelashes (z_top) and lower eyelid cheek rim (z_bot)
        z_top_protect = c[2] + r[2] * 0.72
        z_bot_protect = c[2] - r[2] * 0.85
        m_core = (norm_dist2 <= 1.0) & (xyz[:, 2] <= z_top_protect) & (xyz[:, 2] >= z_bot_protect)
        # Also clean stray reddish-dark iris remnants just outside lower/outer socket rim while protecting upper eyelashes
        r_ext = r * np.array([1.15, 1.15, 1.10], dtype=np.float32)
        norm_ext2 = np.sum(((xyz - c[None, :]) / r_ext[None, :]) ** 2, axis=1)
        m_remnant = (norm_ext2 <= 1.0) & is_reddish_dark & (xyz[:, 2] < c[2] + r[2] * 0.50) & (xyz[:, 2] >= z_bot_protect)
        m = m_core | m_remnant
        counts[eye_name] = int(m.sum())
        exclude |= m

    carved = data[~exclude].copy()

    # Neutralize old blurry TripoSplat upper-eyelash / upper-lid-crease band right above each socket
    # using character-adaptive skin & 2D-extracted lash color distances (no hardcoded luminance thresholds!),
    # while preserving foreground bangs via depth separation from the fitted face surface.
    xyz_n = np.column_stack([carved["x"], carved["y"], carved["z"]]).astype(np.float32)
    fdc_n = np.column_stack([carved["f_dc_0"], carved["f_dc_1"], carved["f_dc_2"]]).astype(np.float32)
    rgb_n = np.clip(0.5 + 0.28209479177387814 * fdc_n, 0.0, 1.0)
    lum_n = 0.299 * rgb_n[:, 0] + 0.587 * rgb_n[:, 1] + 0.114 * rgb_n[:, 2]
    op_n = 1.0 / (1.0 + np.exp(-np.clip(carved["opacity"], -20, 20)))
    sc_n = np.exp(carved["scale_0"])
    eye_style = skel.get("eye_style", {})
    lash_ref = np.asarray(eye_style.get("lash_rgb", [0.28, 0.16, 0.14]), dtype=np.float32)
    skin_ref_3d = eye_style.get("skin_rgb_3d")
    skin_ref_arr = np.asarray(skin_ref_3d, dtype=np.float32) if skin_ref_3d is not None else None
    neutralized_upper = 0
    for eye_name in ("eye_L", "eye_R"):
        meta = skel["bones"][eye_name]["meta"]
        sc = np.array(meta["surface_center"], dtype=np.float32)
        r = np.array(meta["exclusion_radius"], dtype=np.float32)
        q_coef = meta.get("face_quad_coef")
        # Sample clean local cheek skin right below the eye (character-adaptive via skin_rgb_3d!)
        if skin_ref_arr is not None:
            is_skin_tone = np.linalg.norm(rgb_n - skin_ref_arr[None, :], axis=1) < 0.24
        else:
            is_skin_tone = (lum_n > 0.35) & (rgb_n[:, 0] >= rgb_n[:, 2] + 0.01)
        m_sk = (
            (op_n > 0.30) & is_skin_tone
            & (np.abs(xyz_n[:, 0] - sc[0]) < r[0] * 1.6)
            & (xyz_n[:, 2] > sc[2] - r[2] * 2.2) & (xyz_n[:, 2] < sc[2] - r[2] * 0.5)
            & (xyz_n[:, 1] < sc[1] + r[1] * 1.25)
        )
        if m_sk.sum() >= 10:
            sk_rgb = np.median(rgb_n[m_sk], axis=0).astype(np.float32)
            sk_lum = float(np.median(lum_n[m_sk]))
            sk_std = float(max(np.std(lum_n[m_sk]), 0.03))
            sk_scale = float(np.median(sc_n[m_sk]))
            sk_fdc = (sk_rgb * 0.97 - 0.5) / 0.28209479177387814

            # Expected face surface Y for depth gating (protects foreground bangs in front of skin!)
            dx_q = xyz_n[:, 0] - sc[0]
            dz_q = xyz_n[:, 2] - sc[2]
            if q_coef is not None and len(q_coef) == 6:
                y_face = (
                    q_coef[0] + q_coef[1] * dx_q + q_coef[2] * dz_q
                    + q_coef[3] * dx_q * dx_q + q_coef[4] * dx_q * dz_q + q_coef[5] * dz_q * dz_q
                )
            else:
                y_face = np.full(len(xyz_n), sc[1], dtype=np.float32)

            # Adaptive color match: either closer to character's 2D lash color than to skin,
            # or noticeably darker than local skin (handles warm-brown, grey, or black upper-lash remnants)
            d_lash = np.linalg.norm(rgb_n - lash_ref[None, :], axis=1)
            d_skin = np.linalg.norm(rgb_n - sk_rgb[None, :], axis=1)
            is_lash_tone = (d_lash < d_skin * 1.15) | (lum_n < sk_lum - max(0.24 * sk_lum, 3.0 * sk_std))

            # Inner band (direct upper lash arch, z/rz in [0.35, 0.95]): neutralize ONLY old lash smudge
            # right on the upper socket rim, strictly protecting eyebrows & bangs above z/rz > 0.95!
            in_depth = (xyz_n[:, 1] >= y_face - max(3.2 * sk_scale, r[0] * 0.65)) & (xyz_n[:, 1] <= y_face + r[1] * 1.15)
            m_old_lash = (
                (np.abs(dx_q) < r[0] * 1.05)
                & (dz_q >= r[2] * 0.35) & (dz_q <= r[2] * 0.95)
                & in_depth
                & (is_lash_tone | (lum_n < sk_lum * 0.80))
            )
            if m_old_lash.any():
                carved["f_dc_0"][m_old_lash] = sk_fdc[0]
                carved["f_dc_1"][m_old_lash] = sk_fdc[1]
                carved["f_dc_2"][m_old_lash] = sk_fdc[2]
                neutralized_upper += int(m_old_lash.sum())
    if neutralized_upper > 0:
        print(f"[SocketCleanup] Neutralized {neutralized_upper} old upper-lash/crease splats to forehead skin (adaptive)")

    # Add smooth cheek-fitted lower-eyelid blend cushion on cel/doll styles (skip on realistic where
    # natural sculpted lower orbital shading must be preserved without pasting bright cheekbone color into the socket!).
    op_c = 1.0 / (1.0 + np.exp(-np.clip(carved["opacity"], -20, 20)))
    cx_c, cy_c, cz_c = carved["x"], carved["y"], carved["z"]
    fdc_c = np.column_stack([carved["f_dc_0"], carved["f_dc_1"], carved["f_dc_2"]]).astype(np.float32)
    rgb_c = np.clip(0.5 + 0.28209479177387814 * fdc_c, 0.0, 1.0)
    lum_c = 0.299 * rgb_c[:, 0] + 0.587 * rgb_c[:, 1] + 0.114 * rgb_c[:, 2]
    cushions = []
    for eye_name, side_sgn in ((("eye_L", +1.0), ("eye_R", -1.0)) if preset_name not in ("realistic", "beast") else ()):
        meta = skel["bones"][eye_name]["meta"]
        sc = np.array(meta["surface_center"], dtype=np.float32)
        r = np.array(meta["exclusion_radius"], dtype=np.float32)
        sx, sy, sz = float(sc[0]), float(sc[1]), float(sc[2])
        if skin_ref_arr is not None:
            is_ch_skin = np.linalg.norm(rgb_c - skin_ref_arr[None, :], axis=1) < 0.24
        else:
            is_ch_skin = (lum_c > 0.35) & (rgb_c[:, 0] >= rgb_c[:, 2] + 0.01)
        m_ch = (
            (op_c > 0.30) & is_ch_skin
            & (np.abs(cx_c - sx) < r[0] * 1.6)
            & (cz_c > sz - r[2] * 2.4) & (cz_c < sz - r[2] * 0.55)
            & (cy_c < sy + r[1] * 1.25) & (cy_c > sy - r[1] * 1.55)
        )
        if m_ch.sum() >= 20:
            skin_rgb = np.median(rgb_c[m_ch], axis=0).astype(np.float32)
            dx_s, dz_s = cx_c[m_ch] - sx, cz_c[m_ch] - sz
            A = np.column_stack([np.ones_like(dx_s), dx_s, dz_s, dx_s ** 2, dz_s ** 2])
            coef, *_ = np.linalg.lstsq(A, cy_c[m_ch], rcond=None)
            us = np.linspace(-1.0, 1.0, 36)
            vs = np.linspace(0.0, 1.0, 6)
            pts_xyz, pts_rgb, pts_op = [], [], []
            rx_c, rz_c = float(r[0] * 0.98), float(r[2])
            for v in vs:
                for u in us:
                    dx_p = side_sgn * u * rx_c
                    # Keep the cheek cushion strictly below the lower iris/aperture rim (0.92 sharp, 0.86 doll)
                    # so it never covers the lower crescent glow of round doll eyes!
                    cush_top_k = 0.92 if open_mask_preset else 0.86
                    z_top = sz - rz_c * cush_top_k - rz_c * 0.10 * (1.0 - u ** 2) + rz_c * 0.06 * u
                    z_bot = z_top - rz_c * 0.45
                    dz_p = (z_bot + v * (z_top - z_bot)) - sz
                    y_fit = float(coef[0] + coef[1] * dx_p + coef[2] * dz_p + coef[3] * (dx_p ** 2) + coef[4] * (dz_p ** 2))
                    pts_xyz.append([sx + dx_p, y_fit - 0.0006 * v, sz + dz_p])
                    pts_rgb.append(skin_rgb * (1.0 - 0.03 * (v ** 2)))
                    pts_op.append(6.0 * float(np.clip(1.0 - (u / 1.06) ** 4, 0.25, 1.0)))
            pts_xyz = np.asarray(pts_xyz, dtype=np.float32)
            pts_rgb = np.asarray(pts_rgb, dtype=np.float32)
            c_arr = np.zeros(len(pts_xyz), dtype=carved.dtype)
            c_arr["x"], c_arr["y"], c_arr["z"] = pts_xyz[:, 0], pts_xyz[:, 1], pts_xyz[:, 2]
            cfdc = (pts_rgb - 0.5) / 0.28209479177387814
            c_arr["f_dc_0"], c_arr["f_dc_1"], c_arr["f_dc_2"] = cfdc[:, 0], cfdc[:, 1], cfdc[:, 2]
            c_arr["opacity"] = np.asarray(pts_op, dtype=np.float32)
            sc_v = max(rz_c * 0.13, 0.0012)
            c_arr["scale_0"] = np.log(sc_v)
            c_arr["scale_1"] = np.log(sc_v * 0.45)
            c_arr["scale_2"] = np.log(sc_v)
            c_arr["rot_0"] = 1.0
            cushions.append(c_arr)
    if cushions:
        carved = np.concatenate([carved] + cushions, axis=0)
    write_ply(dst, carved)

    report = {
        "source": str(src),
        "skeleton": str(skel_path),
        "output": str(dst),
        "n_before": len(data),
        "n_after": len(carved),
        "n_carved_total": int(exclude.sum()),
        "n_carved_per_eye": counts,
    }
    dst.with_suffix(".report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
