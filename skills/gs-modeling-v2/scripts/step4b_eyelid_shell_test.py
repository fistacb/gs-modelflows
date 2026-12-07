"""Step 4b: Procedural Face-Surface-Fitted Independent Eyelid Shells (data-driven lash-ceiling & natural anime arch)."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from ply_io import read_ply, write_ply
from config_loader import load_config, resolve_spark_dir
from eye_presets import get_eye_preset

SH_C0 = 0.28209479177387814


def smoothstep(a: float, b: float, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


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


def detect_lash_ceiling_dz(xyz: np.ndarray, rgb: np.ndarray, is_body: np.ndarray, surf_c: np.ndarray, rx: float, rz: float) -> float:
    """Data-driven detection of the skin gap between the static upper eyelash and the eyebrow/bangs."""
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    local_band = is_body & (np.abs(xyz[:, 0] - surf_c[0]) < rx * 1.4) & (np.abs(xyz[:, 2] - surf_c[2]) < rz * 2.0) & (xyz[:, 1] < surf_c[1] + rz * 1.2)
    dark_thr = float(np.percentile(lum[local_band], 35)) if local_band.sum() >= 20 else 0.40
    dzs = np.linspace(rz * 0.45, rz * 1.45, 16)
    step = (dzs[1] - dzs[0]) * 0.85
    counts = []
    for dz in dzs:
        m = (
            is_body
            & (np.abs(xyz[:, 0] - surf_c[0]) < rx * 0.85)
            & (xyz[:, 1] < surf_c[1] + rz * 0.85)
            & (np.abs(xyz[:, 2] - (surf_c[2] + dz)) <= step)
            & (lum < dark_thr)
        )
        counts.append(int(m.sum()))
    # Find the upper eyelash peak in the lower half of the scan, then the local minimum right above it
    half = max(3, len(counts) // 2)
    peak_i = int(np.argmax(counts[:half]))
    if peak_i + 2 < len(counts):
        valley_i = peak_i + 1 + int(np.argmin(counts[peak_i + 1 : min(len(counts), peak_i + 7)]))
        return float(dzs[valley_i])
    return float(rz * 1.12)


def _fit_robust_face_quad(skin_xyz: np.ndarray, cx: float, cz: float, rx: float) -> np.ndarray:
    """2-stage IRLS robust quadratic fit y(dx, dz) that rejects deep socket-wall or foreground-bangs outliers."""
    d_local = np.hypot(skin_xyz[:, 0] - cx, skin_xyz[:, 2] - cz)
    local_m = d_local < rx * 2.6
    if local_m.sum() < 16:
        local_m = d_local < rx * 4.5
    pts_fit = skin_xyz[local_m]
    dx_f, dz_f = pts_fit[:, 0] - cx, pts_fit[:, 2] - cz
    A = np.column_stack([np.ones_like(dx_f), dx_f, dz_f, dx_f * dx_f, dx_f * dz_f, dz_f * dz_f])
    w_base = np.exp(-(d_local[local_m] / (rx * 1.6)) ** 2)
    w = w_base.copy()
    huber_in = rx * 0.22
    huber_k = rx * 0.10
    for _ in range(4):
        coef, _, _, _ = np.linalg.lstsq(A * w[:, None], pts_fit[:, 1] * w, rcond=None)
        resid = np.abs(A @ coef - pts_fit[:, 1])
        rob = np.where(resid < huber_in, 1.0, huber_k / np.maximum(resid, 1e-5))
        w = w_base * rob
    return coef


def build_eyelid_shell(
    eye_center: np.ndarray,
    surf_center: np.ndarray,
    skin_xyz: np.ndarray,
    skin_fdc: np.ndarray,
    skin_scale_med: float,
    blink: float,
    dtype: np.dtype,
    rx_rz: tuple[float, float] | None = None,
    lash_top_bot: tuple[float, float] | None = None,
    lash_rgb: tuple[float, float, float] | None = None,
    dz_top_cap: float | None = None,
    face_quad_coef: list[float] | np.ndarray | None = None,
    always_draw_lash: bool = False,
    eye_style: dict | None = None,
    eye_radius: float | None = None,
    ref_xyz: np.ndarray | None = None,
    side: str | None = None,
    preset_params: dict | None = None,
    cheek_yaw_deg: float = 0.0,
    cheek_pitch_deg: float = 0.0,
) -> np.ndarray:
    """Fit a robust quadratic face surface and generate a flush style-adaptive eyelid + eyelash stroke.

    Supports multiple eye archetypes via `eye_presets.py` (e.g. `doll`, `anime_sharp`, `realistic`):
    - Asymmetric inner-corner / outer-corner almond curves (`eye_slant`, `upper_flatness`, `lash_wing`).
    - Optional open-state upper/lower skin masking (`open_eyelid_mask`) so sleek/narrow eyes carve a
      crisp almond aperture over the spherical eyeball without bulging white sclera.
    - Optional lower eyeliner (`draw_lower_lash`) and thin upper double-eyelid crease (`draw_upper_crease`).
    - Projects every lash/eyelid point onto the actual 3D face/eyeball support surface so lashes
      never float or protrude obliquely.
    """
    style = eye_style or {}
    if preset_params is not None:
        p_cfg = preset_params
    else:
        _, p_cfg = get_eye_preset(None, style)

    open_mask = bool(p_cfg.get("open_eyelid_mask", False))
    if blink <= 0.02 and not always_draw_lash and not open_mask:
        return np.zeros(0, dtype=dtype)

    cx, cy, cz = float(surf_center[0]), float(surf_center[1]), float(surf_center[2])
    r_ref = float(eye_radius) if eye_radius is not None else float(max(abs(float(eye_center[1]) - cy) * 0.94, 1e-3))
    if rx_rz is None:
        rx, rz = r_ref * 1.35, r_ref * 0.85
    else:
        rx, rz = float(rx_rz[0]), float(rx_rz[1])
    if lash_top_bot is None:
        lash_top_bot = (rz * 0.65, -rz * 0.60)
    rz_up = min(rz * 1.18, float(dz_top_cap) * 1.04) if dz_top_cap is not None else rz * 1.18
    rz_dn = rz * 1.12

    # Character +X is left eye (eye_L): u_side = -1 is inner corner (nose), +1 is outer corner (temple)
    if side is not None:
        side_sgn = 1.0 if str(side).lower().endswith("l") else -1.0
    else:
        side_sgn = 1.0 if cx >= 0.0 else -1.0

    if face_quad_coef is not None and len(face_quad_coef) == 6:
        coef = np.asarray(face_quad_coef, dtype=np.float64)
    else:
        coef = _fit_robust_face_quad(skin_xyz, cx, cz, rx)

    d_eye_3d = float(style.get("d_eye_3d", rx * 3.6))
    arch_ratio = float(style.get("lash_arch_ratio", 0.36))
    ec = np.asarray(eye_center, dtype=np.float64)
    r_ball = float(eye_radius) if eye_radius is not None else float(max(abs(ec[1] - cy) * 0.94, rx * 0.72))

    # Style-adaptive upper/lower aperture height relative to iris radius
    z_top_mid = float(lash_top_bot[0])
    z_bot_mid = float(lash_top_bot[1])
    upper_z_ratio = float(p_cfg.get("upper_lash_z_ratio", 0.94))
    lower_z_ratio = float(p_cfg.get("lower_rim_z_ratio", -1.05))

    iris_deg = p_cfg.get("default_iris_deg")
    if iris_deg is not None and len(iris_deg) == 2:
        iris_top_z = r_ball * float(np.sin(np.radians(float(iris_deg[1]))))
        if open_mask:
            z_top_mid = min(max(z_top_mid, rz * 0.62), iris_top_z * upper_z_ratio)
            # Keep lower line flush with the actual lower socket edge (never dropping below lash_top_bot[1] onto cheek cushion)
            z_bot_open = max(z_bot_mid, iris_top_z * lower_z_ratio)
        else:
            z_top_mid = min(z_top_mid, iris_top_z * upper_z_ratio)
            z_bot_open = max(z_bot_mid, iris_top_z * lower_z_ratio)
    else:
        z_top_mid = min(z_top_mid, r_ball * 0.74 * upper_z_ratio)
        z_bot_open = max(z_bot_mid, -r_ball * 0.74 * abs(lower_z_ratio))

    eye_slant = float(p_cfg.get("eye_slant", 0.0))
    up_arch_in = float(p_cfg.get("upper_arch_inner", 0.44 + 0.36 * arch_ratio))
    up_arch_out = float(p_cfg.get("upper_arch_outer", 0.44 + 0.36 * arch_ratio))
    up_flat = float(p_cfg.get("upper_flatness", 0.0))
    lo_arch_in = float(p_cfg.get("lower_arch_inner", 0.28))
    lo_arch_out = float(p_cfg.get("lower_arch_outer", 0.28))
    lash_wing = float(p_cfg.get("lash_wing", 0.0))
    p_pow = 2.0 + 1.6 * up_flat

    def _upper_open_z(u_arr: np.ndarray) -> np.ndarray:
        us = u_arr * side_sgn  # -1 = inner corner, +1 = outer corner
        abs_u = np.abs(us)
        drop_k = np.where(us < 0.0, up_arch_in, up_arch_out)
        if p_cfg.get("preset", "doll") == "doll":
            arch_drop = rz * (0.44 + 0.36 * arch_ratio)
            return z_top_mid - arch_drop * (u_arr * u_arr)
        slant = eye_slant * rz * us
        wing = lash_wing * rz * smoothstep(0.52, 1.0, us)
        return z_top_mid + slant - (rz * drop_k) * (abs_u ** p_pow) + wing

    def _lower_open_z(u_arr: np.ndarray) -> np.ndarray:
        us = u_arr * side_sgn
        abs_u = np.abs(us)
        lift_k = np.where(us < 0.0, lo_arch_in, lo_arch_out)
        slant = (eye_slant * 0.85) * rz * us
        z_lo = z_bot_open + slant + (rz * lift_k) * (abs_u ** 2.1)
        return np.minimum(z_lo, _upper_open_z(u_arr))

    def _lash_z(u_arr: np.ndarray) -> np.ndarray:
        z_op = _upper_open_z(u_arr)
        if open_mask:
            z_cl = _lower_open_z(u_arr)
        else:
            z_cl = z_bot_mid + (rz * 0.14) * (u_arr * u_arr)
        return z_op * (1.0 - blink) + z_cl * blink

    # Build 2D (x, z) KD-tree of actual front-facing facial skin around this eye (strictly excluding
    # far-foreground bangs > 6 mm in front of the face quad so lashes never jump out onto hair locks!).
    surf_pts = ref_xyz if (ref_xyz is not None and len(ref_xyz) >= 20) else skin_xyz
    dx_sp = surf_pts[:, 0] - cx
    dz_sp = surf_pts[:, 2] - cz
    y_quad_sp = coef[0] + coef[1] * dx_sp + coef[2] * dz_sp + coef[3] * dx_sp * dx_sp + coef[4] * dx_sp * dz_sp + coef[5] * dz_sp * dz_sp
    m_loc_ref = (
        (np.abs(dx_sp) < rx * 2.2)
        & (np.abs(dz_sp) < rz * 2.2)
        & (surf_pts[:, 1] < y_quad_sp + rx * 1.10)
        & (surf_pts[:, 1] > y_quad_sp - rx * 0.55)
    )
    loc_ref = surf_pts[m_loc_ref] if m_loc_ref.sum() >= 12 else skin_xyz
    ref_xz_tree = cKDTree(loc_ref[:, [0, 2]]) if len(loc_ref) >= 8 else None
    # Also keep a dedicated skin-only 2D (x, z) KD-tree so lash strokes NEVER sink behind real face skin!
    m_loc_sk = (np.abs(skin_xyz[:, 0] - cx) < rx * 2.2) & (np.abs(skin_xyz[:, 2] - cz) < rz * 2.2)
    loc_sk = skin_xyz[m_loc_sk] if m_loc_sk.sum() >= 8 else skin_xyz
    skin_xz_tree = cKDTree(loc_sk[:, [0, 2]]) if len(loc_sk) >= 8 else None
    r_tan = float(np.clip(skin_scale_med * 1.15, rx * 0.065, rx * 0.11))
    if open_mask:
        # Use finer micro-splats for open almond masking so the aperture edge stays razor-sharp without bleeding into the eye
        r_tan = float(min(r_tan, rz * 0.10))
    skin_depth_thick = r_tan * 0.28

    def _project_to_true_surface(x_arr: np.ndarray, z_arr: np.ndarray, y_quad_arr: np.ndarray, is_1d_curve: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Project (x, z) onto the exact visible frontmost 3D surface (actual head splats + eyeball cap).

        - Where actual head/forehead/cheek splats exist within local radius, tracks their frontmost Y directly
          (never burying behind forehead skin and never protruding 7-11 mm forward!).
        - Over the carved eye socket opening, smoothly bridges across the eyeball front cap.
        - Clips endpoints that lack both head and eyeball support (eliminates oblique air protrusion).
        """
        y_out = y_quad_arr.astype(np.float64).copy()
        has_support = np.ones(len(x_arr), dtype=bool)

        # Eyeball front cap Y at (x, z) matching step4_generate_eyeballs.py's style-specific dome curvature
        rad_sq = (r_ball * r_ball) - (x_arr - ec[0]) ** 2 - (z_arr - ec[2]) ** 2
        in_ball = rad_sq > 0.0
        y_ball = np.full(len(x_arr), np.inf, dtype=np.float64)
        eff_dr = 0.55 if p_cfg.get("preset") == "doll" else (0.68 if p_cfg.get("preset") == "anime_sharp" else 0.88)
        y_fp = ec[1] - r_ball
        y_ball[in_ball] = y_fp + eff_dr * (r_ball - np.sqrt(np.maximum(rad_sq[in_ball], 0.0)))

        if ref_xz_tree is not None:
            pts_xz = np.column_stack([x_arr, z_arr])
            k_q = min(8, len(loc_ref))
            dists, idxs = ref_xz_tree.query(pts_xz, k=k_q)
            if k_q == 1:
                dists = dists[:, None]
                idxs = idxs[:, None]
            y_nbrs = loc_ref[idxs, 1]
            # Frontmost local head splats (15th percentile in Y = frontmost toward -Y camera)
            y_head_loc = np.percentile(y_nbrs, 15, axis=1)
            min_d = dists[:, 0]
            # Support exists if inside eyeball disk OR within 0.35*rx of real head surface
            has_support = in_ball | (min_d < max(rx * 0.35, skin_scale_med * 3.0))

            # Tight local trust weight: trust y_head_loc whenever real splats exist near (x, z),
            # and smoothly hand off to y_ball (or regularized y_quad) inside the carved socket opening.
            r_trust = max(skin_scale_med * 3.5, rx * 0.45)
            w_head = np.clip(1.0 - min_d / r_trust, 0.0, 1.0)
            y_socket = np.where(in_ball, np.minimum(y_ball, y_quad_arr), y_head_loc)
            # Take frontmost of local head and eyeball when both are present
            y_head_eff = np.where(in_ball, np.minimum(y_head_loc, y_ball), y_head_loc)
            y_out = w_head * y_head_eff + (1.0 - w_head) * y_socket
            # Guarantee clearance in front of eyeball front cap everywhere inside eyeball disk
            y_out = np.where(in_ball, np.minimum(y_out, y_ball), y_out)
        else:
            y_out = np.where(in_ball, np.minimum(y_out, y_ball), y_out)

        if is_1d_curve and len(y_out) >= 12:
            # Smooth 1D depth curve so lash glides cleanly across the socket-to-forehead transition
            ker = np.array([0.08, 0.16, 0.24, 0.24, 0.16, 0.08], dtype=np.float64)
            ker /= ker.sum()
            y_pad = np.pad(y_out, (2, 3), mode="edge")
            y_sm = np.convolve(y_pad, ker, mode="valid")
            # Keep frontmost of smoothed and eyeball cap so eyeball never pokes through the middle of the lash!
            y_out = np.where(in_ball, np.minimum(y_sm, y_ball), y_sm)

        return y_out.astype(np.float32), has_support

    parts = []

    curtain_xyz = None
    # 1. Skin curtain:
    #    - For doll eyes (`open_mask=False`), drawn only when blink > 0.03 so open eyes never touch cheek blush.
    #    - For sleek/narrow eyes (`open_mask=True`), also masks the upper & lower socket regions outside the
    #      almond aperture at blink == 0 so the spherical eyeball peeks strictly through a crisp almond slit.
    if blink > 0.03 or open_mask:
        GX, GZ = np.meshgrid(np.linspace(-rx * 1.05, rx * 1.05, 48), np.linspace(-rz_dn, rz_up, 44))
        dx, dz = GX.ravel().astype(np.float32), GZ.ravel().astype(np.float32)
        u = dx / max(rx, 1e-5)
        v = np.where(dz >= 0.0, dz / max(rz_up, 1e-5), dz / max(rz_dn, 1e-5))
        r_ell = np.sqrt((u / 1.05) ** 2 + v * v)
        z_cur_edge = _lash_z(u)
        z_lo_edge = _lower_open_z(u)

        # Seal below the lash ONLY when nearly closed (blink > 0.80) so half-blink cleanly reveals lower iris
        seal_below = float(smoothstep(0.80, 0.98, blink))
        lower_margin = rz_dn * 0.52 * seal_below
        if open_mask:
            # Push skin splats cleanly outside the aperture by ~1.9 * r_tan so zero Gaussian skin haze veils the iris/sclera!
            edge_pad = r_tan * 1.90 * (1.0 - smoothstep(0.55, 0.95, blink))
            keep = (r_ell <= 1.0) & ((dz >= z_cur_edge + edge_pad - lower_margin) | (dz <= z_lo_edge - edge_pad))
        else:
            keep = (r_ell <= 1.0) & (dz >= z_cur_edge - lower_margin)
        if keep.any():
            dx_k, dz_k, r_k = dx[keep], dz[keep], r_ell[keep]
            y_quad = coef[0] + coef[1] * dx_k + coef[2] * dz_k + coef[3] * dx_k * dx_k + coef[4] * dx_k * dz_k + coef[5] * dz_k * dz_k
            y_clamped, sup_k = _project_to_true_surface(cx + dx_k, cz + dz_k, y_quad)
            # Drop unsupported perimeter points so skin curtain corners never float into empty air
            if np.any(sup_k):
                dx_k, dz_k, r_k, y_clamped = dx_k[sup_k], dz_k[sup_k], r_k[sup_k], y_clamped[sup_k]
                # Uniform flush offset along surface normal (scale-invariant)
                y_surf = y_clamped - max(skin_depth_thick * 0.85, 0.00035)

                dy_dx = coef[1] + 2.0 * coef[3] * dx_k + coef[4] * dz_k
                dy_dz = coef[2] + coef[4] * dx_k + 2.0 * coef[5] * dz_k
                normals = np.column_stack([dy_dx, -np.ones_like(dx_k), dy_dz]).astype(np.float32)
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)

                xyz = np.column_stack([cx + dx_k, y_surf, cz + dz_k]).astype(np.float32)
                rot = normal_to_quat_wxyz(normals)

                # Match color strictly to surrounding cheek skin below the eye + local IDW (avoids pale/grey patch!)
                skin_rgb_all = np.clip(0.5 + SH_C0 * skin_fdc, 0.0, 1.0)
                cheek_m = (
                    (np.abs(skin_xyz[:, 0] - cx) < rx * 1.4)
                    & (skin_xyz[:, 2] < cz - rz_dn * 0.45)
                    & (skin_xyz[:, 2] > cz - rz_dn * 2.4)
                )
                cheek_rgb = np.median(skin_rgb_all[cheek_m], axis=0).astype(np.float32) if cheek_m.sum() >= 8 else np.median(skin_rgb_all, axis=0).astype(np.float32)

                tree = cKDTree(skin_xyz)
                dists, idx = tree.query(xyz, k=min(14, len(skin_xyz)))
                w_idw = 1.0 / np.maximum(dists, 1e-4)
                w_idw /= w_idw.sum(axis=1, keepdims=True)
                idw_rgb = np.sum(w_idw[:, :, None] * skin_rgb_all[idx], axis=1).astype(np.float32)
                if p_cfg.get("preset") == "realistic":
                    # Preserve natural shadowed orbital/eyelid tone on realistic faces (avoid bright cheekbone patch!)
                    head_tree_col = cKDTree(surf_pts) if len(surf_pts) >= 14 else tree
                    if len(surf_pts) == len(skin_rgb_all):
                        rgb_skin = np.clip(idw_rgb * (0.86 + 0.12 * blink), 0.0, 1.0)
                    else:
                        rgb_skin = np.clip(idw_rgb * (0.78 + 0.18 * blink), 0.0, 1.0)
                else:
                    rgb_skin = np.clip(0.55 * cheek_rgb[None, :] + 0.45 * idw_rgb, 0.0, 1.0)
                fdc = (rgb_skin - 0.5) / SH_C0

                blink_vis = 1.0 if open_mask else float(smoothstep(0.03, 0.16, blink))
                alpha_edge = (1.0 - smoothstep(0.76, 1.00, r_k)) * blink_vis
                alpha_prob = np.clip(alpha_edge * 0.994, 0.02, 0.996)
                opacity_logit = np.log(alpha_prob / (1.0 - alpha_prob)).astype(np.float32)

                skin_out = np.zeros(len(dx_k), dtype=dtype)
                skin_out["x"], skin_out["y"], skin_out["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
                skin_out["f_dc_0"], skin_out["f_dc_1"], skin_out["f_dc_2"] = fdc[:, 0], fdc[:, 1], fdc[:, 2]
                skin_out["opacity"] = opacity_logit
                skin_out["scale_0"] = np.log(r_tan)
                skin_out["scale_1"] = np.log(r_tan)
                skin_out["scale_2"] = np.log(skin_depth_thick)
                skin_out["rot_0"], skin_out["rot_1"], skin_out["rot_2"], skin_out["rot_3"] = rot[:, 0], rot[:, 1], rot[:, 2], rot[:, 3]
                curtain_xyz = xyz.copy()
                parts.append(skin_out)

    # 2. Style-adaptive eyelash / eyeliner strokes (upper lash, optional lower liner & double-eyelid crease)
    sharpness = float(p_cfg.get("lash_sharpness", 0.35))
    n_lash = 112 if sharpness >= 0.75 else 84
    if open_mask:
        u_max = float(np.clip(p_cfg.get("lash_span_u", 0.94), 0.70, 1.04))
    else:
        span_half_world = 0.5 * float(style.get("lash_span_over_deye", 0.42)) * d_eye_3d
        u_max = float(np.clip(span_half_world / max(rx, 1e-5), 0.62, 0.86))
    u_l = np.linspace(-u_max, u_max, n_lash, dtype=np.float32)
    dx_l = u_l * rx
    dz_l_base = _lash_z(u_l)

    # Lash color (respects preset darkness cap for crisp dark ink eyeliner on sharp anime styles)
    if "lash_rgb" in style and len(style["lash_rgb"]) == 3:
        ink_rgb = np.asarray(style["lash_rgb"], dtype=np.float32)
    elif lash_rgb is not None:
        ink_rgb = np.asarray(lash_rgb, dtype=np.float32)
    else:
        ink_rgb = np.array([0.28, 0.16, 0.14], dtype=np.float32)
    dark_cap = float(p_cfg.get("lash_darkness_cap", 0.65))
    ink_rgb = np.clip(ink_rgb, 0.04, dark_cap)
    fdc_l = (ink_rgb - 0.5) / SH_C0

    thick_world = float(style.get("lash_thick_over_deye", 0.036)) * d_eye_3d
    r_thick_base = float(np.clip(0.5 * thick_world, rx * 0.022, rx * 0.052)) * float(p_cfg.get("lash_thick_mul", 1.0))
    lash_proud = max(skin_depth_thick * (1.8 + 1.8 * blink), 0.00075 + 0.00065 * blink)

    def _emit_stroke(
        u_arr: np.ndarray,
        dz_arr: np.ndarray,
        stroke_fdc: np.ndarray,
        r_th_base: float,
        op_peak: float,
        proud_scale: float = 1.0,
        taper_lo: float = 0.50,
    ) -> np.ndarray | None:
        dx_s = u_arr * rx
        y_q = coef[0] + coef[1] * dx_s + coef[2] * dz_arr + coef[3] * dx_s * dx_s + coef[4] * dx_s * dz_arr + coef[5] * dz_arr * dz_arr
        y_sf, sup = _project_to_true_surface(cx + dx_s, cz + dz_arr, y_q, is_1d_curve=True)
        # Keep the central eye span continuous (the eyelid skin curtain / eyeball backs it up during blinks),
        # only clipping extreme outer tips (|u| > 0.85) that lack cheek support!
        sup = sup | (np.abs(u_arr) <= 0.85)
        if not sup.any():
            return None
        dx_k, dz_k, u_k = dx_s[sup], dz_arr[sup], u_arr[sup]
        u_lo_s, u_hi_s = float(u_arr.min()), float(u_arr.max())
        u_mid_s = 0.5 * (u_lo_s + u_hi_s)
        u_half_s = max(0.5 * (u_hi_s - u_lo_s), 1e-5)
        u_norm = np.abs(u_k - u_mid_s) / u_half_s
        # During blinks keep proud clearance >= 0.65 so the closed lash never sinks behind the eyelid skin curtain
        taper_drop = 0.72 * (1.0 - 0.55 * blink)
        proud_taper = 1.0 - taper_drop * smoothstep(0.55, 0.99, u_norm)
        y_l = y_sf[sup] - (lash_proud * proud_scale) * proud_taper

        # Guarantee every lash point sits cleanly in front of BOTH the generated eyelid skin curtain AND
        # the local facial skin surface (including raised nasal bridge near inner corner!)
        min_clr = max(skin_depth_thick * (2.2 if blink > 0.3 else 1.6), 0.00095 if blink > 0.3 else 0.00065) * proud_scale
        pts_k_xz = np.column_stack([cx + dx_k, cz + dz_k])
        # Keep outer/inner corner tips (|u| >= 0.56) seated against local head surface (forward overshoot cap ONLY;
        # run BEFORE curtain clearance so closed blink lines NEVER sink behind the eyelid skin curtain!)
        if ref_xz_tree is not None and blink < 0.5:
            dr_c, ir_c = ref_xz_tree.query(pts_k_xz, k=min(4, len(loc_ref)))
            if dr_c.ndim == 1:
                dr_c, ir_c = dr_c[:, None], ir_c[:, None]
            y_ref_near = np.percentile(loc_ref[ir_c, 1], 20, axis=1)
            is_corner = (np.abs(u_k) >= 0.56) & (dr_c[:, 0] < rx * 0.45)
            y_l = np.where(is_corner, np.maximum(y_l, y_ref_near - rx * 0.14), y_l)
        if curtain_xyz is not None and len(curtain_xyz) >= 8:
            c_tree = cKDTree(curtain_xyz[:, [0, 2]])
            dc_n, ic_n = c_tree.query(pts_k_xz, k=min(6, len(curtain_xyz)))
            if dc_n.ndim == 1:
                dc_n, ic_n = dc_n[:, None], ic_n[:, None]
            has_c = dc_n[:, 0] < rx * 0.25
            if np.any(has_c):
                y_curt_front = np.percentile(curtain_xyz[ic_n, 1], 10, axis=1)
                y_l = np.where(has_c, np.minimum(y_l, y_curt_front - min_clr), y_l)
        if skin_xz_tree is not None:
            ds_n, is_n = skin_xz_tree.query(pts_k_xz, k=min(8, len(loc_sk)))
            if ds_n.ndim == 1:
                ds_n, is_n = ds_n[:, None], is_n[:, None]
            has_s = ds_n[:, 0] < rx * 0.26
            if np.any(has_s):
                y_sk_front = np.percentile(loc_sk[is_n, 1], 10, axis=1)
                y_sk_safe = np.maximum(y_sk_front, y_q[sup] - rx * 0.24)
                y_l = np.where(has_s, np.minimum(y_l, y_sk_safe - min_clr), y_l)

        dy_dx_l = coef[1] + 2.0 * coef[3] * dx_k + coef[4] * dz_k
        dy_dz_l = coef[2] + coef[4] * dx_k + 2.0 * coef[5] * dz_k
        nrm_l = np.column_stack([dy_dx_l, -np.ones_like(dx_k), dy_dz_l]).astype(np.float32)
        nrm_l /= np.maximum(np.linalg.norm(nrm_l, axis=1, keepdims=True), 1e-8)
        rot_l = normal_to_quat_wxyz(nrm_l)

        taper_l = 1.0 - smoothstep(taper_lo, 0.99, u_norm)
        r_th = (r_th_base * (0.45 + 0.70 * taper_l)).astype(np.float32)
        al_mul = 0.024 if sharpness >= 0.75 else 0.040
        r_al = np.full(len(dx_k), max(rx * al_mul, 0.00032), dtype=np.float32)
        r_dp = (r_th * 0.30).astype(np.float32)
        op_floor = 0.55 if sharpness >= 0.75 else 0.35
        op_l = (op_peak * (op_floor + (1.0 - op_floor) * taper_l)).astype(np.float32)

        arr_out = np.zeros(len(dx_k), dtype=dtype)
        arr_out["x"] = cx + dx_k
        arr_out["y"] = y_l
        arr_out["z"] = cz + dz_k
        arr_out["f_dc_0"], arr_out["f_dc_1"], arr_out["f_dc_2"] = stroke_fdc[0], stroke_fdc[1], stroke_fdc[2]
        arr_out["opacity"] = op_l
        arr_out["scale_0"] = np.log(r_al)
        arr_out["scale_1"] = np.log(r_th)
        arr_out["scale_2"] = np.log(r_dp)
        arr_out["rot_0"], arr_out["rot_1"], arr_out["rot_2"], arr_out["rot_3"] = rot_l[:, 0], rot_l[:, 1], rot_l[:, 2], rot_l[:, 3]
        return arr_out

    # 2a. Upper eyelash / eyeliner primary stroke (single crisp ink stroke for sharp styles; soft feather row for doll)
    op_main = 4.0 + 2.8 * sharpness
    upper_rows = [(0.0, 1.0, op_main)]
    if sharpness < 0.75:
        upper_rows.append((r_thick_base * 0.50 * (1.0 - 0.5 * blink), 0.65, 2.4))
    for dz_off, thick_mul, op_center in upper_rows:
        st_arr = _emit_stroke(u_l, dz_l_base + dz_off, fdc_l, r_thick_base * thick_mul, op_center, proud_scale=1.08)
        if st_arr is not None:
            parts.append(st_arr)

    # 2b. Optional subtle lower eyeliner (sharpens almond eye contour; fades cleanly during full blink)
    if bool(p_cfg.get("draw_lower_lash", False)) and blink < 0.85:
        lo_vis = float(1.0 - smoothstep(0.55, 0.85, blink))
        lo_alpha = float(p_cfg.get("lower_lash_alpha", 0.72)) * lo_vis
        if lo_alpha > 0.05:
            lo_range = p_cfg.get("lower_lash_u_range", (-0.65, 0.94))
            u_lo_side = np.linspace(float(lo_range[0]), float(lo_range[1]), 60, dtype=np.float32) * u_max
            u_lo_world = u_lo_side * side_sgn
            dz_lo_line = _lower_open_z(u_lo_world)
            lo_rgb = np.clip(ink_rgb * 1.15 + 0.04, 0.06, 0.40)
            fdc_lo = (lo_rgb - 0.5) / SH_C0
            r_lo_th = r_thick_base * float(p_cfg.get("lower_lash_thick_mul", 0.44))
            op_lo = float(np.log(np.clip(lo_alpha, 0.10, 0.96) / (1.0 - np.clip(lo_alpha, 0.10, 0.96))))
            st_lo = _emit_stroke(u_lo_world, dz_lo_line, fdc_lo, r_lo_th, max(op_lo, 1.4), proud_scale=0.90, taper_lo=0.35)
            if st_lo is not None:
                parts.append(st_lo)

    # 2c. Optional thin double-eyelid crease line above the upper lash
    if bool(p_cfg.get("draw_upper_crease", False)):
        cr_alpha = float(p_cfg.get("crease_alpha", 0.45)) * (1.0 - 0.55 * blink)
        if cr_alpha > 0.05:
            u_cr_side = np.linspace(-0.72, 0.84, 52, dtype=np.float32) * u_max
            u_cr_world = u_cr_side * side_sgn
            cr_off = float(p_cfg.get("crease_offset_rz", 0.30)) * rz * (1.0 - 0.45 * blink)
            dz_cr = _upper_open_z(u_cr_world) * (1.0 - 0.35 * blink) + _lower_open_z(u_cr_world) * (0.35 * blink) + cr_off
            cr_rgb = np.clip(ink_rgb * 1.35 + 0.16, 0.14, 0.55)
            fdc_cr = (cr_rgb - 0.5) / SH_C0
            r_cr_th = r_thick_base * 0.34
            op_cr = float(np.log(np.clip(cr_alpha, 0.10, 0.85) / (1.0 - np.clip(cr_alpha, 0.10, 0.85))))
            st_cr = _emit_stroke(u_cr_world, dz_cr, fdc_cr, r_cr_th, max(op_cr, 0.6), proud_scale=0.75, taper_lo=0.30)
            if st_cr is not None:
                parts.append(st_cr)

    return np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=dtype)


def detect_face_skin_mask(xyz: np.ndarray, rgb: np.ndarray, is_body: np.ndarray, surf_L: np.ndarray, surf_R: np.ndarray, face_z_range: list[float]) -> np.ndarray:
    """Data-driven facial skin detection: sample median cheek/nose-bridge color scaled to inter-ocular distance D_eye."""
    d_eye = max(float(abs(surf_L[0] - surf_R[0])), 0.015)
    dL = np.hypot(xyz[:, 0] - surf_L[0], xyz[:, 2] - surf_L[2])
    dR = np.hypot(xyz[:, 0] - surf_R[0], xyz[:, 2] - surf_R[2])
    mid_x = 0.5 * (surf_L[0] + surf_R[0])
    mid_y = 0.5 * (surf_L[1] + surf_R[1])
    mid_z = 0.5 * (surf_L[2] + surf_R[2])
    seed_m = (
        is_body
        & (np.abs(xyz[:, 0] - mid_x) < d_eye * 0.25)
        & (xyz[:, 1] < mid_y + d_eye * 0.35)
        & (xyz[:, 2] >= mid_z - d_eye * 0.45) & (xyz[:, 2] <= mid_z + d_eye * 0.15)
    )
    skin_ref = np.median(rgb[seed_m], axis=0) if seed_m.sum() >= 10 else np.array([0.95, 0.85, 0.78], dtype=np.float32)
    col_dist = np.linalg.norm(rgb - skin_ref[None, :], axis=1)
    return (
        is_body & (dL > d_eye * 0.30) & (dR > d_eye * 0.30)
        & (xyz[:, 1] < mid_y + d_eye * 0.45)
        & (xyz[:, 2] >= float(face_z_range[0])) & (xyz[:, 2] <= float(face_z_range[1]))
        & (np.abs(xyz[:, 0] - mid_x) < d_eye * 1.35)
        & (col_dist < 0.16)
    )


def apply_blink_to_master(
    master: np.ndarray,
    bones: dict,
    prop: dict,
    cols: dict,
    bL: float,
    bR: float,
    eye_style: dict | None = None,
    cfg: dict | None = None,
) -> np.ndarray:
    """Apply clean blink/wink to master PLY: hides static upper eyelash/socket rim & generates moving eyelid shell."""
    xyz = np.column_stack([master["x"], master["y"], master["z"]]).astype(np.float32)
    fdc = np.column_stack([master["f_dc_0"], master["f_dc_1"], master["f_dc_2"]]).astype(np.float32)
    rgb = np.clip(0.5 + SH_C0 * fdc, 0.0, 1.0)
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]

    pos_L, pos_R = np.array(bones["eye_L"]["head"], dtype=np.float32), np.array(bones["eye_R"]["head"], dtype=np.float32)
    surf_L, surf_R = np.array(bones["eye_L"]["meta"]["surface_center"], dtype=np.float32), np.array(bones["eye_R"]["meta"]["surface_center"], dtype=np.float32)
    r_eye = float(bones["eye_L"]["meta"]["eyeball_radius"])
    is_eye_L = np.linalg.norm(xyz - pos_L[None, :], axis=1) <= (r_eye + 0.0015)
    is_eye_R = np.linalg.norm(xyz - pos_R[None, :], axis=1) <= (r_eye + 0.0015)
    is_body = ~(is_eye_L | is_eye_R)

    is_skin = detect_face_skin_mask(xyz, rgb, is_body, surf_L, surf_R, prop["face_z_range"])
    skin_xyz, skin_fdc = xyz[is_skin], fdc[is_skin]
    skin_rgb_med = np.clip(0.5 + SH_C0 * np.median(skin_fdc, axis=0), 0.0, 1.0) if len(skin_fdc) else np.array([0.85, 0.72, 0.65], dtype=np.float32)
    skin_lum_med = float(0.299 * skin_rgb_med[0] + 0.587 * skin_rgb_med[1] + 0.114 * skin_rgb_med[2])
    skin_sc = float(np.exp(np.median(master["scale_0"][is_skin])))
    rx_e, rz_e = float(prop["eyelid_shell_rx_rz"][0]), float(prop["eyelid_shell_rx_rz"][1])

    dz_cap_L = detect_lash_ceiling_dz(xyz, rgb, is_body, surf_L, rx_e, rz_e)
    dz_cap_R = detect_lash_ceiling_dz(xyz, rgb, is_body, surf_R, rx_e, rz_e)
    dz_cap = 0.5 * (dz_cap_L + dz_cap_R)

    _, p_cfg = get_eye_preset(cfg, eye_style)
    op_body = 1.0 / (1.0 + np.exp(-np.clip(master["opacity"], -20, 20)))
    head_ref_xyz = xyz[is_body & (op_body > 0.30)]

    base = master.copy()
    for side_name, bval, pos_e, sc_c, is_eye_m in (
        ("eye_L", bL, pos_L, surf_L, is_eye_L),
        ("eye_R", bR, pos_R, surf_R, is_eye_R),
    ):
        # For crisp open-aperture styles (e.g. anime_sharp), clear any stray foreground body/skin splats
        # lingering directly inside (or bleeding via large Gaussian radius into) the open eye slit in front of the eyeball.
        if bool(p_cfg.get("open_eyelid_mask", False)):
            dx_a = (xyz[:, 0] - sc_c[0]) / max(rx_e * 0.92, 1e-5)
            dz_a = xyz[:, 2] - sc_c[2]
            y_eye_front = float(pos_e[1]) - r_eye
            sp_r = np.maximum(np.exp(master["scale_0"]), np.exp(master["scale_2"]))
            z_lo_slit = float(prop["eyelid_lash_top_bottom_z"][1])
            z_hi_slit = float(prop["eyelid_lash_top_bottom_z"][0])
            in_slit_veil = (
                is_body
                & (np.abs(dx_a) <= 1.0)
                & (dz_a + sp_r * 1.6 >= z_lo_slit * 0.90)
                & (dz_a - sp_r * 1.2 <= z_hi_slit * 0.90)
                & (xyz[:, 1] <= y_eye_front + r_eye * 0.35)
                & (xyz[:, 1] >= y_eye_front - r_eye * 1.25)
                & (is_skin | (lum > skin_lum_med * 0.62))
            )
            base["opacity"][in_slit_veil] = -12.0

        if bval > 0.05:
            # Retract eyeball slightly back during blink, hide completely when closed
            base["y"][is_eye_m] += (r_eye * 0.35) * bval
            if bval >= 0.92:
                base["opacity"][is_eye_m] = -12.0
            # Hide the FULL static upper eyelash & socket rim up to dz_cap * 1.12 (strictly below eyebrow!)
            # so zero frozen double-lash or dark upper-rim outline remains when closing!
            dx_c = (xyz[:, 0] - sc_c[0]) / max(rx_e * 1.08, 1e-5)
            dz_rel = xyz[:, 2] - sc_c[2]
            in_static_lash = (
                is_body
                & (np.abs(dx_c) <= 1.0)
                & (xyz[:, 1] < sc_c[1] + r_eye * 0.95)
                & (dz_rel >= -rz_e * 0.90)
                & (dz_rel <= dz_cap * 1.12)
                & ((~is_skin) | (lum < skin_lum_med * 0.78))
            )
            base["opacity"][in_static_lash] = -12.0

    q_L = bones["eye_L"]["meta"].get("face_quad_coef")
    q_R = bones["eye_R"]["meta"].get("face_quad_coef")
    yaw_L = float(bones["eye_L"]["meta"].get("cheek_yaw_deg", 0.0))
    pit_L = float(bones["eye_L"]["meta"].get("cheek_pitch_deg", 0.0))
    yaw_R = float(bones["eye_R"]["meta"].get("cheek_yaw_deg", 0.0))
    pit_R = float(bones["eye_R"]["meta"].get("cheek_pitch_deg", 0.0))
    lid_L = build_eyelid_shell(
        pos_L, surf_L, skin_xyz, skin_fdc, skin_sc, bL, master.dtype,
        prop["eyelid_shell_rx_rz"], prop["eyelid_lash_top_bottom_z"], cols["lash_rgb"],
        dz_top_cap=dz_cap_L, face_quad_coef=q_L, always_draw_lash=True,
        eye_style=eye_style, eye_radius=r_eye, ref_xyz=head_ref_xyz, side="eye_L", preset_params=p_cfg,
        cheek_yaw_deg=yaw_L, cheek_pitch_deg=pit_L,
    )
    lid_R = build_eyelid_shell(
        pos_R, surf_R, skin_xyz, skin_fdc, skin_sc, bR, master.dtype,
        prop["eyelid_shell_rx_rz"], prop["eyelid_lash_top_bottom_z"], cols["lash_rgb"],
        dz_top_cap=dz_cap_R, face_quad_coef=q_R, always_draw_lash=True,
        eye_style=eye_style, eye_radius=r_eye, ref_xyz=head_ref_xyz, side="eye_R", preset_params=p_cfg,
        cheek_yaw_deg=yaw_R, cheek_pitch_deg=pit_R,
    )
    return np.concatenate([base, lid_L, lid_R], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--master", default=None, help="Input merged PLY (default: outputs/step5_merged.ply, fallback v1/master.ply)")
    ap.add_argument("--skeleton", default=None, help="Input skeleton JSON (default: outputs/step2_skeleton.json, fallback v1/rig_skeleton.json)")
    ap.add_argument("--out-dir", default=None, help="Optional Z-up output directory (default: 04_face/eyes)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    work_dir = Path(args.config).resolve().parent if args.config else Path(cfg["work_dir"])
    ver_dir = work_dir / "packages" / cfg["asset_id"] / cfg["version"]
    out_zup_dir = Path(args.out_dir) if args.out_dir else (work_dir / "04_face" / "eyes")
    out_zup_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = resolve_spark_dir(work_dir) / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    prop, cols = cfg["proportions"], cfg["colors"]

    if args.master:
        master_p = Path(args.master)
    elif (work_dir / "outputs" / "step5_merged.ply").exists():
        master_p = work_dir / "outputs" / "step5_merged.ply"
    else:
        master_p = ver_dir / "master.ply"

    if args.skeleton:
        skel_p = Path(args.skeleton)
    elif (work_dir / "outputs" / "step2_skeleton.json").exists():
        skel_p = work_dir / "outputs" / "step2_skeleton.json"
    else:
        skel_p = ver_dir / "rig_skeleton.json"

    master, _ = read_ply(master_p)
    skel = json.loads(skel_p.read_text(encoding="utf-8"))
    bones = skel["bones"]
    prop = dict(prop)
    prop.update({k: v for k, v in (skel.get("eye_geometry") or {}).items() if v is not None})

    R_spark_obj = Rotation.from_euler("x", 90.0, degrees=True)
    R_spark = R_spark_obj.as_matrix().astype(np.float32)
    q_s = R_spark_obj.as_quat()
    q_spark = np.array([q_s[3], q_s[0], q_s[1], q_s[2]], dtype=np.float32)

    def to_spark(arr):
        out = arr.copy()
        p = (np.column_stack([out["x"], out["y"], out["z"]]).astype(np.float32) @ R_spark.T).astype(np.float32)
        q = np.column_stack([out["rot_0"], out["rot_1"], out["rot_2"], out["rot_3"]]).astype(np.float32)
        w1, x1, y1, z1 = q_spark
        w2, x2, y2, z2 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        qn = np.column_stack([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2]).astype(np.float32)
        qn /= np.maximum(np.linalg.norm(qn, axis=1, keepdims=True), 1e-8)
        out["x"], out["y"], out["z"] = p[:, 0], p[:, 1], p[:, 2]
        out["rot_0"], out["rot_1"], out["rot_2"], out["rot_3"] = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
        return out

    for fn, bL, bR in [("shell_open.ply", 0.0, 0.0), ("shell_closed.ply", 1.0, 1.0), ("shell_wink.ply", 1.0, 0.0)]:
        merged = apply_blink_to_master(master, bones, prop, cols, bL, bR, eye_style=skel.get("eye_style"), cfg=cfg)
        write_ply(out_zup_dir / fn, merged)
        write_ply(frames_dir / fn, to_spark(merged))
        print(f"Wrote {fn}: total={len(merged)} -> {out_zup_dir / fn}")


if __name__ == "__main__":
    main()
