"""3-layer surface-sliding movable eyes and skin-matched thin eyelids for gs-rig-v3.

Self-contained geometry helpers (no external skill import required):
  - Layer 0: Sclera / eye-opening base flush with local quadric face surface z(x, y)
  - Layer 1: Surface-sliding iris + pupil + highlight sampled directly from front.png
  - Layer 2: Skin-matched thin eyelid shell + curved lash line sitting between iris and bangs
"""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
from scipy.special import expit, logit

SH = 1.0 / np.sqrt(4.0 * np.pi)


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def columns(v, key, count):
    return np.stack([v[f"{key}_{i}"] for i in range(count)], axis=1).astype(float)


def unpack(v, basis, scale, origin):
    p = np.column_stack([v[k] for k in "xyz"]) @ basis.T * scale + origin
    r = Rotation.from_quat(np.roll(columns(v, "rot", 4), -1, axis=1)).as_matrix()
    axes = (basis @ r) * (scale * np.exp(columns(v, "scale", 3)))[:, None, :]
    cov = axes @ axes.transpose(0, 2, 1)
    rgb = np.clip(0.5 + SH * columns(v, "f_dc", 3), 0.0, 1.0)
    return p, cov, rgb, expit(v["opacity"])


def pack(v, ids, p, cov, basis, scale, origin):
    xyz = (p - origin) @ basis / scale
    values, frames = np.linalg.eigh(basis.T @ cov @ basis / (scale ** 2))
    check(np.isfinite(xyz).all() and np.all(values > 0), "invalid surface or covariance")
    frames[:, :, 0] *= np.linalg.det(frames)[:, None]
    quat = np.roll(Rotation.from_matrix(frames).as_quat(), 1, axis=1)
    for i, key in enumerate("xyz"):
        v[key][ids] = xyz[:, i]
        v[f"scale_{i}"][ids] = np.log(values[:, i]) / 2.0
    for i in range(4):
        v[f"rot_{i}"][ids] = quat[:, i]


def fit_quadric_surface(pts_xyz):
    """Fit smooth z(x, y) quadric around face centroid; returns eval_surface(x, y) -> (pos, normal)."""
    check(len(pts_xyz) >= 12, "too few face points to fit local quadric surface")
    cx, cy = float(np.median(pts_xyz[:, 0])), float(np.median(pts_xyz[:, 1]))
    u = pts_xyz[:, 0] - cx
    v = pts_xyz[:, 1] - cy
    z = pts_xyz[:, 2]
    A = np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])
    reg = np.diag([0.0, 1e-4, 1e-4, 1e-2, 1e-2, 1e-2])
    coef = np.linalg.solve(A.T @ A + reg, A.T @ z)

    def eval_surface(x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        uu = x - cx
        vv = y - cy
        zz = (coef[0] + coef[1] * uu + coef[2] * vv
              + coef[3] * uu * uu + coef[4] * uu * vv + coef[5] * vv * vv)
        dz_dx = coef[1] + 2.0 * coef[3] * uu + coef[4] * vv
        dz_dy = coef[2] + coef[4] * uu + 2.0 * coef[5] * vv
        nx, ny, nz = -dz_dx, -dz_dy, np.ones_like(zz)
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
        normal = np.stack([nx / nlen, ny / nlen, nz / nlen], axis=-1)
        pos = np.stack([x, y, zz], axis=-1)
        return pos, normal

    return eval_surface


def make_patch_splats(dtype, frame, pos, normal, step_x, step_y, rgb, opacity):
    n = len(pos)
    if n == 0:
        return np.zeros(0, dtype=dtype)
    up = np.broadcast_to(np.array([0.0, 1.0, 0.0]), normal.shape)
    tx = np.cross(up, normal)
    tx /= np.maximum(np.linalg.norm(tx, axis=-1, keepdims=True), 1e-8)
    ty = np.cross(normal, tx)
    ty /= np.maximum(np.linalg.norm(ty, axis=-1, keepdims=True), 1e-8)
    axes = np.stack([tx * (0.65 * step_x), ty * (0.65 * step_y), normal * (0.28 * min(step_x, step_y))], axis=-1)
    cov = axes @ axes.transpose(0, 2, 1)
    new = np.zeros(n, dtype=dtype)
    pack(new, slice(None), pos, cov, *frame)
    for i in range(3):
        new[f"f_dc_{i}"] = (np.clip(rgb[:, i], 0.0, 1.0) - 0.5) / SH
    new["opacity"] = logit(np.broadcast_to(opacity, (n,)).clip(0.001, 0.999))
    return new


def sample_rgb(img_rgb, x, y):
    return np.stack([
        map_coordinates(img_rgb[:, :, c], [y, x], order=1, mode="nearest")
        for c in range(3)
    ], axis=-1)


def prepare_eye_rig(v_all, frame, front_rgb, eye_cfg, exclude_mask=None):
    """Fit front-skin quadric surface, auto-measure bangs depth clearance & resolution scale,
    refine iris centers from front.png, and compute shallow eye removal mask.
    """
    p_all, _, rgb_all, op_all = unpack(v_all, *frame)
    vis = op_all > 0.1
    if exclude_mask is not None:
        vis = vis & (~exclude_mask)

    # Measure model height h_px for resolution-independent defaults (no fixed 300px magic numbers!)
    y_lo, y_hi = np.percentile(p_all[vis, 1], [1.0, 99.0]) if vis.sum() >= 16 else (p_all[:, 1].min(), p_all[:, 1].max())
    h_px = max(float(y_hi - y_lo), 1.0)
    px_unit = h_px / 300.0

    # Sample neutral eyelid skin color from front.png FIRST so we can isolate actual face skin splats
    if "skin_rgb" in eye_cfg:
        skin_rgb = np.array(eye_cfg["skin_rgb"], float)
    else:
        sx0, sy0, sx1, sy1 = [int(x) for x in eye_cfg["skin_sample_box"]]
        skin_rgb = front_rgb[sy0:sy1, sx0:sx1].mean(axis=(0, 1))
    lash_rgb = np.array(eye_cfg.get("lash_rgb", [0.28, 0.17, 0.15]), float)

    fx0, fy0, fx1, fy1 = [float(x) for x in eye_cfg["face_box"]]
    m_face_box = vis & (p_all[:, 0] >= fx0) & (p_all[:, 0] <= fx1) & (p_all[:, 1] >= fy0) & (p_all[:, 1] <= fy1)
    check(m_face_box.sum() >= 12, "too few visible points in eyes.face_box")

    # Isolate front-facing skin splats inside face_box (immune to hat brim, bangs, and back-of-head!)
    skin_dist = np.linalg.norm(rgb_all - skin_rgb[None, :], axis=1)
    m_skin_box = m_face_box & (skin_dist < 0.24)
    z_band = float(eye_cfg.get("surface_z_band", 16.0 * px_unit))
    if m_skin_box.sum() >= 24:
        face_front_z = float(np.percentile(p_all[m_skin_box, 2], 82))
        m_face_surf = m_skin_box & (np.abs(p_all[:, 2] - face_front_z) <= z_band)
        if m_face_surf.sum() < 12:
            m_face_surf = m_skin_box
    else:
        face_front_z = float(np.percentile(p_all[m_face_box, 2], 70))
        m_face_surf = m_face_box & (np.abs(p_all[:, 2] - face_front_z) <= z_band)
    surf_fn = fit_quadric_surface(p_all[m_face_surf])

    # Measure actual bangs-to-skin depth gap so iris & eyelid ALWAYS sit strictly behind bangs!
    surf_p_all, _ = surf_fn(p_all[:, 0], p_all[:, 1])
    dz_signed = p_all[:, 2] - surf_p_all[:, 2]
    m_bangs = m_face_box & (skin_dist >= 0.24) & (dz_signed > 1.5 * px_unit) & (dz_signed < 28.0 * px_unit)
    gap_bangs = float(np.percentile(dz_signed[m_bangs], 25)) if m_bangs.sum() >= 12 else (4.0 * px_unit)
    auto_iris_off = float(np.clip(0.28 * gap_bangs, 0.4 * px_unit, 1.2 * px_unit))
    auto_lid_off = float(np.clip(0.55 * gap_bangs, 0.9 * px_unit, 2.2 * px_unit))

    iris_offset = float(eye_cfg.get("iris_offset", auto_iris_off))
    lid_offset = float(eye_cfg.get("lid_offset", auto_lid_off))
    # Clamp even explicit offsets so they never poke in front of measured bangs
    if m_bangs.sum() >= 12 and eye_cfg.get("clamp_behind_bangs", True):
        lid_offset = min(lid_offset, max(0.8 * px_unit, 0.72 * gap_bangs))
        iris_offset = min(iris_offset, max(0.4 * px_unit, 0.55 * lid_offset))

    pitch = float(eye_cfg.get("pitch", 0.75 * px_unit))
    dz_surf = np.abs(dz_signed)
    drop_mask = np.zeros(len(v_all), dtype=bool)
    shallow_band = float(eye_cfg.get("shallow_remove_z", 10.0 * px_unit))
    auto_refine = bool(eye_cfg.get("auto_refine", True))
    h_img, w_img = front_rgb.shape[:2]

    resolved = []
    shifts_3d = []
    img_offs = []
    for item in eye_cfg["items"]:
        oc = [float(x) for x in item["open_center"]]
        orad = [float(x) for x in item["open_radii"]]
        ic = [float(x) for x in item["iris_center"]]
        irad = [float(x) for x in item["iris_radii"]]
        img_off = [float(x) for x in item.get("img_offset", [0.0, 0.0])]
        dx_3d, dy_3d = 0.0, 0.0

        # Auto-refine iris_center from dark iris pixels in front.png AND snap to actual 3D face-surface iris splats
        # (automatically compensates for any 2D-to-3D shift introduced by align/auto_upright or IDOL camera offset!)
        if auto_refine and h_img > 0 and w_img > 0:
            ic2d = [ic[0], ic[1]]
            x0 = max(0, int(ic[0] - irad[0] * 1.15))
            x1 = min(w_img, int(ic[0] + irad[0] * 1.15) + 1)
            y0 = max(0, int(ic[1] - irad[1] * 1.15))
            y1 = min(h_img, int(ic[1] + irad[1] * 1.15) + 1)
            if x1 > x0 + 2 and y1 > y0 + 2:
                patch = front_rgb[y0:y1, x0:x1]
                luma = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
                # Exclude bright sclera & skin; weight by darkness of iris/pupil
                w_dark = np.clip(0.68 - luma, 0.0, 1.0) ** 2
                if float(w_dark.sum()) > 1e-3:
                    yy, xx = np.mgrid[y0:y1, x0:x1]
                    rx_c = float((xx * w_dark).sum() / w_dark.sum())
                    ry_c = float((yy * w_dark).sum() / w_dark.sum())
                    ic2d[0] = float(np.clip(rx_c, ic[0] - 0.45 * orad[0], ic[0] + 0.45 * orad[0]))
                    ic2d[1] = float(np.clip(ry_c, ic[1] - 0.45 * orad[1], ic[1] + 0.45 * orad[1]))

            # Snap 3D open_center & iris_center onto the actual dark iris splats on the aligned 3D face surface
            m3_eye = (
                vis
                & (np.abs(p_all[:, 0] - ic[0]) <= orad[0] * 1.35)
                & (np.abs(p_all[:, 1] - ic[1]) <= orad[1] * 1.65)
                & (dz_signed >= -shallow_band)
                & (dz_signed <= 4.5 * px_unit)
            )
            if m3_eye.sum() >= 12:
                l3 = 0.299 * rgb_all[m3_eye, 0] + 0.587 * rgb_all[m3_eye, 1] + 0.114 * rgb_all[m3_eye, 2]
                w3 = np.clip(0.58 - l3, 0.0, 1.0) ** 2
                if float(w3.sum()) > 1e-3:
                    ic3d_x = float((p_all[m3_eye, 0] * w3).sum() / w3.sum())
                    ic3d_y = float((p_all[m3_eye, 1] * w3).sum() / w3.sum())
                    ic3d_x = float(np.clip(ic3d_x, ic[0] - 0.85 * orad[0], ic[0] + 0.85 * orad[0]))
                    ic3d_y = float(np.clip(ic3d_y, ic[1] - 0.85 * orad[1], ic[1] + 0.85 * orad[1]))
                    dx_3d = ic3d_x - ic[0]
                    dy_3d = ic3d_y - ic[1]
                    oc = [oc[0] + dx_3d, oc[1] + dy_3d]
                    ic = [ic3d_x, ic3d_y]
                    # Keep front.png texture sampling locked to the unshifted 2D iris center
                    img_off = [img_off[0] + (ic2d[0] - ic3d_x), img_off[1] + (ic2d[1] - ic3d_y)]
                else:
                    ic = ic2d
            else:
                ic = ic2d
        shifts_3d.append([dx_3d, dy_3d])
        img_offs.append(img_off)

        sp = dict(
            name=item["name"],
            open_center=oc,
            open_radii=orad,
            iris_center=ic,
            iris_radii=irad,
            img_offset=img_off,
            sclera_rgb=[float(x) for x in item.get("sclera_rgb", [0.96, 0.94, 0.92])],
            skin_rgb=skin_rgb.tolist(),
            lash_rgb=lash_rgb.tolist(),
            lid_offset=lid_offset,
            iris_offset=iris_offset,
            pitch=pitch,
        )
        cx, cy = sp["open_center"]
        rx, ry = sp["open_radii"]
        u = (p_all[:, 0] - cx) / (rx * 1.22)
        v = (p_all[:, 1] - cy) / (ry * 1.22)
        m_drop = ((u * u + v * v) <= 1.0) & (dz_surf < shallow_band)
        if exclude_mask is not None:
            m_drop &= ~exclude_mask
        drop_mask |= m_drop
        resolved.append(sp)

    # Optional surface mouth spec (inherits average 3D face shift from eyes so align rotation never misaligns mouth!)
    mouth_spec = None
    if "mouth" in eye_cfg and eye_cfg["mouth"]:
        mc_in = eye_cfg["mouth"]
        avg_shift = np.mean(shifts_3d, axis=0) if shifts_3d else np.zeros(2)
        avg_ioff = np.mean(img_offs, axis=0) if img_offs else np.zeros(2)
        mc = [float(mc_in["center"][0]) + float(avg_shift[0]), float(mc_in["center"][1]) + float(avg_shift[1])]
        mrad = [float(x) for x in mc_in["radii"]]
        m_ioff = [float(x) for x in mc_in.get("img_offset", avg_ioff.tolist())]
        # Shallow-remove original painted mouth splats so closed mouth shows clean skin
        um = (p_all[:, 0] - mc[0]) / (mrad[0] * 1.18)
        vm = (p_all[:, 1] - mc[1]) / (mrad[1] * 1.18)
        m_drop_m = ((um * um + vm * vm) <= 1.0) & (dz_surf < shallow_band)
        if exclude_mask is not None:
            m_drop_m &= ~exclude_mask
        drop_mask |= m_drop_m
        mouth_spec = dict(
            center=mc,
            radii=mrad,
            img_offset=m_ioff,
            skin_rgb=skin_rgb.tolist(),
            line_rgb=[float(x) for x in mc_in.get("line_rgb", (0.55 * lash_rgb + 0.45 * skin_rgb).tolist())],
            iris_offset=iris_offset,
            pitch=pitch,
        )
    surf_fn._mouth_spec = mouth_spec

    return surf_fn, resolved, drop_mask


def build_eye_layers(v_dtype, frame, front_rgb, surf_fn, eye_spec, gaze=(0.0, 0.0), blink=0.0, blink_style="neutral"):
    """Build Layer 0 (sclera bg), Layer 1 (sliding iris), Layer 2 (skin-matched thin eyelid).

    blink_style:
      - "neutral": upper lid lowers to eye bottom with downward relaxed curve (normal blink / sleep).
      - "smile" / "wink": upper lid and lower cheek meet at mid-eye with an upward-convex happy arch (^).
    """
    cx, cy = eye_spec["open_center"]
    rx, ry = eye_spec["open_radii"]
    icx, icy = eye_spec["iris_center"]
    irx, iry = eye_spec["iris_radii"]
    img_offset = eye_spec["img_offset"]
    sclera_rgb = np.array(eye_spec["sclera_rgb"], float)
    skin_rgb = np.array(eye_spec["skin_rgb"], float)
    lash_rgb = np.array(eye_spec["lash_rgb"], float)
    pitch = float(eye_spec.get("pitch", 0.75))
    iris_offset = float(eye_spec.get("iris_offset", 0.75))
    lid_offset = float(eye_spec.get("lid_offset", 1.35))

    # Layer 0: sclera / eye-opening base
    xs = np.arange(cx - rx * 1.15, cx + rx * 1.15 + 1e-6, pitch)
    ys = np.arange(cy - ry * 1.15, cy + ry * 1.15 + 1e-6, pitch)
    gx, gy = np.meshgrid(xs, ys)
    u_n = (gx - cx) / rx
    v_n = (gy - cy) / ry
    r2 = u_n * u_n + v_n * v_n
    m0 = r2 <= 1.05
    p0, n0 = surf_fn(gx[m0], gy[m0])
    p0 = p0 - 0.25 * pitch * n0
    edge = np.clip((np.sqrt(r2[m0]) - 0.72) / 0.33, 0.0, 1.0)[:, None]
    top_shadow = np.clip((0.15 - v_n[m0]) / 1.15, 0.0, 1.0)[:, None] * 0.14
    sclera_vis = float(np.clip((0.96 - blink) / 0.16, 0.0, 1.0))
    rgb0_open = sclera_rgb * (1.0 - top_shadow) * (1.0 - edge) + skin_rgb * edge
    rgb0 = rgb0_open * sclera_vis + skin_rgb * (1.0 - sclera_vis)
    s_bg = make_patch_splats(v_dtype, frame, p0, n0, pitch, pitch, rgb0, np.full(len(p0), 0.96))

    # Layer 1: surface-sliding iris sampled from front.png
    du, dv = gaze
    step_i = pitch * 0.85
    ixs = np.arange(icx - irx * 1.1, icx + irx * 1.1 + 1e-6, step_i)
    iys = np.arange(icy - iry * 1.1, icy + iry * 1.1 + 1e-6, step_i)
    igx, igy = np.meshgrid(ixs, iys)
    iu = (igx - icx) / irx
    iv = (igy - icy) / iry
    mi = (iu * iu + iv * iv) <= 1.0
    irgb = sample_rgb(front_rgb, igx[mi] + img_offset[0], igy[mi] + img_offset[1])
    tx = igx[mi] + du
    ty = igy[mi] + dv
    tu = (tx - cx) / (rx * 0.98)
    tv = (ty - cy) / (ry * 0.98)
    tr = np.sqrt(tu * tu + tv * tv)
    inside = tr <= 1.02
    tx, ty, irgb, tr = tx[inside], ty[inside], irgb[inside], tr[inside]
    p1, n1 = surf_fn(tx, ty)
    p1 = p1 + iris_offset * n1
    # Fade out Layer 1 (iris) cleanly when eyelid is nearly/fully closed so no dark iris leaks through rim
    iris_vis = float(np.clip((0.96 - blink) / 0.14, 0.0, 1.0))
    op1 = np.clip((1.02 - tr) / 0.12, 0.0, 1.0) * 0.97 * iris_vis
    s_iris = make_patch_splats(v_dtype, frame, p1, n1, step_i, step_i, irgb, op1)

    # Layer 2: thin skin-matched eyelid shell + curved lash line
    exs = np.arange(cx - rx * 1.24, cx + rx * 1.24 + 1e-6, pitch)
    eys = np.arange(cy - ry * 1.24, cy + ry * 1.24 + 1e-6, pitch)
    egx, egy = np.meshgrid(exs, eys)
    eu = (egx - cx) / rx
    ev = (egy - cy) / ry
    er2 = eu * eu + ev * ev
    arch_shape = 1.0 - np.clip(eu * eu, 0.0, 1.2)

    if blink_style in ("smile", "wink"):
        # Upper lid and lower cheek meet near mid-eye (v_meet) with an upward-convex happy arch (^)
        v_meet = 0.14
        upper_v = -0.82 + blink * (v_meet - (-0.82))
        lower_v = 1.08 - blink * (1.08 - v_meet)
        upper_arch = 0.24 + 0.18 * blink
        lower_arch = 0.08 + 0.34 * blink
        upper_curve = upper_v - upper_arch * arch_shape
        lower_curve = lower_v - lower_arch * arch_shape
        dist_to_lash = ev - upper_curve
        lash_half_w = 0.16 + 0.08 * blink
        is_lash = np.abs(dist_to_lash) <= lash_half_w
        if blink <= 0.02:
            ml = (er2 <= 1.20) & is_lash
        else:
            ml = (er2 <= 1.28) & ((ev <= upper_curve + lash_half_w) | (ev >= lower_curve - 0.08))
    else:
        # Upper lid lowers to v_meet and lower lid rises to meet it so blink=1.0 seals 100% of the eye opening
        v_meet = 0.62
        lid_bottom_v = -0.82 + blink * (v_meet - (-0.82))
        lower_v = 1.16 - blink * (1.16 - v_meet)
        arch_amp = 0.24 * (1.0 - blink) - 0.16 * blink
        curve_v = lid_bottom_v - arch_amp * arch_shape
        lower_curve = lower_v - (-0.16 * blink) * arch_shape
        dist_to_lash = ev - curve_v
        lash_half_w = 0.15
        is_lash = np.abs(dist_to_lash) <= 0.14
        if blink <= 0.02:
            ml = (er2 <= 1.20) & is_lash
        else:
            ml = (er2 <= 1.30) & ((ev <= curve_v + 0.16) | (ev >= lower_curve - 0.10))

    lx, ly = egx[ml], egy[ml]
    ldist = dist_to_lash[ml]
    ler = np.sqrt(er2[ml])
    p2, n2 = surf_fn(lx, ly)
    p2 = p2 + lid_offset * n2
    lash_w = np.clip(1.0 - np.abs(ldist) / lash_half_w, 0.0, 1.0)[:, None]
    rgb2 = skin_rgb * (1.0 - lash_w) + lash_rgb * lash_w
    op2 = np.clip((1.30 - ler) / 0.20, 0.0, 1.0) * 0.98
    s_lid = make_patch_splats(v_dtype, frame, p2, n2, pitch, pitch, rgb2, op2)
    return s_bg, s_iris, s_lid


def build_mouth_layer(v_dtype, frame, front_rgb, surf_fn, mouth_spec, mouth_open=1.0):
    """Build surface-hugging dynamic mouth layer (mouth_open in [0.0, 1.0]).
    - mouth_open=1.0 reproduces the character's open mouth sampled from front.png.
    - mouth_open=0.0 seals the opening seamlessly with skin_rgb + a soft closed-mouth smile curve.
    """
    m_open = float(np.clip(mouth_open, 0.0, 1.0))
    cx, cy = mouth_spec["center"]
    rx, ry = mouth_spec["radii"]
    img_off = mouth_spec["img_offset"]
    skin_rgb = np.array(mouth_spec["skin_rgb"], float)
    line_rgb = np.array(mouth_spec["line_rgb"], float)
    pitch = float(mouth_spec.get("pitch", 0.75))
    iris_offset = float(mouth_spec.get("iris_offset", 0.75))

    xs = np.arange(cx - rx * 1.22, cx + rx * 1.22 + 1e-6, pitch)
    ys = np.arange(cy - ry * 1.22, cy + ry * 1.22 + 1e-6, pitch)
    gx, gy = np.meshgrid(xs, ys)
    u = (gx - cx) / rx
    v = (gy - cy) / ry
    r2 = u * u + v * v
    m0 = r2 <= 1.22

    # Base skin cover flush on face surface
    p_base, n_base = surf_fn(gx[m0], gy[m0])
    p_base = p_base + (0.35 * iris_offset) * n_base
    r_val = np.sqrt(r2[m0])
    # Soft closed-mouth line appears smoothly as mouth closes (m_open < 0.30)
    close_w = float(np.clip((0.30 - m_open) / 0.30, 0.0, 1.0))
    u0, v0 = u[m0], v[m0]
    line_curve = -0.18 + 0.22 * (1.0 - np.clip(u0 * u0, 0.0, 1.0))
    in_line = (np.abs(u0) <= 0.72) & (np.abs(v0 - line_curve) <= 0.22)
    lw = np.where(in_line, np.clip(1.0 - np.abs(v0 - line_curve) / 0.22, 0.0, 1.0), 0.0) * close_w
    rgb_base = skin_rgb[None, :] * (1.0 - lw[:, None]) + line_rgb[None, :] * lw[:, None]
    op_base = np.clip((1.22 - r_val) / 0.22, 0.0, 1.0) * 0.97
    s_base = make_patch_splats(v_dtype, frame, p_base, n_base, pitch, pitch, rgb_base, op_base)

    if m_open <= 0.08:
        return s_base

    # Open-mouth layer sampled from front.png, scaled vertically around upper lip (v_top = -0.75)
    v_top = -0.75
    cy_top = cy + v_top * ry
    step_m = pitch * 0.88
    mxs = np.arange(cx - rx * 1.05, cx + rx * 1.05 + 1e-6, step_m)
    mys = np.arange(cy_top, cy_top + 1.85 * ry * m_open + 1e-6, step_m)
    if len(mys) == 0:
        return s_base
    mgx, mgy = np.meshgrid(mxs, mys)
    mu = (mgx - cx) / rx
    # Map scaled Y back to full open-mouth Y in front.png
    src_y = cy_top + (mgy - cy_top) / max(m_open, 0.12)
    mv_src = (src_y - cy) / ry
    mr2 = mu * mu + mv_src * mv_src
    mm = mr2 <= 1.02
    if not mm.any():
        return s_base
    mrgb = sample_rgb(front_rgb, mgx[mm] + img_off[0], src_y[mm] + img_off[1])
    pm, nm = surf_fn(mgx[mm], mgy[mm])
    pm = pm + iris_offset * nm
    op_open = np.clip((1.02 - np.sqrt(mr2[mm])) / 0.18, 0.0, 1.0) * 0.97 * float(np.clip((m_open - 0.08) / 0.18, 0.0, 1.0))
    s_open = make_patch_splats(v_dtype, frame, pm, nm, step_m, step_m, mrgb, op_open)
    return np.concatenate([s_base, s_open])
