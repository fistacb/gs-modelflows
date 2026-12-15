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


def _raster_front_patch(p, rgb, op, x0, y0, x1, y1, z_max=None):
    """Fast orthographic Z-buffer rasterization of front-facing splats onto a 2D RGB grid."""
    w, h = max(1, int(x1 - x0)), max(1, int(y1 - y0))
    m = (op > 0.20) & (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1)
    if z_max is not None:
        m &= p[:, 2] <= z_max
    if m.sum() < 16:
        return None
    pm, cm = p[m], rgb[m]
    order = np.argsort(pm[:, 2])
    img = np.full((h, w, 3), np.nan, float)
    ix = np.clip(np.round(pm[order, 0] - x0).astype(int), 0, w - 1)
    iy = np.clip(np.round(pm[order, 1] - y0).astype(int), 0, h - 1)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            img[np.clip(iy + dy, 0, h - 1), np.clip(ix + dx, 0, w - 1)] = cm[order]
    nan = np.isnan(img[:, :, 0])
    if nan.all():
        return None
    if nan.any():
        img[nan] = np.nanmedian(img[~nan], axis=0)
    return img


def _match_feature_3d(front_rgb, p, rgb, op, cx, cy, rx, ry):
    """Find exact 2D-to-3D (dx, dy) offset by RGB Normalized Cross-Correlation against the 3D front projection.
    Color-agnostic, immune to bangs/eyebrows, and compensates for both align rotation and IDOL registration offset.
    """
    h_img, w_img = front_rgb.shape[:2]
    if h_img < 8 or w_img < 8:
        return 0.0, 0.0, 0.0
    tx0, tx1 = max(0, int(round(cx - rx))), min(w_img, int(round(cx + rx)))
    ty0, ty1 = max(0, int(round(cy - ry))), min(h_img, int(round(cy + ry)))
    if tx1 - tx0 < 6 or ty1 - ty0 < 6:
        return 0.0, 0.0, 0.0
    tmpl = front_rgb[ty0:ty1, tx0:tx1]
    t_norm = tmpl - tmpl.mean(axis=(0, 1), keepdims=True)
    t_std = float(np.linalg.norm(t_norm))
    if t_std < 1e-4:
        return 0.0, 0.0, 0.0
    th, tw = tmpl.shape[:2]
    search = max(int(round(max(rx, ry) * 1.8)), 8)
    sx0, sx1 = max(0, tx0 - search), min(w_img, tx1 + search)
    sy0, sy1 = max(0, ty0 - search), min(h_img, ty1 + search)
    cand = _raster_front_patch(p, rgb, op, sx0, sy0, sx1, sy1)
    if cand is None or cand.shape[0] < th or cand.shape[1] < tw:
        return 0.0, 0.0, 0.0

    best_score, best_ox, best_oy = -1e9, tx0 - sx0, ty0 - sy0
    # Coarse search (stride 2) then 1px refinement around peak
    for oy in range(0, cand.shape[0] - th + 1, 2):
        for ox in range(0, cand.shape[1] - tw + 1, 2):
            sub = cand[oy:oy + th, ox:ox + tw]
            s_norm = sub - sub.mean(axis=(0, 1), keepdims=True)
            s_std = float(np.linalg.norm(s_norm))
            if s_std < 1e-6:
                continue
            sc = float(np.sum(t_norm * s_norm) / (t_std * s_std))
            if sc > best_score:
                best_score, best_ox, best_oy = sc, ox, oy
    for oy in range(max(0, best_oy - 2), min(cand.shape[0] - th + 1, best_oy + 3)):
        for ox in range(max(0, best_ox - 2), min(cand.shape[1] - tw + 1, best_ox + 3)):
            sub = cand[oy:oy + th, ox:ox + tw]
            s_norm = sub - sub.mean(axis=(0, 1), keepdims=True)
            s_std = float(np.linalg.norm(s_norm))
            if s_std < 1e-6:
                continue
            sc = float(np.sum(t_norm * s_norm) / (t_std * s_std))
            if sc > best_score:
                best_score, best_ox, best_oy = sc, ox, oy

    if best_score < 0.15:
        return 0.0, 0.0, float(best_score)
    return float(sx0 + best_ox - tx0), float(sy0 + best_oy - ty0), float(best_score)


def prepare_eye_rig(v_all, frame, front_rgb, eye_cfg, exclude_mask=None):
    """Fit front-skin quadric surface, align 2D eye/mouth specs onto the 3D face via RGB NCC,
    sample true 3D skin RGB, and repaint original 3D eye/mouth splats seamlessly to 3D skin_rgb.
    """
    p_all, _, rgb_all, op_all = unpack(v_all, *frame)
    vis = op_all > 0.1
    if exclude_mask is not None:
        vis = vis & (~exclude_mask)

    # Measure model height h_px for resolution-independent defaults (no fixed 300px magic numbers!)
    y_lo, y_hi = np.percentile(p_all[vis, 1], [1.0, 99.0]) if vis.sum() >= 16 else (p_all[:, 1].min(), p_all[:, 1].max())
    h_px = max(float(y_hi - y_lo), 1.0)
    px_unit = h_px / 300.0

    # Initial skin hint from front.png (used only to isolate skin splats before measuring true 3D skin_rgb)
    if "skin_rgb" in eye_cfg:
        skin_hint = np.array(eye_cfg["skin_rgb"], float)
    else:
        sx0, sy0, sx1, sy1 = [int(x) for x in eye_cfg["skin_sample_box"]]
        skin_hint = front_rgb[sy0:sy1, sx0:sx1].mean(axis=(0, 1))
    lash_rgb = np.array(eye_cfg.get("lash_rgb", [0.28, 0.17, 0.15]), float)

    auto_refine = bool(eye_cfg.get("auto_refine", True))
    # 1. Match eyes (& optional mouth) from front.png onto the actual 3D front projection via RGB NCC
    eye_shifts = []
    for item in eye_cfg["items"]:
        oc = [float(x) for x in item["open_center"]]
        orad = [float(x) for x in item["open_radii"]]
        if auto_refine:
            dx, dy, _ = _match_feature_3d(front_rgb, p_all, rgb_all, op_all, oc[0], oc[1], orad[0], orad[1])
        else:
            dx, dy = 0.0, 0.0
        eye_shifts.append([dx, dy])
    med_dx = float(np.median([s[0] for s in eye_shifts])) if eye_shifts else 0.0
    med_dy = float(np.median([s[1] for s in eye_shifts])) if eye_shifts else 0.0

    # 2. Shift face_box & skin_sample_box by the measured 3D face shift and sample TRUE 3D skin_rgb
    fx0, fy0, fx1, fy1 = [float(x) for x in eye_cfg["face_box"]]
    fx0, fx1 = fx0 + med_dx, fx1 + med_dx
    fy0, fy1 = fy0 + med_dy, fy1 + med_dy
    m_face_box = vis & (p_all[:, 0] >= fx0) & (p_all[:, 0] <= fx1) & (p_all[:, 1] >= fy0) & (p_all[:, 1] <= fy1)
    check(m_face_box.sum() >= 12, "too few visible points in eyes.face_box")

    if "skin_rgb" in eye_cfg:
        skin_rgb = skin_hint.copy()
    else:
        sx0, sy0, sx1, sy1 = [float(x) for x in eye_cfg["skin_sample_box"]]
        m_s3 = (
            vis
            & (p_all[:, 0] >= sx0 + med_dx) & (p_all[:, 0] <= sx1 + med_dx)
            & (p_all[:, 1] >= sy0 + med_dy) & (p_all[:, 1] <= sy1 + med_dy)
        )
        if m_s3.sum() >= 12:
            z_front_s = float(np.percentile(p_all[m_s3, 2], 75))
            m_s3f = m_s3 & (p_all[:, 2] >= z_front_s - 8.0 * px_unit)
            if m_s3f.sum() >= 8:
                skin_rgb = np.median(rgb_all[m_s3f], axis=0)
            else:
                skin_rgb = np.median(rgb_all[m_s3], axis=0)
        else:
            skin_rgb = skin_hint.copy()

    # 3. Fit front-facing skin quadric surf_fn (immune to hat brim, bangs, and back-of-head)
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

    # 4. Measure actual bangs-to-skin depth gap so iris, eyelid & repainting ALWAYS sit strictly behind bangs
    surf_p_all, _ = surf_fn(p_all[:, 0], p_all[:, 1])
    dz_signed = p_all[:, 2] - surf_p_all[:, 2]
    m_bangs = m_face_box & (skin_dist >= 0.24) & (dz_signed > 1.5 * px_unit) & (dz_signed < 28.0 * px_unit)
    gap_bangs = float(np.percentile(dz_signed[m_bangs], 25)) if m_bangs.sum() >= 12 else (4.0 * px_unit)
    auto_iris_off = float(np.clip(0.28 * gap_bangs, 0.4 * px_unit, 1.2 * px_unit))
    auto_lid_off = float(np.clip(0.55 * gap_bangs, 0.9 * px_unit, 2.2 * px_unit))

    iris_offset = float(eye_cfg.get("iris_offset", auto_iris_off))
    lid_offset = float(eye_cfg.get("lid_offset", auto_lid_off))
    if m_bangs.sum() >= 12 and eye_cfg.get("clamp_behind_bangs", True):
        lid_offset = min(lid_offset, max(0.8 * px_unit, 0.72 * gap_bangs))
        iris_offset = min(iris_offset, max(0.4 * px_unit, 0.55 * lid_offset))

    pitch = float(eye_cfg.get("pitch", 0.75 * px_unit))
    shallow_band = float(eye_cfg.get("shallow_remove_z", 10.0 * px_unit))
    repaint_z_hi = max(0.65 * gap_bangs, 2.5 * px_unit)
    repaint_mask = np.zeros(len(v_all), dtype=bool)
    drop_mask = np.zeros(len(v_all), dtype=bool)

    resolved = []
    for item, (dx, dy) in zip(eye_cfg["items"], eye_shifts):
        oc = [float(item["open_center"][0]) + dx, float(item["open_center"][1]) + dy]
        orad = [float(x) for x in item["open_radii"]]
        ic = [float(item["iris_center"][0]) + dx, float(item["iris_center"][1]) + dy]
        irad = [float(x) for x in item["iris_radii"]]
        base_ioff = [float(x) for x in item.get("img_offset", [0.0, 0.0])]
        img_off = [base_ioff[0] - dx, base_ioff[1] - dy]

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
        # Repaint original 3D eye splats (behind bangs) seamlessly to 3D skin_rgb so closed lids never leak original iris.
        # Also grow onto directly adjacent dark upper-eyelash contour splats on the face shell (stops at skin & bangs).
        cx, cy = sp["open_center"]
        rx, ry = sp["open_radii"]
        u = (p_all[:, 0] - cx) / (rx * 1.24)
        v = (p_all[:, 1] - cy) / (ry * 1.24)
        on_face_shell = (dz_signed >= -shallow_band) & (dz_signed <= repaint_z_hi)
        if exclude_mask is not None:
            on_face_shell &= ~exclude_mask
        m_rep = ((u * u + v * v) <= 1.0) & on_face_shell
        # Grow onto connected dark lash contour + its anti-aliased brown fringe touching the eye opening
        # (never jumps across skin to eyebrows, and never touches hair/bangs)
        u_raw = (p_all[:, 0] - cx) / rx
        v_raw = (p_all[:, 1] - cy) / ry
        luma_all = 0.299 * rgb_all[:, 0] + 0.587 * rgb_all[:, 1] + 0.114 * rgb_all[:, 2]
        skin_luma = float(0.299 * skin_rgb[0] + 0.587 * skin_rgb[1] + 0.114 * skin_rgb[2])
        cand_lash = (
            on_face_shell & (~m_rep)
            & ((u_raw * u_raw + v_raw * v_raw) <= 1.85 ** 2)
            & (v_raw <= 0.35)
            & (luma_all < skin_luma * 0.86)
        )
        if m_rep.any() and cand_lash.any():
            from scipy.spatial import cKDTree
            lash_idx = np.where(cand_lash)[0]
            seed_pts = p_all[m_rep]
            step_r = max(3.2 * pitch, 2.5 * px_unit)
            for _ in range(5):
                if not len(lash_idx):
                    break
                d_l, _ = cKDTree(seed_pts).query(p_all[lash_idx], k=1)
                hit = d_l <= step_r
                if not hit.any():
                    break
                m_rep[lash_idx[hit]] = True
                seed_pts = p_all[lash_idx[hit]]
                lash_idx = lash_idx[~hit]
        repaint_mask |= m_rep
        resolved.append(sp)

    # Optional surface mouth spec (independently NCC-matched onto 3D face + repainted to 3D skin_rgb)
    mouth_spec = None
    if "mouth" in eye_cfg and eye_cfg["mouth"]:
        mc_in = eye_cfg["mouth"]
        m_c2 = [float(mc_in["center"][0]), float(mc_in["center"][1])]
        mrad = [float(x) for x in mc_in["radii"]]
        if auto_refine:
            mdx, mdy, msc = _match_feature_3d(front_rgb, p_all, rgb_all, op_all, m_c2[0], m_c2[1], mrad[0], mrad[1])
            if msc < 0.15:
                mdx, mdy = med_dx, med_dy
        else:
            mdx, mdy = med_dx, med_dy
        mc = [m_c2[0] + mdx, m_c2[1] + mdy]
        base_moff = [float(x) for x in mc_in.get("img_offset", [0.0, 0.0])]
        m_ioff = [base_moff[0] - mdx, base_moff[1] - mdy]
        um = (p_all[:, 0] - mc[0]) / (mrad[0] * 1.24)
        vm = (p_all[:, 1] - mc[1]) / (mrad[1] * 1.24)
        m_rep_m = ((um * um + vm * vm) <= 1.0) & (dz_signed >= -shallow_band) & (dz_signed <= repaint_z_hi)
        if exclude_mask is not None:
            m_rep_m &= ~exclude_mask
        repaint_mask |= m_rep_m
        mouth_spec = dict(
            center=mc,
            radii=mrad,
            img_offset=m_ioff,
            skin_rgb=skin_rgb.tolist(),
            line_rgb=[float(x) for x in mc_in.get("line_rgb", (0.55 * lash_rgb + 0.45 * skin_rgb).tolist())],
            iris_offset=iris_offset,
            pitch=pitch,
        )

    # Apply seamless 3D skin repainting in-place on v_all AND recess any protruding repainted splats
    # slightly behind surf_fn so dynamic iris/lid/mouth layers sit 100% in front of the clean skin backing!
    if repaint_mask.any():
        for i in range(3):
            v_all[f"f_dc_{i}"][repaint_mask] = (float(skin_rgb[i]) - 0.5) / SH
        p_rep, cov_rep, _, _ = unpack(v_all[repaint_mask], *frame)
        z_cap = surf_p_all[repaint_mask, 2] - 0.6 * pitch
        protruding = p_rep[:, 2] > z_cap
        if protruding.any():
            rep_idx = np.where(repaint_mask)[0][protruding]
            p_fix = p_rep[protruding].copy()
            p_fix[:, 2] = z_cap[protruding]
            pack(v_all, rep_idx, p_fix, cov_rep[protruding], *frame)

    surf_fn._mouth_spec = mouth_spec
    surf_fn._repainted = int(repaint_mask.sum())
    return surf_fn, resolved, drop_mask


def iris_samples(eye_spec):
    """Sample the iris in its rest position, shared by the renderer and gaze limiter."""
    icx, icy = eye_spec["iris_center"]
    irx, iry = eye_spec["iris_radii"]
    step = float(eye_spec.get("pitch", 0.75)) * 0.85
    xs = np.arange(icx - irx * 1.1, icx + irx * 1.1 + 1e-6, step)
    ys = np.arange(icy - iry * 1.1, icy + iry * 1.1 + 1e-6, step)
    gx, gy = np.meshgrid(xs, ys)
    inside = ((gx - icx) / irx)**2 + ((gy - icy) / iry)**2 <= 1.0
    return np.column_stack((gx[inside], gy[inside]))


def iris_mask_radius(eye_spec, xy):
    center = np.asarray(eye_spec["open_center"])
    radii = np.asarray(eye_spec["open_radii"]) * 0.98
    return np.linalg.norm((xy - center) / radii, axis=1)


def iris_edge_weight(radius):
    return np.clip((1.02 - radius) / 0.12, 0.0, 1.0)


def iris_visibility(eye_spec, gaze=(0.0, 0.0), samples=None):
    points = iris_samples(eye_spec) if samples is None else samples
    radius = iris_mask_radius(eye_spec, points + np.asarray(gaze))
    return int(np.count_nonzero(radius < 1.02)), float(iris_edge_weight(radius).sum())


def limit_binocular_gaze(specs, gaze):
    """Keep a common 2D displacement for both eyes; retain 95% of rest iris visibility.

    The requested displacement remains in registered pixels. The effective travel
    is limited by the actual apertures, iris sizes and offsets, not body height.
    This does not repair an already misregistered neutral eye.
    """
    target = np.asarray(gaze, dtype=float)
    if not specs or not np.any(target):
        return tuple(target)
    samples = [iris_samples(sp) for sp in specs]
    rest = [iris_visibility(sp, samples=xy) for sp, xy in zip(specs, samples)]
    def safe(scale):
        for sp, xy, (n0, w0) in zip(specs, samples, rest):
            n, w = iris_visibility(sp, target * scale, xy)
            if n < 0.95 * n0 or w < 0.95 * w0:
                return False
        return True
    if safe(1.0):
        return tuple(target)
    lo, hi = 0.0, 1.0
    for _ in range(16):
        mid = (lo + hi) * 0.5
        if safe(mid):
            lo = mid
        else:
            hi = mid
    return tuple(target * lo)


def build_eye_layers(v_dtype, frame, front_rgb, surf_fn, eye_spec, gaze=(0.0, 0.0), blink=0.0, blink_style="neutral"):
    """Build Layer 0 (sclera bg), Layer 1 (sliding iris), Layer 2 (skin-matched thin eyelid).

    blink_style:
      - "neutral": upper lid lowers to eye bottom with downward relaxed curve (normal blink / sleep).
      - "smile" / "wink": upper lid and lower cheek meet at mid-eye with an upward-convex happy arch (^).
    """
    cx, cy = eye_spec["open_center"]
    rx, ry = eye_spec["open_radii"]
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
    step_i = pitch * 0.85
    samples = iris_samples(eye_spec)
    irgb = sample_rgb(front_rgb, samples[:, 0] + img_offset[0], samples[:, 1] + img_offset[1])
    shifted = samples + np.asarray(gaze)
    tx, ty = shifted.T
    tr = iris_mask_radius(eye_spec, shifted)
    inside = tr <= 1.02
    tx, ty, irgb, tr = tx[inside], ty[inside], irgb[inside], tr[inside]
    p1, n1 = surf_fn(tx, ty)
    p1 = p1 + iris_offset * n1
    # Fade out Layer 1 (iris) cleanly when eyelid is nearly/fully closed so no dark iris leaks through rim
    iris_vis = float(np.clip((0.96 - blink) / 0.14, 0.0, 1.0))
    op1 = iris_edge_weight(tr) * 0.97 * iris_vis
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
