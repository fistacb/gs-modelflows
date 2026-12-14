"""All geometry is in registered front pixels, with positive depth toward the camera."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
from scipy.special import expit, logit

SH = 1 / np.sqrt(4 * np.pi)


def check(test, message):
    if not test:
        raise ValueError(message)


def columns(v, key, count):
    return np.stack([v[f"{key}_{i}"] for i in range(count)], axis=1).astype(float)


def unpack(v, basis, scale, origin):
    p = np.column_stack([v[key] for key in "xyz"]) @ basis.T * scale + origin
    r = Rotation.from_quat(np.roll(columns(v, "rot", 4), -1, axis=1)).as_matrix()
    axes = (basis @ r) * (scale * np.exp(columns(v, "scale", 3)))[:, None, :]
    cov = axes @ axes.transpose(0, 2, 1)
    rgb = np.clip(.5 + SH * columns(v, "f_dc", 3), 0, 1)
    return p, cov, rgb, expit(v["opacity"])


def pack(v, ids, p, cov, basis, scale, origin):
    xyz = (p - origin) @ basis / scale
    values, frames = np.linalg.eigh(basis.T @ cov @ basis / scale**2)
    check(np.isfinite(xyz).all() and np.all(values > 0), "invalid surface or covariance")
    frames[:, :, 0] *= np.linalg.det(frames)[:, None]
    quat = np.roll(Rotation.from_matrix(frames).as_quat(), 1, axis=1)
    for i, key in enumerate("xyz"):
        v[key][ids] = xyz[:, i]
        v[f"scale_{i}"][ids] = np.log(values[:, i]) / 2
    for i in range(4):
        v[f"rot_{i}"][ids] = quat[:, i]


def indices(values, n, empty=False, base=None, record=None):
    if isinstance(values, (str, Path)):
        path = (Path(base) / values if base is not None else Path(values)).resolve()
        check(path.is_file(), f"ID file not found: {values}")
        suffix = path.suffix.lower()
        if suffix == ".npy":
            a = np.load(path, allow_pickle=False)
        elif suffix == ".json":
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict) and "ids" in raw:
                raw = raw["ids"]
            a = np.asarray(raw)
        elif suffix == ".txt":
            tokens = []
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                line = line.split("#", 1)[0].strip()
                if line:
                    tokens.extend(tok for tok in line.replace(",", " ").split() if tok)
            try:
                a = np.array([int(tok) for tok in tokens], dtype=int)
            except ValueError as e:
                raise ValueError(f"invalid integer in ID file: {values}") from e
        else:
            raise ValueError(f"unsupported ID file format (use .npy, .json, or .txt): {values}")
        if record is not None:
            record[str(values)] = hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        a = np.asarray(values)
    if empty and not a.size:
        return np.empty(0, int)
    check(a.ndim == 1 and a.dtype.kind in "iu" and len(a) and
          a.min() >= 0 and a.max() < n and len(np.unique(a)) == len(a), "invalid point IDs")
    return a.astype(int, copy=False)


def rigid_transform(v, frame, ids, pivot, rot_mat, delta):
    p, cov, _, _ = unpack(v, *frame)
    moved = (p[ids] - pivot) @ rot_mat.T + pivot + delta
    cov_new = rot_mat @ cov[ids] @ rot_mat.T
    pack(v, ids, moved, cov_new, *frame)
    return int(len(ids))


def _longest_run_width(mask_2d, y0, y1):
    """Median width of the longest contiguous opaque horizontal run per row in [y0, y1).
    Automatically ignores detached props (rods, orbs, weapons, wings) floating behind the body.
    """
    ws = []
    h = mask_2d.shape[0]
    for y in range(max(0, int(y0)), min(h, int(y1))):
        row = mask_2d[y]
        if not row.any():
            continue
        padded = np.r_[False, row, False]
        starts = np.where(~padded[:-1] & padded[1:])[0]
        ends = np.where(padded[:-1] & ~padded[1:])[0]
        ws.append(int((ends - starts).max()))
    return float(np.median(ws)) if ws else 0.0


def _apply_side_thickness(v, frame, ids, side_path, strength=0.75, max_z_scale=1.65):
    """Restore Z-depth thickness from an approved side-view RGBA silhouette without altering front (x, y)
    or widening the dark 2D ink-outline seam along z_mid.
    """
    from PIL import Image
    from scipy.ndimage import gaussian_filter1d

    with Image.open(side_path) as im:
        side = np.asarray(im.convert("RGBA"))
    alpha = side[:, :, 3] > 128
    ys, xs = np.where(alpha)
    check(len(ys) >= 64, "side_image has too few opaque pixels")
    ys0, ys1 = float(ys.min()), float(ys.max())
    h_side = max(ys1 - ys0, 1.0)

    p, cov, rgb, op = unpack(v, *frame)
    vis = op[ids] > 0.15
    pts = p[ids][vis] if vis.sum() >= 64 else p[ids]
    ym0, ym1 = [float(x) for x in np.percentile(pts[:, 1], [0.5, 99.5])]
    h_3d = max(ym1 - ym0, 1.0)

    n_bins = 16
    edges = np.linspace(0.05, 0.97, n_bins + 1)
    u_centers = 0.5 * (edges[:-1] + edges[1:])
    raw_scales = np.ones(n_bins, float)
    z_mids = np.full(n_bins, float(np.median(pts[:, 2])), float)
    z_spans = np.full(n_bins, max(float(np.percentile(pts[:, 2], 90) - np.percentile(pts[:, 2], 10)), 1.0), float)

    for k in range(n_bins):
        u0, u1 = edges[k], edges[k + 1]
        d_side_px = _longest_run_width(alpha, ys0 + u0 * h_side, ys0 + u1 * h_side)
        mm = (pts[:, 1] >= ym0 + u0 * h_3d) & (pts[:, 1] < ym0 + u1 * h_3d)
        if d_side_px >= 4.0 and mm.sum() >= 16:
            d_side = d_side_px / h_side
            d_3d = float(np.percentile(pts[mm, 2], 96) - np.percentile(pts[mm, 2], 4)) / h_3d
            if d_3d > 0.03:
                ratio = d_side / d_3d
                # Blend toward 1.0 by strength and clamp to [1.0, max_z_scale] (only inflates flat regions)
                s_k = 1.0 + float(strength) * (ratio - 1.0)
                raw_scales[k] = float(np.clip(s_k, 1.0, float(max_z_scale)))
            z_mids[k] = float(np.median(pts[mm, 2]))
            z_spans[k] = max(float(np.percentile(pts[mm, 2], 92) - np.percentile(pts[mm, 2], 8)), 1.0)

    # Smooth profile along height so head -> torso -> boots transitions are C-infinity smooth
    s_smooth = gaussian_filter1d(raw_scales, sigma=1.4, mode="nearest")
    z_smooth = gaussian_filter1d(z_mids, sigma=2.0, mode="nearest")
    span_smooth = gaussian_filter1d(z_spans, sigma=1.8, mode="nearest")
    y_knots = ym0 + u_centers * h_3d

    # Evaluate s_z(y), z_mid(y), and analytic d(z_new)/dy for exact covariance Jacobian
    y_all = p[ids, 1]
    s_y = np.interp(y_all, y_knots, s_smooth)
    zm_y = np.interp(y_all, y_knots, z_smooth)
    sp_y = np.maximum(np.interp(y_all, y_knots, span_smooth), 1.0)
    dy_eps = max(0.005 * h_3d, 1e-3)
    ds_dy = (np.interp(y_all + dy_eps, y_knots, s_smooth) - np.interp(y_all - dy_eps, y_knots, s_smooth)) / (2.0 * dy_eps)
    dzm_dy = (np.interp(y_all + dy_eps, y_knots, z_smooth) - np.interp(y_all - dy_eps, y_knots, z_smooth)) / (2.0 * dy_eps)

    z_rel = p[ids, 2] - zm_y
    p_new = p[ids].copy()
    p_new[:, 2] = zm_y + s_y * z_rel

    # Smooth, continuous seam-aware covariance Z scaling & side-seam outline recoloring (zero effect when s_y == 1.0):
    # - Shell overlap boost scales smoothly with stretch amount (s_y - 1.0) so unstretched regions (head/face) never puff up.
    # - Dark 2D front-outline splats right at z_mid are blended toward their nearest bright front/back shell neighbors
    #   so the 90-deg side view has no dark vertical ink seam!
    stretch_amt = np.maximum(s_y - 1.0, 0.0)
    luma = 0.299 * rgb[ids, 0] + 0.587 * rgb[ids, 1] + 0.114 * rgb[ids, 2]
    luma_med = float(np.median(luma[vis])) if vis.any() else float(np.median(luma))
    near_mid = np.abs(z_rel) < (0.18 * sp_y)
    dark_seam = near_mid & (luma < luma_med * 0.90) & (stretch_amt > 0.15)
    seam_suppress = np.clip(1.0 - 0.35 * stretch_amt, 0.75, 1.0)
    cov_z_scale = np.where(dark_seam, seam_suppress, s_y * (1.0 + 0.25 * stretch_amt))

    J = np.broadcast_to(np.eye(3), (len(ids), 3, 3)).copy()
    J[:, 2, 1] = dzm_dy * (1.0 - s_y) + ds_dy * z_rel
    J[:, 2, 2] = cov_z_scale
    cov_new = J @ cov[ids] @ J.transpose(0, 2, 1)
    pack(v, ids, p_new, cov_new, *frame)

    if dark_seam.any():
        bright_shell = vis & (~near_mid) & (luma >= luma_med * 0.85)
        if bright_shell.sum() >= 16:
            from scipy.spatial import cKDTree
            b_idx = np.where(bright_shell)[0]
            s_idx = np.where(dark_seam)[0]
            k_nb = min(8, len(b_idx))
            _, nn_b = cKDTree(p_new[b_idx]).query(p_new[s_idx], k=k_nb)
            if k_nb == 1:
                nn_b = nn_b[:, None]
            nbr_rgb = np.median(rgb[ids][b_idx[nn_b]], axis=1)
            blend = np.clip(stretch_amt[s_idx] / 0.55, 0.0, 0.82)[:, None]
            rgb_recol = rgb[ids][s_idx] * (1.0 - blend) + nbr_rgb * blend
            g_ids = ids[s_idx]
            for i in range(3):
                v[f"f_dc_{i}"][g_ids] = (np.clip(rgb_recol[:, i], 0.0, 1.0) - 0.5) / SH

    # Density-preserving Z-subdivision on stretched regions (s_y > 1.12):
    # Instead of dropping local point density when stretching by s_y, insert interpolated splats proportional
    # to (s_y - 1.0) between matched front/back rim pairs across z_mid so 3D point density stays constant!
    v_bridge = None
    stretched_body = vis & (stretch_amt > 0.12)
    front_rim = stretched_body & (z_rel > 0.08 * sp_y) & (z_rel < 0.48 * sp_y)
    back_rim = stretched_body & (z_rel < -0.08 * sp_y) & (z_rel > -0.48 * sp_y)
    if front_rim.sum() >= 32 and back_rim.sum() >= 32:
        from scipy.spatial import cKDTree
        f_idx = np.where(front_rim)[0]
        b_idx = np.where(back_rim)[0]
        xy_tol = max(0.014 * h_3d, 2.0)
        d_xy, nn_b = cKDTree(p_new[b_idx, :2]).query(p_new[f_idx, :2], k=1)
        z_gap = p_new[f_idx, 2] - p_new[b_idx[nn_b], 2]
        ok_br = (d_xy <= xy_tol) & (z_gap > 1.8 * xy_tol) & (z_gap < 0.38 * h_3d)
        if ok_br.any():
            fi = f_idx[ok_br]
            bi = b_idx[nn_b[ok_br]]
            # Target added points proportional to stretch factor (s_y - 1.0) to preserve surface density
            mean_stretch = float(np.mean(stretch_amt[fi]))
            n_layers = 2 if mean_stretch >= 0.45 else 1
            ts = [0.35, 0.65] if n_layers == 2 else [0.50]
            # Keep total added points proportional to stretched region size (up to ~35% of cloud)
            max_per_layer = max(512, int(len(ids) * min(0.35, mean_stretch * 0.5) / n_layers))
            if len(fi) > max_per_layer:
                step = max(1, len(fi) // max_per_layer)
                fi, bi = fi[::step][:max_per_layer], bi[::step][:max_per_layer]
            chunks = []
            for t_interp in ts:
                p_mid = (1.0 - t_interp) * p_new[bi] + t_interp * p_new[fi]
                cov_mid = (1.0 - t_interp) * cov_new[bi] + t_interp * cov_new[fi]
                # Keep crisp, density-matched Z covariance spanning the sub-step cleanly without horizontal halo blur
                dz_step = np.clip((0.26 / (n_layers + 1)) * (p_new[fi, 2] - p_new[bi, 2]), 1.0, 0.012 * h_3d)
                cov_mid[:, 2, 2] = np.minimum(np.maximum(cov_mid[:, 2, 2], dz_step ** 2), (0.015 * h_3d) ** 2)
                rgb_mid = (1.0 - t_interp) * rgb[ids[bi]] + t_interp * rgb[ids[fi]]
                vc = v[ids[fi]].copy()
                pack(vc, slice(None), p_mid, cov_mid, *frame)
                for i in range(3):
                    vc[f"f_dc_{i}"] = (np.clip(rgb_mid[:, i], 0.0, 1.0) - 0.5) / SH
                chunks.append(vc)
            v_bridge = np.concatenate(chunks)

    info = dict(
        thickness_scale_min=round(float(s_smooth.min()), 3),
        thickness_scale_max=round(float(s_smooth.max()), 3),
        thickness_profile=[round(float(x), 3) for x in s_smooth[::3]],
        seam_splats_suppressed=int(dark_seam.sum()),
        seam_bridge_added=int(len(v_bridge)) if v_bridge is not None else 0,
    )
    return info, v_bridge


def _apply_head_neck_align(v, frame, ids, face_box, side_image_path=None, strength=0.88):
    """Correct IDOL's forward-shifted head/neck posture ("turtle neck") by aligning the
    3D head-to-torso Z-center offset to the side_image (or 0.0 plumb alignment) using a
    volume-preserving (det J == 1) smooth cubic Z-shear across the neck/collar band.
    """
    from PIL import Image as _PILImage

    fx0, fy0, fx1, fy1 = [float(x) for x in face_box]
    fcx = 0.5 * (fx0 + fx1)
    p, cov, _, op = unpack(v, *frame)
    vis = op[ids] > 0.15
    if vis.sum() < 48:
        return dict(head_neck_align_applied=False, head_neck_align_reason="too_few_pts")

    pts_v = p[ids[vis]]
    y3_0, y3_1 = float(np.percentile(pts_v[:, 1], 0.5)), float(np.percentile(pts_v[:, 1], 99.5))
    h3 = max(y3_1 - y3_0, 1.0)
    core = np.abs(p[ids, 0] - fcx) <= 0.10 * h3

    m_head = vis & core & (p[ids, 1] >= fy0) & (p[ids, 1] <= fy1)
    m_torso = vis & core & (p[ids, 1] >= fy1 + 0.06 * h3) & (p[ids, 1] <= fy1 + 0.36 * h3)
    if m_head.sum() < 16 or m_torso.sum() < 16:
        return dict(head_neck_align_applied=False, head_neck_align_reason="sparse_head_or_torso")

    z_head = 0.5 * float(np.percentile(p[ids[m_head], 2], 10) + np.percentile(p[ids[m_head], 2], 90))
    z_torso = 0.5 * float(np.percentile(p[ids[m_torso], 2], 10) + np.percentile(p[ids[m_torso], 2], 90))
    cur_offset = z_head - z_torso

    # Target head-to-torso forward offset from side_image (default 0.0 = plumb upright)
    target_offset = 0.0
    if side_image_path is not None:
        with _PILImage.open(side_image_path) as im:
            sa = np.asarray(im.convert("RGBA"))[:, :, 3] > 128
        ys_s = np.where(sa.any(axis=1))[0]
        if len(ys_s) >= 32:
            ys0, ys1 = float(ys_s[0]), float(ys_s[-1])
            hs = max(ys1 - ys0, 1.0)
            scale_y = hs / h3

            def _side_band_cx(y3_a, y3_b):
                r0 = max(0, int(round(ys0 + (y3_a - y3_0) * scale_y)))
                r1 = min(sa.shape[0] - 1, int(round(ys0 + (y3_b - y3_0) * scale_y)))
                mids = []
                for r in range(r0, r1 + 1):
                    row = sa[r]
                    if not row.any():
                        continue
                    padded = np.concatenate([[False], row, [False]])
                    d = np.diff(padded.astype(int))
                    starts = np.where(d == 1)[0]
                    ends = np.where(d == -1)[0]
                    k = int(np.argmax(ends - starts))
                    mids.append(0.5 * (starts[k] + ends[k] - 1))
                return float(np.median(mids)) if mids else None

            cx_h = _side_band_cx(fy0, fy1)
            cx_t = _side_band_cx(fy1 + 0.06 * h3, fy1 + 0.36 * h3)
            if cx_h is not None and cx_t is not None:
                # Determine facing sign from front-most side edge of head vs torso or assume left (-X) if head is left of mid
                xs_s = np.where(sa.any(axis=0))[0]
                # Use sign_s = -1 if side faces left (standard sheet), check chin/nose skew relative to longest run
                # Even simpler: target_offset is usually small (< 0.04*h3); keep signed magnitude bounded
                raw_off = abs(cx_h - cx_t) / scale_y
                if raw_off <= 0.06 * h3:
                    target_offset = 0.0 if raw_off < 0.015 * h3 else float(np.sign(cur_offset) * raw_off * 0.5)

    dz_shift = float(np.clip(float(strength) * (target_offset - cur_offset), -0.14 * h3, 0.14 * h3))
    if abs(dz_shift) < 0.012 * h3:
        return dict(head_neck_align_applied=False, head_neck_align_offset=round(cur_offset, 2))

    # Smooth C1 cubic S-curve transition across the neck/collar band [y_top, y_bot]
    y_top = fy1 - 0.01 * h3
    y_bot = fy1 + 0.10 * h3
    band_h = max(y_bot - y_top, 1.0)
    t = np.clip((p[ids, 1] - y_top) / band_h, 0.0, 1.0)
    wy = 1.0 - (t * t * (3.0 - 2.0 * t))
    dwy_dy = np.where((t > 0.0) & (t < 1.0), -6.0 * t * (1.0 - t) / band_h, 0.0)

    active = wy > 0.0
    idx_a = np.where(active)[0]
    p_a = p[ids[idx_a]].copy()
    p_a[:, 2] += dz_shift * wy[idx_a]

    # Exact Jacobian J (pure Z-shear in Y -> det(J) == 1.0, 100% volume-preserving!)
    J = np.broadcast_to(np.eye(3), (len(idx_a), 3, 3)).copy()
    J[:, 2, 1] = dz_shift * dwy_dy[idx_a]
    cov_a = J @ cov[ids[idx_a]] @ J.transpose(0, 2, 1)
    pack(v, ids[idx_a], p_a, cov_a, *frame)
    return dict(
        head_neck_align_applied=True,
        head_neck_align_offset_before=round(cur_offset, 2),
        head_neck_align_dz=round(dz_shift, 2),
        head_neck_align_points=int(len(idx_a)),
    )


def _apply_side_face_profile(v, frame, ids, face_box, side_image_path, strength=0.78):
    """Align the front-face vertical Z silhouette (forehead -> eye -> nose/cheek -> chin)
    to the approved side_image using normalized face-skin height matching and a round
    cheek-to-ear horizontal arc, eliminating IDOL's backward-tilted flat-mask profile.
    """
    from PIL import Image as _PILImage
    from scipy.ndimage import gaussian_filter1d, label

    fx0, fy0, fx1, fy1 = [float(x) for x in face_box]
    fcx = 0.5 * (fx0 + fx1)
    fw = max(fx1 - fx0, 1.0)
    fh = max(fy1 - fy0, 1.0)

    p, cov, rgb, op = unpack(v, *frame)
    vis = op[ids] > 0.15
    in_h_raw = vis & (p[ids, 1] >= fy0 - 0.25 * fh) & (p[ids, 1] <= fy1 + 0.20 * fh) & (np.abs(p[ids, 0] - fcx) <= 0.70 * fw)
    if in_h_raw.sum() < 32:
        return dict(side_face_profile_applied=False, side_face_profile_reason="too_few_head_pts")
    z_med_head = float(np.median(p[ids[in_h_raw], 2]))

    # Auto-detect 3D face skin RGB from front-center of face_box (design-agnostic)
    in_fc = vis & (np.abs(p[ids, 0] - fcx) <= 0.35 * fw) & (p[ids, 1] >= fy0 + 0.15 * fh) & (p[ids, 1] <= fy1) & (p[ids, 2] > z_med_head)
    if in_fc.sum() < 24:
        return dict(side_face_profile_applied=False, side_face_profile_reason="too_few_front_face_pts")
    rgb_fc = rgb[ids[in_fc]]
    luma_fc = 0.299 * rgb_fc[:, 0] + 0.587 * rgb_fc[:, 1] + 0.114 * rgb_fc[:, 2]
    bright_fc = rgb_fc[luma_fc >= np.percentile(luma_fc, 55)]
    if len(bright_fc) < 8:
        return dict(side_face_profile_applied=False, side_face_profile_reason="no_bright_skin_pts")
    skin_rgb = np.median(bright_fc, axis=0)

    skin_3d = (
        vis & (p[ids, 0] >= fx0) & (p[ids, 0] <= fx1) &
        (p[ids, 1] >= fy0) & (p[ids, 1] <= fy1) &
        (p[ids, 2] > z_med_head) &
        (np.linalg.norm(rgb[ids] - skin_rgb[None, :], axis=1) < 0.20)
    )
    if skin_3d.sum() < 24:
        return dict(side_face_profile_applied=False, side_face_profile_reason="too_few_3d_skin_pts")
    y3_top = float(np.percentile(p[ids[skin_3d], 1], 3))
    y3_bot = float(np.percentile(p[ids[skin_3d], 1], 98))
    fh_s = y3_bot - y3_top
    if fh_s < 0.25 * fh:
        return dict(side_face_profile_applied=False, side_face_profile_reason="degenerate_3d_skin_span")

    # Locate the silhouette-touching face skin connected component in side_image
    with _PILImage.open(side_image_path) as im:
        sim = np.asarray(im.convert("RGBA"))
    sa = sim[:, :, 3] > 128
    ys_s = np.where(sa.any(axis=1))[0]
    xs_s = np.where(sa.any(axis=0))[0]
    if len(ys_s) < 32 or len(xs_s) < 16:
        return dict(side_face_profile_applied=False, side_face_profile_reason="empty_side_image")
    srgb = sim[:, :, :3].astype(np.float64) / 255.0
    y3_min_all, y3_max_all = float(np.percentile(p[ids[vis], 1], 0.5)), float(np.percentile(p[ids[vis], 1], 99.5))
    ch_s = float(ys_s[-1] - ys_s[0])
    scale_body = ch_s / max(y3_max_all - y3_min_all, 1.0)

    sy_lo = max(0, int(ys_s[0] + (y3_top - y3_min_all) * scale_body - 0.03 * ch_s))
    sy_hi = min(sim.shape[0] - 1, int(ys_s[0] + (y3_bot - y3_min_all) * scale_body + 0.06 * ch_s))
    cy_exp_s = ys_s[0] + (0.5 * (y3_top + y3_bot) - y3_min_all) * scale_body

    skin_mask_s = sa & (np.linalg.norm(srgb - skin_rgb[None, None, :], axis=2) < 0.22)
    skin_band = np.zeros_like(skin_mask_s)
    skin_band[sy_lo:sy_hi + 1, :] = skin_mask_s[sy_lo:sy_hi + 1, :]
    lbl, n_cc = label(skin_band)
    min_cc_area = max(32, int(0.0002 * ch_s * ch_s))
    best_score, best_id = -1.0, 0
    for cid in range(1, n_cc + 1):
        cy_c, cx_c = np.where(lbl == cid)
        area = len(cy_c)
        if area < min_cc_area:
            continue
        ym = int(np.percentile(cy_c, 65))
        row_any = np.where(sa[ym])[0]
        row_cc = cx_c[cy_c == ym]
        if len(row_any) < 8 or len(row_cc) < 2:
            continue
        edge_gap = min(abs(int(row_cc.min()) - int(row_any.min())), abs(int(row_any.max()) - int(row_cc.max())))
        touch_w = float(np.exp(-edge_gap / max(0.02 * ch_s, 6.0)))
        dist_y = (float(np.mean(cy_c)) - cy_exp_s) / max(0.08 * ch_s, 1.0)
        score = area * touch_w * float(np.exp(-0.5 * dist_y * dist_y))
        if score > best_score:
            best_score, best_id = score, cid
    if best_id == 0:
        return dict(side_face_profile_applied=False, side_face_profile_reason="no_side_face_cc")

    face_cc = (lbl == best_id)
    ys_f, xs_f = np.where(face_cc)
    sy_top, sy_bot = float(np.percentile(ys_f, 2)), float(np.percentile(ys_f, 99))
    if sy_bot - sy_top < 8.0:
        return dict(side_face_profile_applied=False, side_face_profile_reason="degenerate_side_face_cc")
    x_mid_s = 0.5 * (float(xs_s[0]) + float(xs_s[-1]))
    sign_s = -1.0 if float(np.median(xs_f)) < x_mid_s else 1.0
    scale_face = (sy_bot - sy_top) / max(fh_s, 1.0)

    # Sample both side_image front contour and current 3D center profile along normalized face height t in [0, 1]
    t_grid = np.linspace(0.0, 1.0, 40)
    y3_grid = y3_top + t_grid * fh_s
    z_side_raw = np.full(len(t_grid), np.nan)
    for i, t in enumerate(t_grid):
        yi = int(round(sy_top + t * (sy_bot - sy_top)))
        if 0 <= yi < sim.shape[0]:
            cols = np.where(face_cc[yi])[0]
            if len(cols) >= 3:
                xf = float(cols.min() if sign_s < 0 else cols.max())
                z_side_raw[i] = sign_s * (xf - x_mid_s) / scale_face
    valid_s = np.isfinite(z_side_raw)
    if valid_s.sum() < 8:
        return dict(side_face_profile_applied=False, side_face_profile_reason="sparse_side_contour")
    z_side = gaussian_filter1d(np.interp(t_grid, t_grid[valid_s], z_side_raw[valid_s]), sigma=1.2)

    z_cur_raw = np.full(len(t_grid), np.nan)
    y_tol = max(0.045 * fh_s, 2.5)
    for i, y3 in enumerate(y3_grid):
        m = vis & (np.abs(p[ids, 1] - y3) <= y_tol) & (np.abs(p[ids, 0] - fcx) <= 0.22 * fw) & (p[ids, 2] > z_med_head)
        if m.sum() >= 6:
            z_cur_raw[i] = float(np.percentile(p[ids[m], 2], 90))
    valid_c = np.isfinite(z_cur_raw)
    if valid_c.sum() < 8:
        return dict(side_face_profile_applied=False, side_face_profile_reason="sparse_3d_contour")
    z_cur = gaussian_filter1d(np.interp(t_grid, t_grid[valid_c], z_cur_raw[valid_c]), sigma=1.5)

    # Anchor at forehead/upper-eye (t=0.15) so bangs & hat brim stay seamlessly seated
    i_anc = int(round(0.15 * (len(t_grid) - 1)))
    dz_raw = (z_side - z_side[i_anc]) - (z_cur - z_cur[i_anc])
    dz_prof = np.clip(float(strength) * dz_raw, -0.12 * fw, 0.20 * fw)
    if float(np.max(np.abs(dz_prof))) < 1.0:
        return dict(side_face_profile_applied=False, side_face_profile_reason="already_aligned")

    # Plump round circular-arc horizontal weight (1 - u^2)^0.75 across cheeks to ears
    rx = 0.62 * fw
    u = (p[ids, 0] - fcx) / rx
    in_u = np.abs(u) < 0.999
    u_c = np.clip(u, -0.999, 0.999)
    wx = np.where(in_u, (1.0 - u_c * u_c) ** 0.75, 0.0)
    dwx_dx = np.where(in_u, -1.5 * u_c * ((1.0 - u_c * u_c) ** (-0.25)) / rx, 0.0)
    dwx_dx = np.clip(dwx_dx, -2.0 / rx, 2.0 / rx)

    # Smooth cubic Y fade outside [y3_top, y3_bot] so forehead/bangs and neck transition smoothly
    y_pad_t = 0.25 * fh_s
    y_pad_b = 0.28 * fh_s
    wy = np.ones(len(ids), dtype=np.float64)
    dwy_dy = np.zeros(len(ids), dtype=np.float64)
    ma = p[ids, 1] < y3_top
    if ma.any():
        ta = np.clip(1.0 - (y3_top - p[ids[ma], 1]) / y_pad_t, 0.0, 1.0)
        wy[ma] = ta * ta * (3.0 - 2.0 * ta)
        dwy_dy[ma] = np.where((ta > 0.0) & (ta < 1.0), 6.0 * ta * (1.0 - ta) / y_pad_t, 0.0)
    mb = p[ids, 1] > y3_bot
    if mb.any():
        tb = np.clip(1.0 - (p[ids[mb], 1] - y3_bot) / y_pad_b, 0.0, 1.0)
        wy[mb] = tb * tb * (3.0 - 2.0 * tb)
        dwy_dy[mb] = np.where((tb > 0.0) & (tb < 1.0), -6.0 * tb * (1.0 - tb) / y_pad_b, 0.0)

    # Smooth Z gate: 0 at z_mid_head, 1 on front face shell
    in_h = vis & (np.abs(u) <= 1.1) & (p[ids, 1] >= y3_top - 0.2 * fh_s) & (p[ids, 1] <= y3_bot + 0.2 * fh_s)
    z_front_p85 = float(np.percentile(p[ids[in_h], 2], 85)) if in_h.sum() >= 16 else z_med_head + 1.0
    z_span = max(z_front_p85 - z_med_head, 1.0)
    tz = np.clip((p[ids, 2] - z_med_head) / (0.55 * z_span), 0.0, 1.0)
    gz = tz * tz * (3.0 - 2.0 * tz)
    dgz_dz = np.where((tz > 0.0) & (tz < 1.0), 6.0 * tz * (1.0 - tz) / (0.55 * z_span), 0.0)

    dz_y = np.interp(np.clip(p[ids, 1], y3_top, y3_bot), y3_grid, dz_prof)
    ddz_dy_grid = np.gradient(dz_prof, y3_grid)
    ddz_dy = np.where((p[ids, 1] >= y3_top) & (p[ids, 1] <= y3_bot), np.interp(p[ids, 1], y3_grid, ddz_dy_grid), 0.0)

    mask_d = (wx > 0.0) & (wy > 0.0) & (gz > 0.0)
    if not mask_d.any():
        return dict(side_face_profile_applied=False, side_face_profile_reason="no_active_pts")
    idx_d = np.where(mask_d)[0]

    p_d = p[ids[idx_d]].copy()
    p_d[:, 2] += dz_y[idx_d] * wx[idx_d] * wy[idx_d] * gz[idx_d]

    J = np.broadcast_to(np.eye(3), (len(idx_d), 3, 3)).copy()
    J[:, 2, 0] = dz_y[idx_d] * dwx_dx[idx_d] * wy[idx_d] * gz[idx_d]
    J[:, 2, 1] = (ddz_dy[idx_d] * wy[idx_d] + dz_y[idx_d] * dwy_dy[idx_d]) * wx[idx_d] * gz[idx_d]
    J[:, 2, 2] = np.maximum(0.25, 1.0 + dz_y[idx_d] * wx[idx_d] * wy[idx_d] * dgz_dz[idx_d])
    cov_d = J @ cov[ids[idx_d]] @ J.transpose(0, 2, 1)
    pack(v, ids[idx_d], p_d, cov_d, *frame)

    return dict(
        side_face_profile_applied=True,
        side_face_profile_dz_min=round(float(dz_prof.min()), 2),
        side_face_profile_dz_max=round(float(dz_prof.max()), 2),
        side_face_profile_points=int(len(idx_d)),
    )


def _apply_face_dome(v, frame, ids, face_box, bulge_ratio=0.30, side_image_path=None, side_face_profile=True, profile_strength=0.78):
    """Gently round a flat IDOL front face into a natural C2 dome without altering front (x, y)
    or clipping bangs into skin (moves front-shell skin + bangs smoothly together).
    When side_image_path is provided and side_face_profile is enabled, also aligns the vertical
    front-face profile (forehead -> eye -> nose/cheek -> chin) to the approved side view.
    """
    fx0, fy0, fx1, fy1 = [float(x) for x in face_box]
    cx = 0.5 * (fx0 + fx1)
    # Center the dome slightly below eye level (nose bridge / mid-cheek) for natural anime/chibi roundness
    cy = fy0 + 0.56 * (fy1 - fy0)
    rx = max(0.55 * (fx1 - fx0), 1.0)
    ry = max(0.62 * (fy1 - fy0), 1.0)

    p, cov, _, op = unpack(v, *frame)
    vis = op[ids] > 0.15
    u = (p[ids, 0] - cx) / rx
    vn = (p[ids, 1] - cy) / ry
    r2 = u * u + vn * vn

    # Isolate front-facing half of the head so back-of-head stays untouched
    in_head = vis & (r2 <= 1.2)
    check(in_head.sum() >= 24, "too few visible points in face_dome face_box")
    z_mid_head = float(np.median(p[ids[in_head], 2]))
    z_front_p85 = float(np.percentile(p[ids[in_head], 2], 85))
    z_front_span = max(z_front_p85 - z_mid_head, 1.0)

    # Measure existing center-to-outer-cheek bulge so we never over-bulge an already round face
    m_center = in_head & (p[ids, 2] >= z_mid_head) & (r2 <= 0.16)
    m_outer = in_head & (p[ids, 2] >= z_mid_head) & (r2 >= 0.45) & (r2 <= 0.85)
    if m_center.sum() >= 8 and m_outer.sum() >= 8:
        measured_bulge = max(0.0, float(np.percentile(p[ids[m_center], 2], 75) - np.percentile(p[ids[m_outer], 2], 75)))
    else:
        measured_bulge = 0.0
    target_bulge = float(bulge_ratio) * (0.5 * (fx1 - fx0))
    dz_amp = max(0.0, target_bulge - measured_bulge)

    info = dict(face_dome_dz=0.0, face_dome_measured_bulge=round(float(measured_bulge), 2))
    if dz_amp >= 0.5:
        # Smooth C2 dome w(u, v) = (1 - r^2)^2 on front half (z > z_mid_head), smoothly faded in Z near z_mid_head
        in_dome = (r2 < 1.0) & (p[ids, 2] > z_mid_head)
        if in_dome.any():
            idx_d = np.where(in_dome)[0]
            ud, vd, r2d = u[idx_d], vn[idx_d], r2[idx_d]
            tz = np.clip((p[ids[idx_d], 2] - z_mid_head) / (0.5 * z_front_span), 0.0, 1.0)
            gz = tz * tz * (3.0 - 2.0 * tz)
            dgz_dz = np.where((tz > 0.0) & (tz < 1.0), 6.0 * tz * (1.0 - tz) / (0.5 * z_front_span), 0.0)

            w_rad = (1.0 - r2d) ** 2
            dw_dx = -4.0 * (1.0 - r2d) * ud / rx
            dw_dy = -4.0 * (1.0 - r2d) * vd / ry

            p_d = p[ids[idx_d]].copy()
            p_d[:, 2] += dz_amp * w_rad * gz

            # Exact Jacobian J (det = 1 + dz_amp * w_rad * dgz_dz >= 1 > 0 -> guaranteed fold-free!)
            J = np.broadcast_to(np.eye(3), (len(idx_d), 3, 3)).copy()
            J[:, 2, 0] = dz_amp * dw_dx * gz
            J[:, 2, 1] = dz_amp * dw_dy * gz
            J[:, 2, 2] = 1.0 + dz_amp * w_rad * dgz_dz
            cov_d = J @ cov[ids[idx_d]] @ J.transpose(0, 2, 1)
            pack(v, ids[idx_d], p_d, cov_d, *frame)
            info.update(
                face_dome_dz=round(float(dz_amp), 2),
                face_dome_points=int(len(idx_d)),
            )

    if side_face_profile and side_image_path is not None:
        info.update(_apply_side_face_profile(v, frame, ids, face_box, side_image_path, strength=profile_strength))
    return info


def align(v, frame, cfg, frozen=(), base=None):
    prior = cfg["assumed"]
    ids = np.setdiff1d(np.arange(len(v)), frozen)
    check(len(ids) > 0, "no unlocked points")
    p, _, _, op = unpack(v, *frame)
    measured_pitch = None
    if prior.get("auto_upright"):
        # Measure pitch lean directly from body-core Z(y) slices (scale-free, zero pixel magic numbers)
        vis = op[ids] > 0.15
        pts = p[ids][vis] if vis.sum() >= 32 else p[ids]
        y_lo, y_hi = np.percentile(pts[:, 1], [1.0, 99.0])
        x_lo, x_hi = np.percentile(pts[:, 0], [5.0, 95.0])
        h_y = max(float(y_hi - y_lo), 1e-4)
        cx = 0.5 * float(x_lo + x_hi)
        half_w = 0.22 * max(float(x_hi - x_lo), 1e-4)
        core = np.abs(pts[:, 0] - cx) <= half_w
        ys_s, zs_s = [], []
        edges = np.linspace(y_lo + 0.35 * h_y, y_lo + 0.96 * h_y, 9)
        for a, b in zip(edges[:-1], edges[1:]):
            m = core & (pts[:, 1] >= a) & (pts[:, 1] < b)
            if m.sum() >= 12:
                ys_s.append(0.5 * (a + b))
                zs_s.append(float(np.median(pts[m, 2])))
        if len(ys_s) >= 3:
            slope, _ = np.polyfit(np.array(ys_s), np.array(zs_s), 1)
            measured_pitch = float(np.degrees(np.arctan(slope)))
            base_angles = np.asarray(prior.get("rotate_deg", [0.0, 0.0, 0.0]), float)
            angles = base_angles + np.array([-measured_pitch, 0.0, 0.0])
        else:
            angles = np.asarray(prior.get("rotate_deg", [0.0, 0.0, 0.0]), float)
    else:
        angles = np.asarray(prior.get("rotate_deg", [0.0, 0.0, 0.0]), float)
    delta = np.asarray(prior.get("translate", [0.0, 0.0, 0.0]), float)
    check(angles.shape == (3,) and np.isfinite(angles).all() and
          delta.shape == (3,) and np.isfinite(delta).all(),
          "align requires finite 3D rotate_deg and translate")
    if "pivot" in prior:
        pivot = np.asarray(prior["pivot"], float)
        check(pivot.shape == (3,) and np.isfinite(pivot).all(), "invalid align pivot")
    else:
        pivot = (p[ids].min(axis=0) + p[ids].max(axis=0)) / 2
    rot_mat = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    count = rigid_transform(v, frame, ids, pivot, rot_mat, delta)
    out = dict(count=count, rotate_deg=angles.tolist(), translate=delta.tolist(), pivot=pivot.tolist())
    if measured_pitch is not None:
        out["measured_pitch_deg"] = round(measured_pitch, 3)
    v_out = v
    side_p = None
    if prior.get("side_image"):
        side_p = Path(prior["side_image"])
        if not side_p.is_absolute() and base is not None:
            side_p = (Path(base) / side_p).resolve()
        check(side_p.is_file(), f"side_image not found: {prior['side_image']}")
        t_info, v_bridge = _apply_side_thickness(
            v, frame, ids, side_p,
            strength=float(prior.get("thickness_strength", 0.75)),
            max_z_scale=float(prior.get("max_z_scale", 1.65)),
        )
        out.update(t_info)
        if v_bridge is not None and len(v_bridge):
            v_out = np.concatenate([v, v_bridge])
    if prior.get("face_dome"):
        fd = prior["face_dome"]
        fbox = fd["face_box"] if isinstance(fd, dict) else fd
        bratio = float(fd.get("bulge_ratio", 0.30)) if isinstance(fd, dict) else 0.30
        use_side_prof = bool(fd.get("side_face_profile", True)) if isinstance(fd, dict) else True
        prof_str = float(fd.get("profile_strength", 0.78)) if isinstance(fd, dict) else 0.78
        use_neck_align = bool(fd.get("head_neck_align", True)) if isinstance(fd, dict) else True
        all_ids = np.setdiff1d(np.arange(len(v_out)), frozen)
        out.update(_apply_face_dome(
            v_out, frame, all_ids, fbox,
            bulge_ratio=bratio,
            side_image_path=side_p,
            side_face_profile=use_side_prof,
            profile_strength=prof_str,
        ))
        if use_neck_align:
            out.update(_apply_head_neck_align(v_out, frame, all_ids, fbox, side_image_path=side_p))
    return v_out, out


def prune(v, cfg, frozen=(), base=None, record=None):
    drop = indices(cfg["observed"]["ids"], len(v), base=base, record=record)
    check(not np.intersect1d(drop, frozen).size, "cannot prune protected points")
    check(len(drop) < len(v), "cannot prune all points")
    return np.delete(v, drop), drop


def attach(v, frame, spec, frozen=(), base=None, record=None):
    obs, prior = spec["observed"], spec["assumed"]
    ids = indices(obs["ids"], len(v), base=base, record=record)
    check(not np.intersect1d(ids, frozen).size, "cannot move protected points")
    src_pt = np.asarray(obs["from"], float)
    dst_pt = np.asarray(prior["to"], float)
    angles = np.asarray(prior.get("rotate_deg", [0.0, 0.0, 0.0]), float)
    check(src_pt.shape == (3,) and np.isfinite(src_pt).all() and
          dst_pt.shape == (3,) and np.isfinite(dst_pt).all() and
          angles.shape == (3,) and np.isfinite(angles).all(),
          "attach requires finite 3D from, to, and rotate_deg")
    pivot = np.asarray(prior["pivot"], float) if "pivot" in prior else src_pt
    check(pivot.shape == (3,) and np.isfinite(pivot).all(), "invalid attach pivot")
    delta = dst_pt - src_pt
    rot_mat = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    count = rigid_transform(v, frame, ids, pivot, rot_mat, delta)
    return dict(count=count, delta=delta.tolist(), rotate_deg=angles.tolist())


def warp(v, frame, ids, transform):
    p, cov, _, _ = unpack(v, *frame)
    u = p[ids]
    jac = np.stack([(transform(u + e) - transform(u - e)) / .02
                    for e in np.eye(3) * .01], axis=2)
    det = np.linalg.det(jac)
    check(np.all(det > 0), "fold detected at a selected center, revise constraints")
    moved = transform(u)
    hit = (np.linalg.norm(moved-u, axis=1)>1e-9) | (np.max(abs(jac-np.eye(3)),axis=(1,2))>1e-8)
    check(hit.any(), "no points affected, check frame and selection")
    pack(v, ids[hit], moved[hit], (jac @ cov[ids] @ jac.transpose(0, 2, 1))[hit], *frame)
    return dict(count=int(hit.sum()), min_det=float(det.min()),
                max_motion=float(np.linalg.norm(moved - u, axis=1).max()))


def deform(v, frame, cfg, fringe=False, frozen=(), base=None, record=None):
    obs, prior = cfg["observed"], cfg["assumed"]
    rows = np.asarray(obs["matches"], float)
    radius = float(prior["radius"])
    reg = float(prior["regularization"])
    check(rows.ndim == 2 and rows.shape[1] == 4 and len(rows) >= 3 and
          radius > 0 and reg > 0, "expected 3+ [current x,y, design x,y] and positive smoothing")
    src = rows[:, :2]
    delta = rows[:, 2:] - src
    if fringe:
        # Depth offsets from scalp measurements. Lateral flow comes from landmark matches.
        dz = np.asarray(prior["desired_lift"]) - np.asarray(obs["current_lift"])
        check(dz.shape == (len(rows),), "one lift per landmark required")
        delta = np.column_stack([delta, dz])
    else:
        delta = np.column_stack([delta, np.zeros(len(rows))])

    def kernel(u):
        r = np.linalg.norm(u[:, None, :2] - src, axis=2) / radius
        return np.maximum(1 - r, 0)**4 * (4*r + 1)

    weights = np.linalg.solve(kernel(src) + reg*np.eye(len(rows)), delta)

    def transform(u):
        return np.vstack([chunk + kernel(chunk) @ weights
                          for chunk in np.array_split(u, 1 + len(u)//4096)])

    ids = indices(obs["ids"], len(v), base=base, record=record) if fringe else np.arange(len(v))
    ids = np.setdiff1d(ids, frozen)
    check(len(ids)>0, "no unlocked points")
    return warp(v, frame, ids, transform)


def unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    check(np.all(norm > 1e-8), "degenerate tangent or repeated control")
    return v / norm


def append_surface(v, frame, surface, rgb, opacity, closed=False):
    # Tangent-plane sampling and a thin normal component retain curved anisotropic detail.
    dv = np.gradient(surface, axis=0)
    du = ((np.roll(surface, -1, 1) - np.roll(surface, 1, 1)) / 2
          if closed else np.gradient(surface, axis=1))
    normal = unit(np.cross(du, dv))
    thick = np.minimum(np.linalg.norm(du, axis=2), np.linalg.norm(dv, axis=2))
    axes = np.stack([.61*du, .61*dv, .23*normal*thick[:, :, None]], axis=-1).reshape(-1, 3, 3)
    new = np.zeros(len(axes), dtype=v.dtype)
    pack(new, slice(None), surface.reshape(-1, 3), axes @ axes.transpose(0, 2, 1), *frame)
    for i in range(3):
        new[f"f_dc_{i}"] = (rgb[:, :, i].ravel() - .5) / SH
    new["opacity"] = logit(np.broadcast_to(opacity, surface.shape[:2]).ravel().clip(.001, .999))
    return np.concatenate([v, new])


def sample(image, x, y):
    return np.stack([map_coordinates(c, [y, x], order=1, mode="nearest")
                     for c in image.transpose(2, 0, 1)[:3]], axis=-1)


def face(v, frame, cfg, front, side, out, base=None, record=None):
    obs, prior = cfg["observed"], cfg["assumed"]
    rows = np.asarray(obs["sections"], float)
    check(rows.ndim == 2 and len(rows) >= 4 and rows.shape[1] == 6,
          "need 4+ [front_y,left,center,right,profile_y,rim_x]")
    y, left, mid, right, sy, rim = rows.T
    check(np.all(np.diff(y) > 0) and np.all(np.diff(sy) > 0) and
          np.all((left >= 0) & (left < mid) & (mid < right) & (right < front.shape[1])) and
          0 <= y[0] < y[-1] < len(front) and 0 <= sy[0] < sy[-1] < len(side) and
          np.all((rim >= 0) & (rim < side.shape[1])), "bad section order or image bounds")
    across = np.asarray(prior["across"], float)
    check(across[0] == -1 and across[-1] == 1 and 0 in across and np.all(np.diff(across)>0),
          "across must span -1 to +1 and contain zero")
    ratio = (y[-1]-y[0])/(sy[-1]-sy[0])
    depth = prior["origin_depth"] + (rim-rim[0])*ratio
    pitch = float(prior["pitch"])
    check(pitch > 0, "pitch must be positive")
    Y = np.linspace(y[0], y[-1], max(4, int(np.ceil(np.ptp(y)/pitch))+1))
    U = np.linspace(-1, 1, max(5, 2*int(np.ceil(max(right-left)/pitch/2))+1))

    def field(key):
        values = np.asarray(prior[key], float)
        check(values.shape == (len(rows), len(across)), "section matrix mismatch: "+key)
        return PchipInterpolator(y, PchipInterpolator(across, values, axis=1)(U))(Y)

    def curve(a):
        return PchipInterpolator(y, a)(Y)[:, None]

    X = curve(mid) + U*np.where(U < 0, curve(mid-left), curve(right-mid))
    H = Y[:, None] + field("vertical")
    recess = field("recess")
    check(np.allclose(recess[:, len(U)//2], 0) and np.min(recess) >= 0,
          "zero center recess and nonnegative side recess required")
    Z = curve(depth)-recess
    surface = np.stack([X,H,Z], axis=-1)
    # Sample inward near edges rather than duplicating the drawn silhouette.
    inset = float(prior["inset"])
    check(0 <= inset < min((mid-left).min(), (right-mid).min()), "invalid rim inset")
    rgb = sample(front, X-inset*U, np.clip(H, y[0], y[-1]-inset))
    blend = np.clip(field("profile_mix"), 0, 1)[:, :, None]
    rgb = rgb*(1-blend) + sample(side, curve(rim)-(recess+inset)/ratio,
                                curve(sy)+(H-Y[:, None])/ratio)*blend
    np.savez(out/"surface.npz", xyz=surface, normals=unit(np.cross(
        np.gradient(surface, axis=1), np.gradient(surface, axis=0))))
    drop = indices(obs["replace"], len(v), empty=True, base=base, record=record)
    return append_surface(np.delete(v, drop), frame, surface, rgb, prior["opacity"])


def join(v, frame, spec, base=None, record=None):
    obs, prior = spec["observed"], spec["assumed"]
    p, _, colors, _ = unpack(v, *frame)
    roots = [indices(obs[key], len(v), base=base, record=record) for key in ("start", "end")]
    a,b = [np.median(p[i], axis=0) for i in roots]
    knots = np.vstack([a, *prior["via"], b])
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=1))]
    check(prior["pitch"] > 0 and prior["fibers"] >= 5, "invalid join sampling")
    path = CubicSpline(distance, knots, bc_type="natural")
    t = np.linspace(0, distance[-1], max(5, int(np.ceil(distance[-1]/prior["pitch"]))+1))
    tangent = unit(path(t, 1))
    # Parallel transport across bends.
    normal = [unit(np.cross(tangent[0], prior["up"]))]
    for axis in tangent[1:]:
        normal.append(unit(normal[-1]-axis*np.dot(normal[-1], axis)))
    normal = np.array(normal)
    radii = PchipInterpolator(distance, prior["radii"])(t)
    check(radii.shape == (len(t),2) and np.all(radii>0), "two positive radii per knot")
    theta = np.linspace(0, 2*np.pi, prior["fibers"], endpoint=False)
    surface = (path(t)[:,None] + np.cos(theta)[None,:,None]*(normal*radii[:,0:1])[:,None]
               + np.sin(theta)[None,:,None]*(np.cross(tangent,normal)*radii[:,1:2])[:,None])
    # Preserve measured longitudinal variations using actual root colors.
    def palette(ids):
        return colors[ids[np.arange(len(theta)) % len(ids)]]
    mix = (t/distance[-1])[:,None,None]
    rgb = (1-mix)*palette(roots[0]) + mix*palette(roots[1])
    return append_surface(v, frame, surface, rgb, prior["opacity"], closed=True)
