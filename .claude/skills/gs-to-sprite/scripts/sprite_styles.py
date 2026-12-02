"""Theme Style Shaders for gs-to-sprite (Depth + Normal + RGBA aware).

Available styles (besides default 'hd2d'):
  - papercut      : Layered colored-paper collage / harie (no white sticker border; per-color thin washi sheets pasted back-to-front by depth)
  - paper_theater : Part-based 3D Shadow Box / Paper Theater (5-layer cut cardstock stack, flush eyes/details, visible extruded cream cardstock walls)
  - paper_relief  : 9-layer depth-sliced ivory cardstock relief sculpture with vivid crimson paper accent
  - shadow_puppet : Deep velvet silhouette with stained-glass accent glow & moonlight rim
  - sumie         : Clean Japanese sumi-e / suibokuga (luminous washi whites, smooth denoised brush ink, vivid vermilion accent)
  - stained_glass : Cathedral stained glass with dark lead cames & jewel-toned backlit facets
  - watercolor    : Storybook watercolor wash with warm sepia ink outlines & cold-press paper
  - cyber_neon    : Deep hologram core with dual cyan/magenta normal-edge neon glow & scanlines
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

AVAILABLE_STYLES = (
    "hd2d",
    "papercut",
    "paper_theater",
    "paper_relief",
    "shadow_puppet",
    "sumie",
    "stained_glass",
    "watercolor",
    "cyber_neon",
)


def _depth_to_normal_and_edges(
    depth_u16: np.ndarray | None, alpha: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute denoised normalized depth [0..1] (near=1), view-space normal (HxWx3), and layer step edges."""
    h, w = alpha.shape[:2]
    mask = alpha > 40
    if depth_u16 is None or mask.sum() < 10:
        return (
            np.zeros((h, w), np.float32),
            np.zeros((h, w, 3), np.float32),
            np.zeros((h, w), np.float32),
        )
    if depth_u16.ndim == 3:
        depth_u16 = depth_u16[:, :, 0]
    if depth_u16.shape[:2] != (h, w):
        depth_u16 = cv2.resize(depth_u16, (w, h), interpolation=cv2.INTER_NEAREST)

    d_med = cv2.medianBlur(depth_u16.astype(np.uint16), 5)
    d = d_med.astype(np.float32)

    valid_d = d[mask]
    bg_d = float(np.median(d[~mask])) if (~mask).sum() > 10 else 65535.0
    p02, p98 = np.percentile(valid_d, [2, 98])
    span = max(1.0, p98 - p02)
    d_norm = np.clip((d - p02) / span, 0.0, 1.0)
    d_near = ((1.0 - d_norm) if bg_d > p98 else d_norm).astype(np.float32)
    d_near[~mask] = 0.0

    d_sm = cv2.GaussianBlur(d_near, (7, 7), 1.3).astype(np.float32)
    gx = cv2.Sobel(d_sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d_sm, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    step_edge = np.clip((grad_mag - 0.055) / 0.20, 0.0, 1.0) * mask

    nx = -gx * 5.0
    ny = -gy * 5.0
    nz = np.ones_like(nx)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    normal = np.stack([nx / nlen, ny / nlen, nz / nlen], axis=-1)
    normal[~mask] = 0.0
    return d_near, normal, step_edge


def _make_paper_grain(h: int, w: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n1 = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    n2 = cv2.GaussianBlur(n1, (0, 0), 2.0)
    fib = cv2.GaussianBlur(n1, (17, 1), 0) * 0.38 + cv2.GaussianBlur(n1, (1, 17), 0) * 0.24
    grain = 0.35 * n1 + 0.35 * n2 + 0.42 * fib
    grain = grain / (np.std(grain) + 1e-6)
    return np.clip(grain, -2.5, 2.5) / 2.5


def _make_directional_paper_grain(h: int, w: int, angle_deg: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n1 = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    klen = 15
    kern = np.zeros((klen, klen), dtype=np.float32)
    kern[klen // 2, :] = 1.0 / klen
    M = cv2.getRotationMatrix2D((klen / 2.0, klen / 2.0), angle_deg, 1.0)
    kern = cv2.warpAffine(kern, M, (klen, klen))
    kern /= (kern.sum() + 1e-6)
    fib = cv2.filter2D(n1, -1, kern)
    soft = cv2.GaussianBlur(n1, (0, 0), 1.8)
    grain = 0.25 * n1 + 0.30 * soft + 0.55 * fib
    grain /= (np.std(grain) + 1e-6)
    return np.clip(grain, -2.5, 2.5) / 2.5


def _fit_to_square_canvas(
    rgba_crop: np.ndarray,
    depth_crop: np.ndarray | None,
    canvas_size: int,
    char_height_ratio: float = 0.90,
) -> tuple[np.ndarray, np.ndarray | None]:
    ch, cw = rgba_crop.shape[:2]
    work_sz = max(512, canvas_size * 2)
    target_h = max(32, int(round(work_sz * char_height_ratio)))
    scale = target_h / max(ch, 1)
    target_w = max(16, int(round(cw * scale)))
    if target_w > work_sz - 24:
        target_w = work_sz - 24
        target_h = max(16, int(round(ch * (target_w / max(cw, 1)))))

    ox = (work_sz - target_w) // 2
    oy = work_sz - target_h - max(12, work_sz // 28)

    r_res = cv2.resize(rgba_crop, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    buf_r = np.zeros((work_sz, work_sz, 4), dtype=np.uint8)
    buf_r[oy : oy + target_h, ox : ox + target_w] = r_res

    buf_d = None
    if depth_crop is not None:
        dc = depth_crop[:, :, 0] if depth_crop.ndim == 3 else depth_crop
        d_res = cv2.resize(dc, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        bg_val = int(np.max(dc)) if dc.size else 65535
        buf_d = np.full((work_sz, work_sz), bg_val, dtype=dc.dtype)
        buf_d[oy : oy + target_h, ox : ox + target_w] = d_res
    return buf_r, buf_d


def _style_papercut(rgba: np.ndarray, depth: np.ndarray | None, out_sz: int) -> Image.Image:
    """True Layered Colored-Paper Collage / Harie (貼り絵・切り絵, zero white sticker border)."""
    h, w = rgba.shape[:2]
    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3].copy()
    mask = alpha > 110
    d_near, _, _ = _depth_to_normal_and_edges(depth, alpha)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    flat = cv2.pyrMeanShiftFiltering(bgr, sp=12, sr=28)
    flat_rgb = cv2.cvtColor(flat, cv2.COLOR_BGR2RGB)
    fg_pts = flat_rgb[mask].astype(np.float32)
    if len(fg_pts) < 32:
        return Image.fromarray(rgba, mode="RGBA").resize((out_sz, out_sz), Image.Resampling.LANCZOS)

    K = 9
    lab_full = cv2.cvtColor(flat_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    fg_lab = lab_full[mask]
    sub = fg_lab[::max(1, len(fg_lab) // 5000)]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, _, centers_lab = cv2.kmeans(sub, K, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    dists = np.sum((fg_lab[:, None, :] - centers_lab[None, :, :]) ** 2, axis=-1)
    labels_fg = np.argmin(dists, axis=1)
    label_map = np.full((h, w), -1, dtype=np.int32)
    label_map[mask] = labels_fg
    lm_u8 = (label_map + 1).astype(np.uint8)
    lm_clean = cv2.medianBlur(lm_u8, 7).astype(np.int32) - 1
    lm_clean[~mask] = -1

    sheets = []
    for k in range(K):
        sm = (lm_clean == k)
        if int(sm.sum()) < 25:
            continue
        col = np.median(rgb[sm].astype(np.float32), axis=0)
        hsv_px = cv2.cvtColor(np.uint8([[np.clip(col, 0, 255)]]), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv_px[0, 0, 1] = min(255.0, hsv_px[0, 0, 1] * 1.12)
        hsv_px[0, 0, 2] = min(255.0, hsv_px[0, 0, 2] * 1.02 + 5.0)
        col_paper = cv2.cvtColor(hsv_px.astype(np.uint8), cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)
        sheets.append((float(np.median(d_near[sm])), k, sm, col_paper))
    sheets.sort(key=lambda x: x[0])

    canvas_rgb = np.zeros((h, w, 3), dtype=np.float32)
    canvas_a = np.zeros((h, w), dtype=np.float32)

    m_u8 = mask.astype(np.uint8) * 255
    odx, ody = max(5, w // 75), max(6, h // 68)
    sh_base = np.zeros((h, w), dtype=np.float32)
    sh_base[ody:, odx:] = m_u8[:-ody, :-odx].astype(np.float32) / 255.0
    sh_base = cv2.GaussianBlur(sh_base, (0, 0), max(3.5, w / 110.0))
    canvas_rgb[:, :] = np.array([38, 30, 24], dtype=np.float32)
    canvas_a = np.clip(sh_base * 0.36, 0.0, 1.0)

    sh_dx, sh_dy = max(2, w // 220), max(3, h // 190)
    for _, k, sm, col_paper in sheets:
        sm_u8 = cv2.morphologyEx(sm.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        sm_f = cv2.GaussianBlur(sm_u8.astype(np.float32) / 255.0, (3, 3), 0.6)
        sm_cut = np.clip((sm_f - 0.35) / 0.35, 0.0, 1.0)

        sh_layer = np.zeros((h, w), dtype=np.float32)
        sh_layer[sh_dy:, sh_dx:] = sm_cut[:-sh_dy, :-sh_dx]
        sh_layer = cv2.GaussianBlur(sh_layer, (5, 5), 1.3) * (canvas_a > 0.5)
        canvas_rgb *= (1.0 - 0.30 * sh_layer[:, :, None])

        grain = _make_directional_paper_grain(h, w, angle_deg=(k * 37.0 + 15.0) % 180.0, seed=100 + k * 13)
        sheet_col = col_paper[None, None, :] + grain[:, :, None] * 11.5

        tl_shift = np.zeros_like(sm_cut); tl_shift[1:, 1:] = sm_cut[:-1, :-1]
        br_shift = np.zeros_like(sm_cut); br_shift[:-1, :-1] = sm_cut[1:, 1:]
        sheet_col = np.clip(sheet_col + np.clip(sm_cut - tl_shift, 0, 1)[:, :, None] * 24.0 - np.clip(sm_cut - br_shift, 0, 1)[:, :, None] * 20.0, 0, 255)

        under_present = (canvas_a > 0.8).astype(np.float32)
        eff_alpha = sm_cut * (1.0 - 0.06 * under_present)
        out_a = eff_alpha + canvas_a * (1.0 - eff_alpha)
        denom = np.maximum(out_a, 1e-5)
        canvas_rgb = (sheet_col * eff_alpha[:, :, None] + canvas_rgb * canvas_a[:, :, None] * (1.0 - eff_alpha[:, :, None])) / denom[:, :, None]
        canvas_a = out_a

    out_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    out_rgba[:, :, :3] = np.clip(canvas_rgb, 0, 255).astype(np.uint8)
    out_rgba[:, :, 3] = np.clip(canvas_a * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out_rgba, mode="RGBA").resize((out_sz, out_sz), Image.Resampling.LANCZOS)


def _style_shadow_box(rgba: np.ndarray, depth: np.ndarray | None, out_sz: int, n_layers: int = 5) -> Image.Image:
    """Part-Based 3D Shadow Box / Paper Theater (flush eyes, extruded cream cardstock walls, spacer shadows)."""
    h, w = rgba.shape[:2]
    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3].copy()
    mask = alpha > 110
    d_near, _, _ = _depth_to_normal_and_edges(depth, alpha)

    if mask.sum() < 32:
        return Image.fromarray(rgba, mode="RGBA").resize((out_sz, out_sz), Image.Resampling.LANCZOS)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    clean_bgr = cv2.bilateralFilter(bgr, d=7, sigmaColor=28, sigmaSpace=7)
    card_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    scale_seg = 0.5
    sw, sh = max(64, int(w * scale_seg)), max(64, int(h * scale_seg))
    bgr_s = cv2.resize(clean_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    mask_s = cv2.resize(mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    d_s = cv2.resize(d_near, (sw, sh), interpolation=cv2.INTER_AREA)

    ms_s = cv2.pyrMeanShiftFiltering(bgr_s, sp=12, sr=26)
    lab_s = cv2.cvtColor(ms_s, cv2.COLOR_BGR2LAB).astype(np.float32)
    fg_lab = lab_s[mask_s]

    K_col = 10
    sub = fg_lab[::max(1, len(fg_lab) // 4000)]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    _, _, centers = cv2.kmeans(sub, K_col, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    dists = np.sum((fg_lab[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
    col_lbl = np.full((sh, sw), -1, dtype=np.int32)
    col_lbl[mask_s] = np.argmin(dists, axis=1)

    min_part_area = max(90, int(sw * sh * 0.0022))
    part_depth_s = np.full((sh, sw), -1.0, dtype=np.float32)
    for k in range(K_col):
        cm = (col_lbl == k).astype(np.uint8)
        if cm.sum() < min_part_area:
            continue
        n_cc, cc_map = cv2.connectedComponents(cm, connectivity=8)
        for ci in range(1, n_cc):
            pm = (cc_map == ci)
            if int(pm.sum()) < min_part_area:
                continue
            part_depth_s[pm] = float(np.median(d_s[pm]))

    valid_pd = part_depth_s >= 0
    if valid_pd.sum() > 0:
        unassigned = mask_s & (~valid_pd)
        if unassigned.any():
            _, nearest_idx = cv2.distanceTransformWithLabels(
                (~valid_pd).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
            )
            ys_v, xs_v = np.where(valid_pd)
            lut = np.zeros(len(ys_v) + 1, dtype=np.float32)
            lut[1:] = part_depth_s[ys_v, xs_v]
            part_depth_s[unassigned] = lut[nearest_idx[unassigned]]
            valid_pd = part_depth_s >= 0

        vals = part_depth_s[valid_pd]
        edges = np.percentile(vals, np.linspace(0, 100, n_layers + 1))
        layer_id_s = np.full((sh, sw), -1, dtype=np.int32)
        for li in range(n_layers):
            lo_e = edges[li]
            hi_e = edges[li + 1] + (1e-4 if li == n_layers - 1 else 0.0)
            layer_id_s[valid_pd & (part_depth_s >= lo_e) & (part_depth_s < hi_e)] = li
        lid_u8 = cv2.medianBlur((layer_id_s + 1).astype(np.uint8), 11)
        layer_id = cv2.resize(lid_u8, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32) - 1
        layer_id[~mask] = -1
    else:
        layer_id = np.where(mask, 0, -1).astype(np.int32)

    canvas_rgb = np.zeros((h, w, 3), dtype=np.float32)
    canvas_a = np.zeros((h, w), dtype=np.float32)

    m_u8 = mask.astype(np.uint8) * 255
    odx, ody = max(9, w // 56), max(11, h // 48)
    sh_base = np.zeros((h, w), dtype=np.float32)
    sh_base[ody:, odx:] = m_u8[:-ody, :-odx].astype(np.float32) / 255.0
    sh_base = cv2.GaussianBlur(sh_base, (0, 0), max(5.5, w / 78.0))
    canvas_rgb[:, :] = np.array([16, 13, 18], dtype=np.float32)
    canvas_a = np.clip(sh_base * 0.58, 0.0, 1.0)

    sp_dx, sp_dy = max(7, w // 72), max(8, h // 64)
    sp_blur = max(4.0, w / 115.0)
    wall_steps = max(3, w // 220)
    grain = _make_paper_grain(h, w, seed=19)

    for li in range(n_layers):
        raw_m = mask if li == 0 else (mask & (layer_id >= li))
        if int(raw_m.sum()) < 40:
            continue
        rm_u8 = raw_m.astype(np.uint8) * 255
        k_m = max(7, (w // 100) | 1)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_m, k_m))
        rm_u8 = cv2.morphologyEx(cv2.morphologyEx(rm_u8, cv2.MORPH_CLOSE, kern), cv2.MORPH_OPEN, kern)
        la = np.clip((cv2.GaussianBlur(rm_u8.astype(np.float32) / 255.0, (3, 3), 0.7) - 0.40) / 0.25, 0.0, 1.0)

        if li > 0:
            sh = np.zeros((h, w), dtype=np.float32)
            sh[sp_dy:, sp_dx:] = la[:-sp_dy, :-sp_dx]
            sh = cv2.GaussianBlur(sh, (0, 0), sp_blur) * (canvas_a > 0.35)
            canvas_rgb *= (1.0 - 0.50 * sh[:, :, None])

        for st in range(wall_steps, 0, -1):
            w_a = np.zeros_like(la)
            w_a[st:, st:] = la[:-st, :-st]
            shade = 0.76 + 0.22 * (1.0 - st / (wall_steps + 1.0))
            wall_col = np.array([238.0, 228.0, 210.0], dtype=np.float32) * shade
            out_a = w_a + canvas_a * (1.0 - w_a)
            denom = np.maximum(out_a, 1e-5)
            canvas_rgb = (wall_col[None, None, :] * w_a[:, :, None] + canvas_rgb * canvas_a[:, :, None] * (1.0 - w_a[:, :, None])) / denom[:, :, None]
            canvas_a = out_a

        depth_ao = 0.85 + 0.18 * (li / max(1, n_layers - 1))
        face = np.clip(card_rgb * depth_ao + grain[:, :, None] * 8.5, 0, 255)
        tl = np.zeros_like(la); tl[2:, 2:] = la[:-2, :-2]
        face = np.clip(face + np.clip(la - tl, 0, 1)[:, :, None] * 30.0, 0, 255)

        out_a = la + canvas_a * (1.0 - la)
        denom = np.maximum(out_a, 1e-5)
        canvas_rgb = (face * la[:, :, None] + canvas_rgb * canvas_a[:, :, None] * (1.0 - la[:, :, None])) / denom[:, :, None]
        canvas_a = out_a

    out_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    out_rgba[:, :, :3] = np.clip(canvas_rgb, 0, 255).astype(np.uint8)
    out_rgba[:, :, 3] = np.clip(canvas_a * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out_rgba, mode="RGBA").resize((out_sz, out_sz), Image.Resampling.LANCZOS)


def _style_paper_relief(rgba: np.ndarray, depth: np.ndarray | None, out_sz: int, n_layers: int = 9) -> Image.Image:
    """Ivory 9-layer depth-sliced cardstock sculpture with crimson accent."""
    h, w = rgba.shape[:2]
    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3].copy()
    mask = alpha > 110
    d_near, _, _ = _depth_to_normal_and_edges(depth, alpha)
    if mask.sum() < 32:
        return Image.fromarray(rgba, mode="RGBA").resize((out_sz, out_sz), Image.Resampling.LANCZOS)

    d_sm = cv2.GaussianBlur(d_near, (15, 15), 3.2)
    d_sm[~mask] = 0.0
    rgb_f = rgb.astype(np.float32) / 255.0
    redness = np.clip((rgb_f[:, :, 0] - np.maximum(rgb_f[:, :, 1], rgb_f[:, :, 2]) - 0.16) / 0.28, 0.0, 1.0)
    thresholds = np.percentile(d_sm[mask], np.linspace(0.0, 90.0, n_layers))
    grain = _make_paper_grain(h, w, seed=71)

    canvas_rgb = np.zeros((h, w, 3), dtype=np.float32)
    canvas_a = np.zeros((h, w), dtype=np.float32)
    sh_dx, sh_dy = max(4, w // 115), max(5, h // 98)
    blur_r = max(3.0, w / 160.0)
    lip_px = max(2, w // 320)

    for li, th in enumerate(thresholds):
        raw_m = mask if li == 0 else (mask & (d_sm >= th))
        if int(raw_m.sum()) < 40:
            continue
        m_u8 = raw_m.astype(np.uint8) * 255
        k_sz = max(5, (w // 120) | 1)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        m_u8 = cv2.morphologyEx(cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, kern), cv2.MORPH_OPEN, kern)
        la = np.clip((cv2.GaussianBlur(m_u8.astype(np.float32) / 255.0, (5, 5), 1.0) - 0.42) / 0.22, 0.0, 1.0)
        if la.max() < 0.5:
            continue
        sh = np.zeros((h, w), dtype=np.float32)
        sh[sh_dy:, sh_dx:] = la[:-sh_dy, :-sh_dx]
        sh = cv2.GaussianBlur(sh, (0, 0), blur_r)
        if li == 0:
            canvas_rgb[:, :] = np.array([28, 22, 18], dtype=np.float32)
            canvas_a = np.clip(sh * 0.48, 0.0, 1.0)
        else:
            canvas_rgb *= (1.0 - 0.46 * (sh * (canvas_a > 0.35))[:, :, None])

        depth_light = 0.78 + 0.26 * (li / max(1, n_layers - 1))
        ivory = np.array([248.0, 241.0, 228.0], dtype=np.float32) * depth_light
        crimson_card = np.array([218.0, 48.0, 58.0], dtype=np.float32) * (0.85 + 0.18 * (li / max(1, n_layers - 1)))
        r_w = (redness * 0.88)[:, :, None]
        face_col = np.clip(ivory[None, None, :] * (1.0 - r_w) + crimson_card[None, None, :] * r_w + grain[:, :, None] * 7.5, 0, 255)
        tl = np.zeros_like(la); tl[lip_px:, lip_px:] = la[:-lip_px, :-lip_px]
        br = np.zeros_like(la); br[:-lip_px, :-lip_px] = la[lip_px:, lip_px:]
        face_col = np.clip(face_col * (1.0 - 0.28 * np.clip(la - br, 0, 1)[:, :, None]) + np.clip(la - tl, 0, 1)[:, :, None] * 24.0, 0, 255)

        out_a = la + canvas_a * (1.0 - la)
        denom = np.maximum(out_a, 1e-5)
        canvas_rgb = (face_col * la[:, :, None] + canvas_rgb * canvas_a[:, :, None] * (1.0 - la[:, :, None])) / denom[:, :, None]
        canvas_a = out_a

    out_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    out_rgba[:, :, :3] = np.clip(canvas_rgb, 0, 255).astype(np.uint8)
    out_rgba[:, :, 3] = np.clip(canvas_a * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out_rgba, mode="RGBA").resize((out_sz, out_sz), Image.Resampling.LANCZOS)


def _style_shadow_puppet(rgba: np.ndarray, depth: np.ndarray | None, out_sz: int) -> Image.Image:
    h, w = rgba.shape[:2]
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    alpha = rgba[:, :, 3]
    mask = alpha > 110
    d_near, normal, step_edge = _depth_to_normal_and_edges(depth, alpha)

    out = np.zeros((h, w, 3), dtype=np.float32)
    base_col = np.array([0.045, 0.045, 0.09], dtype=np.float32)
    out[mask] = base_col * (0.65 + 0.55 * (1.0 - d_near[mask, None]))

    sat = rgb.max(axis=-1) - rgb.min(axis=-1)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    accent_glow = np.clip((sat - 0.26) / 0.28, 0.0, 1.0) * np.clip((lum - 0.12) / 0.25, 0.0, 1.0) * mask
    vivid = np.clip(rgb * 1.35 + 0.08 * lum[:, :, None], 0.0, 1.0)
    out = out * (1.0 - 0.94 * accent_glow[:, :, None]) + vivid * (0.98 * accent_glow[:, :, None])

    m_u8 = mask.astype(np.uint8) * 255
    eroded = cv2.erode(m_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    outer_rim = ((m_u8 > 128) & (eroded < 128)).astype(np.float32)
    light_dir = np.array([0.65, -0.55, 0.25], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    rim_dot = np.clip(normal[:, :, 0] * light_dir[0] + normal[:, :, 1] * light_dir[1], 0.0, 1.0)
    moon_rim = np.clip(outer_rim * (0.35 + 0.70 * rim_dot) + step_edge * 0.45, 0.0, 1.0) * mask
    out += np.array([0.64, 0.82, 1.0], dtype=np.float32) * (0.60 * moon_rim[:, :, None])

    glow_src = np.clip(accent_glow[:, :, None] * vivid, 0.0, 1.0)
    bloom = cv2.GaussianBlur(glow_src, (0, 0), max(8.0, w / 55.0))
    out = np.clip(out + bloom * 0.50, 0.0, 1.0)

    final_a = np.maximum(mask.astype(np.float32), np.clip(bloom.max(axis=-1) * 1.4, 0.0, 1.0) * 0.65)
    out_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    out_rgba[:, :, :3] = (np.clip(out, 0.0, 1.0) * 255).astype(np.uint8)
    out_rgba[:, :, 3] = (np.clip(final_a, 0.0, 1.0) * 255).astype(np.uint8)
    return Image.fromarray(out_rgba, mode="RGBA").resize((out_sz, out_sz), Image.Resampling.LANCZOS)


def _style_sumie(rgba: np.ndarray, depth: np.ndarray | None, out_sz: int) -> Image.Image:
    """Clean, high-contrast Sumi-e / Suibokuga (luminous washi whites, smooth ink brushwork, vermilion accent)."""
    h, w = rgba.shape[:2]
    rgb_u8 = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3]
    mask = alpha > 110
    _, _, step_edge = _depth_to_normal_and_edges(depth, alpha)

    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    smooth = cv2.bilateralFilter(cv2.bilateralFilter(bgr, d=13, sigmaColor=60, sigmaSpace=13), d=9, sigmaColor=42, sigmaSpace=9)
    rgb = cv2.cvtColor(smooth, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    ink_tone = np.clip((lum - 0.16) / 0.56, 0.0, 1.0)
    ink_tone = ink_tone * ink_tone * (3.0 - 2.0 * ink_tone)

    washi_white = np.array([0.985, 0.965, 0.925], dtype=np.float32)
    sumi_wash = np.array([0.16, 0.16, 0.19], dtype=np.float32)
    col = sumi_wash * (1.0 - ink_tone[:, :, None]) + washi_white * ink_tone[:, :, None]

    redness = cv2.GaussianBlur(np.clip((rgb[:, :, 0] - np.maximum(rgb[:, :, 1], rgb[:, :, 2]) - 0.12) / 0.28, 0.0, 1.0), (5, 5), 1.0)
    v_col = np.array([0.88, 0.14, 0.16], np.float32) * (1.0 - 0.45 * ink_tone[:, :, None]) + np.array([0.97, 0.36, 0.34], np.float32) * (0.45 * ink_tone[:, :, None])
    col = col * (1.0 - 0.90 * redness[:, :, None]) + v_col * (0.90 * redness[:, :, None])

    m_u8 = mask.astype(np.uint8) * 255
    outer_ink = ((cv2.dilate(m_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) - cv2.erode(m_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))) > 128).astype(np.float32)
    gray_sm = cv2.GaussianBlur((lum * 255).astype(np.uint8), (7, 7), 1.6)
    gmag = np.sqrt(cv2.Sobel(gray_sm, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gray_sm, cv2.CV_32F, 0, 1, ksize=3) ** 2)
    struct_line = np.clip((gmag - 38.0) / 55.0, 0.0, 1.0) * mask
    d_line = cv2.GaussianBlur(cv2.morphologyEx((step_edge > 0.42).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(np.float32) / 255.0, (3, 3), 0.7)

    ink = np.clip(outer_ink * 0.95 + np.maximum(struct_line * 0.78, d_line * 0.85), 0.0, 1.0)
    grain = _make_paper_grain(h, w, seed=77)
    col = np.clip(col * (1.0 - ink[:, :, None]) + np.array([0.05, 0.045, 0.06], np.float32) * ink[:, :, None] + grain[:, :, None] * 0.018, 0.0, 1.0)

    final_mask = mask | (outer_ink > 0.5)
    out_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    out_rgba[final_mask, :3] = (col[final_mask] * 255).astype(np.uint8)
    out_rgba[final_mask, 3] = 255
    return Image.fromarray(out_rgba, mode="RGBA").resize((out_sz, out_sz), Image.Resampling.LANCZOS)


def _style_stained_glass(rgba: np.ndarray, depth: np.ndarray | None, out_sz: int) -> Image.Image:
    h, w = rgba.shape[:2]
    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3]
    mask = alpha > 110
    d_near, _, step_edge = _depth_to_normal_and_edges(depth, alpha)

    glass = cv2.pyrMeanShiftFiltering(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), sp=12, sr=26)
    hsv = cv2.cvtColor(glass, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.45 + 18, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.12 + 12, 0, 255)
    glass_rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    lum = 0.299 * glass_rgb[:, :, 0] + 0.587 * glass_rgb[:, :, 1] + 0.114 * glass_rgb[:, :, 2]
    glass_rgb = np.clip(glass_rgb * (0.85 + 0.35 * d_near[:, :, None]) + 0.08 * (lum ** 2)[:, :, None], 0.0, 1.0)

    m_u8 = mask.astype(np.uint8) * 255
    outer_lead = cv2.dilate(m_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) - cv2.erode(m_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    c_edge = cv2.dilate(cv2.Canny(cv2.cvtColor(glass, cv2.COLOR_BGR2GRAY), 40, 110).astype(np.float32) / 255.0, np.ones((3, 3), np.uint8))
    lead = np.clip((outer_lead > 128).astype(np.float32) + step_edge * 0.90 + c_edge * 0.85, 0.0, 1.0)
    col = glass_rgb * (1.0 - lead[:, :, None]) + np.array([0.07, 0.07, 0.10], np.float32) * lead[:, :, None]
    col = np.clip(col + cv2.GaussianBlur(col * mask[:, :, None], (0, 0), max(5.0, w / 80.0)) * 0.24, 0.0, 1.0)

    final_mask = mask | (outer_lead > 128)
    out_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    out_rgba[final_mask, :3] = (col[final_mask] * 255).astype(np.uint8)
    out_rgba[final_mask, 3] = 255
    return Image.fromarray(out_rgba, mode="RGBA").resize((out_sz, out_sz), Image.Resampling.LANCZOS)


def _style_watercolor(rgba: np.ndarray, depth: np.ndarray | None, out_sz: int) -> Image.Image:
    h, w = rgba.shape[:2]
    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3]
    mask = alpha > 110
    _, _, step_edge = _depth_to_normal_and_edges(depth, alpha)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    wc = cv2.bilateralFilter(cv2.bilateralFilter(bgr, d=13, sigmaColor=65, sigmaSpace=13), d=9, sigmaColor=45, sigmaSpace=9)
    wc_rgb = cv2.cvtColor(wc, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    wc_rgb = np.clip(wc_rgb * 0.86 + 0.14 * np.array([0.98, 0.95, 0.90], np.float32), 0.0, 1.0)
    pooling = np.clip(np.linalg.norm(wc_rgb - cv2.GaussianBlur(wc_rgb, (0, 0), 3.0), axis=-1) * 2.5, 0.0, 0.35)
    wc_rgb = np.clip(wc_rgb * (1.0 - pooling[:, :, None] * 0.45), 0.0, 1.0)

    canny = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 1.0), 48, 125).astype(np.float32) / 255.0
    m_u8 = mask.astype(np.uint8) * 255
    outer = cv2.dilate(m_u8, np.ones((3, 3), np.uint8)) - cv2.erode(m_u8, np.ones((3, 3), np.uint8))
    line = np.clip((outer > 128).astype(np.float32) * 0.72 + step_edge * 0.55 + canny * 0.48, 0.0, 0.85)
    col = np.clip(wc_rgb * (1.0 - line[:, :, None]) + np.array([0.28, 0.20, 0.19], np.float32) * line[:, :, None] + _make_paper_grain(h, w, seed=33)[:, :, None] * 0.045, 0.0, 1.0)

    final_mask = mask | (outer > 128)
    out_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    out_rgba[final_mask, :3] = (col[final_mask] * 255).astype(np.uint8)
    out_rgba[final_mask, 3] = 255
    return Image.fromarray(out_rgba, mode="RGBA").resize((out_sz, out_sz), Image.Resampling.LANCZOS)


def _style_cyber_neon(rgba: np.ndarray, depth: np.ndarray | None, out_sz: int) -> Image.Image:
    h, w = rgba.shape[:2]
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    alpha = rgba[:, :, 3]
    mask = alpha > 110
    _, normal, step_edge = _depth_to_normal_and_edges(depth, alpha)

    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    col = np.zeros((h, w, 3), dtype=np.float32)
    col[mask] = np.stack([
        0.06 + 0.22 * lum[mask] + 0.15 * rgb[mask, 0],
        0.08 + 0.18 * lum[mask] + 0.10 * rgb[mask, 1],
        0.18 + 0.30 * lum[mask] + 0.15 * rgb[mask, 2],
    ], axis=-1)

    m_u8 = mask.astype(np.uint8) * 255
    outer = ((m_u8 > 128) & (cv2.erode(m_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) < 128)).astype(np.float32)
    edge_strength = np.clip(outer * 0.95 + step_edge * 0.85, 0.0, 1.0) * mask
    cyan_w = np.clip(0.5 + normal[:, :, 0] * 1.4, 0.0, 1.0)
    neon_col = np.array([0.05, 0.96, 1.0], np.float32) * cyan_w[:, :, None] + np.array([1.0, 0.14, 0.68], np.float32) * (1.0 - cyan_w[:, :, None])
    col = col * (1.0 - 0.85 * edge_strength[:, :, None]) + neon_col * (1.05 * edge_strength[:, :, None])

    scan = (np.arange(h) % 4 < 2).astype(np.float32)[:, None, None]
    col *= (0.86 + 0.14 * scan)
    bloom = cv2.GaussianBlur(np.clip(neon_col * edge_strength[:, :, None], 0.0, 1.0), (0, 0), max(7.0, w / 65.0))
    col = np.clip(col + bloom * 0.65, 0.0, 1.0)

    final_a = np.maximum(mask.astype(np.float32), np.clip(bloom.max(axis=-1) * 1.5, 0.0, 1.0) * 0.72)
    out_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    out_rgba[:, :, :3] = (np.clip(col, 0.0, 1.0) * 255).astype(np.uint8)
    out_rgba[:, :, 3] = (np.clip(final_a, 0.0, 1.0) * 255).astype(np.uint8)
    return Image.fromarray(out_rgba, mode="RGBA").resize((out_sz, out_sz), Image.Resampling.LANCZOS)


def apply_sprite_style(
    rgba_crop: Image.Image,
    depth_crop: np.ndarray | None,
    style: str,
    canvas_size: int = 256,
    char_height_ratio: float = 0.90,
) -> Image.Image:
    """Apply a named artistic theme style to a cropped RGBA sprite + optional 16-bit depth crop."""
    buf_r, buf_d = _fit_to_square_canvas(
        np.asarray(rgba_crop.convert("RGBA")),
        depth_crop,
        canvas_size=canvas_size,
        char_height_ratio=char_height_ratio,
    )
    if style == "papercut":
        return _style_papercut(buf_r, buf_d, canvas_size)
    if style == "paper_theater":
        return _style_shadow_box(buf_r, buf_d, canvas_size, n_layers=5)
    if style == "paper_relief":
        return _style_paper_relief(buf_r, buf_d, canvas_size, n_layers=9)
    if style == "shadow_puppet":
        return _style_shadow_puppet(buf_r, buf_d, canvas_size)
    if style == "sumie":
        return _style_sumie(buf_r, buf_d, canvas_size)
    if style == "stained_glass":
        return _style_stained_glass(buf_r, buf_d, canvas_size)
    if style == "watercolor":
        return _style_watercolor(buf_r, buf_d, canvas_size)
    if style == "cyber_neon":
        return _style_cyber_neon(buf_r, buf_d, canvas_size)
    raise ValueError(f"Unknown sprite style '{style}'. Choose from: {AVAILABLE_STYLES}")
