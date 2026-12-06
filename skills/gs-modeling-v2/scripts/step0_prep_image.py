"""Step 0a: Crop front view from multi-view design sheet and create clean RGBA PNG (background-color agnostic).

Works with OpenCV (`cv2`) if installed, and falls back cleanly to SciPy + NumPy when `cv2` is absent.
Also preserves existing clean RGBA transparency automatically when the source image is already transparent.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from config_loader import load_config

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    cv2 = None
    _HAS_CV2 = False
    from scipy import ndimage as _ndi


def _rgb_to_lab_u8_scale(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 (H,W,3) to OpenCV-compatible Lab float32 (L in 0..255, a/b offset +128)."""
    if _HAS_CV2:
        return cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    f = rgb_u8.astype(np.float32) / 255.0
    lin = np.where(f > 0.04045, ((f + 0.055) / 1.055) ** 2.4, f / 12.92)
    X = (lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375) / 0.95047
    Y = (lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750)
    Z = (lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041) / 1.08883
    eps = 0.008856
    fx = np.where(X > eps, np.cbrt(X), 7.787 * X + 16.0 / 116.0)
    fy = np.where(Y > eps, np.cbrt(Y), 7.787 * Y + 16.0 / 116.0)
    fz = np.where(Z > eps, np.cbrt(Z), 7.787 * Z + 16.0 / 116.0)
    L = (116.0 * fy - 16.0) * (255.0 / 100.0)
    a = 500.0 * (fx - fy) + 128.0
    b = 200.0 * (fy - fz) + 128.0
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def _connected_components_8(mask_u8: np.ndarray):
    if _HAS_CV2:
        return cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    lbl, n = _ndi.label(mask_u8 > 0, structure=np.ones((3, 3), dtype=np.int32))
    stats = np.zeros((n + 1, 5), dtype=np.int32)
    if n > 0:
        slices = _ndi.find_objects(lbl)
        areas = _ndi.sum(mask_u8 > 0, lbl, index=np.arange(1, n + 1))
        for k in range(1, n + 1):
            sl = slices[k - 1]
            if sl is not None:
                stats[k, 0] = sl[1].start
                stats[k, 1] = sl[0].start
                stats[k, 2] = sl[1].stop - sl[1].start
                stats[k, 3] = sl[0].stop - sl[0].start
                stats[k, 4] = int(areas[k - 1])
    return n + 1, lbl, stats, None


def _dilate_bin(mask_u8: np.ndarray, ksize: int = 7) -> np.ndarray:
    if _HAS_CV2:
        return cv2.dilate(mask_u8, np.ones((ksize, ksize), np.uint8))
    return _ndi.binary_dilation(mask_u8 > 0, structure=np.ones((ksize, ksize), dtype=bool)).astype(np.uint8)


def _flood_outer_bg(bg_cand: np.ndarray) -> np.ndarray:
    """Return bool mask of background pixels connected to image borders."""
    if _HAS_CV2:
        ch, cw = bg_cand.shape
        ff = bg_cand.copy()
        mask_ff = np.zeros((ch + 2, cw + 2), np.uint8)
        for x in range(cw):
            if ff[0, x] == 1: cv2.floodFill(ff, mask_ff, (x, 0), 2)
            if ff[ch - 1, x] == 1: cv2.floodFill(ff, mask_ff, (x, ch - 1), 2)
        for y in range(ch):
            if ff[y, 0] == 1: cv2.floodFill(ff, mask_ff, (0, y), 2)
            if ff[y, cw - 1] == 1: cv2.floodFill(ff, mask_ff, (cw - 1, y), 2)
        return ff == 2
    cand = bg_cand > 0
    seed = np.zeros_like(cand)
    seed[0, :] = cand[0, :]
    seed[-1, :] = cand[-1, :]
    seed[:, 0] = cand[:, 0]
    seed[:, -1] = cand[:, -1]
    return _ndi.binary_propagation(seed, mask=cand)


def interior_pockets(dist, outside, lab, outer_th, inner_th, min_hole=800, min_outlined_hole=40, outline_L=12.0):
    """Enclosed background pockets (gaps between arm and body, between legs) to make transparent."""
    interior = ((dist < inner_th) & ~outside).astype(np.uint8)
    n_i, lab_i, st_i, _ = _connected_components_8(interior)
    loose = ((dist < outer_th) & ~outside).astype(np.uint8)
    _, lab_l, _, _ = _connected_components_8(loose)
    L_chan = lab[..., 0].astype(np.float32) * (100.0 / 255.0)
    keep = np.zeros(n_i, bool)
    for k in range(1, n_i):
        area = int(st_i[k, 4])
        if area >= min_hole:
            keep[k] = True
            continue
        if area < min_outlined_hole:
            continue
        ys, xs = np.nonzero(lab_i == k)
        reg = (lab_l == lab_l[ys[0], xs[0]]).astype(np.uint8)
        ring = _dilate_bin(reg, 7) - reg
        if ring.any() and float(np.percentile(L_chan[ring > 0], 20)) < outline_L:
            keep[k] = True
    kept = [(int(st_i[k, 0]), int(st_i[k, 1]), int(st_i[k, 4])) for k in range(1, n_i) if keep[k]]
    return keep[lab_i], kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--src", default=None)
    ap.add_argument("--dst", default=None)
    ap.add_argument("--panels", type=int, default=None, help="Number of horizontal panels in design sheet (auto-detected if omitted: 1 for single image, 4 for wide sheet)")
    ap.add_argument("--min-hole", type=int, default=800, help="enclosed background pockets this large are always transparent")
    ap.add_argument("--min-outlined-hole", type=int, default=40, help="smaller pockets are transparent only when ringed by dark line art")
    ap.add_argument("--outline-L", type=float, default=12.0, help="line-art darkness (Lab L, 0-100) of the ring")
    args = ap.parse_args()

    cfg = load_config(args.config)
    work_dir = Path(cfg["work_dir"])
    src = Path(args.src) if args.src else (work_dir / cfg["input_design_sheet"])
    dst = Path(args.dst) if args.dst else (work_dir / "01_input" / "front_rgba.png")
    preview_dst = dst.parent / (dst.stem + "_preview.png")

    raw_pil = Image.open(src)
    # Fast-path: if source is already a single-panel transparent RGBA cutout, preserve its clean alpha!
    if raw_pil.mode == "RGBA" and (args.panels is None or args.panels == 1) and (raw_pil.width / max(raw_pil.height, 1)) < 1.35:
        arr_rgba = np.array(raw_pil)
        a0 = arr_rgba[..., 3]
        border_a = np.concatenate([a0[0, :], a0[-1, :], a0[:, 0], a0[:, -1]])
        if float((border_a < 16).mean()) > 0.60 and float((a0 > 200).mean()) > 0.05:
            arr_rgba[arr_rgba[..., 3] >= 250, 3] = 255
            arr_rgba[arr_rgba[..., 3] <= 5, 3] = 0
            ys, xs = np.where(arr_rgba[..., 3] > 16)
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            rgba_tight = arr_rgba[y0:y1, x0:x1]
            canvas_size = 1024
            pad = int(canvas_size * 0.08)
            sh, sw = rgba_tight.shape[:2]
            scale = (canvas_size - 2 * pad) / max(sh, sw)
            nw, nh = int(round(sw * scale)), int(round(sh * scale))
            resized = Image.fromarray(rgba_tight, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS)
            canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
            canvas.paste(resized, ((canvas_size - nw) // 2, (canvas_size - nh) // 2))
            dst.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(dst)
            Image.alpha_composite(Image.new("RGBA", (canvas_size, canvas_size), (40, 44, 52, 255)), canvas).convert("RGB").save(preview_dst)
            (dst.parent / "detected_bg.json").write_text(json.dumps({"bg_rgb": [0.0, 0.0, 0.0], "preserved_rgba": True}, indent=2), encoding="utf-8")
            print(f"Saved (preserved existing RGBA): {dst}, preview={preview_dst}")
            return

    im = raw_pil.convert("RGB")
    arr = np.array(im)
    h, w, _ = arr.shape

    panels = args.panels if args.panels is not None else (1 if (w / max(h, 1)) < 1.35 else 4)
    if panels > 1:
        col_mean = arr[: int(h * 0.85), :, :].mean(axis=(0, 2))
        s0, s1 = int(w * (1.0 / panels - 0.03)), int(w * (1.0 / panels + 0.03))
        divider_x = s0 + int(np.argmax(col_mean[s0:s1]))
        crop = arr[: int(h * 0.87), : divider_x - 3, :]
    else:
        crop = arr

    bg_cfg = cfg["background"]
    if bg_cfg.get("bg_rgb") is not None:
        bg_rgb = np.array(bg_cfg["bg_rgb"], dtype=np.float32)
    else:
        border = np.concatenate([
            crop[0:8, :, :].reshape(-1, 3),
            crop[:, 0:6, :].reshape(-1, 3),
            crop[:, -6:, :].reshape(-1, 3),
        ], axis=0)
        bg_rgb = np.median(border, axis=0).astype(np.float32)

    crop_lab = _rgb_to_lab_u8_scale(crop)
    bg_lab = _rgb_to_lab_u8_scale(np.uint8([[bg_rgb]]))[0, 0]
    dist = np.linalg.norm(crop_lab - bg_lab[None, None, :], axis=2)

    outer_th = float(bg_cfg.get("lab_outer_thresh", 22.0))
    inner_th = float(bg_cfg.get("lab_interior_thresh", 26.0))
    if float(bg_rgb.min()) >= 235.0:
        outer_th = min(outer_th, 14.0)
        inner_th = min(inner_th, 4.0)

    bg_cand = (dist < outer_th).astype(np.uint8)
    outside = _flood_outer_bg(bg_cand)

    interior_bg, kept = interior_pockets(dist, outside, crop_lab, outer_th, inner_th,
                                         args.min_hole, args.min_outlined_hole, args.outline_L)
    print(f"interior pockets made transparent (x, y, area): {kept}")
    fg_mask = ((~outside) & (~interior_bg)).astype(np.uint8)

    num_labels, labels, stats, _ = _connected_components_8(fg_mask)
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, 4]))
        fg_mask = (labels == largest).astype(np.uint8)

    if _HAS_CV2:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        eroded = cv2.erode(fg_mask, kernel, iterations=1)
    else:
        k3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        fg_b = _ndi.binary_closing(fg_mask > 0, structure=k3)
        fg_mask = fg_b.astype(np.uint8)
        eroded = _ndi.binary_erosion(fg_b, structure=k3).astype(np.uint8)

    alpha = (fg_mask * 255).astype(np.uint8)
    edge_band = (fg_mask > 0) & (eroded == 0)
    edge_alpha = np.clip((dist - (outer_th * 0.65)) / max(outer_th * 0.65, 1.0), 0.0, 1.0)
    alpha_f = alpha.astype(np.float32) / 255.0
    alpha_f[edge_band] = np.minimum(alpha_f[edge_band], edge_alpha[edge_band])
    alpha = np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8)

    ys, xs = np.where(alpha > 16)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    crop_t = crop[y0:y1, x0:x1].copy()
    alpha_t = alpha[y0:y1, x0:x1]
    # Color decontamination (de-fringing) on semi-transparent boundary pixels so pale
    # background bleed along hair/sleeves does not materialize as white 3DGS blobs.
    solid = alpha_t >= 245
    fringe = (alpha_t > 0) & (~solid)
    if solid.any() and fringe.any():
        from scipy.ndimage import distance_transform_edt
        _, nearest_idx = distance_transform_edt(~solid, return_indices=True)
        crop_t[fringe] = crop_t[nearest_idx[0][fringe], nearest_idx[1][fringe]]
    rgba_tight = np.dstack([crop_t, alpha_t])

    canvas_size = 1024
    pad = int(canvas_size * 0.08)
    sh, sw = rgba_tight.shape[:2]
    scale = (canvas_size - 2 * pad) / max(sh, sw)
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    resized = Image.fromarray(rgba_tight, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    canvas.paste(resized, ((canvas_size - nw) // 2, (canvas_size - nh) // 2))

    dst.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst)
    Image.alpha_composite(Image.new("RGBA", (canvas_size, canvas_size), (40, 44, 52, 255)), canvas).convert("RGB").save(preview_dst)
    (dst.parent / "detected_bg.json").write_text(json.dumps({"bg_rgb": bg_rgb.tolist()}, indent=2), encoding="utf-8")
    print(f"Saved: {dst}, bg_rgb={bg_rgb.round(1).tolist()}, preview={preview_dst}")


if __name__ == "__main__":
    main()
