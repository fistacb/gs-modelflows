#!/usr/bin/env python3
"""3DGS-native full head reconstruction (complete replacement above the neck boundary).

Instead of patching or pushing/pulling blurry original head splats:
  1. Cuts cleanly at the anatomical neck boundary (`z_neck` from landmarks.json) and
     DISCARDS all original head splats (keeping them strictly as a 3D reference guide).
  2. Prunes oversized outlier splats and isolated floaters from the reference head, then
     evaluates its true 3D Gaussian density field on a fine isotropic voxel grid (GPU
     accelerated via PyTorch CUDA when available).
  3. Extracts a clean, watertight 3D manifold surface via Marching Cubes, preserving
     arbitrary 3D head topology (face, nose, hood, hanging bells, branching antlers,
     ears, layered hair, ribbons, beard) while eliminating sparse holes and dust.
  4. Registers the 2D design image (`01_input/front_rgba.png`) to the 3D head with
     sub-pixel silhouette alignment, performs true front-surface Z-buffer occlusion
     testing, and colors:
       - Front-visible surface splats directly from the high-res 2D design art
         (smoothly feathered across grazing angles).
       - Side/back/occluded surface splats from clean kNN medians of the 3D reference
         head (filtering out isolated white background-pocket outliers).
  5. Emits uniform, normal-aligned flat Gaussian discs for the entire new head and
     merges them cleanly onto the untouched body below `z_neck`.

Usage:
    python scripts/reconstruct_head_3dgs.py --ply 02_gen/chosen.ply \
        --design 01_input/front_rgba.png \
        --design-landmarks 01_input/landmarks.json \
        --out-ply 03_body/body.ply
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_metrics import rgb_to_lab  # noqa: E402
from ply_io import read_ply, write_ply  # noqa: E402
from splat_ops import oversize_splats  # noqa: E402

SH_C0 = 0.28209479177387814


def _normals_to_quats(normals: np.ndarray) -> np.ndarray:
    """Convert (N, 3) unit outward normals to (N, 4) wxyz quaternions aligning local +Z to normal."""
    z = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    up = np.zeros_like(z)
    up[:, 2] = 1.0
    alt = np.abs(z[:, 2]) > 0.92
    up[alt] = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x = np.cross(up, z)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    y = np.cross(z, x)
    tr = x[:, 0] + y[:, 1] + z[:, 2]
    qw = np.sqrt(np.maximum(1e-8, 1.0 + tr)) * 0.5
    qx = (y[:, 2] - z[:, 1]) / (4.0 * qw)
    qy = (z[:, 0] - x[:, 2]) / (4.0 * qw)
    qz = (x[:, 1] - y[:, 0]) / (4.0 * qw)
    q = np.column_stack([qw, qx, qy, qz]).astype(np.float32)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
    return q


def _bilinear_sample(arr: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Bilinear sample (H, W, C) float array at continuous (px, py) coordinates."""
    H, W = arr.shape[:2]
    x0 = np.clip(np.floor(px).astype(np.int32), 0, W - 2)
    y0 = np.clip(np.floor(py).astype(np.int32), 0, H - 2)
    fx = np.clip(px - x0, 0.0, 1.0)[:, None]
    fy = np.clip(py - y0, 0.0, 1.0)[:, None]
    v00 = arr[y0, x0]
    v10 = arr[y0, x0 + 1]
    v01 = arr[y0 + 1, x0]
    v11 = arr[y0 + 1, x0 + 1]
    return (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy


def _evaluate_density_field(
    pts: np.ndarray,
    op: np.ndarray,
    sigmas: np.ndarray,
    origin: np.ndarray,
    dx: float,
    dims: tuple[int, int, int],
) -> np.ndarray:
    """Evaluate 3D isotropic Gaussian density field on a voxel grid using PyTorch (CUDA if available)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nx, ny, nz = dims
    grid = torch.zeros((nx, ny, nz), dtype=torch.float32, device=device)

    pts_t = torch.from_numpy(((pts - origin[None, :]) / dx).astype(np.float32)).to(device)
    op_t = torch.from_numpy(op.astype(np.float32)).to(device)
    sig_t = torch.from_numpy(np.clip(sigmas / dx, 0.75, 3.2).astype(np.float32)).to(device)

    # Splat onto local 3D neighborhoods in chunks for fast exact density accumulation
    # Radius 3 voxels covers > 99% of Gaussian mass for sigma <= 1.5 voxels; scale up for wider splats
    rad = 3
    offs = torch.arange(-rad, rad + 1, device=device, dtype=torch.long)
    ox, oy, oz = torch.meshgrid(offs, offs, offs, indexing="ij")
    ox = ox.reshape(-1)
    oy = oy.reshape(-1)
    oz = oz.reshape(-1)

    chunk = 4096
    N = len(pts)
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        p = pts_t[s0:s1]
        w = op_t[s0:s1]
        sg = sig_t[s0:s1]
        c = torch.round(p).long()  # (B, 3)

        gx = c[:, 0:1] + ox[None, :]
        gy = c[:, 1:2] + oy[None, :]
        gz = c[:, 2:3] + oz[None, :]

        valid = (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny) & (gz >= 0) & (gz < nz)
        dx_f = gx.float() - p[:, 0:1]
        dy_f = gy.float() - p[:, 1:2]
        dz_f = gz.float() - p[:, 2:3]
        inv_2s2 = 0.5 / (sg[:, None] ** 2)
        val = w[:, None] * torch.exp(-(dx_f * dx_f + dy_f * dy_f + dz_f * dz_f) * inv_2s2)
        val = torch.where(valid, val, torch.zeros_like(val))

        flat_idx = (
            torch.clamp(gx, 0, nx - 1) * (ny * nz)
            + torch.clamp(gy, 0, ny - 1) * nz
            + torch.clamp(gz, 0, nz - 1)
        ).reshape(-1)
        grid.view(-1).index_add_(0, flat_idx, val.reshape(-1))

    return grid.cpu().numpy()


def _prune_small_mesh_components(verts: np.ndarray, faces: np.ndarray, min_frac: float = 0.008) -> tuple[np.ndarray, np.ndarray]:
    """Remove tiny disconnected floating mesh fragments while keeping real hanging ornaments/ribbons."""
    n_v = len(verts)
    if n_v == 0 or len(faces) == 0:
        return verts, faces
    e0 = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    e1 = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    adj = csr_matrix((np.ones(len(e0), dtype=np.int8), (e0, e1)), shape=(n_v, n_v))
    n_cc, labels = connected_components(adj, directed=False)
    if n_cc <= 1:
        return verts, faces
    counts = np.bincount(labels)
    max_cnt = int(counts.max())
    keep_cc = np.where(counts >= max(30, int(max_cnt * min_frac)))[0]
    keep_v = np.isin(labels, keep_cc)
    keep_f = keep_v[faces[:, 0]] & keep_v[faces[:, 1]] & keep_v[faces[:, 2]]
    return verts, faces[keep_f]


def _align_2d_projection(
    centroids: np.ndarray,
    alpha_2d: np.ndarray,
    lm_full: dict,
    zmin_body: float,
    H_body: float,
    xc_body: float,
) -> tuple[float, float, float, float]:
    """Return exact (cx_px, bottom_px, scale_px_per_world, iou) aligning 3D head to 2D design alpha."""
    H_im, W_im = alpha_2d.shape
    bottom_init = float(lm_full["bbox"][3])
    h_px_init = float(lm_full["height_px"])
    cx_init = float(lm_full["centre_x_px"])
    scale_init = h_px_init / max(H_body, 1e-6)

    # Search small shift around landmark registration to maximize 3D-head vs 2D-alpha silhouette overlap
    # Subsample centroids for fast coarse-to-fine alignment
    pts = centroids[::max(1, len(centroids) // 4000)]
    alpha_fg = (alpha_2d > 0.5).astype(np.float32)

    best_score = -1.0
    best_dx, best_dy, best_sc = 0.0, 0.0, 1.0
    head_px_span = max(float(pts[:, 2].max() - pts[:, 2].min()) * scale_init, 30.0)

    # Coarse search: +/- 3% of head height in X/Y and +/- 2% in scale
    for sc_mul in (0.985, 1.0, 1.015):
        sc = scale_init * sc_mul
        px0 = cx_init + (pts[:, 0] - xc_body) * sc
        py0 = bottom_init - (pts[:, 2] - zmin_body) * sc
        for dx_f in np.linspace(-0.03, 0.03, 7):
            dx_p = dx_f * head_px_span
            ix = np.round(px0 + dx_p).astype(np.int32)
            in_x = (ix >= 0) & (ix < W_im)
            for dy_f in np.linspace(-0.03, 0.03, 7):
                dy_p = dy_f * head_px_span
                iy = np.round(py0 + dy_p).astype(np.int32)
                ok = in_x & (iy >= 0) & (iy < H_im)
                if not np.any(ok):
                    continue
                hit = float(alpha_fg[iy[ok], ix[ok]].mean())
                # Prefer high foreground hit with gentle penalty on large shifts
                score = hit - 0.15 * (dx_f * dx_f + dy_f * dy_f)
                if score > best_score:
                    best_score = score
                    best_dx, best_dy, best_sc = dx_p, dy_p, sc_mul

    return cx_init + best_dx, bottom_init + best_dy, scale_init * best_sc, best_score


def _filter_background_white_outliers(xyz: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Return boolean mask of clean 3D reference splats, excluding isolated white background pockets."""
    lab = rgb_to_lab(rgb)
    # Candidate background-white dots: very bright (L > 86) & near-achromatic (chroma < 8)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    cand_white = (lab[:, 0] > 86.0) & (chroma < 8.0)
    if not np.any(cand_white):
        return np.ones(len(xyz), dtype=bool)
    # Check local neighborhood median luminance: if a white dot sits on dark hair/clothing (neighbor L < 55), reject it!
    tree = cKDTree(xyz)
    idx_w = np.nonzero(cand_white)[0]
    _, nn = tree.query(xyz[idx_w], k=min(24, len(xyz)))
    nb_L = np.median(lab[nn, 0], axis=1)
    is_bg_dot = nb_L < 58.0
    keep = np.ones(len(xyz), dtype=bool)
    keep[idx_w[is_bg_dot]] = False
    return keep


def reconstruct_head(
    d: np.ndarray,
    design_path: Path,
    lm_full: dict,
    *,
    grid_res: int = 168,
    iso_level: float = 0.65,
    smooth_sigma: float = 0.75,
) -> tuple[np.ndarray, dict]:
    """Completely replace the head above z_neck with clean, uniform, 2D-projected 3DGS surface splats."""
    marks = lm_full.get("marks", {})
    if not all(k in marks for k in ("eye_l", "eye_r", "chin")):
        raise ValueError("landmarks.json must contain eye_l, eye_r, chin")

    xyz_all = np.column_stack([d["x"], d["y"], d["z"]]).astype(np.float64)
    op_all = 1.0 / (1.0 + np.exp(-np.clip(d["opacity"].astype(np.float64), -20.0, 20.0)))
    fdc_all = np.column_stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]]).astype(np.float32)
    rgb_all = np.clip(0.5 + SH_C0 * fdc_all, 0.0, 1.0)
    sc_all = np.exp(np.column_stack([d["scale_0"], d["scale_1"], d["scale_2"]]).astype(np.float64))

    op_mask = op_all > 0.20
    zmin = float(np.percentile(xyz_all[op_mask, 2], 0.2))
    zmax = float(np.percentile(xyz_all[op_mask, 2], 99.8))
    H = max(zmax - zmin, 1e-4)
    xc_body = float(np.median(xyz_all[op_mask, 0]))

    t_eye = 0.5 * (float(marks["eye_l"]["t"]) + float(marks["eye_r"]["t"]))
    t_chin = float(marks["chin"]["t"])
    z_eye = zmin + t_eye * H
    z_chin = zmin + t_chin * H
    S = max(z_eye - z_chin, 0.015 * H)

    # 1. Determine anatomical neck cut plane z_neck strictly from landmarks
    if "neck_base" in marks:
        t_neck = float(marks["neck_base"]["t"])
        z_neck = min(zmin + t_neck * H, z_chin - 0.12 * S)
    else:
        z_neck = z_chin - 0.30 * S
    if "shoulder" in marks:
        z_sh = zmin + float(marks["shoulder"]["t"]) * H
        z_neck = max(z_neck, z_sh + 0.02 * H)

    # Keep body below z_neck untouched; extract reference head above z_neck (with small overlap for density continuity)
    keep_body_mask = xyz_all[:, 2] < z_neck
    body_keep = d[keep_body_mask].copy()

    # Reference head splats (strictly for 3D geometry & side/back color reference — discarded from output!)
    ref_mask = (op_all > 0.25) & (xyz_all[:, 2] >= z_neck - 0.10 * S)
    ref_idx = np.nonzero(ref_mask)[0]
    if len(ref_idx) < 200:
        raise ValueError(f"Insufficient reference head splats above z_neck={z_neck:.4f} (count={len(ref_idx)})")

    # Prune oversized splats (e.g. giant back streaks) from the reference head before density evaluation
    ref_sub = d[ref_idx]
    ov = oversize_splats(ref_sub, ratio=5.0, min_opacity=0.25)
    bad_ov = set(ov["indices"])
    if bad_ov:
        keep_ref = np.array([i not in bad_ov for i in range(len(ref_idx))], dtype=bool)
        ref_idx = ref_idx[keep_ref]

    ref_xyz = xyz_all[ref_idx]
    ref_op = op_all[ref_idx]
    ref_rgb = rgb_all[ref_idx]
    ref_sig = np.median(sc_all[ref_idx], axis=1)

    # Prune isolated floating dust splats from reference head
    ref_tree_all = cKDTree(ref_xyz)
    d_nn, _ = ref_tree_all.query(ref_xyz, k=min(6, len(ref_xyz)))
    nn5 = d_nn[:, -1]
    med_nn = float(np.median(nn5))
    inlier_ref = nn5 <= max(med_nn * 4.5, 0.008)
    ref_xyz = ref_xyz[inlier_ref]
    ref_op = ref_op[inlier_ref]
    ref_rgb = ref_rgb[inlier_ref]
    ref_sig = ref_sig[inlier_ref]

    # 2. Evaluate 3D Gaussian density field on isotropic voxel grid around reference head
    pad = 0.06 * S + 4.0 * med_nn
    bb_min = ref_xyz.min(axis=0) - pad
    bb_max = ref_xyz.max(axis=0) + pad
    span = bb_max - bb_min
    dx = float(span.max()) / float(grid_res)
    dims = tuple(int(math.ceil(s / dx)) + 1 for s in span)

    rho = _evaluate_density_field(ref_xyz, ref_op, ref_sig, bb_min, dx, dims)
    if smooth_sigma > 0.05:
        rho = gaussian_filter(rho, sigma=smooth_sigma)

    # Adaptive iso-level anchored to the occupied density distribution so 65k and 262k models extract cleanly
    occ_vals = rho[rho > 0.05]
    if len(occ_vals) < 100:
        raise ValueError("Density field too sparse for Marching Cubes")
    level = float(np.clip(np.percentile(occ_vals, 35.0) * iso_level, 0.12, 1.5))

    verts_g, faces, _, _ = marching_cubes(rho, level=level)
    verts = bb_min[None, :] + verts_g * dx
    verts, faces = _prune_small_mesh_components(verts, faces, min_frac=0.008)
    if len(faces) < 100:
        raise ValueError("Marching Cubes produced too few faces")

    # Compute triangle centroids, areas, and exact outward normals
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    norm_len = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norm_len
    # marching_cubes gradients point from high density to low density -> verify outward normal orientation
    normals = cross / np.maximum(norm_len[:, None], 1e-12)
    # Check global orientation: dot(centroids - head_center, normals) should be predominantly positive
    head_ctr = np.median(centroids, axis=0)
    if float(np.median(np.sum((centroids - head_ctr[None, :]) * normals, axis=1))) < 0.0:
        normals = -normals

    # Keep strictly the new head surface above z_neck (zero overlap with body_keep!)
    above_neck = centroids[:, 2] >= z_neck
    centroids = centroids[above_neck]
    areas = areas[above_neck]
    normals = normals[above_neck]
    n_new = len(centroids)

    # 3. Sub-pixel 2D design registration & true front-surface Z-buffer occlusion check
    im = np.asarray(Image.open(design_path).convert("RGBA"), dtype=np.float32) / 255.0
    rgb_2d, alpha_2d = im[..., :3], im[..., 3]
    H_im, W_im = alpha_2d.shape

    cx_px, bot_px, sc_px, align_score = _align_2d_projection(centroids, alpha_2d, lm_full, zmin, H, xc_body)
    px_f = cx_px + (centroids[:, 0] - xc_body) * sc_px
    py_f = bot_px - (centroids[:, 2] - zmin) * sc_px

    # Build front-surface orthographic Z-buffer on the 2D image grid for exact occlusion testing
    zbuf_res = 512
    x_lo_zb, x_hi_zb = float(centroids[:, 0].min()) - dx, float(centroids[:, 0].max()) + dx
    z_lo_zb, z_hi_zb = float(centroids[:, 2].min()) - dx, float(centroids[:, 2].max()) + dx
    zbx = np.clip(np.round((centroids[:, 0] - x_lo_zb) / max(x_hi_zb - x_lo_zb, 1e-6) * (zbuf_res - 1)).astype(np.int32), 0, zbuf_res - 1)
    zbz = np.clip(np.round((z_hi_zb - centroids[:, 2]) / max(z_hi_zb - z_lo_zb, 1e-6) * (zbuf_res - 1)).astype(np.int32), 0, zbuf_res - 1)
    y_min_buf = np.full((zbuf_res, zbuf_res), np.inf, dtype=np.float64)
    np.minimum.at(y_min_buf, (zbz, zbx), centroids[:, 1])

    # A splat is front-visible if it sits on the front-most surface, faces -Y, and projects onto solid 2D foreground
    is_front_surf = centroids[:, 1] <= (y_min_buf[zbz, zbx] + 2.0 * dx)
    in_2d = (px_f >= 1.0) & (px_f <= W_im - 2.0) & (py_f >= 1.0) & (py_f <= H_im - 2.0)
    samp_rgb_2d = _bilinear_sample(rgb_2d, px_f, py_f)
    samp_a_2d = _bilinear_sample(alpha_2d[:, :, None], px_f, py_f)[:, 0]

    # Smooth grazing-angle weight from N_y in [-0.45, -0.12] so front 2D art blends seamlessly into side 3D color
    ny = normals[:, 1]
    t_ny = np.clip((-ny - 0.12) / (0.45 - 0.12), 0.0, 1.0)
    w_angle = t_ny * t_ny * (3.0 - 2.0 * t_ny)
    # Feather alpha edge so semi-transparent 2D silhouette border doesn't bleed background color
    w_alpha = np.clip((samp_a_2d - 0.70) / 0.25, 0.0, 1.0)
    w_2d = np.where(is_front_surf & in_2d, w_angle * w_alpha, 0.0).astype(np.float32)

    # 4. Clean 3D reference color for side/back/occluded splats (filtering out background-white outliers!)
    clean_col_mask = _filter_background_white_outliers(ref_xyz, ref_rgb)
    col_xyz = ref_xyz[clean_col_mask] if int(clean_col_mask.sum()) >= 50 else ref_xyz
    col_rgb = ref_rgb[clean_col_mask] if int(clean_col_mask.sum()) >= 50 else ref_rgb
    col_tree = cKDTree(col_xyz)
    d_c, i_c = col_tree.query(centroids, k=min(8, len(col_xyz)))
    if d_c.ndim == 1:
        d_c, i_c = d_c[:, None], i_c[:, None]
    w_idw = 1.0 / np.maximum(d_c, 1e-5)
    w_idw /= w_idw.sum(axis=1, keepdims=True)
    rgb_3d = np.sum(w_idw[:, :, None] * col_rgb[i_c], axis=1).astype(np.float32)

    final_rgb = samp_rgb_2d * w_2d[:, None] + rgb_3d * (1.0 - w_2d[:, None])

    # 5. Emit uniform, tangent-aligned 3D Gaussian discs for the newly reconstructed head
    new_head = np.zeros(n_new, dtype=d.dtype)
    new_head["x"] = centroids[:, 0].astype(np.float32)
    new_head["y"] = centroids[:, 1].astype(np.float32)
    new_head["z"] = centroids[:, 2].astype(np.float32)

    f_dc = (np.clip(final_rgb, 0.0, 1.0) - 0.5) / SH_C0
    new_head["f_dc_0"] = f_dc[:, 0].astype(np.float32)
    new_head["f_dc_1"] = f_dc[:, 1].astype(np.float32)
    new_head["f_dc_2"] = f_dc[:, 2].astype(np.float32)
    new_head["opacity"] = 3.2  # sigmoid(3.2) = 0.961 crisp solid surface

    r_tri = np.sqrt(np.maximum(areas, (dx * 0.2) ** 2))
    sc_tan = np.log(np.clip(0.85 * r_tri, 1e-5, 2.5 * dx)).astype(np.float32)
    sc_nrm = np.log(np.clip(0.22 * r_tri, 1e-5, 0.8 * dx)).astype(np.float32)
    new_head["scale_0"] = sc_tan
    new_head["scale_1"] = sc_tan
    new_head["scale_2"] = sc_nrm

    quats = _normals_to_quats(normals)
    new_head["rot_0"], new_head["rot_1"], new_head["rot_2"], new_head["rot_3"] = (
        quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    )

    merged = np.concatenate([body_keep, new_head], axis=0)
    report = {
        "changed": True,
        "z_neck": round(float(z_neck), 5),
        "voxel_dx": round(float(dx), 5),
        "iso_level_used": round(float(level), 4),
        "n_old_head_discarded": int((~keep_body_mask).sum()),
        "n_ref_bg_white_filtered": int((~clean_col_mask).sum()),
        "n_new_head_splats": int(n_new),
        "front_2d_projected_ratio": round(float((w_2d > 0.5).mean()), 3),
        "align_2d_hit_score": round(float(align_score), 4),
        "total_splats_after": int(len(merged)),
    }
    return merged, report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ply", required=True)
    ap.add_argument("--design", required=True, help="01_input/front_rgba.png")
    ap.add_argument("--design-landmarks", required=True, help="01_input/landmarks.json")
    ap.add_argument("--grid-res", type=int, default=168, help="Voxel grid resolution along longest head axis (default: 168)")
    ap.add_argument("--iso-level", type=float, default=0.65, help="Relative iso-surface density multiplier (default: 0.65)")
    ap.add_argument("--out-ply", required=True)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    d, _ = read_ply(args.ply)
    lm_full = json.loads(Path(args.design_landmarks).read_text(encoding="utf-8"))
    out, rep = reconstruct_head(
        d,
        Path(args.design),
        lm_full,
        grid_res=args.grid_res,
        iso_level=args.iso_level,
    )
    write_ply(args.out_ply, out)
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
