"""Unified World-Space 3D Voxel-Shadowed Lighting & Animated Water Reflection Engine for 3DGS Scenes & Characters.

Self-contained reusable module in `gs-relight`:
  - `estimate_prop_normals(xyz, op)`: smooth outward PCA + radial normals per prop (Z-up)
  - `estimate_char_anime_normals(xyz_v1, op)`: smooth outward + ellipsoidal anime-face normals (Z-up, -Y forward)
  - `build_voxel_shadow_grid(xyz, op, voxel_size, bounds=None)`: 3D occupancy density grid for raymarched sun shadows
  - `query_sun_visibility(pts, grid, bmin, vs, sun_dir, n_steps=18)`: raymarched 3D sun visibility in [shadow_floor, 1.0]
  - `apply_world_lighting(xyz, rgb, op, sc, R, normals, grid, bmin, vs, rig, ...)`: unified sun + sky + ground/water bounce + point lights + rim + luminance-preserving ACES tonemap
  - `build_animated_water_splats(t_sec, sun_dir, x_range, y_range, ...)`: dynamic 3DGS water surface wave-normal sun glints & rippling reflections
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


DEFAULT_MORNING_RIG = {
    "sun_dir": [-0.54, -0.40, 0.74],
    "sun_color": [1.46, 1.36, 1.14],
    "sky_color": [0.42, 0.68, 1.00],
    "ground_color": [0.38, 0.60, 0.70],
    "shadow_tint": [0.46, 0.64, 0.94],
    "ambient_strength": 0.34,
    "key_strength": 1.06,
    "rim_color": [1.00, 0.95, 0.80],
    "rim_strength": 0.22,
    "point_lights": [],  # list of {"pos": [x,y,z], "color": [r,g,b], "intensity": float, "radius": float}
}


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def aces_luma_preserve(x: np.ndarray, chroma_keep: float = 0.88) -> np.ndarray:
    """Luminance-preserving ACES Filmic tonemap (keeps anime/watercolor hues crisp and un-muddied)."""
    x = np.maximum(x, 0.0)
    lum = np.maximum(x @ np.array([0.2126, 0.7152, 0.0722]), 1e-6)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    lum_out = np.clip((lum * (a * lum + b)) / (lum * (c * lum + d) + e), 0.0, 1.0)
    per_ch = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    pres = np.clip(x * (lum_out / lum)[:, None], 0.0, 1.0)
    return np.clip(chroma_keep * pres + (1.0 - chroma_keep) * per_ch, 0.0, 1.0)


def _norm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def estimate_prop_normals(xyz: np.ndarray, op: np.ndarray, k: int = 14) -> np.ndarray:
    """Estimate smooth outward surface normals for a single Z-up 3DGS prop."""
    n = len(xyz)
    if n < 24:
        return np.tile(np.array([[0.0, 0.0, 1.0]]), (n, 1))
    vis = op > 0.15
    sub_idx = np.where(vis)[0] if vis.sum() >= 24 else np.arange(n)
    if len(sub_idx) > 16000:
        sub_idx = np.random.default_rng(1).choice(sub_idx, size=16000, replace=False)
    pts_sub = xyz[sub_idx]
    tree = cKDTree(pts_sub)
    kk = min(k, len(pts_sub))
    _, nbr = tree.query(pts_sub, k=kk)
    neigh = pts_sub[nbr]
    diff = neigh - neigh.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", diff, diff) / kk
    _, vecs = np.linalg.eigh(cov)
    n_sub = vecs[:, :, 0]

    c_mid = np.array([
        float(np.median(pts_sub[:, 0])),
        float(np.median(pts_sub[:, 1])),
        float(np.percentile(pts_sub[:, 2], 35)),
    ])
    out_vec = _norm(pts_sub - c_mid)
    n_sub[np.einsum("ni,ni->n", n_sub, out_vec) < 0.0] *= -1.0
    n_sub = _norm(0.72 * n_sub + 0.28 * out_vec)
    _, nbr_sm = tree.query(pts_sub, k=min(10, len(pts_sub)))
    for _ in range(2):
        n_sub = _norm(n_sub[nbr_sm].mean(axis=1))
    _, idx_all = tree.query(xyz, k=1)
    return n_sub[idx_all]


def estimate_char_anime_normals(
    xyz_v1: np.ndarray,
    op: np.ndarray,
    face_center: tuple[float, float, float] | None = None,
    face_radii: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate smooth outward + ellipsoidal anime-face normals for a v1 Z-up (-Y forward) character.

    Pass `face_center` / `face_radii` in model units, e.g. from the head part. The fallback only fits
    big-headed characters (face at 68% of the height).
    """
    n_raw = estimate_prop_normals(xyz_v1, op, k=18)
    z_min, z_max = float(np.percentile(xyz_v1[:, 2], 1)), float(np.percentile(xyz_v1[:, 2], 99))
    h = max(z_max - z_min, 1e-4)
    center = np.array([0.0, 0.02 * h, z_min + 0.68 * h] if face_center is None else face_center, float)
    radii = np.array([0.22 * h, 0.18 * h, 0.20 * h] if face_radii is None else face_radii, float)
    if center.shape != (3,) or radii.shape != (3,) or not (radii > 0).all():
        raise ValueError("face_center and face_radii need three values, radii positive")
    d = (xyz_v1 - center) / radii
    face_ellip = _norm(d)
    face_mask = (
        np.clip((d[:, 2] + 0.9) / 0.6, 0.0, 1.0)
        * np.clip((0.9 - d[:, 2]) / 0.5, 0.0, 1.0)
        * np.clip((2 / 9 - d[:, 1]) / (4 / 9), 0.0, 1.0)
    )
    if face_center is not None:
        # Hands and props beside an explicitly located head are not the face.
        face_mask *= np.clip((1.25 - np.abs(d[:, 0])) / 0.25, 0.0, 1.0)
    normals = _norm(n_raw * (1.0 - 0.85 * face_mask[:, None]) + face_ellip * (0.85 * face_mask[:, None]))
    return normals, face_mask


def build_voxel_shadow_grid(
    xyz: np.ndarray,
    op: np.ndarray,
    voxel_size: float = 0.08,
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.float32]:
    """Build a 3D occupancy density grid over a Z-up scene for raymarched sun shadow occlusion."""
    vis = op > 0.22
    pts = xyz[vis] if vis.any() else xyz
    if bounds is not None:
        bmin = np.asarray(bounds[0], dtype=np.float32)
        bmax = np.asarray(bounds[1], dtype=np.float32)
    else:
        bmin = np.percentile(pts, 1, axis=0).astype(np.float32) - 0.3
        bmax = np.percentile(pts, 99, axis=0).astype(np.float32) + 0.3
    dims = np.ceil((bmax - bmin) / voxel_size).astype(np.int32) + 1
    grid = np.zeros(tuple(dims), dtype=np.float32)
    idx = np.floor((pts - bmin) / voxel_size).astype(np.int32)
    valid = np.all((idx >= 0) & (idx < dims), axis=1)
    idx = idx[valid]
    np.add.at(grid, (idx[:, 0], idx[:, 1], idx[:, 2]), 0.38)
    grid = np.clip(grid, 0.0, 1.0)
    return grid, bmin, np.float32(voxel_size)


def query_sun_visibility(
    pts: np.ndarray,
    grid: np.ndarray,
    bmin: np.ndarray,
    vs: float,
    sun_dir: np.ndarray,
    n_steps: int = 18,
    shadow_floor: float = 0.20,
) -> np.ndarray:
    """Raymarch from each 3D point toward sun_dir through the 3D voxel grid -> visibility in [shadow_floor, 1.0]."""
    sdir = _norm(np.asarray(sun_dir, dtype=np.float32))
    dims = np.array(grid.shape, dtype=np.int32)
    occ = np.zeros(len(pts), dtype=np.float32)
    step_dists = np.linspace(vs * 2.6, vs * (2.6 + n_steps * 1.45), n_steps, dtype=np.float32)
    for d in step_dists:
        q = pts + sdir[None, :] * d
        ix = np.floor((q - bmin) / vs).astype(np.int32)
        in_b = (
            (ix[:, 0] >= 0) & (ix[:, 0] < dims[0]) &
            (ix[:, 1] >= 0) & (ix[:, 1] < dims[1]) &
            (ix[:, 2] >= 0) & (ix[:, 2] < dims[2])
        )
        if in_b.any():
            occ[in_b] += grid[ix[in_b, 0], ix[in_b, 1], ix[in_b, 2]] * 0.24
    return np.clip(np.exp(-occ * 1.35), shadow_floor, 1.0)


def apply_world_lighting(
    xyz: np.ndarray,
    rgb: np.ndarray,
    op: np.ndarray,
    sc: np.ndarray,
    R: np.ndarray,
    normals: np.ndarray,
    grid: np.ndarray,
    bmin: np.ndarray,
    vs: float,
    rig: dict = DEFAULT_MORNING_RIG,
    *,
    is_water: bool = False,
    is_char: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shade a 3DGS cloud (stage prop or posed character) with unified 3D voxel-shadowed world lighting."""
    lin = srgb_to_linear(rgb)
    sun_dir = _norm(np.asarray(rig["sun_dir"], float))
    sun_col = np.asarray(rig["sun_color"], float)
    sky_col = np.asarray(rig["sky_color"], float)
    gnd_col = np.asarray(rig["ground_color"], float)
    sh_tint = np.asarray(rig["shadow_tint"], float)

    sun_vis = query_sun_visibility(xyz.astype(np.float32), grid, bmin, float(vs), sun_dir).astype(np.float64)
    if is_char:
        sun_vis = 0.48 + 0.52 * sun_vis

    ndotl = np.einsum("ni,i->n", normals, sun_dir)
    key_nl = np.clip((ndotl + (0.28 if is_char else 0.16)) / 1.02, 0.0, 1.0)
    key_nl = key_nl * key_nl * (3.0 - 2.0 * key_nl)
    key = key_nl * sun_vis

    up_fac = 0.5 * (normals[:, 2] + 1.0)
    near_gnd = np.clip(1.0 - xyz[:, 2] / 1.4, 0.0, 1.0)
    hemi = up_fac[:, None] * sky_col[None, :] + (1.0 - up_fac[:, None]) * gnd_col[None, :] * (0.75 + 0.45 * near_gnd[:, None])

    pt_light = np.zeros_like(lin)
    for pl in rig.get("point_lights", []):
        l_vec = np.asarray(pl["pos"], float)[None, :] - xyz
        l_dist = np.linalg.norm(l_vec, axis=1)
        l_dir = l_vec / np.maximum(l_dist[:, None], 1e-5)
        l_att = np.clip(1.0 - l_dist / float(pl.get("radius", 2.5)), 0.0, 1.0) ** 2
        l_ndotl = np.clip(np.einsum("ni,ni->n", normals, l_dir) * 0.65 + 0.35, 0.0, 1.0)
        pt_light += (float(pl.get("intensity", 0.6)) * l_att * l_ndotl)[:, None] * np.asarray(pl["color"], float)[None, :]

    rim = np.clip(1.0 - np.abs(normals[:, 1]), 0.0, 1.0) ** 2 * np.clip(normals[:, 2] + 0.3, 0.0, 1.0) * sun_vis
    rim_light = (float(rig.get("rim_strength", 0.22)) * rim)[:, None] * np.asarray(rig.get("rim_color", [1.0, 0.95, 0.8]), float)[None, :]

    if is_water:
        light = 0.58 * hemi + 0.62 * sun_col[None, :] * (0.35 + 0.65 * key[:, None]) + 0.35 * pt_light
    else:
        shadow_fill = sh_tint[None, :] * (1.0 - key[:, None])
        light = (
            float(rig.get("ambient_strength", 0.34)) * hemi
            + float(rig.get("key_strength", 1.06)) * sun_col[None, :] * key[:, None]
            + 0.14 * shadow_fill
            + pt_light
            + (0.55 * rim_light if is_char else 0.30 * rim_light)
        )

    out_srgb = linear_to_srgb(aces_luma_preserve(lin * light, chroma_keep=0.88))
    return xyz, np.clip(out_srgb, 0.0, 1.0), op, sc, R


def build_animated_water_splats(
    t_sec: float,
    sun_dir: np.ndarray,
    x_range: tuple[float, float] = (-3.6, 3.6),
    y_range: tuple[float, float] = (-6.4, -1.35),
    z_level: float = 0.024,
    nx: int = 26,
    ny: int = 22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate dynamic 3DGS water-surface specular glints & rippling reflection bands from traveling wave normals."""
    wxs = np.linspace(x_range[0], x_range[1], nx)
    wys = np.linspace(y_range[0], y_range[1], ny)
    wgx, wgy = np.meshgrid(wxs, wys, indexing="xy")
    wx, wy = wgx.ravel(), wgy.ravel()
    ph1 = wx * 2.4 + wy * 3.1 - t_sec * 2.6
    ph2 = -wx * 1.9 + wy * 4.2 - t_sec * 3.2
    dh_dx = 0.14 * np.cos(ph1) - 0.10 * np.cos(ph2)
    dh_dy = 0.18 * np.cos(ph1) + 0.14 * np.cos(ph2)
    nw = _norm(np.column_stack([-dh_dx, -dh_dy, np.ones_like(dh_dx)]))

    half_v = _norm(_norm(np.asarray(sun_dir, float)) + np.array([0.0, 0.45, 0.89]))
    spec = np.clip(nw @ half_v, 0.0, 1.0) ** 14
    crest = 0.5 + 0.5 * np.sin(ph1) * np.cos(ph2 * 0.7)

    pts, cols, ops, scs = [], [], [], []
    for k in range(len(wx)):
        sp_k, wc_k = float(spec[k]), float(crest[k])
        if sp_k > 0.18:
            pts.append([float(wx[k]), float(wy[k]), z_level + 0.008])
            cols.append([1.00, 0.98, 0.88])
            ops.append(min(0.88, 0.35 + 0.75 * sp_k))
            sg = 0.025 + 0.030 * sp_k
            scs.append([sg * 1.8, sg * 0.85, 0.008])
        elif wc_k > 0.55:
            pts.append([float(wx[k]), float(wy[k]), z_level + 0.006 * wc_k])
            cols.append([0.58, 0.82, 0.96])
            ops.append(0.32 * (wc_k - 0.55) / 0.45)
            scs.append([0.16, 0.075, 0.009])
    if not pts:
        pts = [[0.0, 0.0, -5.0]]; cols = [[0.0, 0.0, 0.0]]; ops = [0.001]; scs = [[0.005, 0.005, 0.005]]
    xyz = np.array(pts, float)
    return xyz, np.array(cols, float), np.array(ops, float), np.array(scs, float), np.broadcast_to(np.eye(3), (len(xyz), 3, 3)).copy()
