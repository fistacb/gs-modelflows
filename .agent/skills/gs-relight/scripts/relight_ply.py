"""Physics-inspired 3DGS Relighting Engine (Linear RGB + PCA Normals + Voxel Self-Shadow + Anime/Realistic Styles).

Supports both stylized anime characters (`--style anime`) and detailed realistic/fantasy characters
(`--style realistic`) without retraining.
Geometry (xyz, scale, rot, opacity) is preserved 100% identically; only SH0 `f_dc_0..2` is updated.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

# Allow importing ply_io / splat_ops from shared/
_HERE = Path(__file__).resolve().parent
for _cand in (
    _HERE,
    next(root / "shared" for root in Path(__file__).resolve().parents[1:5]
            if (root / "shared" / "splat_ops.py").is_file()),
):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from ply_io import read_ply, write_ply
from splat_ops import sigmoid, xyz_of

SH_C0 = 0.28209479177387814


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def aces_tonemap(x: np.ndarray, chroma_preserve: float = 0.75) -> np.ndarray:
    """Luminance-based ACES Filmic tone map that preserves hue & saturation."""
    x = np.maximum(x, 0.0)
    lum = np.maximum(x @ np.array([0.2126, 0.7152, 0.0722]), 1e-6)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    lum_out = np.clip((lum * (a * lum + b)) / (lum * (c * lum + d) + e), 0.0, 1.0)
    per_ch = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    lum_pres = np.clip(x * (lum_out / lum)[:, None], 0.0, 1.0)
    return np.clip(chroma_preserve * lum_pres + (1.0 - chroma_preserve) * per_ch, 0.0, 1.0)


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_occupancy_grid(xyz: np.ndarray, opacity_prob: np.ndarray, grid_res: int = 88):
    """Build a smooth 3D voxel occupancy field for soft self-shadowing and cavity/rim visibility."""
    vis = opacity_prob > 0.22
    pts = xyz[vis] if vis.sum() > 50 else xyz
    op = opacity_prob[vis] if vis.sum() > 50 else opacity_prob

    p_min = np.percentile(pts, 0.5, axis=0) - 0.06
    p_max = np.percentile(pts, 99.5, axis=0) + 0.06
    extent = np.maximum(p_max - p_min, 1e-4)
    voxel_size = float(extent.max()) / float(grid_res)
    dims = np.maximum(np.ceil(extent / voxel_size).astype(int) + 1, 4)

    idx = np.floor((pts - p_min) / voxel_size).astype(int)
    idx = np.clip(idx, 0, dims - 1)
    grid = np.zeros(tuple(dims), dtype=np.float32)
    np.add.at(grid, (idx[:, 0], idx[:, 1], idx[:, 2]), op.astype(np.float32))
    # Normalize per-voxel density into [0, 1] occupancy and softly blur to avoid splat grain
    pos = grid[grid > 0]
    med_occ = float(np.median(pos)) if len(pos) > 0 else 1.0
    occ = np.clip(grid / max(med_occ * 1.2, 1e-4), 0.0, 1.0)
    occ = gaussian_filter(occ, sigma=0.95)
    return occ, p_min, voxel_size, dims


def march_voxel_visibility(
    xyz: np.ndarray,
    dirs: np.ndarray,
    occ: np.ndarray,
    p_min: np.ndarray,
    voxel_size: float,
    dims: np.ndarray,
    steps_vox: tuple[float, ...],
    density_scale: float = 0.55,
    normals: np.ndarray | None = None,
    normal_bias_vox: float = 0.0,
) -> np.ndarray:
    """Raymarch through 3D occupancy grid along `dirs` with optional normal bias to eliminate shadow acne."""
    accum = np.zeros(len(xyz), dtype=np.float64)
    origin = xyz if (normals is None or normal_bias_vox <= 0.0) else (xyz + normals * (normal_bias_vox * voxel_size))
    d = dirs[None, :] if dirs.ndim == 1 else dirs
    for s in steps_vox:
        q = origin + d * (s * voxel_size)
        qi = np.floor((q - p_min) / voxel_size).astype(int)
        in_b = (
            (qi[:, 0] >= 0) & (qi[:, 0] < dims[0]) &
            (qi[:, 1] >= 0) & (qi[:, 1] < dims[1]) &
            (qi[:, 2] >= 0) & (qi[:, 2] < dims[2])
        )
        if in_b.any():
            qic = qi[in_b]
            accum[in_b] += occ[qic[:, 0], qic[:, 1], qic[:, 2]]
    return np.exp(-density_scale * accum)


def smooth_scalar_field(
    vals: np.ndarray,
    vis_mask: np.ndarray,
    sub_idx: np.ndarray | None,
    nn_sm: np.ndarray,
    iters: int = 3,
) -> np.ndarray:
    """Spatially smooth a per-splat scalar field over surface neighbors to remove voxel stepping/acne."""
    out = vals.astype(np.float64, copy=True)
    for _ in range(iters):
        v_surf = out[vis_mask]
        v_tree = v_surf[sub_idx] if sub_idx is not None else v_surf
        out = v_tree[nn_sm].mean(axis=1)
    return out


def estimate_normals_and_ao(xyz: np.ndarray, opacity_prob: np.ndarray, k: int = 18, smooth_iters: int = 4):
    """Estimate smooth outward surface normals via batched kNN PCA and blotch-free AO."""
    n_pts = len(xyz)
    vis_mask = opacity_prob > 0.20
    if vis_mask.sum() < max(k, 50):
        vis_mask = np.ones(n_pts, dtype=bool)
    surf_xyz = xyz[vis_mask]

    if len(surf_xyz) > 180000:
        rng = np.random.default_rng(42)
        sub_idx = rng.choice(len(surf_xyz), size=180000, replace=False)
        surf_tree_pts = surf_xyz[sub_idx]
    else:
        sub_idx = None
        surf_tree_pts = surf_xyz

    tree = cKDTree(surf_tree_pts)
    dists, nn = tree.query(xyz, k=k, workers=-1)
    nbrs = surf_tree_pts[nn]
    mean_p = nbrs.mean(axis=1, keepdims=True)
    diff = nbrs - mean_p

    cov = np.einsum("nki,nkj->nij", diff, diff) / float(k)
    _, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]

    # Stable outward reference:
    # Split-limb horizontal centers in lower 48% of height; single cylindrical center above (dz=0).
    z_min, z_max = float(np.percentile(surf_xyz[:, 2], 1)), float(np.percentile(surf_xyz[:, 2], 99))
    h = max(z_max - z_min, 1e-4)
    cx_med = float(np.median(surf_xyz[:, 0]))
    cy_med = float(np.median(surf_xyz[:, 1]))
    z_bins = np.linspace(z_min, z_max, 13)
    outward_ref = np.zeros_like(xyz)
    for b in range(12):
        lo, hi = z_bins[b], z_bins[b + 1]
        in_bin = (xyz[:, 2] >= lo) & (xyz[:, 2] <= hi if b == 11 else xyz[:, 2] < hi)
        if not in_bin.any():
            continue
        s_bin = (surf_xyz[:, 2] >= lo) & (surf_xyz[:, 2] <= hi)
        z_frac = (0.5 * (lo + hi) - z_min) / h
        if z_frac < 0.48:
            for sign_mask, s_side in (
                (in_bin & (xyz[:, 0] >= cx_med), s_bin & (surf_xyz[:, 0] >= cx_med)),
                (in_bin & (xyz[:, 0] < cx_med), s_bin & (surf_xyz[:, 0] < cx_med)),
            ):
                if sign_mask.any():
                    c = np.median(surf_xyz[s_side], axis=0) if s_side.sum() > 20 else np.array([cx_med, cy_med, 0.5 * (lo + hi)])
                    vec = xyz[sign_mask] - c
                    vec[:, 2] = 0.0
                    outward_ref[sign_mask] = vec
        else:
            c = np.median(surf_xyz[s_bin], axis=0) if s_bin.sum() > 20 else np.array([cx_med, cy_med, 0.5 * (lo + hi)])
            vec = xyz[in_bin] - c
            vec[:, 2] = np.clip((z_frac - 0.88) / 0.12, 0.0, 1.0) * 0.06 * h
            outward_ref[in_bin] = vec

    zero_ref = np.linalg.norm(outward_ref, axis=1) < 1e-6
    if zero_ref.any():
        outward_ref[zero_ref] = xyz[zero_ref] - np.array([cx_med, cy_med, 0.5 * (z_min + z_max)])

    outward_unit = normalize(outward_ref)
    flip = np.einsum("ni,ni->n", normals, outward_unit) < 0.0
    normals[flip] *= -1.0
    normals = normalize(normals)

    # Confidence-weighted surface normal fusion
    align = np.clip(np.einsum("ni,ni->n", normals, outward_unit), 0.0, 1.0)
    pca_conf = np.clip((align - 0.25) / 0.50, 0.0, 1.0) * 0.55
    normals = normalize(pca_conf[:, None] * normals + (1.0 - pca_conf[:, None]) * outward_unit)

    k_sm = min(32, len(surf_tree_pts))
    _, nn_sm = tree.query(xyz, k=k_sm, workers=-1)
    for _ in range(smooth_iters):
        normals_surf = normals[vis_mask]
        normals_tree = normals_surf[sub_idx] if sub_idx is not None else normals_surf
        avg_n = normals_tree[nn_sm].mean(axis=1)
        valid = np.linalg.norm(avg_n, axis=1) > 0.15
        normals[valid] = normalize(avg_n[valid])

    # Clean ground contact shadow + heavily smoothed soft concavity AO
    z_rel = np.clip((xyz[:, 2] - z_min) / (0.14 * h), 0.0, 1.0)
    ground_ao = 0.68 + 0.32 * (z_rel ** 0.7)
    recess = np.einsum("ni,ni->n", mean_p[:, 0, :] - xyz, normals)
    med_step = max(float(np.median(dists[:, 1])), 1e-4)
    raw_conc = np.clip(1.0 - 0.18 * np.clip(recess / (3.0 * med_step), 0.0, 1.0), 0.80, 1.0)
    for _ in range(2):
        c_surf = raw_conc[vis_mask]
        c_tree = c_surf[sub_idx] if sub_idx is not None else c_surf
        raw_conc = c_tree[nn_sm].mean(axis=1)
    ao = np.clip(ground_ao * raw_conc, 0.60, 1.0)
    return normals, ao, (z_min, z_max, cx_med, cy_med), (vis_mask, sub_idx, nn_sm)


PRESETS = {
    "sunset": {
        "description": "Warm golden-hour directional sun from front-right-up + clear rose-violet sky fill + warm rim",
        "sky_color": [0.72, 0.60, 0.86],
        "ground_color": [0.58, 0.36, 0.34],
        "ambient_strength": 0.56,
        "key_dir": [-0.62, -0.58, 0.53],
        "key_color": [1.00, 0.78, 0.50],
        "key_strength": 1.15,
        "wrap": 0.52,
        "rim_color": [1.00, 0.82, 0.48],
        "rim_strength": 0.40,
        "rim_power": 3.4,
        "ao_strength": 0.25,
        "exposure": 1.05,
        "anime_lit_tint": [1.08, 0.92, 0.76],
        "anime_shadow_tint": [0.68, 0.50, 0.62],
        "anime_shadow_sat": 1.18,
        "point_lights": [],
    },
    "moonlight": {
        "description": "Clear silver-blue moonlight from upper-left + clean indigo shadows + crisp silver rim",
        "sky_color": [0.42, 0.54, 0.82],
        "ground_color": [0.22, 0.28, 0.46],
        "ambient_strength": 0.58,
        "key_dir": [0.52, -0.42, 0.74],
        "key_color": [0.80, 0.90, 1.00],
        "key_strength": 1.00,
        "wrap": 0.50,
        "rim_color": [0.80, 0.94, 1.00],
        "rim_strength": 0.52,
        "rim_power": 3.2,
        "ao_strength": 0.30,
        "exposure": 1.02,
        "anime_lit_tint": [0.84, 0.92, 1.08],
        "anime_shadow_tint": [0.44, 0.48, 0.72],
        "anime_shadow_sat": 1.15,
        "point_lights": [],
    },
    "torch": {
        "description": "Dramatic warm firelight from front-lower-right + cool cavern shadow fill + warm rim",
        "sky_color": [0.20, 0.24, 0.36],
        "ground_color": [0.28, 0.16, 0.10],
        "ambient_strength": 0.40,
        "key_dir": [-0.45, -0.78, 0.43],
        "key_color": [1.00, 0.62, 0.30],
        "key_strength": 0.55,
        "wrap": 0.45,
        "rim_color": [1.00, 0.64, 0.28],
        "rim_strength": 0.40,
        "rim_power": 3.2,
        "ao_strength": 0.45,
        "exposure": 1.02,
        "anime_lit_tint": [1.14, 0.82, 0.54],
        "anime_shadow_tint": [0.46, 0.36, 0.50],
        "anime_shadow_sat": 1.20,
        "point_lights": [
            {"pos_rel": [-0.30, -0.45, 0.55], "color": [1.00, 0.66, 0.34], "strength": 1.55, "radius": 0.72}
        ],
    },
    "forest": {
        "description": "Fresh sunlit forest canopy light with gentle warm sun and soft emerald ground bounce",
        "sky_color": [0.68, 0.78, 0.70],
        "ground_color": [0.32, 0.46, 0.30],
        "ambient_strength": 0.58,
        "key_dir": [0.32, -0.58, 0.75],
        "key_color": [1.00, 0.96, 0.84],
        "key_strength": 1.05,
        "wrap": 0.48,
        "rim_color": [0.80, 1.00, 0.76],
        "rim_strength": 0.34,
        "rim_power": 3.2,
        "ao_strength": 0.30,
        "exposure": 1.00,
        "anime_lit_tint": [1.04, 1.02, 0.88],
        "anime_shadow_tint": [0.54, 0.66, 0.64],
        "anime_shadow_sat": 1.12,
        "point_lights": [],
    },
    "night_ambient": {
        "description": "Deep night forest ambience designed to pair with world-space point lights (campfire, lantern, gems)",
        "sky_color": [0.14, 0.22, 0.44],
        "ground_color": [0.07, 0.10, 0.20],
        "ambient_strength": 0.46,
        "key_dir": [0.35, -0.30, 0.88],
        "key_color": [0.40, 0.56, 0.88],
        "key_strength": 0.32,
        "wrap": 0.45,
        "rim_color": [0.52, 0.72, 1.00],
        "rim_strength": 0.34,
        "rim_power": 3.4,
        "ao_strength": 0.32,
        "exposure": 1.00,
        "anime_lit_tint": [0.34, 0.44, 0.68],
        "anime_shadow_tint": [0.16, 0.20, 0.38],
        "anime_shadow_sat": 1.15,
        "point_lights": [],
    },
}


def boost_saturation_linear(rgb_lin: np.ndarray, sat_mult: np.ndarray | float) -> np.ndarray:
    """Boost or preserve saturation in linear RGB without clipping hue."""
    lum = (rgb_lin @ np.array([0.2126, 0.7152, 0.0722]))[:, None]
    if np.ndim(sat_mult) == 1:
        sat_mult = sat_mult[:, None]
    return np.maximum(lum + (rgb_lin - lum) * sat_mult, 0.0)


def detect_cyan_gems(xyz: np.ndarray, rgb: np.ndarray, op_prob: np.ndarray):
    """Detect bright cyan/blue glowing gems (e.g. chest crystal & spear crystal) for emissive + point lights."""
    cyan = (op_prob > 0.35) & (rgb[:, 2] > 0.48) & (rgb[:, 1] > 0.35) & (rgb[:, 2] - rgb[:, 0] > 0.22)
    if cyan.sum() < 15:
        return cyan, []
    pts = xyz[cyan]
    c0 = np.median(pts, axis=0)
    d0 = np.linalg.norm(pts - c0, axis=1)
    lights = []
    if d0.max() > 0.18:
        far = pts[np.argmax(d0)]
        g1 = np.linalg.norm(pts - far, axis=1) < d0
        for grp in (~g1, g1):
            if grp.sum() >= 10:
                lights.append(np.median(pts[grp], axis=0))
    else:
        lights.append(c0)
    return cyan, lights


def relight(
    src_ply: Path,
    dst_ply: Path,
    preset_name: str,
    style: str = "realistic",
    auto_emissive_cyan: bool = False,
    emissive_strength: float = 1.6,
    gem_light_strength: float = 0.95,
    delight_strength: float | None = None,
    blend_original: float = 0.0,
    world_point_lights: list[dict] | None = None,
    face_protect: float = 1.0,
    ambient_scale: float = 1.0,
):
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'. Choose from: {list(PRESETS)}")
    if style not in ("realistic", "anime"):
        raise ValueError(f"Unknown style '{style}'. Choose 'realistic' or 'anime'.")
    cfg = PRESETS[preset_name]
    fp = float(np.clip(face_protect, 0.0, 1.0))
    amb_sc = max(float(ambient_scale), 0.0)
    if delight_strength is None:
        delight_strength = 0.12 if style == "anime" else 0.25

    data, _ = read_ply(src_ply)
    xyz = xyz_of(data)
    op_prob = sigmoid(data["opacity"])
    srgb = np.clip(np.stack([0.5 + SH_C0 * data[f"f_dc_{i}"] for i in range(3)], axis=1), 0.0, 1.0)
    albedo = srgb_to_linear(srgb)

    normals, ao, (z_min, z_max, cx, cy), (vis_mask, sub_idx, nn_sm) = estimate_normals_and_ao(xyz, op_prob)
    h = max(z_max - z_min, 1e-4)

    # Build 3D voxel occupancy grid for soft self-shadowing & exterior-only rim visibility
    occ, p_min, voxel_size, dims = build_occupancy_grid(xyz, op_prob, grid_res=88)
    key_dir = normalize(np.array(cfg["key_dir"], dtype=np.float64))

    # Raymarch toward key light with normal bias + spatial smoothing to eliminate shadow acne
    shadow_vis = march_voxel_visibility(
        xyz,
        key_dir,
        occ,
        p_min,
        voxel_size,
        dims,
        steps_vox=(3.0, 5.5, 8.5, 12.0, 16.5, 22.0, 28.0),
        density_scale=0.48 if style == "anime" else 0.35,
        normals=normals,
        normal_bias_vox=2.2,
    )
    shadow_vis = smooth_scalar_field(shadow_vis, vis_mask, sub_idx, nn_sm, iters=3)

    # Raymarch outward along surface normal with normal bias + smoothing to cleanly separate cavities from exterior
    exterior_vis = march_voxel_visibility(
        xyz,
        normals,
        occ,
        p_min,
        voxel_size,
        dims,
        steps_vox=(3.0, 6.0, 10.0, 15.0, 20.0),
        density_scale=0.80,
        normals=normals,
        normal_bias_vox=2.0,
    )
    exterior_vis = smooth_scalar_field(exterior_vis, vis_mask, sub_idx, nn_sm, iters=3)

    # Mildly compress extreme baked highlights/shadows
    if delight_strength > 0.0:
        lum = albedo @ np.array([0.2126, 0.7152, 0.0722])
        target_lum = np.power(np.maximum(lum, 1e-4), 1.0 - 0.35 * delight_strength)
        scale = np.clip(target_lum / np.maximum(lum, 1e-4), 0.65, 1.45)
        albedo = np.clip(albedo * scale[:, None], 0.0, 1.0)

    view_dir = normalize(np.array([0.0, -1.0, 0.12], dtype=np.float64))
    ao_factor = 1.0 - cfg["ao_strength"] * (1.0 - ao)

    # Rim light strictly restricted to exterior silhouette (never inside hood/cape cavities!)
    ndotv = np.clip(np.einsum("ni,i->n", normals, view_dir), 0.0, 1.0)
    ndotl_raw = np.einsum("ni,i->n", normals, key_dir)
    rim_mask = ((1.0 - ndotv) ** float(cfg["rim_power"])) * (exterior_vis ** 1.6) * (0.20 + 0.80 * shadow_vis)
    rim_hemi = 0.35 + 0.65 * np.clip(ndotl_raw * 0.5 + 0.5, 0.0, 1.0)

    # Precompute anime clean ellipsoidal face normals so point lights shade anime faces smoothly (no noisy PCA cheek flips!)
    z_frac = (xyz[:, 2] - z_min) / h
    front_head = (
        smoothstep(0.64, 0.74, z_frac)
        * (1.0 - smoothstep(cy - 0.03 * h, cy + 0.02 * h, xyz[:, 1]))
        * (1.0 - smoothstep(0.09 * h, 0.18 * h, np.abs(xyz[:, 0] - cx)))
    )
    face_zone = np.maximum(
        smoothstep(0.62, 0.74, z_frac) * smoothstep(0.15, 0.65, ndotv) * (exterior_vis > 0.10),
        front_head * smoothstep(-0.35, 0.15, ndotv),
    )
    eye_zone = (
        smoothstep(0.74, 0.78, z_frac)
        * (1.0 - smoothstep(0.85, 0.90, z_frac))
        * front_head
    )
    n_shade = normals.copy()
    if style == "anime":
        cz_head = z_min + 0.80 * h
        # Smooth analytical anime head normal: fp=1.0 -> flatter even anime face, fp=0.5 -> gentle 3D lantern falloff, fp=0.0 -> full spherical shading
        n_sphere = normalize(np.column_stack([
            (xyz[:, 0] - cx) * (1.35 - 1.15 * fp),
            np.minimum(xyz[:, 1] - cy, -0.025 * h),
            (xyz[:, 2] - cz_head) * (0.55 - 0.35 * fp),
        ]))
        n_shade = normalize((1.0 - face_zone[:, None]) * normals + face_zone[:, None] * n_sphere)

    # Optional point lights & cyan gem glow (computed for both styles)
    extra_irr = np.zeros_like(albedo)
    pl_wrap = (0.35 + 0.35 * fp) if style == "anime" else 0.35
    for pl in cfg.get("point_lights", []):
        pr = pl["pos_rel"]
        lpos = np.array([cx + pr[0] * h, cy + pr[1] * h, z_min + pr[2] * h], dtype=np.float64)
        vec = lpos[None, :] - xyz
        dist = np.linalg.norm(vec, axis=1)
        ldir = vec / np.maximum(dist[:, None], 1e-6)
        atten = 1.0 / (1.0 + (dist / (pl["radius"] * h)) ** 2)
        pdiff = np.clip((np.einsum("ni,ni->n", n_shade, ldir) + pl_wrap) / (1.0 + pl_wrap), 0.0, 1.0)
        extra_irr += (atten * pdiff)[:, None] * (np.array(pl["color"], dtype=np.float64) * pl["strength"])

    # Optional explicit world-space point lights (e.g. campfire, street lamp, crystal from gs-stage)
    for wpl in (world_point_lights or []):
        lpos = np.array(wpl["pos"], dtype=np.float64)
        vec = lpos[None, :] - xyz
        dist = np.linalg.norm(vec, axis=1)
        ldir = vec / np.maximum(dist[:, None], 1e-6)
        rad = max(float(wpl.get("radius", 1.5)), 1e-4)
        atten = 1.0 / (1.0 + (dist / rad) ** 2)
        pdiff = np.clip((np.einsum("ni,ni->n", n_shade, ldir) + pl_wrap) / (1.0 + pl_wrap), 0.0, 1.0)
        # Soft voxel shadow toward the world point light so characters cast real firelight shadows!
        w_vis = march_voxel_visibility(
            xyz,
            ldir,
            occ,
            p_min,
            voxel_size,
            dims,
            steps_vox=(3.0, 6.0, 10.0, 15.0, 21.0),
            density_scale=0.45,
            normals=normals,
            normal_bias_vox=2.0,
        )
        w_vis = smooth_scalar_field(w_vis, vis_mask, sub_idx, nn_sm, iters=2)
        if style == "anime":
            # Prevent blocky voxel cast-shadow smudges across anime cheeks/eyes; let smooth normal `pdiff` drive face shading!
            w_vis = np.maximum(w_vis, np.maximum((0.62 + 0.28 * fp) * face_zone, 0.82 * eye_zone))
            pdiff = np.maximum(pdiff, 0.42 * eye_zone)
        extra_irr += (atten * pdiff * (0.25 + 0.75 * w_vis))[:, None] * (
            np.array(wpl["color"], dtype=np.float64) * float(wpl.get("strength", 2.0))
        )

    emissive_mask = np.zeros(len(xyz), dtype=bool)
    gem_centers = []
    if auto_emissive_cyan:
        emissive_mask, gem_centers = detect_cyan_gems(xyz, srgb, op_prob)
        for gc in gem_centers:
            vec = gc[None, :] - xyz
            dist = np.linalg.norm(vec, axis=1)
            ldir = vec / np.maximum(dist[:, None], 1e-6)
            atten = 1.0 / (1.0 + (dist / (0.14 * h)) ** 2)
            pdiff = np.clip((np.einsum("ni,ni->n", normals, ldir) + 0.5) / 1.5, 0.0, 1.0)
            extra_irr += (atten * pdiff)[:, None] * (np.array([0.15, 0.78, 1.00]) * gem_light_strength)

    if style == "anime":
        # Anime-style shading using softened face normals `n_shade`
        n_anime = n_shade

        ndotl_a = np.einsum("ni,i->n", n_anime, key_dir)
        # Clean stylized cel-soft ramp driven by BOTH softened normal AND smooth 3D voxel self-shadow
        n_term = smoothstep(-0.34, 0.42, ndotl_a)
        s_term = smoothstep(0.20, 0.85, shadow_vis)
        # Protect anime face from harsh patchy cast-shadow spots (scaled by face_protect; keep eyes clean)
        s_term = np.maximum(s_term, np.maximum((0.62 * fp) * face_zone, 0.72 * eye_zone))
        lit_factor = np.clip(n_term * (0.32 + 0.68 * s_term), 0.0, 1.0)
        # Slight upward hemisphere boost so top of hood/shoulders catch sky light cleanly
        lit_factor = np.clip(lit_factor + 0.12 * np.clip(n_anime[:, 2], 0.0, 1.0) * exterior_vis, 0.0, 1.0)

        # Clean shadow color with gentle saturation lift + anime skin SSS warmth protection
        lit_tint = np.array(cfg["anime_lit_tint"], dtype=np.float64) * amb_sc
        shd_tint = np.array(cfg["anime_shadow_tint"], dtype=np.float64) * amb_sc
        sat_boost = 1.0 + (float(cfg["anime_shadow_sat"]) - 1.0) * (1.0 - lit_factor)
        albedo_styled = boost_saturation_linear(albedo, sat_boost)

        # Soft continuous skin/warm-pastel mask (prevents cool moonlight/green forest from making anime skin look sallow/gray)
        skin_mask = (
            smoothstep(0.55, 0.82, srgb[:, 0])
            * smoothstep(0.45, 0.72, srgb[:, 1])
            * smoothstep(0.01, 0.08, srgb[:, 0] - srgb[:, 2])
            * smoothstep(0.32, 0.12, srgb[:, 0] - srgb[:, 1])
        )
        skin_warm_ref = np.array([1.00, 0.86, 0.80], dtype=np.float64)
        # Blend shadow & lit tint slightly toward warm healthy complexion on skin
        base_tint = shd_tint[None, :] * (1.0 - lit_factor[:, None]) + lit_tint[None, :] * lit_factor[:, None]
        raw_lum = base_tint @ np.array([0.2126, 0.7152, 0.0722])
        # Scale skin luminance floor with both face_protect and scene ambient level so dark night faces don't float flat!
        amb_cap = min(1.0, float(np.max(lit_tint)) / 0.35) if fp < 0.999 else 1.0
        skin_lum_floor = 0.35 * (fp ** 2) * amb_cap
        tint_lum = np.clip(raw_lum, skin_lum_floor, 1.15)[:, None]
        healthy_tint = tint_lum * skin_warm_ref[None, :]
        skin_protect = (0.34 * fp * skin_mask * (0.45 + 0.55 * face_zone))[:, None]
        tint = (1.0 - skin_protect) * base_tint + skin_protect * healthy_tint

        # Subtle depth darkening inside true cavities (exterior_vis low -> hood/cape interior stays rich & deep, never hazy)
        cavity_depth = 0.80 + 0.20 * np.maximum(exterior_vis, np.maximum((0.65 * fp) * face_zone, 0.78 * eye_zone))
        irr = tint * (0.88 + 0.12 * ao_factor)[:, None] * cavity_depth[:, None] + 0.45 * extra_irr

        rim_add = (rim_mask * rim_hemi)[:, None] * (np.array(cfg["rim_color"], dtype=np.float64) * (cfg["rim_strength"] * 0.85))
        lit_lin = albedo_styled * irr + rim_add * (0.18 + 0.82 * albedo_styled)
        if emissive_mask.any():
            lit_lin[emissive_mask] = np.maximum(
                lit_lin[emissive_mask],
                albedo[emissive_mask] * emissive_strength + np.array([0.05, 0.35, 0.55]),
            )
        # Preserve anime vividness with gentle highlight compression (avoid dark ACES shoulder muddiness)
        lit_lin *= float(cfg["exposure"]) * 0.96
        out_srgb = linear_to_srgb(aces_tonemap(lit_lin, chroma_preserve=0.88))
    else:
        # Realistic / fantasy PBR-inspired shading
        sky = np.array(cfg["sky_color"], dtype=np.float64)
        ground = np.array(cfg["ground_color"], dtype=np.float64)
        hemi_t = 0.5 + 0.5 * normals[:, 2]
        ambient = (hemi_t[:, None] * sky + (1.0 - hemi_t[:, None]) * ground) * cfg["ambient_strength"]
        irr = ambient * ao_factor[:, None]

        wrap = float(cfg["wrap"])
        diff = np.clip((ndotl_raw + wrap) / (1.0 + wrap), 0.0, 1.0) ** 1.15
        # Soft voxel self-shadow modulates directional key light
        key_vis = 0.35 + 0.65 * shadow_vis
        irr += (diff * key_vis)[:, None] * (np.array(cfg["key_color"], dtype=np.float64) * cfg["key_strength"]) * (0.35 + 0.65 * ao_factor)[:, None]
        irr += extra_irr

        rim_add = (rim_mask * rim_hemi)[:, None] * (np.array(cfg["rim_color"], dtype=np.float64) * cfg["rim_strength"])
        lit_lin = albedo * irr + rim_add * (0.25 + 0.75 * albedo)
        if emissive_mask.any():
            lit_lin[emissive_mask] = np.maximum(
                lit_lin[emissive_mask],
                albedo[emissive_mask] * emissive_strength + np.array([0.05, 0.35, 0.55]),
            )
        lit_lin *= float(cfg["exposure"])
        out_srgb = linear_to_srgb(aces_tonemap(lit_lin, chroma_preserve=0.65))

    if blend_original > 0.0:
        out_srgb = (1.0 - blend_original) * out_srgb + blend_original * srgb

    out_data = data.copy()
    for i in range(3):
        out_data[f"f_dc_{i}"] = ((out_srgb[:, i] - 0.5) / SH_C0).astype(np.float32)

    dst_ply.parent.mkdir(parents=True, exist_ok=True)
    write_ply(dst_ply, out_data)

    report = {
        "source_ply": str(src_ply),
        "output_ply": str(dst_ply),
        "preset": preset_name,
        "style": style,
        "splats": int(len(out_data)),
        "geometry_unchanged": True,
        "auto_emissive_cyan": auto_emissive_cyan,
        "emissive_splats": int(emissive_mask.sum()),
        "gem_light_centers": [c.tolist() for c in gem_centers],
        "mean_shadow_vis": round(float(shadow_vis[op_prob > 0.25].mean()), 4),
        "mean_exterior_vis": round(float(exterior_vis[op_prob > 0.25].mean()), 4),
        "mean_srgb_before": np.round(srgb[op_prob > 0.25].mean(axis=0), 4).tolist(),
        "mean_srgb_after": np.round(out_srgb[op_prob > 0.25].mean(axis=0), 4).tolist(),
    }
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="Relight a 3DGS .ply with physical/anime lighting presets & self-shadow.")
    parser.add_argument("--ply", type=Path, required=True, help="Input 3DGS .ply file.")
    parser.add_argument("--out", type=Path, required=True, help="Output relit .ply file.")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="sunset", help="Lighting preset.")
    parser.add_argument("--style", choices=["realistic", "anime"], default="realistic", help="Shading style: 'realistic' (fantasy/PBR) or 'anime' (cel-soft clean shadow).")
    parser.add_argument("--auto-emissive-cyan", action="store_true", help="Auto-detect cyan/blue gems for emissive + local point light glow.")
    parser.add_argument("--delight", type=float, default=None, help="Soft delighting strength (default 0.25 realistic / 0.12 anime).")
    parser.add_argument("--blend-original", type=float, default=0.0, help="Blend fraction with original sRGB (0.0-1.0).")
    parser.add_argument("--face-protect", type=float, default=1.0, help="Anime face protection strength 0.0-1.0 (default 1.0; try 0.4-0.6 for night lantern shading).")
    parser.add_argument("--ambient-scale", type=float, default=1.0, help="Multiplier on preset ambient tint (e.g. 0.08 for dark night lantern scenes).")
    args = parser.parse_args()

    relight(
        args.ply,
        args.out,
        args.preset,
        style=args.style,
        auto_emissive_cyan=args.auto_emissive_cyan,
        delight_strength=args.delight,
        blend_original=args.blend_original,
        face_protect=args.face_protect,
        ambient_scale=args.ambient_scale,
    )


if __name__ == "__main__":
    main()
