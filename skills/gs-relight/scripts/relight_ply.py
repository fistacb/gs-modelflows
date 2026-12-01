"""Physics-inspired 3DGS Relighting Engine (Linear RGB + PCA Normals + Hemispheric/Key/Rim/Point Lights + AO).

Supports both stylized anime characters and detailed fantasy characters without retraining.
Geometry (xyz, scale, rot, opacity) is preserved 100% identically; only SH0 `f_dc_0..2` is updated.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

# Allow importing ply_io / splat_ops from sibling gs-modeling or shared directory
_HERE = Path(__file__).resolve().parent
for _cand in (
    _HERE,
    _HERE.parent.parent / "gs-modeling" / "scripts",
    _HERE.parent.parent.parent / "shared",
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


def aces_tonemap(x: np.ndarray) -> np.ndarray:
    """Luminance-based ACES Filmic tone map that preserves hue & saturation (prevents sooty/gray shadows on anime colors)."""
    x = np.maximum(x, 0.0)
    lum = np.maximum(x @ np.array([0.2126, 0.7152, 0.0722]), 1e-6)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    lum_out = np.clip((lum * (a * lum + b)) / (lum * (c * lum + d) + e), 0.0, 1.0)
    # Blend 75% luminance-preserving (vivid, clean shadows) + 25% per-channel ACES (natural bright highlight rolloff)
    per_ch = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    lum_pres = np.clip(x * (lum_out / lum)[:, None], 0.0, 1.0)
    return np.clip(0.75 * lum_pres + 0.25 * per_ch, 0.0, 1.0)


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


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
    # Use a split-limb slice center (separate left/right centers in lower 48% of height so inner thighs orient outward,
    # single torso/head center above so thin cloths, skirts, and anime faces never flip sign).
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
            # Lower half: separate left/right horizontal centers for bifurcated legs (cylindrical outward, dz=0)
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
            # Cylindrical outward (dz=0) prevents vertical sawtooth normal bands at slice boundaries;
            # gently add upward +Z only near the crown of the head (z_frac > 0.88).
            vec[:, 2] = np.clip((z_frac - 0.88) / 0.12, 0.0, 1.0) * 0.06 * h
            outward_ref[in_bin] = vec

    # Ensure points outside z_bins also get valid outward vector
    zero_ref = np.linalg.norm(outward_ref, axis=1) < 1e-6
    if zero_ref.any():
        outward_ref[zero_ref] = xyz[zero_ref] - np.array([cx_med, cy_med, 0.5 * (z_min + z_max)])

    outward_unit = normalize(outward_ref)
    flip = np.einsum("ni,ni->n", normals, outward_unit) < 0.0
    normals[flip] *= -1.0
    normals = normalize(normals)

    # Confidence-weighted surface normal fusion:
    # Where dense interior splats pull PCA normals sideways/inward (dot < 0.35), smoothly fall back
    # to the clean outward ellipsoid normal so anime faces and thin cloths never develop bruise-like dark patches.
    align = np.clip(np.einsum("ni,ni->n", normals, outward_unit), 0.0, 1.0)
    pca_conf = np.clip((align - 0.25) / 0.50, 0.0, 1.0) * (1.0 - 0.45)  # max 55% PCA + 45% smooth outward shell
    normals = normalize(pca_conf[:, None] * normals + (1.0 - pca_conf[:, None]) * outward_unit)

    # Smooth normals over k=32 neighbors so thin cloths and anime faces shade cleanly without blotches
    k_sm = min(32, len(surf_tree_pts))
    _, nn_sm = tree.query(xyz, k=k_sm, workers=-1)
    for _ in range(smooth_iters):
        normals_surf = normals[vis_mask]
        normals_tree = normals_surf[sub_idx] if sub_idx is not None else normals_surf
        avg_n = normals_tree[nn_sm].mean(axis=1)
        valid = np.linalg.norm(avg_n, axis=1) > 0.15
        normals[valid] = normalize(avg_n[valid])

    # Clean, blotch-free Ambient Occlusion:
    # Ground contact shadow near Z_min + heavily smoothed soft concavity AO
    z_rel = np.clip((xyz[:, 2] - z_min) / (0.14 * h), 0.0, 1.0)
    ground_ao = 0.68 + 0.32 * (z_rel ** 0.7)
    # Soft concavity smoothed over k=32 so sparse single-layer splats never create dark speckles
    recess = np.einsum("ni,ni->n", mean_p[:, 0, :] - xyz, normals)
    med_step = max(float(np.median(dists[:, 1])), 1e-4)
    raw_conc = np.clip(1.0 - 0.18 * np.clip(recess / (3.0 * med_step), 0.0, 1.0), 0.80, 1.0)
    for _ in range(2):
        c_surf = raw_conc[vis_mask]
        c_tree = c_surf[sub_idx] if sub_idx is not None else c_surf
        raw_conc = c_tree[nn_sm].mean(axis=1)
    ao = np.clip(ground_ao * raw_conc, 0.60, 1.0)
    return normals, ao


PRESETS = {
    "sunset": {
        "description": "Warm golden-hour directional sun from front-right-up + clear violet-rose sky fill + warm rim",
        "sky_color": [0.72, 0.62, 0.86],
        "ground_color": [0.58, 0.36, 0.32],
        "ambient_strength": 0.56,
        "key_dir": [-0.62, -0.58, 0.53],
        "key_color": [1.00, 0.78, 0.50],
        "key_strength": 1.15,
        "wrap": 0.52,
        "rim_color": [1.00, 0.82, 0.48],
        "rim_strength": 0.38,
        "rim_power": 3.0,
        "ao_strength": 0.25,
        "exposure": 1.05,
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
        "rim_strength": 0.50,
        "rim_power": 2.8,
        "ao_strength": 0.30,
        "exposure": 1.02,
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
        "rim_strength": 0.38,
        "rim_power": 3.0,
        "ao_strength": 0.50,
        "exposure": 1.02,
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
        "rim_strength": 0.32,
        "rim_power": 3.0,
        "ao_strength": 0.35,
        "exposure": 1.00,
        "point_lights": [],
    },
}


def detect_cyan_gems(xyz: np.ndarray, rgb: np.ndarray, op_prob: np.ndarray):
    """Detect bright cyan/blue glowing gems (e.g. chest crystal & spear crystal) for emissive + point lights."""
    cyan = (op_prob > 0.35) & (rgb[:, 2] > 0.48) & (rgb[:, 1] > 0.35) & (rgb[:, 2] - rgb[:, 0] > 0.22)
    if cyan.sum() < 15:
        return cyan, []
    pts = xyz[cyan]
    # Cluster into up to 2 gem centers (simple farthest-point split if spread > 0.18)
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
    auto_emissive_cyan: bool = False,
    emissive_strength: float = 1.6,
    gem_light_strength: float = 0.95,
    delight_strength: float = 0.25,
    blend_original: float = 0.0,
):
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'. Choose from: {list(PRESETS)}")
    cfg = PRESETS[preset_name]

    data, _ = read_ply(src_ply)
    xyz = xyz_of(data)
    op_prob = sigmoid(data["opacity"])
    srgb = np.clip(np.stack([0.5 + SH_C0 * data[f"f_dc_{i}"] for i in range(3)], axis=1), 0.0, 1.0)
    albedo = srgb_to_linear(srgb)

    normals, ao = estimate_normals_and_ao(xyz, op_prob)

    # Mildly compress extreme baked highlights/shadows so new lighting reads cleanly without blowing out
    if delight_strength > 0.0:
        lum = albedo @ np.array([0.2126, 0.7152, 0.0722])
        target_lum = np.power(np.maximum(lum, 1e-4), 1.0 - 0.35 * delight_strength)
        scale = np.clip(target_lum / np.maximum(lum, 1e-4), 0.65, 1.45)
        albedo = np.clip(albedo * scale[:, None], 0.0, 1.0)

    # 1. Hemisphere ambient (sky + ground bounce) modulated by AO
    sky = np.array(cfg["sky_color"], dtype=np.float64)
    ground = np.array(cfg["ground_color"], dtype=np.float64)
    hemi_t = 0.5 + 0.5 * normals[:, 2]
    ambient = (hemi_t[:, None] * sky + (1.0 - hemi_t[:, None]) * ground) * cfg["ambient_strength"]
    ao_factor = 1.0 - cfg["ao_strength"] * (1.0 - ao)
    irr = ambient * ao_factor[:, None]

    # 2. Directional key light (wrap Lambert for flattering character shading)
    key_dir = normalize(np.array(cfg["key_dir"], dtype=np.float64))
    ndotl = np.einsum("ni,i->n", normals, key_dir)
    wrap = float(cfg["wrap"])
    diff = np.clip((ndotl + wrap) / (1.0 + wrap), 0.0, 1.0)
    # Soften back-facing shadows smoothly
    diff = diff ** 1.15
    irr += diff[:, None] * (np.array(cfg["key_color"], dtype=np.float64) * cfg["key_strength"]) * (0.35 + 0.65 * ao_factor)[:, None]

    # 3. Rim light (view-space approximation from front camera -Y)
    view_dir = np.array([0.0, -1.0, 0.12], dtype=np.float64)
    view_dir = normalize(view_dir)
    ndotv = np.clip(np.einsum("ni,i->n", normals, view_dir), 0.0, 1.0)
    rim_mask = (1.0 - ndotv) ** float(cfg["rim_power"])
    # Weight rim slightly toward key light hemisphere
    rim_hemi = 0.45 + 0.55 * np.clip(ndotl * 0.5 + 0.5, 0.0, 1.0)
    rim_add = (rim_mask * rim_hemi)[:, None] * (np.array(cfg["rim_color"], dtype=np.float64) * cfg["rim_strength"])

    # 4. Preset point lights (relative to character bounding box center/height)
    z_min, z_max = float(np.percentile(xyz[:, 2], 0.5)), float(np.percentile(xyz[:, 2], 99.5))
    h = max(z_max - z_min, 1e-4)
    cx, cy = float(np.median(xyz[:, 0])), float(np.median(xyz[:, 1]))
    for pl in cfg.get("point_lights", []):
        pr = pl["pos_rel"]
        lpos = np.array([cx + pr[0] * h, cy + pr[1] * h, z_min + pr[2] * h], dtype=np.float64)
        vec = lpos[None, :] - xyz
        dist = np.linalg.norm(vec, axis=1)
        ldir = vec / np.maximum(dist[:, None], 1e-6)
        atten = 1.0 / (1.0 + (dist / (pl["radius"] * h)) ** 2)
        pdiff = np.clip((np.einsum("ni,ni->n", normals, ldir) + 0.35) / 1.35, 0.0, 1.0)
        irr += (atten * pdiff)[:, None] * (np.array(pl["color"], dtype=np.float64) * pl["strength"])

    # 5. Optional automatic cyan/blue gem emissive & local point glow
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
            irr += (atten * pdiff)[:, None] * (np.array([0.15, 0.78, 1.00]) * gem_light_strength)

    # Combine linear radiance + rim + emissive -> ACES Filmic tone mapping -> sRGB
    lit_lin = albedo * irr + rim_add * (0.25 + 0.75 * albedo)
    if emissive_mask.any():
        lit_lin[emissive_mask] = np.maximum(lit_lin[emissive_mask], albedo[emissive_mask] * emissive_strength + np.array([0.05, 0.35, 0.55]))

    lit_lin *= float(cfg["exposure"])
    out_srgb = linear_to_srgb(aces_tonemap(lit_lin))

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
        "splats": int(len(out_data)),
        "geometry_unchanged": True,
        "auto_emissive_cyan": auto_emissive_cyan,
        "emissive_splats": int(emissive_mask.sum()),
        "gem_light_centers": [c.tolist() for c in gem_centers],
        "mean_srgb_before": np.round(srgb[op_prob > 0.25].mean(axis=0), 4).tolist(),
        "mean_srgb_after": np.round(out_srgb[op_prob > 0.25].mean(axis=0), 4).tolist(),
    }
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="Relight a 3DGS .ply with physical lighting presets & point lights.")
    parser.add_argument("--ply", type=Path, required=True, help="Input 3DGS .ply file.")
    parser.add_argument("--out", type=Path, required=True, help="Output relit .ply file.")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="sunset", help="Lighting preset.")
    parser.add_argument("--auto-emissive-cyan", action="store_true", help="Auto-detect cyan/blue gems for emissive + local point light glow.")
    parser.add_argument("--delight", type=float, default=0.25, help="Soft delighting strength (0.0-0.6, default 0.25).")
    parser.add_argument("--blend-original", type=float, default=0.0, help="Blend fraction with original sRGB (0.0-1.0).")
    args = parser.parse_args()

    relight(
        args.ply,
        args.out,
        args.preset,
        auto_emissive_cyan=args.auto_emissive_cyan,
        delight_strength=args.delight,
        blend_original=args.blend_original,
    )


if __name__ == "__main__":
    main()
