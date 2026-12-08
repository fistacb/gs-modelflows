"""Recolour head splats whose colour is not in the design's hair palette.

Strictly colour-only: only f_dc_0..2 change. x/y/z, rot, scale and opacity are
never touched, and no splat is added or removed.

Why: generated models (Idol / TripoSplat) can carry near-white splats on the
back and sides of the head that the front design never shows. The front view
is supervised by the design image later (optimize_head_3dgs.py), but the back
is supervised only by renders of this model, so the dots survive. This step
cleans the reference before optimization.

Method (no hand-tuned thresholds):
  1. Design camera: the same silhouette fit as optimize_head_3dgs.py stage A.
     Head region = above the cut landmark minus the arms (same rule).
  2. Palette: opaque design pixels from the top of the figure down to the eye
     landmark row (hair + forehead), in CIE Lab.
  3. Outlier test: Lab distance from each head splat colour to its nearest
     palette colour. The cut between "in palette" and "outlier" is Otsu's
     threshold on the opacity-weighted histogram of those distances.
  4. Front visibility v in [0, 1] per splat: its blending weight in the front
     render divided by the weight it would have unoccluded (opacity times the
     integral of its projected 2D gaussian, gsplat's 0.3 px dilation included).
     The design supervises what the front sees, so outliers keep (v) of their
     colour and take (1 - v) of the replacement.
  5. Replacement colour: mean of the 3 nearest in-palette head splats in 3D
     (the 3-NN neighbourhood of standard 3DGS initialization).

Run with the gsplat venv python:
  python clean_head_palette.py --ply 02_gen/chosen.ply \
      --design 01_input/front_rgba.png --landmarks 01_input/landmarks.json \
      --config character_config.json --out-ply 02_gen/chosen_clean.ply \
      --out-json qa/chosen_clean.json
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
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optimize_head_3dgs as H  # noqa: E402
from face_metrics import rgb_to_lab  # noqa: E402
from ply_io import read_ply, write_ply  # noqa: E402

from gsplat import rasterization  # noqa: E402

C0 = 0.28209479177387814
EPS2D = 0.3  # gsplat rasterization default (classic mode) 2D dilation, px^2


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], 1).reshape(-1, 3, 3)


def otsu(x: np.ndarray, w: np.ndarray, bins: int = 256) -> float:
    hist, edges = np.histogram(x, bins=bins, weights=w)
    p = hist / hist.sum()
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    m0 = np.cumsum(p * mids)
    sb = (m0[-1] * w0 - m0) ** 2 / np.maximum(w0 * (1 - w0), 1e-12)
    return float(mids[np.argmax(sb)])


def front_visibility(data, idx, center, f, cx, cy, W, Hh, device) -> np.ndarray:
    """Blending weight in the front render / unoccluded weight, per splat in idx
    (every splat of the model is rendered, so occluders outside idx count)."""
    n = len(data)
    sp = H.Splats.from_ply(data, np.arange(n), device)
    vm = torch.tensor(H.viewmat(0.0, center), dtype=torch.float32, device=device)
    K = torch.tensor(H.K_mat(f, cx, cy), dtype=torch.float32, device=device)
    ones = torch.ones(n, 3, device=device, requires_grad=True)
    img, _, _ = rasterization(
        means=sp.means, quats=sp.quats, scales=torch.exp(sp.log_scales),
        opacities=torch.sigmoid(sp.logit_opac), colors=ones,
        viewmats=vm[None], Ks=K[None], width=W, height=Hh, sh_degree=None,
        near_plane=H.NEAR, far_plane=H.FAR, backgrounds=torch.zeros(1, 3, device=device),
        camera_model="ortho", packed=False, rasterize_mode="classic")
    img[..., 0].sum().backward()
    w_seen = ones.grad[:, 0].detach().cpu().numpy()[idx].astype(np.float64)

    # unoccluded weight: opacity * integral of the projected 2D gaussian (px)
    Rc = H.viewmat(0.0, center)[:3, :3]
    q = np.stack([data[k][idx] for k in ("rot_0", "rot_1", "rot_2", "rot_3")], 1).astype(np.float64)
    s = np.exp(np.stack([data[k][idx] for k in ("scale_0", "scale_1", "scale_2")], 1).astype(np.float64))
    Rm = quat_to_mat(q)
    cov = Rm @ (s[:, :, None] ** 2 * np.transpose(Rm, (0, 2, 1)))
    cov_c = Rc @ cov @ Rc.T
    c2 = f * f * cov_c[:, :2, :2] + EPS2D * np.eye(2)
    op = 1 / (1 + np.exp(-data["opacity"][idx].astype(np.float64)))
    w_free = op * 2 * math.pi * np.sqrt(np.linalg.det(c2))
    return np.clip(w_seen / np.maximum(w_free, 1e-12), 0, 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--design", required=True, help="RGBA design image the landmarks were measured on")
    ap.add_argument("--landmarks", required=True)
    ap.add_argument("--config", default=None, help="character_config.json")
    ap.add_argument("--palette-landmark", default="eye_r",
                    help="palette rows run from the figure top down to this landmark's row")
    ap.add_argument("--out-ply", required=True)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    device = "cuda"
    log = lambda m: print(m, flush=True)
    s, cfg = H.load_settings(args.config)
    lm = json.loads(Path(args.landmarks).read_text(encoding="utf-8"))
    prop = cfg.get("proportions", {}) if cfg else {}
    rgba = np.asarray(Image.open(args.design).convert("RGBA"), dtype=np.float32) / 255.0
    design_alpha = rgba[..., 3]
    Hh, W = design_alpha.shape
    if [W, Hh] != list(lm["image_size"]):
        raise SystemExit(f"design image is {W}x{Hh} but landmarks.json was measured on {lm['image_size']}")

    data, _ = read_ply(args.ply)
    xyz = np.stack([data["x"], data["y"], data["z"]], 1).astype(np.float64)
    center = xyz.mean(0)
    sp_all = H.Splats.from_ply(data, np.arange(len(data)), device)
    f, cx, cy, cam_rep = H.fit_design_camera(sp_all, center, design_alpha, s, device, log)

    # head region: same rule as optimize_head_3dgs.py
    px_to_world_x = lambda u: center[0] + (u - cx) / f
    px_to_world_z = lambda v: center[2] + (cy - v) / f
    t_to_v = lambda t: lm["bbox"][3] - t * lm["height_px"]
    nx_to_u = lambda x: lm["centre_x_px"] + x * lm["height_px"]
    z_cut = px_to_world_z(float(lm["marks"][s["region"]["cut_landmark"]]["y_px"]))
    x_mid = px_to_world_x(lm["centre_x_px"])
    head = xyz[:, 2] >= z_cut
    if "arm_cut_abs_x" in prop and "arm_z_range" in prop:
        arm_dx = px_to_world_x(nx_to_u(prop["arm_cut_abs_x"])) - x_mid
        arm_ztop = px_to_world_z(t_to_v(prop["arm_z_range"][1]))
        head &= ~((np.abs(xyz[:, 0] - x_mid) > arm_dx) & (xyz[:, 2] <= arm_ztop))
    hidx = np.nonzero(head)[0]

    # palette: opaque design pixels, figure top .. palette landmark row
    v_end = int(round(float(lm["marks"][args.palette_landmark]["y_px"])))
    band = design_alpha > s["alignment"]["alpha_threshold"]
    band[v_end:] = False
    pal = rgb_to_lab(rgba[..., :3][band].astype(np.float64))

    fdc = np.stack([data["f_dc_0"], data["f_dc_1"], data["f_dc_2"]], 1).astype(np.float64)
    rgb = np.clip(0.5 + C0 * fdc, 0, 1)
    op = 1 / (1 + np.exp(-data["opacity"].astype(np.float64)))
    dist, _ = cKDTree(pal).query(rgb_to_lab(rgb[hidx]))
    thr = otsu(dist, op[hidx])
    out = dist > thr
    inl = hidx[~out]
    oidx = hidx[out]

    vis = front_visibility(data, oidx, center, f, cx, cy, W, Hh, device)
    _, nn = cKDTree(xyz[inl]).query(xyz[oidx], k=3)
    target = rgb[inl][nn].mean(1)
    new_rgb = vis[:, None] * rgb[oidx] + (1 - vis[:, None]) * target

    out_d = data.copy()
    new_fdc = fdc.copy()
    new_fdc[oidx] = (new_rgb - 0.5) / C0
    for k in range(3):
        out_d[f"f_dc_{k}"] = new_fdc[:, k].astype(data[f"f_dc_{k}"].dtype)
    write_ply(args.out_ply, out_d)

    lum = np.array([0.299, 0.587, 0.114])
    white_before = int(((rgb[hidx] @ lum) > 0.75).sum())
    rgb_after = np.clip(0.5 + C0 * new_fdc, 0, 1)
    white_after = int(((rgb_after[hidx] @ lum) > 0.75).sum())
    rep = {
        "input": args.ply, "output": args.out_ply, "camera": cam_rep,
        "region": {"z_cut": z_cut, "head_splats": int(len(hidx))},
        "palette": {"landmark": args.palette_landmark, "rows": [0, v_end], "pixels": int(len(pal))},
        "otsu_delta_e": thr, "outliers": int(len(oidx)),
        "outliers_front_visibility": {"mean": float(vis.mean()) if len(vis) else 0.0,
                                      "share_below_0.5": float((vis < 0.5).mean()) if len(vis) else 0.0},
        "head_white_lum_gt_0.75": {"before": white_before, "after": white_after},
    }
    log(f"[clean] head {len(hidx)} palette px {len(pal)} otsu dE {thr:.2f} outliers {len(oidx)} "
        f"vis mean {rep['outliers_front_visibility']['mean']:.3f} white {white_before} -> {white_after}")
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
