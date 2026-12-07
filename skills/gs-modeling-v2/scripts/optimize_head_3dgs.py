"""Replace the head of a generated 3DGS model with newly optimized gaussians.

Every original splat in the head region is removed from the output. New head
gaussians are initialized like a standard 3DGS scene (from points) and trained
with a differentiable rasterizer (gsplat) against:
  * the design image (front view, the only real reference), above the cut, and
  * renders of the original model from other yaws (shape reference only),
    down to the bottom of the seam band.
Head gaussians that leave the head region (below the seam band) are removed.
The body stays frozen and is rendered together with the head, so the neck seam
is optimized in context. No meshes, no hand-tuned patching.

Stages
  A. Design camera: fit scale + pixel offset so the original model's
     silhouette matches front_rgba.png alpha (L1 on alpha, Adam).
  B. Head optimization: gsplat rasterization + DefaultStrategy densification
     on the head gaussians only.

Run with the gsplat venv python (torch + gsplat 1.5):
  python optimize_head_3dgs.py --ply 02_gen/chosen.ply \
      --design 01_input/front_rgba.png --landmarks 01_input/landmarks.json \
      --config character_config.json --out-ply 02_gen/head_opt.ply \
      --out-json qa/head_opt.json

Defaults: resources/head_optimize.default.json; override with the
"head_optimize" key in character_config.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config_loader import deep_merge, load_config  # noqa: E402
from ply_io import read_ply, write_ply  # noqa: E402

from gsplat import rasterization  # noqa: E402
from gsplat.strategy import DefaultStrategy  # noqa: E402
from gsplat.strategy.ops import remove as remove_gs  # noqa: E402

DEFAULTS_PATH = Path(__file__).resolve().parent.parent / "resources" / "head_optimize.default.json"
NEAR, FAR, CAM_DIST = 0.01, 100.0, 10.0


# ----------------------------------------------------------------- utilities
def strip_doc(d):
    if isinstance(d, dict):
        return {k: strip_doc(v) for k, v in d.items() if k != "_doc"}
    return d


def load_settings(config_path: str | None) -> dict:
    base = strip_doc(json.loads(DEFAULTS_PATH.read_text(encoding="utf-8")))
    cfg = load_config(config_path) if config_path else {}
    return deep_merge(base, strip_doc(cfg.get("head_optimize", {}))), cfg


def rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


# Front camera: looks along +Y (model faces -Y). image right = +X, image down = -Z.
R_FRONT = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


def viewmat(yaw_deg: float, center: np.ndarray) -> np.ndarray:
    """World->camera 4x4, orbiting `center` by yaw around +Z."""
    R = R_FRONT @ rot_z(yaw_deg)
    t = -R @ center + np.array([0.0, 0.0, CAM_DIST])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def K_mat(f: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)


def gaussian_window(size=11, sigma=1.5, device="cpu"):
    g = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = g[:, None] @ g[None, :]
    return w.expand(3, 1, size, size).contiguous()


def ssim(img1, img2, window):
    """img: [1,3,H,W] in [0,1]. Standard SSIM (Wang et al.), 11x11 gaussian."""
    pad = window.shape[-1] // 2
    mu1 = F.conv2d(img1, window, padding=pad, groups=3)
    mu2 = F.conv2d(img2, window, padding=pad, groups=3)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = F.conv2d(img1 * img1, window, padding=pad, groups=3) - mu1_sq
    s2 = F.conv2d(img2 * img2, window, padding=pad, groups=3) - mu2_sq
    s12 = F.conv2d(img1 * img2, window, padding=pad, groups=3) - mu12
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu12 + C1) * (2 * s12 + C2)) / ((mu1_sq + mu2_sq + C1) * (s1 + s2 + C2))
    return m.mean()


# ----------------------------------------------------------------- gaussians
class Splats:
    """Activated-parameter view for rendering (means, quats, scales, opac, sh0)."""

    def __init__(self, means, quats, log_scales, logit_opac, sh0):
        self.means, self.quats, self.log_scales = means, quats, log_scales
        self.logit_opac, self.sh0 = logit_opac, sh0

    @staticmethod
    def from_ply(data, idx, device):
        def col(*names):
            return np.stack([data[n][idx] for n in names], axis=1).astype(np.float32)

        t = lambda a: torch.from_numpy(a).to(device)
        return Splats(
            t(col("x", "y", "z")),
            t(col("rot_0", "rot_1", "rot_2", "rot_3")),
            t(col("scale_0", "scale_1", "scale_2")),
            t(data["opacity"][idx].astype(np.float32)),
            t(col("f_dc_0", "f_dc_1", "f_dc_2"))[:, None, :],
        )

    def cat(self, other):
        return Splats(*(torch.cat([a, b], 0) for a, b in zip(
            (self.means, self.quats, self.log_scales, self.logit_opac, self.sh0),
            (other.means, other.quats, other.log_scales, other.logit_opac, other.sh0))))

    def __len__(self):
        return self.means.shape[0]

    def mip_filtered(self, sigma):
        """Mip-Splatting 3D smoothing filter (Yu et al. 2024): convolve each
        gaussian with an isotropic gaussian of std `sigma` (world units) and
        scale opacity by sqrt(det S / det(S + sigma^2 I)) so the integral is kept."""
        if sigma <= 0:
            return self
        s2 = torch.exp(2 * self.log_scales)
        var = s2 + sigma ** 2
        comp = torch.sqrt(torch.prod(s2 / var, dim=-1))
        opac = (torch.sigmoid(self.logit_opac) * comp).clamp(1e-6, 1 - 1e-6)
        return Splats(self.means, self.quats, 0.5 * torch.log(var), torch.logit(opac), self.sh0)


def render(sp: Splats, vm, K, W, H, bg, means_xform=None, antialiased=False):
    means, scales = sp.means, torch.exp(sp.log_scales)
    if means_xform is not None:
        means, scales = means_xform(means, scales)
    colors, alphas, info = rasterization(
        means=means, quats=sp.quats, scales=scales,
        opacities=torch.sigmoid(sp.logit_opac), colors=sp.sh0,
        viewmats=vm[None], Ks=K[None], width=W, height=H, sh_degree=0,
        near_plane=NEAR, far_plane=FAR, backgrounds=bg[None],
        camera_model="ortho", packed=False,
        rasterize_mode="antialiased" if antialiased else "classic")
    return colors[0], alphas[0, ..., 0], info


# ----------------------------------------------------------------- stage A
def fit_design_camera(sp_all: Splats, center, design_alpha, s, device, log):
    """Find f, cx, cy so the model's front silhouette matches the design alpha."""
    H, W = design_alpha.shape
    thr = s["alignment"]["alpha_threshold"]
    vm = torch.tensor(viewmat(0.0, center), dtype=torch.float32, device=device)
    black = torch.zeros(3, device=device)
    tgt = torch.tensor(design_alpha, dtype=torch.float32, device=device)

    def bbox(a):
        ys, xs = np.nonzero(a > thr)
        return ys.min(), ys.max(), xs.mean()

    # provisional camera: whole model (splat centres' bbox) fits the image;
    # halve f until the rendered silhouette does not touch the border.
    m = sp_all.means.detach().cpu().numpy().astype(np.float64)
    lo, hi = m.min(0), m.max(0)
    mid = (lo + hi) / 2
    f0 = min(W / (hi[0] - lo[0]), H / (hi[2] - lo[2]))
    while True:
        cx0 = W / 2 - f0 * (mid[0] - center[0])
        cy0 = H / 2 + f0 * (mid[2] - center[2])
        K0 = torch.tensor(K_mat(f0, cx0, cy0), dtype=torch.float32, device=device)
        with torch.no_grad():
            _, a0, _ = render(sp_all, vm, K0, W, H, black)
        a0 = a0.cpu().numpy() > thr
        if not (a0[0].any() or a0[-1].any() or a0[:, 0].any() or a0[:, -1].any()):
            break
        f0 /= 2
    r_top, r_bot, r_cx = bbox(a0.astype(np.float32))
    d_top, d_bot, d_cx = bbox(design_alpha)
    a_init = (d_bot - d_top) / max(r_bot - r_top, 1)
    # scaling about the world centre moves its pixel (cx0, cy0): p -> c + a(p - c)
    du_init = d_cx - (cx0 + a_init * (r_cx - cx0))
    dv_init = d_top - (cy0 + a_init * (r_top - cy0))

    log_a = torch.tensor(math.log(a_init), device=device, requires_grad=True)
    duv = torch.tensor([du_init, dv_init], dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([
        {"params": [log_a], "lr": s["alignment"]["lr_log_scale"]},
        {"params": [duv], "lr": s["alignment"]["lr_offset_px"]},
    ])
    c_t = torch.tensor(center, dtype=torch.float32, device=device)

    def xform(means, scales):
        a = torch.exp(log_a)
        # image right = +X, image down = -Z
        off = torch.stack([duv[0], torch.zeros_like(duv[0]), -duv[1]]) / f0
        return c_t + a * (means - c_t) + off, scales * a

    def iou(a):
        p, q = a > thr, design_alpha > thr
        return float((p & q).sum() / max((p | q).sum(), 1))

    with torch.no_grad():
        _, a_start, _ = render(sp_all, vm, K0, W, H, black, xform)
    iou_init = iou(a_start.cpu().numpy())
    for it in range(s["alignment"]["steps"]):
        _, a, _ = render(sp_all, vm, K0, W, H, black, xform)
        loss = (a - tgt).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        _, a_end, _ = render(sp_all, vm, K0, W, H, black, xform)
    iou_final = iou(a_end.cpu().numpy())
    a = float(torch.exp(log_a))
    f = f0 * a
    cx = cx0 + float(duv[0])
    cy = cy0 + float(duv[1])
    rep = {"f": f, "cx": cx, "cy": cy, "silhouette_iou_init": iou_init,
           "silhouette_iou_final": iou_final, "scale": a,
           "offset_px": [float(duv[0]), float(duv[1])]}
    log(f"[A] camera f={f:.2f} cx={cx:.2f} cy={cy:.2f}  IoU {iou_init:.4f} -> {iou_final:.4f}")
    return f, cx, cy, rep


# ----------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--design", required=True, help="RGBA design image the landmarks were measured on (01_input/front_rgba.png)")
    ap.add_argument("--landmarks", required=True, help="01_input/landmarks.json")
    ap.add_argument("--config", default=None, help="character_config.json")
    ap.add_argument("--out-ply", required=True)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["head", "full"], default=None,
                    help="head: replace the head only, body frozen. full: replace every splat "
                         "(one reference for the whole model). Default: region.mode in the settings.")
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda"
    log = lambda m: print(m, flush=True)
    s, cfg = load_settings(args.config)
    if args.mode:
        s["region"]["mode"] = args.mode
    full = s["region"]["mode"] == "full"
    lm = json.loads(Path(args.landmarks).read_text(encoding="utf-8"))
    prop = cfg.get("proportions", {}) if cfg else {}

    rgba = np.asarray(Image.open(args.design).convert("RGBA"), dtype=np.float32) / 255.0
    design_rgb, design_alpha = rgba[..., :3], rgba[..., 3]
    H, W = design_alpha.shape
    if [W, H] != list(lm["image_size"]):
        raise SystemExit(f"design image is {W}x{H} but landmarks.json was measured on "
                         f"{lm['image_size']}: pass the image the landmarks belong to")

    data, _ = read_ply(args.ply)
    n_all = len(data)
    xyz = np.stack([data["x"], data["y"], data["z"]], 1).astype(np.float64)
    center = xyz.mean(0)
    sp_all = Splats.from_ply(data, np.arange(n_all), device)

    # ---- Stage A
    f, cx, cy, cam_rep = fit_design_camera(sp_all, center, design_alpha, s, device, log)

    def px_to_world_x(u):
        return center[0] + (u - cx) / f

    def px_to_world_z(v):
        return center[2] + (cy - v) / f

    def t_to_v(t):
        return lm["bbox"][3] - t * lm["height_px"]

    def nx_to_u(x):
        return lm["centre_x_px"] + x * lm["height_px"]

    # ---- head region (world, via the aligned camera)
    cut_v = float(lm["marks"][s["region"]["cut_landmark"]]["y_px"])
    z_cut = px_to_world_z(cut_v)
    x_mid = px_to_world_x(lm["centre_x_px"])
    head = xyz[:, 2] >= z_cut
    arm_rule = None
    if "arm_cut_abs_x" in prop and "arm_z_range" in prop:
        arm_dx = px_to_world_x(nx_to_u(prop["arm_cut_abs_x"])) - x_mid
        arm_ztop = px_to_world_z(t_to_v(prop["arm_z_range"][1]))
        arm_rule = (arm_dx, arm_ztop)
        head &= ~((np.abs(xyz[:, 0] - x_mid) > arm_dx) & (xyz[:, 2] <= arm_ztop))
    if full:  # one reference for the whole model: every splat is replaced
        head[:] = True
    head_idx = np.nonzero(head)[0]
    body_idx = np.nonzero(~head)[0]
    log(f"[region] z_cut={z_cut:.4f} head={len(head_idx)} body={len(body_idx)}")

    sp_head_ref = Splats.from_ply(data, head_idx, device)
    sp_body = Splats.from_ply(data, body_idx, device)
    head_xyz = xyz[head_idx]
    hmin, hmax = head_xyz.min(0), head_xyz.max(0)
    if full:
        head_h = hmax[2] - hmin[2]
        seam_z = -math.inf  # no region limit
    else:
        head_h = hmax[2] - z_cut
        seam_z = z_cut - s["region"]["seam_band_frac"] * head_h

    # ---- views: crop windows from projected head bounds
    margin = s["region"]["crop_margin_frac"] * head_h * f
    corners = np.array([[x, y, z] for x in (hmin[0], hmax[0]) for y in (hmin[1], hmax[1])
                        for z in ((hmin[2] if full else seam_z), hmax[2])])

    def crop_for(yaw):
        M = viewmat(yaw, center)
        pc = (M[:3, :3] @ corners.T).T + M[:3, 3]
        u = f * pc[:, 0] + cx
        v = f * pc[:, 1] + cy
        u0 = int(max(0, math.floor(u.min() - margin)))
        v0 = int(max(0, math.floor(v.min() - margin)))
        u1 = int(min(W, math.ceil(u.max() + margin)))
        v1 = int(min(H, math.ceil(v.max() + (margin if full else 0))))  # head: bottom is the seam band itself
        return u0, v0, u1 - u0, v1 - v0

    T = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    views = []
    # front: the design
    u0, v0, cw, ch = crop_for(0.0)
    tgt_rgb = T(design_rgb[v0:v0 + ch, u0:u0 + cw])
    tgt_a = T(design_alpha[v0:v0 + ch, u0:u0 + cw])

    def design_mask(uu, vv):
        """1 where the design supervises (front pixel coords, may be fractional)."""
        m = np.ones(np.shape(uu), np.float32)
        wx, wz = px_to_world_x(uu), px_to_world_z(vv)
        # Below the cut the frozen body is what the design is compared with, and the
        # two do not match; supervising it would pull head gaussians down onto the
        # body. The seam band is supervised by the side views (renders of the
        # original, which match the body exactly).
        if not full:
            m[wz < z_cut] = 0.0
        if arm_rule is not None and not full:  # arms are body: no head supervision there
            m[(np.abs(wx - x_mid) > arm_rule[0]) & (wz <= arm_rule[1])] = 0.0
        return m

    uu, vv = np.meshgrid(np.arange(u0, u0 + cw), np.arange(v0, v0 + ch))
    mask = design_mask(uu, vv)
    views.append({"name": "front_design", "yaw": 0.0, "crop": (u0, v0, cw, ch), "zoom": 1.0,
                  "rgb": tgt_rgb, "alpha": tgt_a, "mask": T(mask)})
    # Multi-scale front supervision (Mip-Splatting / Mip-NeRF 360 multi-scale
    # setting): the design is also used at zoom k, rendered at f*k against the
    # design upsampled k times (bicubic, premultiplied alpha), so the space
    # between design pixels is constrained too.
    for k in s["views"]["front_zoom"]:
        if float(k) == 1.0:
            continue
        hk, wk = int(round(ch * k)), int(round(cw * k))
        up = lambda t, mode: F.interpolate(t.permute(2, 0, 1)[None], size=(hk, wk), mode=mode,
                                           **({"align_corners": False} if mode == "bicubic" else {}))[0].permute(1, 2, 0)
        a_k = up(tgt_a[..., None], "bicubic").clamp(0, 1)[..., 0]
        pm_k = up(tgt_rgb * tgt_a[..., None], "bicubic").clamp(0, 1)
        rgb_k = torch.where(a_k[..., None] > 1e-4, pm_k / a_k[..., None].clamp(min=1e-4), torch.zeros_like(pm_k)).clamp(0, 1)
        mask_k = up(T(mask)[..., None], "nearest")[..., 0]
        views.append({"name": f"front_design_x{k:g}", "yaw": 0.0, "crop": (u0, v0, cw, ch), "zoom": float(k),
                      "rgb": rgb_k, "alpha": a_k, "mask": mask_k})
    n_front = len(views)
    # sides: renders of the original model

    def mirror_design_silhouette(rgb, a, u0, v0, cw, ch):
        """Back view (yaw 180): with an orthographic camera its silhouette is the
        mirror image of the front one, so where the design supervises the front,
        the back alpha target is the mirrored design alpha (u_back = 2 cx - u_front);
        otherwise front and back ask for two different silhouettes. Colour stays
        the original's render; where the design covers pixels the original does
        not, the nearest covered pixel's colour is used (same rule as the Stage 1
        edge decontamination)."""
        ub, vb = np.meshgrid(np.arange(u0, u0 + cw, dtype=np.float64), np.arange(v0, v0 + ch, dtype=np.float64))
        uf = 2.0 * cx - ub
        a_d = map_coordinates(design_alpha, [vb, uf], order=1, mode="constant", cval=0.0)
        sup = design_mask(uf, vb) > 0
        a_np = a.cpu().numpy()
        a_new = np.where(sup, a_d, a_np).astype(np.float32)
        covered = a_np >= s["eval"]["alpha_threshold"]
        if covered.any():
            _, (iy, ix) = distance_transform_edt(~covered, return_indices=True)
            rgb_np = rgb.cpu().numpy()
            fill = ~covered & (a_new > 0)
            rgb_np[fill] = rgb_np[iy[fill], ix[fill]]
            rgb = T(rgb_np)
        log(f"[views] yaw180 silhouette from mirrored design: mean |alpha change| {np.abs(a_new - a_np).mean():.4f}")
        return rgb, T(a_new)

    black = torch.zeros(3, device=device)
    with torch.no_grad():
        for yaw in s["views"]["side_yaws_deg"]:
            u0, v0, cw, ch = crop_for(float(yaw))
            vm = T(viewmat(float(yaw), center))
            K = T(K_mat(f, cx - u0, cy - v0))
            c, a, _ = render(sp_all, vm, K, cw, ch, black)
            # rendered on black = premultiplied; views store straight colour
            # (composite() multiplies by alpha), as the design views do
            rgb = torch.where(a[..., None] > 1e-4, c / a[..., None].clamp(min=1e-4), torch.zeros_like(c)).clamp(0, 1)
            if float(yaw) % 360.0 == 180.0:
                rgb, a = mirror_design_silhouette(rgb, a, u0, v0, cw, ch)
            views.append({"name": f"yaw{int(yaw):+d}", "yaw": float(yaw), "crop": (u0, v0, cw, ch), "zoom": 1.0,
                          "rgb": rgb, "alpha": a, "mask": torch.ones_like(a)})
    for v in views:
        u0, v0, cw, ch = v["crop"]
        k = v["zoom"]
        v["vm"] = T(viewmat(v["yaw"], center))
        v["K"] = T(K_mat(f * k, (cx - u0) * k, (cy - v0) * k))
        v["W"], v["H"] = v["rgb"].shape[1], v["rgb"].shape[0]
    log(f"[views] {len(views)} views, front crop {views[0]['crop']}")

    # ---- init: standard 3DGS point init on voxel-averaged head centres
    voxel = s["init"]["voxel_px"] / f
    keys = np.floor((head_xyz - hmin) / voxel).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    n0 = len(counts)
    pts = np.zeros((n0, 3))
    np.add.at(pts, inv, head_xyz)
    pts /= counts[:, None]
    fdc = np.stack([data[f"f_dc_{i}"][head_idx] for i in range(3)], 1).astype(np.float64)
    cols = np.zeros((n0, 3))
    np.add.at(cols, inv, fdc)
    cols /= counts[:, None]
    d, _ = cKDTree(pts).query(pts, k=4)
    dist = np.sqrt((d[:, 1:] ** 2).mean(1)).clip(min=1e-7)
    init_scale = np.log(dist * s["init"]["scale_mult"])[:, None].repeat(3, 1)
    init_opa = math.log(s["init"]["opacity"] / (1 - s["init"]["opacity"]))
    log(f"[init] {len(head_idx)} reference splats -> {n0} seed points (voxel {voxel:.5f})")

    lr = s["train"]["lr"]
    scene_scale = float(np.linalg.norm(head_xyz - head_xyz.mean(0), axis=1).max())
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(T(pts)),
        "scales": torch.nn.Parameter(T(init_scale)),
        "quats": torch.nn.Parameter(T(np.tile([1.0, 0, 0, 0], (n0, 1)))),
        "opacities": torch.nn.Parameter(torch.full((n0,), init_opa, device=device)),
        "sh0": torch.nn.Parameter(T(cols)[:, None, :]),
    })
    lrs = {"means": lr["means"] * scene_scale, "scales": lr["scales"], "quats": lr["quats"],
           "opacities": lr["opacities"], "sh0": lr["sh0"]}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15)
                  for k in params}
    steps = s["train"]["steps"]
    sched = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"], gamma=s["train"]["means_lr_final_mult"] ** (1.0 / steps))
    st = s["strategy"]
    strategy = DefaultStrategy(refine_start_iter=st["refine_start_iter"], refine_stop_iter=st["refine_stop_iter"],
                               reset_every=st["reset_every"], refine_every=st["refine_every"], verbose=False)
    strategy.check_sanity(params, optimizers)
    sstate = strategy.initialize_state(scene_scale=scene_scale)

    reg = s["regularization"]
    # 3D filter std = mip_filter_3d x the finest training pixel (Mip-Splatting:
    # maximal sampling rate over the training views; ortho, so 1/(f * max zoom))
    mip_sigma = reg["mip_filter_3d"] / (f * max(v["zoom"] for v in views))
    aa = reg["antialiased"]

    def head_splats():
        return Splats(params["means"], params["quats"], params["scales"], params["opacities"],
                      params["sh0"]).mip_filtered(mip_sigma)

    def scale_ratio_loss():
        # PhysGaussian anisotropy regularizer (as in nerfstudio splatfacto)
        sc = torch.exp(params["scales"])
        r = sc.max(-1).values / sc.min(-1).values
        return (torch.clamp(r, min=reg["max_scale_ratio"]) - reg["max_scale_ratio"]).mean()

    def prune_outside():
        # Head gaussians must stay in the head region (above the bottom of the
        # seam band); anything that drifted below it is removed.
        out = params["means"][:, 2] < seam_z
        n = int(out.sum())
        if n:
            remove_gs(params, optimizers, sstate, out)
        return n

    n_pruned_region = 0
    window = gaussian_window(device=device)
    lam = s["train"]["ssim_lambda"]
    p_front = s["views"]["front_probability"]

    def composite(rgb, a, bg):
        return rgb * a[..., None] + bg * (1 - a[..., None])

    # ---- Stage B
    t_b = time.time()
    for step in range(steps):
        if rng.random() < p_front or len(views) == n_front:
            v = views[rng.integers(n_front)]  # zoom levels equally often
        else:
            v = views[n_front + rng.integers(len(views) - n_front)]
        bg = torch.rand(3, device=device) if s["train"]["random_background"] else T(s["eval"]["background_rgb"])
        sp = head_splats().cat(sp_body)
        img, _, info = render(sp, v["vm"], v["K"], v["W"], v["H"], bg, antialiased=aa)
        tgt = composite(v["rgb"], v["alpha"], bg)
        m = v["mask"][..., None]
        l1 = ((img - tgt).abs() * m).sum() / (m.sum() * 3)
        ss = ssim((img * m + tgt * (1 - m)).permute(2, 0, 1)[None], tgt.permute(2, 0, 1)[None], window)
        loss = (1 - lam) * l1 + lam * (1 - ss)
        if reg["scale_ratio_weight"] > 0 and step % reg["scale_ratio_every"] == 0:
            loss = loss + reg["scale_ratio_weight"] * scale_ratio_loss()

        strategy.step_pre_backward(params, optimizers, sstate, step, info)
        loss.backward()
        nh = params["means"].shape[0]
        hinfo = dict(info)
        m2d = info["means2d"]
        hm = m2d[:, :nh].detach().clone()
        hm.grad = m2d.grad[:, :nh].clone()
        hinfo["means2d"] = hm
        hinfo["radii"] = info["radii"][:, :nh]
        for o in optimizers.values():
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        strategy.step_post_backward(params, optimizers, sstate, step, hinfo, packed=False)
        if step % st["refine_every"] == 0 or step == steps - 1:
            n_pruned_region += prune_outside()
        if step % 500 == 0 or step == steps - 1:
            log(f"[B] step {step:5d} loss {loss.item():.4f} head gaussians {params['means'].shape[0]}")
    t_train = time.time() - t_b

    # ---- evaluation
    ev_bg = T(s["eval"]["background_rgb"])
    thr = s["eval"]["alpha_threshold"]

    def metrics(sp, v, antialiased=False):
        with torch.no_grad():
            img, a, _ = render(sp, v["vm"], v["K"], v["W"], v["H"], ev_bg, antialiased=antialiased)
            tgt = composite(v["rgb"], v["alpha"], ev_bg)
            m = v["mask"] > 0
            mse = ((img - tgt) ** 2).mean(-1)[m].mean().item()
            teach = (v["alpha"] > thr) & m
            hole = ((a < thr) & teach).sum().item() / max(teach.sum().item(), 1)
            return {"psnr": 10 * math.log10(1.0 / max(mse, 1e-12)), "hole_ratio": hole}

    sp_new = head_splats().cat(sp_body)
    per_view = {}
    for v in views:
        r = {"after": metrics(sp_new, v, aa)}
        if aa:  # what a viewer without the 2D Mip filter shows
            r["after_classic"] = metrics(sp_new, v)
        if v["yaw"] == 0.0:
            r["before"] = metrics(sp_all, v)
        per_view[v["name"]] = r
        log(f"[eval] {v['name']:>13s} " + "  ".join(
            f"{k}: psnr {x['psnr']:.2f} hole {x['hole_ratio']:.4f}" for k, x in r.items()))

    # ---- write PLY: frozen body + new head (original dtype; normals zero)
    with torch.no_grad():
        nh = params["means"].shape[0]
        new = np.zeros(nh, dtype=data.dtype)
        hs = head_splats()  # bake the 3D filter into the written gaussians
        P = {"means": hs.means, "quats": hs.quats, "scales": hs.log_scales,
             "opacities": hs.logit_opac, "sh0": hs.sh0}
        P = {k: v.detach().cpu().numpy() for k, v in P.items()}
        q = P["quats"] / np.linalg.norm(P["quats"], axis=1, keepdims=True)
        for i, n in enumerate("xyz"):
            new[n] = P["means"][:, i]
        for i in range(3):
            new[f"scale_{i}"] = P["scales"][:, i]
            new[f"f_dc_{i}"] = P["sh0"][:, 0, i]
        for i in range(4):
            new[f"rot_{i}"] = q[:, i]
        new["opacity"] = P["opacities"]
        below_cut = int((P["means"][:, 2] < z_cut).sum())
        below_seam = int((P["means"][:, 2] < seam_z).sum())
    out = np.concatenate([data[body_idx], new])
    write_ply(args.out_ply, out)
    log(f"[out] {args.out_ply}: body {len(body_idx)} + head {nh} = {len(out)}")

    rep = {
        "input_ply": str(args.ply), "output_ply": str(args.out_ply),
        "settings": s, "camera": cam_rep,
        "region": {"mode": s["region"]["mode"], "cut_landmark": s["region"]["cut_landmark"], "z_cut": z_cut,
                   "arm_rule": None if arm_rule is None else {"dx": arm_rule[0], "z_top": arm_rule[1]}},
        "counts": {"input": n_all, "original_head_removed": len(head_idx), "body_kept": len(body_idx),
                   "seed_points": n0, "head_final": nh, "head_final_below_cut": below_cut,
                   "head_final_below_seam": below_seam, "pruned_outside_region": n_pruned_region,
                   "output": len(out)},
        "views": per_view,
        "time_s": {"train": t_train, "total": time.time() - t_start},
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
