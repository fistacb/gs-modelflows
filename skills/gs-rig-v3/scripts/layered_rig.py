"""4-layer auto-cage rig builder, DQS skinning, v1/ exporter, and QA/movie renderer for gs-rig-v3."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from plyfile import PlyData, PlyElement
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import surface_eyes as se


VALID_MODES = ("draped", "slung", "cinched", "rooted")
REQUIRED_JOINTS = (
    "pelvis", "chest", "neck", "head",
    "shoulder_R", "elbow_R", "shoulder_L", "elbow_L",
    "hip_R", "knee_R", "hip_L", "knee_L",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_ids(spec, n: int, base: Path, record: dict) -> np.ndarray:
    if isinstance(spec, (str, Path)):
        path = (base / spec).resolve()
        se.check(path.is_file(), f"part ID file not found: {spec}")
        suffix = path.suffix.lower()
        if suffix == ".npy":
            a = np.load(path, allow_pickle=False)
        elif suffix == ".json":
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict) and "ids" in raw:
                raw = raw["ids"]
            a = np.asarray(raw)
        elif suffix == ".txt":
            toks = []
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                line = line.split("#", 1)[0].strip()
                if line:
                    toks.extend(t for t in line.replace(",", " ").split() if t)
            a = np.array([int(t) for t in toks], dtype=int)
        else:
            raise ValueError(f"unsupported ID file format: {spec}")
        record[str(spec)] = sha256(path)
    else:
        a = np.asarray(spec)
    a = a.ravel()
    se.check(len(a) > 0 and a.dtype.kind in "iu" and a.min() >= 0 and a.max() < n,
             f"invalid part IDs: {spec}")
    return np.unique(a.astype(np.int64))


def classify_attachment(part_pts: np.ndarray, parent_pts: np.ndarray, contact_thresh: float = 10.0) -> dict:
    """Compute contact & shape diagnostics and suggest an attachment mode."""
    tree = cKDTree(parent_pts)
    dists, idx = tree.query(part_pts, k=1)
    contact_mask = dists < float(contact_thresh)
    contact_ratio = float(contact_mask.mean()) if len(part_pts) else 0.0
    anchor = part_pts[int(np.argmin(dists))].tolist()
    centered = part_pts - part_pts.mean(axis=0)
    if len(part_pts) >= 4:
        eigvals = np.sort(np.linalg.eigvalsh(np.cov(centered.T)))[::-1]
        elongation = float(np.sqrt(max(eigvals[0], 0.0) / max(eigvals[1], 1e-6)))
        thickness = float(np.sqrt(max(eigvals[2], 0.0) / max(eigvals[0], 1e-6)))
    else:
        elongation, thickness = 1.0, 1.0
    if thickness < 0.25 and contact_ratio > 0.25:
        suggested = "draped"
    elif elongation > 2.0 and contact_ratio < 0.25:
        suggested = "cinched" if contact_mask.any() else "rooted"
    elif contact_ratio < 0.22:
        suggested = "slung"
    else:
        suggested = "rooted"
    return dict(
        suggested_mode=suggested,
        contact_ratio=round(contact_ratio, 3),
        elongation=round(elongation, 2),
        thickness=round(thickness, 2),
        anchor=[round(float(v), 2) for v in anchor],
        bbox_min=part_pts.min(axis=0).round(2).tolist(),
        bbox_max=part_pts.max(axis=0).round(2).tolist(),
    )


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def point_in_poly(xy: np.ndarray, poly_pts) -> np.ndarray:
    poly = np.asarray(poly_pts, float).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    inside = np.zeros(len(xy), dtype=bool)
    x1, y1 = poly[-1]
    for i in range(len(poly)):
        x2, y2 = poly[i]
        cond = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1)
        inside ^= cond
        x1, y1 = x2, y2
    return inside


def resurface_draped_tube(v_dtype, frame, pts: np.ndarray, cols: np.ndarray, spec: dict) -> np.ndarray:
    """Fit a smooth periodic Fourier cylindrical surface r(theta, y) to a draped skirt/apron/coat
    and resample it as a dense, seamless anisotropic Gaussian cloth sheet.
    """
    cx = float(np.median(pts[:, 0]))
    cz = float(np.median(pts[:, 2]))
    y_min = float(np.percentile(pts[:, 1], 1.0))
    y_max = float(np.percentile(pts[:, 1], 99.0))
    y_span = max(y_max - y_min, 1.0)

    dx = pts[:, 0] - cx
    dz = pts[:, 2] - cz
    theta_p = np.arctan2(dz, dx)
    r_p = np.hypot(dx, dz)
    yn_p = (pts[:, 1] - y_min) / y_span * 2.0 - 1.0  # [-1, 1]

    # Periodic Fourier basis (order 4) x cubic vertical basis -> 9 * 4 = 36 smooth basis functions
    def design_matrix(th, yn):
        ang_b = [np.ones_like(th)]
        for m in range(1, 5):
            ang_b.extend([np.cos(m * th), np.sin(m * th)])
        y_b = [np.ones_like(yn), yn, yn ** 2, yn ** 3]
        return np.column_stack([a * b for a in ang_b for b in y_b])

    A = design_matrix(theta_p, yn_p)
    # Mild Tikhonov regularization keeps unseen/sparse angles smooth and closed
    reg = np.eye(A.shape[1]) * 0.8
    reg[0, 0] = 0.0
    coef = np.linalg.solve(A.T @ A + reg, A.T @ r_p)

    n_theta = int(spec.get("resurface_theta", 72))
    n_y = int(spec.get("resurface_y", 26))
    th_grid = np.linspace(-np.pi, np.pi, n_theta, endpoint=False)
    y_grid = np.linspace(y_min, y_max, n_y)
    tt, yy = np.meshgrid(th_grid, y_grid)
    yyn = (yy - y_min) / y_span * 2.0 - 1.0
    r_grid = (design_matrix(tt.ravel(), yyn.ravel()) @ coef).reshape(n_y, n_theta)
    r_lo = max(float(np.percentile(r_p, 5)) * 0.6, 2.0)
    r_hi = float(np.percentile(r_p, 98)) * 1.12
    r_offset = float(spec.get("resurface_offset", 2.0))
    r_grid = np.clip(r_grid, r_lo, r_hi) + r_offset

    # 3D grid (n_y, n_theta, 3)
    surf = np.stack([cx + r_grid * np.cos(tt), yy, cz + r_grid * np.sin(tt)], axis=-1)
    dv = np.gradient(surf, axis=0)
    du = (np.roll(surf, -1, axis=1) - np.roll(surf, 1, axis=1)) / 2.0
    normal = np.cross(du, dv)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
    thick = np.minimum(np.linalg.norm(du, axis=-1), np.linalg.norm(dv, axis=-1))
    axes = np.stack([0.65 * du, 0.65 * dv, 0.25 * normal * thick[:, :, None]], axis=-1).reshape(-1, 3, 3)
    cov = axes @ axes.transpose(0, 2, 1)
    pos_flat = surf.reshape(-1, 3)

    # Transfer original cloth color smoothly via inverse-distance kNN=5 from original part splats
    k_c = min(5, len(pts))
    d_c, idx_c = cKDTree(pts).query(pos_flat, k=k_c)
    if k_c == 1:
        d_c, idx_c = d_c[:, None], idx_c[:, None]
    w_c = 1.0 / np.maximum(d_c, 0.5)
    w_c /= w_c.sum(axis=1, keepdims=True)
    rgb_flat = np.einsum("nk,nkc->nc", w_c, cols[idx_c])

    new = np.zeros(len(pos_flat), dtype=v_dtype)
    se.pack(new, slice(None), pos_flat, cov, *frame)
    for i in range(3):
        new[f"f_dc_{i}"] = (np.clip(rgb_flat[:, i], 0.0, 1.0) - 0.5) / se.SH
    from scipy.special import logit
    new["opacity"] = logit(np.full(len(pos_flat), float(spec.get("resurface_opacity", 0.96))).clip(0.001, 0.999))
    return new


def make_backing_patch(v_dtype, frame, spec: dict) -> np.ndarray:
    """Create a thin curved occlusion-backing patch (e.g. inner thigh / behind-apron shorts) so legs never expose hollow gaps."""
    cx, cy, cz = [float(v) for v in spec["center"]]
    rx, ry, rz = [float(v) for v in spec["radii"]]
    pitch = float(spec.get("pitch", 2.2))
    rgb = np.array(spec.get("rgb", [0.36, 0.27, 0.25]), float)
    n_u = max(6, int(np.ceil(np.pi * rx / pitch)))
    n_v = max(6, int(np.ceil(2.0 * ry / pitch)))
    theta = np.linspace(-0.75 * np.pi, 0.75 * np.pi, n_u)
    ys = np.linspace(cy - ry, cy + ry, n_v)
    tt, yy = np.meshgrid(theta, ys)
    xx = cx + rx * np.sin(tt)
    zz = cz + rz * np.cos(tt)
    pos = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
    nx = np.sin(tt).ravel()
    ny = np.zeros_like(nx)
    nz = np.cos(tt).ravel()
    normal = np.stack([nx, ny, nz], axis=-1)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
    cols = np.broadcast_to(rgb, (len(pos), 3)).copy()
    return se.make_patch_splats(v_dtype, frame, pos, normal, pitch, pitch, cols, np.full(len(pos), 0.94))


def fk_transforms(bones: dict, local_rots_deg: dict) -> dict:
    world_R, world_pos = {}, {}
    for name, b in bones.items():
        par = b["parent"]
        p_rest = np.array(b["pos"], float)
        r_loc = Rotation.from_euler("xyz", local_rots_deg.get(name, [0.0, 0.0, 0.0]), degrees=True).as_matrix()
        if par is None:
            world_R[name] = r_loc
            world_pos[name] = p_rest
        else:
            p_par = np.array(bones[par]["pos"], float)
            world_R[name] = world_R[par] @ r_loc
            world_pos[name] = world_pos[par] + world_R[par] @ (p_rest - p_par)
    return {
        name: (world_R[name], world_pos[name] - world_R[name] @ np.array(b["pos"], float), world_pos[name])
        for name, b in bones.items()
    }


def leg_motion_scale(bones: dict, p: np.ndarray) -> float:
    """Auto-scale leg swing amplitude to character proportions (chibi short legs vs tall anime legs)."""
    h_tot = max(float(p[:, 1].max() - p[:, 1].min()), 1.0)
    thigh = 0.5 * (
        float(np.linalg.norm(np.array(bones["knee_L"]["pos"]) - np.array(bones["hip_L"]["pos"])))
        + float(np.linalg.norm(np.array(bones["knee_R"]["pos"]) - np.array(bones["hip_R"]["pos"])))
    )
    # Standard tall character thigh/height ~ 0.18; chibi ~ 0.12 -> ~0.65x stride
    return float(np.clip((thigh / h_tot) / 0.18, 0.58, 1.0))


def solve_harmonic_weights(
    p: np.ndarray,
    W_init: np.ndarray,
    free_mask: np.ndarray,
    m_arm_R: np.ndarray,
    m_arm_L: np.ndarray,
    bones: dict,
    cx: float,
    leg_y: float,
    neck_top: float | None = None,
    draped_id: np.ndarray | None = None,
    max_edge: float = 14.0,
    px_unit: float = 1.0,
) -> np.ndarray:
    """Screened-Harmonic Laplacian diffusion (L + alpha*P) W = alpha*P W_init over 3D kNN graph.
    Eliminates hard coordinate cut-lines (e.g. y=leg_y) while preserving anatomical barriers (underarm & inner legs).
    """
    idx = np.where(free_mask)[0]
    n = len(idx)
    if n < 20:
        return W_init
    u = float(px_unit)
    ps = p[idx]
    k_nn = min(10, n)
    d3, nbr = cKDTree(ps).query(ps, k=k_nn)
    src = np.repeat(np.arange(n), k_nn - 1)
    dst = nbr[:, 1:].ravel()
    dist = d3[:, 1:].ravel()

    # Anatomical edge barriers:
    # 1) Never connect lower arms (below shoulder) directly to torso/skirt
    sh_y = 0.5 * (bones["shoulder_R"]["pos"][1] + bones["shoulder_L"]["pos"][1])
    ch_y = bones["chest"]["pos"][1]
    pel_y = bones["pelvis"]["pos"][1]
    hip_y = 0.5 * (bones["hip_R"]["pos"][1] + bones["hip_L"]["pos"][1])
    knee_y = 0.5 * (bones["knee_R"]["pos"][1] + bones["knee_L"]["pos"][1])
    head_y = bones["neck"]["pos"][1]
    sh_R_x, sh_L_x = bones["shoulder_R"]["pos"][0], bones["shoulder_L"]["pos"][0]
    el_R_x, el_L_x = bones["elbow_R"]["pos"][0], bones["elbow_L"]["pos"][0]

    # Joint-band margins derived from actual measured bone segment lengths (adapts to chibi & tall proportions)
    tor_m = max(0.15 * abs(pel_y - ch_y), 1.0)
    leg_m = max(0.15 * abs(knee_y - hip_y), 1.0)
    arm_mR = max(0.15 * abs(sh_R_x - el_R_x), 1.0)
    arm_mL = max(0.15 * abs(el_L_x - sh_L_x), 1.0)

    sh_bar_y = sh_y + 0.5 * tor_m
    is_aR = m_arm_R[idx]
    is_aL = m_arm_L[idx]
    arm_cross = ((is_aR[src] != is_aR[dst]) | (is_aL[src] != is_aL[dst])) & (
        (ps[src, 1] > sh_bar_y) | (ps[dst, 1] > sh_bar_y)
    )
    # 2) Never connect left and right lower legs across center_x below leg_y
    leg_cross = (ps[src, 1] > leg_y) & (ps[dst, 1] > leg_y) & ((ps[src, 0] - cx) * (ps[dst, 0] - cx) < 0)
    # 3) Never diffuse weights between free-hanging draped cloth (coat skirt / cape below hinge) and underlying limbs/torso
    if draped_id is not None:
        dr_s = draped_id[idx]
        draped_cross = (dr_s[src] != dr_s[dst]) & ((dr_s[src] > 0) | (dr_s[dst] > 0))
    else:
        draped_cross = np.zeros(len(src), dtype=bool)
    ok = (dist > 0.0) & (dist <= max_edge) & (~arm_cross) & (~leg_cross) & (~draped_cross)
    src, dst, dist = src[ok], dst[ok], dist[ok]

    sigma = max_edge * 0.35
    ew = np.exp(-0.5 * (dist / sigma) ** 2)
    # Symmetric adjacency -> graph Laplacian L = D - A
    A = csr_matrix((np.r_[ew, ew], (np.r_[src, dst], np.r_[dst, src])), shape=(n, n))
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = diags(deg) - A

    # Dirichlet pin weights: strong in rigid body/limb cores (head above chin/neck_top, chest, pelvis, arms, thighs, boots),
    # softer only in narrow bone-derived joint transition bands so seams stay smooth without rubbery jelly wobble!
    nk_top_pin = float(neck_top) if neck_top is not None else head_y
    pin = np.full(n, 0.35, dtype=float)
    # Pin entire head/face above measured neck_top rigidly so face/chin never stretches
    pin[ps[:, 1] <= nk_top_pin] = 16.0
    # Pin lower boots/shins solidly below knee joint band
    pin[ps[:, 1] > knee_y + leg_m] = 12.0
    # Pin upper arms & forearms solidly so arms don't bend like rubber hoses
    pin[is_aR & (ps[:, 0] < sh_R_x - arm_mR)] = 4.0
    pin[is_aL & (ps[:, 0] > sh_L_x + arm_mL)] = 4.0
    pin[is_aR & (ps[:, 0] < el_R_x + arm_mR)] = 12.0
    pin[is_aL & (ps[:, 0] > el_L_x - arm_mL)] = 12.0
    # Pin chest & pelvis cores
    pin[(~is_aR) & (~is_aL) & (ps[:, 1] >= head_y + 0.5 * tor_m) & (ps[:, 1] <= pel_y - tor_m)] = 8.0
    pin[(~is_aR) & (~is_aL) & (ps[:, 1] > pel_y - tor_m) & (ps[:, 1] <= leg_y - 0.5 * leg_m)] = 4.0
    # Pin thigh cores between hip and knee
    pin[(~is_aR) & (~is_aL) & (ps[:, 1] >= hip_y + leg_m) & (ps[:, 1] <= knee_y - leg_m)] = 3.0

    M = (L + diags(pin)).tocsc()
    rhs = (pin[:, None]) * W_init[idx]
    W_sol = spsolve(M, rhs)
    if W_sol.ndim == 1:
        W_sol = W_sol[:, None]
    W_sol = np.clip(W_sol, 0.0, None)
    # Enforce zero opposite-leg cross-bleed below leg_y + leg_m so L/R boots never pull each other via pelvis U-turn
    bidx = {name: i for i, name in enumerate(bones.keys())}
    r_leg = (ps[:, 1] > leg_y + leg_m) & (ps[:, 0] < cx)
    l_leg = (ps[:, 1] > leg_y + leg_m) & (ps[:, 0] >= cx)
    W_sol[r_leg, bidx["hip_L"]] = 0.0
    W_sol[r_leg, bidx["knee_L"]] = 0.0
    W_sol[l_leg, bidx["hip_R"]] = 0.0
    W_sol[l_leg, bidx["knee_R"]] = 0.0
    row_sum = W_sol.sum(axis=1, keepdims=True)
    good = row_sum[:, 0] > 1e-8
    W_out = W_init.copy()
    W_out[idx[good]] = W_sol[good] / row_sum[good]
    return W_out


def build_strain_neighbors(p: np.ndarray, slung_mask: np.ndarray, px_unit: float = 1.0) -> dict | None:
    """Precompute rest-pose local neighbor pairs for fast anisotropic strain-aware covariance stretching."""
    if len(p) < 8:
        return None
    u = float(px_unit)
    k = min(5, len(p))
    d0, nbr = cKDTree(p).query(p, k=k)
    nbr = nbr[:, 1:]
    r0 = d0[:, 1:]
    valid = (~slung_mask[:, None]) & (r0 > 0.5 * u) & (r0 < 8.0 * u)
    return dict(nbr=nbr, r0=np.maximum(r0, 1e-6), valid=valid)


def apply_dqs(p_rest, cov_rest, bone_names, weights, bone_maps, strain_nbr=None, max_stretch: float = 1.35):
    n, k = len(p_rest), len(bone_names)
    q_r = np.zeros((k, 4), float)
    q_d = np.zeros((k, 4), float)
    for j, name in enumerate(bone_names):
        R, t, _ = bone_maps[name]
        qx, qy, qz, qw = Rotation.from_matrix(R).as_quat()
        if qw < 0:
            qw, qx, qy, qz = -qw, -qx, -qy, -qz
        q_r[j] = [qw, qx, qy, qz]
        tx, ty, tz = t
        q_d[j] = 0.5 * np.array([
            -(tx * qx + ty * qy + tz * qz),
            tx * qw + ty * qz - tz * qy,
            ty * qw + tz * qx - tx * qz,
            tz * qw + tx * qy - ty * qx,
        ])
    dom = np.argmax(weights, axis=1)
    dots = np.einsum("ni,ji->nj", q_r[dom], q_r)
    w_signed = weights * np.where(dots >= 0, 1.0, -1.0)
    br = w_signed @ q_r
    bd = w_signed @ q_d
    norm = np.maximum(np.linalg.norm(br, axis=1, keepdims=True), 1e-12)
    br /= norm
    bd /= norm
    bd -= np.sum(br * bd, axis=1, keepdims=True) * br

    w, x, y, z = br[:, 0], br[:, 1], br[:, 2], br[:, 3]
    R_out = np.empty((n, 3, 3), float)
    R_out[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R_out[:, 0, 1] = 2 * (x * y - w * z)
    R_out[:, 0, 2] = 2 * (x * z + w * y)
    R_out[:, 1, 0] = 2 * (x * y + w * z)
    R_out[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R_out[:, 1, 2] = 2 * (y * z - w * x)
    R_out[:, 2, 0] = 2 * (x * z - w * y)
    R_out[:, 2, 1] = 2 * (y * z + w * x)
    R_out[:, 2, 2] = 1 - 2 * (x * x + y * y)

    dw, dx, dy, dz = bd[:, 0], bd[:, 1], bd[:, 2], bd[:, 3]
    t_out = np.column_stack([
        2 * (-dw * x + dx * w - dy * z + dz * y),
        2 * (-dw * y + dy * w - dz * x + dx * z),
        2 * (-dw * z + dz * w - dx * y + dy * x),
    ])
    p_out = np.einsum("nij,nj->ni", R_out, p_rest) + t_out
    cov_out = R_out @ cov_rest @ R_out.transpose(0, 2, 1)

    # Strain-aware anisotropic covariance stretch: elongate splats along local stretch direction to seal cloth/joint cracks
    if strain_nbr is not None and max_stretch > 1.0:
        nbr = strain_nbr["nbr"]
        r0 = strain_nbr["r0"]
        valid = strain_nbr["valid"]
        diff = p_out[nbr] - p_out[:, None, :]  # (N, K, 3)
        r1 = np.linalg.norm(diff, axis=2)
        ratio = np.where(valid, r1 / r0, 1.0)
        best_k = np.argmax(ratio, axis=1)
        ar = np.arange(n)
        s = np.clip(ratio[ar, best_k], 1.0, max_stretch)
        stretched = s > 1.05
        if stretched.any():
            idx = np.where(stretched)[0]
            u = diff[idx, best_k[idx]]
            u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-8)
            # Rank-1 stretch matrix S = I + (s - 1) * u u^T (only elongates along crack direction, preserves thickness)
            S = np.eye(3)[None, :, :] + (s[idx] - 1.0)[:, None, None] * (u[:, :, None] * u[:, None, :])
            cov_out[idx] = S @ cov_out[idx] @ S.transpose(0, 2, 1)

    return p_out, cov_out


def build_layered_rig(v_orig, frame, plan: dict, base_dir: Path, front_rgb: np.ndarray):
    """Build skeleton, 4-mode auto-cages, region-barriered DQS weights, and optional 3-layer eyes."""
    p_orig, _, _, op_orig = se.unpack(v_orig, *frame)
    n_orig = len(v_orig)
    id_files = {}

    # 1. Resolve all part IDs on v_orig first
    raw_parts = []
    rigid_mask_orig = np.zeros(n_orig, dtype=bool)
    for item in plan.get("parts", []):
        mode = item["mode"]
        se.check(mode in VALID_MODES, f"unknown attachment mode {mode!r}, expected one of {VALID_MODES}")
        ids = load_ids(item["ids"], n_orig, base_dir, id_files)
        raw_parts.append(dict(item, _ids=ids))
        if mode == "slung":
            rigid_mask_orig[ids] = True

    # 2. Optional 3-layer surface movable eyes (shallow removal on non-slung body)
    eye_bundle = None
    keep_mask = np.ones(n_orig, dtype=bool)
    if plan.get("eyes"):
        surf_fn, eye_specs, eye_drop = se.prepare_eye_rig(
            v_orig, frame, front_rgb, plan["eyes"], exclude_mask=rigid_mask_orig
        )
        keep_mask = ~eye_drop
        eye_bundle = dict(
            surf_fn=surf_fn,
            specs=eye_specs,
            mouth_spec=getattr(surf_fn, "_mouth_spec", None),
            removed=int(eye_drop.sum()),
        )

    # Remap indices after shallow eye removal
    new_idx = np.full(n_orig, -1, dtype=np.int64)
    new_idx[keep_mask] = np.arange(int(keep_mask.sum()), dtype=np.int64)
    v_base = v_orig[keep_mask].copy()
    p, cov, rgb, op = se.unpack(v_base, *frame)
    vis = op > 0.1

    parts = []
    special_mask = np.zeros(len(v_base), dtype=bool)
    slung_mask = np.zeros(len(v_base), dtype=bool)
    resurf_chunks = []
    resurf_drop = np.zeros(len(v_base), dtype=bool)
    reg_pre = plan.get("regions", {})
    arm_ids_R_mapped = None
    arm_ids_L_mapped = None
    arm_guard = np.zeros(len(v_base), dtype=bool)
    if "arm_ids_R" in reg_pre:
        a_r = new_idx[load_ids(reg_pre["arm_ids_R"], n_orig, base_dir, id_files)]
        arm_ids_R_mapped = a_r[a_r >= 0]
        arm_guard[arm_ids_R_mapped] = True
    elif "arm_poly_R" in reg_pre:
        arm_guard |= point_in_poly(p[:, :2], reg_pre["arm_poly_R"])
    if "arm_ids_L" in reg_pre:
        a_l = new_idx[load_ids(reg_pre["arm_ids_L"], n_orig, base_dir, id_files)]
        arm_ids_L_mapped = a_l[a_l >= 0]
        arm_guard[arm_ids_L_mapped] = True
    elif "arm_poly_L" in reg_pre:
        arm_guard |= point_in_poly(p[:, :2], reg_pre["arm_poly_L"])
    for item in raw_parts:
        mapped = new_idx[item["_ids"]]
        mapped = mapped[mapped >= 0]
        # Explicit arm_ids / arm_poly takes priority over waist/draped parts so gloves are never stolen
        # (never trim rigid slung props or rooted parts regardless of part name)
        if item.get("parent") not in ("shoulder_R", "elbow_R", "shoulder_L", "elbow_L") and item["mode"] not in ("rooted", "slung"):
            mapped = mapped[~arm_guard[mapped]]
        se.check(len(mapped) > 0, f"part {item['name']} has no remaining points")
        if item["mode"] == "draped" and bool(item.get("resurface", False)):
            vis_m = mapped[op[mapped] > 0.1]
            if len(vis_m) >= 24:
                s_cloth = resurface_draped_tube(v_base.dtype, frame, p[vis_m], rgb[vis_m], item)
                resurf_drop[mapped] = True
                resurf_chunks.append((item, s_cloth))
                continue
        pm = np.zeros(len(v_base), dtype=bool)
        pm[mapped] = True
        special_mask |= pm
        if item["mode"] == "slung":
            slung_mask |= pm
        parts.append(dict(item, ids_mapped=mapped, mask=pm))

    # Apply any resurfaced draped cloth replacements cleanly and remap existing masks/indices
    if resurf_chunks:
        keep_r = ~resurf_drop
        r_map = np.full(len(v_base), -1, dtype=np.int64)
        r_map[keep_r] = np.arange(int(keep_r.sum()), dtype=np.int64)
        v_kept = v_base[keep_r]
        if arm_ids_R_mapped is not None:
            arm_ids_R_mapped = r_map[arm_ids_R_mapped]
            arm_ids_R_mapped = arm_ids_R_mapped[arm_ids_R_mapped >= 0]
        if arm_ids_L_mapped is not None:
            arm_ids_L_mapped = r_map[arm_ids_L_mapped]
            arm_ids_L_mapped = arm_ids_L_mapped[arm_ids_L_mapped >= 0]
        extra_v = [s_cloth for _, s_cloth in resurf_chunks]
        v_base = np.concatenate([v_kept, *extra_v])
        p, cov, rgb, op = se.unpack(v_base, *frame)
        vis = op > 0.1
        n_tot = len(v_base)
        special_mask = np.zeros(n_tot, dtype=bool)
        slung_mask = np.zeros(n_tot, dtype=bool)
        for pt_item in parts:
            m_new = r_map[pt_item["ids_mapped"]]
            m_new = m_new[m_new >= 0]
            pm = np.zeros(n_tot, dtype=bool)
            pm[m_new] = True
            pt_item["ids_mapped"] = m_new
            pt_item["mask"] = pm
            special_mask |= pm
            if pt_item["mode"] == "slung":
                slung_mask |= pm
        offset = len(v_kept)
        for item, s_cloth in resurf_chunks:
            m_new = np.arange(offset, offset + len(s_cloth), dtype=np.int64)
            offset += len(s_cloth)
            pm = np.zeros(n_tot, dtype=bool)
            pm[m_new] = True
            special_mask |= pm
            parts.append(dict(item, ids_mapped=m_new, mask=pm, resurfaced=True))
        # Preserve original order so parent references (e.g. brush_pocket -> part_skirt_ring_L) stay valid
        order_names = [it["name"] for it in raw_parts]
        parts.sort(key=lambda d: order_names.index(d["name"]))

    # 3. Layer 0: Skeleton from front-2D measured joints + pure body-core median depth (excluding draped capes/coats & slung props!)
    body_core_pure = vis & (~special_mask)
    body_core_vis = vis & (~slung_mask)
    if not body_core_vis.any():
        body_core_vis = vis
    # Scale-free pixel unit derived from measured visible character height (1.0 at 300px height)
    h_px = float(np.percentile(p[vis, 1], 99.5) - np.percentile(p[vis, 1], 0.5)) if vis.any() else float(np.ptp(p[:, 1]))
    h_px = max(h_px, 1.0)
    px_unit = max(h_px / 300.0, 0.25)

    def resolve_joint(pt, r=None):
        if r is None:
            r = 16.0 * px_unit
        arr = [float(x) for x in pt]
        if len(arr) == 3:
            return arr
        se.check(len(arr) == 2, "joint must be [x, y] or [x, y, z]")
        x0, y0 = arr
        in_r = np.hypot(p[:, 0] - x0, p[:, 1] - y0) <= r
        m_pure = body_core_pure & in_r
        if m_pure.sum() >= 8:
            z0 = float(np.median(p[m_pure, 2]))
        else:
            m = body_core_vis & in_r
            z0 = float(np.median(p[m, 2])) if m.sum() >= 8 else float(np.median(p[body_core_vis, 2]))
        return [x0, y0, z0]

    j_in = plan["joints"]
    for req in REQUIRED_JOINTS:
        se.check(req in j_in, f"missing required joint: {req}")

    parent_map = {
        "pelvis": None, "chest": "pelvis", "neck": "chest", "head": "neck",
        "shoulder_R": "chest", "elbow_R": "shoulder_R",
        "shoulder_L": "chest", "elbow_L": "shoulder_L",
        "hip_R": "pelvis", "knee_R": "hip_R",
        "hip_L": "pelvis", "knee_L": "hip_L",
    }
    bones = {name: {"parent": parent_map[name], "pos": resolve_joint(j_in[name])} for name in REQUIRED_JOINTS}

    # 4. Auto-generate secondary cage bones & diagnostics for each part
    core_pts = p[vis & (~special_mask)]
    if not len(core_pts):
        core_pts = p[vis]
    cages = []
    for part in parts:
        par = part["parent"]
        se.check(par in bones, f"unknown parent bone {par!r} for part {part['name']}")
        part_pts = p[part["mask"] & vis] if (part["mask"] & vis).any() else p[part["mask"]]
        diag = classify_attachment(part_pts, core_pts, contact_thresh=10.0 * px_unit)
        bname = f"part_{part['name']}"
        if part["mode"] == "draped" and bool(part.get("split_lr", True)):
            hinge_y = float(part.get("hinge_y", part_pts[:, 1].min()))
            z_h = float(np.percentile(part_pts[:, 2], 70))
            cx_ref = float(plan.get("center_x", bones["pelvis"]["pos"][0]))
            x_r = float(np.percentile(part_pts[:, 0], 25))
            x_l = float(np.percentile(part_pts[:, 0], 75))
            bname_r, bname_l = f"{bname}_R", f"{bname}_L"
            bones[bname_r] = {"parent": par, "pos": [x_r, hinge_y, z_h]}
            bones[bname_l] = {"parent": par, "pos": [x_l, hinge_y, z_h]}
            # Also keep central alias bone pointing to pelvis so child parts can parent to either _L, _R, or base
            bones[bname] = {"parent": par, "pos": [cx_ref, hinge_y, z_h]}
            part["bone_name"] = bname
            part["bone_name_R"] = bname_r
            part["bone_name_L"] = bname_l
            part["anchor_pos"] = [cx_ref, hinge_y, z_h]
            cages.append(dict(
                name=part["name"], bone=bname, bone_R=bname_r, bone_L=bname_l,
                parent=par, mode="draped", split_lr=True,
                count=int(len(part["ids_mapped"])), anchor=part["anchor_pos"], diagnostics=diag,
            ))
        else:
            if "anchor" in part:
                anchor = [float(x) for x in part["anchor"]]
            elif part["mode"] == "draped":
                hinge_y = float(part.get("hinge_y", part_pts[:, 1].min()))
                anchor = [float(np.median(part_pts[:, 0])), hinge_y, float(np.percentile(part_pts[:, 2], 70))]
            elif part["mode"] == "cinched":
                # Pin cinched parts (ribbons/belts) near their upper knot closest to parent core
                y_cut = float(np.percentile(part_pts[:, 1], 30))
                top_pts = part_pts[part_pts[:, 1] <= y_cut]
                if len(top_pts) >= 2:
                    d_top, _ = cKDTree(core_pts).query(top_pts, k=1)
                    anchor = top_pts[int(np.argmin(d_top))].tolist()
                else:
                    anchor = diag["anchor"]
            else:
                anchor = diag["anchor"]
            bones[bname] = {"parent": par, "pos": anchor}
            part["bone_name"] = bname
            part["anchor_pos"] = anchor
            cages.append(dict(
                name=part["name"],
                bone=bname,
                parent=par,
                mode=part["mode"],
                count=int(len(part["ids_mapped"])),
                anchor=anchor,
                diagnostics=diag,
            ))

    # 5. Layer 1: Body Core weights with strict region barriers
    bone_names = list(bones.keys())
    bidx = {name: i for i, name in enumerate(bone_names)}
    W = np.zeros((len(v_base), len(bone_names)), float)

    cx = float(plan.get("center_x", bones["pelvis"]["pos"][0]))
    reg = plan.get("regions", {})
    ch_y_ref = bones["chest"]["pos"][1]
    nk_y_ref = bones["neck"]["pos"][1]
    hip_y_ref = 0.5 * (bones["hip_R"]["pos"][1] + bones["hip_L"]["pos"][1])
    kn_y_ref = 0.5 * (bones["knee_R"]["pos"][1] + bones["knee_L"]["pos"][1])
    head_y = float(reg.get("head_y", nk_y_ref + 0.10 * max(ch_y_ref - nk_y_ref, 1.0)))
    arm_x_R = float(reg.get("arm_x_R", bones["shoulder_R"]["pos"][0]))
    arm_x_L = float(reg.get("arm_x_L", bones["shoulder_L"]["pos"][0]))
    arm_y0, arm_y1 = [float(x) for x in reg.get(
        "arm_y_range",
        [bones["shoulder_R"]["pos"][1] - 0.15 * max(ch_y_ref - nk_y_ref, 1.0), hip_y_ref + 0.5 * max(kn_y_ref - hip_y_ref, 1.0)],
    )]
    leg_y = float(reg.get("leg_y", hip_y_ref - 0.10 * max(kn_y_ref - hip_y_ref, 1.0)))

    # Measure neck_top (chin/face bottom) directly from face_box or 3D neck constriction — zero fixed ratios!
    face_box = plan.get("eyes", {}).get("face_box")
    if face_box is not None and len(face_box) == 4:
        neck_top = min(head_y, float(face_box[3]))
    else:
        # Measure narrowest 3D horizontal neck pinch between head bone and chest bone
        hd_y = bones["head"]["pos"][1]
        ys_probe = np.linspace(hd_y + 0.35 * max(head_y - hd_y, 1.0), head_y, 9)
        best_w, best_y = float("inf"), head_y
        for ya, yb in zip(ys_probe[:-1], ys_probe[1:]):
            mp = body_core_vis & (p[:, 1] >= ya) & (p[:, 1] < yb)
            if mp.sum() >= 12:
                wx = float(np.percentile(p[mp, 0], 92) - np.percentile(p[mp, 0], 8))
                if wx < best_w:
                    best_w, best_y = wx, 0.5 * (ya + yb)
        neck_top = min(head_y, best_y)

    is_core = ~special_mask
    # Head / neck: 100% rigid skull above measured neck_top (chin); smooth blend only in [neck_top, head_y]
    m_head = is_core & (p[:, 1] < head_y)
    nk_span = head_y - neck_top
    if nk_span > 1e-3:
        t_nk = smoothstep((p[m_head, 1] - neck_top) / nk_span)
    else:
        t_nk = np.zeros(int(m_head.sum()), float)
    W[m_head, bidx["head"]] = 1.0 - t_nk
    W[m_head, bidx["neck"]] = t_nk * 0.6
    W[m_head, bidx["chest"]] = t_nk * 0.4

    # Arms (strictly separated from torso via explicit arm_ids, 2D polygon cut-plane, or box)
    # Project along the actual 2D shoulder->elbow bone axis so BOTH T-pose and A-pose sleeves bend cleanly
    # without lengthwise tearing between inner and outer sleeve surfaces!
    sh_R_xy = np.asarray(bones["shoulder_R"]["pos"][:2], float)
    el_R_xy = np.asarray(bones["elbow_R"]["pos"][:2], float)
    if arm_ids_R_mapped is not None:
        m_arm_R = np.zeros(len(v_base), dtype=bool)
        m_arm_R[arm_ids_R_mapped] = True
        m_arm_R &= is_core & (~m_head)
    elif "arm_poly_R" in reg:
        m_arm_R = is_core & (~m_head) & point_in_poly(p[:, :2], reg["arm_poly_R"])
    else:
        m_arm_R = is_core & (~m_head) & (p[:, 1] >= arm_y0) & (p[:, 1] <= arm_y1) & (p[:, 0] < arm_x_R)
    min_span = 4.0 * px_unit
    v_arm_R = el_R_xy - sh_R_xy
    L_arm_R = max(float(np.linalg.norm(v_arm_R)), min_span)
    u_arm_R = v_arm_R / L_arm_R
    s_R = (p[m_arm_R, :2] - sh_R_xy) @ u_arm_R
    t_sh_R = smoothstep((s_R + 0.12 * L_arm_R) / max(0.32 * L_arm_R, min_span))
    t_el_R = smoothstep((s_R - 0.80 * L_arm_R) / max(0.48 * L_arm_R, min_span))
    W[m_arm_R, bidx["chest"]] = 1.0 - t_sh_R
    W[m_arm_R, bidx["shoulder_R"]] = t_sh_R * (1.0 - t_el_R)
    W[m_arm_R, bidx["elbow_R"]] = t_sh_R * t_el_R

    sh_L_xy = np.asarray(bones["shoulder_L"]["pos"][:2], float)
    el_L_xy = np.asarray(bones["elbow_L"]["pos"][:2], float)
    if arm_ids_L_mapped is not None:
        m_arm_L = np.zeros(len(v_base), dtype=bool)
        m_arm_L[arm_ids_L_mapped] = True
        m_arm_L &= is_core & (~m_head)
    elif "arm_poly_L" in reg:
        m_arm_L = is_core & (~m_head) & point_in_poly(p[:, :2], reg["arm_poly_L"])
    else:
        m_arm_L = is_core & (~m_head) & (p[:, 1] >= arm_y0) & (p[:, 1] <= arm_y1) & (p[:, 0] > arm_x_L)
    v_arm_L = el_L_xy - sh_L_xy
    L_arm_L = max(float(np.linalg.norm(v_arm_L)), min_span)
    u_arm_L = v_arm_L / L_arm_L
    s_L = (p[m_arm_L, :2] - sh_L_xy) @ u_arm_L
    t_sh_L = smoothstep((s_L + 0.12 * L_arm_L) / max(0.32 * L_arm_L, min_span))
    t_el_L = smoothstep((s_L - 0.80 * L_arm_L) / max(0.48 * L_arm_L, min_span))
    W[m_arm_L, bidx["chest"]] = 1.0 - t_sh_L
    W[m_arm_L, bidx["shoulder_L"]] = t_sh_L * (1.0 - t_el_L)
    W[m_arm_L, bidx["elbow_L"]] = t_sh_L * t_el_L

    # Legs (strict L/R barrier at center_x)
    kn_R_y, kn_L_y = bones["knee_R"]["pos"][1], bones["knee_L"]["pos"][1]
    leg_blend = max((kn_R_y - leg_y) * 0.28, min_span)
    m_leg_R = is_core & (~m_head) & (~m_arm_R) & (p[:, 1] > leg_y) & (p[:, 0] < cx)
    t_hR = smoothstep((p[m_leg_R, 1] - leg_y) / leg_blend)
    t_kR = smoothstep((p[m_leg_R, 1] - (kn_R_y - leg_blend * 0.5)) / leg_blend)
    W[m_leg_R, bidx["pelvis"]] = 1.0 - t_hR
    W[m_leg_R, bidx["hip_R"]] = t_hR * (1.0 - t_kR)
    W[m_leg_R, bidx["knee_R"]] = t_hR * t_kR

    m_leg_L = is_core & (~m_head) & (~m_arm_L) & (p[:, 1] > leg_y) & (p[:, 0] >= cx)
    t_hL = smoothstep((p[m_leg_L, 1] - leg_y) / leg_blend)
    t_kL = smoothstep((p[m_leg_L, 1] - (kn_L_y - leg_blend * 0.5)) / leg_blend)
    W[m_leg_L, bidx["pelvis"]] = 1.0 - t_hL
    W[m_leg_L, bidx["hip_L"]] = t_hL * (1.0 - t_kL)
    W[m_leg_L, bidx["knee_L"]] = t_hL * t_kL

    # Torso center
    m_torso = is_core & (~m_head) & (~m_arm_R) & (~m_arm_L) & (~m_leg_R) & (~m_leg_L)
    ch_y, pel_y = bones["chest"]["pos"][1], bones["pelvis"]["pos"][1]
    t_tor = smoothstep((p[m_torso, 1] - ch_y) / max(pel_y - ch_y, min_span))
    W[m_torso, bidx["chest"]] = 1.0 - t_tor
    W[m_torso, bidx["pelvis"]] = t_tor

    # 6. Assign Layer 2 & 3 part weights by attachment mode
    for part in parts:
        pm = part["mask"]
        par_i = bidx[part["parent"]]
        part_i = bidx[part["bone_name"]]
        mode = part["mode"]
        pts_p = p[pm]
        anchor = np.array(part["anchor_pos"], float)
        if mode == "slung":
            # 100% rigid prop cage: zero distortion
            W[pm, part_i] = 1.0
        elif mode == "draped":
            hinge_y = float(part.get("hinge_y", anchor[1]))
            span_y = float(part.get("blend_span", max(pts_p[:, 1].max() - hinge_y, 4.0) * 0.6))
            t = smoothstep((pts_p[:, 1] - hinge_y) / max(span_y, 1e-3))
            if "bone_name_R" in part:
                # Smooth L/R flexible cloth cage: left side follows left leg, right side follows right leg
                half_w = max(float(np.ptp(pts_p[:, 0])) * 0.35, 8.0)
                lr_t = smoothstep((pts_p[:, 0] - (cx - half_w)) / (2.0 * half_w))
                W[pm, par_i] = 1.0 - t
                W[pm, bidx[part["bone_name_R"]]] = t * (1.0 - lr_t)
                W[pm, bidx[part["bone_name_L"]]] = t * lr_t
            else:
                W[pm, par_i] = 1.0 - t
                W[pm, part_i] = t
        elif mode == "cinched":
            dist = np.linalg.norm(pts_p - anchor, axis=1)
            max_d = max(float(np.percentile(dist, 95)), 1.0)
            t = smoothstep(dist / max_d)
            W[pm, par_i] = 1.0 - t
            W[pm, part_i] = t
        elif mode == "rooted":
            dist = np.linalg.norm(pts_p - anchor, axis=1)
            max_d = max(float(np.percentile(dist, 95)), 1.0)
            max_tip = float(part.get("max_tip_weight", 0.65))
            t = max_tip * smoothstep(dist / max_d)
            W[pm, par_i] = 1.0 - t
            W[pm, part_i] = t

    # 7. Screened-Harmonic Laplacian diffusion over 3D kNN graph (eliminates hard coordinate seam cracks!)
    cinched_mask = np.zeros(len(v_base), dtype=bool)
    draped_mask = np.zeros(len(v_base), dtype=bool)
    draped_id = np.zeros(len(v_base), dtype=np.int32)
    draped_idx_counter = 0
    for part in parts:
        if part["mode"] == "cinched":
            cinched_mask |= part["mask"]
        elif part["mode"] == "draped":
            draped_idx_counter += 1
            pm = part["mask"]
            draped_mask |= pm
            anchor = np.array(part["anchor_pos"], float)
            hinge_y = float(part.get("hinge_y", anchor[1]))
            pts_p = p[pm]
            span_y = float(part.get("blend_span", max(pts_p[:, 1].max() - hinge_y, 4.0) * 0.6)) if len(pts_p) else 4.0
            # Keep hinge attachment band continuous with parent, but isolate free-hanging cloth below hinge
            free_hang = pm & (p[:, 1] > hinge_y + 0.15 * max(span_y, 1.0))
            draped_id[free_hang] = draped_idx_counter
    draped_free_mask = draped_id > 0
    if bool(plan.get("harmonic_weights", True)) and len(p) > 20:
        free_mask = (~slung_mask) & (~cinched_mask)
        W = solve_harmonic_weights(
            p, W, free_mask, m_arm_R, m_arm_L, bones, cx, leg_y,
            neck_top=neck_top,
            draped_id=draped_id,
            max_edge=float(plan.get("harmonic_max_edge", 14.0 * px_unit)),
            px_unit=px_unit,
        )

    # 8. Optional occlusion-backing patches (inner thigh / behind-apron shorts so stepping legs never expose hollow shell)
    backing_specs = plan.get("backing_patches", [])
    if backing_specs:
        back_chunks = []
        back_weights = []
        for bspec in backing_specs:
            bname = bspec["bone"]
            se.check(bname in bidx, f"unknown bone {bname!r} in backing_patches")
            s_patch = make_backing_patch(v_base.dtype, frame, bspec)
            back_chunks.append(s_patch)
            wb = np.zeros((len(s_patch), len(bone_names)), float)
            wb[:, bidx[bname]] = 1.0
            back_weights.append(wb)
        v_back = np.concatenate(back_chunks)
        v_base = np.concatenate([v_base, v_back])
        p, cov, rgb, op = se.unpack(v_base, *frame)
        W = np.vstack([W, *back_weights])
        slung_mask = np.concatenate([slung_mask, np.zeros(len(v_back), dtype=bool)])
        draped_mask = np.concatenate([draped_mask, np.zeros(len(v_back), dtype=bool)])
        draped_free_mask = np.concatenate([draped_free_mask, np.zeros(len(v_back), dtype=bool)])

    wsum = W.sum(axis=1)
    se.check(np.allclose(wsum, 1.0, atol=1e-5), f"unassigned vertices detected: {(np.abs(wsum-1)>1e-5).sum()}")

    # 9. Auto-detect attachment sockets (hand_R, hand_L, etc.) + apply plan["sockets"] overrides
    sockets = {}
    for side, b_sh, b_el, m_arm in [
        ("R", "shoulder_R", "elbow_R", m_arm_R),
        ("L", "shoulder_L", "elbow_L", m_arm_L),
    ]:
        n_m = len(m_arm)
        arm_vis = m_arm & (op[:n_m] > 0.1)
        if arm_vis.sum() >= 6:
            sh_p = np.array(bones[b_sh]["pos"], float)
            el_p = np.array(bones[b_el]["pos"], float)
            arm_pts = p[:n_m][arm_vis]
            d_sh = np.linalg.norm(arm_pts - sh_p, axis=1)
            # Distal 15% of arm points = glove / hand tip
            tip_pts = arm_pts[d_sh >= np.percentile(d_sh, 85)]
            palm_pos = tip_pts.mean(axis=0)
            # Nudge slightly inward toward elbow so grip sits inside palm center rather than fingertip edge
            palm_pos = palm_pos * 0.85 + el_p * 0.15
            grip_rad = float(np.median(np.linalg.norm(tip_pts - palm_pos, axis=1)))
        else:
            sh_p = np.array(bones[b_sh]["pos"], float)
            el_p = np.array(bones[b_el]["pos"], float)
            palm_pos = el_p + (el_p - sh_p) * 0.85
            grip_rad = 6.0
        M_v1_tmp = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], float)
        fa_px = palm_pos - el_p
        fa_v1 = M_v1_tmp @ fa_px
        fa_norm = float(np.linalg.norm(fa_v1))
        fa_v1 = (fa_v1 / fa_norm) if fa_norm > 1e-6 else np.array([0.0, 0.0, -1.0], float)
        sockets[f"hand_{side}"] = {
            "parent": b_el,
            "pos": [round(float(v), 2) for v in palm_pos],
            "grip_radius": round(grip_rad, 2),
            "forearm_v1": [round(float(v), 4) for v in fa_v1],
            "euler_v1": [0.0, 0.0, 0.0],
        }
    for sname, sspec in plan.get("sockets", {}).items():
        par = sspec["parent"]
        se.check(par in bones, f"unknown parent bone {par!r} for socket {sname}")
        sockets[sname] = {
            "parent": par,
            "pos": resolve_joint(sspec["pos"]),
            "grip_radius": float(sspec.get("grip_radius", 6.0)),
            "euler_v1": [float(x) for x in sspec.get("euler_v1", [0.0, 0.0, 0.0])],
        }

    # Precompute v1 Z-up normalization parameters for consistent runtime socket evaluation
    vis_all = op > 0.1
    y_top = float(np.percentile(p[vis_all, 1], 0.2)) if vis_all.any() else float(p[:, 1].min())
    y_bot = float(np.percentile(p[vis_all, 1], 99.8)) if vis_all.any() else float(p[:, 1].max())
    s_v1 = 1.0 / max(y_bot - y_top, 1e-6)
    cz_med = float(np.median(p[vis_all, 2])) if vis_all.any() else float(np.median(p[:, 2]))

    # Auto-measure head+hat bounding envelope (for chibi-safe held-prop head clearance)
    m_head_vis = vis_all & (p[:, 1] <= head_y) & (~slung_mask)
    if m_head_vis.sum() >= 16:
        hp = p[m_head_vis]
        hc_px = np.array([cx, float(np.median(hp[:, 1])), float(np.median(hp[:, 2]))], float)
        h_rad_v1 = float(np.percentile(np.abs(hp[:, 0] - cx), 96)) * s_v1
        h_zmin_v1 = (y_bot - float(np.percentile(hp[:, 1], 98))) * s_v1
        h_zmax_v1 = (y_bot - float(np.percentile(hp[:, 1], 2))) * s_v1
    else:
        hc_px = np.array(bones["head"]["pos"], float)
        h_rad_v1, h_zmin_v1, h_zmax_v1 = 0.18, 0.55, 0.98
    head_bounds = dict(
        center_px=[round(float(v), 2) for v in hc_px],
        radius_v1=round(h_rad_v1, 4),
        z_min_v1=round(h_zmin_v1, 4),
        z_max_v1=round(h_zmax_v1, 4),
    )

    return dict(
        v_base=v_base, p=p, cov=cov, rgb=rgb, op=op,
        bones=bones, bone_names=bone_names, weights=W,
        cages=cages, sockets=sockets, head_bounds=head_bounds,
        eye_bundle=eye_bundle, id_files=id_files,
        center_x=cx, leg_y=leg_y, head_y=head_y, neck_top=neck_top,
        face_box=face_box, slung_mask=slung_mask, draped_mask=draped_mask, draped_free_mask=draped_free_mask,
        px_unit=px_unit, h_px=h_px,
        leg_scale=leg_motion_scale(bones, p),
        strain_nbr=build_strain_neighbors(p, slung_mask, px_unit=px_unit),
        v1_norm=dict(scale=s_v1, center_x=cx, center_z=cz_med, y_bottom=y_bot),
    )


def render_cloud(cloud, view, angle):
    p, cov, rgb, alpha = cloud
    size, focus, zoom = view
    r = Rotation.from_euler("y", angle, degrees=True).as_matrix()
    xyz = (p - focus) @ r.T * zoom + (size - 1) / 2
    proj = zoom * r[:2]
    s = proj @ cov @ proj.T + 0.3 * np.eye(2)
    inv = np.linalg.inv(s)
    span = np.ceil(3.5 * np.sqrt(s.diagonal(axis1=1, axis2=2))).astype(int)
    pic = np.full((size, size, 3), 0.93, np.float32)
    axis = np.arange(size)
    for i in xyz[:, 2].argsort():
        if alpha[i] < 1 / 255:
            continue
        x, y, _ = xyz[i]
        w, h = span[i]
        u, t = round(x), round(y)
        a, b = max(0, u - w), min(size, u + w + 1)
        c, d = max(0, t - h), min(size, t + h + 1)
        if b <= a or d <= c:
            continue
        X, Y = axis[a:b] - x, axis[c:d, None] - y
        f, g, j = inv[i].ravel()[[0, 1, 3]]
        weight = alpha[i] * np.exp(-0.5 * (f * X * X + Y * (2 * g * X + j * Y)))
        patch = pic[c:d, a:b]
        patch += (rgb[i] - patch) * weight[:, :, None]
    return Image.fromarray(np.uint8(np.clip(pic, 0, 1) * 255))


def _slerp_mat(R0: np.ndarray, R1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between two 3x3 rotation matrices."""
    t = float(np.clip(t, 0.0, 1.0))
    if t <= 1e-6:
        return R0
    if t >= 1.0 - 1e-6:
        return R1
    R_rel = R0.T @ R1
    rv = Rotation.from_matrix(R_rel).as_rotvec()
    return R0 @ Rotation.from_rotvec(rv * t).as_matrix()


def evaluate_socket_v1(
    rig: dict, rots: dict, socket_name: str,
    char_pos=(0.0, 0.0, 0.0), char_yaw_deg: float = 0.0, wrist_euler=(0.0, 0.0, 0.0),
    v1_norm: dict | None = None,
    twist_free: bool = False,
    upright_blend: float = 0.0,
):
    """Evaluate a named socket's world-space (pos_w, R_w) in Z-up, -Y-forward meters.

    Hold orientation modes:
      - default (twist_free=False, upright_blend=0.0): rigid attachment to parent bone frame.
      - twist_free=True: strips forearm roll; builds an orthonormal palm frame in the character's
        vertical swing plane from the posed forearm vector (+Z = thumb/handle, -Y = strike forward).
      - upright_blend in (0, 1]: blends toward an upright world frame (+Z up) so swords/torches/mugs
        stay naturally upright even when mocap/Kimodo forearms roll.
    """
    se.check(socket_name in rig.get("sockets", {}), f"unknown socket: {socket_name!r}")
    sock = rig["sockets"][socket_name]
    bmaps = fk_transforms(rig["bones"], rots)
    R_b, t_b, _ = bmaps[sock["parent"]]
    p_px = np.asarray(sock["pos"], float) @ R_b.T + t_b

    norm = v1_norm if v1_norm is not None else rig["v1_norm"]
    s_v1 = float(norm["scale"])
    cx = float(norm["center_x"])
    cz = float(norm["center_z"])
    y_bot = float(norm["y_bottom"])
    M_v1 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], float)

    pos_v1 = np.array([(p_px[0] - cx) * s_v1, -(p_px[2] - cz) * s_v1, (y_bot - p_px[1]) * s_v1], float)
    R_b_v1 = M_v1 @ R_b @ M_v1.T
    R_rest = Rotation.from_euler("xyz", sock.get("euler_v1", [0.0, 0.0, 0.0]), degrees=True).as_matrix()
    R_wrist = Rotation.from_euler("xyz", wrist_euler, degrees=True).as_matrix()
    R_cw = Rotation.from_euler("z", char_yaw_deg, degrees=True).as_matrix()

    pos_w = pos_v1 @ R_cw.T + np.asarray(char_pos, float)

    if twist_free:
        fa_rest = np.asarray(sock.get("forearm_v1", [0.0, 0.0, -1.0]), float)
        fa_w = R_cw @ R_b_v1 @ fa_rest
        x_axis = R_cw @ np.array([1.0, 0.0, 0.0])
        z_axis = np.cross(fa_w, x_axis)
        zn = float(np.linalg.norm(z_axis))
        if zn < 1e-5:
            z_axis = np.array([0.0, 0.0, 1.0])
        else:
            z_axis /= zn
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= max(float(np.linalg.norm(y_axis)), 1e-8)
        R_palm = np.column_stack([x_axis, y_axis, z_axis])
        R_hand = R_palm @ R_rest @ R_wrist
    else:
        R_hand = R_cw @ R_b_v1 @ R_rest @ R_wrist

    if upright_blend > 0.0:
        R_up = R_cw @ R_rest @ R_wrist
        R_w = _slerp_mat(R_hand, R_up, upright_blend)
    else:
        R_w = R_hand
    return pos_w, R_w


def attach_prop_to_socket(
    prop_tuple, rig: dict, rots: dict, socket_name: str,
    char_pos=(0.0, 0.0, 0.0), char_yaw_deg: float = 0.0,
    grip_origin=(0.0, 0.0, 0.0), grip_euler=(0.0, 0.0, 0.0),
    wrist_euler=(0.0, 0.0, 0.0), scale_mul: float = 1.0, v1_norm: dict | None = None,
    twist_free: bool = False, upright_blend: float = 0.0,
):
    """Rigidly attach a Z-up prop tuple (xyz, rgb, op, sc, R) to a character socket."""
    pos_w, R_w = evaluate_socket_v1(
        rig, rots, socket_name, char_pos=char_pos, char_yaw_deg=char_yaw_deg,
        wrist_euler=wrist_euler, v1_norm=v1_norm,
        twist_free=twist_free, upright_blend=upright_blend,
    )
    xyz, rgb, op, sc, R_p = prop_tuple
    R_grip = Rotation.from_euler("xyz", grip_euler, degrees=True).as_matrix()
    R_tot = R_w @ R_grip.T
    xyz_local = (xyz - np.asarray(grip_origin, float)) * scale_mul
    xyz_w = xyz_local @ R_tot.T + pos_w
    R_out = R_tot[None, :, :] @ R_p
    return xyz_w, rgb.copy(), op.copy(), sc * scale_mul, R_out


def apply_head_clearance(
    rig: dict, rots: dict, socket_name: str,
    prop_length_m: float = 0.45,
    margin_m: float = 0.06,
    wrist_euler=(0.0, 0.0, 0.0),
    twist_free: bool = False,
    upright_blend: float = 0.0,
    v1_norm: dict | None = None,
):
    """Keep a held prop segment (socket -> tip) clear of the character's head+hat envelope.

    Smoothly adjusts the arm's shoulder abduction toward maximum lateral reach, dampens inward
    elbow fold / head roll into the prop side, and adds subtle outward wrist tilt so big-headed
    chibi characters never clip held swords/tools into their hat brim or face.
    """
    adj = {k: list(v) for k, v in rots.items()}
    w_eul = [float(x) for x in wrist_euler]
    is_L = socket_name.endswith("_L")
    sign = 1.0 if is_L else -1.0
    sh_bone = "shoulder_L" if is_L else "shoulder_R"
    el_bone = "elbow_L" if is_L else "elbow_R"

    hb = rig.get("head_bounds", {"center_px": rig["bones"]["head"]["pos"], "radius_v1": 0.22, "z_min_v1": 0.55, "z_max_v1": 0.98})
    norm = v1_norm if v1_norm is not None else rig["v1_norm"]
    s_v1, cx, cz, y_bot = float(norm["scale"]), float(norm["center_x"]), float(norm["center_z"]), float(norm["y_bottom"])
    req_r = float(hb["radius_v1"]) + float(margin_m)

    # Iteratively nudge shoulder outward toward max lateral reach (~±82 deg) & tilt blade outward if intruding
    for _ in range(5):
        bmaps = fk_transforms(rig["bones"], adj)
        R_h, t_h, _ = bmaps["head"]
        hc_px = np.asarray(hb["center_px"], float) @ R_h.T + t_h
        hc_v1 = np.array([(hc_px[0] - cx) * s_v1, -(hc_px[2] - cz) * s_v1, (y_bot - hc_px[1]) * s_v1], float)

        p_hand, R_hand = evaluate_socket_v1(
            rig, adj, socket_name, wrist_euler=w_eul, v1_norm=norm,
            twist_free=twist_free, upright_blend=upright_blend,
        )
        # Sample 7 points along the held prop segment (grip -> tip)
        ts = np.linspace(0.0, 1.0, 7)[:, None]
        seg = p_hand[None, :] + ts * (R_hand @ np.array([0.0, 0.0, prop_length_m]))[None, :]
        # Check points whose vertical Z overlaps the head+hat band
        in_z = (seg[:, 2] >= float(hb["z_min_v1"]) - 0.05) & (seg[:, 2] <= float(hb["z_max_v1"]) + 0.12)
        if not in_z.any():
            break
        lat_clear = sign * (seg[in_z, 0] - hc_v1[0])
        min_clear = float(lat_clear.min())
        pen = req_r - min_clear
        if pen <= 0.002:
            break

        # 1. Move shoulder Z toward max outward horizontal reach (-82 for L, +82 for R) and straighten inward elbow fold
        sh_r = adj.get(sh_bone, [0.0, 0.0, 0.0])
        target_z = -82.0 if is_L else 82.0
        sh_r[2] = float(sh_r[2] + np.clip(target_z - sh_r[2], -18.0, 18.0) * min(1.0, pen / 0.08))
        # Dampen inward shoulder Y yaw (which brings hand across chest toward head)
        sh_r[1] = float(sh_r[1] * 0.65)
        adj[sh_bone] = sh_r

        el_r = adj.get(el_bone, [0.0, 0.0, 0.0])
        el_r[1] = float(el_r[1] * 0.6)
        el_r[2] = float(el_r[2] * 0.7)
        adj[el_bone] = el_r

        # 2. Gently dampen chest/head lateral roll toward the held-prop side if leaning into the blade
        for tb in ("chest", "head"):
            if tb in adj and sign * adj[tb][2] < 0.0:
                adj[tb][2] = float(adj[tb][2] * 0.72)

        # 3. Add outward wrist Y-tilt (positive tilts +Z blade toward +X for L; negative toward -X for R)
        w_eul[1] = float(np.clip(w_eul[1] + sign * min(10.0, pen * 85.0), -38.0, 38.0))

    return adj, tuple(w_eul)


def compose_pose_cloud(
    rig: dict, frame, front_rgb, rots: dict,
    gaze=(0.0, 0.0), blink_R=0.0, blink_L=0.0,
    blink_style_R="neutral", blink_style_L="neutral",
    mouth_open: float = 1.0,
    hide_parts=None,
):
    bmaps = fk_transforms(rig["bones"], rots)
    p_def, cov_def = apply_dqs(
        rig["p"], rig["cov"], rig["bone_names"], rig["weights"], bmaps,
        strain_nbr=rig.get("strain_nbr"), max_stretch=1.35,
    )
    op_base = rig["op"]
    if hide_parts:
        hide_set = {str(nm) for nm in hide_parts}
        hide_mask = np.zeros(len(op_base), dtype=bool)
        # Match by rigid part bone weight (accepts either "rod_orb" or "part_rod_orb")
        bnames = rig["bone_names"]
        W_mat = rig["weights"]
        for nm in hide_set:
            for cand in (nm, f"part_{nm}"):
                if cand in bnames:
                    hide_mask |= (W_mat[:, bnames.index(cand)] > 0.25)
        for cage in rig.get("cages", []):
            cname = str(cage.get("name", ""))
            if cname in hide_set or f"part_{cname}" in hide_set:
                c_ids = cage.get("ids")
                if c_ids is not None and len(c_ids):
                    hide_mask[np.asarray(c_ids, dtype=int)] = True
        if hide_mask.any():
            op_base = op_base.copy()
            op_base[hide_mask] = 0.0
    if rig["eye_bundle"] is None:
        return (p_def, cov_def, rig["rgb"], op_base)
    eb = rig["eye_bundle"]
    eye_parts = []
    for sp in eb["specs"]:
        is_r = "R" in sp["name"]
        bl = blink_R if is_r else blink_L
        st = blink_style_R if is_r else blink_style_L
        s_bg, s_iris, s_lid = se.build_eye_layers(
            rig["v_base"].dtype, frame, front_rgb, eb["surf_fn"], sp, gaze=gaze, blink=bl, blink_style=st,
        )
        eye_parts.extend([s_bg, s_iris, s_lid])
    if eb.get("mouth_spec") is not None:
        eye_parts.append(se.build_mouth_layer(
            rig["v_base"].dtype, frame, front_rgb, eb["surf_fn"], eb["mouth_spec"], mouth_open=mouth_open,
        ))
    v_eyes = np.concatenate(eye_parts)
    pe, cove, rgbe, ope = se.unpack(v_eyes, *frame)
    R_h, t_h, _ = bmaps["head"]
    pe_def = pe @ R_h.T + t_h
    cove_def = R_h @ cove @ R_h.T
    return (
        np.vstack([p_def, pe_def]),
        np.concatenate([cov_def, cove_def], axis=0),
        np.vstack([rig["rgb"], rgbe]),
        np.concatenate([op_base, ope]),
    )


def diagnose_rig(rig: dict) -> dict:
    """Render-free geometric self-check across test poses: detects seam tearing, rigid drift, and leg cross-bleed."""
    p = rig["p"]
    W = rig["weights"]
    vis_idx = np.where(rig["op"] > 0.1)[0]
    rng = np.random.default_rng(0)
    sample_idx = rng.choice(vis_idx, size=min(4000, len(vis_idx)), replace=False) if len(vis_idx) > 4000 else vis_idx
    p_s = p[sample_idx]
    dom_s = np.argmax(W[sample_idx], axis=1)

    # Build close rest-pose neighbor pairs (< 5.0 * px_unit) within non-slung points that share similar rest proximity
    u = float(rig.get("px_unit", 1.0))
    tree = cKDTree(p_s)
    k = min(5, len(p_s))
    d0, nbr = tree.query(p_s, k=k)
    src_i = np.repeat(np.arange(len(p_s)), k - 1)
    dst_i = nbr[:, 1:].ravel()
    rest_d = d0[:, 1:].ravel()
    valid_pair = (rest_d > 0.5 * u) & (rest_d < 5.0 * u)
    src_i, dst_i, rest_d = src_i[valid_pair], dst_i[valid_pair], rest_d[valid_pair]

    # Leg cross-bleed check
    bidx = {name: i for i, name in enumerate(rig["bone_names"])}
    leg_y, cx = rig.get("leg_y", 250.0 * u), rig["center_x"]
    m_rleg = (p[:, 1] > leg_y + 12.0 * u) & (p[:, 0] < cx - 2.0 * u) & (~rig.get("slung_mask", np.zeros(len(p), bool)))
    m_lleg = (p[:, 1] > leg_y + 12.0 * u) & (p[:, 0] > cx + 2.0 * u) & (~rig.get("slung_mask", np.zeros(len(p), bool)))
    cross_bleed = 0.0
    if m_rleg.any():
        cross_bleed = max(cross_bleed, float(W[m_rleg, bidx["hip_L"]].max() + W[m_rleg, bidx["knee_L"]].max()))
    if m_lleg.any():
        cross_bleed = max(cross_bleed, float(W[m_lleg, bidx["hip_R"]].max() + W[m_lleg, bidx["knee_R"]].max()))

    ls = rig.get("leg_scale", 1.0)
    test_poses = {
        "walk_step": {
            "pelvis": [0, 5, 0], "chest": [2, -7, 0], "shoulder_R": [-20, 0, 6], "shoulder_L": [18, 0, -6],
            "hip_L": [-24 * ls, 0, 0], "knee_L": [15 * ls, 0, 0], "hip_R": [20 * ls, 0, 0], "knee_R": [12 * ls, 0, 0],
        },
        "arms_up": {
            "chest": [-4, 0, 0], "shoulder_R": [0, 0, 56], "elbow_R": [0, 0, 14],
            "shoulder_L": [0, 0, -56], "elbow_L": [0, 0, -14],
        },
        "twist_bow": {"chest": [-16, 16, 0], "head": [-8, -10, 0]},
        "bow_deep": {"pelvis": [-22, 0, 0], "chest": [-28, 0, 0], "head": [-10, 0, 0]},
    }

    pose_reports = {}
    max_rigid_drift = 0.0
    for pname, brots in test_poses.items():
        rots = default_secondary_rots(rig, brots)
        bmaps = fk_transforms(rig["bones"], rots)
        p_def, _ = apply_dqs(p, rig["cov"], rig["bone_names"], W, bmaps)
        p_def_s = p_def[sample_idx]
        if len(src_i):
            def_d = np.linalg.norm(p_def_s[src_i] - p_def_s[dst_i], axis=1)
            stretch = def_d / rest_d
            # Flag severe tearing: rest neighbors pulled apart by >3x and >12 * px_unit
            tears = (stretch > 3.0) & (def_d > 12.0 * u)
            tear_ratio = float(tears.mean())
            worst_pos = p_s[src_i[int(np.argmax(def_d))]].round(1).tolist() if tears.any() else None
            pose_reports[pname] = dict(
                tear_pairs=int(tears.sum()),
                tear_ratio=round(tear_ratio, 5),
                max_stretch_px=round(float(def_d.max()), 2),
                worst_rest_xyz=worst_pos,
            )
        else:
            pose_reports[pname] = dict(tear_pairs=0, tear_ratio=0.0, max_stretch_px=0.0, worst_rest_xyz=None)

        # Verify rigid slung parts have zero internal distortion
        for c in rig["cages"]:
            if c["mode"] == "slung":
                bi = bidx[c["bone"]]
                idx_c = np.where(W[:, bi] > 0.999)[0]
                if len(idx_c) >= 2:
                    a, b = idx_c[0], idx_c[-1]
                    drift = abs(float(np.linalg.norm(p_def[a] - p_def[b]) - np.linalg.norm(p[a] - p[b])))
                    max_rigid_drift = max(max_rigid_drift, drift)

    # Face rigidity check (ensures neck/chest weights never bleed up into the face/chin)
    face_head_w_min = 1.0
    fb = rig.get("face_box")
    if fb is not None and len(fb) == 4 and "head" in bidx:
        fx0, fy0, fx1, fy1 = [float(x) for x in fb]
        m_face = (
            (rig["op"] > 0.1) & (~rig.get("slung_mask", np.zeros(len(p), bool)))
            & (p[:, 0] >= fx0) & (p[:, 0] <= fx1) & (p[:, 1] >= fy0) & (p[:, 1] <= fy1)
        )
        if m_face.any():
            face_head_w_min = float(np.percentile(W[m_face, bidx["head"]], 2))

    # Anatomical joint sanity check (flags shoulder below chest or inverted elbow/shoulder)
    joint_warnings = []
    bones = rig["bones"]
    if all(k in bones for k in ("neck", "chest", "pelvis", "shoulder_R", "shoulder_L", "elbow_R", "elbow_L")):
        nk_y = float(bones["neck"]["pos"][1])
        ch_y = float(bones["chest"]["pos"][1])
        pv_y = float(bones["pelvis"]["pos"][1])
        torso_h = max(pv_y - nk_y, 1.0)
        for side, sh_k, el_k in [("R", "shoulder_R", "elbow_R"), ("L", "shoulder_L", "elbow_L")]:
            sy = float(bones[sh_k]["pos"][1])
            ey = float(bones[el_k]["pos"][1])
            if sy < nk_y - 0.05 * torso_h or sy > ch_y + 0.18 * torso_h:
                joint_warnings.append(f"{sh_k}.y={sy:.1f} outside anatomical [neck={nk_y:.1f}..chest+18%={ch_y + 0.18 * torso_h:.1f}]")
            if ey <= sy + 0.05 * torso_h:
                joint_warnings.append(f"{el_k}.y={ey:.1f} not below {sh_k}.y={sy:.1f}")

    weight_warnings = []
    W_diag = rig["weights"]
    bidx_diag = {n: i for i, n in enumerate(rig["bone_names"])}
    for req_b in ("shoulder_R", "elbow_R", "shoulder_L", "elbow_L", "hip_R", "knee_R", "hip_L", "knee_L"):
        if req_b in bidx_diag:
            w_col = W_diag[:, bidx_diag[req_b]]
            n_act = int((w_col > 0.25).sum())
            w_mx = float(w_col.max()) if len(w_col) else 0.0
            if n_act < 10 or w_mx < 0.35:
                weight_warnings.append(f"{req_b} lost weights (n>0.25={n_act}, max={w_mx:.3f})")

    worst_tear_ratio = max((r["tear_ratio"] for r in pose_reports.values()), default=0.0)
    return dict(
        passed=(
            worst_tear_ratio < 0.02
            and max_rigid_drift < 1e-3
            and cross_bleed < 1e-3
            and face_head_w_min >= 0.95
            and len(weight_warnings) == 0
        ),
        worst_tear_ratio=round(worst_tear_ratio, 5),
        max_rigid_drift=round(max_rigid_drift, 6),
        leg_cross_bleed=round(cross_bleed, 6),
        face_head_weight_min=round(face_head_w_min, 4),
        joint_warnings=joint_warnings,
        weight_warnings=weight_warnings,
        poses=pose_reports,
    )


def auto_repair_weights(rig: dict) -> dict:
    """Render-free automatic weight & splat repair driven by test-pose geometry:
    1. Glove/arm-tip stragglers (color-guarded) transferred to arm neighbors.
    2. Center-seam cloth splits in walk_step smoothly bridged across center_x.
    3. Pose-driven seam healing: same-color torn pairs get pinpoint weight blending + midpoint bridge splats.
    4. Pose-driven floater pruning: non-rigid splats that become isolated in mid-air during poses are pruned from rest.
    """
    p = rig["p"]
    W = rig["weights"]
    bidx = {name: i for i, name in enumerate(rig["bone_names"])}
    slung_mask = rig.get("slung_mask", np.zeros(len(p), dtype=bool))
    draped_mask = rig.get("draped_mask", np.zeros(len(p), dtype=bool))
    draped_free_mask = rig.get("draped_free_mask", np.zeros(len(p), dtype=bool))
    u = float(rig.get("px_unit", 1.0))
    cx = rig["center_x"]
    leg_y = rig.get("leg_y", 250.0 * u)

    before_diag = diagnose_rig(rig)
    repaired_arm = 0
    repaired_seam = 0
    smoothed_seam_pairs = 0
    bridged_splats = 0
    pruned_floaters = 0

    ls = rig.get("leg_scale", 1.0)
    pose_up = default_secondary_rots(rig, {
        "chest": [-4, 0, 0], "shoulder_R": [0, 0, 56], "elbow_R": [0, 0, 14],
        "shoulder_L": [0, 0, -56], "elbow_L": [0, 0, -14],
    })
    pose_walk = default_secondary_rots(rig, {
        "pelvis": [0, 5, 0], "chest": [2, -7, 0], "shoulder_R": [-20, 0, 6], "shoulder_L": [18, 0, -6],
        "hip_L": [-24 * ls, 0, 0], "knee_L": [15 * ls, 0, 0], "hip_R": [20 * ls, 0, 0], "knee_R": [12 * ls, 0, 0],
    })

    # --- Repair 1: Iterative arms-up fingertip stragglers (color-guarded, bounded by elbow X & forearm reach!) ---
    arm_bones = [bidx[n] for n in ("shoulder_R", "elbow_R", "shoulder_L", "elbow_L") if n in bidx]
    # Use elbow lateral distance (not shoulder!) so hip pouches/bags inward of the elbows are NEVER grabbed
    el_dx = min(
        abs(rig["bones"]["elbow_R"]["pos"][0] - cx),
        abs(rig["bones"]["elbow_L"]["pos"][0] - cx),
    )
    arm_cx_min = max(el_dx * 0.92, 24.0 * u)
    # Bound downward propagation by anatomical forearm reach (elbow_y + 1.15 * upper_arm_len) so hip bags are never grabbed
    arm_len_R = float(np.linalg.norm(np.array(rig["bones"]["elbow_R"]["pos"][:2]) - np.array(rig["bones"]["shoulder_R"]["pos"][:2])))
    arm_len_L = float(np.linalg.norm(np.array(rig["bones"]["elbow_L"]["pos"][:2]) - np.array(rig["bones"]["shoulder_L"]["pos"][:2])))
    hand_y_min = min(rig["bones"]["elbow_R"]["pos"][1], rig["bones"]["elbow_L"]["pos"][1])
    hand_y_max = max(
        rig["bones"]["elbow_R"]["pos"][1] + 1.25 * arm_len_R,
        rig["bones"]["elbow_L"]["pos"][1] + 1.25 * arm_len_L,
    )
    for _ in range(3):
        arm_w = W[:, arm_bones].sum(axis=1)
        is_arm = (arm_w > 0.5) & (~slung_mask)
        if is_arm.sum() < 10:
            break
        p_up, _ = apply_dqs(p, rig["cov"], rig["bone_names"], W, fk_transforms(rig["bones"], pose_up))
        arm_idx = np.where(is_arm)[0]
        non_arm_idx = np.where(
            (~is_arm) & (~slung_mask) & (~draped_mask)
            & (p[:, 1] >= hand_y_min)
            & (p[:, 1] <= hand_y_max)
        )[0]
        if not len(non_arm_idx):
            break
        tree_arm = cKDTree(p[arm_idx])
        d_rest, nn = tree_arm.query(p[non_arm_idx], k=1)
        d_pose = np.linalg.norm(p_up[non_arm_idx] - p_up[arm_idx[nn]], axis=1)
        d_rgb = np.linalg.norm(rig["rgb"][non_arm_idx] - rig["rgb"][arm_idx[nn]], axis=1)
        stragglers = (d_rest < 6.5 * u) & (d_pose > 20.0 * u) & (d_rgb < 0.16) & (np.abs(p[non_arm_idx, 0] - cx) > arm_cx_min)
        if not stragglers.any():
            break
        s_idx = non_arm_idx[stragglers]
        W[s_idx] = W[arm_idx[nn[stragglers]]]
        repaired_arm += int(len(s_idx))

    # Pass 1b: Also catch dark 2D ink-outline splats clinging directly to glove/arm tips (which fail d_rgb < 0.16)
    arm_w = W[:, arm_bones].sum(axis=1)
    is_arm = (arm_w > 0.5) & (~slung_mask)
    if is_arm.sum() >= 10:
        p_up, _ = apply_dqs(p, rig["cov"], rig["bone_names"], W, fk_transforms(rig["bones"], pose_up))
        arm_idx = np.where(is_arm)[0]
        non_arm_idx = np.where(
            (~is_arm) & (~slung_mask) & (~draped_mask)
            & (p[:, 1] >= hand_y_min)
            & (p[:, 1] <= hand_y_max)
        )[0]
        if len(non_arm_idx):
            d_rest, nn = cKDTree(p[arm_idx]).query(p[non_arm_idx], k=1)
            d_pose = np.linalg.norm(p_up[non_arm_idx] - p_up[arm_idx[nn]], axis=1)
            luma_na = 0.299 * rig["rgb"][non_arm_idx, 0] + 0.587 * rig["rgb"][non_arm_idx, 1] + 0.114 * rig["rgb"][non_arm_idx, 2]
            dark_outline = (d_rest < 4.5 * u) & (d_pose > 20.0 * u) & (luma_na < 0.42) & (np.abs(p[non_arm_idx, 0] - cx) > arm_cx_min)
            if dark_outline.any():
                s_idx = non_arm_idx[dark_outline]
                W[s_idx] = W[arm_idx[nn[dark_outline]]]
                repaired_arm += int(len(s_idx))

    # --- Repair 2: Walk-step center-seam cloth split (skirt band only, keeping lower legs separated) ---
    p_wk, _ = apply_dqs(p, rig["cov"], rig["bone_names"], W, fk_transforms(rig["bones"], pose_walk))
    band = (~slung_mask) & (p[:, 1] >= leg_y - 16.0 * u) & (p[:, 1] <= leg_y + 10.0 * u)
    left_band = np.where(band & (p[:, 0] >= cx) & (p[:, 0] <= cx + 22.0 * u))[0]
    right_band = np.where(band & (p[:, 0] < cx) & (p[:, 0] >= cx - 22.0 * u))[0]
    if len(left_band) >= 5 and len(right_band) >= 5:
        tree_r = cKDTree(p[right_band])
        d0, nn_r = tree_r.query(p[left_band], k=1)
        d1 = np.linalg.norm(p_wk[left_band] - p_wk[right_band[nn_r]], axis=1)
        split = (d0 < 6.5 * u) & (d1 > 16.0 * u)
        if split.sum() >= 5:
            y_split_max = float(np.percentile(p[left_band[split], 1], 95))
            seam_m = band & (p[:, 1] <= y_split_max + 2.0 * u) & (np.abs(p[:, 0] - cx) <= 26.0 * u)
            seam_idx = np.where(seam_m)[0]
            if len(seam_idx):
                lr = smoothstep((p[seam_idx, 0] - (cx - 24.0 * u)) / (48.0 * u))
                w_pel = np.clip(1.0 - 0.50 * smoothstep((p[seam_idx, 1] - (leg_y - 16.0 * u)) / max(y_split_max - leg_y + 18.0 * u, 8.0 * u)), 0.40, 1.0)
                W[seam_idx] = 0.0
                W[seam_idx, bidx["pelvis"]] = w_pel
                W[seam_idx, bidx["hip_R"]] = (1.0 - w_pel) * (1.0 - lr)
                W[seam_idx, bidx["hip_L"]] = (1.0 - w_pel) * lr
                repaired_seam = int(len(seam_idx))

    # --- Repair 3: Pose-driven seam healing (same-color weight blend + midpoint bridge splats) ---
    free_idx = np.where((~slung_mask) & (rig["op"] > 0.1))[0]
    if len(free_idx) >= 20:
        p_f = p[free_idx]
        rgb_f = rig["rgb"][free_idx]
        tree_f = cKDTree(p_f)
        k_s = min(6, len(free_idx))
        d0_f, nbr_f = tree_f.query(p_f, k=k_s)
        src_l = np.repeat(np.arange(len(free_idx)), k_s - 1)
        dst_l = nbr_f[:, 1:].ravel()
        d_rest_f = d0_f[:, 1:].ravel()
        # Keep unique undirected pairs with close rest distance AND similar color (same garment/skin surface!)
        same_col = np.linalg.norm(rgb_f[src_l] - rgb_f[dst_l], axis=1) < 0.16
        cand = (src_l < dst_l) & (d_rest_f > 0.5 * u) & (d_rest_f < 4.5 * u) & same_col
        src_g, dst_g, dr_g = free_idx[src_l[cand]], free_idx[dst_l[cand]], d_rest_f[cand]

        if len(src_g):
            p_wk, _ = apply_dqs(p, rig["cov"], rig["bone_names"], W, fk_transforms(rig["bones"], pose_walk))
            p_up, _ = apply_dqs(p, rig["cov"], rig["bone_names"], W, fk_transforms(rig["bones"], pose_up))
            dw_wk = np.linalg.norm(p_wk[src_g] - p_wk[dst_g], axis=1)
            dw_up = np.linalg.norm(p_up[src_g] - p_up[dst_g], axis=1)
            d_max = np.maximum(dw_wk, dw_up)
            torn = (d_max > 10.0 * u) & (d_max / dr_g > 2.5)
            # Never blend or bridge across lower leg L/R barrier (y > leg_y + 10 * u)
            # OR across the anatomical arm-vs-torso/pouch barrier below shoulder
            # OR across free-hanging draped cloth vs underlying limbs/torso!
            cross_leg = (p[src_g, 1] > leg_y + 10.0 * u) & (p[dst_g, 1] > leg_y + 10.0 * u) & ((p[src_g, 0] - cx) * (p[dst_g, 0] - cx) < 0)
            sh_y_bar = 0.5 * (rig["bones"]["shoulder_R"]["pos"][1] + rig["bones"]["shoulder_L"]["pos"][1]) + 10.0 * u
            is_arm_now = (W[:, arm_bones].sum(axis=1) > 0.5) if arm_bones else np.zeros(len(p), dtype=bool)
            cross_arm = (is_arm_now[src_g] != is_arm_now[dst_g]) & ((p[src_g, 1] > sh_y_bar) | (p[dst_g, 1] > sh_y_bar))
            cross_draped = draped_free_mask[src_g] != draped_free_mask[dst_g]
            torn &= (~cross_leg) & (~cross_arm) & (~cross_draped)
            if torn.any():
                ti, tj = src_g[torn], dst_g[torn]
                smoothed_seam_pairs = int(len(ti))
                # Step 3a: gentle pinpoint weight average between torn same-color pairs
                W_avg = 0.5 * (W[ti] + W[tj])
                W[ti] = 0.65 * W[ti] + 0.35 * W_avg
                W[tj] = 0.65 * W[tj] + 0.35 * W_avg
                W[ti] /= np.maximum(W[ti].sum(axis=1, keepdims=True), 1e-12)
                W[tj] /= np.maximum(W[tj].sum(axis=1, keepdims=True), 1e-12)

                # Step 3b: re-check after blend and insert midpoint bridge splats for remaining wide cracks (cap 600)
                p_wk2, _ = apply_dqs(p, rig["cov"], rig["bone_names"], W, fk_transforms(rig["bones"], pose_walk))
                p_up2, _ = apply_dqs(p, rig["cov"], rig["bone_names"], W, fk_transforms(rig["bones"], pose_up))
                still_wide = np.maximum(
                    np.linalg.norm(p_wk2[ti] - p_wk2[tj], axis=1),
                    np.linalg.norm(p_up2[ti] - p_up2[tj], axis=1),
                ) > 11.0 * u
                if still_wide.any():
                    bi, bj = ti[still_wide], tj[still_wide]
                    if len(bi) > 600:
                        step = max(1, len(bi) // 600)
                        bi, bj = bi[::step][:600], bj[::step][:600]
                    # Build directional bridge splats elongated slightly along pair axis (i -> j)
                    v_bridge = rig["v_base"][bi].copy()
                    for key in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "scale_0", "scale_1", "scale_2"):
                        v_bridge[key] = 0.5 * (rig["v_base"][key][bi] + rig["v_base"][key][bj])
                    W_bridge = 0.5 * (W[bi] + W[bj])
                    W_bridge /= np.maximum(W_bridge.sum(axis=1, keepdims=True), 1e-12)
                    p_b = 0.5 * (p[bi] + p[bj])
                    cov_b = 0.5 * (rig["cov"][bi] + rig["cov"][bj])
                    u_dir = p[bj] - p[bi]
                    u_dir /= np.maximum(np.linalg.norm(u_dir, axis=1, keepdims=True), 1e-8)
                    S_b = np.eye(3)[None, :, :] + 0.35 * (u_dir[:, :, None] * u_dir[:, None, :])
                    cov_b = S_b @ cov_b @ S_b.transpose(0, 2, 1)
                    rgb_b = 0.5 * (rig["rgb"][bi] + rig["rgb"][bj])
                    op_b = 0.5 * (rig["op"][bi] + rig["op"][bj])
                    rig["v_base"] = np.concatenate([rig["v_base"], v_bridge])
                    rig["p"] = np.vstack([rig["p"], p_b])
                    rig["cov"] = np.concatenate([rig["cov"], cov_b], axis=0)
                    rig["rgb"] = np.vstack([rig["rgb"], rgb_b])
                    rig["op"] = np.concatenate([rig["op"], op_b])
                    rig["weights"] = np.vstack([W, W_bridge])
                    slung_mask = np.concatenate([slung_mask, np.zeros(len(bi), dtype=bool)])
                    rig["slung_mask"] = slung_mask
                    draped_free_mask = np.concatenate([draped_free_mask, draped_free_mask[bi] & draped_free_mask[bj]])
                    rig["draped_free_mask"] = draped_free_mask
                    p, W = rig["p"], rig["weights"]
                    bridged_splats = int(len(bi))

    # --- Repair 4: Pose-driven detached-island rebinding & floater pruning (NO hardcoded point-count cap!) ---
    rebound_island_pts = 0
    pruned_islands = 0
    if len(p) >= 30:
        non_rigid_idx = np.where(~slung_mask)[0]
        if len(non_rigid_idx) >= 30:
            def get_components(pts_sub, radius):
                n_s = len(pts_sub)
                pairs = cKDTree(pts_sub).query_pairs(r=radius, output_type="ndarray")
                if not len(pairs):
                    return 1, np.zeros(n_s, dtype=int), 0
                adj = csr_matrix(
                    (np.ones(len(pairs) * 2), (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
                    shape=(n_s, n_s),
                )
                n_comp, labels = connected_components(adj, directed=False)
                counts = np.bincount(labels)
                return n_comp, labels, int(np.argmax(counts))

            # Derive connected-component radius from measured 3DGS point spacing (not a fixed 5.5*u!)
            d_sp = cKDTree(p[non_rigid_idx]).query(p[non_rigid_idx], k=2)[0][:, 1]
            p90_sp = float(np.percentile(d_sp, 90)) if len(d_sp) else (1.5 * u)
            r_pose = float(np.clip(3.2 * p90_sp, 2.5 * u, 4.8 * u))
            r_rest = r_pose * 1.25

            # Identify which points were part of the main connected body at rest
            _, rest_lbl, rest_main = get_components(p[non_rigid_idx], radius=r_rest)
            rest_in_main = (rest_lbl == rest_main)

            # Protect real moving limbs (e.g. arms swinging cleanly out from under a draped shoulder cape)
            # and large anatomical segments (>2% of cloud) from ever being welded back to torso or pruned!
            limb_bones = [
                bidx[n] for n in ("shoulder_R", "elbow_R", "shoulder_L", "elbow_L", "hip_R", "knee_R", "hip_L", "knee_L")
                if n in bidx
            ]
            max_rebind_island = max(400, int(0.02 * len(p)))

            def is_protected_component(isl_g: np.ndarray) -> bool:
                if len(isl_g) > max_rebind_island:
                    return True
                if limb_bones and len(isl_g) >= 30:
                    if float(W[isl_g][:, limb_bones].sum(axis=1).mean()) > 0.5:
                        return True
                return False

            # Pass 4a: Rebind any torn small straggler island (e.g. left-behind glove/fingertip clump) to its rest-pose neighbor!
            for pose_rots in (pose_up, pose_walk):
                p_pose, _ = apply_dqs(p, rig["cov"], rig["bone_names"], W, fk_transforms(rig["bones"], pose_rots))
                n_c, lbl, main_c = get_components(p_pose[non_rigid_idx], radius=r_pose)
                if n_c <= 1:
                    continue
                detached = (lbl != main_c) & rest_in_main
                if not detached.any():
                    continue
                main_sub = np.where(lbl == main_c)[0]
                if not len(main_sub):
                    continue
                tree_rest_main = cKDTree(p[non_rigid_idx[main_sub]])
                for c_id in np.unique(lbl[detached]):
                    isl_sub = np.where((lbl == c_id) & rest_in_main)[0]
                    if not len(isl_sub):
                        continue
                    isl_g = non_rigid_idx[isl_sub]
                    if is_protected_component(isl_g):
                        continue
                    # Find nearest rest-pose points in the main body that pulled away from this island
                    d_r, nn_m = tree_rest_main.query(p[isl_g], k=1)
                    close_b = d_r <= 12.0 * u
                    if not close_b.any():
                        continue
                    anchor_main = non_rigid_idx[main_sub[nn_m[close_b]]]
                    # Only rebind if the rest-pose neighbor actually moved away in this pose (confirms limb tear!)
                    sep = np.linalg.norm(p_pose[isl_g[close_b]] - p_pose[anchor_main], axis=1)
                    if float(np.median(sep)) > 8.0 * u:
                        # Transfer entire island's weights to the dominant neighbor bone weights at the tear boundary
                        W_target = np.mean(W[anchor_main], axis=0).copy()
                        # Leg-barrier guard: below hip level, never rebind across center_x onto the opposite leg!
                        bnames_l = rig["bone_names"]
                        cx_l = float(rig["center_x"])
                        leg_y_l = min(float(rig["bones"]["hip_R"]["pos"][1]), float(rig["bones"]["hip_L"]["pos"][1]))
                        if float(np.median(p[isl_g, 1])) > leg_y_l:
                            opp_bones = ("hip_L", "knee_L") if float(np.median(p[isl_g, 0])) < cx_l else ("hip_R", "knee_R")
                            for ob in opp_bones:
                                if ob in bnames_l:
                                    W_target[bnames_l.index(ob)] = 0.0
                        w_sum = float(W_target.sum())
                        if w_sum >= 0.20:
                            W_target /= w_sum
                            W[isl_g] = W_target
                            rebound_island_pts += int(len(isl_g))

            # Pass 4b: Prune any remaining truly stray floating specks after rebinding (never prune protected limbs!)
            p_up3, _ = apply_dqs(p, rig["cov"], rig["bone_names"], W, fk_transforms(rig["bones"], pose_up))
            p_wk3, _ = apply_dqs(p, rig["cov"], rig["bone_names"], W, fk_transforms(rig["bones"], pose_walk))
            n_u, up_lbl, up_main = get_components(p_up3[non_rigid_idx], radius=r_pose)
            n_w, wk_lbl, wk_main = get_components(p_wk3[non_rigid_idx], radius=r_pose)

            def unprotected_detached(lbl_arr, main_id):
                det = lbl_arr != main_id
                if not det.any():
                    return det
                out = np.zeros(len(lbl_arr), dtype=bool)
                for cid in np.unique(lbl_arr[det]):
                    sub = np.where(lbl_arr == cid)[0]
                    if not is_protected_component(non_rigid_idx[sub]):
                        out[sub] = True
                return out

            fl_sub = unprotected_detached(up_lbl, up_main) | unprotected_detached(wk_lbl, wk_main) | (~rest_in_main)
            pruned_islands = max(0, n_u - 1) + max(0, n_w - 1)
            floater_mask = np.zeros(len(p), dtype=bool)
            floater_mask[non_rigid_idx[fl_sub]] = True

            n_fl = int(floater_mask.sum())
            max_prune = max(1, int(len(p) * 0.025))
            if n_fl > max_prune:
                # Prioritize most isolated detached points first up to safety cap (2.5% of total points)
                d5_up = cKDTree(p_up3).query(p_up3, k=min(6, len(p)))[0][:, -1]
                d5_wk = cKDTree(p_wk3).query(p_wk3, k=min(6, len(p)))[0][:, -1]
                scores = np.where(floater_mask, np.maximum(d5_up, d5_wk), -1.0)
                top_k = np.argsort(scores)[-max_prune:]
                floater_mask = np.zeros(len(p), dtype=bool)
                floater_mask[top_k] = True
                n_fl = max_prune
            if n_fl > 0:
                keep = ~floater_mask
                rig["v_base"] = rig["v_base"][keep]
                rig["p"] = rig["p"][keep]
                rig["cov"] = rig["cov"][keep]
                rig["rgb"] = rig["rgb"][keep]
                rig["op"] = rig["op"][keep]
                rig["weights"] = rig["weights"][keep]
                rig["slung_mask"] = slung_mask[keep]
                rig["draped_free_mask"] = draped_free_mask[keep]
                pruned_floaters = n_fl

    # Refresh strain neighbors after any bridge additions or floater pruning
    rig["strain_nbr"] = build_strain_neighbors(rig["p"], rig["slung_mask"], px_unit=u)
    after_diag = diagnose_rig(rig)
    return dict(
        repaired_arm_points=repaired_arm,
        repaired_seam_points=repaired_seam,
        smoothed_seam_pairs=smoothed_seam_pairs,
        bridged_seam_splats=bridged_splats,
        rebound_island_points=rebound_island_pts,
        pruned_floaters=pruned_floaters,
        pruned_islands=pruned_islands,
        before_worst_tear_ratio=before_diag["worst_tear_ratio"],
        after_worst_tear_ratio=after_diag["worst_tear_ratio"],
        diagnostics=after_diag,
    )


def default_secondary_rots(rig: dict, base_rots: dict) -> dict:
    """Attach mode-aware secondary motions automatically to part_* bones."""
    rots = dict(base_rots)
    hip_l = rots.get("hip_L", [0])[0]
    hip_r = rots.get("hip_R", [0])[0]
    leg_fwd = min(hip_l, hip_r)  # negative X = forward step
    chest_x = rots.get("chest", [0])[0]
    for c in rig["cages"]:
        b = c["bone"]
        mode = c["mode"]
        if mode == "draped" and c.get("split_lr"):
            # Independent L/R cloth clearance: each side yields smoothly to its own stepping leg!
            if c["bone_L"] not in rots and hip_l < -3.0:
                rots[c["bone_L"]] = [hip_l * 0.45, 0.0, 0.0]
            if c["bone_R"] not in rots and hip_r < -3.0:
                rots[c["bone_R"]] = [hip_r * 0.45, 0.0, 0.0]
            if b not in rots and leg_fwd < -5.0:
                rots[b] = [leg_fwd * 0.30, 0.0, 0.0]
        elif b in rots:
            continue
        elif mode == "draped" and leg_fwd < -5.0:
            rots[b] = [leg_fwd * 0.35, 0.0, 0.0]
        elif mode == "cinched":
            rots[b] = [-leg_fwd * 0.40 - chest_x * 0.30, 0.0, 0.0]
        elif mode == "rooted":
            rots[b] = [-chest_x * 0.30, 0.0, 0.0]
    return rots


def export_v1_package(out_dir: Path, rig: dict, frame, front_rgb, meta_extra: dict):
    """Export Z-up, -Y-forward, height=1.0, Z_min=0 v1/ compatible package."""
    v1_dir = out_dir / "v1"
    v1_dir.mkdir(parents=True, exist_ok=True)
    eyes_dir = v1_dir / "eyes"

    # Build neutral eye splats and merge into master
    v_base = rig["v_base"]
    eye_chunks = []
    if rig["eye_bundle"] is not None:
        eyes_dir.mkdir(exist_ok=True)
        eb = rig["eye_bundle"]
        PlyData([PlyElement.describe(v_base, "vertex")], text=False).write(str(eyes_dir / "base_no_eyes.ply"))
        for sp in eb["specs"]:
            s_bg, s_iris, s_lid = se.build_eye_layers(v_base.dtype, frame, front_rgb, eb["surf_fn"], sp)
            PlyData([PlyElement.describe(s_bg, "vertex")], text=False).write(str(eyes_dir / f"{sp['name']}_bg.ply"))
            PlyData([PlyElement.describe(s_iris, "vertex")], text=False).write(str(eyes_dir / f"{sp['name']}_iris.ply"))
            PlyData([PlyElement.describe(s_lid, "vertex")], text=False).write(str(eyes_dir / f"{sp['name']}_lid.ply"))
            eye_chunks.extend([s_bg, s_iris, s_lid])
        if eb.get("mouth_spec") is not None:
            s_mouth = se.build_mouth_layer(v_base.dtype, frame, front_rgb, eb["surf_fn"], eb["mouth_spec"], mouth_open=1.0)
            PlyData([PlyElement.describe(s_mouth, "vertex")], text=False).write(str(eyes_dir / "mouth.ply"))
            eye_chunks.append(s_mouth)

    v_master_reg = np.concatenate([v_base, *eye_chunks]) if eye_chunks else v_base.copy()
    p_m, cov_m, rgb_m, op_m = se.unpack(v_master_reg, *frame)

    # Extend weights for eye splats (100% rigid on head bone)
    W_master = rig["weights"]
    if eye_chunks:
        n_eye = sum(len(c) for c in eye_chunks)
        W_eye = np.zeros((n_eye, len(rig["bone_names"])), float)
        W_eye[:, rig["bone_names"].index("head")] = 1.0
        W_master = np.vstack([W_master, W_eye])

    # Normalize to v1 Z-up, -Y-forward, height=1.0, Z_min=0, body center X=0
    vis = op_m > 0.1
    y_top, y_bot = float(np.percentile(p_m[vis, 1], 0.2)), float(np.percentile(p_m[vis, 1], 99.8))
    h_px = max(y_bot - y_top, 1e-6)
    s_v1 = 1.0 / h_px
    cx = rig["center_x"]
    cz = float(np.median(p_m[vis, 2]))

    # Linear map from front-pixel (x right, y down, z camera) -> v1 (x right, y back, z up)
    M = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], float)
    def to_v1_pos(pts):
        return np.column_stack([(pts[:, 0] - cx) * s_v1, -(pts[:, 2] - cz) * s_v1, (y_bot - pts[:, 1]) * s_v1])

    p_v1 = to_v1_pos(p_m)
    cov_v1 = (s_v1 ** 2) * (M @ cov_m @ M.T)

    # Pack into v1 master.ply (identity basis, scale=1, origin=0)
    v_v1 = v_master_reg.copy()
    se.pack(v_v1, slice(None), p_v1, cov_v1, np.eye(3), 1.0, np.zeros(3))
    PlyData([PlyElement.describe(v_v1, "vertex")], text=False).write(str(v1_dir / "master.ply"))

    # Export rig_skeleton.json in v1 Z-up coordinates (including attachment sockets)
    skel_bones = {}
    for name, b in rig["bones"].items():
        pos_v1 = to_v1_pos(np.array([b["pos"]], float))[0].tolist()
        skel_bones[name] = {"parent": b["parent"], "head": [round(x, 5) for x in pos_v1]}
    skel_sockets = {}
    for sname, s in rig.get("sockets", {}).items():
        spos_v1 = to_v1_pos(np.array([s["pos"]], float))[0].tolist()
        skel_sockets[sname] = {
            "parent": s["parent"],
            "pos": [round(x, 5) for x in spos_v1],
            "grip_radius": round(float(s.get("grip_radius", 6.0)) * s_v1, 5),
            "forearm_v1": [round(float(x), 4) for x in s.get("forearm_v1", [0.0, 0.0, -1.0])],
            "euler_v1": [round(float(x), 3) for x in s.get("euler_v1", [0.0, 0.0, 0.0])],
        }
    (v1_dir / "rig_skeleton.json").write_text(
        json.dumps({"coordinate_system": "Z-up, -Y-forward", "bones": skel_bones, "sockets": skel_sockets}, indent=2),
        encoding="utf-8",
    )

    # Export compact skin_weights.npz
    np.savez_compressed(
        v1_dir / "skin_weights.npz",
        bone_names=np.array(rig["bone_names"]),
        weights=W_master.astype(np.float32),
    )

    # Export cages.json and meta.json
    (v1_dir / "cages.json").write_text(json.dumps({"cages": rig["cages"]}, indent=2), encoding="utf-8")
    meta = dict(
        schema="gs-rig-v3/v1-compat",
        points=int(len(v_v1)),
        bones=len(rig["bone_names"]),
        cages=len(rig["cages"]),
        surface_eyes=rig["eye_bundle"] is not None,
        normalization=dict(scale=s_v1, center_x=cx, center_z=cz, y_bottom=y_bot),
        master_sha256=sha256(v1_dir / "master.ply"),
        id_files=rig["id_files"],
        **meta_extra,
    )
    (v1_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return v1_dir


def render_test_movie(out_mp4: Path, rig: dict, frame, front_rgb, frames: int = 96, size: int = 384, fps: int = 10):
    """Render a full 360-degree turntable test movie cycling through gaze, walk, twist/bow, arms-up, and wink/blink."""
    import imageio_ffmpeg

    p = rig["p"]
    vis = rig["op"] > 0.1
    focus = np.array([
        0.5 * (p[vis, 0].min() + p[vis, 0].max()),
        0.5 * (p[vis, 1].min() + p[vis, 1].max()),
        float(np.median(p[vis, 2])),
    ])
    span = float(max(np.ptp(p[vis, 0]), np.ptp(p[vis, 1])) * 1.30)
    view = (size, focus, size / span)

    enc = imageio_ffmpeg.write_frames(
        str(out_mp4), (size, size + 24), fps=fps, codec="libx264",
        pix_fmt_out="yuv420p", macro_block_size=2, output_params=["-movflags", "+faststart"]
    )
    enc.send(None)
    try:
        for i in range(frames):
            u = i / max(frames, 1)  # 0..1 full 360 deg orbit
            yaw = 360.0 * u
            base_rots = {}
            gaze = (0.0, 0.0)
            bl_r, bl_l = 0.0, 0.0
            m_open = 1.0

            if u < 0.12:
                # Phase 1: Neutral + gaze check
                v = u / 0.12
                label = "idle + gaze"
                gaze = (3.5 * float(rig.get("px_unit", 1.0)) * np.sin(2.0 * np.pi * v), 0.0)
                base_rots = {"head": [4.0 * np.sin(np.pi * v), 6.0 * np.sin(2.0 * np.pi * v), 0.0]}
            elif u < 0.48:
                # Phase 2: Walk cycle scaled to character leg proportions
                v = (u - 0.12) / 0.36
                label = "walk cycle"
                ls = rig.get("leg_scale", 1.0)
                env = np.sin(np.pi * np.clip(v * 5.0, 0.0, 0.5)) * np.sin(np.pi * np.clip((1.0 - v) * 5.0, 0.0, 0.5))
                ph = v * 2.0 * np.pi * 2.5
                s = np.sin(ph) * env
                base_rots = {
                    "pelvis":     [0.0, 5.0 * s, 0.0],
                    "chest":      [0.0, -7.0 * s, 0.0],
                    "head":       [0.0, 4.0 * s, 0.0],
                    "shoulder_R": [-20.0 * s, 0.0, 6.0 * env],
                    "elbow_R":    [-12.0 * max(s, 0.0), 0.0, 0.0],
                    "shoulder_L": [20.0 * s, 0.0, -6.0 * env],
                    "elbow_L":    [-12.0 * max(-s, 0.0), 0.0, 0.0],
                    "hip_L":      [-24.0 * ls * s, 0.0, 0.0],
                    "knee_L":     [16.0 * ls * max(s, 0.0), 0.0, 0.0],
                    "hip_R":      [24.0 * ls * s, 0.0, 0.0],
                    "knee_R":     [16.0 * ls * max(-s, 0.0), 0.0, 0.0],
                }
            elif u < 0.72:
                # Phase 3: Torso twist + bow/lean (back & opposite side check)
                v = (u - 0.48) / 0.24
                label = "twist + bow"
                env = np.sin(np.pi * v)
                tw = np.sin(2.0 * np.pi * v)
                base_rots = {
                    "chest":      [-16.0 * env, 16.0 * tw, 0.0],
                    "head":       [-8.0 * env, -10.0 * tw, 0.0],
                    "shoulder_R": [10.0 * env, 0.0, 12.0 * env],
                    "shoulder_L": [10.0 * env, 0.0, -12.0 * env],
                }
            elif u < 0.88:
                # Phase 4: Arms up (checks armpit / waist pouch / brush pocket isolation)
                v = (u - 0.72) / 0.16
                label = "arms up"
                env = np.sin(np.pi * v)
                base_rots = {
                    "chest":      [6.0 * env, 0.0, 0.0],
                    "head":       [4.0 * env, 0.0, 4.0 * env],
                    "shoulder_R": [0.0, 0.0, 50.0 * env],
                    "elbow_R":    [0.0, 0.0, 14.0 * env],
                    "shoulder_L": [0.0, 0.0, -50.0 * env],
                    "elbow_L":    [0.0, 0.0, -14.0 * env],
                }
            else:
                # Phase 5: Return to front + wink & full blink
                v = (u - 0.88) / 0.12
                label = "wink + blink"
                env = np.sin(np.pi * v)
                base_rots = {"head": [4.0 * env, 0.0, -5.0 * env]}
                if v < 0.5:
                    bl_l = float(np.sin(np.pi * (v / 0.5)))
                    m_open = 1.0 - 0.5 * bl_l
                else:
                    bl_r = bl_l = float(np.sin(np.pi * ((v - 0.5) / 0.5)))
                    m_open = 1.0 - bl_r

            rots = default_secondary_rots(rig, base_rots)
            cloud = compose_pose_cloud(rig, frame, front_rgb, rots, gaze=gaze, blink_R=bl_r, blink_L=bl_l, mouth_open=m_open)
            frame_img = Image.new("RGB", (size, size + 24), "#203342")
            ImageDraw.Draw(frame_img).text((8, 5), f"{label}  /  {yaw:5.1f} deg", fill="white")
            frame_img.paste(render_cloud(cloud, view, yaw), (0, 24))
            enc.send(frame_img.tobytes())
    finally:
        enc.close()
    with out_mp4.open("rb") as f:
        se.check(f.read(8)[4:] == b"ftyp", "MP4 encoding failed")
