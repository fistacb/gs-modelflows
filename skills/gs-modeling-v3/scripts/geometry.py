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


def align(v, frame, cfg, frozen=()):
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
    return out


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
