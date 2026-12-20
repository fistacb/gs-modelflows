"""Refit visible DC colours on explicitly registered facial patches of a static v3 model."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image, ImageDraw
from plyfile import PlyData
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize

from splat import DC, SH, render, unpack

ANGLES = (0, -45, 45, -90, 90)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def vec(a, n):
    a = np.asarray(a, float)
    require(a.shape == (n,) and np.isfinite(a).all(), f"expected {n} finite coordinates")
    return a


def box(a):
    x, y, u, v = vec(a, 4)
    require(x < u and y < v, "empty box")
    return np.array([x, y]), np.array([u, v])


def masks(cfg, cloud, ref, grid, zoom):
    p, cov, _, op = cloud
    # Conservatively protect overlapping projected splats, not just centres.
    protected = np.zeros(len(p), bool)
    half = (np.ceil(3.5 * np.sqrt(cov.diagonal(axis1=1, axis2=2)[:, :2] * zoom**2 + .3)) + 1) / zoom
    for bounds in cfg.get("protect", []):
        lo, hi = box(bounds)
        protected |= ((p[:, :2] + half >= lo) & (p[:, :2] - half <= hi)).all(axis=1)
    for bounds in cfg.get("lock_centers", []):
        lo, hi = box(bounds)
        protected |= ((p[:, :2] >= lo) & (p[:, :2] <= hi)).all(axis=1)
    z0, z1 = vec(cfg["depth"], 2)
    require(z0 < z1, "depth must be [far, near]")
    pool = (p[:, 2] >= z0) & (p[:, 2] <= z1) & (op >= 1/255) & ~protected
    owner = np.full(len(p), -1)
    target = np.zeros((*grid.shape[:2], 3))
    label = np.full(grid.shape[:2], -1)
    notes = []
    for i, patch in enumerate(cfg["patches"]):
        require(set(patch) - {"strength"} == {"part", "model", "front", "confirmed"}, "invalid patch fields")
        strength = float(patch.get("strength", 1))
        require(0 < strength <= 1, "strength must be in (0, 1]")
        note = {"part": patch["part"], "status": "unconfirmed", "strength": strength}
        notes.append(note)
        if patch["confirmed"] is not True:
            continue
        lo, hi = box(patch["model"])
        a, b = box(patch["front"])
        scale = (b - a) / (hi - lo)
        require((lo >= grid[0, 0]).all() and (hi <= grid[-1, -1]).all(), "patch outside camera")
        if (scale < .65).any() or (scale > 1.5).any() or (a < 0).any() or (b >= ref.shape[1::-1]).any():
            note["status"] = "unsafe scale or source bounds"
            continue

        def inside(xy):
            return np.sum(((2 * xy - hi - lo) / (hi - lo))**2, axis=-1) <= 1

        m = inside(grid)
        ids = inside(p[:, :2]) & pool
        require(np.all(label[m] < 0) and np.all(owner[ids] < 0), "patches must be disjoint")
        xy = a + (grid[m] - lo) * scale
        samples = np.column_stack([map_coordinates(channel, xy.T[::-1], order=1)
                                   for channel in ref.transpose(2, 0, 1)])
        if len(xy) < 9 or samples[:, 3].min() < .95:
            note["status"] = "insufficient opaque reference"
            continue
        owner[ids] = i
        label[m] = i
        target[m] = samples[:, :3]
        note["status"] = "pending visibility"
    return owner, protected, label, target, notes


def fit(cloud, views, candidates, owner, label, target, notes, zoom, focus):
    """Fit bounded RGB deltas; penalise spill, oblique and profile changes."""
    base, alpha, w = views[0]
    colors = cloud[2][candidates]
    delta = np.zeros_like(colors)
    if not len(candidates):
        return delta
    total = np.asarray(w.sum(axis=0)).ravel()
    peak = w.max(axis=0).toarray().ravel()
    side = np.maximum(*(np.asarray(views[a][2].sum(axis=0)).ravel() for a in (-90, 90)))
    enabled = np.zeros(len(candidates), bool)
    mask = np.zeros_like(label, bool)
    for i, note in enumerate(notes):
        region = label == i
        if not region.any():
            continue
        if np.mean(alpha[region] > .95) < .95:
            note["status"] = "insufficient model coverage"
            continue
        # Reject gross palette mismatch even with a claimed registration.
        if np.max(np.abs(np.median(target[region] - base[region], axis=0))) > .25:
            note["status"] = "inconsistent median colour"
            continue
        mass = np.asarray(w[region.ravel()].sum(axis=0)).ravel()
        valid = ((owner[candidates] == i) & (peak >= .01) & (mass >= .82 * total)
                 & (side <= 12 * mass))
        note["visible"] = int(valid.sum())
        if not valid.any():
            note["status"] = "no local visible contributors"
            continue
        enabled |= valid
        mask |= region
        note["status"] = "fitted"
    if not enabled.any():
        return delta

    # Quadratic inverse compositing with fixed transmittance. No side texture.
    front = w[:, enabled]
    target = np.where(mask[:, :, None], target, 0)
    residual = np.where(mask[:, :, None], target - base, 0).reshape(-1, 3)
    # Give sparse ink/highlight samples a voice alongside the larger skin area.
    cost = np.full(mask.shape, 5.)
    for i in np.unique(label[mask]):
        region = label == i
        distance = np.abs(target[region] - np.median(target[region], axis=0)).mean(axis=1)
        cost[region] = 1 + 2 * np.minimum(1, distance / .18)
    cost = cost.reshape(-1, 1)
    gram = front.T @ front.multiply(cost)
    apparent = np.zeros((front.shape[1], 1))
    for ang in ANGLES[1:]:
        other = views[ang][2][:, enabled]
        gram += (.11 if abs(ang) == 90 else .05) * (other.T @ other)
        apparent = np.maximum(apparent, np.asarray(other.sum(axis=0)).T)
    rhs = front.T @ (cost * residual)
    # Overlapping layers are poorly conditioned: unrestricted least squares
    # can alternate dark/light DCs that only cancel at exactly one yaw.
    # Anchor each visible contributor to its own footprint's reference colour.
    area = front.T @ mask.ravel().astype(float)
    anchor = (front.T @ target.reshape(-1, 3)) / area[:, None]
    # A point visible mainly around an occluder can have an annular weight
    # map. Include its registered centre to avoid fitting a dark halo.
    xy = (cloud[0][candidates[enabled], :2] - focus[:2]) * zoom + (len(label)-1)/2
    center = np.column_stack([map_coordinates(c, xy.T[::-1], order=1)
                              for c in target.transpose(2, 0, 1)])
    support = map_coordinates(mask.astype(float), xy.T[::-1], order=1)
    interior = support > .999
    anchor[interior] = .25 * anchor[interior] + .75 * center[interior]
    prior = .50 * np.minimum(zoom**2, area[:, None]) + .65 * np.minimum(apparent, 12 * area[:, None])
    rhs += prior * (anchor - colors[enabled])
    ridge = .006 * zoom**2 + prior

    def objective(x):
        d = x.reshape(-1, 3)
        hd = gram @ d + ridge * d
        return np.sum((.5 * hd - rhs) * d), (hd - rhs).ravel()

    c = colors[enabled].ravel()
    bounds = np.stack([np.maximum(-c, -.75), np.minimum(1 - c, .75)], axis=1)
    sol = minimize(objective, np.zeros_like(c), jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 300, "ftol": 1e-10})
    require(sol.success, f"fit failed: {sol.message}")
    delta[enabled] = sol.x.reshape(-1, 3)
    for i, note in enumerate(notes):
        delta[owner[candidates] == i] *= note["strength"]
    delta[np.max(np.abs(delta), axis=1) < 1/255] = 0
    return delta


def compare(out, before, after, label, target, notes):
    size = len(label)
    sheet = Image.new("RGB", (len(ANGLES)*size, 2*(size+24)), "#203342")
    draw = ImageDraw.Draw(sheet)
    stats = {}
    for j, angle in enumerate(ANGLES):
        img, alpha, _ = before[angle]
        new, new_alpha, _ = after[angle]
        require(np.array_equal(alpha, new_alpha), "coverage changed")
        diff = np.abs(new - img) * 255
        stats[angle] = dict(alpha_changed=0, max_rgb=float(diff.max()),
                            pixels_over_2=int((diff.max(axis=2) > 2).sum()))
        for row, (name, pic) in enumerate([("BEFORE", img), ("AFTER", new)]):
            xy = j * size, row * (size+24)
            draw.text((xy[0]+8, xy[1]+5), f"{name}   /   {angle:+d} deg", fill="white")
            sheet.paste(Image.fromarray(np.uint8(np.clip(pic, 0, 1)*255)), (xy[0], xy[1]+24))
        if angle == 0:
            stats[angle]["max_outside_masks"] = float(diff[label < 0].max(initial=0))
            for i, note in enumerate(notes):
                m = label == i
                if m.any():
                    note["mae_255"] = [float(np.abs(x[m]-target[m]).mean()*255) for x in (img, new)]
    sheet.save(out/"compare.png")
    return stats


def process(src, out, config):
    start = time.perf_counter()
    require(not out.exists(), "output directory already exists")
    cfg = read(config)
    require(set(cfg) <= {"qa_hash", "focus", "span", "size", "depth", "patches", "protect", "lock_centers"},
            "unknown config field")
    require(cfg["qa_hash"] == sha(src/"qa.json"), "qa_hash mismatch")
    qa = read(src/"qa.json")
    name = qa["run"]["front"]
    require(Path(name).name == name and name.startswith("front."), "invalid front name")
    require(sha(src/name) == qa["run"]["source_hash"], "front hash mismatch")
    src_ply = src/"final.ply"
    require(sha(src_ply) == qa["final_hash"], "final_hash mismatch")
    ref = np.asarray(Image.open(src/name).convert("RGBA"), float) / 255
    mesh = PlyData.read(src_ply, mmap=False)
    v = mesh["vertex"].data
    require(len(mesh.elements) == 1 and not mesh.text and len(v)
            and not any(k.startswith("f_rest_") for k in v.dtype.names)
            and all(v.dtype[k].kind == "f" for k in DC), "expected static binary DC-only PLY")
    cloud = unpack(v, qa)
    focus = vec(cfg["focus"], 3)
    size, span = cfg.get("size", 384), float(cfg["span"])
    require(isinstance(size, int) and 64 <= size <= 1024 and 0 < span < np.inf, "invalid camera")
    zoom = size/span
    axis = (np.arange(size) - (size-1)/2)/zoom
    grid = np.stack(np.meshgrid(axis, axis), axis=-1) + focus[:2]
    owner, protected, label, target, notes = masks(cfg, cloud, ref, grid, zoom)
    candidates = np.flatnonzero(owner >= 0)
    before = {a: render(cloud, focus, zoom, size, a, candidates) for a in ANGLES}
    delta = fit(cloud, before, candidates, owner, label, target, notes, zoom, focus)
    active = np.any(delta != 0, axis=1)
    changed = candidates[active]
    updated = cloud[2][changed] + delta[active]
    orig = v.copy()
    for i, key in enumerate(DC):
        v[key][changed] = (updated[:, i] - .5) / SH
    out.mkdir(parents=True, exist_ok=False)
    if len(changed):
        mesh.write(out/"final.ply")
    else:
        shutil.copyfile(src_ply, out/"final.ply")
    saved = PlyData.read(out/"final.ply")["vertex"].data
    require(saved.dtype == orig.dtype and len(saved) == len(orig), "vertex schema changed")
    actual = np.flatnonzero(saved.view(f"V{saved.itemsize}") != orig.view(f"V{orig.itemsize}"))
    require(np.array_equal(actual, changed) and not protected[actual].any()
            and all(saved[k].tobytes() == orig[k].tobytes() for k in orig.dtype.names if k not in DC),
            "unexpected attribute or ID change")
    final = unpack(saved, qa)
    after = {a: render(final, focus, zoom, size, a, np.array([], int)) for a in ANGLES}
    stats = compare(out, before, after, label, target, notes)
    for i, note in enumerate(notes):
        note["changed"] = int((owner[changed] == i).sum())
        if note["status"] == "pending visibility":
            note["status"] = "no candidates"
    result_hash = sha(out/"final.ply")
    stage = dict(stage="face-detail", before=len(v), after=len(saved), changed=len(changed),
                 input_hash=qa["final_hash"], config_hash=sha(config), sha256=result_hash)
    qa["final_hash"] = result_hash
    qa.setdefault("stages", []).append(stage)
    qa["review"] = "pending visual review of compare.png and re-rig"
    shutil.copyfile(src/name, out/name)
    shutil.copyfile(config, out/"detail.json")
    write(out/"qa.json", qa)
    report = dict(stage, patches=notes, views=stats, changed_ids=changed.tolist(),
                  protected=int(protected.sum()), protected_changed=0, other_attributes_changed=0,
                  review="pending" if len(changed) else "unchanged",
                  elapsed_s=round(time.perf_counter()-start, 3))
    write(out/"report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "changed_ids"}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("v3_dir", type=Path, help="static final.ply, qa.json and front image")
    ap.add_argument("out", type=Path, help="new output directory")
    ap.add_argument("--config", required=True, type=Path, help="measured detail.json")
    args = ap.parse_args()
    try:
        process(args.v3_dir, args.out, args.config)
    except (KeyError, ValueError, OSError, TypeError) as exc:
        ap.error(str(exc))
