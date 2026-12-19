#!/usr/bin/env python3
"""Measure how flat a character's face is: depth profile of the front skin surface of a PLY.

The face looks toward -Y (Z up). Splats in a box around the face (from the design landmarks:
eye and chin heights, eye spacing) are binned on an X/Z grid; per cell the front surface is
where the opacity accumulated front to back reaches --hit-alpha, and its colour decides whether the cell is
skin (Lab distance to the cheek colour). All numbers are in % of the face width (face_w, the
same as measure_face_contour.py: design face width just below the eyes), positive = further
back (away from the viewer).

    nose_pct      nose tip in front of the cheeks (x = +-0.3 face_w) on the nose row
    chin_pct      chin tip (front-most centre point just above the model's chin) in front of the
                  mid-face cheeks
    wrap_pct      how far the cheek falls back at x = +-0.3 / 0.4 / 0.45 face_w on the
                  mid-face row, relative to the face centre column of the same row
    eye_pct       eye centres behind the nose bridge on the eye row
    depth_ratio   front-to-back depth of the skin face (nose tip to the deepest skin cell
                  within +-0.5 face_w) over face_w

    python scripts/measure_face_depth.py --ply 03_body/body.ply \
        --design-landmarks 01_input/landmarks.json --face-w-json qa/face_contour.json \
        --out-json qa/face_depth.json --out-png qa/face_depth.png

Measurement only; nothing is moved.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ply_io import read_ply  # noqa: E402
from measure_face_contour import rgb_to_lab  # noqa: E402

SH0 = 0.28209479177387814


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ply", required=True)
    ap.add_argument("--design-landmarks", required=True)
    ap.add_argument("--face-w-json", default=None, help="measure_face_contour.py json (summary.face_w)")
    ap.add_argument("--face-w", type=float, default=None, help="face width as a fraction of the height")
    ap.add_argument("--chin-t", type=float, default=None,
                    help="the model's chin height (default: chin_t.render of --face-w-json, else the design's)")
    ap.add_argument("--cells", type=int, default=24, help="grid cells across face_w")
    ap.add_argument("--hit-alpha", type=float, default=0.5, help="accumulated opacity (front to back) taken as the surface")
    ap.add_argument("--min-opacity", type=float, default=0.3)
    ap.add_argument("--skin-tol", type=float, default=14.0)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-png", default=None)
    a = ap.parse_args()

    lm = json.loads(Path(a.design_landmarks).read_text(encoding="utf-8"))["marks"]
    t_eye = (lm["eye_l"]["t"] + lm["eye_r"]["t"]) / 2
    t_chin = lm["chin"]["t"]
    eye_dx = abs(lm["eye_r"]["x"] - lm["eye_l"]["x"]) / 2
    chin_model = a.chin_t
    if chin_model is None and a.face_w_json:
        chin_model = json.loads(Path(a.face_w_json).read_text(encoding="utf-8"))["summary"]["chin_t"]["render"]
    if a.face_w is not None:
        fw_t = a.face_w
    elif a.face_w_json:
        fw_t = json.loads(Path(a.face_w_json).read_text(encoding="utf-8"))["summary"]["face_w"]
    else:
        raise SystemExit("give --face-w or --face-w-json")

    d, _ = read_ply(a.ply)
    zmin, zmax = float(d["z"].min()), float(d["z"].max())
    H = zmax - zmin
    xc = float(np.median(d["x"]))
    fw = fw_t * H                       # world units
    span = t_eye - t_chin
    z_lo = zmin + (t_chin - 0.25 * span) * H
    z_hi = zmin + (t_eye + 0.8 * span) * H
    op = 1.0 / (1.0 + np.exp(-d["opacity"].astype(np.float64)))
    x = d["x"] - xc
    sel = (op >= a.min_opacity) & (d["z"] >= z_lo) & (d["z"] <= z_hi) & (np.abs(x) <= 0.75 * fw)
    px, pz, py, pop = x[sel], d["z"][sel], d["y"][sel], op[sel]
    rgb = np.clip(0.5 + SH0 * np.stack([d["f_dc_0"][sel], d["f_dc_1"][sel], d["f_dc_2"][sel]], 1), 0, 1)

    cs = fw / a.cells
    nx = int(np.ceil(1.5 * fw / cs))
    nz = int(np.ceil((z_hi - z_lo) / cs))
    ix = np.clip(((px + 0.75 * fw) / cs).astype(int), 0, nx - 1)
    iz = np.clip(((z_hi - pz) / cs).astype(int), 0, nz - 1)   # row 0 = top
    front = np.full((nz, nx), np.nan)
    col = np.zeros((nz, nx, 3))
    key = iz * nx + ix
    order = np.argsort(key, kind="stable")
    ks, starts = np.unique(key[order], return_index=True)
    ends = np.append(starts[1:], len(order))
    for k, s, e in zip(ks, starts, ends):
        idx = order[s:e]
        if len(idx) < 2:
            continue
        o = np.argsort(py[idx])
        idx = idx[o]
        acc = 1.0 - np.cumprod(1.0 - np.clip(pop[idx], 0, 0.99))
        hit = int(np.searchsorted(acc, a.hit_alpha))
        if hit >= len(idx):
            continue
        front[k // nx, k % nx] = py[idx[hit]]
        w = pop[idx[:hit + 1]] * np.concatenate([[1.0], 1.0 - acc[:hit]])
        col[k // nx, k % nx] = rgb[idx[:hit + 1]].T @ w / w.sum()

    def cell(t, xf):
        """grid index of height fraction t, x as a fraction of face_w."""
        z = zmin + t * H
        return int((z_hi - z) / cs), int((xf * fw + 0.75 * fw) / cs)

    lab = rgb_to_lab((col * 255).astype(np.uint8))
    seed_t = t_chin + 0.4 * span
    seeds = [cell(seed_t, s * 0.25) for s in (-1, 1)]
    ref = np.median(np.array([lab[r, c] for r, c in seeds if not np.isnan(front[r, c])]), axis=0)
    skin = (np.linalg.norm(lab - ref, axis=2) < a.skin_tol) & ~np.isnan(front)

    def y_at(t, xf, r=1, need_skin=True):
        i, j = cell(t, xf)
        blk = front[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1]
        m = skin[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1] if need_skin else ~np.isnan(blk)
        v = blk[m & ~np.isnan(blk)]
        return float(np.median(v)) if len(v) else float("nan")

    pct = lambda v: round(100.0 * v / fw, 2) if np.isfinite(v) else None  # noqa: E731

    # nose row: front-most skin (or any) cell on the centre column between chin and eyes
    ts = np.linspace(t_chin + 0.1 * span, t_eye - 0.15 * span, 30)
    cy = [y_at(t, 0.0, r=0, need_skin=False) for t in ts]
    t_nose = float(ts[int(np.nanargmin(cy))])
    y_nose = float(np.nanmin(cy))
    cheek_nose = np.nanmean([y_at(t_nose, s * 0.3) for s in (-1, 1)])
    t_mid = t_chin + 0.45 * span
    y_c_mid = y_at(t_mid, 0.0, need_skin=False)
    cheek_mid = {f: [y_at(t_mid, s * f) for s in (-1, 1)] for f in (0.3, 0.4, 0.45)}
    # the model's chin height comes from the front render outline (the neck is skin-coloured
    # too, so the grid cannot tell where the chin ends); the chin tip is the front-most centre
    # cell in the lowest 15% of the eye-to-chin span above it
    t_ch = chin_model if chin_model is not None else t_chin
    tt = np.linspace(t_ch, t_ch + 0.15 * span, 8)
    yy = [y_at(t, 0.0, r=0, need_skin=False) for t in tt]
    y_chin = float(np.nanmin(yy))
    y_bridge = y_at(t_eye, 0.0, need_skin=False)
    y_eyes = [y_at(t_eye, s * eye_dx / fw_t, r=2, need_skin=False) for s in (-1, 1)]
    i0, _ = cell(t_eye, 0)
    i1, _ = cell(t_chin, 0)
    _, j0 = cell(0, -0.5)
    _, j1 = cell(0, 0.5)
    blk = front[i0:i1 + 1, j0:j1 + 1]
    sv = blk[skin[i0:i1 + 1, j0:j1 + 1] & ~np.isnan(blk)]
    deep = float(np.percentile(sv, 90)) if len(sv) else float("nan")

    summary = {
        "face_w": fw_t,
        "nose_t": round(t_nose, 5),
        "chin_t_model": round(t_ch, 5),
        "nose_pct": pct(cheek_nose - y_nose),
        "chin_pct": pct(np.nanmean(cheek_mid[0.3]) - y_chin),
        "wrap_pct": {f"{f}": [pct(v - y_c_mid) for v in vs] for f, vs in cheek_mid.items()},
        "eye_pct": [pct(v - y_bridge) for v in y_eyes],
        "depth_ratio_pct": pct(deep - y_nose),
        "skin_cells": int(skin.sum()),
    }
    # per-row profile across the face (centre-relative recess), for plotting / later targets
    xs = np.round(np.linspace(-0.5, 0.5, 11), 2)
    rows = []
    for t in np.linspace(t_eye + 0.3 * span, t_chin, 9):
        yc = y_at(t, 0.0, need_skin=False)
        rows.append({"t": round(float(t), 5),
                     "recess_pct": [pct(y_at(t, float(xf), need_skin=False) - yc) for xf in xs],
                     "skin": [bool(skin[cell(t, float(xf))]) for xf in xs]})
    rep = {"ply": a.ply, "x_frac": xs.tolist(), "summary": summary, "rows": rows}
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")

    if a.out_png:
        # left: depth map (near = bright) with skin outline; right: centre and cheek side profiles
        dep = front.copy()
        lo, hi = np.nanmin(dep), np.nanmin(dep) + 0.6 * fw
        g = np.clip(1 - (dep - lo) / (hi - lo), 0, 1)
        g = np.where(np.isnan(dep), 0, g)
        im = np.stack([g, g, g], -1)
        im[skin] = im[skin] * np.array([1.0, 0.75, 0.75])
        S = 8
        dimg = Image.fromarray((im * 255).astype(np.uint8)).resize((nx * S, nz * S), Image.NEAREST)
        dr = ImageDraw.Draw(dimg)
        for t, c in ((t_eye, (80, 160, 255)), (t_nose, (255, 200, 0)), (t_mid, (0, 220, 0)), (t_ch, (255, 80, 0))):
            r_, _ = cell(t, 0)
            dr.line([(0, r_ * S + S / 2), (nx * S, r_ * S + S / 2)], fill=c, width=1)
        W2 = 360
        prof = Image.new("RGB", (W2, nz * S), (20, 20, 20))
        pd = ImageDraw.Draw(prof)
        zs = [zmin + t * H for t in np.linspace((z_lo - zmin) / H, (z_hi - zmin) / H, 120)]
        for xf, c in ((0.0, (255, 255, 255)), (0.3, (255, 120, 120)), (0.45, (120, 120, 255))):
            pts = []
            for z in zs:
                v = y_at((z - zmin) / H, xf, r=0, need_skin=False)
                if np.isfinite(v):
                    pts.append((20 + (v - lo) / (0.6 * fw) * (W2 - 40), (z_hi - z) / cs * S))
            if len(pts) > 1:
                pd.line(pts, fill=c, width=2)
        pd.text((4, 4), "side profile (viewer at left)\nwhite x=0  red x=0.3fw  blue x=0.45fw", fill=(220, 220, 220))
        sheet = Image.new("RGB", (dimg.width + W2, max(dimg.height, prof.height)), (0, 0, 0))
        sheet.paste(dimg, (0, 0))
        sheet.paste(prof, (dimg.width, 0))
        sheet.save(a.out_png)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
