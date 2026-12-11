#!/usr/bin/env python3
"""Contour fitting of a 3DGS character to its front design (stage 3, large surfaces / contour).

Everything is measured on the DESIGN IMAGE and on the model with the same detector; the
targets come from those design measurements plus generic human-anatomy ratios. There are
no per-character numbers: a config JSON may only override the generic ratios. Checks are
always "design vs model" (or "anatomy target vs model"), never "model vs an earlier model".

Units: "mm" = model units x 1000 (height-normalised model, 1 mm = 0.001). Front = -Y, up = +Z.

Sub-commands (in this order, see references/contour_fit.md):

  frame       design pixel <-> model unit mapping (from the generated model, once)
  measure     head marks on design and model with one detector: top, face top, brow, mouth, chin
  heights     move rows up/down so the model's marks land on the design's (PCHIP in z)
  draw-front  target sheet: design vs model, green = design outline, red = model outline
  front       per-row x remap of the outer silhouette / face-skin edges onto the design
  side-plan   anatomy targets for throat + chin underside, nose, back of skull (JSON + sheet)
  profile     per-row depth remap of the side silhouette onto the side-plan targets
  parts       accessories found by colour on the design (ribbons, clips ...) moved to the design position
  check       final sheets: design vs model (front) and anatomy targets vs model (side)

Every deformation goes through splat_ops.transform_gaussians (fold check) and reports the
splat-size growth (largest axis after / before); above --max-growth (2.0) it is a WARN.
"""
from __future__ import annotations

import argparse
import colorsys  # noqa: F401  (kept for users extending the hue helpers)
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import (binary_dilation, binary_erosion, binary_fill_holes, binary_opening,
                           gaussian_filter1d, label)
from scipy.spatial import cKDTree

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from ply_io import read_ply, write_ply  # noqa: E402
from splat_ops import _height_frame, opaque_xyz, transform_gaussians, xyz_of  # noqa: E402

BG = np.array([30, 26, 33.0])
GREEN, RED, CYAN, YELLOW = (60, 255, 90), (255, 60, 60), (0, 230, 255), (255, 220, 0)
EDGE_NAMES = ("OL", "OR", "SL", "SR")   # outer left/right, face-skin left/right (left = -x)
DEFAULT_SKIN = "(r>170)&(r-b>45)&(g>110)&(r>g)"

# Generic ratios. H = head height on the design (silhouette top - chin), E/M = design eye / mouth.
# Override any of them with --cfg {"ratios": {...}}; never put per-character millimetres here.
RATIOS = {
    "head_box_up": 0.03, "head_box_down": 0.22,        # measure box around the top, in figure heights
    "dark_lum": 0.7,                                   # feature pixels: lum < dark_lum * skin lum
    "heights_anchor": 0.6,                             # rows below chin - 0.6 H do not move
    "hairline_depth": [0.35, 0.65],                    # hairline move: full in front of k0, none behind k1 (x head depth)
    "hairline_x_fall": 0.6,                            # ... and fades out beyond the face half width over k x that width
    "front_z": [0.06, 1.0],                            # top of the measured rows: chin + k1 H
    "front_O": [0.20, 1.05],                           # outer edges move in chin + k H
    "front_S": [0.08, 0.45],                           # fallback only: skin edges are measured from the chins up to the eyes
    "auto_widen": 1.5, "auto_tries": 4,                # splats grow > max / fold: widen fades x this, up to this many runs
    "front_max_delta": {"O": 0.12, "S": 0.08},          # bigger design - model gaps = mis-detections
    "front_colour_tol": 100.0,                         # RGB distance just inside an edge -> different part
    "front_sigma": 0.047, "front_fade": 0.08, "front_x_limit": 1.06,
    "throat_z": 0.35, "throat_tip_band": 0.06, "throat_corner_dz": 0.09, "throat_corner_dy": 0.19,
    "throat_lean_deg": 10.0, "throat_blend": 0.17, "throat_anchor": 0.39,
    "throat_x_half": [[-0.18, 0.38], [-0.15, 0.25]], "throat_x_fall": 0.095,
    "throat_fade": [0.015, 0.03], "throat_smooth": 0.016,
    "throat_curve": [[0, 0], [0.33, 0.23], [0.5, 0.53], [0.67, 0.81], [0.83, 0.97], [1, 1]],
    "nose_nasion": 0.24, "nose_tip": 0.9, "nose_protrusion": 0.03, "nose_under": 0.02,
    "nose_anchor": 0.083, "nose_x_half": 0.095, "nose_x_fall": 0.04, "nose_fade": 0.03, "nose_smooth": 0.008,
    "profile_move_smooth": 0.016,                      # sigma (H) of the per-z move of every side segment
    "skull_z": [-0.075, -0.04], "skull_peak": 0.12, "skull_length": 0.86,
    "parts_sat": 0.45, "parts_hue_tol": 20.0, "parts_hair_rgb_tol": 60.0, "parts_min_px": 60,
    "parts_search": 0.15, "parts_z_min": -0.25, "parts_carry": [0.05, 0.2],
}


def _font(size: int):
    for p in ("C:/Windows/Fonts/meiryo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def ss(u):
    c = np.clip(u, 0.0, 1.0)
    return c * c * (3 - 2 * c)


def window(z, lo, hi, fade_lo, fade_hi=None):
    """1 inside [lo, hi], smooth ramp of width fade outside."""
    fade_hi = fade_lo if fade_hi is None else fade_hi
    a = np.ones_like(z, dtype=float) if fade_lo <= 0 else ss((z - lo + fade_lo) / fade_lo)
    b = np.ones_like(z, dtype=float) if fade_hi <= 0 else ss((hi + fade_hi - z) / fade_hi)
    return a * b * ((z >= lo - fade_lo) & (z <= hi + fade_hi))


def load_cfg(path: str | None) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    bad = set(cfg) - {"ratios", "skin_rule"}
    if bad:
        raise SystemExit(f"config may only hold 'ratios' and 'skin_rule' (generic), not {sorted(bad)}")
    r = dict(RATIOS)
    r.update(cfg.get("ratios", {}))
    return {"ratios": r, "skin_rule": cfg.get("skin_rule", DEFAULT_SKIN)}


def colour_rule(rule: str, rgb: np.ndarray) -> np.ndarray:
    env = {"r": rgb[..., 0], "g": rgb[..., 1], "b": rgb[..., 2], "np": np}
    return np.asarray(eval(rule, {"__builtins__": {}}, env), dtype=bool)  # noqa: S307 (config-owned rule)


def hsv(rgb: np.ndarray):
    """(..., 3) 0..255 -> hue deg, sat, val (0..1)."""
    c = rgb / 255.0
    mx, mn = c.max(-1), c.min(-1)
    d = mx - mn + 1e-9
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    return h, np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0), mx


def hue_dist(a, b):
    d = np.abs(np.asarray(a) - b) % 360
    return np.minimum(d, 360 - d)


def splat_rgb(data) -> np.ndarray:
    return np.clip(0.5 + 0.28209479 * np.column_stack([data[f"f_dc_{i}"] for i in range(3)]).astype(np.float64),
                   0, 1) * 255


# ---------------------------------------------------------------------------
# Frame
# ---------------------------------------------------------------------------
def make_frame(landmarks: str, design: str, ply: str) -> dict:
    """Design pixel <-> model unit mapping: px = cx + x*ppu, py = ground - z*ppu."""
    lm = json.loads(Path(landmarks).read_text(encoding="utf-8"))
    data, _ = read_ply(ply)
    z0, h, _ = _height_frame(opaque_xyz(data))
    ppu = float(lm["height_px"]) / h
    return {"design": str(design), "cx_px": float(lm["centre_x_px"]), "ground_px": float(lm["bbox"][3]) + z0 * ppu,
            "px_per_unit": ppu, "model_z0": float(z0), "model_height": float(h), "landmarks": str(landmarks)}


def get_frame(args) -> dict:
    fr = json.loads(Path(args.frame).read_text(encoding="utf-8"))
    if not {"design", "cx_px", "ground_px", "px_per_unit"} <= set(fr):
        raise SystemExit("bad frame JSON: run `contour_fit.py frame` first")
    return fr


def design_crop(frame: dict, box, ppm: float, shape) -> np.ndarray:
    """Design RGBA resampled onto an ortho front grid (x, z box in model units)."""
    im = np.array(Image.open(frame["design"]).convert("RGBA")).astype(float)
    H, W = shape
    x0, _, _, z1 = box
    xs = x0 + (np.arange(W) + 0.5) / ppm
    zs = z1 - (np.arange(H) + 0.5) / ppm
    px = np.round(frame["cx_px"] + xs * frame["px_per_unit"] - 0.5).astype(int)
    py = np.round(frame["ground_px"] - zs * frame["px_per_unit"] - 0.5).astype(int)
    out = np.zeros((H, W, 4))
    okx = (px >= 0) & (px < im.shape[1])
    oky = (py >= 0) & (py < im.shape[0])
    out[np.ix_(oky, okx)] = im[np.ix_(py[oky], px[okx])]
    return out


def design_top_mm(frame: dict) -> float:
    a = np.array(Image.open(frame["design"]).convert("RGBA"))[..., 3] > 128
    r = np.flatnonzero(a.any(1))[0]
    return (frame["ground_px"] - r - 0.5) / frame["px_per_unit"] * 1000


# ---------------------------------------------------------------------------
# Orthographic splat render (front: view from -Y; side: view from +X, front at left)
# ---------------------------------------------------------------------------
def _cov(data):
    q = np.column_stack([data[f"rot_{i}"] for i in range(4)]).astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    w, a, b, c = q.T
    R = np.stack([np.stack([1 - 2 * (b * b + c * c), 2 * (a * b - w * c), 2 * (a * c + w * b)], -1),
                  np.stack([2 * (a * b + w * c), 1 - 2 * (a * a + c * c), 2 * (b * c - w * a)], -1),
                  np.stack([2 * (a * c - w * b), 2 * (b * c + w * a), 1 - 2 * (a * a + b * b)], -1)], 1)
    s = np.exp(np.column_stack([data[f"scale_{i}"] for i in range(3)]).astype(np.float64))
    M = R * s[:, None, :]
    return M @ M.transpose(0, 2, 1)


def ortho(data, view: str, ppm: float, box, slab: float | None = None) -> dict:
    """view 'front': box (x0,x1,z0,z1); 'side': box (y0,y1,z0,z1), only |x| < slab (units) when given."""
    x, y, z = (np.asarray(data[k], np.float64) for k in "xyz")
    op = 1 / (1 + np.exp(-np.asarray(data["opacity"], np.float64)))
    col = splat_rgb(data) / 255
    C = _cov(data)
    h_axis = 0 if view == "front" else 1
    hh = x if view == "front" else y
    cxx, cxz, czz = C[:, h_axis, h_axis], C[:, h_axis, 2], C[:, 2, 2]
    r = 3 * np.sqrt(np.maximum(cxx, czz))
    det = cxx * czz - cxz ** 2 + 1e-14
    a0, a1, z0, z1 = box
    m = (op > 0.02) & (hh + r > a0) & (hh - r < a1) & (z + r > z0) & (z - r < z1)
    if view == "side" and slab is not None:
        m &= np.abs(x) < slab
    order = np.flatnonzero(m)[np.argsort(y[m] if view == "front" else -x[m])]
    W, H = int((a1 - a0) * ppm), int((z1 - z0) * ppm)
    T = np.ones((H, W))
    A = np.zeros((H, W, 3))
    for i in order:
        rp = int(np.ceil(r[i] * ppm)) + 1
        px, pz = (hh[i] - a0) * ppm, (z1 - z[i]) * ppm
        ia, ib = max(0, int(px) - rp), min(W, int(px) + rp + 1)
        ja, jb = max(0, int(pz) - rp), min(H, int(pz) + rp + 1)
        if ia >= ib or ja >= jb:
            continue
        gx = (np.arange(ia, ib) + 0.5) / ppm + a0 - hh[i]
        gz = z1 - (np.arange(ja, jb) + 0.5) / ppm - z[i]
        X, Z = np.meshgrid(gx, gz)
        e = (czz[i] * X * X - 2 * cxz[i] * X * Z + cxx[i] * Z * Z) / det[i]
        al = np.minimum(0.99, op[i] * np.exp(-0.5 * e))
        t = T[ja:jb, ia:ib]
        A[ja:jb, ia:ib] += (t * al)[..., None] * col[i]
        T[ja:jb, ia:ib] = t * (1 - al)
    return {"rgb": A, "alpha": 1 - T, "ppm": ppm, "box": list(map(float, box)), "view": view}


def side_silhouette(img: dict) -> dict[int, tuple[float, float]]:
    """{z_mm: (front_y_mm, back_y_mm)} per 1 mm row of a side ortho render."""
    ppm = float(img["ppm"])
    y0, _, z0, z1 = img["box"]
    s = binary_fill_holes(img["alpha"] > 0.5)
    out = {}
    for zz in range(int(z0 * 1000) + 1, int(z1 * 1000)):
        r = int(round((z1 - zz / 1000) * ppm))
        if 0 <= r < s.shape[0]:
            c = np.flatnonzero(s[r])
            if len(c):
                out[zz] = ((y0 + (c[0] + 0.5) / ppm) * 1000, (y0 + (c[-1] + 0.5) / ppm) * 1000)
    return out


def sil_fn(sil: dict, which: int):
    zk = np.array(sorted(sil), float)
    vk = np.array([sil[int(k)][which] for k in zk])
    return lambda z: np.interp(z, zk, vk)


def front_pair(data, frame, box):
    """Model ortho and design crop on the same grid: {'design': (sil, rgb), 'model': (sil, rgb)}, img."""
    ppm = frame["px_per_unit"]
    img = ortho(data, "front", ppm, box)
    pad = design_crop(frame, box, ppm, img["alpha"].shape)
    return {"design": (binary_fill_holes(pad[..., 3] > 128), pad[..., :3]),
            "model": (binary_fill_holes(img["alpha"] > 0.5), img["rgb"] * 255)}, img, pad


# ---------------------------------------------------------------------------
# Measure: one detector for design and model
# ---------------------------------------------------------------------------
def face_features(sil, rgb, box, ppm, skin_rule, dark_lum=0.7) -> dict:
    """Head marks (mm) of a front image: top, face_top, brow, mouth, chin, face half width."""
    x0, _, _, z1 = box
    zmm = lambda r: (z1 - (r + 0.5) / ppm) * 1000  # noqa: E731
    xmm = lambda c: (x0 + (c + 0.5) / ppm) * 1000  # noqa: E731
    c0 = int(round(-x0 * ppm))
    skin = binary_opening(colour_rule(skin_rule, rgb) & sil)
    lab, _ = label(skin)
    ids = [i for i in np.unique(lab[:, c0 - 3:c0 + 4]) if i]
    if not ids:
        raise SystemExit("no face skin on the centre column: check skin_rule / frame")
    face = lab == max(ids, key=lambda i: (lab == i).sum())
    rows = np.flatnonzero(face.any(1))
    rc = np.flatnonzero(face[:, c0 - 3:c0 + 4].any(1))
    chin, face_top = zmm(rc.max()), zmm(rows.min())
    hull = np.zeros_like(face)
    halfw = []
    for r in rows:
        c = np.flatnonzero(face[r])
        hull[r, c[0]:c[-1] + 1] = True
        halfw.append((c[-1] - c[0] + 1) / 2 / ppm * 1000)
    wf = float(np.median(halfw))
    cols = np.flatnonzero(np.abs(xmm(np.arange(sil.shape[1]))) < wf)
    top = zmm(np.flatnonzero(sil[:, cols].any(1)).min())
    lum = rgb.mean(2)
    dark = hull & ~face & (lum < dark_lum * np.median(lum[face]))
    mid = (chin + face_top) / 2
    L, n = label(dark)
    blobs = []
    for i in range(1, n + 1):
        rr, cc = np.nonzero(L == i)
        if len(rr) >= 15:
            blobs.append({"n": len(rr), "cz": zmm(rr.mean()), "cx": xmm(cc.mean()), "ztop": zmm(rr.min()),
                          "zbot": zmm(rr.max())})
    brow_tops = []
    for sgn in (-1, 1):
        # brow = the highest dark blob on each side below the hairline (the eyes sit lower)
        cand = [b for b in blobs if b["n"] >= 30 and mid < b["cz"] < face_top - 0.08 * (face_top - chin)
                and 0.1 * wf < sgn * b["cx"] < 0.95 * wf]
        if cand:
            brow_tops.append(max(cand, key=lambda b: b["cz"])["ztop"])
    rr, cc = np.nonzero(dark)
    zr, xr = zmm(rr), xmm(cc)
    k = (zr > chin + 0.1 * (face_top - chin)) & (zr < mid) & (np.abs(xr) < 0.45 * wf)
    brow = float(np.mean(brow_tops)) if brow_tops else None
    # eyes: off-centre dark blobs between the face middle and the brow top; the skin breaks from their bottom up
    eyes = [b for b in blobs if b["n"] >= 30 and mid < b["cz"] and 0.1 * wf < abs(b["cx"]) < 0.95 * wf
            and brow is not None and b["ztop"] < brow - 1.0]
    cr = face[rc.max()]
    return {"top": round(top, 2), "face_top": round(face_top, 2),
            "brow": round(brow, 2) if brow is not None else None,
            "mouth": round(float(np.median(zr[k])), 2) if k.any() else None,
            "chin": round(chin, 2), "chin_x": round(float(xmm(np.flatnonzero(cr).mean())), 2),
            "eye_bot": round(min(b["zbot"] for b in eyes), 2) if eyes else None,
            "face_half_w": round(wf, 2), "blobs": len(blobs)}


def head_box(frame, data, rt) -> tuple:
    top = max(design_top_mm(frame), float(np.percentile(np.asarray(data["z"]), 99.95)) * 1000) / 1000
    x_lim = 0.135
    return (-x_lim, x_lim, top - rt["head_box_down"], top + rt["head_box_up"])


def landmark_z(frame) -> dict:
    """Design landmarks.json marks as z (mm); eye = mean of eye_l / eye_r."""
    p = frame.get("landmarks")
    if not p or not Path(p).exists():
        return {}
    lm = json.loads(Path(p).read_text(encoding="utf-8")).get("marks", {})
    z = {k: (frame["ground_px"] - v["y_px"]) / frame["px_per_unit"] * 1000 for k, v in lm.items() if "y_px" in v}
    eyes = [z[k] for k in ("eye_l", "eye_r") if k in z]
    if eyes:
        z["eye"] = float(np.mean(eyes))
    return {k: round(v, 2) for k, v in z.items()}


def measure(data, frame, cfg) -> dict:
    rt = cfg["ratios"]
    box = head_box(frame, data, rt)
    pair, _, _ = front_pair(data, frame, box)
    out = {k: face_features(s, c, box, frame["px_per_unit"], cfg["skin_rule"], rt["dark_lum"])
           for k, (s, c) in pair.items()}
    lz = landmark_z(frame)
    d = out["design"]
    d["H"] = round(d["top"] - d["chin"], 2)
    d["eye"] = lz.get("eye")
    if d["eye"] is None and d["brow"] and d["mouth"]:
        d["eye"] = round(d["brow"] - 0.3 * (d["brow"] - d["mouth"]), 2)   # fallback: no eye landmark
    out["landmarks_mm"] = lz
    out["box_mm"] = [round(v * 1000, 2) for v in box]
    return out


def print_measure(ms: dict) -> None:
    keys = ("top", "face_top", "brow", "mouth", "chin", "face_half_w")
    print("        " + "".join(f"{k:>12}" for k in keys))
    for n in ("design", "model"):
        print(f"{n:8}" + "".join(f"{(ms[n][k] if ms[n][k] is not None else float('nan')):12.1f}" for k in keys))
    lz = ms["landmarks_mm"]
    if lz:
        print("design landmarks.json (cross-check): " + ", ".join(f"{k} {v:.1f}" for k, v in lz.items()))
    print(f"design eye height used for the nose: {ms['design']['eye']}, head height H {ms['design']['H']} mm")


# ---------------------------------------------------------------------------
# Shared: deformation with per-point constants, report, growth check
# ---------------------------------------------------------------------------
def max_axis(data) -> np.ndarray:
    return np.exp(np.column_stack([data[f"scale_{i}"] for i in range(3)]).astype(np.float64)).max(1)


def apply_mm(data, fn_mm, consts: dict | None = None, max_growth: float = 2.0, idx=None):
    """Apply fn_mm(P_mm, **consts) -> P_mm to the points idx (all when None), with fold check."""
    consts = consts or {}
    idx = np.arange(len(data)) if idx is None else np.asarray(idx)
    P = xyz_of(data[idx]) * 1000
    moved = np.any(np.abs(fn_mm(P, **{k: v[idx] for k, v in consts.items()}) - P) > 1e-5, axis=1)
    sel = idx[moved]
    out = data.copy()
    rep = {"moved": int(len(sel))}
    if len(sel):
        cs = {k: v[sel] for k, v in consts.items()}
        sub, tr = transform_gaussians(data[sel], lambda p: fn_mm(p * 1000, **cs) / 1000)
        out[sel] = sub
        g = max_axis(sub) / max_axis(data[sel])
        disp = np.linalg.norm(xyz_of(sub) - xyz_of(data[sel]), axis=1) * 1000
        rep.update(det_min=round(tr["det_min"], 3), det_max=round(tr["det_max"], 3),
                   max_disp_mm=round(float(disp.max()), 2), growth_max=round(float(g.max()), 2),
                   growth_p99=round(float(np.percentile(g, 99)), 2), growth_over=int((g > max_growth).sum()))
        worst = sel[np.argsort(-g)[:5]]
        rep["growth_worst_xyz_mm"] = (xyz_of(data[worst]) * 1000).round(1).tolist()
    return out, rep


def report_line(name: str, rep: dict, max_growth: float) -> None:
    flag = "WARN" if rep.get("growth_max", 1) > max_growth else "ok"
    print(f"[{name}] moved {rep['moved']}, max disp {rep.get('max_disp_mm', 0)} mm, det {rep.get('det_min', '-')}"
          f"..{rep.get('det_max', '-')}, splat growth max {rep.get('growth_max', 1)} (p99 {rep.get('growth_p99', 1)},"
          f" >{max_growth}: {rep.get('growth_over', 0)}) {flag}")
    if flag == "WARN":
        print(f"  WARN: splats grow > {max_growth}x near (mm) {rep['growth_worst_xyz_mm'][:3]}"
              " -- widen the fade / narrow the range there before using this result")


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def need_measure(args, data, frame, cfg) -> dict:
    """Design marks are always re-measured on the design image (they never change)."""
    return measure(data, frame, cfg)


# ---------------------------------------------------------------------------
# Heights
# ---------------------------------------------------------------------------
def heights_map(ms: dict, rt: dict, data, hair_scale: float = 1.0):
    """Global z remap of chin / mouth / brow / top, then the hairline (face_top) on the face front only:
    its move fades out towards the back of the head and beyond the face width, so the crown and the back stay."""
    d, m = ms["design"], ms["model"]
    names = [k for k in ("chin", "mouth", "brow", "top") if d.get(k) is not None and m.get(k) is not None]
    Hm = m["top"] - m["chin"]
    anchor = m["chin"] - rt["heights_anchor"] * Hm
    src = [anchor - 20, anchor] + [m[k] for k in names] + [m["top"] + 20]
    dst = [anchor - 20, anchor] + [d[k] for k in names] + [d["top"] + 20]
    if np.any(np.diff(src) <= 0) or np.any(np.diff(dst) <= 0):
        raise SystemExit(f"marks out of order (would fold rows): model {src} -> design {dst}")
    f = PchipInterpolator(src, dst)
    shift_hi = dst[-1] - src[-1]

    def glob(z):
        return np.where(z <= src[0], z, np.where(z >= src[-1], z + shift_hi, f(np.clip(z, src[0], src[-1]))))

    hair = None
    if all(v is not None for v in (d.get("face_top"), m.get("face_top"), d.get("brow"), m.get("brow"))):
        lo, hi = d["brow"], d["top"]
        ft_g = float(glob(np.array([m["face_top"]]))[0])        # the model hairline after the global remap
        if lo < ft_g < hi and lo < d["face_top"] < hi:
            P = xyz_of(data) * 1000
            wf = m["face_half_w"]
            band = (P[:, 2] > m["brow"]) & (P[:, 2] < m["face_top"])
            y_front = float(np.percentile(P[band & (np.abs(P[:, 0]) < wf), 1], 1))
            y_back = float(np.percentile(P[band, 1], 99))
            k0, k1 = rt["hairline_depth"]
            depth = y_back - y_front
            k1 = min(1.0, k0 + (k1 - k0) * hair_scale)
            fall = rt["hairline_x_fall"] * hair_scale * wf
            g = PchipInterpolator([lo, ft_g, hi], [lo, d["face_top"], hi])
            hair = {"model_after_global": round(ft_g, 2), "design": d["face_top"], "z": [lo, hi],
                    "y_full_mm": round(y_front + k0 * depth, 1), "y_none_mm": round(y_front + k1 * depth, 1),
                    "x_full_mm": round(wf, 1), "x_none_mm": round(wf + fall, 1)}

    def fn(P):
        out = P.copy()
        z = glob(P[:, 2])
        if hair is not None:
            y0, y1 = hair["y_full_mm"], hair["y_none_mm"]
            w = ss((y1 - P[:, 1]) / (y1 - y0)) * ss((hair["x_none_mm"] - np.abs(P[:, 0])) / (hair["x_none_mm"] - hair["x_full_mm"]))
            inb = (z > hair["z"][0]) & (z < hair["z"][1])
            z = np.where(inb, z + w * (g(np.clip(z, *hair["z"])) - z), z)
        out[:, 2] = z
        return out
    return fn, list(zip(names, [m[k] for k in names], [d[k] for k in names])), anchor, hair


def auto_runs(rt, run, label):
    """run(scale) -> (out, rep, extra). Widen the fades (scale x auto_widen) while splats grow > max or fold."""
    scale, tried = 1.0, []
    for _ in range(int(rt["auto_tries"])):
        res = run(scale)
        rep = res[1]
        bad = rep.get("growth_max", 1) > rt["_max_growth"] or rep.get("det_min", 1) <= 0
        tried.append({"scale": round(scale, 3), "growth_max": rep.get("growth_max", 1), "det_min": rep.get("det_min")})
        if not bad:
            break
        print(f"  [{label}] growth {rep.get('growth_max')} / det {rep.get('det_min')}: widening the fades x{rt['auto_widen']}")
        scale *= rt["auto_widen"]
    return res, scale, tried


def cmd_heights(args, cfg):
    fr = get_frame(args)
    data, _ = read_ply(args.ply)
    ms = measure(data, fr, cfg)
    print_measure(ms)
    rt = {**cfg["ratios"], "_max_growth": args.max_growth}

    def run(scale):
        fn, pairs, anchor, hair = heights_map(ms, rt, data, scale)
        out, rep = apply_mm(data, fn, max_growth=args.max_growth)
        return out, rep, (pairs, anchor, hair)
    (out, rep, (pairs, anchor, hair)), scale, tried = auto_runs(rt, run, "heights")
    report_line("heights", rep, args.max_growth)
    after = measure(out, fr, cfg)["model"]
    print(f"rows below {anchor:.1f} mm stay")
    for n, a, b in pairs:
        print(f"  {n:8} model {a:7.1f} -> design {b:7.1f}   measured after {after[n]:7.1f}  (design - after {b - after[n]:+.1f})")
    src = {n: "measured" for n, _, _ in pairs}
    if hair:
        print(f"  face_top model {ms['model']['face_top']:7.1f} -> design {hair['design']:7.1f}   measured after"
              f" {after['face_top']:7.1f}  (design - after {hair['design'] - after['face_top']:+.1f}); face front only:"
              f" full in front of y {hair['y_full_mm']}, none behind y {hair['y_none_mm']}, |x| {hair['x_full_mm']}..{hair['x_none_mm']}")
        src["face_top"] = "measured"
        src["hairline_falloff"] = "default" if scale == 1.0 else f"adjusted x{scale:.2f}"
    else:
        print("  face_top: not found on the design or the model -> moved with the global remap only")
        src["face_top"] = "interpolated (global remap)"
    src["heights_anchor"] = "default"
    print_sources(src)
    write_ply(args.out, out)
    save_json(f"{args.out}.heights.json", {"report": rep, "pairs": pairs, "hairline": hair, "after": after,
                                          "design": ms["design"], "sources": src, "auto": tried})


def print_sources(src: dict) -> None:
    print("values used: " + ", ".join(f"{k} = {v}" for k, v in src.items()))


# ---------------------------------------------------------------------------
# Front silhouette fit (ranges come from the design marks)
# ---------------------------------------------------------------------------
def front_setup(ms: dict, rt: dict, scale: float = 1.0) -> dict:
    """Edge ranges. Skin edges: measured from the chins (both images) up to where the eyes break the skin
    (the lowest eye bottom of design and model). Fallback to the front_S ratios only when a mark is missing.
    scale widens the fade / smoothing (auto-adjust)."""
    d, m = ms["design"], ms["model"]
    H, ch = d["H"], d["chin"]
    step = 2.0
    src = {}
    if m.get("chin") is not None:
        s_lo = max(d["chin"], m["chin"]) + 2 * step
        src["S_bottom"] = "measured (chins)"
    else:
        s_lo = ch + rt["front_S"][0] * H
        src["S_bottom"] = "default"
    eb = [v for v in (d.get("eye_bot"), m.get("eye_bot")) if v is not None]
    if eb:
        s_hi = min(eb) - step
        src["S_top"] = "measured (eye bottom)" if len(eb) == 2 else "measured (eye bottom, one image)"
    else:
        s_hi = d["mouth"] + rt["front_S"][1] * (d["brow"] - d["mouth"])
        src["S_top"] = "default"
    src["O_range"] = "default"
    src["below_S"] = "interpolated (width ratio of the lowest fitted row, carried to the chin; fades below it)"
    src["O_below/above"] = "interpolated (fade from the nearest fitted row)"
    fade = rt["front_fade"] * H * scale
    sig = rt["front_sigma"] * H * scale
    src["fade/sigma"] = "default" if scale == 1.0 else f"adjusted x{scale:.2f}"
    lo = min(d["chin"], m.get("chin") or d["chin"]) - fade
    return {"z": [lo, ch + rt["front_z"][1] * H],
            "ranges": {"OL": [ch + rt["front_O"][0] * H, ch + rt["front_O"][1] * H],
                       "OR": [ch + rt["front_O"][0] * H, ch + rt["front_O"][1] * H],
                       "SL": [s_lo, s_hi], "SR": [s_lo, s_hi]},
            "chin": {"design": [d["chin"], d.get("chin_x", 0.0)], "model": [m.get("chin"), m.get("chin_x", 0.0)]},
            "max_delta": {"O": rt["front_max_delta"]["O"] * H, "S": rt["front_max_delta"]["S"] * H},
            "sigma": sig, "fade": fade,
            "x_limit": rt["front_x_limit"] * H, "colour_tol": rt["front_colour_tol"], "step": step, "sources": src}


def _run(row, c, tol):
    if not row[c]:
        cand = np.flatnonzero(row)
        if len(cand) == 0:
            return None
        c2 = cand[np.argmin(abs(cand - c))]
        if abs(c2 - c) > tol:
            return None
        c = c2
    lft = c
    while lft > 0 and row[lft - 1]:
        lft -= 1
    rgt = c
    while rgt < len(row) - 1 and row[rgt + 1]:
        rgt += 1
    return lft, rgt


def face_skin(sil, rgb, c0, skin_rule):
    """Face skin: the largest skin component on the centre column with enclosed holes (eyes, mouth)
    filled; per row only the run through the centre, so ears behind a gap of hair are not face."""
    skin = binary_opening(colour_rule(skin_rule, rgb) & sil)
    lab, _ = label(skin)
    ids = [i for i in np.unique(lab[:, max(0, c0 - 3):c0 + 4]) if i]
    if not ids:
        return np.zeros_like(skin)
    face = binary_fill_holes(lab == max(ids, key=lambda i: (lab == i).sum()))
    out = np.zeros_like(face)
    for r in np.flatnonzero(face.any(1)):
        k = _run(face[r], c0, int(0.3 * face[r].sum()) + 1)
        if k:
            out[r, k[0]:k[1] + 1] = True
    return out


def edge_table(pair: dict, box, ppm, z_lo, z_hi, step, skin_rule) -> dict:
    """Per row: design / model edge x (mm) and the colour 2 px inside each edge."""
    x0, _, _, z1 = box
    H = pair["design"][0].shape[0]
    c0 = int(round(-x0 * ppm))
    xm = lambda c: (x0 + (c + 0.5) / ppm) * 1000  # noqa: E731
    zs = np.arange(z_lo, z_hi + 1e-6, step)
    out = {"z": zs.tolist()}
    for name, (sil, rgb) in pair.items():
        skin = face_skin(sil, rgb, c0, skin_rule)
        cols = {k: [] for k in EDGE_NAMES}
        inner = {k: [] for k in EDGE_NAMES}
        for zz in zs:
            r = int(round((z1 - zz / 1000) * ppm))
            o = np.flatnonzero(sil[r]) if 0 <= r < H else []
            f = np.flatnonzero(skin[r]) if 0 <= r < H else []
            k = (f[0], f[-1]) if len(f) else None
            for e, c, inw in (("OL", o[0] if len(o) else None, 2), ("OR", o[-1] if len(o) else None, -2),
                              ("SL", k[0] if k else None, 2), ("SR", k[1] if k else None, -2)):
                cols[e].append(xm(c) if c is not None else np.nan)
                inner[e].append(rgb[r, int(np.clip(c + inw, 0, rgb.shape[1] - 1))].tolist() if c is not None
                                else [np.nan] * 3)
        out[name] = cols
        out[name + "_rgb"] = inner
    return out


def front_offsets(t: dict, fs: dict) -> dict:
    """Smoothed design - model offsets per edge on a 1 mm grid. Rows are left out when the gap is
    implausible or when the colour just inside the edge differs (another part sits on the outline).
    Skin edges below the lowest fitted row keep its width ratio about the chin centre down to the chin
    (no stop at the range end); everything else fades out from the nearest fitted row."""
    zs = np.asarray(t["z"], float)
    grid = np.arange(zs[0], zs[-1] + 1e-6, 1.0)
    out = {"z": grid, "used": {}}
    (dch, dcx), (mch, mcx) = fs["chin"]["design"], fs["chin"]["model"]
    for k in EDGE_NAMES:
        d = np.asarray(t["design"][k], float)
        m = np.asarray(t["model"][k], float)
        cd = np.asarray(t["design_rgb"][k], float)
        cm = np.asarray(t["model_rgb"][k], float)
        ok = ~np.isnan(d) & ~np.isnan(m) & (np.abs(d - m) <= fs["max_delta"][k[0]])
        ok &= np.linalg.norm(cd - cm, axis=1) <= fs["colour_tol"]
        rng = fs["ranges"][k]
        ok &= (zs >= rng[0]) & (zs <= rng[1])         # measured only inside
        out["used"][k] = zs[ok].tolist()
        mod = (gaussian_filter1d(np.interp(grid, zs[~np.isnan(m)], m[~np.isnan(m)]), fs["sigma"], mode="nearest")
               if (~np.isnan(m)).any() else np.zeros_like(grid))
        if ok.sum() < 2:
            out[k] = (np.zeros_like(grid), mod)
            continue
        off = gaussian_filter1d(np.interp(grid, zs[ok], (d - m)[ok]), fs["sigma"], mode="nearest")
        z0, z1 = float(zs[ok].min()), float(zs[ok].max())
        if k[0] == "S" and mch is not None:
            i0 = int(np.argmin(np.abs(grid - z0)))
            den = mod[i0] - mcx
            r0 = (mod[i0] + off[i0] - dcx) / den if abs(den) > 1e-3 else 1.0
            carry = dcx + (mod - mcx) * r0 - mod
            off = np.where(grid < z0, carry, off)
            off = off * window(grid, min(dch, z0), z1, fs["fade"])
        else:
            off = off * window(grid, z0, z1, fs["fade"])
        out[k] = (off, mod)
    return out


def front_map(offs: dict, x_lim_mm: float, extra=None):
    grid = offs["z"]
    keys = ("OL", "SL", "SR", "OR")
    extra = extra or {k: np.zeros_like(grid) for k in keys}

    def fn(P):
        x, z = P[:, 0], P[:, 2]
        kx = np.column_stack([np.full_like(x, -x_lim_mm)] + [np.interp(z, grid, offs[k][1]) for k in keys]
                             + [np.full_like(x, x_lim_mm)])
        dy = np.column_stack([np.zeros_like(x)] + [np.interp(z, grid, offs[k][0] + extra[k]) for k in keys]
                             + [np.zeros_like(x)])
        kx = np.maximum.accumulate(kx, axis=1)
        ky = np.maximum.accumulate(kx + dy, axis=1)
        seg = np.clip((x[:, None] >= kx[:, 1:-1]).sum(1), 0, 4)
        n = np.arange(len(x))
        a, b = kx[n, seg], kx[n, seg + 1]
        A, B = ky[n, seg], ky[n, seg + 1]
        out = P.copy()
        out[:, 0] = np.where(np.abs(x) < x_lim_mm, A + (x - a) * (B - A) / np.maximum(b - a, 1e-6), x)
        return out
    return fn


def cmd_front(args, cfg):
    fr = get_frame(args)
    data, _ = read_ply(args.ply)
    ms = measure(data, fr, cfg)
    rt = {**cfg["ratios"], "_max_growth": args.max_growth}
    ppm = fr["px_per_unit"]

    def run(scale):
        fs = front_setup(ms, rt, scale)
        z_lo, z_hi = fs["z"]
        x_lim = fs["x_limit"]
        box = (-x_lim / 1000, x_lim / 1000, (z_lo - 15) / 1000, (z_hi + 15) / 1000)
        print("ranges (mm): " + ", ".join(f"{k} {a:.0f}..{b:.0f}" for k, (a, b) in fs["ranges"].items())
              + f"; fade {fs['fade']:.1f}, sigma {fs['sigma']:.1f}")
        tab = lambda d: edge_table(front_pair(d, fr, box)[0], box, ppm, z_lo, z_hi, fs["step"], cfg["skin_rule"])  # noqa: E731
        offs = front_offsets(tab(data), fs)
        for k in EDGE_NAMES:
            u = offs["used"][k]
            print(f"  {k}: {len(u)} rows used" + (f" ({min(u):.0f}..{max(u):.0f})" if u else ""))
        extra = {k: np.zeros_like(offs["z"]) for k in ("OL", "SL", "SR", "OR")}
        sel = np.flatnonzero((np.asarray(data["z"]) * 1000 > z_lo - 20) & (np.abs(np.asarray(data["x"])) * 1000 < x_lim))
        best = None
        for it in range(int(args.iters)):
            out, rep = apply_mm(data, front_map(offs, x_lim, extra), max_growth=args.max_growth, idx=sel)
            res = front_offsets(tab(out), fs)          # remaining design - model per edge
            err = {k: float(np.abs(res[k][0]).max()) for k in extra}
            print(f"iter {it + 1}: remaining |design - model| max (mm) " + ", ".join(f"{k} {v:.1f}" for k, v in err.items()))
            if best is None or max(err.values()) < max(best[1].values()):
                best = (it + 1, err, out, rep)
            for k in extra:                            # feedback: next pass rebuilds from the input
                extra[k] = extra[k] + res[k][0]
        it_best, err, out, rep = best
        print(f"using iter {it_best}")
        return out, rep, (err, fs)
    (out, rep, (err, fs)), scale, tried = auto_runs(rt, run, "front")
    report_line("front", rep, args.max_growth)
    print_sources(fs["sources"])
    write_ply(args.out, out)
    save_json(f"{args.out}.front.json", {"report": rep, "remaining_mm": err, "setup": fs, "sources": fs["sources"],
                                         "auto": tried})


# ---------------------------------------------------------------------------
# Side plan: anatomy targets from the design marks + the input's own silhouette
# ---------------------------------------------------------------------------
def side_box(data, z_lo, z_hi, pad=30.0):
    y = np.asarray(data["y"]) * 1000
    z = np.asarray(data["z"]) * 1000
    m = (z > z_lo - pad) & (z < z_hi + pad)
    y_lo, y_hi = np.percentile(y[m], [0.2, 99.8])
    return ((y_lo - 10) / 1000, (y_hi + 10) / 1000, (z_lo - pad) / 1000, (z_hi + pad) / 1000)


def plan_segments(ms: dict, rt: dict, front_sil, back_sil) -> list[dict]:
    """Throat + chin underside, nose, back of skull. front_sil / back_sil: z -> y (mm) of the input."""
    d = ms["design"]
    H, ch, E, M, top = d["H"], d["chin"], d["eye"], d["mouth"], d["top"]
    segs = []

    # throat + chin underside: chin tip -> rounded corner under the jaw -> neck leaning back
    z_lo = ch - rt["throat_z"] * H
    zg = np.arange(z_lo, ch + 1e-6, 0.25)
    band = np.arange(ch, ch + rt["throat_tip_band"] * H + 1e-6, 0.25)
    y_tip = float(front_sil(band).min())
    zc = ch - rt["throat_corner_dz"] * H
    yc = y_tip + rt["throat_corner_dy"] * H
    cur = front_sil(zg)
    line = yc + (zc - zg) * np.tan(np.radians(rt["throat_lean_deg"]))
    cv = np.array(rt["throat_curve"], float)
    u = np.clip((zg - zc) / (ch - zc), 0, 1)
    jaw = yc + PchipInterpolator(cv[:, 0], cv[:, 1])(u) * (y_tip - yc)
    y = np.where(zg <= zc, line, jaw)
    y = cur + (y - cur) * ss((zg - z_lo) / (rt["throat_blend"] * H))
    y = gaussian_filter1d(y, rt["throat_smooth"] * H * 4, mode="nearest")
    segs.append({"name": "throat", "side": "front", "z": [z_lo, ch], "zg": zg, "y": y,
                 "anchor_mm": y_tip + rt["throat_anchor"] * H,
                 "x_half": [[ch + a * H, b * H] for a, b in rt["throat_x_half"]],
                 "x_fall_mm": rt["throat_x_fall"] * H,
                 "fade_mm": [rt["throat_fade"][0] * H, rt["throat_fade"][1] * H], "slab_mm": 9.0,
                 "marks": {"chin_tip": [ch, y_tip], "corner": [zc, yc]}})

    # nose: small anime wedge from the nasion to the tip, short underside back to the face
    zn = E - rt["nose_nasion"] * (E - M)
    zt = E - rt["nose_tip"] * (E - M)
    zu = M - rt["nose_under"] * H
    zg = np.arange(zu, zn + 1e-6, 0.25)
    y_f = float(front_sil(np.array([zn]))[0])
    y_tip_n = y_f - rt["nose_protrusion"] * H
    y_u = float(front_sil(np.array([zu]))[0])           # underside meets the face where the segment ends
    y = np.where(zg >= zt, y_f + (y_tip_n - y_f) * (zn - zg) / (zn - zt),
                 y_tip_n + (y_u - y_tip_n) * (zt - zg) / (zt - zu))
    y = gaussian_filter1d(y, rt["nose_smooth"] * H * 4, mode="nearest")
    segs.append({"name": "nose", "side": "front", "z": [zu, zn], "zg": zg, "y": y,
                 "anchor_mm": y_f + rt["nose_anchor"] * H, "x_half": rt["nose_x_half"] * H,
                 "x_fall_mm": rt["nose_x_fall"] * H, "fade_mm": [rt["nose_fade"] * H] * 2, "slab_mm": 9.0,
                 "marks": {"nasion": [zn, y_f], "tip": [zt, y_tip_n]}})

    # back of skull: head length ~ skull_length x head height from the glabella, outward only
    z0, z1 = E + rt["skull_z"][0] * H, top + rt["skull_z"][1] * H
    zp = E + rt["skull_peak"] * H
    zg = np.arange(z0, z1 + 1e-6, 0.25)
    gl = np.arange(zn, d["brow"] + 1e-6, 0.25) if d.get("brow") else np.array([zn])
    y_gl = float(front_sil(gl).min())
    amp = max(0.0, y_gl + rt["skull_length"] * H - float(back_sil(np.array([zp]))[0]))
    bump = PchipInterpolator([z0, zp, z1], [0.0, amp, 0.0])(zg)
    segs.append({"name": "skull_back", "side": "back", "z": [z0, z1], "zg": zg, "y": back_sil(zg) + bump,
                 "anchor_mm": y_gl + 0.5 * rt["skull_length"] * H, "x_half": 500.0, "x_fall_mm": 12.0,
                 "fade_mm": [0.0, 0.0], "slab_mm": 200.0,
                 "marks": {"glabella_y": y_gl, "peak": [zp, float(back_sil(np.array([zp]))[0]) + amp], "amp_mm": amp}})
    for sg in segs:
        sg["move_smooth_mm"] = rt["profile_move_smooth"] * H
    return segs


def seg_sil(data, seg, ppm, box):
    return sil_fn(side_silhouette(ortho(data, "side", ppm, box, seg["slab_mm"] / 1000)),
                  0 if seg["side"] == "front" else 1)


def cmd_side_plan(args, cfg):
    fr = get_frame(args)
    data, _ = read_ply(args.ply)
    ms = measure(data, fr, cfg)
    print_measure(ms)
    d = ms["design"]
    ppm = float(args.ppm)
    box = side_box(data, d["chin"] - cfg["ratios"]["throat_z"] * d["H"], d["top"])
    fsil = sil_fn(side_silhouette(ortho(data, "side", ppm, box, 0.009)), 0)
    bsil = sil_fn(side_silhouette(ortho(data, "side", ppm, box, 0.2)), 1)
    segs = plan_segments(ms, cfg["ratios"], fsil, bsil)
    for s in segs:
        print(f"{s['name']:10} z {s['z'][0]:.1f}..{s['z'][1]:.1f}  marks {json.dumps(s['marks'], default=lambda v: round(float(v), 1))}")
    plan = {"ply": str(Path(args.ply).resolve()), "ppm": ppm, "box": box, "design": d,
            "segments": [{**s, "zg": np.round(s["zg"], 3).tolist(), "y": np.round(s["y"], 3).tolist()} for s in segs]}
    save_json(args.out, plan)
    draw_side(data, plan, Path(args.out).with_suffix(".png"))


# ---------------------------------------------------------------------------
# Profile: per-row depth remap onto the plan
# ---------------------------------------------------------------------------
def _x_half(seg, z):
    xh = seg["x_half"]
    if isinstance(xh, (int, float)):
        return np.full_like(z, float(xh))
    p = np.array(xh, float)
    return np.interp(z, p[:, 0], p[:, 1])


def profile_map(segs: list[dict], sils: list, fb: list):
    def fn(P):
        out = P.copy()
        for seg, cur, dT in zip(segs, sils, fb):
            zg, ty = np.asarray(seg["zg"]), np.asarray(seg["y"])
            x, y, z = out[:, 0], out[:, 1], out[:, 2]
            fl = seg["fade_mm"]
            w = window(z, zg[0], zg[-1], fl[0], fl[1])
            f = cur(z)
            # the move (target - silhouette) is smoothed in z: a step in the silhouette (nose underside)
            # must not become a step in the move, or the splats there are sheared into streaks
            dz = gaussian_filter1d(ty + dT - cur(zg), seg.get("move_smooth_mm", 0.0) / 0.25 + 1e-6, mode="nearest")
            t = f + np.interp(z, zg, dz) * w
            anchor = float(seg["anchor_mm"])
            wx = ss((_x_half(seg, z) - np.abs(x)) / float(seg["x_fall_mm"]))
            front = seg["side"] == "front"
            act = (y < anchor) if front else (y > anchor)
            beyond = (y < f) if front else (y > f)
            yn = anchor + (y - anchor) * (t - anchor) / np.where(np.abs(f - anchor) < 1e-6, 1e-6, f - anchor)
            yn = np.where(beyond, y + (t - f), yn)
            out[:, 1] = np.where(act & (w > 0), y + wx * (yn - y), y)
        return out
    return fn


def load_plan(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cmd_profile(args, cfg):
    plan = load_plan(args.plan)
    if Path(args.ply).resolve() != Path(plan["ply"]):
        print(f"note: the plan was made on {plan['ply']}; profile should run on that same file")
    segs = [s for s in plan["segments"] if not args.only or s["name"] in args.only.split(",")]
    data, _ = read_ply(args.ply)
    ppm, box = plan["ppm"], plan["box"]
    sils = [seg_sil(data, s, ppm, box) for s in segs]
    rt = {**cfg["ratios"], "_max_growth": args.max_growth}
    base = [(list(s["fade_mm"]), s.get("move_smooth_mm", 0.0)) for s in segs]

    def run(scale):
        for s, (fl, ms_) in zip(segs, base):
            s["fade_mm"] = [v * scale for v in fl]
            s["move_smooth_mm"] = ms_ * scale
        fb = [np.zeros(len(s["zg"])) for s in segs]
        best = None
        for it in range(int(args.iters)):
            out, rep = apply_mm(data, profile_map(segs, sils, fb), max_growth=args.max_growth)
            msg, worst, errs = [], 0.0, {}
            for k, s in enumerate(segs):
                zg, ty = np.asarray(s["zg"]), np.asarray(s["y"])
                core = (zg >= zg[0] + 0.5) & (zg <= zg[-1] - 0.5)
                err = np.where(core, seg_sil(out, s, ppm, box)(zg) - ty, 0.0)
                fb[k] = fb[k] - gaussian_filter1d(err, 2.0)
                errs[s["name"]] = round(float(np.abs(err[core]).max()), 2)
                msg.append(f"{s['name']} {errs[s['name']]:.2f}")
                worst = max(worst, errs[s["name"]])
            print(f"iter {it + 1}: max |silhouette - target| (mm) " + ", ".join(msg))
            key = (round(worst, 1), sum(errs.values()))   # worst segment first, then the total (ties when one segment is stuck)
            if best is None or key < best[0]:
                best = (key, it + 1, out, rep, errs)
        (worst, _), it_best, out, rep, errs = best
        print(f"using iter {it_best} (worst segment {worst:.2f} mm)")
        return out, rep, errs
    (out, rep, errs), scale, tried = auto_runs(rt, run, "profile")
    src = {"targets": "anatomy ratios (default) placed on the design marks (measured)",
           "fades/move_smooth": "default" if scale == 1.0 else f"adjusted x{scale:.2f}"}
    print_sources(src)
    report_line("profile", rep, args.max_growth)
    write_ply(args.out, out)
    save_json(f"{args.out}.profile.json", {"report": rep, "remaining_mm": errs, "sources": src, "auto": tried,
                                           "fades": {s["name"]: [s["fade_mm"], s["move_smooth_mm"]] for s in segs}})


# ---------------------------------------------------------------------------
# Parts: accessories found by colour on the design, moved to the design position
# ---------------------------------------------------------------------------
def find_accessories(pair, box, ppm, ms, rt, skin_rule) -> list[dict]:
    """Saturated, non-skin, non-hair colour blobs of the design head; matched on the model by hue."""
    x0, _, _, z1 = box
    zmm = lambda r: (z1 - (r + 0.5) / ppm) * 1000  # noqa: E731
    dsil, drgb = pair["design"]
    msil, mrgb = pair["model"]
    d = ms["design"]
    H = d["H"]
    h, s, v = hsv(drgb)
    nonskin = dsil & ~colour_rule(skin_rule, drgb)
    rows = zmm(np.arange(dsil.shape[0]))[:, None]
    hair_zone = nonskin & (rows > d["top"] - 0.2 * H) & (s > 0.15)
    # hair is told apart by its colour (RGB distance), not its hue: dark brown hair and an orange ribbon
    # share the hue and differ in brightness
    acc = nonskin & (s > rt["parts_sat"]) & (v > 0.35)
    if hair_zone.any():
        acc &= np.linalg.norm(drgb - np.median(drgb[hair_zone], 0), axis=-1) > rt["parts_hair_rgb_tol"]
    acc = binary_opening(acc)
    L, n = label(acc)
    mh, msat, mv = hsv(mrgb)
    m_hair = msil & ~colour_rule(skin_rule, mrgb) & (rows > d["top"] - 0.2 * H) & (msat > 0.15)
    m_far = (np.linalg.norm(mrgb - np.median(mrgb[m_hair], 0), axis=-1) > rt["parts_hair_rgb_tol"]
             if m_hair.any() else np.ones_like(msil))
    c0 = int(round(-x0 * ppm))
    m_skin = face_skin(msil, mrgb, c0, skin_rule)        # the model's own skin colour, not the rule's
    if m_skin.any():
        m_far &= np.linalg.norm(mrgb - np.median(mrgb[m_skin], 0), axis=-1) > rt["parts_hair_rgb_tol"]
    # blobs of one hue are one part (a ribbon split by the hair into pieces): matched and moved together
    groups = []
    for i in range(1, n + 1):
        dm = L == i
        if dm.sum() < rt["parts_min_px"] or zmm(np.nonzero(dm)[0].mean()) < d["chin"] + rt["parts_z_min"] * H:
            continue                                     # head parts only (the chest is another stage)
        hue = float(np.median(h[dm]))
        pad = int(rt["parts_search"] * H / 1000 * ppm)
        near = binary_dilation(dm, iterations=max(1, pad // 2))
        for g in groups:
            if hue_dist(np.array(hue), g["hue"]) < rt["parts_hue_tol"] and (near & g["mask"]).any():
                g["mask"] |= dm
                g["hue"] = float(np.median(h[g["mask"]]))
                break
        else:
            groups.append({"hue": hue, "mask": dm})
    found = []
    for g in groups:
        dm, hue = g["mask"], g["hue"]
        rr, cc = np.nonzero(dm)
        pad = int(rt["parts_search"] * H / 1000 * ppm)
        win = np.zeros_like(dm)
        win[max(0, rr.min() - pad):rr.max() + pad + 1, max(0, cc.min() - pad):cc.max() + pad + 1] = True
        mm = binary_opening(msil & win & (hue_dist(mh, hue) < rt["parts_hue_tol"]) & (msat > rt["parts_sat"] * 0.8)
                            & (mv > 0.3) & m_far)
        ML, mn = label(mm)
        keep = [k for k in range(1, mn + 1) if (ML == k).sum() >= rt["parts_min_px"]]
        if not keep:
            print(f"accessory hue {hue:.0f}: not found on the model")
            continue
        mm = np.isin(ML, keep)
        mr, mc = np.nonzero(mm)
        dx = (cc.mean() - mc.mean()) / ppm * 1000
        dz = -(rr.mean() - mr.mean()) / ppm * 1000
        found.append({"hue": hue, "design_px": int(dm.sum()), "model_px": int(mm.sum()), "dx_mm": dx, "dz_mm": dz,
                      "design_mask": dm, "model_mask": mm,
                      "design_centre_mm": [(x0 + (cc.mean() + 0.5) / ppm) * 1000, zmm(rr.mean())]})
    return found


def cmd_parts(args, cfg):
    fr = get_frame(args)
    rt = cfg["ratios"]
    data, _ = read_ply(args.ply)
    ms = measure(data, fr, cfg)
    H = ms["design"]["H"]
    ppm = fr["px_per_unit"]
    box = head_box(fr, data, rt)
    pair, _, _ = front_pair(data, fr, box)
    accs = find_accessories(pair, box, ppm, ms, rt, cfg["skin_rule"])
    P = xyz_of(data) * 1000
    col = splat_rgb(data)
    ph, psat, _ = hsv(col)
    op = 1 / (1 + np.exp(-np.asarray(data["opacity"], np.float64)))
    skin_pt = colour_rule(cfg["skin_rule"], col)
    Hh, Ww = pair["design"][0].shape
    ci = np.clip(((P[:, 0] / 1000 - box[0]) * ppm).astype(int), 0, Ww - 1)
    ri = np.clip(((box[3] - P[:, 2] / 1000) * ppm).astype(int), 0, Hh - 1)
    inside = (P[:, 0] / 1000 > box[0]) & (P[:, 0] / 1000 < box[1]) & (P[:, 2] / 1000 > box[2])
    vec = np.zeros((len(data), 3))
    wsum = np.zeros(len(data))
    taken = np.zeros(len(data), bool)
    summary = []
    for a in accs:
        core = inside & binary_dilation(a["model_mask"], iterations=1)[ri, ci] & (hue_dist(ph, a["hue"]) < rt["parts_hue_tol"]) \
            & (psat > rt["parts_sat"] * 0.6) & (op > 0.3)
        if core.sum() < 10:
            continue
        y0, y1 = np.percentile(P[core, 1], [5, 95])
        sel = inside & binary_dilation(a["model_mask"], iterations=3)[ri, ci] & (hue_dist(ph, a["hue"]) < 1.5 * rt["parts_hue_tol"]) \
            & (psat > rt["parts_sat"] * 0.5) & (P[:, 1] > y0 - 8) & (P[:, 1] < y1 + 8)
        taken |= sel
        d3 = np.array([a["dx_mm"], 0.0, a["dz_mm"]])
        vec[sel] = d3
        wsum[sel] = 1.0
        # carry: nearby non-skin points (hair the accessory is tied to) follow with a smooth fall-off
        r0, r1 = rt["parts_carry"][0] * H, rt["parts_carry"][1] * H
        dist, _ = cKDTree(P[sel]).query(P, distance_upper_bound=r1)
        w = np.where(np.isfinite(dist), ss((r1 - dist) / (r1 - r0)), 0.0)
        w = np.where(sel | skin_pt, 0.0, w)
        upd = w > wsum
        vec[upd] = d3
        wsum[upd] = w[upd]
        summary.append({"hue": round(a["hue"]), "points": int(sel.sum()), "carried": int((w > 0.01).sum()),
                        "dx_mm": round(a["dx_mm"], 2), "dz_mm": round(a["dz_mm"], 2),
                        "design_centre_mm": [round(v, 1) for v in a["design_centre_mm"]]})
        print(f"accessory hue {a['hue']:.0f}: {int(sel.sum())} points (+{int((w > 0.01).sum())} carried), "
              f"move dx {a['dx_mm']:+.1f} dz {a['dz_mm']:+.1f} mm to the design position")
    if not summary:
        print("no accessory found: nothing to move")
        write_ply(args.out, data)
        return
    shift = vec * wsum[:, None]
    out, rep = apply_mm(data, lambda Q, s: Q + s, {"s": shift}, args.max_growth)
    report_line("parts", rep, args.max_growth)
    after = find_accessories(front_pair(out, fr, box)[0], box, ppm, ms, rt, cfg["skin_rule"])
    for a in after:
        print(f"  after: hue {a['hue']:.0f} design - model centre dx {a['dx_mm']:+.1f} dz {a['dz_mm']:+.1f} mm")
    write_ply(args.out, out)
    save_json(f"{args.out}.parts.json", {"report": rep, "accessories": summary,
                                         "after_mm": [[round(a["dx_mm"], 2), round(a["dz_mm"], 2)] for a in after]})


# ---------------------------------------------------------------------------
# Sheets: design vs model (front), anatomy target vs model (side)
# ---------------------------------------------------------------------------
def _edge(b):
    return b & ~binary_erosion(b)


def draw_front(data, fr, cfg, out_path):
    rt = cfg["ratios"]
    ms = measure(data, fr, cfg)
    d = ms["design"]
    H = d["H"]
    ppm = fr["px_per_unit"]
    box = head_box(fr, data, rt)
    pair, img, pad = front_pair(data, fr, box)
    a = pad[..., 3:] / 255
    drgb = pad[..., :3] * a + BG * (1 - a)
    mrgb = img["rgb"] * 255 + BG * (1 - img["alpha"][..., None])
    c0 = int(round(-box[0] * ppm))
    D = {"sil": pair["design"][0], "skin": face_skin(*pair["design"], c0, cfg["skin_rule"])}
    M = {"sil": pair["model"][0], "skin": face_skin(*pair["model"], c0, cfg["skin_rule"])}
    s0, s1 = front_setup(ms, rt)["ranges"]["SL"]         # skin edges are only fitted (and drawn) here
    zr = (box[3] - (np.arange(D["skin"].shape[0]) + 0.5) / ppm) * 1000
    keep = ((zr >= s0) & (zr <= s1))[:, None]
    D["skin"], M["skin"] = D["skin"] & keep, M["skin"] & keep
    for k, ac in enumerate(find_accessories(pair, box, ppm, ms, rt, cfg["skin_rule"])):
        D[f"acc{k}"], M[f"acc{k}"] = ac["design_mask"], ac["model_mask"]
    zc = lambda z: (z - d["chin"]) / H  # noqa: E731,F841
    rows_d = np.flatnonzero(D["sil"].any(1))
    za, zb = d["chin"] - 0.15 * H, d["top"] + 0.08 * H
    band = [(box[3] - zb / 1000) * ppm, (box[3] - za / 1000) * ppm]
    rr = rows_d[(rows_d >= band[0]) & (rows_d <= band[1])]
    cs = np.flatnonzero(D["sil"][rr].any(0) | M["sil"][rr].any(0))
    xa = (box[0] + cs.min() / ppm) * 1000 - 8
    xb = (box[0] + cs.max() / ppm) * 1000 + 8
    w = d["face_half_w"]
    panels = [{"title": "頭", "box": [xa, xb, za, zb], "scale": 3},
              {"title": "顔（拡大）", "box": [-1.3 * w, 1.3 * w, d["chin"] - 0.06 * H, d["face_top"] + 0.06 * H], "scale": 6}]
    F = _font(22)
    rows = []
    for p in panels:
        xa_, xb_, za_, zb_ = p["box"]
        c0, c1 = int((xa_ / 1000 - box[0]) * ppm), int((xb_ / 1000 - box[0]) * ppm)
        r0, r1 = int((box[3] - zb_ / 1000) * ppm), int((box[3] - za_ / 1000) * ppm)
        s = p["scale"]
        ims = []
        for base in (drgb, mrgb):
            q = base.copy()
            for k in M:
                q[_edge(M[k])] = RED
            for k in D:
                q[_edge(D[k])] = GREEN
            im = Image.fromarray(np.clip(q[r0:r1, c0:c1], 0, 255).astype(np.uint8)).resize(((c1 - c0) * s, (r1 - r0) * s),
                                                                                           Image.NEAREST)
            dd = ImageDraw.Draw(im)
            for zz in range(int(za_) // 10 * 10 + 10, int(zb_), 10):
                yy = int((zb_ - zz) * ppm / 1000 * s)
                dd.line([(0, yy), (14, yy)], fill=CYAN)
                dd.text((16, yy - 12), str(zz), font=F, fill=CYAN)
            ims.append(im)
        wi, hi = ims[0].size
        P_ = Image.new("RGB", (2 * wi + 8, hi + 40), (255, 255, 255))
        dd = ImageDraw.Draw(P_)
        dd.text((6, 6), f"{p['title']}　左：デザイン画　右：モデル　緑＝デザイン画の線　赤＝モデルの線", font=F, fill=(0, 0, 0))
        P_.paste(ims[0], (0, 40))
        P_.paste(ims[1], (wi + 8, 40))
        rows.append(P_)
    S = Image.new("RGB", (max(r.width for r in rows), sum(r.height + 10 for r in rows)), (255, 255, 255))
    y = 0
    for r in rows:
        S.paste(r, (0, y))
        y += r.height + 10
    S.save(out_path)
    print(f"front sheet (design vs model) -> {out_path}")
    return ms


def draw_side(data, plan, out_path):
    ppm, box = plan["ppm"], plan["box"]
    img = ortho(data, "side", ppm, box, 0.009)
    H, W = img["alpha"].shape
    S_ = 2
    im = img["rgb"] * 255 + BG * (1 - img["alpha"][..., None])
    base = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).resize((W * S_, H * S_), Image.LANCZOS)
    pic = Image.new("RGB", (W * S_ + 120, H * S_), tuple(int(v) for v in BG))
    pic.paste(base, (0, 0))
    d = ImageDraw.Draw(pic)
    F = _font(18)
    P = lambda y, z: ((y / 1000 - box[0]) * ppm * S_, (box[3] - z / 1000) * ppm * S_)  # noqa: E731
    for s in plan["segments"]:
        now = side_silhouette(ortho(data, "side", ppm, box, s["slab_mm"] / 1000))
        which = 0 if s["side"] == "front" else 1
        zs = [z for z in sorted(now) if s["z"][0] - 8 <= z <= s["z"][1] + 8]
        d.line([P(now[z][which], z) for z in zs], fill=RED, width=2)
        d.line([P(y, z) for y, z in zip(s["y"], s["zg"])], fill=GREEN, width=2)
        m = len(s["zg"]) // 2
        lx, ly = P(s["y"][m] + (4 if which == 0 else 4), s["zg"][m])
        d.text((lx + (16 if which == 0 else 0), ly), s["name"], font=F, fill=GREEN)
    dz = plan["design"]
    for name in ("top", "brow", "eye", "mouth", "chin"):
        if dz.get(name) is not None:
            yy = (box[3] - dz[name] / 1000) * ppm * S_
            d.line([(W * S_ - 60, yy), (W * S_ + 10, yy)], fill=YELLOW, width=2)
            d.text((W * S_ + 14, yy - 10), name, font=F, fill=YELLOW)
    for zz in range(int(box[2] * 1000) // 10 * 10 + 10, int(box[3] * 1000), 10):
        yy = (box[3] - zz / 1000) * ppm * S_
        d.line([(0, yy), (8, yy)], fill=(200, 200, 200))
        d.text((10, yy - 9), str(zz), font=F, fill=(200, 200, 200))
    d.text((10, 6), "左が前　緑＝解剖の目標　赤＝モデル　黄＝デザイン画の高さ", font=_font(22), fill=(230, 230, 230))
    pic.save(out_path)
    print(f"side sheet (anatomy target vs model) -> {out_path}")


def cmd_check(args, cfg):
    fr = get_frame(args)
    data, _ = read_ply(args.ply)
    ms = draw_front(data, fr, cfg, f"{args.out}_front.png")
    print_measure(ms)
    if args.plan:
        plan = load_plan(args.plan)
        draw_side(data, plan, f"{args.out}_side.png")
        for s in plan["segments"]:
            zg, ty = np.asarray(s["zg"]), np.asarray(s["y"])
            core = (zg >= zg[0] + 0.5) & (zg <= zg[-1] - 0.5)
            e = seg_sil(data, s, plan["ppm"], plan["box"])(zg) - ty
            print(f"  side {s['name']:10} max |model - target| {np.abs(e[core]).max():.2f} mm")


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, frame=True, out=True):
        p.add_argument("--cfg", default=None, help="optional JSON: {'ratios': {...}, 'skin_rule': ...} (generic only)")
        if frame:
            p.add_argument("--frame", required=True, help="frame JSON from `frame`")
        p.add_argument("--ply", required=True)
        if out:
            p.add_argument("--out", required=True)
        p.add_argument("--max-growth", type=float, default=2.0)
        return p

    p = common(sub.add_parser("frame", help="design <-> model frame"), frame=False)
    p.add_argument("--landmarks", required=True)
    p.add_argument("--design", required=True)
    common(sub.add_parser("measure", help="head marks on design and model"))
    common(sub.add_parser("heights", help="match mark heights to the design"))
    common(sub.add_parser("draw-front", help="front sheet: design vs model"))
    p = common(sub.add_parser("front", help="front silhouette fit"))
    p.add_argument("--iters", type=int, default=2)
    p = common(sub.add_parser("side-plan", help="anatomy side targets (JSON + sheet)"))
    p.add_argument("--ppm", type=float, default=2000.0)
    p = common(sub.add_parser("profile", help="side profile fit onto a side plan"))
    p.add_argument("--plan", required=True)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--only", default=None, help="comma list of segment names")
    common(sub.add_parser("parts", help="move accessories to the design position"))
    p = common(sub.add_parser("check", help="final sheets vs the design / anatomy targets"))
    p.add_argument("--plan", default=None)

    args = ap.parse_args()
    cfg = load_cfg(args.cfg)
    if args.cmd == "frame":
        fr = make_frame(args.landmarks, args.design, args.ply)
        save_json(args.out, fr)
        print(f"px = {fr['cx_px']:.1f} + x*{fr['px_per_unit']:.1f}, py = {fr['ground_px']:.1f} - z*{fr['px_per_unit']:.1f}"
              f" -> {args.out}")
    elif args.cmd == "measure":
        fr = get_frame(args)
        ms = measure(read_ply(args.ply)[0], fr, cfg)
        print_measure(ms)
        save_json(args.out, ms)
    elif args.cmd == "draw-front":
        draw_front(read_ply(args.ply)[0], get_frame(args), cfg, args.out)
    else:
        {"heights": cmd_heights, "front": cmd_front, "side-plan": cmd_side_plan, "profile": cmd_profile,
         "parts": cmd_parts, "check": cmd_check}[args.cmd](args, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
