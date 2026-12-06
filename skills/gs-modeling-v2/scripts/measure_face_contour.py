#!/usr/bin/env python3
"""Measure the face outline (cheek / jaw / chin) of a front render against the design.

Both images are put in the same frame as measure_landmarks.py: height fraction t from the
soles (0) to the top (1), x as a fraction of the height from the centre column. The design
frame comes from its landmarks.json (bbox, height_px, centre_x_px, eye/chin marks); the
render frame comes from the render_views.py views json (camera target and units per pixel
of the chosen framing) and the PLY's own Z range.

The face is the skin-coloured region connected to a seed between the eyes and the chin
(colour from a small patch at the seed, Lab distance below --skin-tol). Per row from the
eye line to below the chin, the left and right skin edge are measured. Rows where the skin
edge meets hair (a side lock covering the cheek) are kept but flagged in neither image,
so compare the overlay too.

    python scripts/measure_face_contour.py \
        --design 01_input/front_raw.png --design-landmarks 01_input/landmarks.json \
        --render qa/views/stage3/head_bust_000.png --render-views qa/views/stage3/head_views.json \
        --ply 03_body/body.ply --out-json qa/face_contour.json --out-png qa/face_contour.png

Make the render with render_views.py --only bust:0 --size 1024 --bust-center 0.82
--bust-span 0.24 (a head close-up). Numbers are in % of the design face width at the
first row (face_w, just below the eyes): left/right edge offset per row (+ = render wider on that side), chin height,
mean width difference and centre offset in three segments (upper cheek, lower cheek, jaw). Measurement only; nothing is moved.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ply_io import read_ply  # noqa: E402


def rgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    f = rgb_u8.astype(np.float32) / 255.0
    lin = np.where(f > 0.04045, ((f + 0.055) / 1.055) ** 2.4, f / 12.92)
    X = (lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375) / 0.95047
    Y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
    Z = (lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041) / 1.08883
    e = 0.008856
    fx, fy, fz = (np.where(c > e, np.cbrt(c), 7.787 * c + 16.0 / 116.0) for c in (X, Y, Z))
    return np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1)


class Frame:
    """pixel <-> (t, x) mapping of one image."""

    def __init__(self, to_tx, to_px):
        self.to_tx = to_tx      # (px, py) -> (t, x)
        self.to_px = to_px      # (t, x) -> (px, py)


def design_frame(lm: dict) -> Frame:
    bottom = lm["bbox"][3]
    h = float(lm["height_px"])
    cx = float(lm["centre_x_px"])
    return Frame(lambda px, py: ((bottom - py) / h, (px - cx) / h),
                 lambda t, x: (cx + x * h, bottom - t * h))


def render_frame(views: dict, framing: str, size: int, zmin: float, zmax: float, xc: float) -> Frame:
    tx_, ty_, _ = views["framing"][framing]["target"]
    upp = float(views["units_per_px"][framing])
    H = zmax - zmin
    c = size / 2.0

    def to_tx(px, py):
        z = -ty_ - (py - c) * upp
        x = tx_ + (px - c) * upp
        return (z - zmin) / H, (x - xc) / H

    def to_px(t, x):
        z = zmin + t * H
        return c + (xc + x * H - tx_) / upp, c + (-ty_ - z) / upp

    return Frame(to_tx, to_px)


def skin_mask(img: np.ndarray, seed_px: tuple[float, float], tol: float, patch: int) -> tuple[np.ndarray, list]:
    lab = rgb_to_lab(img[..., :3])
    sx, sy = int(round(seed_px[0])), int(round(seed_px[1]))
    p = lab[max(sy - patch, 0):sy + patch + 1, max(sx - patch, 0):sx + patch + 1].reshape(-1, 3)
    ref = np.median(p, axis=0)
    close = np.linalg.norm(lab - ref, axis=2) < tol
    if img.shape[2] == 4 and img[..., 3].min() < 250:
        close &= img[..., 3] >= 128
    close = ndimage.binary_opening(close, iterations=1)
    close = ndimage.binary_closing(close, iterations=2)
    lab_cc, _ = ndimage.label(close)
    k = lab_cc[sy, sx]
    if k == 0:
        raise SystemExit(f"seed {seed_px} is not on skin (colour {ref.round(1).tolist()}); raise --skin-tol or move --seed-t")
    m = ndimage.binary_fill_holes(lab_cc == k)   # eyes, brows, mouth inside the face
    return m, ref.round(2).tolist()


def row_edges(mask: np.ndarray, frame: Frame, ts: np.ndarray, xs_probe: float, size_hint: float) -> list:
    """left / right skin edge (x) at each t; None when the row has no skin near the centre."""
    out = []
    for t in ts:
        px0, py = frame.to_px(t, 0.0)
        row = int(round(py))
        if row < 0 or row >= mask.shape[0]:
            out.append(None)
            continue
        cols = np.nonzero(mask[row])[0]
        if len(cols) == 0:
            out.append(None)
            continue
        # the run that contains (or is nearest to) the centre column
        runs = np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1)
        c0 = px0
        run = min(runs, key=lambda r: 0 if r[0] <= c0 <= r[-1] else min(abs(r[0] - c0), abs(r[-1] - c0)))
        if not (run[0] <= c0 <= run[-1]) and min(abs(run[0] - c0), abs(run[-1] - c0)) > size_hint:
            out.append(None)
            continue
        out.append((frame.to_tx(run[0] - 0.5, row)[1], frame.to_tx(run[-1] + 0.5, row)[1]))
    return out


def chin_t(mask: np.ndarray, frame: Frame, half_w: float) -> float:
    """lowest skin row within +-half_w (x) of the centre."""
    ys, xs = np.nonzero(mask)
    tx = np.array([frame.to_tx(x, y) for x, y in zip(xs, ys)]) if len(xs) < 2 else None
    t_all = np.array([frame.to_tx(0, y)[0] for y in ys])
    x_all = np.array([frame.to_tx(x, 0)[1] for x in xs])
    sel = np.abs(x_all) <= half_w
    return float(t_all[sel].min()) if sel.any() else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--design", required=True)
    ap.add_argument("--design-landmarks", required=True, help="landmarks.json of the design (eye_l, eye_r, chin marks)")
    ap.add_argument("--render", required=True, help="front head render (render_views.py bust:0)")
    ap.add_argument("--render-views", required=True, help="views json written with the render")
    ap.add_argument("--framing", default="bust")
    ap.add_argument("--ply", required=True, help="the rendered PLY (for its Z range and centre)")
    ap.add_argument("--seed-t", type=float, default=None, help="skin seed height (default: 40%% from chin to eyes)")
    ap.add_argument("--skin-tol", type=float, default=10.0, help="Lab distance to the seed colour")
    ap.add_argument("--render-skin-tol", type=float, default=None, help="tolerance for the render (default --skin-tol)")
    ap.add_argument("--rows", type=int, default=24, help="rows from below the eyes to below the chin")
    ap.add_argument("--start-frac", type=float, default=0.3,
                    help="first row, as a fraction of the eye-to-chin distance below the eye line (eyes are not skin)")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-png", default=None)
    a = ap.parse_args()

    lm = json.loads(Path(a.design_landmarks).read_text(encoding="utf-8"))
    mk = lm["marks"]
    for k in ("eye_l", "eye_r", "chin"):
        if k not in mk:
            raise SystemExit(f"design landmarks need {k}")
    t_eye = (mk["eye_l"]["t"] + mk["eye_r"]["t"]) / 2
    t_chin = mk["chin"]["t"]
    seed_t = a.seed_t if a.seed_t is not None else t_chin + 0.4 * (t_eye - t_chin)

    dimg = np.array(Image.open(a.design).convert("RGBA"))
    rimg = np.array(Image.open(a.render).convert("RGBA"))
    views = json.loads(Path(a.render_views).read_text(encoding="utf-8"))
    d, _ = read_ply(a.ply)
    zmin, zmax = float(d["z"].min()), float(d["z"].max())
    xc = float(np.median(d["x"]))
    df = design_frame(lm)
    rf = render_frame(views, a.framing, rimg.shape[1], zmin, zmax, xc)

    dmask, dref = skin_mask(dimg, df.to_px(seed_t, 0.0), a.skin_tol, 3)
    rpatch = max(2, int(round(3 * (1.0 / lm["height_px"]) / (views["units_per_px"][a.framing] / (zmax - zmin)))))
    rmask, rref = skin_mask(rimg, rf.to_px(seed_t, 0.0), a.render_skin_tol or a.skin_tol, rpatch)

    eye_l_x, eye_r_x = mk["eye_l"]["x"], mk["eye_r"]["x"]
    d_eye = abs(eye_r_x - eye_l_x)
    t_start = t_eye - a.start_frac * (t_eye - t_chin)
    ts = np.linspace(t_start, t_chin - 0.15 * (t_eye - t_chin), a.rows)
    de = row_edges(dmask, df, ts, 0.0, 0.5 * d_eye * lm["height_px"])
    r_px_per_unit = (zmax - zmin) / views["units_per_px"][a.framing]
    re = row_edges(rmask, rf, ts, 0.0, 0.5 * d_eye * r_px_per_unit)

    i_eye = 0
    if de[i_eye] is None:
        raise SystemExit("no design skin on the first row; raise --start-frac")
    face_w = de[i_eye][1] - de[i_eye][0]
    pct = lambda v: round(100.0 * v / face_w, 2)  # noqa: E731

    rows = []
    for t, a_, b_ in zip(ts, de, re):
        r = {"t": round(float(t), 5)}
        if a_ is not None:
            r["design"] = [round(a_[0], 5), round(a_[1], 5)]
        if b_ is not None:
            r["render"] = [round(b_[0], 5), round(b_[1], 5)]
        if a_ is not None and b_ is not None:
            r["left_pct"] = pct(a_[0] - b_[0])      # + = render reaches further out on the left
            r["right_pct"] = pct(b_[1] - a_[1])
            r["width_pct"] = pct((b_[1] - b_[0]) - (a_[1] - a_[0]))
            r["centre_pct"] = pct((b_[0] + b_[1]) / 2 - (a_[0] + a_[1]) / 2)
        rows.append(r)

    half = 0.25 * d_eye
    d_chin = chin_t(dmask, df, half)
    r_chin = chin_t(rmask, rf, half)
    paired = [r for r in rows if "left_pct" in r]
    summary = {
        "face_w": round(face_w, 5),
        "rows_compared": len(paired),
        "chin_t": {"design": round(d_chin, 5), "render": round(r_chin, 5),
                   "diff_pct": pct(r_chin - d_chin)},            # + = render chin higher
        "left_abs_mean_pct": round(float(np.mean([abs(r["left_pct"]) for r in paired])), 2) if paired else None,
        "right_abs_mean_pct": round(float(np.mean([abs(r["right_pct"]) for r in paired])), 2) if paired else None,
        "left_max_pct": max((r["left_pct"] for r in paired), key=abs, default=None),
        "right_max_pct": max((r["right_pct"] for r in paired), key=abs, default=None),
        "centre_mean_pct": round(float(np.mean([r["centre_pct"] for r in paired])), 2) if paired else None,
    }
    # three segments from the first row to the chin: upper cheek, lower cheek, jaw
    seg = {}
    for name, lo, hi in (("upper", 0, 1 / 3), ("lower", 1 / 3, 2 / 3), ("jaw", 2 / 3, 1.01)):
        span = t_start - t_chin
        rs = [r for r in paired if lo <= (t_start - r["t"]) / span < hi]
        if rs:
            seg[name] = {k: round(float(np.mean([r[k] for r in rs])), 2)
                         for k in ("left_pct", "right_pct", "width_pct", "centre_pct")}
            seg[name]["rows"] = len(rs)
    summary["segments"] = seg
    rep = {"t_start": round(t_start, 5), "design": a.design, "render": a.render, "ply": a.ply, "seed_t": round(seed_t, 5),
           "skin_ref_lab": {"design": dref, "render": rref}, "summary": summary, "rows": rows}
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")

    if a.out_png:
        # overlay both outlines on the design crop and on the render, side by side
        t_top = t_eye + 0.6 * (t_eye - t_chin)
        t_bot = t_chin - 0.5 * (t_eye - t_chin)
        xr = 1.3 * face_w
        panels = []
        for img, fr, mask in ((dimg, df, dmask), (rimg, rf, rmask)):
            x0, y0 = fr.to_px(t_top, -xr)
            x1, y1 = fr.to_px(t_bot, xr)
            crop = Image.fromarray(img[..., :3]).crop((int(x0), int(y0), int(x1), int(y1)))
            m = Image.fromarray((mask * 255).astype(np.uint8)).crop((int(x0), int(y0), int(x1), int(y1)))
            crop = crop.resize((512, int(512 * crop.height / crop.width)))
            m = m.resize(crop.size)
            tint = Image.new("RGB", crop.size, (255, 0, 255))
            crop = Image.composite(Image.blend(crop, tint, 0.25), crop, m)
            dr = ImageDraw.Draw(crop)
            sx = 512 / (x1 - x0)

            def to_c(t, x, fr=fr, x0=x0, y0=y0, sx=sx):
                px, py = fr.to_px(t, x)
                return (px - x0) * sx, (py - y0) * sx

            for key, col in (("design", (0, 200, 0)), ("render", (255, 60, 0))):
                for side in (0, 1):
                    pts = [to_c(r["t"], r[key][side]) for r in rows if key in r]
                    if len(pts) > 1:
                        dr.line(pts, fill=col, width=2)
            panels.append(crop)
        hgt = max(p.height for p in panels)
        sheet = Image.new("RGB", (1024, hgt + 24), (20, 20, 20))
        for i, p in enumerate(panels):
            sheet.paste(p, (512 * i, 24))
        ImageDraw.Draw(sheet).text((6, 4), "green = design outline, orange = render outline (left: design, right: render)",
                                   fill=(230, 230, 230))
        sheet.save(a.out_png)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
