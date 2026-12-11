#!/usr/bin/env python3
"""Automatic head swap: crop -> multi-seed head generation -> numeric ranking -> attach.

No step here asks the agent to judge, tune or fix anything. The user looks at ONE
sheet (the rank-1 head attached to the body) and answers OK / NG. On NG run
``attach --rank 2`` (then 3, ...). Nothing is regenerated for that.

Steps (``run`` does 1-4 in a row):
  1. prep      crop the head (everything above the cut line) from the front design,
               upscale it onto a 1024 canvas, record the pixel mapping.
               --frame head|bust|waist (--bust = --frame bust): crop FRAME_EXTRA head heights
               further down as the generator input; --pad draws it at PAD_FRAC size on the canvas. Head-only inputs came out flat (depth/width 0.01-0.60 against
               0.74 / 1.19 for the body's own head, 24 seeds, 2 characters, 2026-12-09).
  2. generate  generate N seeds of the head with step0_generate_ply.py (config generator),
               normalize each with step1_normalize.py --no-pitch.
  3. rank      for every seed: orthographic front render (gsplat), place it on the design
               head box (uniform scale + translation from the silhouette box, closed form),
               then measure against the design (the only reference):
                 iou   = silhouette overlap with the design head mask
                 de    = mean Lab colour difference (CIE76) inside the overlap
                 thick = median per-cell front-to-back depth / width (see thickness()); THIN when below
                         THICK_MIN x the body's own head (front-only scores reward flat heads)
                 face  = face centre line in front of the cheeks / width (reported, not ranked yet)
               rank = THIN last, then sum of the two ranks (iou high, de low); ties -> higher iou.
               Seeds with NaN/Inf are dropped before ranking.
  4. attach    put the rank-k head on the body: same uniform scale + translation in x/z,
               y from the neck band median, drop body splats above the cut, drop head
               splats below (cut - OVERLAP). Splat shapes, colours, opacities are kept.
               Renders a bust sheet (body vs attached, 0/35/-35/90/180).
               If the seam is wrong this script does not fix it: report and stop.

Usage:
  python head_swap_auto.py run --work <dir> --design 01_input/front_rgba.png \
      --body 02_gen/chosen.ply --cut-z 0.812 --config <head_config.json> [--seeds 8]
  python head_swap_auto.py attach --work <dir> --rank 2

Design pixel mapping (front_rgba.png, Z-up model units, height 1):
  px = cx + x * h,  py = foot - z * h   with cx/foot/h from 01_input/landmarks.json
  (centre_x_px, bbox[3], height_px) or --map cx,foot,h.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ply_io import read_ply, write_ply  # noqa: E402

C0 = 0.28209479177387814
CANVAS = 1024
LONG_EDGE = 860          # crop long edge on the canvas (same as part_swap.md)
EDGE_SHAVE = 1           # design px shaved off the outline (white fringe), fixed
BG_MIN, BG_SAT, BG_BLOB = 170, 25, 20   # inner background key: min rgb, max-min, blob px
BG_RING_TOL = 30         # keyed blobs must be within this of the outline-fringe colour
FRAME_EXTRA = {"head": 0.0, "bust": 1.0, "waist": 2.5}   # crop this many head heights below the cut
PAD_FRAC = 0.5           # --pad: crop long edge = PAD_FRAC x LONG_EDGE on the canvas (fixed)
THICK_MIN = 0.5          # drop seeds thinner than this fraction of the body head (depth/width), fixed
OVERLAP = 0.01           # head kept this far below the cut (model units), fixed
SCORE_SCALE = 4          # design pixels -> scoring pixels
ANGLES = "0,35,-35,90,180"


# ---------------------------------------------------------------- utilities
def load_state(work: Path) -> dict:
    p = work / "head_swap.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_state(work: Path, state: dict) -> None:
    (work / "head_swap.json").write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def design_map(design: Path, map_arg: str | None) -> tuple[float, float, float]:
    if map_arg:
        cx, foot, h = (float(v) for v in map_arg.split(","))
        return cx, foot, h
    lm = json.loads((design.parent / "landmarks.json").read_text(encoding="utf-8"))
    return float(lm["centre_x_px"]), float(lm["bbox"][3]), float(lm["height_px"])


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb, 0, 1)
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def render_front_ortho(data, px_per_unit: float, cx: float, cy: float, w: int, h: int):
    """Orthographic front view (camera at -Y looking +Y). u = cx + x*k, v = cy - z*k."""
    import torch
    from gsplat import rasterization

    dev = "cuda"
    xyz = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float32)
    quat = np.column_stack([data[f"rot_{i}"] for i in range(4)]).astype(np.float32)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True) + 1e-12
    scale = np.exp(np.column_stack([data[f"scale_{i}"] for i in range(3)])).astype(np.float32)
    opac = (1 / (1 + np.exp(-data["opacity"].astype(np.float64)))).astype(np.float32)
    rgb = np.clip(0.5 + C0 * np.column_stack([data[f"f_dc_{i}"] for i in range(3)]), 0, 1).astype(np.float32)
    view = torch.tensor([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 10], [0, 0, 0, 1]], dtype=torch.float32, device=dev)
    K = torch.tensor([[px_per_unit, 0, cx], [0, px_per_unit, cy], [0, 0, 1]], dtype=torch.float32, device=dev)
    t = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
    colors, alphas, _ = rasterization(t(xyz), t(quat), t(scale), t(opac), t(rgb), view[None], K[None], w, h,
                                      camera_model="ortho", near_plane=0.01, far_plane=100.0)
    return colors[0].cpu().numpy(), alphas[0, ..., 0].cpu().numpy()


def front_box(data) -> tuple[float, float, float, float]:
    """Silhouette box (x0, x1, z0, z1) of a model, from an ortho render, in model units."""
    xyz = np.column_stack([data["x"], data["z"]])
    lo, hi = np.percentile(xyz, 0.1, axis=0), np.percentile(xyz, 99.9, axis=0)
    pad = 0.05 * float((hi - lo).max())
    k = 1024 / float((hi - lo).max() + 2 * pad)
    cx, cy = (-lo[0] + pad) * k, (hi[1] + pad) * k
    w = int((hi[0] - lo[0] + 2 * pad) * k) + 1
    h = int((hi[1] - lo[1] + 2 * pad) * k) + 1
    _, a = render_front_ortho(data, k, cx, cy, w, h)
    ys, xs = np.where(a > 0.5)
    return ((xs.min() - cx) / k, (xs.max() - cx) / k, (cy - ys.max()) / k, (cy - ys.min()) / k)


def placement(state: dict, data) -> tuple[float, float, float]:
    """Uniform scale s and x/z offsets so the head silhouette box matches the design head box."""
    x0, x1, z0, z1 = front_box(data)
    d = state.get("design_gen_box", state["design_head_box"])   # x0, x1, z0(crop bottom), z1(top)
    s = (d[3] - d[2]) / (z1 - z0)          # height: top of head .. crop bottom
    tz = d[3] - z1 * s                     # tops line up
    tx = 0.5 * (d[0] + d[1]) - 0.5 * (x0 + x1) * s
    return float(s), float(tx), float(tz)


def thickness(data, cut: float, top: float, n: int = 24) -> float:
    """front-to-back depth of the head, robust to ribbons / stray splats.

    Opaque splats at 20-80 % of the head height are binned on the front view (n x n cells
    over x and z); per cell the y extent (10-90 percentile) is taken, and the median cell
    extent is divided by the head width. A billboard head gives ~0 even with ribbons
    sticking out (the old 2-98 percentile band gave 0.50 for a 0.009 board, 2026-12-09)."""
    hh = top - cut
    op = 1 / (1 + np.exp(-data["opacity"].astype(np.float64)))
    b = (op > 0.5) & (data["z"] > cut + 0.2 * hh) & (data["z"] < cut + 0.8 * hh)
    if b.sum() < 200:
        return 0.0
    x, y, z = data["x"][b], data["y"][b], data["z"][b]
    x0, x1 = np.percentile(x, [5, 95])
    w = max(x1 - x0, 1e-9)
    ix = np.clip(((x - x0) / w * n).astype(int), 0, n - 1)
    iz = np.clip(((z - z.min()) / max(np.ptp(z), 1e-9) * n).astype(int), 0, n - 1)
    cell = ix * n + iz
    ext = [np.ptp(np.percentile(y[cell == c], [10, 90])) for c in np.unique(cell) if (cell == c).sum() >= 20]
    return float(np.median(ext) / w) if ext else 0.0


def face_relief(data, cut: float, top: float) -> float:
    """how far the face centre line stands in front of the cheeks, / head width (median of
    8 bands at 10-50 % of the head height; front surface = 2nd percentile of y)."""
    hh = top - cut
    op = 1 / (1 + np.exp(-data["opacity"].astype(np.float64)))
    x, y, z = data["x"], data["y"], data["z"]
    b = (op > 0.5) & (z > cut + 0.10 * hh) & (z < cut + 0.50 * hh)
    if b.sum() < 200:
        return 0.0
    xc = float(np.median(x[b]))
    w = np.ptp(np.percentile(x[b], [2, 98]))
    out = []
    for z0 in np.linspace(cut + 0.10 * hh, cut + 0.45 * hh, 8):
        sb = b & (z >= z0) & (z < z0 + 0.05 * hh)
        c = sb & (np.abs(x - xc) < 0.06 * w)
        e = sb & (np.abs(np.abs(x - xc) - 0.33 * w) < 0.05 * w)
        if c.sum() >= 10 and e.sum() >= 10:
            out.append((np.percentile(y[e], 2) - np.percentile(y[c], 2)) / w)
    return float(np.median(out)) if out else 0.0


def scaled(data, s: float, t: tuple[float, float, float]):
    out = data.copy()
    for k, o in zip("xyz", t):
        out[k] = data[k] * s + o
    for i in range(3):
        out[f"scale_{i}"] = data[f"scale_{i}"] + np.log(s)
    return out


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------- steps
def cmd_prep(a) -> None:
    work = Path(a.work)
    (work / "input").mkdir(parents=True, exist_ok=True)
    design = Path(a.design)
    img = np.array(Image.open(design).convert("RGBA"))
    cx, foot, h = design_map(design, a.map)
    cut_row = int(round(foot - a.cut_z * h))
    alpha = img[..., 3] > 127
    head_a = alpha.copy()
    head_a[cut_row:] = False
    ys, xs = np.where(head_a)
    hx0, hx1, y0 = int(xs.min()), int(xs.max()) + 1, int(ys.min())
    head_box = [(hx0 - cx) / h, (hx1 - cx) / h, a.cut_z, (foot - y0) / h]
    # generator input: head only (cut line) or bust (BUST_EXTRA head heights further down)
    frame = "bust" if a.bust else a.frame
    gen_bottom_z = a.cut_z - FRAME_EXTRA[frame] * (head_box[3] - a.cut_z)
    gen_row = int(round(foot - gen_bottom_z * h))
    gen_a = alpha.copy()
    gen_a[gen_row:] = False
    xs = np.where(gen_a)[1]
    x0, x1, y1 = int(xs.min()), int(xs.max()) + 1, gen_row
    # hard edge (fixed): alpha>127, shave EDGE_SHAVE design px (white matting fringe),
    # fill hidden RGB with the nearest kept colour, upscale, re-threshold alpha.
    from scipy.ndimage import binary_erosion, distance_transform_edt
    full = img[..., 3] > 127               # erode on the whole figure so the cut line is not an edge
    # background left inside hair loops: light, grey, blob-sized (fixed thresholds)
    from scipy.ndimage import label, sum as nd_sum, binary_dilation
    rgbi = img[..., :3].astype(int)
    # only when the matting fringe (2 px ring inside the outline) is light, and only blobs of
    # that colour: a dark background leaves nothing to key, and eye whites must survive
    ring = full & ~binary_erosion(full, iterations=2)
    ring_col = np.median(rgbi[ring], axis=0)
    light = full & (rgbi.min(-1) > BG_MIN) & (rgbi.max(-1) - rgbi.min(-1) < BG_SAT)         & (np.abs(rgbi - ring_col).max(-1) < BG_RING_TOL)
    if ring_col.min() <= BG_MIN:
        light[:] = False
    lab, n = label(light)
    sizes = nd_sum(light, lab, range(1, n + 1)) if n else np.array([])
    bg = np.isin(lab, 1 + np.flatnonzero(sizes >= BG_BLOB))
    bg = binary_dilation(bg, iterations=1) & full
    full &= ~bg
    bg_removed = int(bg[:gen_row].sum())
    m = binary_erosion(full, iterations=EDGE_SHAVE)[y0:y1, x0:x1]
    rgb = img[y0:y1, x0:x1, :3]
    _, (iy, ix) = distance_transform_edt(~m, return_indices=True)
    rgb = rgb[iy, ix]
    mask_png = work / "input" / "design_head_mask.png"   # cleaned mask in design pixels (used by rank)
    hm = binary_erosion(full, iterations=EDGE_SHAVE)[y0:cut_row, hx0:hx1]
    Image.fromarray((hm * 255).astype(np.uint8)).save(mask_png)
    k = LONG_EDGE * (PAD_FRAC if a.pad else 1.0) / max(m.shape)
    cw, ch = int(round(m.shape[1] * k)), int(round(m.shape[0] * k))
    up_rgb = np.array(Image.fromarray(rgb).resize((cw, ch), Image.LANCZOS))
    up_a = np.array(Image.fromarray((m * 255).astype(np.uint8)).resize((cw, ch), Image.LANCZOS))
    up = Image.fromarray(np.dstack([up_rgb, np.where(up_a > 127, 255, 0).astype(np.uint8)]))
    canvas = Image.new("RGBA", (CANVAS, CANVAS), (0, 0, 0, 0))
    ox, oy = (CANVAS - cw) // 2, (CANVAS - ch) // 2
    canvas.paste(up, (ox, oy))
    out = work / "input" / "head_crop_rgba.png"
    canvas.save(out)
    state = load_state(work)
    state.update(ring_rgb=[float(v) for v in ring_col], design=str(design), body=str(a.body), cut_z=a.cut_z, config=str(a.config),
                 design_map=[cx, foot, h], crop_px=[hx0, y0, hx1, cut_row], gen_crop_px=[x0, y0, x1, y1],
                 crop_scale=k, crop_offset=[ox, oy], crop_image=str(out), bg_removed_px=bg_removed,
                 frame=frame, pad=bool(a.pad), design_head_box=head_box,
                 design_gen_box=[(x0 - cx) / h, (x1 - cx) / h, gen_bottom_z, head_box[3]])
    save_state(work, state)
    print(json.dumps({"crop_image": str(out), "crop_px": [x0, y0, x1, y1], "upscale": round(k, 3), "bg_removed_px": bg_removed}, indent=1))


def cmd_generate(a) -> None:
    work = Path(a.work)
    state = load_state(work)
    seeds = [int(v) for v in a.seed_list.split(",")] if a.seed_list else list(range(1, a.seeds + 1))
    cfg = json.loads(Path(state["config"]).read_text(encoding="utf-8"))
    cfg["work_dir"] = str(work)
    gen_cfg = work / "head_gen_config.json"
    gen_cfg.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    py = sys.executable
    run([py, str(HERE / "step0_generate_ply.py"), "--config", str(gen_cfg), "--image", state["crop_image"],
         "--seeds", ",".join(map(str, seeds))] + (["--points", str(a.points)] if a.points else []))
    norm = work / "norm"
    norm.mkdir(exist_ok=True)
    made = []
    for seed in seeds:
        raws = sorted((work / "outputs").glob(f"step0_raw_*_s{seed}.ply"))
        if not raws:
            print(f"[warn] seed {seed}: no raw PLY", flush=True)
            continue
        dst = norm / f"head_s{seed}.ply"
        src = "idol" if "_idol_" in raws[-1].name else "triposplat"
        run([py, str(HERE / "step1_normalize.py"), str(raws[-1]), str(dst), "--no-pitch", "--source", src])
        made.append({"seed": seed, "ply": str(dst)})
    state["seeds"] = made
    save_state(work, state)


def cmd_rank(a) -> None:
    work = Path(a.work)
    state = load_state(work)
    design = np.array(Image.open(state["design"]).convert("RGBA")).astype(np.float32) / 255
    cx, foot, h = state["design_map"]
    x0, y0, x1, y1 = state["crop_px"]
    S = SCORE_SCALE
    ref = Image.fromarray((design[y0:y1, x0:x1] * 255).astype(np.uint8))
    ref = np.array(ref.resize(((x1 - x0) * S, (y1 - y0) * S), Image.LANCZOS)).astype(np.float32) / 255
    mpath = work / "input" / "design_head_mask.png"
    if mpath.exists():
        dm = Image.open(mpath).resize(((x1 - x0) * S, (y1 - y0) * S), Image.NEAREST)
        ref_mask = np.array(dm) > 127
    else:
        ref_mask = ref[..., 3] > 0.5
    ref_lab = srgb_to_lab(ref[..., :3])
    rows = []
    (work / "rank").mkdir(exist_ok=True)
    cut, top = state["design_head_box"][2], state["design_head_box"][3]
    body_data, _ = read_ply(state["body"])
    body_thick = thickness(body_data, cut, top)
    state["body_thickness"] = round(body_thick, 3)
    body_face = face_relief(body_data, cut, top)
    state["body_face_relief"] = round(body_face, 3)
    for item in state["seeds"]:
        data, _ = read_ply(item["ply"])
        names = [n for n in data.dtype.names if np.issubdtype(data.dtype[n], np.floating)]
        bad = int(sum((~np.isfinite(data[n])).sum() for n in names))
        if bad:
            rows.append({**item, "dropped": f"nan/inf {bad}"})
            continue
        s, tx, tz = placement(state, data)
        placed = scaled(data, s, (tx, 0.0, tz))
        col, alp = render_front_ortho(placed, h * S, (cx - x0) * S, (foot - y0) * S, (x1 - x0) * S, (y1 - y0) * S)
        m = alp > 0.5
        inter, union = m & ref_mask, m | ref_mask
        iou = float(inter.sum() / max(union.sum(), 1))
        de = float(np.linalg.norm(srgb_to_lab(col) - ref_lab, axis=-1)[inter].mean()) if inter.any() else 999.0
        shot = work / "rank" / f"front_s{item['seed']}.png"
        Image.fromarray((np.dstack([col, alp]) * 255).clip(0, 255).astype(np.uint8)).save(shot)
        th = thickness(placed, cut, top)
        fr = face_relief(placed, cut, top)
        rows.append({**item, "iou": round(iou, 4), "de": round(de, 2), "thick": round(th, 3), "face": round(fr, 3),
                     "thin": th < THICK_MIN * body_thick, "scale": s, "tx": tx, "tz": tz,
                     "points": int(len(data)), "front": str(shot)})
    ok = [r for r in rows if "dropped" not in r]
    r_iou = {id(r): i for i, r in enumerate(sorted(ok, key=lambda r: -r["iou"]))}
    r_de = {id(r): i for i, r in enumerate(sorted(ok, key=lambda r: r["de"]))}
    # thin seeds (sticker heads) go after every thick one; order inside each group by rank sum
    ok.sort(key=lambda r: (r["thin"], r_iou[id(r)] + r_de[id(r)], -r["iou"]))
    for i, r in enumerate(ok, 1):
        r["rank"] = i
    state["ranking"] = ok
    state["dropped"] = [r for r in rows if "dropped" in r]
    save_state(work, state)
    for r in ok:
        print(f"rank {r['rank']}: seed {r['seed']}  iou {r['iou']:.4f}  dE {r['de']:.2f}  thick {r['thick']:.3f}  face {r['face']:.3f}"
              + ("  THIN" if r["thin"] else ""))
    print(f"body thickness {body_thick:.3f}  (THIN = below {THICK_MIN * body_thick:.3f})  body face {body_face:.3f}")
    for r in state["dropped"]:
        print(f"dropped: seed {r['seed']} ({r['dropped']})")


def cmd_attach(a) -> None:
    work = Path(a.work)
    state = load_state(work)
    pick = next(r for r in state["ranking"] if r["rank"] == a.rank)
    if pick.get("thin") and not getattr(a, "allow_thin", False):
        sys.exit(f"rank {a.rank} (seed {pick['seed']}) is THIN (thick {pick['thick']} < "
                 f"{THICK_MIN} x body {state.get('body_thickness')}): no usable head, keep the body head. "
                 "--allow-thin attaches it anyway.")
    cut = float(state["cut_z"])
    body, _ = read_ply(state["body"])
    head, _ = read_ply(pick["ply"])
    head = scaled(head, pick["scale"], (pick["tx"], 0.0, pick["tz"]))
    # depth: neck band medians (closed form)
    band = 0.02
    bz = (body["z"] > cut - band) & (body["z"] <= cut)
    hz = (head["z"] > cut - OVERLAP) & (head["z"] <= cut - OVERLAP + band)
    if not hz.any():
        hz = head["z"] <= np.percentile(head["z"], 2)
    ty = float(np.median(body["y"][bz]) - np.median(head["y"][hz]))
    head["y"] = head["y"] + ty
    keep_b = body["z"] <= cut
    keep_h = head["z"] >= cut - OVERLAP
    names = body.dtype.names
    head_c = np.zeros(int(keep_h.sum()), dtype=body.dtype)
    for n in names:
        if n in head.dtype.names:
            head_c[n] = head[n][keep_h]
    merged = np.concatenate([body[keep_b], head_c])
    out_dir = work / "attach"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"attached_rank{a.rank}_s{pick['seed']}.ply"
    write_ply(out, merged)
    report = {"rank": a.rank, "seed": pick["seed"], "iou": pick["iou"], "de": pick["de"], "ply": str(out),
              "body_points_kept": int(keep_b.sum()), "body_points_removed": int((~keep_b).sum()),
              "head_points": int(keep_h.sum()), "scale": pick["scale"], "ty": ty}
    # bust sheet: body vs attached
    py = sys.executable
    views = out_dir / "views"
    views.mkdir(exist_ok=True)
    common = ["--ref", state["body"], "--only", f"bust:{ANGLES}", "--size", "600",
              "--bust-center", str(a.bust_center), "--bust-span", str(a.bust_span), "--backend", "vork"]
    run([py, str(HERE / "render_views.py"), "--ply", state["body"], "--out", str(views / "body")] + common)
    tag = f"rank{a.rank}"
    run([py, str(HERE / "render_views.py"), "--ply", str(out), "--out", str(views / tag)] + common)
    items = []
    for name, label in (("body", "before"), (tag, f"rank{a.rank} seed{pick['seed']}")):
        for ang in ANGLES.split(","):
            v = int(ang)
            t = "000" if v == 0 else ("p" if v > 0 else "m") + f"{abs(v):03d}"
            items.append(f"{(views / f'{name}_bust_{t}.png').as_posix()}:{label} {v}")
    sheet = out_dir / f"sheet_rank{a.rank}.png"
    run([py, str(HERE / "make_sheet.py"), *items, "--out", str(sheet), "--cols", "5", "--long-edge", "1500"])
    report["sheet"] = str(sheet)
    state.setdefault("attached", {})[str(a.rank)] = report
    save_state(work, state)
    print(json.dumps(report, indent=1, ensure_ascii=False))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, full: bool):
        p.add_argument("--work", required=True)
        if full:
            p.add_argument("--design", required=True)
            p.add_argument("--body", required=True)
            p.add_argument("--cut-z", type=float, required=True)
            p.add_argument("--config", required=True, help="generator config (idol / triposplat settings)")
            p.add_argument("--map", default=None, help="cx,foot,h design pixel mapping (default: landmarks.json)")

    for name in ("run", "prep"):
        p = sub.add_parser(name)
        common(p, True)
        p.add_argument("--bust", action="store_true", help="same as --frame bust")
        p.add_argument("--frame", choices=sorted(FRAME_EXTRA), default="head",
                       help="generator input: head / bust / waist (FRAME_EXTRA head heights below the cut)")
        p.add_argument("--pad", action="store_true", help="draw the crop at PAD_FRAC size on the canvas (margin)")
        if name == "run":
            p.add_argument("--seeds", type=int, default=8)
            p.add_argument("--seed-list", default=None)
            p.add_argument("--points", type=int, default=None)
            p.add_argument("--bust-center", type=float, default=0.885)
            p.add_argument("--bust-span", type=float, default=0.24)
    p = sub.add_parser("generate")
    common(p, False)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--seed-list", default=None)
    p.add_argument("--points", type=int, default=None)
    p = sub.add_parser("rank")
    common(p, False)
    p = sub.add_parser("attach")
    common(p, False)
    p.add_argument("--rank", type=int, default=1)
    p.add_argument("--allow-thin", action="store_true", help="attach even when the pick is THIN")
    p.add_argument("--bust-center", type=float, default=0.885)
    p.add_argument("--bust-span", type=float, default=0.24)
    a = ap.parse_args()

    if a.cmd == "prep":
        cmd_prep(a)
    elif a.cmd == "generate":
        cmd_generate(a)
    elif a.cmd == "rank":
        cmd_rank(a)
    elif a.cmd == "attach":
        cmd_attach(a)
    else:
        cmd_prep(a)
        cmd_generate(a)
        cmd_rank(a)
        a.rank = 1
        cmd_attach(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
