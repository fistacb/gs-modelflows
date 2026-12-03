"""3DGS -> Sprite Stacking Extractor & Effect Renderer (gs-to-sprite).

Converts any upright Z-up 3DGS .ply (character v1/master.ply or static prop v1_prop/prop.ply)
into a horizontal Z-slice Sprite Stack sheet (.png) + metadata (.json), with optional:
  - 3 fidelity presets:
      * pixel   : 48px retro pixel-art stack (unified palette, NEAREST, global 1px outline)
      * anime   : 144px smooth cel-shaded anime stack (anti-aliased rotation, 2px smooth ink)
      * ultrahd : 256px crisp Ultra-HD stack (~230 layers, sharp facial/outfit detail)
  - Effect GIF/MP4 rendering (--effect spin|sway|bounce|slice_cut|teleport|morph)
  - Topology-free 360-deg magical morphing into a second .ply (--morph-ply)
    or resolution-upgrade evolution (--upgrade-from-px 24)
  - Self-contained offline HTML5 Canvas interactive viewer (--export-html)
"""
import argparse
import base64
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

SH_C0 = 0.28209479177387814


def load_ply_splats(path: Path):
    """Fast binary_little_endian 3DGS PLY loader returning xyz, rgb (0..1), opacity (0..1), scale."""
    with open(path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            header_lines.append(line)
            if line == "end_header":
                break
        n_verts = 0
        props = []
        in_vertex = False
        for line in header_lines:
            if line.startswith("element vertex "):
                n_verts = int(line.split()[-1])
                in_vertex = True
            elif line.startswith("element "):
                in_vertex = False
            elif in_vertex and line.startswith("property "):
                parts = line.split()
                props.append((parts[1], parts[2]))
        type_map = {"float": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4"}
        dtype = np.dtype([(name, type_map[t]) for t, name in props])
        data = np.frombuffer(f.read(n_verts * dtype.itemsize), dtype=dtype)

    xyz = np.stack([data["x"], data["y"], data["z"]], axis=-1).astype(np.float32)
    if "f_dc_0" in data.dtype.names:
        dc = np.stack([data["f_dc_0"], data["f_dc_1"], data["f_dc_2"]], axis=-1).astype(np.float32)
        rgb = np.clip(0.5 + SH_C0 * dc, 0.0, 1.0)
    elif "red" in data.dtype.names:
        rgb = np.stack([data["red"], data["green"], data["blue"]], axis=-1).astype(np.float32) / 255.0
    else:
        rgb = np.ones((len(xyz), 3), dtype=np.float32) * 0.8

    if "opacity" in data.dtype.names:
        op_raw = data["opacity"].astype(np.float32)
        opacity = 1.0 / (1.0 + np.exp(-np.clip(op_raw, -12.0, 12.0)))
    else:
        opacity = np.ones(len(xyz), dtype=np.float32)

    if "scale_0" in data.dtype.names:
        sc = np.exp(np.clip(np.stack([data["scale_0"], data["scale_1"], data["scale_2"]], axis=-1), -10.0, 3.0))
        scale = sc.mean(axis=-1).astype(np.float32)
    else:
        scale = np.full(len(xyz), 0.01, dtype=np.float32)
    return xyz, rgb, opacity, scale


def extract_slices(ply_path: Path, mode: str = "pixel", xy_res: int = 0, z_slices: int = 0, n_colors: int = 48):
    """Extract horizontal Z-slices from a 3DGS .ply in 'pixel', 'anime', or 'ultrahd' mode."""
    presets = {
        "pixel":   (48,  52,  4, 0.0,  0.0,  24.0, 12,  True),
        "anime":   (144, 128, 10, 0.80, 0.90, 28.0, 60,  False),
        "ultrahd": (256, 240, 14, 0.75, 0.35, 26.0, 200, False),
    }
    def_xy, def_z, pad, dens_sig, col_sig, thr_pct, min_cc, quantize = presets[mode]
    xy_res = xy_res or def_xy
    z_slices = z_slices or def_z
    pad = max(2, min(pad, xy_res // 8))

    xyz, rgb, opacity, scale = load_ply_splats(ply_path)
    keep = opacity > (0.10 if mode == "pixel" else 0.07)
    xyz, rgb, opacity, scale = xyz[keep], rgb[keep], opacity[keep], scale[keep]

    lo_xy = np.percentile(xyz[:, :2], 0.6, axis=0)
    hi_xy = np.percentile(xyz[:, :2], 99.4, axis=0)
    z_lo = float(np.percentile(xyz[:, 2], 0.3))
    z_hi = float(np.percentile(xyz[:, 2], 99.7))

    cx, cy = 0.5 * (lo_xy[0] + hi_xy[0]), 0.5 * (lo_xy[1] + hi_xy[1])
    span_xy = float(max(hi_xy[0] - lo_xy[0], hi_xy[1] - lo_xy[1], 1e-4))
    span_z = float(max(z_hi - z_lo, 1e-4))

    vox_size = max(span_xy / (xy_res - 2 * pad), span_z / max(4, z_slices - 4))
    gx = np.round((xyz[:, 0] - cx) / vox_size + xy_res * 0.5).astype(np.int32)
    gy = np.round((xyz[:, 1] - cy) / vox_size + xy_res * 0.5).astype(np.int32)
    gz = np.round((xyz[:, 2] - z_lo) / vox_size + 2.0).astype(np.int32)

    valid = (gx >= 0) & (gx < xy_res) & (gy >= 0) & (gy < xy_res) & (gz >= 0) & (gz < z_slices)
    gx, gy, gz = gx[valid], gy[valid], gz[valid]
    rgb_v, op_v, sc_v = rgb[valid], opacity[valid], scale[valid]

    w_grid = np.zeros((z_slices, xy_res, xy_res), dtype=np.float32)
    c_grid = np.zeros((z_slices, xy_res, xy_res, 3), dtype=np.float32)
    wt = op_v * np.clip(sc_v / vox_size, 0.30, 2.4)

    np.add.at(w_grid, (gz, gy, gx), wt)
    for ch in range(3):
        np.add.at(c_grid[..., ch], (gz, gy, gx), wt * rgb_v[:, ch])

    nbr_w = 0.32 if mode == "pixel" else 0.42
    for dz, dy, dx in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]:
        nz, ny, nx = gz + dz, gy + dy, gx + dx
        m = (nz >= 0) & (nz < z_slices) & (ny >= 0) & (ny < xy_res) & (nx >= 0) & (nx < xy_res)
        w2 = wt[m] * nbr_w
        np.add.at(w_grid, (nz[m], ny[m], nx[m]), w2)
        for ch in range(3):
            np.add.at(c_grid[..., ch], (nz[m], ny[m], nx[m]), w2 * rgb_v[m, ch])

    w_eval = ndimage.gaussian_filter(w_grid, sigma=dens_sig) if dens_sig > 0 else w_grid
    pos = w_eval[w_eval > 0]
    thr = float(np.percentile(pos, thr_pct)) if len(pos) > 0 else 0.1
    occ = w_eval >= thr
    occ = ndimage.binary_closing(occ, iterations=1)
    lbl, n_cc = ndimage.label(occ)
    if n_cc > 1:
        counts = np.bincount(lbl.ravel())
        keep_cc = counts >= max(min_cc, int(counts[1:].max() * 0.01))
        keep_cc[0] = False
        occ = keep_cc[lbl]
    for z in range(z_slices):
        if occ[z].any():
            occ[z] = ndimage.binary_fill_holes(occ[z])

    non_empty_z = np.where(occ.any(axis=(1, 2)))[0]
    z0, z1 = int(non_empty_z[0]), int(non_empty_z[-1]) + 1
    occ = occ[z0:z1]
    w_grid = w_grid[z0:z1]
    c_grid = c_grid[z0:z1]
    nz_used = occ.shape[0]

    has_c = w_grid > 1e-6
    rgb_vol = np.zeros_like(c_grid)
    rgb_vol[has_c] = c_grid[has_c] / w_grid[has_c, None]

    if col_sig > 0:
        for ch in range(3):
            num = ndimage.gaussian_filter(rgb_vol[..., ch] * has_c, sigma=col_sig)
            den = ndimage.gaussian_filter(has_c.astype(np.float32), sigma=col_sig)
            m = den > 1e-4
            rgb_vol[..., ch][m] = num[m] / den[m]

    if occ.any() and (~has_c & occ).any():
        _, idxs = ndimage.distance_transform_edt(~has_c, return_indices=True)
        fm = occ & (~has_c)
        rgb_vol[fm] = rgb_vol[idxs[0][fm], idxs[1][fm], idxs[2][fm]]

    luma = 0.299 * rgb_vol[..., 0] + 0.587 * rgb_vol[..., 1] + 0.114 * rgb_vol[..., 2]
    sat_fac = 1.24 if mode == "anime" else 1.18
    rgb_vol = np.clip(luma[..., None] + (rgb_vol - luma[..., None]) * sat_fac, 0.0, 1.0)
    if mode == "anime":
        cel_luma = np.round(luma * 4.5) / 4.5
        t_luma = 0.45 * cel_luma + 0.55 * luma
        ratio = np.clip((t_luma + 0.04) / (luma + 0.04), 0.74, 1.30)
        rgb_vol = np.clip(rgb_vol * ratio[..., None] * 1.06 + 0.02, 0.0, 1.0)
    else:
        rgb_vol = np.clip(rgb_vol * 1.06 + 0.015, 0.0, 1.0)

    if mode == "pixel":
        alpha_u8 = (occ * 255).astype(np.uint8)
    else:
        alpha_f = ndimage.gaussian_filter(occ.astype(np.float32), sigma=0.45)
        alpha_u8 = np.clip((alpha_f - 0.18) / 0.60 * 255.0, 0, 255).astype(np.uint8)

    rgba = np.zeros((nz_used, xy_res, xy_res, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb_vol * 255.0, 0, 255).astype(np.uint8)
    rgba[..., 3] = alpha_u8
    rgba = rgba[:, ::-1, :, :]  # front (-Y in Blender) -> bottom

    strip_rgb = rgba[..., :3].transpose(1, 0, 2, 3).reshape(xy_res, nz_used * xy_res, 3)
    strip_a = rgba[..., 3].transpose(1, 0, 2).reshape(xy_res, nz_used * xy_res)
    if quantize and n_colors > 0:
        q_rgb = np.array(
            Image.fromarray(strip_rgb, mode="RGB")
            .quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
            .convert("RGB")
        )
    else:
        q_rgb = strip_rgb

    strip_rgba = np.zeros((xy_res, nz_used * xy_res, 4), dtype=np.uint8)
    strip_rgba[..., :3] = q_rgb
    strip_rgba[..., 3] = strip_a
    strip_pil = Image.fromarray(strip_rgba, mode="RGBA")
    slices = [strip_pil.crop((i * xy_res, 0, (i + 1) * xy_res, xy_res)) for i in range(nz_used)]
    return slices, strip_pil


def render_effect_frames(slices, mode: str, effect: str, n_frames: int = 36, out_size: int = 360, slices_b=None):
    """Render an animated sequence of Sprite Stacking frames with global silhouette outline & height AO."""
    n = len(slices)
    sw = slices[0].width
    is_pixel = (mode == "pixel")
    resamp = Image.Resampling.NEAREST if is_pixel else Image.Resampling.BILINEAR
    step = (1.0 if is_pixel else (1.18 if mode == "anime" else 1.10))
    work_sz = (out_size // 3) if is_pixel else out_size
    cx = work_sz // 2
    base_y = int(work_sz * 0.78)
    cut_i = int(n * 0.45)

    frames = []
    for fi in range(n_frames):
        u = fi / max(1, n_frames - 1)
        ang = u * 360.0
        layer = Image.new("RGBA", (work_sz, work_sz), (0, 0, 0, 0))

        # Effect parameters
        max_i = n
        morph_z = -0.3
        if effect == "teleport":
            p = (u / 0.55) if u < 0.55 else (1.0 if u < 0.85 else max(0.05, 1.0 - (u - 0.85) / 0.15))
            max_i = max(1, int(round(p * n)))
        elif effect == "morph" and slices_b is not None:
            e = 0.5 - 0.5 * math.cos(u * math.pi)
            morph_z = -0.10 + 1.25 * e

        for i in range(max_i):
            frac = i / max(1, n - 1)
            dx, dy = 0.0, 0.0
            sx_m = 1.0
            if effect == "sway":
                dx = math.sin(u * 2.0 * math.pi) * (frac ** 1.7) * (2.5 if is_pixel else 8.0)
            elif effect == "bounce":
                b = abs(math.sin(u * 2.0 * math.pi * 2.0))
                dy = -b * (4.0 if is_pixel else 14.0)
            elif effect == "slice_cut" and i >= cut_i:
                sl_f = math.sin(min(1.0, max(0.0, (u - 0.25) / 0.5)) * math.pi)
                dx = sl_f * (12.0 if is_pixel else 38.0)
                dy = sl_f * sl_f * (4.0 if is_pixel else 12.0)

            sl = slices[i]
            if effect == "morph" and slices_b is not None:
                bi = min(len(slices_b) - 1, int(round(frac * (len(slices_b) - 1))))
                if frac < morph_z:
                    sl = slices_b[bi]

            rot = sl.rotate(-ang, resample=resamp, expand=True)
            arr = np.array(rot, dtype=np.float32)
            ao = 0.78 + 0.28 * (frac ** 0.85)
            arr[..., :3] = np.clip(arr[..., :3] * ao, 0, 255)
            if effect == "teleport" and i >= max_i - 2 and max_i < n:
                m_a = arr[..., 3] > 60
                arr[m_a, 0] = np.minimum(255, arr[m_a, 0] * 0.5 + 110)
                arr[m_a, 1] = np.minimum(255, arr[m_a, 1] * 0.5 + 210)
                arr[m_a, 2] = 255
            rot_im = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
            px = int(round(cx + dx - rot_im.width * 0.5))
            py = int(round(base_y + dy - rot_im.height * 0.5 - i * step))
            layer.alpha_composite(rot_im, (px, py))

        # Background + ground shadow + global outer silhouette outline
        bg = Image.new("RGBA", (work_sz, work_sz), (22, 26, 40, 255))
        dr = ImageDraw.Draw(bg)
        dr.ellipse([cx - work_sz * 0.40, base_y - work_sz * 0.13, cx + work_sz * 0.40, base_y + work_sz * 0.16],
                   fill=(34, 40, 58, 255))
        dr.ellipse([cx - sw * 0.34, base_y - sw * 0.14, cx + sw * 0.34, base_y + sw * 0.18],
                   fill=(14, 17, 28, 210))

        a_np = np.array(layer.split()[-1], dtype=np.float32) / 255.0
        if is_pixel:
            a_bin = a_np > 0.5
            dil = ndimage.binary_dilation(a_bin, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
            out_a = (dil & (~a_bin)).astype(np.float32)
        else:
            a_dil = ndimage.grey_dilation(a_np, size=(5, 5))
            a_soft = ndimage.gaussian_filter(a_dil, sigma=0.6)
            out_a = np.clip((a_soft - a_np) * 1.65, 0.0, 1.0)

        ink = np.zeros((work_sz, work_sz, 4), dtype=np.uint8)
        ink[..., :3] = (26, 18, 34)
        ink[..., 3] = (out_a * 245).astype(np.uint8)
        bg.alpha_composite(Image.fromarray(ink, mode="RGBA"))
        bg.alpha_composite(layer)

        rgb_out = bg.convert("RGB")
        if is_pixel:
            rgb_out = rgb_out.resize((out_size, out_size), Image.Resampling.NEAREST)
        frames.append(rgb_out)
    return frames


def export_html_viewer(strip_pil: Image.Image, xy_res: int, n_slices: int, title: str, out_html: Path):
    """Export a zero-dependency interactive HTML5 Canvas Sprite Stacking viewer with embedded base64 slices."""
    bio = io.BytesIO()
    strip_pil.save(bio, format="PNG")
    b64 = base64.b64encode(bio.getvalue()).decode("ascii")
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>{title} — Sprite Stack Viewer</title>
<style>
  body {{ margin:0; background:#101420; color:#e8eeff; font-family:system-ui,sans-serif; display:flex; flex-direction:column; align-items:center; padding:18px; }}
  canvas {{ background:#161b2b; border:1px solid #2b3554; border-radius:12px; image-rendering:pixelated; cursor:grab; }}
  .bar {{ display:flex; flex-wrap:wrap; gap:10px; margin-top:12px; align-items:center; justify-content:center; }}
  button {{ background:#242e4a; color:#fff; border:1px solid #3c4a74; border-radius:8px; padding:7px 12px; cursor:pointer; }}
  button:hover {{ border-color:#7aa2ff; }}
</style></head><body>
<h2 style="margin:0 0 10px">{title} ({xy_res}x{xy_res} x {n_slices} slices)</h2>
<canvas id="c" width="480" height="480"></canvas>
<div class="bar">
  <label>Spin <input id="sp" type="range" min="0" max="2" step="0.05" value="0.35"></label>
  <button id="bTele">Teleport</button>
  <button id="bBounce">Bounce</button>
  <button id="bCut">Slice Cut</button>
</div>
<script>
const SW={xy_res}, N={n_slices};
const img=new Image(); img.src="data:image/png;base64,{b64}";
const c=document.getElementById("c"), ctx=c.getContext("2d"); ctx.imageSmoothingEnabled=false;
const buf=document.createElement("canvas"); buf.width=160; buf.height=160;
const bctx=buf.getContext("2d"); bctx.imageSmoothingEnabled=false;
let ang=0.3, drag=false, lx=0, tele=-1, bnc=-1, cut=-1;
c.onpointerdown=e=>{{drag=true;lx=e.clientX;}}; c.onpointerup=()=>drag=false;
c.onpointermove=e=>{{if(drag){{ang+=(e.clientX-lx)*0.012;lx=e.clientX;}}}};
document.getElementById("bTele").onclick=()=>tele=0;
document.getElementById("bBounce").onclick=()=>bnc=0;
document.getElementById("bCut").onclick=()=>cut=0;
let lt=performance.now();
function loop(now){{
  const dt=Math.min(0.05,(now-lt)/1000); lt=now;
  if(!drag) ang+=parseFloat(document.getElementById("sp").value)*dt;
  let maxI=N;
  if(tele>=0){{ tele+=dt*0.9; maxI=tele<0.45?Math.max(1,Math.round((1-tele/0.45)*N)):(tele<1?Math.max(1,Math.round(((tele-0.45)/0.55)*N)):N); if(tele>=1)tele=-1; }}
  if(bnc>=0){{ bnc+=dt*1.5; if(bnc>=1)bnc=-1; }}
  if(cut>=0){{ cut+=dt*1.0; if(cut>=1)cut=-1; }}
  bctx.clearRect(0,0,160,160);
  const step=Math.min(1.0, 56/N);
  for(let i=0;i<maxI;i++){{
    let dx=0, dy=0;
    if(bnc>=0) dy=-Math.sin(bnc*Math.PI)*16;
    if(cut>=0 && i>=N*0.46) dx=Math.sin(cut*Math.PI)*16;
    bctx.save(); bctx.translate(80+dx, 122-i*step+dy); bctx.rotate(ang);
    bctx.drawImage(img, i*SW, 0, SW, SW, -28, -28, 56, 56); bctx.restore();
  }}
  ctx.fillStyle="#161b2b"; ctx.fillRect(0,0,480,480);
  ctx.imageSmoothingEnabled=false; ctx.drawImage(buf,0,0,480,480);
  requestAnimationFrame(loop);
}}
img.onload=()=>requestAnimationFrame(loop);
</script></body></html>"""
    out_html.write_text(html, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Convert 3DGS .ply into horizontal Sprite Stack slices, effect GIF, and HTML5 viewer.")
    ap.add_argument("--ply", required=True, help="Input upright Z-up 3DGS .ply (v1/master.ply or v1_prop/prop.ply)")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--mode", choices=["pixel", "anime", "ultrahd"], default="pixel", help="Fidelity preset")
    ap.add_argument("--xy-res", type=int, default=0, help="Override XY slice resolution (0 = mode default)")
    ap.add_argument("--z-slices", type=int, default=0, help="Override max Z slice count (0 = mode default)")
    ap.add_argument("--colors", type=int, default=48, help="Palette size for pixel mode (0 = full RGB)")
    ap.add_argument("--effect", choices=["none", "spin", "sway", "bounce", "slice_cut", "teleport", "morph"], default="spin")
    ap.add_argument("--morph-ply", default="", help="Optional target .ply for --effect morph")
    ap.add_argument("--frames", type=int, default=36, help="Number of animation frames for GIF")
    ap.add_argument("--export-html", action="store_true", help="Export offline interactive HTML5 Canvas viewer")
    args = ap.parse_args()

    ply_path = Path(args.ply)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    slices, strip_pil = extract_slices(ply_path, mode=args.mode, xy_res=args.xy_res, z_slices=args.z_slices, n_colors=args.colors)
    stem = ply_path.parent.parent.name if ply_path.stem in ("master", "prop") else ply_path.stem
    strip_path = out_dir / f"{stem}_stack_{args.mode}.png"
    strip_pil.save(strip_path)

    meta = {
        "source_ply": str(ply_path),
        "mode": args.mode,
        "xy_res": slices[0].width,
        "num_slices": len(slices),
        "strip_png": strip_path.name,
    }
    (out_dir / f"{stem}_stack_{args.mode}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[gs-to-sprite] Saved slice strip: {strip_path} ({slices[0].width}x{slices[0].width} x {len(slices)} layers)")

    if args.effect != "none":
        slices_b = None
        if args.effect == "morph" and args.morph_ply:
            slices_b, _ = extract_slices(Path(args.morph_ply), mode=args.mode, xy_res=slices[0].width, z_slices=len(slices), n_colors=args.colors)
        frames = render_effect_frames(slices, mode=args.mode, effect=args.effect, n_frames=args.frames, slices_b=slices_b)
        gif_path = out_dir / f"{stem}_stack_{args.mode}_{args.effect}.gif"
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=True)
        print(f"[gs-to-sprite] Saved effect GIF: {gif_path} ({gif_path.stat().st_size / 1e6:.2f} MB)")

    if args.export_html:
        html_path = out_dir / f"{stem}_stack_{args.mode}_viewer.html"
        export_html_viewer(strip_pil, slices[0].width, len(slices), f"{stem} ({args.mode})", html_path)
        print(f"[gs-to-sprite] Saved interactive HTML viewer: {html_path}")


if __name__ == "__main__":
    main()
