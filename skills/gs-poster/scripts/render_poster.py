#!/usr/bin/env python3
"""Cinematic 3DGS video thumbnail & character reveal card generator (`gs-poster`).

Uses `vork` color + 16-bit depth maps to apply depth-aware bokeh blur, silhouette rim glow,
cinematic gradient scrims, and clean editorial typography for 16:9 thumbnails or 3:4 cards.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

_HERE = Path(__file__).resolve().parent
_GS_MOD_SCRIPTS = _HERE.parent.parent / "gs-modeling" / "scripts"
if _GS_MOD_SCRIPTS.exists() and str(_GS_MOD_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_GS_MOD_SCRIPTS))

from ply_io import read_ply
from splat_ops import opaque_xyz
from vork_render import render_batch_vork


def pick_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    win_fonts = Path(r"C:\Windows\Fonts")
    cands = (
        ["YuGothB.ttc", "meiryob.ttc", "BIZ-UDGothicB.ttc", "segoeuib.ttf", "arialbd.ttf"]
        if bold
        else ["YuGothM.ttc", "meiryo.ttc", "BIZ-UDGothicR.ttc", "segoeui.ttf", "arial.ttf"]
    )
    for name in cands:
        p = win_fonts / name
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    s = h.strip().lstrip("#")
    if len(s) != 6:
        return (120, 210, 255)
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def make_backdrop(w: int, h: int, accent: tuple[int, int, int], dark_bg: tuple[int, int, int], char_cx: float, char_cy: float) -> np.ndarray:
    """Create a rich dark atmospheric gradient backdrop with radial key glow behind the character."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn, yn = xx / max(w - 1, 1), yy / max(h - 1, 1)
    # Deep vertical night gradient
    top_c = np.array(dark_bg, dtype=np.float32)
    bot_c = np.clip(top_c * 0.45 + np.array([8, 10, 18], dtype=np.float32), 0, 255)
    bg = top_c[None, None, :] * (1.0 - yn[:, :, None]) + bot_c[None, None, :] * yn[:, :, None]

    # Soft atmospheric radial glow behind character
    dx = (xn - char_cx) * (w / max(h, 1))
    dy = yn - char_cy
    r2 = dx * dx + dy * dy
    glow = np.exp(-r2 / 0.22)[:, :, None]
    bg += np.array(accent, dtype=np.float32)[None, None, :] * (glow * 0.42)
    return np.clip(bg, 0, 255)


def apply_depth_bokeh(fg_rgba: Image.Image, depth_m: np.ndarray, focus_m: float, blur_strength: float = 10.0) -> Image.Image:
    """Layered depth-of-field bokeh based on 16-bit vork depth distance from focus plane."""
    arr = np.asarray(fg_rgba, dtype=np.float32)
    alpha = arr[:, :, 3:4] / 255.0
    valid = (depth_m > 0.05) & (alpha[:, :, 0] > 0.2)
    if not valid.any():
        return fg_rgba

    coc = np.clip(np.abs(depth_m - focus_m) / max(focus_m * 0.28, 0.12), 0.0, 1.0)
    coc = np.where(valid, coc, 1.0)

    mid_blur = np.asarray(fg_rgba.filter(ImageFilter.GaussianBlur(radius=blur_strength * 0.45)), dtype=np.float32)
    far_blur = np.asarray(fg_rgba.filter(ImageFilter.GaussianBlur(radius=blur_strength)), dtype=np.float32)

    w1 = np.clip(coc * 2.0, 0.0, 1.0)[:, :, None]
    w2 = np.clip((coc - 0.5) * 2.0, 0.0, 1.0)[:, :, None]
    blended = arr * (1.0 - w1) + mid_blur * w1
    blended = blended * (1.0 - w2) + far_blur * w2
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGBA")


def render_poster(
    char_ply: Path,
    out_png: Path,
    *,
    layout: str = "thumbnail",
    title: str = "OLSON",
    subtitle: str = "Guardian of the Ancient Forest",
    tag: str = "3DGS CHARACTER",
    accent_hex: str = "#5ce1e6",
    bg_hex: str = "#111a2e",
    extra_plys: list[Path] | None = None,
    yaw: float = 12.0,
    pitch: float = 5.0,
    work_dir: Path | None = None,
) -> dict:
    w, h = (1280, 720) if layout == "thumbnail" else (1024, 1360)
    accent = hex_to_rgb(accent_hex)
    dark_bg = hex_to_rgb(bg_hex)

    # Compute character Y-up bounds
    data, _ = read_ply(char_ply)
    op = opaque_xyz(data)
    yup = np.column_stack([op[:, 0], op[:, 2], -op[:, 1]])
    bmin = np.percentile(yup, 1.0, axis=0)
    bmax = np.percentile(yup, 99.0, axis=0)
    height_m = float(bmax[1] - bmin[1])
    cx = float(0.5 * (bmin[0] + bmax[0]))
    cz = float(0.5 * (bmin[2] + bmax[2]))

    if layout == "thumbnail":
        # Hero bust/3-4 framing shifted slightly right so left side holds clean editorial typography!
        target = [cx - height_m * 0.22, float(bmin[1] + height_m * 0.62), cz]
        dist = height_m * 1.18
        fov = 28.0
        char_glow_xy = (0.64, 0.45)
    else:
        # Vertical 3:4 full-body character reveal card
        target = [cx, float(bmin[1] + height_m * 0.46), cz]
        dist = height_m * 2.15
        fov = 28.0
        char_glow_xy = (0.50, 0.46)

    wd = work_dir if work_dir else out_png.parent / f"_poster_{out_png.stem}"
    plys = [char_ply] + (extra_plys or [])
    res = render_batch_vork(
        wd,
        [{"plys": plys, "is_z_up": True, "target": target, "distance": dist, "yaw": yaw, "pitch": pitch, "fov": fov}],
        width=w, height=h, background="transparent", profile="std/draft",
        channels=("color", "depth"), png_depth=16,
    )

    meta = json.loads((wd / "frames_out" / "meta.json").read_text(encoding="utf-8"))
    du = float(meta["frames"][0]["depth_unit_m"])
    fg_rgba = Image.open(res[0]["color"]).convert("RGBA")
    depth_m = np.asarray(Image.open(res[0]["depth"]), dtype=np.float32) * du

    # Focus on character's median foreground depth (sharp face/chest, soft far particles/spear tip!)
    a_np = np.asarray(fg_rgba, dtype=np.float32)[:, :, 3] / 255.0
    fg_depths = depth_m[(a_np > 0.5) & (depth_m > 0.05)]
    focus_m = float(np.percentile(fg_depths, 35)) if len(fg_depths) > 50 else dist
    fg_dof = apply_depth_bokeh(fg_rgba, depth_m, focus_m=focus_m, blur_strength=7.0)

    # Compose backdrop + silhouette rim halo + depth-of-field foreground
    bg_arr = make_backdrop(w, h, accent, dark_bg, *char_glow_xy)
    alpha_mask = fg_rgba.split()[3]
    halo = alpha_mask.filter(ImageFilter.GaussianBlur(radius=28))
    halo_np = (np.asarray(halo, dtype=np.float32) / 255.0)[:, :, None]
    bg_arr += np.array(accent, dtype=np.float32)[None, None, :] * (halo_np * 0.35)

    # Subtle vignette
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    vx = (xx / w - 0.5) * 2.0
    vy = (yy / h - 0.5) * 2.0
    vig = np.clip(1.0 - 0.38 * (vx * vx + vy * vy), 0.55, 1.0)[:, :, None]
    bg_img = Image.fromarray(np.clip(bg_arr * vig, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    comp = Image.alpha_composite(bg_img, fg_dof)

    # Scrim + Editorial Typography
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ov_np = np.zeros((h, w, 4), dtype=np.uint8)
    if layout == "thumbnail":
        # Left dark gradient scrim for crisp title legibility
        gx = np.clip(1.0 - (np.linspace(0.0, 1.0, w) / 0.55), 0.0, 1.0) ** 1.4
        ov_np[:, :, 0:3] = [8, 12, 22]
        ov_np[:, :, 3] = (gx[None, :] * 195).astype(np.uint8)
    else:
        # Bottom editorial gradient scrim
        gy = np.clip((np.linspace(0.0, 1.0, h) - 0.62) / 0.38, 0.0, 1.0) ** 1.3
        ov_np[:, :, 0:3] = [8, 12, 22]
        ov_np[:, :, 3] = (gy[:, None] * 225).astype(np.uint8)
    overlay = Image.fromarray(ov_np, mode="RGBA")
    comp = Image.alpha_composite(comp, overlay)

    dr = ImageDraw.Draw(comp)
    if layout == "thumbnail":
        f_tag = pick_font(22, bold=True)
        f_title = pick_font(74, bold=True)
        f_sub = pick_font(28, bold=False)
        x0, y0 = 64, 190
        # Accent pill badge
        tb = dr.textbbox((0, 0), tag, font=f_tag)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        dr.rounded_rectangle([x0, y0, x0 + tw + 28, y0 + th + 16], radius=6, fill=(*accent, 235))
        dr.text((x0 + 14, y0 + 7), tag, font=f_tag, fill=(10, 14, 24, 255))
        # Main Title with subtle drop shadow
        dr.text((x0 + 3, y0 + 62 + 3), title, font=f_title, fill=(0, 0, 0, 180))
        dr.text((x0, y0 + 62), title, font=f_title, fill=(248, 250, 255, 255))
        # Accent divider bar
        dr.rectangle([x0, y0 + 160, x0 + 120, y0 + 165], fill=(*accent, 240))
        # Subtitle
        dr.text((x0, y0 + 184), subtitle, font=f_sub, fill=(215, 224, 240, 240))
        # Subtle frame border
        dr.rectangle([18, 18, w - 18, h - 18], outline=(*accent, 75), width=2)
    else:
        f_tag = pick_font(24, bold=True)
        f_title = pick_font(82, bold=True)
        f_sub = pick_font(30, bold=False)
        # Outer collector card frame
        dr.rectangle([24, 24, w - 24, h - 24], outline=(*accent, 110), width=3)
        dr.rectangle([34, 34, w - 34, h - 34], outline=(255, 255, 255, 35), width=1)
        # Top-left tag
        tb = dr.textbbox((0, 0), tag, font=f_tag)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        dr.rounded_rectangle([56, 56, 56 + tw + 28, 56 + th + 16], radius=6, fill=(*accent, 230))
        dr.text((70, 63), tag, font=f_tag, fill=(10, 14, 24, 255))
        # Centered bottom nameplate
        t_box = dr.textbbox((0, 0), title, font=f_title)
        tx = (w - (t_box[2] - t_box[0])) // 2
        dr.text((tx + 3, h - 220 + 3), title, font=f_title, fill=(0, 0, 0, 190))
        dr.text((tx, h - 220), title, font=f_title, fill=(248, 250, 255, 255))
        dr.rectangle([w // 2 - 90, h - 122, w // 2 + 90, h - 117], fill=(*accent, 235))
        s_box = dr.textbbox((0, 0), subtitle, font=f_sub)
        sx = (w - (s_box[2] - s_box[0])) // 2
        dr.text((sx, h - 102), subtitle, font=f_sub, fill=(215, 224, 240, 240))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    comp.convert("RGB").save(out_png)
    report = {
        "output_png": str(out_png),
        "layout": layout,
        "resolution": [w, h],
        "focus_depth_m": round(focus_m, 3),
    }
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate depth-bokeh 3DGS video thumbnails and character reveal cards.")
    ap.add_argument("--ply", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layout", choices=["thumbnail", "card"], default="thumbnail")
    ap.add_argument("--title", type=str, default="OLSON")
    ap.add_argument("--subtitle", type=str, default="Guardian of the Ancient Forest")
    ap.add_argument("--tag", type=str, default="3DGS CHARACTER")
    ap.add_argument("--accent-hex", type=str, default="#5ce1e6")
    ap.add_argument("--bg-hex", type=str, default="#111a2e")
    ap.add_argument("--extra-plys", nargs="*", type=Path, default=[])
    ap.add_argument("--yaw", type=float, default=12.0)
    ap.add_argument("--pitch", type=float, default=5.0)
    args = ap.parse_args()
    render_poster(
        args.ply, args.out,
        layout=args.layout, title=args.title, subtitle=args.subtitle, tag=args.tag,
        accent_hex=args.accent_hex, bg_hex=args.bg_hex,
        extra_plys=args.extra_plys, yaw=args.yaw, pitch=args.pitch,
    )


if __name__ == "__main__":
    main()
