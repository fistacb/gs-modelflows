#!/usr/bin/env python3
"""Cinematic 3DGS video thumbnail & character reveal card generator (`gs-poster`).

Uses `vork` color + 16-bit depth maps for depth-aware bokeh blur, multi-scale optical
bloom, genre-matched OFL typography (Cinzel + Shippori Mincho for dark fantasy RPG),
metallic gradient titles, and classical ornamental framing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

_HERE = Path(__file__).resolve().parent
_FONTS_DIR = _HERE.parent / "fonts"
_SHARED_DIR = next(root / "shared" for root in Path(__file__).resolve().parents[1:5]
            if (root / "shared" / "splat_ops.py").is_file())
_GS_VFX_SCRIPTS = _HERE.parent.parent / "gs-vfx" / "scripts"
for p in (_SHARED_DIR, _GS_VFX_SCRIPTS):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ply_io import read_ply
from splat_ops import opaque_xyz
from vork_render import render_batch_vork
from generate_vfx_ply import apply_optical_bloom


def is_ascii(text: str) -> bool:
    return all(ord(c) < 128 for c in text)


def pick_genre_font(genre: str, text: str, size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    win_fonts = Path(r"C:\Windows\Fonts")
    cands: list[Path] = []
    if genre == "fantasy":
        if is_ascii(text):
            cands.extend([_FONTS_DIR / "Cinzel-Bold.ttf", win_fonts / "georgiab.ttf", win_fonts / "timesbd.ttf"])
        else:
            cands.extend([
                _FONTS_DIR / ("ShipporiMincho-ExtraBold.ttf" if bold else "ShipporiMincho-Medium.ttf"),
                win_fonts / ("yumindb.ttf" if bold else "yumin.ttf"),
                win_fonts / "BIZ-UDMinchoM.ttc",
            ])
    elif genre == "anime":
        cands.extend([
            _FONTS_DIR / ("ShipporiMincho-ExtraBold.ttf" if bold else "ShipporiMincho-Medium.ttf"),
            win_fonts / ("UDDigiKyokashoN-B.ttc" if bold else "UDDigiKyokashoN-R.ttc"),
            win_fonts / "YuGothB.ttc",
        ])
    else:  # modern
        cands.extend([
            win_fonts / ("YuGothB.ttc" if bold else "YuGothM.ttc"),
            win_fonts / ("segoeuib.ttf" if bold else "segoeui.ttf"),
        ])

    for p in cands:
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    s = h.strip().lstrip("#")
    if len(s) != 6:
        return (212, 175, 95)
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def measure_tracked(draw: ImageDraw.ImageDraw, text: str, font, tracking: int = 0) -> tuple[int, int]:
    if not text:
        return 0, 0
    total_w = 0
    max_h = 0
    for i, ch in enumerate(text):
        bb = draw.textbbox((0, 0), ch, font=font)
        total_w += (bb[2] - bb[0]) + (tracking if i < len(text) - 1 else 0)
        max_h = max(max_h, bb[3] - bb[1])
    return total_w, max_h


def draw_tracked_text(
    base_rgba: Image.Image,
    xy: tuple[int, int],
    text: str,
    font,
    *,
    tracking: int = 0,
    top_color: tuple[int, int, int] = (255, 246, 220),
    bot_color: tuple[int, int, int] = (205, 165, 88),
    shadow_alpha: int = 200,
) -> None:
    """Render tracked text with soft drop shadow and subtle metallic vertical gradient."""
    w, h = base_rgba.size
    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    x, y = xy
    for ch in text:
        md.text((x, y), ch, font=font, fill=255)
        bb = md.textbbox((0, 0), ch, font=font)
        x += (bb[2] - bb[0]) + tracking

    # Soft dark drop shadow
    if shadow_alpha > 0:
        sh_mask = mask.filter(ImageFilter.GaussianBlur(radius=5))
        sh_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sh_np = np.zeros((h, w, 4), dtype=np.uint8)
        sh_np[:, :, 3] = (np.asarray(sh_mask, dtype=np.float32) * (shadow_alpha / 255.0)).astype(np.uint8)
        sh_layer = Image.fromarray(sh_np, mode="RGBA")
        # Offset shadow slightly down-right
        base_rgba.alpha_composite(sh_layer, dest=(3, 4))

    # Vertical metallic gradient inside text bounding box
    bbox = mask.getbbox()
    if not bbox:
        return
    _, y0, _, y1 = bbox
    grad = np.zeros((h, w, 4), dtype=np.uint8)
    ys = np.clip((np.arange(h, dtype=np.float32) - y0) / max(y1 - y0, 1), 0.0, 1.0)
    tc = np.array(top_color, dtype=np.float32)
    bc = np.array(bot_color, dtype=np.float32)
    row_rgb = (tc[None, :] * (1.0 - ys[:, None]) + bc[None, :] * ys[:, None]).astype(np.uint8)
    grad[:, :, 0:3] = row_rgb[:, None, :]
    grad[:, :, 3] = np.asarray(mask, dtype=np.uint8)
    base_rgba.alpha_composite(Image.fromarray(grad, mode="RGBA"))


def draw_fantasy_divider(draw: ImageDraw.ImageDraw, x0: int, x1: int, y: int, accent: tuple[int, int, int]) -> None:
    """Classical RPG hairline divider with centered diamond ornament."""
    mx = (x0 + x1) // 2
    draw.line([(x0, y), (mx - 10, y)], fill=(*accent, 185), width=2)
    draw.line([(mx + 10, y), (x1, y)], fill=(*accent, 185), width=2)
    draw.polygon([(mx, y - 5), (mx + 6, y), (mx, y + 5), (mx - 6, y)], fill=(*accent, 235))


def make_backdrop(w: int, h: int, accent: tuple[int, int, int], dark_bg: tuple[int, int, int], char_cx: float, char_cy: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn, yn = xx / max(w - 1, 1), yy / max(h - 1, 1)
    top_c = np.array(dark_bg, dtype=np.float32)
    bot_c = np.clip(top_c * 0.40 + np.array([5, 7, 12], dtype=np.float32), 0, 255)
    bg = top_c[None, None, :] * (1.0 - yn[:, :, None]) + bot_c[None, None, :] * yn[:, :, None]

    dx = (xn - char_cx) * (w / max(h, 1))
    dy = yn - char_cy
    glow = np.exp(-(dx * dx + dy * dy) / 0.24)[:, :, None]
    bg += np.array(accent, dtype=np.float32)[None, None, :] * (glow * 0.30)
    return np.clip(bg, 0, 255)


def apply_depth_bokeh(fg_rgba: Image.Image, depth_m: np.ndarray, focus_m: float, blur_strength: float = 8.0) -> Image.Image:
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
    genre: str = "fantasy",
    title: str = "HERO",
    subtitle: str = "Character Title",
    tag: str = "CHRONICLES OF THE FOREST",
    accent_hex: str = "#d8b467",
    bg_hex: str = "#0e1520",
    extra_plys: list[Path] | None = None,
    yaw: float = 12.0,
    pitch: float = 5.0,
    bloom: float = 0.65,
    work_dir: Path | None = None,
) -> dict:
    w, h = (1280, 720) if layout == "thumbnail" else (1024, 1360)
    accent = hex_to_rgb(accent_hex)
    dark_bg = hex_to_rgb(bg_hex)

    data, _ = read_ply(char_ply)
    op = opaque_xyz(data)
    yup = np.column_stack([op[:, 0], op[:, 2], -op[:, 1]])
    bmin = np.percentile(yup, 1.0, axis=0)
    bmax = np.percentile(yup, 99.0, axis=0)
    height_m = float(bmax[1] - bmin[1])
    cx = float(0.5 * (bmin[0] + bmax[0]))
    cz = float(0.5 * (bmin[2] + bmax[2]))

    if layout == "thumbnail":
        target = [cx - height_m * 0.24, float(bmin[1] + height_m * 0.70), cz]
        dist = height_m * 1.38
        char_glow_xy = (0.65, 0.48)
    else:
        target = [cx, float(bmin[1] + height_m * 0.50), cz]
        dist = height_m * 2.32
        char_glow_xy = (0.50, 0.45)

    wd = work_dir if work_dir else out_png.parent / f"_poster_{out_png.stem}"
    plys = [char_ply] + (extra_plys or [])
    res = render_batch_vork(
        wd,
        [{"plys": plys, "is_z_up": True, "target": target, "distance": dist, "yaw": yaw, "pitch": pitch, "fov": 28.0}],
        width=w, height=h, background="transparent", profile="std/draft",
        channels=("color", "depth"), png_depth=16,
    )

    meta = json.loads((wd / "frames_out" / "meta.json").read_text(encoding="utf-8"))
    du = float(meta["frames"][0]["depth_unit_m"])
    fg_rgba = Image.open(res[0]["color"]).convert("RGBA")
    depth_m = np.asarray(Image.open(res[0]["depth"]), dtype=np.float32) * du

    a_np = np.asarray(fg_rgba, dtype=np.float32)[:, :, 3] / 255.0
    fg_depths = depth_m[(a_np > 0.5) & (depth_m > 0.05)]
    focus_m = float(np.percentile(fg_depths, 35)) if len(fg_depths) > 50 else dist
    fg_dof = apply_depth_bokeh(fg_rgba, depth_m, focus_m=focus_m, blur_strength=7.5)

    bg_arr = make_backdrop(w, h, accent, dark_bg, *char_glow_xy)
    halo = fg_rgba.split()[3].filter(ImageFilter.GaussianBlur(radius=30))
    halo_np = (np.asarray(halo, dtype=np.float32) / 255.0)[:, :, None]
    bg_arr += np.array(accent, dtype=np.float32)[None, None, :] * (halo_np * 0.28)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    vx, vy = (xx / w - 0.5) * 2.0, (yy / h - 0.5) * 2.0
    vig = np.clip(1.0 - 0.44 * (vx * vx + vy * vy), 0.48, 1.0)[:, :, None]
    bg_img = Image.fromarray(np.clip(bg_arr * vig, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    comp = Image.alpha_composite(bg_img, fg_dof)

    # Smooth optical HDR bloom on true bright highlights only (preserves crisp anime skin/white clothing!)
    if bloom > 0.0:
        comp = apply_optical_bloom(comp.convert("RGB"), threshold=0.84, intensity=bloom).convert("RGBA")

    # Subtle cinematic scrim
    ov_np = np.zeros((h, w, 4), dtype=np.uint8)
    if layout == "thumbnail":
        gx = np.clip(1.0 - (np.linspace(0.0, 1.0, w) / 0.58), 0.0, 1.0) ** 1.35
        ov_np[:, :, 0:3] = [6, 9, 15]
        ov_np[:, :, 3] = (gx[None, :] * 215).astype(np.uint8)
    else:
        gy = np.clip((np.linspace(0.0, 1.0, h) - 0.60) / 0.40, 0.0, 1.0) ** 1.3
        ov_np[:, :, 0:3] = [6, 9, 15]
        ov_np[:, :, 3] = (gy[:, None] * 235).astype(np.uint8)
    comp = Image.alpha_composite(comp, Image.fromarray(ov_np, mode="RGBA"))

    dr = ImageDraw.Draw(comp)
    gold_top = (255, 248, 228) if genre == "fantasy" else (250, 252, 255)
    gold_bot = accent if genre == "fantasy" else (215, 228, 245)

    if layout == "thumbnail":
        # Classical subtle double border
        dr.rectangle([20, 20, w - 20, h - 20], outline=(*accent, 95), width=2)
        dr.rectangle([28, 28, w - 28, h - 28], outline=(255, 255, 255, 28), width=1)

        f_tag = pick_genre_font(genre, tag, 20, bold=True)
        f_title = pick_genre_font(genre, title, 76, bold=True)
        f_sub = pick_genre_font(genre, subtitle, 28, bold=False)
        x0, y0 = 72, 205

        # Tracked Cinzel eyebrow (no cheap SaaS pill!)
        draw_tracked_text(comp, (x0, y0), tag, f_tag, tracking=4, top_color=accent, bot_color=accent, shadow_alpha=150)
        draw_tracked_text(comp, (x0, y0 + 44), title, f_title, tracking=6 if is_ascii(title) else 4, top_color=gold_top, bot_color=gold_bot)
        tw, _ = measure_tracked(dr, title, f_title, tracking=6 if is_ascii(title) else 4)
        draw_fantasy_divider(dr, x0, x0 + min(max(tw, 260), 460), y0 + 148, accent)
        draw_tracked_text(comp, (x0, y0 + 170), subtitle, f_sub, tracking=2, top_color=(230, 232, 238), bot_color=(188, 194, 208), shadow_alpha=170)
    else:
        dr.rectangle([24, 24, w - 24, h - 24], outline=(*accent, 115), width=2)
        dr.rectangle([34, 34, w - 34, h - 34], outline=(*accent, 45), width=1)
        # Corner ornament ticks
        for cx_c, cy_c, sx_c, sy_c in [(34, 34, 1, 1), (w - 34, 34, -1, 1), (34, h - 34, 1, -1), (w - 34, h - 34, -1, -1)]:
            dr.line([(cx_c, cy_c), (cx_c + 26 * sx_c, cy_c)], fill=(*accent, 210), width=3)
            dr.line([(cx_c, cy_c), (cx_c, cy_c + 26 * sy_c)], fill=(*accent, 210), width=3)

        f_tag = pick_genre_font(genre, tag, 20, bold=True)
        f_title = pick_genre_font(genre, title, 86, bold=True)
        f_sub = pick_genre_font(genre, subtitle, 30, bold=False)

        tag_w, _ = measure_tracked(dr, tag, f_tag, tracking=5)
        draw_tracked_text(comp, ((w - tag_w) // 2, 56), tag, f_tag, tracking=5, top_color=accent, bot_color=accent, shadow_alpha=150)

        t_track = 12 if is_ascii(title) else 6
        tw, _ = measure_tracked(dr, title, f_title, tracking=t_track)
        draw_tracked_text(comp, ((w - tw) // 2, h - 238), title, f_title, tracking=t_track, top_color=gold_top, bot_color=gold_bot)
        draw_fantasy_divider(dr, w // 2 - 200, w // 2 + 200, h - 128, accent)
        sw, _ = measure_tracked(dr, subtitle, f_sub, tracking=3)
        draw_tracked_text(comp, ((w - sw) // 2, h - 104), subtitle, f_sub, tracking=3, top_color=(232, 234, 240), bot_color=(188, 194, 208), shadow_alpha=175)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    comp.convert("RGB").save(out_png)
    report = {
        "output_png": str(out_png),
        "layout": layout,
        "genre": genre,
        "resolution": [w, h],
        "focus_depth_m": round(focus_m, 3),
    }
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate cinematic depth-bokeh 3DGS thumbnails and character cards.")
    ap.add_argument("--ply", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layout", choices=["thumbnail", "card"], default="thumbnail")
    ap.add_argument("--genre", choices=["fantasy", "anime", "modern"], default="fantasy")
    ap.add_argument("--title", type=str, default="HERO")
    ap.add_argument("--subtitle", type=str, default="Character Title")
    ap.add_argument("--tag", type=str, default="CHRONICLES OF THE FOREST")
    ap.add_argument("--accent-hex", type=str, default="#d8b467")
    ap.add_argument("--bg-hex", type=str, default="#0e1520")
    ap.add_argument("--extra-plys", nargs="*", type=Path, default=[])
    ap.add_argument("--yaw", type=float, default=12.0)
    ap.add_argument("--pitch", type=float, default=5.0)
    ap.add_argument("--bloom", type=float, default=0.65)
    args = ap.parse_args()
    render_poster(
        args.ply, args.out,
        layout=args.layout, genre=args.genre, title=args.title, subtitle=args.subtitle, tag=args.tag,
        accent_hex=args.accent_hex, bg_hex=args.bg_hex,
        extra_plys=args.extra_plys, yaw=args.yaw, pitch=args.pitch, bloom=args.bloom,
    )


if __name__ == "__main__":
    main()
