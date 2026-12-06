"""Stage 4 Macro Face & Eye Design Comparison Sheet Generator (Character-Agnostic).

Renders a standardized 2x4 ~320px macro comparison sheet via `vork` to enforce
Gate 2 design fidelity (catching kumadori eyeliner, iris color drift, eye/mouth
misalignment, and 3D flushness issues BEFORE Stage 5):

  Row 0 (0 deg Design Fidelity):
    1. Original Ref (Macro crop from 01_input/front_rgba.png via landmarks.json)
    2. Stage 3 Body Base (0 deg)
    3. Stage 4 After (0 deg)
    4. 50/50 Overlay (Body vs After at 0 deg)
  Row 1 (3D Flushness & Angles):
    5. Body (+35 deg)   | 6. After (+35 deg)
    7. Body (+60 deg)   | 8. After (+60 deg)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from config_loader import load_config
import vork_render as vr


def _get_font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _label_tile(img: Image.Image, text: str, font, size: int = 320) -> Image.Image:
    im = img.convert("RGB").resize((size, size), Image.LANCZOS)
    dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle([0, 0, size, 26], fill=(16, 18, 24, 215))
    dr.text((8, 5), text, fill=(245, 248, 255, 255), font=font)
    return im


def _crop_ref_macro(ref_path: Path, lm_path: Path, size: int = 320) -> Image.Image:
    """Data-driven macro face crop from 01_input reference image using landmarks.json."""
    im = Image.open(ref_path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (38, 42, 54, 255))
    comp = Image.alpha_composite(bg, im).convert("RGB")
    W, H = comp.size

    cx, cy, half = W * 0.5, H * 0.16, min(W, H) * 0.12
    if lm_path.exists():
        lm = json.loads(lm_path.read_text(encoding="utf-8"))
        src = lm.get("source") or {}
        src_w = float(src.get("width", W) or W)
        src_h = float(src.get("height", H) or H)
        sx, sy = W / src_w, H / src_h
        marks = lm.get("marks") or {}
        eye_y = None
        if "eye_line" in marks and "y" in marks["eye_line"]:
            eye_y = float(marks["eye_line"]["y"]) * sy
        elif "eye_L" in marks and "eye_R" in marks:
            eye_y = 0.5 * (float(marks["eye_L"]["y"]) + float(marks["eye_R"]["y"])) * sy
        chin_y = float(marks["chin"]["y"]) * sy if ("chin" in marks and "y" in marks["chin"]) else None
        if "eye_L" in marks and "eye_R" in marks and "x" in marks["eye_L"] and "x" in marks["eye_R"]:
            cx = 0.5 * (float(marks["eye_L"]["x"]) + float(marks["eye_R"]["x"])) * sx
        elif "face_cx" in marks and "x" in marks["face_cx"]:
            cx = float(marks["face_cx"]["x"]) * sx
        else:
            alpha = np.asarray(im)[..., 3]
            if eye_y is not None:
                band = alpha[max(0, int(eye_y - 10)):min(H, int(eye_y + 10)), :] > 30
                xs = np.where(band.any(axis=0))[0]
                if len(xs) > 0:
                    cx = 0.5 * float(xs.min() + xs.max())
        if eye_y is not None:
            cy = eye_y + (0.28 * (chin_y - eye_y) if chin_y is not None and chin_y > eye_y else H * 0.015)
            face_h = (chin_y - eye_y) * 2.15 if (chin_y is not None and chin_y > eye_y) else H * 0.14
            half = max(face_h * 0.72, 24.0)

    x0, y0 = int(round(cx - half)), int(round(cy - half))
    x1, y1 = int(round(cx + half)), int(round(cy + half))
    canvas = Image.new("RGB", (max(1, x1 - x0), max(1, y1 - y0)), (38, 42, 54))
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(W, x1), min(H, y1)
    if sx1 > sx0 and sy1 > sy0:
        canvas.paste(comp.crop((sx0, sy0, sx1, sy1)), (sx0 - x0, sy0 - y0))
    return canvas.resize((size, size), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser(description="Render Stage 4 ~320px macro face/eye design comparison sheet.")
    ap.add_argument("--config", required=True, help="Path to character_config.json")
    ap.add_argument("--body-ply", default=None, help="Stage 3 body PLY (default: 03_body/body.ply)")
    ap.add_argument("--master-ply", default=None, help="Stage 4 merged PLY (default: outputs/step5_merged.ply)")
    ap.add_argument("--skeleton", default=None, help="Stage 4 skeleton JSON (default: outputs/step2_skeleton.json)")
    ap.add_argument("--ref-image", default=None, help="Original 2D reference image (default: 01_input/front_rgba.png)")
    ap.add_argument("--out", default=None, help="Output PNG path (default: qa/face_design_compare.png)")
    ap.add_argument("--tile-size", type=int, default=320)
    args = ap.parse_args()

    cfg = load_config(args.config)
    work = Path(cfg["work_dir"]).resolve()
    body_ply = Path(args.body_ply) if args.body_ply else (work / "03_body" / "body.ply")
    master_ply = Path(args.master_ply) if args.master_ply else (work / "outputs" / "step5_merged.ply")
    skel_path = Path(args.skeleton) if args.skeleton else (work / "outputs" / "step2_skeleton.json")
    ref_path = Path(args.ref_image) if args.ref_image else (
        work / "01_input" / "front_rgba.png" if (work / "01_input" / "front_rgba.png").exists() else work / "01_input" / "front_raw.png"
    )
    lm_path = work / "01_input" / "landmarks.json"
    out_png = Path(args.out) if args.out else (work / "qa" / "face_design_compare.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)

    for p, label in ((body_ply, "body-ply"), (master_ply, "master-ply"), (skel_path, "skeleton")):
        if not p.exists():
            sys.exit(f"[FaceCompare] Missing {label}: {p}")

    skel = json.loads(skel_path.read_text(encoding="utf-8"))
    bones = skel["bones"] if isinstance(skel["bones"], dict) else {b["name"]: b for b in skel["bones"]}
    sL = np.asarray(bones["eye_L"]["meta"]["surface_center"], dtype=np.float32)
    sR = np.asarray(bones["eye_R"]["meta"]["surface_center"], dtype=np.float32)
    D_eye = float(np.linalg.norm(sL - sR))
    cx = 0.5 * float(sL[0] + sR[0])
    cy_bl = 0.5 * float(sL[1] + sR[1])
    cz = 0.5 * float(sL[2] + sR[2]) - 0.16 * D_eye
    # vork Z-up -> Y-up target conversion: [x, z, -y]
    target = [cx, cz, -cy_bl]
    dist = max(0.28, D_eye * 8.2)

    shots = []
    for yaw in (0.0, 35.0, 60.0):
        shots.append({"plys": [body_ply], "is_z_up": True, "target": target, "distance": dist, "yaw": yaw, "pitch": 0.0, "fov": 24.0})
        shots.append({"plys": [master_ply], "is_z_up": True, "target": target, "distance": dist, "yaw": yaw, "pitch": 0.0, "fov": 24.0})

    tmp_dir = work / "qa" / "_face_compare_tmp"
    res = vr.render_batch_vork(tmp_dir, shots, width=args.tile_size, height=args.tile_size, background="#262a36", profile="std/draft")

    b0 = Image.open(res[0]["color"]).convert("RGB")
    a0 = Image.open(res[1]["color"]).convert("RGB")
    b35 = Image.open(res[2]["color"]).convert("RGB")
    a35 = Image.open(res[3]["color"]).convert("RGB")
    b60 = Image.open(res[4]["color"]).convert("RGB")
    a60 = Image.open(res[5]["color"]).convert("RGB")
    ov0 = Image.blend(b0, a0, 0.5)
    ref_crop = _crop_ref_macro(ref_path, lm_path, args.tile_size) if ref_path.exists() else Image.new("RGB", (args.tile_size, args.tile_size), (38, 42, 54))

    S = args.tile_size
    font = _get_font(15)
    tiles = [
        (ref_crop, "1. REF DESIGN (MACRO)"),
        (b0, "2. BODY BASE (0 deg)"),
        (a0, "3. STAGE 4 AFTER (0 deg)"),
        (ov0, "4. 50/50 OVERLAY (BODY vs AFTER)"),
        (b35, "5. BODY (+35 deg)"),
        (a35, "6. AFTER (+35 deg)"),
        (b60, "7. BODY (+60 deg)"),
        (a60, "8. AFTER (+60 deg)"),
    ]
    sheet = Image.new("RGB", (S * 4, S * 2), (18, 20, 28))
    for i, (im, lbl) in enumerate(tiles):
        r, c = divmod(i, 4)
        sheet.paste(_label_tile(im, lbl, font, S), (c * S, r * S))
    sheet.save(out_png)
    print(f"[FaceCompare] Saved macro design comparison sheet -> {out_png} (dist={dist:.3f}, D_eye={D_eye:.4f})")


if __name__ == "__main__":
    main()
