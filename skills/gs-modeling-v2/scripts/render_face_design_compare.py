"""Stage 4 Macro Face & Eye Design Comparison Sheet Generator (Character-Agnostic).

Renders a standardized 2x4 ~320px macro comparison sheet via `vork` to enforce
Gate 2 design fidelity (catching kumadori eyeliner, iris color drift, eye/mouth
misalignment, and 3D flushness issues BEFORE Stage 5):

  Row 0 (0 deg Design Fidelity):
    1. Original Ref (Macro crop from 01_input/front_rgba.png via landmarks.json)
    2. Stage 3 Body Base (0 deg)
    3. Stage 4 After — Eyes + Open Eyelid Shells + Mouth (0 deg)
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
from ply_io import read_ply, write_ply
from eye_presets import get_eye_preset
from step4b_eyelid_shell_test import detect_lash_ceiling_dz, build_eyelid_shell
from procedural_mouth import (
    MOUTH_PRESETS,
    build_procedural_mouth,
    carve_mouth_pocket,
    detect_mouth_landmarks,
)
from harmonic_dqs import SH_C0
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
    alpha = np.asarray(im)[..., 3]
    bg = Image.new("RGBA", im.size, (38, 42, 54, 255))
    comp = Image.alpha_composite(bg, im).convert("RGB")
    W, H = comp.size

    ys_fg = np.where((alpha > 30).any(axis=1))[0]
    fg_y0 = float(ys_fg.min()) if len(ys_fg) else 0.0
    fg_y1 = float(ys_fg.max()) if len(ys_fg) else float(H - 1)
    fg_h = max(fg_y1 - fg_y0, 1.0)

    cx, cy, half = W * 0.5, fg_y0 + fg_h * 0.12, fg_h * 0.09
    if lm_path.exists():
        lm = json.loads(lm_path.read_text(encoding="utf-8"))
        img_sz = lm.get("image_size")
        src = lm.get("source")
        if isinstance(img_sz, (list, tuple)) and len(img_sz) >= 2:
            src_w, src_h = float(img_sz[0] or W), float(img_sz[1] or H)
        elif isinstance(img_sz, dict):
            src_w, src_h = float(img_sz.get("width", W) or W), float(img_sz.get("height", H) or H)
        elif isinstance(src, dict):
            src_w, src_h = float(src.get("width", W) or W), float(src.get("height", H) or H)
        else:
            src_w, src_h = float(W), float(H)
        sx, sy = W / src_w, H / src_h
        marks = lm.get("marks") or {}

        def _mark_y(key: str) -> float | None:
            m = marks.get(key) or marks.get(key.lower()) or marks.get(key.upper())
            if not isinstance(m, dict):
                return None
            if "y_px" in m and m["y_px"] is not None:
                return float(m["y_px"]) * sy
            if "y" in m and m["y"] is not None:
                val = float(m["y"])
                return val * sy if val > 1.5 else fg_y1 - val * fg_h
            if "t" in m and m["t"] is not None:
                return fg_y1 - float(m["t"]) * fg_h
            return None

        def _mark_x(key: str) -> float | None:
            m = marks.get(key) or marks.get(key.lower()) or marks.get(key.upper())
            if not isinstance(m, dict):
                return None
            if "x_px" in m and m["x_px"] is not None:
                return float(m["x_px"]) * sx
            if "x" in m and m["x"] is not None:
                val = float(m["x"])
                if val > 1.5:
                    return val * sx
            return None

        eye_y = _mark_y("eye_line")
        if eye_y is None:
            eL_y, eR_y = _mark_y("eye_l"), _mark_y("eye_r")
            if eL_y is not None and eR_y is not None:
                eye_y = 0.5 * (eL_y + eR_y)
        chin_y = _mark_y("chin")

        eL_x, eR_x = _mark_x("eye_l"), _mark_x("eye_r")
        if eL_x is not None and eR_x is not None:
            cx = 0.5 * (eL_x + eR_x)
        elif _mark_x("face_cx") is not None:
            cx = float(_mark_x("face_cx"))
        elif eye_y is not None:
            band = alpha[max(0, int(eye_y - 8)):min(H, int(eye_y + 8)), :] > 30
            xs = np.where(band.any(axis=0))[0]
            if len(xs) > 0:
                cx = 0.5 * float(xs.min() + xs.max())

        if eye_y is not None:
            if chin_y is not None and chin_y > eye_y:
                cy = eye_y + 0.20 * (chin_y - eye_y)
                half = max((chin_y - eye_y) * 1.38, 24.0)
            else:
                cy = eye_y + fg_h * 0.015
                half = max(fg_h * 0.085, 24.0)

    x0, y0 = int(round(cx - half)), int(round(cy - half))
    x1, y1 = int(round(cx + half)), int(round(cy + half))
    canvas = Image.new("RGB", (max(1, x1 - x0), max(1, y1 - y0)), (38, 42, 54))
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(W, x1), min(H, y1)
    if sx1 > sx0 and sy1 > sy0:
        canvas.paste(comp.crop((sx0, sy0, sx1, sy1)), (sx0 - x0, sy0 - y0))
    return canvas.resize((size, size), Image.LANCZOS)


def _build_stage4_composite(
    cfg: dict,
    work: Path,
    head_ply_path: Path,
    skel_path: Path,
    out_ply: Path,
    eyes_dir: Path | None = None,
) -> tuple[np.ndarray, float]:
    """Build the exact Stage 4 open-eye face composite (carved head + eyeballs + open eyelid shells + mouth)."""
    skel_v2 = json.loads(skel_path.read_text(encoding="utf-8"))
    head_pol, _ = read_ply(head_ply_path)
    ed = eyes_dir if eyes_dir is not None else (work / "outputs")
    eye_L_loc, _ = read_ply(ed / "step4_eye_L_local.ply")
    eye_R_loc, _ = read_ply(ed / "step4_eye_R_local.ply")

    pL = np.asarray(skel_v2["bones"]["eye_L"]["head"], dtype=np.float32)
    pR = np.asarray(skel_v2["bones"]["eye_R"]["head"], dtype=np.float32)
    surf_L = np.asarray(skel_v2["bones"]["eye_L"]["meta"]["surface_center"], dtype=np.float32)
    surf_R = np.asarray(skel_v2["bones"]["eye_R"]["meta"]["surface_center"], dtype=np.float32)
    eyeball_r = float(skel_v2["bones"]["eye_L"]["meta"]["eyeball_radius"])
    D_eye = float(np.linalg.norm(surf_L - surf_R))
    face_cx = 0.5 * (float(surf_L[0]) + float(surf_R[0]))
    z_eye = 0.5 * (float(pL[2]) + float(pR[2]))
    sy = float(min(surf_L[1], surf_R[1]))

    eL = eye_L_loc.copy(); eL["x"] += pL[0]; eL["y"] += pL[1]; eL["z"] += pL[2]
    eR = eye_R_loc.copy(); eR["x"] += pR[0]; eR["y"] += pR[1]; eR["z"] += pR[2]

    eye_geom = skel_v2.get("eye_geometry") or {}
    m_ratio = cfg.get("proportions", {}).get("mouth_below_eye_over_deye")
    if m_ratio is not None:
        # Clamp mouth_z_hint safely above chin so large chibi D_eye never pushes mouth onto neck/collar
        fz0_c = float(cfg.get("proportions", {}).get("face_z_range", [z_eye - 1.4 * D_eye, z_eye])[0])
        mouth_z_hint = max(z_eye - float(m_ratio) * D_eye, fz0_c + 0.25 * max(z_eye - fz0_c, 0.5 * D_eye))
    else:
        mouth_z_hint = eye_geom.get("mouth_z") or cfg.get("proportions", {}).get("mouth_z")
    mouth_meta = detect_mouth_landmarks(
        head_pol, face_cx, z_eye, sy, D_eye, eyeball_r,
        mouth_z_hint=float(mouth_z_hint) if mouth_z_hint is not None else None,
    )
    if cfg.get("colors", {}).get("lip_line_rgb") is not None:
        mouth_meta["lip_rgb"] = list(cfg["colors"]["lip_line_rgb"])
    head_m = carve_mouth_pocket(head_pol, mouth_meta)
    mouth_closed = build_procedural_mouth(
        mouth_meta, 0.0, head_pol.dtype,
        width_scale=MOUTH_PRESETS["closed"][1],
        smile=MOUTH_PRESETS["closed"][2],
        roundness=MOUTH_PRESETS["closed"][3],
    )

    body_xyz = np.column_stack([head_m["x"], head_m["y"], head_m["z"]]).astype(np.float32)
    body_fdc = np.column_stack([head_m["f_dc_0"], head_m["f_dc_1"], head_m["f_dc_2"]]).astype(np.float32)
    body_rgb = np.clip(0.5 + SH_C0 * body_fdc, 0.0, 1.0)
    body_op = 1.0 / (1.0 + np.exp(-np.clip(head_m["opacity"], -20, 20)))
    lum = 0.299 * body_rgb[:, 0] + 0.587 * body_rgb[:, 1] + 0.114 * body_rgb[:, 2]
    eye_style = skel_v2.get("eye_style") or {}
    skin_rgb = np.asarray(eye_style.get("skin_rgb_3d") or mouth_meta["skin_rgb"], np.float32)
    skin_lum = float(0.299 * skin_rgb[0] + 0.587 * skin_rgb[1] + 0.114 * skin_rgb[2])

    not_eye_L = np.hypot(body_xyz[:, 0] - surf_L[0], body_xyz[:, 2] - surf_L[2]) > 0.35 * D_eye
    not_eye_R = np.hypot(body_xyz[:, 0] - surf_R[0], body_xyz[:, 2] - surf_R[2]) > 0.35 * D_eye
    skin_mask = (
        not_eye_L & not_eye_R & (body_op > 0.30)
        & (np.linalg.norm(body_rgb - skin_rgb[None, :], axis=1) < 0.22)
        & (np.abs(body_xyz[:, 0] - face_cx) < 1.50 * D_eye)
        & (body_xyz[:, 2] > z_eye - 1.00 * D_eye) & (body_xyz[:, 2] < z_eye + 0.55 * D_eye)
        & (body_xyz[:, 1] < sy + 0.75 * D_eye)
    )
    skin_xyz = body_xyz[skin_mask]
    skin_fdc = body_fdc[skin_mask]
    pure_cheek = (
        (body_op > 0.30)
        & (np.abs(body_xyz[:, 0] - face_cx) < 0.65 * D_eye)
        & (body_xyz[:, 2] > z_eye - 0.55 * D_eye) & (body_xyz[:, 2] < z_eye - 0.14 * D_eye)
        & (body_xyz[:, 1] < sy + 0.025)
        & (np.linalg.norm(body_rgb - skin_rgb[None, :], axis=1) < 0.14)
        & (lum > skin_lum * 0.85)
    )
    _, eye_preset_params = get_eye_preset(cfg, eye_style)
    # Keep natural local IDW shading on textured/realistic faces; only flatten cheek blush on cel/doll styles
    if pure_cheek.sum() >= 10 and eye_preset_params.get("preset") != "realistic":
        pure_fdc = ((np.median(body_rgb[pure_cheek], axis=0).astype(np.float32) - 0.5) / SH_C0)[None, :]
        skin_fdc = np.broadcast_to(pure_fdc, skin_fdc.shape).copy()
    skin_scale_med = float(np.median(np.exp(head_m["scale_0"][skin_mask]))) if skin_mask.any() else 0.002

    prop_cfg = dict(cfg.get("proportions", {}))
    prop_cfg.update({k: v for k, v in eye_geom.items() if v is not None})
    if "eyelid_shell_rx_rz" in prop_cfg and len(prop_cfg["eyelid_shell_rx_rz"]) == 2:
        rx_e, rz_e = float(prop_cfg["eyelid_shell_rx_rz"][0]), float(prop_cfg["eyelid_shell_rx_rz"][1])
    else:
        rx_e, rz_e = max(eyeball_r * 1.48, 0.42 * D_eye), max(eyeball_r * 1.28, 0.36 * D_eye)
    if "eyelid_lash_top_bottom_z" in prop_cfg and len(prop_cfg["eyelid_lash_top_bottom_z"]) == 2:
        lash_top_bot = (float(prop_cfg["eyelid_lash_top_bottom_z"][0]), float(prop_cfg["eyelid_lash_top_bottom_z"][1]))
    else:
        lash_top_bot = (rz_e * 0.45, -rz_e * 0.58)

    dz_cap_L = detect_lash_ceiling_dz(body_xyz, body_rgb, np.ones(len(head_m), dtype=bool), surf_L, rx_e, rz_e)
    dz_cap_R = detect_lash_ceiling_dz(body_xyz, body_rgb, np.ones(len(head_m), dtype=bool), surf_R, rx_e, rz_e)

    if bool(eye_preset_params.get("open_eyelid_mask", False)):
        sp_r_body = np.maximum(np.exp(head_m["scale_0"]), np.exp(head_m["scale_2"]))
        for pos_e, sc_c in ((pL, surf_L), (pR, surf_R)):
            dx_a = (body_xyz[:, 0] - sc_c[0]) / max(rx_e * 0.92, 1e-5)
            dz_a = body_xyz[:, 2] - sc_c[2]
            y_eye_front = float(pos_e[1]) - eyeball_r
            in_slit_veil = (
                (np.abs(dx_a) <= 1.0)
                & (dz_a + sp_r_body * 1.6 >= lash_top_bot[1] * 0.90)
                & (dz_a - sp_r_body * 1.2 <= lash_top_bot[0] * 0.90)
                & (body_xyz[:, 1] <= y_eye_front + eyeball_r * 0.35)
                & (body_xyz[:, 1] >= y_eye_front - max(eyeball_r * 1.20, 0.009))
                & (skin_mask | (lum > 0.45))
            )
            head_m["opacity"][in_slit_veil] = -12.0

    head_ref_xyz = body_xyz[body_op > 0.30]
    lash_L = build_eyelid_shell(
        pL, surf_L, skin_xyz, skin_fdc, skin_scale_med, 0.0, head_pol.dtype,
        rx_rz=(rx_e, rz_e), lash_top_bot=lash_top_bot, lash_rgb=cfg.get("colors", {}).get("lash_rgb"),
        dz_top_cap=dz_cap_L, face_quad_coef=skel_v2["bones"]["eye_L"]["meta"].get("face_quad_coef"),
        always_draw_lash=True, eye_style=eye_style, eye_radius=eyeball_r, ref_xyz=head_ref_xyz,
        side="eye_L", preset_params=eye_preset_params,
    )
    lash_R = build_eyelid_shell(
        pR, surf_R, skin_xyz, skin_fdc, skin_scale_med, 0.0, head_pol.dtype,
        rx_rz=(rx_e, rz_e), lash_top_bot=lash_top_bot, lash_rgb=cfg.get("colors", {}).get("lash_rgb"),
        dz_top_cap=dz_cap_R, face_quad_coef=skel_v2["bones"]["eye_R"]["meta"].get("face_quad_coef"),
        always_draw_lash=True, eye_style=eye_style, eye_radius=eyeball_r, ref_xyz=head_ref_xyz,
        side="eye_R", preset_params=eye_preset_params,
    )
    comp = np.concatenate([head_m, eL, eR, lash_L, lash_R, mouth_closed], axis=0)
    write_ply(out_ply, comp)
    target = np.array([face_cx, z_eye - 0.16 * D_eye, -0.5 * float(surf_L[1] + surf_R[1])], dtype=np.float32)
    return target, D_eye


def main():
    ap = argparse.ArgumentParser(description="Render Stage 4 ~320px macro face/eye design comparison sheet.")
    ap.add_argument("--config", required=True, help="Path to character_config.json")
    ap.add_argument("--body-ply", default=None, help="Stage 3 body PLY (default: 03_body/body.ply)")
    ap.add_argument("--head-ply", default=None, help="Stage 4 carved head PLY (default: 04_face/head_base.ply -> outputs/step3_carved.ply)")
    ap.add_argument("--skeleton", default=None, help="Stage 4 skeleton JSON (default: outputs/step2_skeleton.json)")
    ap.add_argument("--eyes-dir", default=None, help="Directory containing step4_eye_L/R_local.ply (default: outputs/)")
    ap.add_argument("--ref-image", default=None, help="Original 2D reference image (default: 01_input/front_rgba.png)")
    ap.add_argument("--out", default=None, help="Output PNG path (default: qa/face_design_compare.png)")
    ap.add_argument("--tile-size", type=int, default=320)
    args = ap.parse_args()

    cfg = load_config(args.config)
    work = Path(cfg["work_dir"]).resolve()
    body_ply = Path(args.body_ply) if args.body_ply else (work / "03_body" / "body.ply")
    if args.head_ply:
        head_ply = Path(args.head_ply)
    elif (work / "04_face" / "head_base.ply").exists():
        head_ply = work / "04_face" / "head_base.ply"
    else:
        head_ply = work / "outputs" / "step3_carved.ply"
    skel_path = Path(args.skeleton) if args.skeleton else (work / "outputs" / "step2_skeleton.json")
    ref_path = Path(args.ref_image) if args.ref_image else (
        work / "01_input" / "front_rgba.png" if (work / "01_input" / "front_rgba.png").exists() else work / "01_input" / "front_raw.png"
    )
    lm_path = work / "01_input" / "landmarks.json"
    out_png = Path(args.out) if args.out else (work / "qa" / "face_design_compare.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)

    for p, label in ((body_ply, "body-ply"), (head_ply, "head-ply"), (skel_path, "skeleton")):
        if not p.exists():
            sys.exit(f"[FaceCompare] Missing {label}: {p}")

    tmp_dir = out_png.parent / "_face_compare_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    comp_ply = tmp_dir / "stage4_open_composite.ply"
    eyes_dir = Path(args.eyes_dir) if args.eyes_dir else (work / "outputs")
    target, D_eye = _build_stage4_composite(cfg, work, head_ply, skel_path, comp_ply, eyes_dir=eyes_dir)
    dist = max(0.28, D_eye * 8.2)

    shots = []
    for yaw in (0.0, 35.0, 60.0):
        shots.append({"plys": [body_ply], "is_z_up": True, "target": target.tolist(), "distance": dist, "yaw": yaw, "pitch": 0.0, "fov": 24.0})
        shots.append({"plys": [comp_ply], "is_z_up": True, "target": target.tolist(), "distance": dist, "yaw": yaw, "pitch": 0.0, "fov": 24.0})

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
