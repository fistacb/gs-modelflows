#!/usr/bin/env python3
"""Procedurally derive character_config proportions and 2D skin color model from 01_input/landmarks.json + front_rgba.png.

Eliminates hand-typed magic numbers in character_config.json so initial model construction
(Stage 3-5) is mathematically anchored to the character's measured 2D proportions and skin tone.

Usage:
  python scripts/derive_config_from_landmarks.py --config character_config.json
  python scripts/derive_config_from_landmarks.py --config character_config.json --landmarks 01_input/landmarks.json --write
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from config_loader import load_config  # noqa: E402
from eye_presets import EYE_STYLE_PRESETS, classify_eye_style_from_2d, get_eye_preset, resolve_landmark_image  # noqa: E402


def resolve_preset_with_auto(cfg: dict, lm: dict, lm_path: Path | None) -> tuple[str, dict]:
    """Explicit registered eye_style preset wins; otherwise classify from 2D design art + landmarks."""
    es = cfg.get("eye_style")
    explicit = ""
    if isinstance(es, str):
        explicit = es.lower().strip()
    elif isinstance(es, dict):
        explicit = str(es.get("preset", "")).lower().strip()
        if explicit not in EYE_STYLE_PRESETS and explicit not in ("", "auto"):
            bp = str(es.get("base_preset", "")).lower().strip()
            if bp in EYE_STYLE_PRESETS:
                return bp, {"reason": f"custom preset -> base_preset {bp}"}
    if explicit in EYE_STYLE_PRESETS:
        return explicit, {"reason": "explicit eye_style.preset"}
    c_mode = str(cfg.get("colors", {}).get("eye_render_style", "auto")).lower().strip()
    if c_mode in EYE_STYLE_PRESETS:
        return c_mode, {"reason": "explicit colors.eye_render_style"}
    return classify_eye_style_from_2d(lm, lm_path)


def _rgb_to_lab(rgb01: np.ndarray) -> np.ndarray:
    """Convert RGB float32 in [0, 1] (..., 3) to CIE Lab (L in 0..100, a/b around 0)."""
    f = np.clip(rgb01, 0.0, 1.0).astype(np.float32)
    lin = np.where(f > 0.04045, ((f + 0.055) / 1.055) ** 2.4, f / 12.92)
    X = (lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375) / 0.95047
    Y = (lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750)
    Z = (lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041) / 1.08883
    eps = 0.008856
    fx = np.where(X > eps, np.cbrt(X), 7.787 * X + 16.0 / 116.0)
    fy = np.where(Y > eps, np.cbrt(Y), 7.787 * Y + 16.0 / 116.0)
    fz = np.where(Z > eps, np.cbrt(Z), 7.787 * Z + 16.0 / 116.0)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def sample_2d_skin_model(img_path: Path, lm: dict) -> dict | None:
    """Sample the character's true cheek & lower-face skin color distribution from 2D front_rgba.png."""
    marks = lm.get("marks", {})
    if not img_path.exists() or "eye_l" not in marks or "eye_r" not in marks:
        return None
    im = np.asarray(Image.open(img_path).convert("RGBA"), dtype=np.float32) / 255.0
    H, W = im.shape[:2]
    rgb, alpha = im[..., :3], im[..., 3]
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    el_x, el_y = float(marks["eye_l"]["x_px"]), float(marks["eye_l"]["y_px"])
    er_x, er_y = float(marks["eye_r"]["x_px"]), float(marks["eye_r"]["y_px"])
    d_eye_px = max(float(np.hypot(er_x - el_x, er_y - el_y)), 12.0)

    patches = []
    # Cheek patches directly below each eye + nose bridge between eyes
    regions = [
        (el_x - 0.24 * d_eye_px, el_x + 0.24 * d_eye_px, el_y + 0.24 * d_eye_px, el_y + 0.48 * d_eye_px),
        (er_x - 0.24 * d_eye_px, er_x + 0.24 * d_eye_px, er_y + 0.24 * d_eye_px, er_y + 0.48 * d_eye_px),
        (0.5 * (el_x + er_x) - 0.14 * d_eye_px, 0.5 * (el_x + er_x) + 0.14 * d_eye_px,
         0.5 * (el_y + er_y) + 0.05 * d_eye_px, 0.5 * (el_y + er_y) + 0.45 * d_eye_px),
    ]
    for x0, x1, y0, y1 in regions:
        ix0, ix1 = max(0, int(round(x0))), min(W, int(round(x1)))
        iy0, iy1 = max(0, int(round(y0))), min(H, int(round(y1)))
        if ix1 > ix0 + 1 and iy1 > iy0 + 1:
            pa = alpha[iy0:iy1, ix0:ix1]
            pl = lum[iy0:iy1, ix0:ix1]
            # Exclude transparent pixels and very dark line-art outliers
            ok = (pa > 0.85) & (pl > 0.18)
            if ok.any():
                patches.append(rgb[iy0:iy1, ix0:ix1][ok])
    if not patches:
        return None
    pts = np.concatenate(patches, axis=0)
    # Robust trim: keep pixels within 1.8x MAD of median Lab so stray bangs/blush/lineart don't skew skin
    lab = _rgb_to_lab(pts)
    med_lab = np.median(lab, axis=0)
    d_lab = np.linalg.norm(lab - med_lab[None, :], axis=1)
    mad = max(float(np.median(d_lab)), 2.5)
    inliers = d_lab <= max(2.2 * mad, 10.0)
    if inliers.sum() >= 12:
        pts, lab = pts[inliers], lab[inliers]
    med_rgb = np.median(pts, axis=0)
    med_lab = np.median(lab, axis=0)
    std_lab = np.std(lab, axis=0)
    return {
        "source": str(img_path),
        "sample_count": int(len(pts)),
        "median_rgb": [round(float(v), 4) for v in med_rgb],
        "median_lab": [round(float(v), 2) for v in med_lab],
        "std_lab": [round(float(v), 2) for v in std_lab],
    }


def derive_proportions(lm: dict, preset_name: str) -> dict:
    """Compute normalized proportions strictly from landmarks.json and eye preset."""
    marks = lm.get("marks", {})
    d_eye = float(lm.get("D_eye", 0.0))
    if d_eye <= 0.005 and "eye_l" in marks and "eye_r" in marks:
        d_eye = abs(float(marks["eye_l"]["x"]) - float(marks["eye_r"]["x"]))
    if d_eye <= 0.005:
        raise ValueError("landmarks.json has no valid D_eye or eye_l/eye_r marks")

    t_eye = 0.5 * (float(marks["eye_l"]["t"]) + float(marks["eye_r"]["t"]))
    t_chin = float(marks["chin"]["t"]) if "chin" in marks else max(0.0, t_eye - 1.45 * d_eye)
    t_mouth = float(marks["mouth"]["t"]) if "mouth" in marks else (t_chin + 0.38 * max(t_eye - t_chin, 0.01))
    mouth_below_eye_over_deye = round(max(t_eye - t_mouth, 0.35 * d_eye) / max(d_eye, 1e-4), 4)
    t_neck = float(marks["neck_base"]["t"]) if "neck_base" in marks else max(0.0, t_chin - 1.05 * d_eye)
    t_sh = float(marks["shoulder"]["t"]) if "shoulder" in marks else max(0.0, t_neck - 0.80 * d_eye)
    t_waist = float(marks["waist"]["t"]) if "waist" in marks else max(0.35, t_sh - 0.16)
    t_hem = float(marks["robe_hem"]["t"]) if "robe_hem" in marks else float(marks.get("skirt_hem", {}).get("t", 0.12))
    t_ankle = float(marks["ankle"]["t"]) if "ankle" in marks else 0.06

    # Preset-aware eye geometry ratios (calibrated against true 3D inter-ocular distance D_eye).
    if preset_name == "doll":
        excl_rx = round(d_eye * 0.290, 5)
        excl_rz = round(d_eye * 0.295, 5)
        r_eye = round(d_eye * 0.335, 5)
        shell_rx = round(excl_rx * 1.24, 5)
        shell_rz = round(excl_rz * 1.12, 5)
        lash_top_ratio, lash_bot_ratio = 0.90, -0.35
    elif preset_name == "realistic":
        excl_rx = round(d_eye * 0.255, 5)
        excl_rz = round(d_eye * 0.135, 5)
        r_eye = round(d_eye * 0.215, 5)
        shell_rx = round(excl_rx * 1.12, 5)
        shell_rz = round(excl_rz * 1.25, 5)
        lash_top_ratio, lash_bot_ratio = 0.72, -0.64
    else:  # anime_sharp (and other sharp/slender styles)
        excl_rx = round(d_eye * 0.283, 5)
        excl_rz = round(d_eye * 0.117, 5)
        r_eye = round(d_eye * 0.210, 5)
        shell_rx = round(excl_rx * 1.11, 5)
        shell_rz = round(excl_rz * 1.26, 5)
        lash_top_ratio, lash_bot_ratio = 0.68, -0.63

    excl_ry = round(max(r_eye * 2.05, 0.012), 5)
    lash_top = round(excl_rz * lash_top_ratio, 5)
    lash_bot = round(excl_rz * lash_bot_ratio, 5)

    # Estimate shoulder half-width from profile near shoulder height if available
    sh_half = 0.085
    profile = lm.get("profile", [])
    if profile:
        near_sh = [p["width"] for p in profile if abs(float(p["t"]) - t_sh) <= 0.03]
        if near_sh:
            # Silhouette width at shoulder includes outer sleeve/deltoid; bone shoulder sits ~33% of full span
            sh_half = round(float(np.clip(float(np.median(near_sh)) * 0.33, 0.055, 0.135)), 4)

    face_z_lo = round(max(0.0, t_chin - 0.005), 4)
    face_z_hi = round(min(0.995, t_eye + max(0.85 * d_eye, 0.030)), 4)
    eye_half_z = min(0.42 * d_eye, max(0.42 * (t_eye - t_chin), 0.014))
    eye_z_lo = round(max(face_z_lo + 0.010, t_eye - eye_half_z), 4)
    eye_z_hi = round(min(face_z_hi, t_eye + eye_half_z), 4)

    return {
        "eye_z_range": [eye_z_lo, eye_z_hi],
        "face_z_range": [face_z_lo, face_z_hi],
        "neck_z_range": [round(t_neck, 4), round(t_chin, 4)],
        "arm_z_range": [round(max(0.28, t_waist - 0.18), 3), round(min(0.88, t_sh + 0.02), 3)],
        "arm_cut_abs_x": round(sh_half + 0.010, 4),
        "shoulder_half_width": sh_half,
        "wrist_scan_s_range": [0.72, 0.88],
        "skirt_z_range": [round(max(0.04, t_hem), 3), round(min(0.70, t_waist - 0.04), 3)],
        "legs_max_z": round(max(0.25, t_waist - 0.14), 3),
        "ankle_z": round(t_ankle, 4),
        "mouth_z": round(t_mouth, 4),
        "mouth_below_eye_over_deye": mouth_below_eye_over_deye,
        "d_eye_2d": round(d_eye, 5),
        "eyeball_radius": r_eye,
        "socket_exclusion_radius": [excl_rx, excl_ry, excl_rz],
        "eyelid_shell_rx_rz": [shell_rx, shell_rz],
        "eyelid_lash_top_bottom_z": [lash_top, lash_bot],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="Path to character_config.json")
    ap.add_argument("--landmarks", default=None, help="Path to 01_input/landmarks.json")
    ap.add_argument("--image", default=None, help="Path to 01_input/front_rgba.png")
    ap.add_argument("--write", action="store_true", help="Write derived proportions & skin model back into --config")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = load_config(str(cfg_path))
    work_dir = Path(cfg["work_dir"])
    lm_path = Path(args.landmarks) if args.landmarks else (work_dir / "01_input" / "landmarks.json")
    if not lm_path.exists():
        raise FileNotFoundError(f"landmarks.json not found: {lm_path}")
    lm = json.loads(lm_path.read_text(encoding="utf-8"))

    # Determine preset: explicit eye_style.preset (registered name) > 2D design-art auto classifier
    # (chibi D_eye -> doll, no cel sclera/iris -> realistic, else anime_sharp).
    preset_name, auto_feats = resolve_preset_with_auto(cfg, lm, lm_path)
    print(f"[EyeStyleAuto] preset={preset_name} feats={auto_feats}")

    derived_prop = derive_proportions(lm, preset_name)
    derived_prop["eye_style_auto"] = preset_name
    img_path = Path(args.image) if args.image else (resolve_landmark_image(lm, lm_path) or (work_dir / "01_input" / "front_rgba.png"))
    skin_model = sample_2d_skin_model(Path(img_path), lm)

    summary = {
        "preset": preset_name,
        "proportions": derived_prop,
        "derived_skin_2d": skin_model,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.write:
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        raw_cfg.setdefault("proportions", {}).update(derived_prop)
        if skin_model is not None:
            raw_cfg["derived_skin_2d"] = skin_model
        cfg_path.write_text(json.dumps(raw_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Updated {cfg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
