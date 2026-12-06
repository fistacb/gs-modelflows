"""Centralized Eye Style Presets & Parameter Resolution for gs-modeling.

Provides a unified, extensible registry of eye archetypes (eyeball shading +
asymmetric almond eyelid aperture + upper/lower eyelash & crease lines +
socket carving aspect) so characters are no longer restricted to chibi/doll eyes.

To add a new eye pattern (e.g., tareme / droopy, jitome / half-lidded, cat slit),
add an entry to EYE_STYLE_PRESETS here; step2, step3, step4, step4b, and video
renderers pick it up automatically.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any


EYE_STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "doll": {
        "description": "Large rounded chibi/doll anime eyes with bright lower crescent glow and dual highlights.",
        # --- Eyeball / Iris ---
        "default_iris_deg": (44.0, 52.0),
        "iris_z_offset_deg": 0.0,
        "iris_deg_clamp_x": (40.0, 54.0),
        "iris_deg_clamp_z": (46.0, 60.0),
        "iris_edge_sharpness": 0.0,
        "sclera_whiteness": 0.0,
        "pupil_shape": "ellipse",
        "pupil_scale": (0.30, 0.32),
        "pupil_strength": 0.90,
        "iris_rim_strength": 0.62,
        "glow_strength": 0.84,
        "upper_shade_strength": 0.16,
        "iris_upper_shadow": 0.0,
        "sclera_edge_shade": 0.06,
        "highlights": [
            (-0.34, 0.28, 7.2, 11.2, 1.00, [1.00, 0.99, 0.98]),
            (0.30, -0.32, 3.8, 6.2, 1.00, [1.00, 0.96, 0.92]),
        ],
        # --- Socket & Eyelid Aperture ---
        "opening_aspect_z": 1.0,
        "open_eyelid_mask": False,
        "upper_lash_z_ratio": 0.94,
        "lower_rim_z_ratio": -1.05,
        "eye_slant": 0.0,
        "upper_arch_inner": 0.56,
        "upper_arch_outer": 0.56,
        "upper_flatness": 0.0,
        "lower_arch_inner": 0.28,
        "lower_arch_outer": 0.28,
        "lash_wing": 0.0,
        "lash_span_u": 0.82,
        "lash_thick_mul": 1.0,
        "lash_sharpness": 0.35,
        "lash_darkness_cap": 0.65,
        "draw_lower_lash": False,
        "lower_lash_thick_mul": 0.0,
        "lower_lash_alpha": 0.0,
        "lower_lash_u_range": (-0.6, 0.85),
        "draw_upper_crease": False,
        "crease_offset_rz": 0.28,
        "crease_alpha": 0.0,
    },
    "anime_sharp": {
        "description": (
            "Sleek, narrow, sharp-angled anime eyes (e.g. wuxia / cool / adult male or fierce female). "
            "Features an asymmetric upturned almond aperture, open-state skin masking, crisp upper & "
            "subtle lower eyeliner, thin double-eyelid crease, compact round iris with strong upper-lid "
            "cast shadow, and minimal highlight."
        ),
        # --- Eyeball / Iris ---
        "default_iris_deg": (35.0, 36.0),
        "iris_z_offset_deg": 0.5,
        "iris_deg_clamp_x": (28.0, 40.0),
        "iris_deg_clamp_z": (28.0, 42.0),
        "iris_edge_sharpness": 1.0,
        "sclera_whiteness": 0.85,
        "pupil_shape": "ellipse",
        "pupil_scale": (0.36, 0.38),
        "pupil_strength": 0.98,
        "iris_rim_strength": 0.92,
        "glow_strength": 0.24,
        "upper_shade_strength": 0.18,
        "iris_upper_shadow": 0.26,
        "sclera_edge_shade": 0.06,
        "highlights": [
            (-0.28, 0.20, 2.0, 3.0, 0.95, [1.00, 0.99, 0.97]),
        ],
        # --- Socket & Eyelid Aperture ---
        "opening_aspect_z": 0.72,
        "open_eyelid_mask": True,
        "upper_lash_z_ratio": 0.88,
        "lower_rim_z_ratio": -1.00,
        "eye_slant": 0.16,
        "upper_arch_inner": 0.48,
        "upper_arch_outer": 0.22,
        "upper_flatness": 0.40,
        "lower_arch_inner": 0.20,
        "lower_arch_outer": 0.32,
        "lash_wing": 0.15,
        "lash_span_u": 0.96,
        "lash_thick_mul": 0.85,
        "lash_sharpness": 0.95,
        "lash_darkness_cap": 0.14,
        "draw_lower_lash": True,
        "lower_lash_thick_mul": 0.40,
        "lower_lash_alpha": 0.84,
        "lower_lash_u_range": (-0.65, 0.92),
        "draw_upper_crease": True,
        "crease_offset_rz": 0.46,
        "crease_alpha": 0.32,
    },
    "realistic": {
        "description": "Natural semi-realistic eyes with subtle upper lid shadow, small iris, and soft lash line.",
        # --- Eyeball / Iris ---
        "default_iris_deg": (26.0, 26.0),
        "iris_z_offset_deg": 1.0,
        "iris_deg_clamp_x": (22.0, 30.0),
        "iris_deg_clamp_z": (22.0, 30.0),
        "iris_edge_sharpness": 0.6,
        "sclera_whiteness": 0.4,
        "pupil_shape": "ellipse",
        "pupil_scale": (0.40, 0.40),
        "pupil_strength": 0.95,
        "iris_rim_strength": 0.68,
        "glow_strength": 0.08,
        "upper_shade_strength": 0.44,
        "iris_upper_shadow": 0.48,
        "sclera_edge_shade": 0.20,
        "highlights": [
            (-0.26, 0.26, 1.6, 3.2, 0.45, [0.98, 0.98, 0.98]),
        ],
        # --- Socket & Eyelid Aperture ---
        "opening_aspect_z": 0.80,
        "open_eyelid_mask": True,
        "upper_lash_z_ratio": 0.72,
        "lower_rim_z_ratio": -0.88,
        "eye_slant": 0.08,
        "upper_arch_inner": 0.52,
        "upper_arch_outer": 0.46,
        "upper_flatness": 0.15,
        "lower_arch_inner": 0.30,
        "lower_arch_outer": 0.34,
        "lash_wing": 0.04,
        "lash_span_u": 0.90,
        "lash_thick_mul": 0.85,
        "lash_sharpness": 0.55,
        "lash_darkness_cap": 0.32,
        "draw_lower_lash": True,
        "lower_lash_thick_mul": 0.34,
        "lower_lash_alpha": 0.52,
        "lower_lash_u_range": (-0.50, 0.88),
        "draw_upper_crease": True,
        "crease_offset_rz": 0.34,
        "crease_alpha": 0.36,
    },
}


def resolve_eye_style_name(cfg: dict | None = None, skel_eye_style: dict | None = None) -> str:
    """Resolve the active eye style preset name from config / skeleton / head-height heuristic.

    If `preset` is `"custom"` (or an unregistered name with `base_preset` specified), returns the
    base preset name (`anime_sharp` by default when `open_eyelid_mask` is not explicitly False)
    so custom parameter dictionaries work seamlessly without failing lookup.
    """
    cfg = cfg or {}
    skel_eye_style = skel_eye_style or {}

    # Priority 1: explicit cfg["eye_style"]["preset"] or cfg["colors"]["eye_render_style"]
    es_cfg = cfg.get("eye_style")
    if isinstance(es_cfg, str) and es_cfg.lower().strip() in EYE_STYLE_PRESETS:
        return es_cfg.lower().strip()
    if isinstance(es_cfg, dict):
        p = str(es_cfg.get("preset", "")).lower().strip()
        if p in EYE_STYLE_PRESETS:
            return p
        if p and p != "auto":
            bp = str(es_cfg.get("base_preset", "")).lower().strip()
            if bp in EYE_STYLE_PRESETS:
                return bp
            return "doll" if es_cfg.get("open_eyelid_mask") is False else "anime_sharp"

    c_mode = str(cfg.get("colors", {}).get("eye_render_style", "auto")).lower().strip()
    if c_mode in EYE_STYLE_PRESETS:
        return c_mode

    # Priority 2: preset recorded in skeleton.json["eye_style"]["preset"]
    sk_p = str(skel_eye_style.get("preset", "")).lower().strip()
    if sk_p in EYE_STYLE_PRESETS:
        return sk_p
    if sk_p and sk_p != "auto":
        sk_bp = str(skel_eye_style.get("base_preset", "")).lower().strip()
        if sk_bp in EYE_STYLE_PRESETS:
            return sk_bp
        return "anime_sharp"

    # Priority 3: auto-detect from head-to-body ratio (tall anime >= ~5.5 heads -> anime_sharp, chibi -> doll)
    fz0 = float(cfg.get("proportions", {}).get("face_z_range", [0.71, 0.83])[0])
    return "anime_sharp" if fz0 >= 0.78 else "doll"


def get_eye_preset(
    cfg: dict | None = None,
    skel_eye_style: dict | None = None,
    preset_override: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return `(preset_name, merged_params)` combining base preset + skeleton overrides + config overrides."""
    if preset_override and preset_override.lower().strip() in EYE_STYLE_PRESETS:
        name = preset_override.lower().strip()
    else:
        name = resolve_eye_style_name(cfg, skel_eye_style)

    params = deepcopy(EYE_STYLE_PRESETS[name])
    params["preset"] = name

    # Merge any preset-level overrides stored in skeleton["eye_style"]["overrides"]
    if isinstance(skel_eye_style, dict):
        sk_ov = skel_eye_style.get("overrides")
        if isinstance(sk_ov, dict):
            for k, v in sk_ov.items():
                if k not in ("preset", "base_preset", "note"):
                    params[k] = v

    # Merge config-level overrides from cfg["eye_style"] (dict) or cfg["eye_style_overrides"]
    if isinstance(cfg, dict):
        es_cfg = cfg.get("eye_style")
        if isinstance(es_cfg, dict):
            for k, v in es_cfg.items():
                if k not in ("preset", "base_preset", "note"):
                    params[k] = v
        ov = cfg.get("eye_style_overrides")
        if isinstance(ov, dict):
            params.update(ov)

    return name, params


PARAM_SCHEMA_DOC: dict[str, str] = {
    "default_iris_deg": "(rx_deg, rz_deg) angular iris size; e.g. (44,52) doll, (35,36) sharp, (22,22) sanpaku",
    "iris_z_offset_deg": "vertical iris center shift in deg (+up for cool/jitome, 0 centered)",
    "iris_edge_sharpness": "0.0 (soft doll) .. 1.0 (razor-crisp cel-anime micro-splats)",
    "sclera_whiteness": "0.0 (use sampled sclera) .. 1.0 (clean bright anime white)",
    "pupil_shape": "'ellipse' (round or cat slit via pupil_scale), 'diamond', or 'ring'",
    "pupil_scale": "(px, pz) fraction of iris radius; e.g. (0.36,0.38) round, (0.14,0.78) cat slit",
    "pupil_strength": "0.0..1.0 darkness blend of pupil",
    "iris_rim_strength": "0.0..1.0 darkness blend of outer iris ring",
    "glow_strength": "0.0..1.0 lower-iris crescent glow",
    "upper_shade_strength": "0.0..0.6 upper-lid cast shadow over sclera",
    "iris_upper_shadow": "0.0..0.7 upper-lid cast shadow over top of iris",
    "highlights": "list of [hx_f, hz_f, r0_deg, r1_deg, strength, [r,g,b]]; [] for dead/yandere eyes",
    "opening_aspect_z": "0.5..1.0 vertical carving aspect ratio",
    "open_eyelid_mask": "True to sculpt a crisp almond/slit aperture with open-state skin masking",
    "upper_lash_z_ratio": "0.35 (jitome/half-lidded) .. 0.95 (wide open) relative to iris_top_z",
    "lower_rim_z_ratio": "-0.65 (narrow) .. -1.05 (open) relative to iris_top_z",
    "eye_slant": "-0.25 (tareme/droopy) .. 0.0 (level) .. +0.25 (tsurime/upturned)",
    "upper_arch_inner": "0.2..0.7 inner-corner drop of upper eyelid",
    "upper_arch_outer": "0.15..0.7 outer-corner drop of upper eyelid (higher = droopy outer corner)",
    "upper_flatness": "0.0 (round dome) .. 0.7 (straight flat jitome/sharp lid)",
    "lash_wing": "-0.15 (drooping outer tip) .. 0.0 .. +0.25 (upturned cat/sharp wing)",
    "lash_thick_mul": "0.5..1.5 upper eyeliner thickness multiplier",
    "lash_sharpness": "0.0 (soft feathered) .. 1.0 (crisp single ink stroke)",
    "lash_darkness_cap": "max RGB channel for eyeliner (0.14 = crisp ink black, 0.65 = soft brown)",
    "draw_lower_lash": "True to render crisp lower eyeliner along lower aperture",
    "draw_upper_crease": "True to render thin double-eyelid crease line above upper lash",
}


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Inspect available gs-modeling eye style presets and custom schema.")
    ap.add_argument("--list", action="store_true", help="List registered eye presets")
    ap.add_argument("--schema", action="store_true", help="Show tunable parameters for creating custom/new presets")
    ap.add_argument("--show", default="", help="Print full JSON of a specific preset")
    args = ap.parse_args()

    if args.show:
        k = args.show.lower().strip()
        if k not in EYE_STYLE_PRESETS:
            raise SystemExit(f"Unknown preset '{k}'. Available: {list(EYE_STYLE_PRESETS)}")
        print(json.dumps(EYE_STYLE_PRESETS[k], indent=2, ensure_ascii=False))
    elif args.schema:
        print(json.dumps(PARAM_SCHEMA_DOC, indent=2, ensure_ascii=False))
    else:
        for k, v in EYE_STYLE_PRESETS.items():
            print(f"- {k}: {v.get('description', '')}")

