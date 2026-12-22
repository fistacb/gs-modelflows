"""Resolve a material library and theme without editing the source design."""
from copy import deepcopy
from fnmatch import fnmatchcase
import json
from pathlib import Path


# One word sets both the baked surface and the gs-render material.
LOOKS = {
    "plain": {"surface":"plain"},
    "anime": {"surface":{"type":"anime","shade":.7}},
    "gem": {"surface":{"type":"gem","cuts":"auto"},"material":"glass"},
    "metal": {"surface":"metal","material":"metal"},
    "yarn": {"surface":"yarn","material":"cloth"},
    "cloth": {"surface":"plain","material":"cloth"},
    "leather": {"surface":"plain","material":"leather"},
    "eye": {"surface":"plain","material":"eye"},
    "water": {"surface":"plain","material":"water"},
}


def resolve_look(name, custom, seen=()):
    if name in seen:
        raise ValueError(f"Look refers to itself: {name}")
    if name not in custom:
        if name not in LOOKS:
            raise ValueError(f"Unknown look {name}. Use {sorted(LOOKS)} or define it under looks")
        return deepcopy(LOOKS[name])
    spec = custom[name]
    if not isinstance(spec,dict) or set(spec)-{"base","surface","material","color"}:
        raise ValueError(f"Look {name}: only base, surface, material and color")
    style = resolve_look(spec["base"],custom,(*seen,name)) if "base" in spec else {}
    style.update(deepcopy({k:v for k,v in spec.items() if k!="base"}))
    return style


def restyle(part, style):
    part.update(style)
    if "color" in style:
        # Linings and rolled ends follow the new color, a little darker.
        base = bytes.fromhex(style["color"].lstrip("#"))
        dark = bytes(round(v*.7) for v in base).hex()
        for key,value in dict(rim_color=base.hex(),cap_color=base.hex(),inner_color=dark,spiral_color=dark).items():
            if key in part:
                part[key] = value


def apply_looks(design):
    """Expand look names. A part's own look or surface wins over the look of the whole model."""
    custom = design.get("looks",{})
    if "look" not in design and not any("look" in p for p in design["parts"]):
        return design
    cfg = deepcopy(design)
    for p in cfg["parts"]:
        if "look" in p:
            style = resolve_look(p.pop("look"),custom)
            # The named look decides color. Explicit surface and material still refine it.
            restyle(p,{k:v for k,v in style.items() if k=="color" or k not in p})
        elif "look" in cfg and p.get("kind")!="decal" and "surface" not in p:
            restyle(p,resolve_look(cfg["look"],custom))
        elif "look" in cfg and "surface" not in p:
            p["surface"] = "plain"
    return cfg


def read(path):
    return path.read_text(encoding="utf-8-sig")


def apply_theme(design, path):
    path = Path(path)
    theme = json.loads(read(path))
    unknown = set(theme)-{"library","materials","palette","parts","surface","look","looks"}
    if unknown:
        raise ValueError(f"Unknown theme fields: {unknown}")
    materials = {}
    if "library" in theme:
        materials.update(json.loads(read(path.parent/theme["library"])))
    materials.update(theme.get("materials",{}))
    cfg = deepcopy(design)
    if "surface" in theme:
        cfg["surface"] = theme["surface"]
    if "look" in theme:
        cfg["look"] = theme["look"]
    cfg.setdefault("looks",{}).update(theme.get("looks",{}))
    if not cfg["looks"]:
        del cfg["looks"]
    parts = cfg["parts"]
    for pattern,rule in theme.get("parts",{}).items():
        if isinstance(rule,str):
            rule = {"use":rule}
        style = {}
        if "use" in rule:
            if rule["use"] not in materials:
                raise ValueError(f"Unknown material: {rule['use']}")
            style.update(materials[rule["use"]])
        style.update({k:v for k,v in rule.items() if k!="use"})
        if set(style)-{"color","surface","material","look"}:
            raise ValueError(f"Only color, surface, material and look can be themed: {pattern}")
        matched = [p for p in parts if fnmatchcase(p["id"],pattern)]
        if not matched:
            raise ValueError(f"No parts match {pattern}")
        for p in matched:
            if "look" in style:
                for key in ("surface","material"):
                    p.pop(key,None)
            p.update(deepcopy(style))
    palette = {k.lstrip("#").lower():v for k,v in theme.get("palette",{}).items()}
    for p in parts+cfg.get("features",[]):
        # Character parts keep projection settings (an object) under paint, mascots a list of patches.
        patches = p.get("paint",[])
        for layer in [p,*(patches if isinstance(patches,list) else [])]:
            color = layer.get("color")
            if isinstance(color,str):
                layer["color"] = palette.get(color.lstrip("#").lower(),color)
    return cfg
