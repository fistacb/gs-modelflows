"""Resolve a material library and theme without editing the source design."""
from copy import deepcopy
from fnmatch import fnmatchcase
import json
from pathlib import Path


def read(path):
    return path.read_text(encoding="utf-8-sig")


def apply_theme(design, path):
    path = Path(path)
    theme = json.loads(read(path))
    unknown = set(theme)-{"library","materials","palette","parts","surface"}
    if unknown:
        raise ValueError(f"Unknown theme fields: {unknown}")
    materials = {}
    if "library" in theme:
        materials.update(json.loads(read(path.parent/theme["library"])))
    materials.update(theme.get("materials",{}))
    cfg = deepcopy(design)
    if "surface" in theme:
        cfg["surface"] = theme["surface"]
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
        if set(style)-{"color","surface","material"}:
            raise ValueError(f"Only color, surface and material can be themed: {pattern}")
        matched = [p for p in parts if fnmatchcase(p["id"],pattern)]
        if not matched:
            raise ValueError(f"No parts match {pattern}")
        for p in matched:
            p.update(deepcopy(style))
    palette = {k.lstrip("#").lower():v for k,v in theme.get("palette",{}).items()}
    for p in parts+cfg.get("features",[]):
        # Character paint is projection metadata. Mascot paint is a list of layers.
        paint = p.get("paint",[])
        for layer in [p]+(paint if isinstance(paint,list) else []):
            color = layer.get("color")
            if isinstance(color,str):
                layer["color"] = palette.get(color.lstrip("#").lower(),color)
    return cfg
