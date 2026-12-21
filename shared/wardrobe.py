"""Resolve a wearable design without letting garments supply body geometry."""
from pathlib import Path


def select(cfg, design, outfit=None, base_only=False):
    if "wardrobe" not in cfg:
        if base_only:
            raise ValueError("--base-only requires a separate wardrobe design")
        return outfit, None
    if outfit is not None and base_only:
        raise ValueError("Choose an outfit or base only")
    spec = cfg["wardrobe"]
    if not isinstance(spec,dict) or set(spec)-{"anchors","default","outfits"}:
        raise ValueError("Expected wardrobe anchors, default and outfits")
    parts = {p["id"]:p for p in cfg["parts"]}
    if len(parts)!=len(cfg["parts"]):
        raise ValueError("Duplicate base ID")
    anchors = dict(spec.get("anchors",{}))
    required = ["chest","head","neck"]+[
        limb+side for side in ("_L","_R")
        for limb in ("upper_arm","forearm","hand","thigh","shin","foot")]
    for bone in required:
        if bone not in anchors:
            candidates = [k for k,p in parts.items() if p["bone"]==bone and p["layer"]=="body"]
            if len(candidates)!=1:
                raise ValueError(f"Missing or ambiguous base anatomy: wardrobe.anchors.{bone}")
            anchors[bone] = candidates[0]
    for bone,key in anchors.items():
        if key not in parts or parts[key]["bone"]!=bone:
            raise ValueError(f"Invalid base anchor {bone}: {key}")
    catalog = spec.get("outfits",{})
    if not isinstance(catalog,dict) or any(not isinstance(v,str) or not v for v in catalog.values()):
        raise ValueError("wardrobe.outfits maps names to JSON paths")
    default = spec.get("default")
    if default is not None and default not in catalog:
        raise ValueError("Unknown wardrobe.default")
    choice = None if base_only else (str(outfit) if outfit is not None else default)
    path = None
    if choice is not None:
        path = design.parent/catalog[choice] if choice in catalog else Path(choice)
        if not path.is_file():
            raise ValueError(f"Unknown outfit or missing file: {choice}")
    return path,dict(anchors=anchors,base=list(parts),selected=choice)


def check_rig(cfg, state):
    base = set(state["base"])
    settings = cfg.get("rig",{})
    bones = settings.get("bones",{})
    for name,props in bones.items():
        if props.get("source") is not None and props["source"] not in base:
            raise ValueError("A joint cannot depend on clothing: "+name)
    allowed = {p["bone"] for p in cfg["parts"] if p["id"] in base}
    allowed.update(["root","spine_lower","pelvis",*bones])
    for p in cfg["parts"]:
        if p["bone"] not in allowed:
            raise ValueError("Declare garment bone in base rig: "+p["bone"])
    for name,targets in settings.get("expressions",{}).items():
        if set(targets)-base:
            raise ValueError("Expression depends on clothing: "+name)
