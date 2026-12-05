"""Accessory types (装飾品の種別): pick ONE "type" per accessory instead of tuning numbers.

A type is just a bundle of defaults for rigidify_accessories.py / accessory_cage.py. Keys written in the
accessory's own config entry override the type. To add a type, add one entry to ACCESSORY_TYPES (and, if it
needs new behaviour, a new key that rigidify_accessories.py / accessory_cage.py read) -- nothing else.

Keys a type may set
  cage         True = own extra bone, swung per frame away from the limbs (accessory_cage.py);
               False = plain rigid weights (follows its base bones only)
  pivot_mode   "top"     -> pivot = centroid of the accessory's top 15 % (z)  (hung from a belt / hook)
               "contact" -> pivot = centroid of the body splats it touches     (strapped / worn)
  collide      bone-name prefixes whose capsules the cage is pushed out of
  blend_width  width of the band blended back into the body weights (0 = hard seam). Keep 0 with a cage:
               a swinging cage tears the band (bag inside stretch p99 11.7 with the band vs 1.0 without)
  max_deg, spring_rad, pen_scale, damping   cage solver knobs (see accessory_cage.py)
  attach_bone  base bone (else: mean weight of the touching body splats)
  hang         True = weights only, no extra bone: at the top the accessory takes the base weights, and
               going down it blends (smoothstep over hang_drop m) into the weights of the body splats next
               to it, so a long hanging part bends with the body it hangs against and shares its seam
  hang_drop, hang_k   height of that blend, and how many nearby body splats are averaged
  from_bones, from_min   segmentation: keep only splats whose summed weight on these bones >= from_min

Measured on deepsea_postman (numbers, not a verdict): hull penetration points rigid -> hanging cage
  bag 54613 -> 42508, lantern 29004 -> 23442; tanks on the back 10138 -> 10379 (no gain -> "strapped").
"""

LIMBS = ("thigh", "shin", "foot", "upper_arm", "forearm", "hand")
ARMS = ("upper_arm", "forearm", "hand")

ACCESSORY_TYPES = {
    "hanging": {   # bag / pouch / lantern hung from a belt or hook: swings away from legs and arms
        "description": "hung from a belt or hook; swings about its top away from the limbs",
        "cage": True, "pivot_mode": "top", "collide": LIMBS, "blend_width": 0.0,
        "max_deg": 60.0, "spring_rad": 0.35, "pen_scale": 0.01, "damping": 0.5,
    },
    "dangling": {  # tentacles / long drape / tail hanging from the head: weights only, no extra bone
        "description": "long hanging part (tentacles, drape, tail); follows its base at the top and the "
                       "body next to it further down (weights only, no bone, no per-frame solve)",
        "cage": False, "hang": True, "hang_drop": 0.15, "hang_k": 16, "blend_width": 0.0,
    },
    "strapped": {  # tank / backpack / quiver held flat against the torso by straps: does not swing
        "description": "strapped flat to the torso (back tanks, backpack); rigid with the torso, no swing",
        "cage": False, "pivot_mode": "contact", "blend_width": 0.015,
    },
}

CAGE_KNOBS = ("max_deg", "spring_rad", "pen_scale", "damping", "collide")


def resolve_accessory(acc: dict) -> dict:
    """Type defaults overlaid by the accessory's own keys. No "type" -> the entry as written (legacy)."""
    t = acc.get("type")
    if t is None:
        return dict(acc)
    if t not in ACCESSORY_TYPES:
        raise SystemExit(f"[Accessory] {acc.get('name')}: unknown type {t!r}; known: "
                         + ", ".join(f"{k} ({v['description']})" for k, v in ACCESSORY_TYPES.items()))
    out = {k: v for k, v in ACCESSORY_TYPES[t].items() if k != "description"}
    out.update(acc)
    return out
