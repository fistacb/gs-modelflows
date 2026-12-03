"""Resolve camera-yaw keys into per-bone local Euler rotation offsets."""
import argparse
import json
import math
from pathlib import Path


def finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a finite JSON number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("Number out of range") from exc
    if not math.isfinite(value):
        raise ValueError("Expected a finite JSON number")
    return value


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def load_profile(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if (not isinstance(data, dict) or set(data) != {"version", "keys"}
            or type(data["version"]) is not int or data["version"] != 1):
        raise ValueError("Expected a version 1 profile with keys")
    if not isinstance(data["keys"], list) or len(data["keys"]) < 2:
        raise ValueError("Provide at least two yaw keys")
    rows = {}
    for row in data["keys"]:
        if not isinstance(row, dict) or set(row) != {"yaw_deg", "rot_deg"}:
            raise ValueError("Each key must contain yaw_deg and rot_deg")
        yaw = finite(row["yaw_deg"]) % 360.0
        if yaw in rows:
            raise ValueError(f"Duplicate yaw modulo 360: {yaw:g}")
        if not isinstance(row["rot_deg"], dict):
            raise ValueError("rot_deg must be an object")
        rotations = {}
        for bone, values in row["rot_deg"].items():
            if not bone.strip() or not isinstance(values, list) or len(values) != 3:
                raise ValueError("Expected bone_name: [x, y, z]")
            xyz = tuple(map(finite, values))
            if any(abs(a) > 45 for a in xyz):
                raise ValueError("This prototype allows offsets within ±45° per axis")
            rotations[bone] = xyz
        rows[yaw] = rotations
    return sorted(rows.items())


def resolve(keys, yaw):
    """Cyclic smoothstep blend. Omitted bones are exactly neutral at a key."""
    yaw = finite(yaw) % 360.0
    for angle, offsets in keys:
        if yaw == angle:
            return dict(offsets)
    i = next((i for i, (a, _) in enumerate(keys) if a > yaw), 0)
    lo, left = keys[i - 1]
    hi, right = keys[i]
    phase = ((yaw - lo) % 360) / ((hi - lo) % 360)
    blend = phase * phase * (3 - 2 * phase)
    zero = (0.0, 0.0, 0.0)
    return {
        bone: tuple(a + (b - a) * blend for a, b in
                    zip(left.get(bone, zero), right.get(bone, zero)))
        for bone in sorted(left.keys() | right.keys())
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--yaw", nargs="+", type=float, required=True)
    args = parser.parse_args()
    try:
        profile = load_profile(args.profile)
        print(json.dumps([{"yaw_deg": yaw, "rot_deg": resolve(profile, yaw)} for yaw in args.yaw],
                         ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
