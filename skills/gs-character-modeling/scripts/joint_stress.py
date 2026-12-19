"""Run from a trusted v1 build script with the model runtime already imported."""
from inspect import signature

import numpy as np
from scipy.spatial import cKDTree


def stress(runtime, tests, stride=16, full=True):
    """Use a reviewed joints.json tests list. Returns measurements, not a pass score."""
    r = runtime
    covered = {case["bone"] for case in tests}
    if not tests or covered - set(r.names) or (full and covered != set(r.names)):
        raise ValueError(f"check joint coverage: {covered ^ set(r.names)}")
    options = {"cloth": False} if "cloth" in signature(r.pose).parameters else {}
    if not np.array_equal(r.pose(**options), r.base):
        raise ValueError("neutral differs from master")
    rest = r.base[:, :3]
    pairs = []
    for part, span in r.rig["parts"].items():
        a, b = span["start"], span["stop"]
        if b-a < 5:
            continue
        i = np.arange(a, b, stride)
        distance, ids = cKDTree(rest[a:b]).query(rest[i], k=5)
        valid = distance[:, 4] > 1e-7
        if valid.any():
            pairs.append((part, i[valid], ids[valid, 4]+a, distance[valid, 4]))
    results = []
    for case in tests:
        name, axis, angles = (case[k] for k in ("bone", "axis", "angles"))
        if axis not in list("XYZ") or len(angles) != 5 or any(angles[::2]) or not np.isfinite(angles).all():
            raise ValueError(f"bad test: {case}")
        family = {name}
        for key, bone in r.bones.items():
            if bone["parent"] in family:
                family.add(key)
        driven = np.zeros(len(rest), bool)
        for child in family:
            driven |= r.weights[:, r.names.index(child)] > 0
        for angle in angles[1::2]:
            if not angle:
                continue
            rot = np.eye(3)["XYZ".index(axis)] * angle
            p = r.pose(rotation={name: rot}, **options)
            if not np.isfinite(p).all():
                raise ValueError(f"nonfinite pose at {name}")
            xyz = p[:, :3]
            moved = np.linalg.norm(xyz-rest, axis=1) > 1e-6
            stretch = {}
            for part, i, j, length in pairs:
                ratio = np.linalg.norm(xyz[i]-xyz[j], axis=1)/length
                stretch[part] = float(np.quantile(ratio, .99))
            results.append(dict(bone=name, axis=axis, degrees=angle, moved=int(moved.sum()),
                                outside=int((moved & ~driven).sum()), p99_by_part=stretch))
    return results
