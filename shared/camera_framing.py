"""Opaque-point framing shared by the pose exporters."""
import math
import numpy as np
if __package__:
    from .splat_ops import opaque_xyz
else:
    from splat_ops import opaque_xyz

FOV = 3.0


def framing(data, bust_center: float = 0.805, bust_span: float = 0.63) -> dict:
    """Camera targets from the opaque points (Z-up, height ~1, faces -Y)."""
    xyz = opaque_xyz(data)
    lo, hi = xyz.min(0), xyz.max(0)
    h = float(hi[2] - lo[2])
    cx = float(np.median(xyz[:, 0]))
    extent = max(h, float(hi[0] - lo[0]))
    full_dist = extent * 1.04 / (2 * math.tan(math.radians(FOV / 2)))
    bz = float(lo[2] + bust_center * h)
    face = xyz[(np.abs(xyz[:, 0] - cx) < 0.035 * h) & (np.abs(xyz[:, 2] - (bz - 0.015 * h)) < 0.035 * h)]
    by = float(np.quantile(face[:, 1], 0.30)) if len(face) > 50 else float(np.median(xyz[:, 1]))
    bust_dist = bust_span * h / (2 * math.tan(math.radians(FOV / 2)))
    return {
        "height": h,
        "full": {"target": [cx, -float((lo[2] + hi[2]) / 2), float(np.median(xyz[:, 1]))], "distance": full_dist},
        "bust": {"target": [cx, -bz, by], "distance": bust_dist},
    }
