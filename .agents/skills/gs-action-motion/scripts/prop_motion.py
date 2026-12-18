"""One rigid prop, column vectors, active rotations. Requires numpy and scipy."""
import numpy as np
from scipy.spatial.transform import Rotation


def grip_offset(butt, collar, palm, fraction):
    """Translate every prop part in bind space. Fraction runs from collar to butt."""
    if not 0 <= fraction <= 1:
        raise ValueError("grip outside shaft")
    butt, collar, palm = np.asarray([butt, collar, palm], float)
    if np.allclose(butt, collar) or not np.isfinite([butt, collar, palm]).all():
        raise ValueError("invalid shaft or palm")
    return palm - (collar + fraction * (butt - collar))


def solve(elbows, targets, forearm, tip, wrist, initial, roll=None, plane=None):
    """Aim a forearm + bent wrist at targets. Transport roll through the stroke.

    plane is a 2x3 matrix of orthonormal camera right/up rows. Its cross
    product points toward the camera. In 3D, unreachable goals are projected
    onto the reach sphere and the residual is reported in input units.
    """
    e, goals, bends = map(lambda v: np.asarray(v, float), (elbows, targets, wrist))
    n = len(e)
    twists = np.zeros(n) if roll is None else np.asarray(roll, float)
    dims = 3 if plane is None else 2
    if not n or e.shape != (n, 3) or goals.shape != (n, dims) or twists.shape != (n,):
        raise ValueError("expected N elbows, goals and roll angles")
    if bends.shape != (n, 3, 3) or np.shape(initial) != (3, 3):
        raise ValueError("expected N wrist matrices and one initial forearm matrix")
    if not all(np.isfinite(x).all() for x in (e, goals, bends, forearm, tip, twists, initial)):
        raise ValueError("nonfinite motion")
    matrices = np.concatenate([bends, [initial]])
    if not (np.allclose(matrices @ matrices.transpose(0, 2, 1), np.eye(3), atol=1e-5)
            and np.allclose(np.linalg.det(matrices), 1)):
        raise ValueError("expected proper rotations")
    axes = np.eye(3) if plane is None else np.asarray(plane, float)
    if axes.shape != (dims, 3) or not np.allclose(axes @ axes.T, np.eye(dims)):
        raise ValueError("invalid projection")
    lines = np.asarray(forearm) + bends @ np.asarray(tip)
    reach = np.linalg.norm(lines, axis=1)
    offsets = (goals - e @ axes.T) @ axes
    if plane is not None:
        depth = np.sqrt(np.maximum(0, reach**2 - (offsets**2).sum(axis=1)))
        offsets += depth[:, None] * np.cross(*axes)
    lengths = np.linalg.norm(offsets, axis=1)
    if np.any(np.minimum(reach, lengths) < 1e-10):
        raise ValueError("undefined direction at elbow")
    base = Rotation.from_matrix(initial)
    rotations = []
    for i, (line, direction) in enumerate(zip(lines, offsets)):
        a = base.apply(line) / reach[i]
        b = direction / lengths[i]
        if a @ b < -0.99999:
            raise ValueError(f"add a turnaround key before frame {i}")
        base = Rotation.from_quat(np.r_[np.cross(a, b), 1 + a @ b]) * base
        rotations.append((Rotation.from_rotvec(b * np.deg2rad(twists[i])) * base).as_matrix())
    arms = np.asarray(rotations)
    tips = e + np.einsum("nij,nj->ni", arms, lines)
    return arms, tips, np.linalg.norm(tips @ axes.T - goals, axis=1)


def inspect_motion(arms, hands, palms, grips, fps, *, loop=False):
    """Return per-frame diagnostics, including last-to-first when looping."""
    a, h = Rotation.from_matrix(arms), Rotation.from_matrix(hands)
    if len(a) != len(h) or not len(a) or not np.isfinite(fps) or fps <= 0:
        raise ValueError("invalid frame count or fps")
    if np.shape(palms) != (len(a), 3) or np.shape(grips) != np.shape(palms):
        raise ValueError("expected measured palm and grip positions per frame")
    delta = (h[np.arange(len(a)) - 1].inv() * h).magnitude()
    if not loop:
        delta[0] = 0
    result = dict(wrist_deg=np.rad2deg((a.inv() * h).magnitude()),
                  hand_deg_s=np.rad2deg(delta) * fps,
                  slip=np.linalg.norm(np.subtract(palms, grips), axis=1))
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ValueError("nonfinite diagnostics")
    return result
