"""Surface samples and outward normals in local, Z-up meters."""
import numpy as np
from scipy.spatial.transform import Rotation


def vector(values, n=3):
    a = np.asarray(values, float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"Expected {n} finite coordinates")
    return a


def _count(length, step):
    if not np.isfinite(length) or length <= 0 or length / step > 5000:
        raise ValueError("Invalid length or excessive resolution")
    return max(2, int(np.ceil(length / step)) + 1)


def _box(size, step):
    dims = vector(size)
    axes = [np.linspace(-s / 2, s / 2, _count(s, step)) for s in dims]
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        if len(axes[j]) * len(axes[k]) > 1000000:
            raise ValueError("Increase step for large faces")
        u, v = np.meshgrid(axes[j], axes[k])
        for sign in (-1, 1):
            n = sign * np.eye(3)[i]
            p = np.tile(n * dims[i] / 2, (u.size, 1))
            p[:, j], p[:, k] = u.ravel(), v.ravel()
            yield p, np.broadcast_to(n, p.shape)


def _lathe(profile, step):
    # Each segment is a frustum or a disk. Repeated z creates a flat lip.
    rows = np.asarray(profile, float)
    if (rows.ndim != 2 or rows.shape[1] != 2 or len(rows) < 2 or
            not np.isfinite(rows).all() or np.any(rows[:, 1] < 0)):
        raise ValueError("Expected a list of [z, nonnegative radius] pairs")
    for (z0, r0), (z1, r1) in zip(rows, rows[1:]):
        dz, dr = z1 - z0, r1 - r0
        length = np.hypot(dz, dr)
        for u in np.linspace(0, 1, _count(length, step)):
            r, z = r0 + dr*u, z0 + dz*u
            count = 1 if r == 0 else max(8, _count(2*np.pi*r, step))
            theta = np.arange(count) * (2*np.pi/count)
            radial = np.column_stack((np.cos(theta), np.sin(theta), np.zeros(count)))
            yield radial*r + [0, 0, z], (radial*dz - [0, 0, dr]) / length


def _cylinder(radius, height, step):
    if radius <= 0 or height <= 0:
        raise ValueError("Cylinder radius and height must be positive")
    h = height / 2
    return _lathe([[-h, 0], [-h, radius], [h, radius], [h, 0]], step)


def _surface(part, step):
    kind = part["shape"]
    if kind == "box":
        yield from _box(part["size"], step)
    elif kind == "lathe":
        yield from _lathe(part["profile"], step)
    elif kind == "cylinder":
        yield from _cylinder(part["radius"], part["height"], step)
    elif kind == "tube":
        path = [vector(v) for v in part["path"]]
        if len(path) < 2:
            raise ValueError("Tube needs at least two points")
        for a, b in zip(path, path[1:]):
            length = np.linalg.norm(b-a)
            _count(length, step)
            axis = (b-a)/length
            u = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
            u /= np.linalg.norm(u)
            basis = np.array([u, np.cross(axis, u), axis])
            for p, n in _cylinder(part["radius"], length, step):
                yield p @ basis + (a+b)/2, n @ basis
    elif kind == "ellipsoid":
        r = vector(part["radii"])
        if np.min(r) <= 0:
            raise ValueError("Invalid ellipsoid radii")
        t = np.linspace(-np.pi/2, np.pi/2, _count(np.pi*max(r), step))
        profile = np.column_stack((np.sin(t)*max(r), np.cos(t)*max(r)))
        profile[[0, -1], 1] = 0
        for p, _ in _lathe(profile, step):
            n = p/r
            yield p*(r/max(r)), n/np.linalg.norm(n, axis=1, keepdims=True)
    else:
        raise ValueError(f"Unknown primitive: {kind}")


def sample_part(part, step, budget):
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Step must be finite and positive")
    points, normals = [], []
    for p, n in _surface(part, step):
        budget -= len(p)
        if budget < 0:
            raise ValueError("Splat budget exceeded. Increase step or --max-splats.")
        points.append(p)
        normals.append(n)
    return np.vstack(points), np.vstack(normals)


def transform(p, n, part):
    rot = Rotation.from_euler("xyz", vector(part.get("rotate", [0]*3)), degrees=True)
    return rot.apply(p) + vector(part.get("at", [0]*3)), rot.apply(n)
