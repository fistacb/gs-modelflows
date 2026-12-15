"""Orthographic DC Gaussian compositing and sparse colour derivatives (v3 conventions)."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation
from scipy.special import expit

SH = 1 / np.sqrt(4 * np.pi)
DC = tuple(f"f_dc_{i}" for i in range(3))


def unpack(v, qa):
    def cols(names):
        a = np.column_stack([v[k] for k in names]).astype(float)
        if not np.isfinite(a).all():
            raise ValueError("nonfinite Gaussian attributes")
        return a

    b = np.asarray(qa["basis"], float)
    scale = float(qa["pixels_per_unit"])
    origin = np.asarray(qa["origin"], float)
    if (qa["orthographic"] is not True or b.shape != (3, 3)
            or not np.allclose(b @ b.T, np.eye(3), atol=1e-5)
            or not 0 < scale < np.inf or origin.shape != (3,) or not np.isfinite(origin).all()):
        raise ValueError("invalid orthographic registration")
    xyz = cols("xyz") @ b.T * scale + origin
    rot = Rotation.from_quat(cols(["rot_1", "rot_2", "rot_3", "rot_0"]))
    axes = (b @ rot.as_matrix()) * (scale * np.exp(cols(["scale_0", "scale_1", "scale_2"])))[:, None, :]
    cov = axes @ axes.transpose(0, 2, 1)
    if not np.isfinite(cov).all():
        raise ValueError("invalid covariance")
    return xyz, cov, np.clip(.5 + SH * cols(DC), 0, 1), expit(cols(["opacity"])[:, 0])


def render(cloud, focus, zoom, size, yaw, candidates):
    """Front to back. W[pixel,i] = alpha_i * product(1-alpha_j) over nearer j.
    All occluders participate, but keep derivatives only for requested vertices.
    """
    p, cov, rgb, op = cloud
    r = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
    xyz = (p - focus) @ r.T * zoom + (size - 1) / 2
    proj = zoom * r[:2]
    s = proj @ cov @ proj.T + .3 * np.eye(2)
    half = np.ceil(3.5 * np.sqrt(s.diagonal(axis1=1, axis2=2)))
    mid = np.rint(xyz[:, :2])
    lo = np.clip(mid - half, 0, size).astype(int)
    hi = np.clip(mid + half + 1, 0, size).astype(int)
    ids = np.flatnonzero((op >= 1/255) & (hi > lo).all(axis=1))
    ids = ids[np.argsort(-xyz[ids, 2], kind="stable")]
    inv = np.linalg.inv(s[ids])
    columns = np.full(len(p), -1)
    columns[candidates] = np.arange(len(candidates))
    rows, cols, data = [], [], []
    pixels = np.arange(size * size).reshape(size, size)
    trans = np.ones((size, size))
    img = np.zeros((size, size, 3))
    axis = np.arange(size)
    for k, i in enumerate(ids):
        x0, y0 = lo[i]
        x1, y1 = hi[i]
        box = np.s_[y0:y1, x0:x1]
        x, y = axis[x0:x1] - xyz[i, 0], axis[y0:y1, None] - xyz[i, 1]
        f, g, _, h = inv[k].ravel()
        w = trans[box] * op[i] * np.exp(-.5 * (f*x*x + y*(2*g*x + h*y)))
        trans[box] -= w
        img[box] += w[:, :, None] * rgb[i]
        if columns[i] >= 0:
            m = w > 1e-7
            rows.append(pixels[box][m])
            cols.append(np.full(m.sum(), columns[i]))
            data.append(w[m])
    shape = (size**2, len(candidates))
    weights = coo_matrix(shape)
    if data:
        weights = coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape)
    return img + .93 * trans[:, :, None], 1 - trans, weights.tocsr()
