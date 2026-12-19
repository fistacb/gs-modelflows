"""Accessory cage bones (装飾品のケージ骨): push a rigid accessory out of the legs / arms per frame.

rigidify_accessories.py with "cage": true gives each accessory its OWN extra skin bone (index n_b + k,
all splats of the accessory weight 1.0 on it) and writes <out_bin_stem>_cages.json. Per frame this
module computes that bone's transform:

  1. base transform T0 = DQS blend of the accessory's base weights (what the plain rigid accessory did:
     e.g. spine_lower 1.0, or the mean weight at the back contact);
  2. a rotation about the hanging point (pivot, moved by T0) that minimises
       sum (penetration of the accessory's sample points into limb capsules / pen_scale)^2 / 50
       + (|w| / spring_rad)^2 + damping * (|w - w_prev| / 0.1)^2,       |w| <= max_deg
     The capsules are the bones named by the cage's "collide" prefixes (default: the limb bones thigh,
     shin, foot, upper_arm, forearm, hand) with a radius measured from the rest splats; penetration
     already present at rest is subtracted. Defaults per accessory type: accessory_types.py.

The bone is one rigid transform, so the accessory never bends; it only swings away from the limb.
Quasi-static (no inertia): w starts from the previous frame's value; call reset() between segments.
Numbers only -- no visual judgement.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from harmonic_dqs import rigid_to_dq, quat_mul_wxyz, quat_conj_wxyz

LIMB_PREFIXES = ("thigh", "shin", "foot", "upper_arm", "forearm", "hand")


def load_cages(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["cages"]


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab[None]), axis=1)


def _dq_blend(world: dict, weights: dict) -> tuple[np.ndarray, np.ndarray]:
    qs = [(w, *rigid_to_dq(world[b][0], world[b][2])) for b, w in weights.items() if w > 0]
    q0 = qs[0][1]
    qr = np.zeros(4); qd = np.zeros(4)
    for w, r, d in qs:
        s = 1.0 if float(np.dot(r, q0)) >= 0 else -1.0
        qr += w * s * r; qd += w * s * d
    n = np.linalg.norm(qr)
    qr, qd = qr / n, qd / n
    qd = qd - np.dot(qr, qd) * qr
    t = 2.0 * quat_mul_wxyz(qd[None], quat_conj_wxyz(qr[None]))[0, 1:4]
    R = Rotation.from_quat([qr[1], qr[2], qr[3], qr[0]]).as_matrix()
    return R, t


class CageSolver:
    def __init__(self, cages: list[dict], bones: dict, skin_bones: list[str], xyz: np.ndarray, W: np.ndarray):
        self.cages = cages
        self.names = [c["bone"] for c in cages]
        owner = np.argmax(W[:, :len(skin_bones)], axis=1)
        prefixes = tuple({p for c in cages for p in c.get("collide", LIMB_PREFIXES)})
        self.caps = []                                    # (bone, rest head, rest tail, radius)
        for bi, b in enumerate(skin_bones):
            if not prefixes or not b.startswith(prefixes) or "tail" not in bones[b]:
                continue
            h, tl = np.asarray(bones[b]["head"], float), np.asarray(bones[b]["tail"], float)
            pts = xyz[owner == bi]
            if len(pts) < 30:
                continue
            r = float(np.percentile(_seg_dist(pts.astype(float), h, tl), 60))
            self.caps.append((b, h, tl, r))
        for c in cages:
            c["_s"] = np.asarray(c["samples"], float)
            c["_p"] = np.asarray(c["pivot"], float)
            excl = {b for b, w in c["base_weights"].items() if w > 0.1}
            col = tuple(c.get("collide", LIMB_PREFIXES))       # per type (accessory_types.py)
            c["_caps"] = [k for k, cp in enumerate(self.caps) if cp[0] not in excl and col and cp[0].startswith(col)]
            c["_rest_pen"] = np.stack([np.maximum(0.0, self.caps[k][3] - _seg_dist(c["_s"], self.caps[k][1], self.caps[k][2]))
                                       for k in c["_caps"]], 1) if c["_caps"] else np.zeros((len(c["_s"]), 0))
        self.reset()

    def reset(self):
        self.prev = [np.zeros(3) for _ in self.cages]

    def penetration(self, c: dict, pts: np.ndarray, segs: list) -> np.ndarray:
        if not segs:
            return np.zeros(len(pts))
        pen = np.stack([np.maximum(0.0, r - _seg_dist(pts, a, b)) for a, b, r in segs], 1)
        return np.maximum(pen - c["_rest_pen"], 0.0).max(1)

    def solve(self, world: dict) -> dict:
        """Add world[cage bone] = (R, pivot_world, t) for every cage; returns per-cage info."""
        info = {}
        for ci, c in enumerate(self.cages):
            R0, t0 = _dq_blend(world, c["base_weights"])
            s0 = c["_s"] @ R0.T + t0
            pw = R0 @ c["_p"] + t0
            segs = []
            for k in c["_caps"]:
                b, h, tl, r = self.caps[k]
                Rb, _, tb = world[b]
                segs.append((Rb @ h + tb, Rb @ tl + tb, r))
            ps, spring = c.get("pen_scale", 0.01), c.get("spring_rad", 0.35)
            damp, wmax = c.get("damping", 0.5), np.radians(c.get("max_deg", 60.0))
            wp = self.prev[ci]

            def cost(w):
                Rw = Rotation.from_rotvec(w).as_matrix()
                pen = self.penetration(c, (s0 - pw) @ Rw.T + pw, segs)
                nw = np.linalg.norm(w)
                return (float(((pen / ps) ** 2).sum()) / 50.0 + (nw / spring) ** 2
                        + damp * float(((w - wp) / 0.1) ** 2 @ np.ones(3)) + 1e3 * max(0.0, nw - wmax) ** 2)

            pen0 = self.penetration(c, s0, segs)
            if pen0.max() <= 0 and np.linalg.norm(wp) < 1e-4:
                w = np.zeros(3)
            else:
                w = minimize(cost, wp, method="L-BFGS-B", options={"maxiter": 60, "eps": 1e-4}).x
            self.prev[ci] = w
            Rw = Rotation.from_rotvec(w).as_matrix()
            R = Rw @ R0
            t = Rw @ (t0 - pw) + pw
            world[c["bone"]] = (R.astype(np.float32), (R @ c["_p"] + t).astype(np.float32), t.astype(np.float32))
            pen1 = self.penetration(c, (s0 - pw) @ Rw.T + pw, segs)
            info[c["name"]] = {"deg": float(np.degrees(np.linalg.norm(w))),
                               "pen_before_max": float(pen0.max()), "pen_after_max": float(pen1.max()),
                               "pen_pts_before": int((pen0 > 0.002).sum()), "pen_pts_after": int((pen1 > 0.002).sum())}
        return info
