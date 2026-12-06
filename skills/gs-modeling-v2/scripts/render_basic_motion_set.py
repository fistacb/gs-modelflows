"""Basic Motion Coverage Set (基本動作確認セット) for rigged humanoid 3DGS characters.

Complements `render_standard_qa_video.py` (face / left-arm wave / walk-run-jump) with a
joint-by-joint coverage pass of everyday basic motions. Every segment is >= 2.0 s @ 12 fps
so `verify_gate.py --gate 4 --min-seg-sec 2.0` style checks still hold.

  H. HEAD     : H1 nod (pitch) | H2 shake (yaw +-45) | H3 tilt (roll)
  T. TORSO    : T1 bow / arch | T2 twist +-40 | T3 side bend
  A. ARMS     : A1 abduction down->side->overhead (both) | A2 forward flexion -> overhead
                A3 cross-body hug + reach behind | A4 elbow full flex 140
                A5 forearm twist +-80 | A6 wrist flex / extend
  L. LEGS     : L1 deep squat | L2 knee raise L/R | L3 leg side raise L/R | L4 front kick / back swing
  W. WHOLE    : W1 turn in place 360 (back view) | W2 side step | W3 pick up from floor

Requires the standard QA suite to have been rendered first: it reuses
`frames/qa_suite_<asset>_anim/{body_base.ply, body_skin.bin, rest_eyes_mouth.ply}`
(same splats, same skin weights) so no re-skinning is done here.

Outputs (numbers only; no visual quality judgement):
  exports/<asset>_basic_motion_set.mp4
  qa/basic_motion_sheet.png        (mid-frame of every segment)
  qa/basic_motion_metrics.json     (per-segment stretch / collapse / volume / floor / hand-torso / frame pop)
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from config_loader import load_config
from ply_io import read_ply
from harmonic_dqs import (
    _is_legacy_humanoid_skeleton,
    add_forearm_twist_bones,
    axis_angle,
    blender_rigid_to_spark_qp,
    build_fk_hierarchy,
    compute_fk_transforms,
    deform_dqs,
    euler_xyz,
    fk_to_spark_bones,
    smooth01,
)
from render_standard_qa_video import add_banner, get_font
from accessory_cage import CageSolver, load_cages

FPS = 12


def env(u: float) -> float:
    """0 -> 1 -> 0 smooth out-and-back envelope."""
    return math.sin(math.pi * min(max(u, 0.0), 1.0))


def align(u_from: np.ndarray, u_to: np.ndarray) -> Rotation:
    a = np.asarray(u_to, np.float64); a /= np.linalg.norm(a)
    b = np.asarray(u_from, np.float64); b /= np.linalg.norm(b)
    r, _ = Rotation.align_vectors(a[None, :], b[None, :])
    return r


def key_rot(keys: list[tuple[float, Rotation]], u: float) -> np.ndarray:
    """Piecewise slerp through (time, Rotation) keys with smoothstep easing per span."""
    u = min(max(u, 0.0), 1.0)
    for (t0, r0), (t1, r1) in zip(keys[:-1], keys[1:]):
        if u <= t1:
            s = smooth01((u - t0) / max(t1 - t0, 1e-6))
            sl = Slerp([0.0, 1.0], Rotation.concatenate([r0, r1]))
            return sl([s]).as_matrix()[0].astype(np.float32)
    return keys[-1][1].as_matrix().astype(np.float32)


def key_val(keys: list[tuple[float, float]], u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    for (t0, v0), (t1, v1) in zip(keys[:-1], keys[1:]):
        if u <= t1:
            s = smooth01((u - t0) / max(t1 - t0, 1e-6))
            return v0 + (v1 - v0) * s
    return keys[-1][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--spark-dir", required=True, help="spark_demo directory (same one used by render_standard_qa_video.py)")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--metric-points", type=int, default=40000, help="Splat subsample size for CPU metrics")
    ap.add_argument("--skin-bin", default="body_skin.bin",
                    help="Skin weight file inside frames/qa_suite_<asset>_anim/ (e.g. body_skin_refined.bin from refine_skin_weights.py)")
    ap.add_argument("--cages", default=None,
                    help="Cage json (rigidify_accessories.py, \"cage\": true). Default: <skin_bin stem>_cages.json if present")
    ap.add_argument("--tag", default="", help="Suffix for outputs (mp4 / metrics / sheet / frames dir), e.g. _refined")
    args = ap.parse_args()

    t0_all = time.perf_counter()
    cfg = load_config(args.config)
    work = Path(cfg["work_dir"])
    asset_id, version = cfg["asset_id"], cfg["version"]
    pkg = work / "packages" / asset_id / version
    spark = Path(args.spark_dir)
    exports = work / "exports"; exports.mkdir(parents=True, exist_ok=True)
    qa_dir = work / "qa"; qa_dir.mkdir(parents=True, exist_ok=True)

    src_tag = f"qa_suite_{asset_id}_anim"
    src_dir = spark / "frames" / src_tag
    for f in ("body_base.ply", args.skin_bin, "rest_eyes_mouth.ply", "anim.json"):
        if not (src_dir / f).exists():
            sys.exit(f"[BasicSet] missing {src_dir / f} -- run render_standard_qa_video.py first")

    skel = json.loads((pkg / "rig_skeleton.json").read_text(encoding="utf-8"))
    bones = add_forearm_twist_bones(skel["bones"])
    order = build_fk_hierarchy(bones)
    if _is_legacy_humanoid_skeleton(bones):
        skin_bones = [b for b in bones if b not in ("root", "eye_L", "eye_R")]
    else:
        skin_bones = [b for b, bd in bones.items() if b not in ("root", "eye_L", "eye_R") and not bd.get("non_deforming", False)]
    n_b_src = json.loads((src_dir / "anim.json").read_text(encoding="utf-8"))["numBones"]
    if len(skin_bones) != n_b_src:
        sys.exit(f"[BasicSet] skin bone count mismatch ({len(skin_bones)} vs {n_b_src}); re-run the standard suite")
    for need in ("spine_lower", "chest", "neck", "head", "upper_arm_L", "upper_arm_R", "forearm_twist_L", "thigh_L", "shin_L", "foot_L"):
        if need not in bones:
            sys.exit(f"[BasicSet] humanoid bone '{need}' not found; this set is for mode: humanoid")

    # --- Load base splats (Spark Y-up -> Blender Z-up) and unpack 4-influence weights ---
    base, _ = read_ply(src_dir / "body_base.ply")
    xyz = np.column_stack([base["x"], base["z"], -base["y"]]).astype(np.float32)
    q_s = np.column_stack([base["rot_0"], base["rot_1"], base["rot_2"], base["rot_3"]]).astype(np.float64)
    q_inv = np.array([math.cos(math.pi / 4.0), -math.sin(math.pi / 4.0), 0.0, 0.0])
    w0, x0, y0, z0 = q_inv; w1, x1, y1, z1 = q_s.T
    rot = np.column_stack([
        w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
        w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
        w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
        w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
    ]).astype(np.float32)
    rot /= np.maximum(np.linalg.norm(rot, axis=1, keepdims=True), 1e-8)
    opac = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(base["opacity"], np.float32), -20, 20)))
    packed = np.fromfile(src_dir / args.skin_bin, dtype=np.uint16).reshape(-1, 4)
    if len(packed) != len(xyz):
        sys.exit("[BasicSet] body_skin.bin / body_base.ply size mismatch")
    cage_path = Path(args.cages) if args.cages else src_dir / f"{Path(args.skin_bin).stem}_cages.json"
    cages = load_cages(cage_path) if cage_path.exists() else []
    body_bones = list(skin_bones)
    skin_bones = body_bones + [c["bone"] for c in cages]          # cage bones are appended after the body bones
    n_pts, n_b = len(xyz), len(skin_bones)
    if int((packed >> 8).max()) >= n_b:
        sys.exit(f"[BasicSet] {args.skin_bin} uses bone index {int((packed >> 8).max())} >= {n_b}; "
                 f"its cage json ({cage_path.name}) is missing -- pass --cages")
    W = np.zeros((n_pts, n_b), np.float32)
    for k in range(4):
        idx = (packed[:, k] >> 8).astype(np.int64)
        wv = (packed[:, k] & 255).astype(np.float32)
        np.add.at(W, (np.arange(n_pts), np.clip(idx, 0, n_b - 1)), np.where(idx < n_b, wv, 0.0))
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-8)
    owner = np.array(skin_bones)[np.argmax(W, axis=1)]

    cage = None
    bones_spk = bones
    if cages:
        cage = CageSolver(cages, bones, body_bones, xyz, W)
        bones_spk = dict(bones)
        for c in cages:
            bones_spk[c["bone"]] = {"head": c["pivot"]}
        print(f"[BasicSet] cage bones {[c['bone'] for c in cages]} from {cage_path.name}, "
              f"{len(cage.caps)} limb capsules", flush=True)
    op_body = opac > 0.25
    z_foot_cut = float(np.percentile(xyz[op_body, 2], 3.0))
    foot_idx = np.where(op_body & (xyz[:, 2] <= z_foot_cut))[0]
    rest_foot_z = float(np.percentile(xyz[op_body, 2], 0.2))
    z_top = float(np.percentile(xyz[op_body, 2], 99.8))
    height = max(z_top - rest_foot_z, 1e-3)

    rng = np.random.default_rng(0)
    cand = np.where(op_body)[0]
    m_idx = np.sort(rng.choice(cand, size=min(args.metric_points, len(cand)), replace=False))
    m_xyz, m_rot, m_W, m_owner = xyz[m_idx], rot[m_idx], W[m_idx], owner[m_idx]
    tree0 = cKDTree(m_xyz)
    _, nb = tree0.query(m_xyz, k=9)
    e_a = np.repeat(np.arange(len(m_idx)), 8); e_b = nb[:, 1:].reshape(-1)
    e_len0 = np.linalg.norm(m_xyz[e_a] - m_xyz[e_b], axis=1)
    keep = e_len0 > 1e-5
    e_a, e_b, e_len0 = e_a[keep], e_b[keep], e_len0[keep]

    def group_of(bn: str) -> str:
        if bn in ("spine_lower", "chest"): return "torso"
        if bn in ("neck", "head"): return "head"
        if bn.endswith("_L") and any(bn.startswith(p) for p in ("clavicle", "upper_arm", "forearm", "hand")): return "arm_L"
        if bn.endswith("_R") and any(bn.startswith(p) for p in ("clavicle", "upper_arm", "forearm", "hand")): return "arm_R"
        if bn.endswith("_L") and any(bn.startswith(p) for p in ("thigh", "shin", "foot")): return "leg_L"
        if bn.endswith("_R") and any(bn.startswith(p) for p in ("thigh", "shin", "foot")): return "leg_R"
        return "other"
    m_group = np.array([group_of(b) for b in m_owner])
    groups = [g for g in ("head", "torso", "arm_L", "arm_R", "leg_L", "leg_R") if (m_group == g).sum() >= 50]
    is_hand = np.array([b.startswith("hand_") or b.startswith("forearm_twist_") for b in m_owner])
    is_torso = m_group == "torso"

    # accessories (rigidify_accessories.py): per-accessory edges, numbers only
    acc_names = [a["name"] for a in ((cfg.get("rig") or {}).get("accessories") or [])]
    acc_lab_path = src_dir / "accessory_labels.npy"
    m_acc = np.zeros(len(m_idx), np.int64)
    if acc_names and acc_lab_path.exists():
        lab_all = np.load(acc_lab_path)
        if len(lab_all) == n_pts:
            m_acc = lab_all[m_idx].astype(np.int64)
    acc_list = [(i, nm) for i, nm in enumerate(acc_names, 1) if (m_acc == i).sum() >= 20]
    acc_in = {nm: (m_acc[e_a] == i) & (m_acc[e_b] == i) for i, nm in acc_list}
    acc_touch = {nm: (m_acc[e_a] == i) | (m_acc[e_b] == i) for i, nm in acc_list}

    def group_cov_det(p: np.ndarray, g: str) -> float:
        sel = p[m_group == g]
        c = np.cov((sel - sel.mean(axis=0)).T)
        return float(max(np.linalg.det(c), 1e-30)) ** (1.0 / 6.0)  # ~ linear size
    rest_size = {g: group_cov_det(m_xyz, g) for g in groups}

    def hand_torso_contacts(p: np.ndarray) -> int:
        if is_hand.sum() == 0 or is_torso.sum() == 0:
            return 0
        d, _ = cKDTree(p[is_torso]).query(p[is_hand], k=1)
        return int((d < 0.004).sum())
    rest_contacts = hand_torso_contacts(m_xyz)

    # --- Rest directions & joint axes ---
    def bdir(bn: str) -> np.ndarray:
        v = np.asarray(bones[bn]["tail"], np.float32) - np.asarray(bones[bn]["head"], np.float32)
        return v / max(float(np.linalg.norm(v)), 1e-8)
    u_up = {s: bdir(f"upper_arm_{s}") for s in "LR"}
    u_fore = {s: (np.asarray(bones[f"forearm_twist_{s}"]["tail"], np.float32) - np.asarray(bones[f"forearm_{s}"]["head"], np.float32)) for s in "LR"}
    u_fore = {s: v / max(float(np.linalg.norm(v)), 1e-8) for s, v in u_fore.items()}
    e_elbow = {}
    for s in "LR":
        e = -np.cross(np.array([0.0, -1.0, 0.0], np.float32), u_fore[s])
        e_elbow[s] = e / max(float(np.linalg.norm(e)), 1e-8)
    sgn = {"L": 1.0, "R": -1.0}

    def adir(s: str, x: float, y: float, z: float) -> np.ndarray:
        return np.array([sgn[s] * x, y, z], np.float32)
    ARM = {
        "rest": lambda s: u_up[s],
        "down": lambda s: adir(s, 0.26, 0.0, -0.97),
        "side": lambda s: adir(s, 1.0, 0.0, 0.0),
        "up": lambda s: adir(s, 0.22, 0.0, 0.97),
        "fwd": lambda s: adir(s, 0.12, -1.0, 0.0),
        "fwd_up": lambda s: adir(s, 0.15, -0.35, 0.92),
        "cross": lambda s: adir(s, -0.55, -0.82, -0.05),
        "back": lambda s: adir(s, 0.30, 0.62, -0.72),
        "reach_floor": lambda s: adir(s, 0.12, -0.45, -0.88),
    }

    def arm_rot(s: str, keys: list[tuple[float, str]], u: float) -> np.ndarray:
        return key_rot([(t, align(u_up[s], ARM[name](s))) for t, name in keys], u)

    def clav(s: str, elev_deg: float) -> np.ndarray:
        return euler_xyz(0, -sgn[s] * elev_deg, 0)

    def set_arm(lr: dict, s: str, R_world: np.ndarray, elev_deg: float = 0.0):
        C = clav(s, elev_deg)
        lr[f"clavicle_{s}"] = C
        lr[f"upper_arm_{s}"] = (C.T @ R_world).astype(np.float32)

    def hang_arms(lr: dict):
        for s in "LR":
            set_arm(lr, s, align(u_up[s], ARM["down"](s)).as_matrix().astype(np.float32))

    # Thighs are children of spine_lower (pivot at hip height), so a waist bend would carry the
    # whole legs. Segments give thigh rotations relative to the pelvis/root; cancel the spine_lower
    # rotation here so only the upper body bends.
    thigh_par = {s: bones.get(f"thigh_{s}", {}).get("parent") for s in "LR"}

    def legs_relative_to_pelvis(lr: dict) -> dict:
        S = lr.get("spine_lower")
        if S is None:
            return lr
        S = np.asarray(S, np.float32)
        out = dict(lr)
        for s in "LR":
            if thigh_par[s] == "spine_lower":
                T = np.asarray(lr.get(f"thigh_{s}", np.eye(3, dtype=np.float32)), np.float32)
                out[f"thigh_{s}"] = (S.T @ T).astype(np.float32)
        return out

    # --- Segment table: (code, label, n_frames, camera, pose_fn(u) -> (local_rots, root_shift)) ---
    segs = []

    def seg(code, label, nf, cam):
        def deco(fn):
            segs.append((code, label, nf, cam, fn))
            return fn
        return deco

    @seg("H1", "HEAD NOD (pitch -25..+30)", 24, "upper")
    def _(u):
        p = key_val([(0, 0), (0.3, 30), (0.7, -25), (1, 0)], u)
        return {"neck": euler_xyz(0.35 * p, 0, 0), "head": euler_xyz(0.65 * p, 0, 0)}, None

    @seg("H2", "HEAD SHAKE (yaw +-45)", 24, "upper")
    def _(u):
        y = key_val([(0, 0), (0.3, 45), (0.7, -45), (1, 0)], u)
        return {"neck": euler_xyz(0, 0, 0.35 * y), "head": euler_xyz(0, 0, 0.65 * y)}, None

    @seg("H3", "HEAD TILT (roll +-25)", 24, "upper")
    def _(u):
        r = key_val([(0, 0), (0.3, 25), (0.7, -25), (1, 0)], u)
        return {"neck": euler_xyz(0, 0.4 * r, 0), "head": euler_xyz(0, 0.6 * r, 0)}, None

    @seg("T1", "BOW 50 / BACK ARCH 15", 24, "full")
    def _(u):
        b = key_val([(0, 0), (0.4, 50), (0.75, -15), (1, 0)], u)
        lr = {"spine_lower": euler_xyz(0.7 * b, 0, 0), "chest": euler_xyz(0.3 * b, 0, 0), "head": euler_xyz(-0.25 * max(b, 0), 0, 0)}
        hang_arms(lr)
        return lr, None

    @seg("T2", "TORSO TWIST (+-40)", 24, "full")
    def _(u):
        t = key_val([(0, 0), (0.3, 40), (0.7, -40), (1, 0)], u)
        lr = {"spine_lower": euler_xyz(0, 0, 0.5 * t), "chest": euler_xyz(0, 0, 0.5 * t), "head": euler_xyz(0, 0, -0.3 * t)}
        hang_arms(lr)
        return lr, None

    @seg("T3", "SIDE BEND (+-30)", 24, "full")
    def _(u):
        t = key_val([(0, 0), (0.3, 30), (0.7, -30), (1, 0)], u)
        lr = {"spine_lower": euler_xyz(0, 0.5 * t, 0), "chest": euler_xyz(0, 0.5 * t, 0), "head": euler_xyz(0, -0.3 * t, 0)}
        hang_arms(lr)
        return lr, None

    @seg("A1", "ARMS ABDUCTION (down-side-overhead)", 30, "full")
    def _(u):
        lr = {}
        keys = [(0, "rest"), (0.2, "down"), (0.5, "side"), (0.75, "up"), (1, "rest")]
        elev = key_val([(0, 0), (0.5, 0), (0.75, 18), (1, 0)], u)
        for s in "LR":
            set_arm(lr, s, arm_rot(s, keys, u), elev)
        return lr, None

    @seg("A2", "ARMS FORWARD FLEXION -> OVERHEAD", 24, "full")
    def _(u):
        lr = {}
        keys = [(0, "rest"), (0.15, "down"), (0.45, "fwd"), (0.7, "fwd_up"), (1, "rest")]
        elev = key_val([(0, 0), (0.45, 0), (0.7, 15), (1, 0)], u)
        for s in "LR":
            set_arm(lr, s, arm_rot(s, keys, u), elev)
        return lr, None

    @seg("A3", "CROSS-BODY HUG / REACH BEHIND", 30, "full")
    def _(u):
        lr = {}
        keys = [(0, "rest"), (0.15, "down"), (0.38, "cross"), (0.55, "down"), (0.8, "back"), (1, "rest")]
        for s in "LR":
            set_arm(lr, s, arm_rot(s, keys, u))
            lr[f"forearm_{s}"] = axis_angle(e_elbow[s], 35.0 * env(min(max((u - 0.15) / 0.4, 0), 1)))
        return lr, None

    @seg("A4", "ELBOW FULL FLEX (140)", 24, "full")
    def _(u):
        lr = {}
        el = key_val([(0, 0), (0.15, 0), (0.55, 140), (0.85, 0), (1, 0)], u)
        a = key_val([(0, 0), (0.15, 1), (0.85, 1), (1, 0)], u)
        for s in "LR":
            R = key_rot([(0, align(u_up[s], u_up[s])), (1, align(u_up[s], ARM["down"](s)))], a)
            set_arm(lr, s, R)
            lr[f"forearm_{s}"] = axis_angle(e_elbow[s], el)
        return lr, None

    @seg("A5", "FOREARM TWIST (+-80)", 24, "full")
    def _(u):
        lr = {}
        a = key_val([(0, 0), (0.15, 1), (0.85, 1), (1, 0)], u)
        tw = key_val([(0, 0), (0.15, 0), (0.4, 80), (0.7, -80), (0.85, 0), (1, 0)], u)
        for s in "LR":
            R = key_rot([(0, align(u_up[s], u_up[s])), (1, align(u_up[s], ARM["fwd"](s)))], a)
            set_arm(lr, s, R)
            lr[f"forearm_twist_{s}"] = axis_angle(u_fore[s], sgn[s] * tw)
        return lr, None

    @seg("A6", "WRIST FLEX / EXTEND (+-60)", 24, "full")
    def _(u):
        lr = {}
        a = key_val([(0, 0), (0.15, 1), (0.85, 1), (1, 0)], u)
        wr = key_val([(0, 0), (0.15, 0), (0.4, 60), (0.7, -60), (0.85, 0), (1, 0)], u)
        for s in "LR":
            R = key_rot([(0, align(u_up[s], u_up[s])), (1, align(u_up[s], ARM["fwd"](s)))], a)
            set_arm(lr, s, R)
            lr[f"hand_{s}"] = axis_angle(np.cross(u_fore[s], np.array([0.0, -1.0, 0.0], np.float32)), wr)
        return lr, None

    @seg("L1", "DEEP SQUAT (hip 100 / knee 130)", 30, "full")
    def _(u):
        a = key_val([(0, 0), (0.45, 1), (0.6, 1), (1, 0)], u)
        lr = {"spine_lower": euler_xyz(35 * a, 0, 0), "chest": euler_xyz(5 * a, 0, 0), "head": euler_xyz(-25 * a, 0, 0)}
        for s in "LR":
            lr[f"thigh_{s}"] = euler_xyz(-100 * a, 0, 0)
            lr[f"shin_{s}"] = euler_xyz(130 * a, 0, 0)
            lr[f"foot_{s}"] = euler_xyz(-30 * a, 0, 0)
            set_arm(lr, s, key_rot([(0, align(u_up[s], u_up[s])), (1, align(u_up[s], ARM["fwd"](s)))], a))
        return lr, None

    @seg("L2", "KNEE RAISE L / R (hip 95 / knee 100)", 24, "full")
    def _(u):
        lr = {"spine_lower": euler_xyz(-4 * env(u * 2) - 4 * env(u * 2 - 1), 0, 0)}
        for s, ph in (("L", u * 2), ("R", u * 2 - 1)):
            a = env(ph)
            lr[f"thigh_{s}"] = euler_xyz(-95 * a, 0, 0)
            lr[f"shin_{s}"] = euler_xyz(100 * a, 0, 0)
            lr[f"foot_{s}"] = euler_xyz(15 * a, 0, 0)
        hang_arms(lr)
        return lr, None

    @seg("L3", "LEG SIDE RAISE L / R (45)", 24, "full")
    def _(u):
        aL, aR = env(u * 2), env(u * 2 - 1)
        lr = {"spine_lower": euler_xyz(0, 8 * aL - 8 * aR, 0)}
        lr["thigh_L"] = euler_xyz(0, -45 * aL, 0); lr["foot_L"] = euler_xyz(0, 20 * aL, 0)
        lr["thigh_R"] = euler_xyz(0, 45 * aR, 0); lr["foot_R"] = euler_xyz(0, -20 * aR, 0)
        hang_arms(lr)
        return lr, None

    @seg("L4", "FRONT KICK 85 / BACK SWING 30", 24, "full")
    def _(u):
        h = key_val([(0, 0), (0.4, -85), (0.75, 30), (1, 0)], u)
        k = key_val([(0, 0), (0.2, 40), (0.4, 0), (0.75, 20), (1, 0)], u)
        lr = {"thigh_L": euler_xyz(h, 0, 0), "shin_L": euler_xyz(k, 0, 0), "foot_L": euler_xyz(-0.2 * h, 0, 0),
              "spine_lower": euler_xyz(0.12 * max(-h, 0) * -1 + 0.2 * max(h, 0), 0, 0)}
        hang_arms(lr)
        return lr, None

    @seg("W1", "TURN IN PLACE 360 (back view)", 36, "full")
    def _(u):
        lr = {"root": euler_xyz(0, 0, 360.0 * smooth01(u))}
        hang_arms(lr)
        return lr, None

    @seg("W2", "SIDE STEP L / R", 24, "full")
    def _(u):
        step = 0.35 * height * 0.35
        aL, aR = env(u * 2), env(u * 2 - 1)
        dx = step * (smooth01(min(u * 2, 1.0)) - smooth01(max(u * 2 - 1, 0.0)))
        lr = {"thigh_L": euler_xyz(-10 * aL, -25 * aL, 0), "shin_L": euler_xyz(20 * aL, 0, 0),
              "thigh_R": euler_xyz(-10 * aR, 25 * aR, 0), "shin_R": euler_xyz(20 * aR, 0, 0)}
        hang_arms(lr)
        return lr, np.array([dx, 0.0, 0.0], np.float32)

    @seg("W3", "PICK UP FROM FLOOR", 30, "full")
    def _(u):
        a = key_val([(0, 0), (0.45, 1), (0.6, 1), (1, 0)], u)
        lr = {"spine_lower": euler_xyz(60 * a, 0, 0), "chest": euler_xyz(15 * a, 0, 0), "head": euler_xyz(-20 * a, 0, 0)}
        for s in "LR":
            lr[f"thigh_{s}"] = euler_xyz(-35 * a, 0, 0)
            lr[f"shin_{s}"] = euler_xyz(45 * a, 0, 0)
            lr[f"foot_{s}"] = euler_xyz(-10 * a, 0, 0)
            set_arm(lr, s, key_rot([(0, align(u_up[s], u_up[s])), (1, align(u_up[s], ARM["reach_floor"](s)))], a))
            lr[f"forearm_{s}"] = axis_angle(e_elbow[s], 15 * a)
        return lr, None

    # --- Cameras (auto-framed from body extent; generous headroom for overhead arms) ---
    cx = float(np.median(xyz[op_body, 0]))
    z_neck = float(np.asarray(bones["neck"]["head"], np.float32)[2])
    reach = height * 1.25
    cam_full = {"width": 640, "height": 640, "background": "#262a36", "target": [cx, -float(rest_foot_z + 0.55 * height), 0.0],
                "pitch": 4, "fov": 28, "distance": round(max(2.85, reach * 3.05), 3), "front": 35, "side": 90}
    cam_upper = {"width": 640, "height": 640, "background": "#262a36", "target": [cx, -float(0.5 * (z_neck + z_top)), 0.0],
                 "pitch": 3, "fov": 26, "distance": round(max(1.2, (z_top - z_neck) * 6.5), 3), "front": 25, "side": 90}
    cams = {"full": cam_full, "upper": cam_upper}

    tag = args.tag
    out_tag = f"basic_set_{asset_id}{tag}_anim"
    out_dir = spark / "frames" / out_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    h_hd_rest = np.asarray(bones["head"]["head"], np.float32)
    foot_xyz, foot_rot, foot_W = xyz[foot_idx], rot[foot_idx], W[foot_idx]
    foot_mask = np.ones(len(foot_idx), bool)
    m_mask = np.ones(len(m_idx), bool)

    frames, labels, metrics = [], [], []
    pose_R, pose_t, pose_dz, pose_seg = [], [], [], []  # per-frame bone transforms for refine_skin_weights.py
    for code, label, nf, cam, fn in segs:
        prev = None
        st = {"code": code, "label": label, "frames": nf, "seconds": round(nf / FPS, 2),
              "stretch_p99_max": 0.0, "torn_edges_gt1p8_max": 0, "collapsed_edges_lt0p4_max": 0,
              "group_size_ratio_minmax": {g: [1.0, 1.0] for g in groups},
              "group_stretch_p99_max": {g: 0.0 for g in groups},
              "floor_pts_below_5mm_max": 0, "hand_torso_contacts_max_delta": 0,
              "frame_pop_max_rel_height": 0.0, "frame_pop_p999_max_rel_height": 0.0}
        if cage is not None:
            cage.reset()
            st["cage"] = {c["name"]: {"deg_max": 0.0, "pen_pts_before_max": 0, "pen_pts_after_max": 0,
                                      "pen_depth_before_max": 0.0, "pen_depth_after_max": 0.0} for c in cages}
        if acc_list:
            st["accessory"] = {nm: {"inside_stretch_p99_max": 0.0, "inside_bad_edges_max": 0,
                                    "touching_torn_gt1p8_max": 0, "touching_collapsed_lt0p4_max": 0} for _, nm in acc_list}
        for fi in range(nf):
            u = fi / (nf - 1)
            lr, shift = fn(u)
            lr = legs_relative_to_pelvis(lr)
            w = compute_fk_transforms(bones, order, lr, root_shift=shift)
            if cage is not None:
                for nm, ci in cage.solve(w).items():
                    cs = st["cage"][nm]
                    cs["deg_max"] = max(cs["deg_max"], ci["deg"])
                    cs["pen_pts_before_max"] = max(cs["pen_pts_before_max"], ci["pen_pts_before"])
                    cs["pen_pts_after_max"] = max(cs["pen_pts_after_max"], ci["pen_pts_after"])
                    cs["pen_depth_before_max"] = max(cs["pen_depth_before_max"], ci["pen_before_max"])
                    cs["pen_depth_after_max"] = max(cs["pen_depth_after_max"], ci["pen_after_max"])
            fdef, _ = deform_dqs(foot_xyz, foot_rot, skin_bones, foot_W, w, foot_mask)
            dz = rest_foot_z - float(np.percentile(fdef[:, 2], 6.0))
            R_hd, h_hd, _ = w["head"]
            t_hd = (h_hd + np.array([0.0, 0.0, dz], np.float32)) - (R_hd @ h_hd_rest)
            png = f"{code}-{fi:04d}.png"
            frames.append({"png": png, "camera": cams[cam], "bones": fk_to_spark_bones(bones_spk, skin_bones, w, dz_offset=dz),
                           "extraPly": [f"frames/{src_tag}/rest_eyes_mouth.ply"],
                           "extraTransforms": [blender_rigid_to_spark_qp(R_hd, t_hd)]})
            labels.append((png, f"{code}. {label}  [{fi:02d}/{nf - 1}]"))
            pose_R.append(np.stack([w[b][0] for b in skin_bones])); pose_t.append(np.stack([w[b][2] for b in skin_bones]))
            pose_dz.append(dz); pose_seg.append(code)

            p, _ = deform_dqs(m_xyz, m_rot, skin_bones, m_W, w, m_mask)
            p = p.astype(np.float32); p[:, 2] += dz
            ratio = np.linalg.norm(p[e_a] - p[e_b], axis=1) / e_len0
            st["stretch_p99_max"] = max(st["stretch_p99_max"], float(np.percentile(ratio, 99)))
            st["torn_edges_gt1p8_max"] = max(st["torn_edges_gt1p8_max"], int((ratio > 1.8).sum()))
            st["collapsed_edges_lt0p4_max"] = max(st["collapsed_edges_lt0p4_max"], int((ratio < 0.4).sum()))
            eg = m_group[e_a]
            for g in groups:
                st["group_stretch_p99_max"][g] = max(st["group_stretch_p99_max"][g], float(np.percentile(ratio[eg == g], 99)))
                rs = group_cov_det(p, g) / rest_size[g]
                mm = st["group_size_ratio_minmax"][g]
                mm[0], mm[1] = min(mm[0], rs), max(mm[1], rs)
            for _, nm in acc_list:
                a, ri, rt = st["accessory"][nm], ratio[acc_in[nm]], ratio[acc_touch[nm]]
                if len(ri):
                    a["inside_stretch_p99_max"] = max(a["inside_stretch_p99_max"], float(np.percentile(ri, 99)))
                    a["inside_bad_edges_max"] = max(a["inside_bad_edges_max"], int(((ri > 1.4) | (ri < 0.6)).sum()))
                a["touching_torn_gt1p8_max"] = max(a["touching_torn_gt1p8_max"], int((rt > 1.8).sum()))
                a["touching_collapsed_lt0p4_max"] = max(a["touching_collapsed_lt0p4_max"], int((rt < 0.4).sum()))
            st["floor_pts_below_5mm_max"] = max(st["floor_pts_below_5mm_max"], int((p[:, 2] < rest_foot_z - 0.005).sum()))
            st["hand_torso_contacts_max_delta"] = max(st["hand_torso_contacts_max_delta"], hand_torso_contacts(p) - rest_contacts)
            if prev is not None:
                d = np.linalg.norm(p - prev, axis=1) / height
                st["frame_pop_max_rel_height"] = max(st["frame_pop_max_rel_height"], float(d.max()))
                st["frame_pop_p999_max_rel_height"] = max(st["frame_pop_p999_max_rel_height"], float(np.percentile(d, 99.9)))
            prev = p
        for k, v in list(st.items()):
            if isinstance(v, float):
                st[k] = round(v, 4)
        st["group_stretch_p99_max"] = {g: round(v, 3) for g, v in st["group_stretch_p99_max"].items()}
        st["group_size_ratio_minmax"] = {g: [round(a, 3), round(b, 3)] for g, (a, b) in st["group_size_ratio_minmax"].items()}
        for a in st.get("accessory", {}).values():
            a["inside_stretch_p99_max"] = round(a["inside_stretch_p99_max"], 3)
        for a in st.get("cage", {}).values():
            for kk in ("deg_max", "pen_depth_before_max", "pen_depth_after_max"):
                a[kk] = round(a[kk], 4)
        metrics.append(st)
        print(f"[BasicSet] {code} {label}: stretch_p99={st['stretch_p99_max']:.3f} torn={st['torn_edges_gt1p8_max']} "
              f"collapsed={st['collapsed_edges_lt0p4_max']} floor={st['floor_pts_below_5mm_max']} "
              f"hand-torso+={st['hand_torso_contacts_max_delta']} pop={st['frame_pop_max_rel_height']:.3f}", flush=True)

    manifest = {"basePly": f"frames/{src_tag}/body_base.ply", "skinBin": f"frames/{src_tag}/{args.skin_bin}",
                "numBones": n_b, "defaultCamera": cam_full, "frames": frames}
    (out_dir / "anim.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Symmetry: compare L vs R for mirrored segments (same motion on both sides)
    sym = {}
    for st in metrics:
        gs = st["group_stretch_p99_max"]
        for a, b in (("arm_L", "arm_R"), ("leg_L", "leg_R")):
            if a in gs and b in gs and min(gs[a], gs[b]) > 0:
                sym.setdefault(st["code"], {})[f"{a}/{b}"] = round(gs[a] / gs[b], 3)

    report = {
        "asset_id": asset_id, "fps": FPS, "num_segments": len(segs),
        "total_frames": len(frames), "total_seconds": round(len(frames) / FPS, 2),
        "metric_points": int(len(m_idx)), "metric_edges": int(len(e_a)),
        "height_m": round(height, 4), "rest_hand_torso_contacts": rest_contacts,
        "notes": "Numbers only. stretch = posed/rest kNN edge length on a splat subsample; group_size_ratio = posed/rest "
                 "covariance size (~1.0 = volume kept, >1 bulge, <1 collapse); floor = splats >5mm below rest floor after ground snap; "
                 "frame_pop = max per-splat displacement between consecutive frames / body height; "
                 "accessory (if accessory_labels.npy exists): inside = both edge ends in the accessory (rigid -> ~1.0), "
                 "touching = at least one end in it (the seam with the body).",
        "segments": metrics, "lr_stretch_ratio": sym,
    }
    report["skin_bin"] = args.skin_bin
    np.savez_compressed(qa_dir / f"basic_motion_poses{tag}.npz", R=np.asarray(pose_R, np.float32), t=np.asarray(pose_t, np.float32),
                        dz=np.asarray(pose_dz, np.float32), seg=np.asarray(pose_seg), skin_bones=np.asarray(skin_bones))
    rep_path = qa_dir / f"basic_motion_metrics{tag}.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[BasicSet] metrics -> {rep_path}", flush=True)

    render_dest = f"renders_{out_tag}"
    if not args.skip_render:
        t_r0 = time.perf_counter()
        subprocess.run(["node", "capture.mjs", "anim", render_dest, f"frames/{out_tag}/anim.json"], cwd=str(spark), check=True)
        print(f"[BasicSet] Spark rendered {len(frames)}f in {time.perf_counter() - t_r0:.1f}s", flush=True)

    rdir = spark / render_dest
    font = get_font(20)
    vid = [np.asarray(add_banner(Image.open(rdir / png), lbl, font)) for png, lbl in labels]
    mp4 = exports / f"{asset_id}_basic_motion_set{tag}.mp4"
    iio.imwrite(mp4, np.stack(vid, axis=0), fps=FPS, codec="libx264")

    cols = 6
    rows = math.ceil(len(segs) / cols)
    sheet = Image.new("RGB", (320 * cols, 320 * rows), (24, 26, 32))
    font_s = get_font(16)
    for i, (code, label, nf, _, _) in enumerate(segs):
        im = add_banner(Image.open(rdir / f"{code}-{nf // 2:04d}.png"), f"{code}. {label}", font_s).resize((320, 320))
        r, c = divmod(i, cols)
        sheet.paste(im, (c * 320, r * 320))
    sheet_path = qa_dir / f"basic_motion_sheet{tag}.png"
    sheet.save(sheet_path)
    print(f"Saved Basic Motion Set -> {mp4} ({len(frames)}f @ {FPS}fps = {len(frames) / FPS:.1f}s, {len(segs)} segments) | sheet {sheet_path} | total {time.perf_counter() - t0_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
