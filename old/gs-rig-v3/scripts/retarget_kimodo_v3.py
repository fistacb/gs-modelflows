"""Lightweight, Blender-free Kimodo (SOMA BVH) -> gs-rig-v3 retargeter.

Reads a Kimodo 30fps BVH (Y-up, +Z-forward, +X-left, T-pose rest) and converts
every frame into gs-rig-v3 local Euler XYZ rotation dicts (`rots`) + scaled root
translations in v1 Z-up meters, with chibi-safe head calibration and leg scaling.
"""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


# Target gs-rig-v3 bone -> Kimodo SOMA BVH joint
BONE_MAP = [
    ("pelvis", "Hips"),
    ("chest", "Chest"),
    ("neck", "Neck1"),
    ("head", "Head"),
    ("shoulder_L", "LeftArm"),
    ("elbow_L", "LeftForeArm"),
    ("shoulder_R", "RightArm"),
    ("elbow_R", "RightForeArm"),
    ("hip_L", "LeftLeg"),
    ("knee_L", "LeftShin"),
    ("hip_R", "RightLeg"),
    ("knee_R", "RightShin"),
]

# Front-pixel space (+X left, +Y down, +Z forward) from BVH (+X left, +Y up, +Z forward)
M_BVH2PX = np.diag([1.0, -1.0, 1.0])


def parse_bvh(path: Path) -> dict:
    """Parse a BVH file into joint hierarchy, rest offsets, channel layout, fps, and frame array."""
    lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    joints = []
    parents = []
    offsets = []
    channels = []
    stack = []
    i = 0
    in_end = False
    while i < len(lines):
        toks = lines[i].strip().split()
        i += 1
        if not toks:
            continue
        head = toks[0]
        if head in ("ROOT", "JOINT"):
            idx = len(joints)
            joints.append(toks[1])
            parents.append(stack[-1] if stack else -1)
            offsets.append([0.0, 0.0, 0.0])
            channels.append([])
            stack.append(idx)
            in_end = False
        elif head == "End":
            in_end = True
            stack.append(-2)
        elif head == "OFFSET" and not in_end and stack and stack[-1] >= 0:
            offsets[stack[-1]] = [float(toks[1]), float(toks[2]), float(toks[3])]
        elif head == "CHANNELS" and not in_end and stack and stack[-1] >= 0:
            n_ch = int(toks[1])
            channels[stack[-1]] = toks[2:2 + n_ch]
        elif head == "}":
            popped = stack.pop()
            if popped == -2:
                in_end = False
        elif head == "MOTION":
            break

    n_frames = 0
    frame_time = 1.0 / 30.0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if line.startswith("Frames:"):
            n_frames = int(line.split(":")[1].strip())
        elif line.startswith("Frame Time:"):
            frame_time = float(line.split(":")[1].strip())
            break

    raw_frames = []
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if line:
            raw_frames.append([float(x) for x in line.split()])
    frames = np.asarray(raw_frames[:n_frames], dtype=np.float64)
    return dict(
        joints=joints,
        joint_idx={n: k for k, n in enumerate(joints)},
        parents=parents,
        offsets=np.asarray(offsets, dtype=np.float64),
        channels=channels,
        fps=1.0 / max(frame_time, 1e-6),
        frames=frames,
    )


def _rot_between(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Minimal 3x3 rotation matrix mapping unit vector v_from -> v_to."""
    a = v_from / max(np.linalg.norm(v_from), 1e-8)
    b = v_to / max(np.linalg.norm(v_to), 1e-8)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 0.999999:
        return np.eye(3)
    if c < -0.999999:
        ortho = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis)
        return Rotation.from_rotvec(np.pi * axis).as_matrix()
    axis = np.cross(a, b)
    s = np.linalg.norm(axis)
    return Rotation.from_rotvec((axis / s) * np.arctan2(s, c)).as_matrix()


def compute_bvh_global_rotations(bvh: dict, frame_indices: np.ndarray) -> tuple[dict, np.ndarray]:
    """Compute global rotation matrices R_global[joint][t] (T, 3, 3) and Hips positions (T, 3) in BVH coords."""
    joints = bvh["joints"]
    parents = bvh["parents"]
    channels = bvh["channels"]
    frames = bvh["frames"][frame_indices]
    T = len(frames)

    # Precompute channel slice for each joint
    col = 0
    ch_slices = []
    for ch in channels:
        ch_slices.append((col, ch))
        col += len(ch)

    global_R = [None] * len(joints)
    hips_pos = np.zeros((T, 3), float)
    hips_i = bvh["joint_idx"].get("Hips", 0)
    root_i = bvh["joint_idx"].get("Root", 0)

    for j, (c0, ch) in enumerate(ch_slices):
        # Parse intrinsic Euler rotation channels in exact BVH order
        axes = []
        angles = []
        pos_cols = {}
        for k, cname in enumerate(ch):
            if cname.endswith("rotation"):
                axes.append(cname[0].upper())
                angles.append(frames[:, c0 + k])
            elif cname.endswith("position"):
                pos_cols[cname[0].upper()] = frames[:, c0 + k]
        if axes:
            R_loc = Rotation.from_euler("".join(axes), np.column_stack(angles), degrees=True).as_matrix()
        else:
            R_loc = np.broadcast_to(np.eye(3), (T, 3, 3)).copy()

        p = parents[j]
        global_R[j] = R_loc if p < 0 else np.einsum("tij,tjk->tik", global_R[p], R_loc)

        if j in (root_i, hips_i) and pos_cols:
            hips_pos[:, 0] += pos_cols.get("X", 0.0)
            hips_pos[:, 1] += pos_cols.get("Y", 0.0)
            hips_pos[:, 2] += pos_cols.get("Z", 0.0)

    return {name: global_R[j] for j, name in enumerate(joints)}, hips_pos


def retarget_bvh_to_v3(
    bvh_path: Path,
    rig: dict,
    target_fps: float = 16.0,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    lock_root_xy: bool = False,
    remove_heading_yaw: bool = True,
    arm_outward_bias_deg: float = 12.0,
    head_pitch_bias_deg: float = 6.0,
    min_head_pitch_deg: float | None = 4.0,
) -> tuple[list[dict], np.ndarray]:
    """Retarget a Kimodo BVH clip into a list of gs-rig-v3 `rots` dicts and root offsets (T, 3) in v1 Z-up meters."""
    bvh = parse_bvh(bvh_path)
    src_fps = bvh["fps"]
    total_src = len(bvh["frames"])
    total_sec = (total_src - 1) / src_fps
    dur = (total_sec - start_sec) if duration_sec is None else min(duration_sec, total_sec - start_sec)
    n_out = max(1, int(round(dur * target_fps)))
    t_samples = start_sec + np.arange(n_out) / target_fps
    f_idx = np.clip(np.round(t_samples * src_fps).astype(int), 0, total_src - 1)

    src_G, hips_pos = compute_bvh_global_rotations(bvh, f_idx)
    T = len(f_idx)

    # Convert BVH global rotations into front-pixel space: R_px = M @ R_bvh @ M.T
    # Optional: cancel initial Hips Y-yaw so the motion always starts facing the character's forward (+Z_px / -Y_v1)
    R_yaw_fix = np.eye(3)
    if remove_heading_yaw and "Hips" in src_G:
        fwd0 = src_G["Hips"][0] @ np.array([0.0, 0.0, 1.0])
        yaw0 = np.arctan2(fwd0[0], fwd0[2])
        R_yaw_fix = Rotation.from_euler("y", -yaw0).as_matrix()

    G_px = {}
    for _, sname in BONE_MAP:
        if sname in src_G:
            R_aligned = np.einsum("ij,tjk->tik", R_yaw_fix, src_G[sname])
            G_px[sname] = np.einsum("ij,tjk,lk->til", M_BVH2PX, R_aligned, M_BVH2PX)

    # Compute rest-pose alignment Q for arms (BVH T-pose ±X -> gs-rig-v3 A-pose arm direction in front-pixel space)
    bones = rig["bones"]
    Q_align = {}
    for side, b_sh, b_el, s_dir in [
        ("L", "shoulder_L", "elbow_L", np.array([1.0, 0.0, 0.0])),
        ("R", "shoulder_R", "elbow_R", np.array([-1.0, 0.0, 0.0])),
    ]:
        v_tgt = np.asarray(bones[b_el]["pos"], float) - np.asarray(bones[b_sh]["pos"], float)
        Q_arm = _rot_between(v_tgt, s_dir)
        Q_align[b_sh] = Q_arm
        Q_align[b_el] = Q_arm

    # Calibrate neck & head against frame-0 lean (so chibi hat brim never dips over eyes)
    R_calib = {}
    for tname, sname in [("neck", "Neck1"), ("head", "Head")]:
        if sname in G_px:
            R_calib[tname] = G_px[sname][0].T

    # Compute target global rotations per frame
    leg_scale = float(rig.get("leg_scale", 1.0))
    tgt_G = {t: np.broadcast_to(np.eye(3), (T, 3, 3)).copy() for t, _ in BONE_MAP}
    for tname, sname in BONE_MAP:
        if sname not in G_px:
            continue
        R_s = G_px[sname]
        if tname in Q_align:
            # Target bone starts in A-pose; apply Q_arm to enter BVH T-pose, then R_s
            R_t = np.einsum("tij,jk->tik", R_s, Q_align[tname])
        elif tname in R_calib:
            R_t = np.einsum("tij,jk->tik", R_s, R_calib[tname])
        else:
            R_t = R_s.copy()
        tgt_G[tname] = R_t

    # Convert global rotations -> parent-relative local Euler XYZ degrees for gs-rig-v3
    rots_list = []
    for t in range(T):
        frame_rots = {}
        for tname, _ in BONE_MAP:
            par = bones[tname]["parent"]
            R_par = tgt_G[par][t] if (par is not None and par in tgt_G) else np.eye(3)
            R_loc = R_par.T @ tgt_G[tname][t]
            eul = Rotation.from_matrix(R_loc).as_euler("xyz", degrees=True)
            # Chibi-safe scaling & gentle outward arm clearance for big-headed proportions
            if tname in ("hip_L", "hip_R", "knee_L", "knee_R"):
                eul *= leg_scale
            elif tname == "shoulder_L":
                eul[2] -= arm_outward_bias_deg
            elif tname == "shoulder_R":
                eul[2] += arm_outward_bias_deg
            elif tname == "head":
                eul[0] += head_pitch_bias_deg
                if min_head_pitch_deg is not None:
                    eul[0] = max(eul[0], min_head_pitch_deg)
            frame_rots[tname] = [float(eul[0]), float(eul[1]), float(eul[2])]
        rots_list.append(frame_rots)

    # Convert Hips translation (cm in BVH) -> v1 Z-up meters scaled by chibi leg length (~0.26m vs ~0.95m human)
    dp_bvh = (hips_pos - hips_pos[0]) @ R_yaw_fix.T * 0.01  # meters in BVH (+X left, +Y up, +Z fwd)
    stride_scale = 0.30
    root_v1 = np.column_stack([
        dp_bvh[:, 0] * stride_scale,   # v1 +X
        -dp_bvh[:, 2] * stride_scale,  # v1 -Y is forward (+Z in BVH)
        dp_bvh[:, 1] * stride_scale,   # v1 +Z is up (+Y in BVH)
    ])
    if lock_root_xy:
        root_v1[:, :2] = 0.0
    root_v1[:, 2] = np.maximum(root_v1[:, 2], -0.02)
    return rots_list, root_v1
