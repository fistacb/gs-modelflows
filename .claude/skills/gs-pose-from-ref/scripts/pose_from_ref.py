#!/usr/bin/env python3
"""Transfer a 2D pose from a single reference image onto a rigged 3DGS character (`v1/`).

Pipeline:
  1. Extract 17 COCO keypoints from the reference image using torchvision Keypoint R-CNN (GPU)
     (or load from `--keypoints-json` for stylized/manual overrides).
  2. Lift 2D limb vectors to 3D via torso yaw estimation + anatomical foreshortening depth.
  3. Solve twist-free hierarchical Swing FK rotations with anatomical range clamping.
  4. Apply Harmonic DQS skinning (reusing `skin_weights.npz` if present, else `harmonic_dqs.py`)
     and auto-ground feet to Z = 0.0.
  5. Render a 5-panel QA comparison sheet `[Ref + Skeleton | Front | +35 | +90 | Back]` via `vork`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

# Allow importing shared modules from shared/
_HERE = Path(__file__).resolve().parent
_SHARED_DIR = next(root / "shared" for root in Path(__file__).resolve().parents[1:5]
            if (root / "shared" / "splat_ops.py").is_file())
if _SHARED_DIR.exists() and str(_SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(_SHARED_DIR))

from ply_io import read_ply, write_ply
from splat_ops import opaque_xyz, xyz_of
from harmonic_dqs import (
    build_fk_hierarchy,
    compute_fk_transforms,
    compute_harmonic_skin_weights,
    deform_dqs,
    euler_xyz,
)
from camera_framing import framing
from vork_render import render_batch_vork, resolve_vork_exe

COCO_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
COCO_IDX = {n: i for i, n in enumerate(COCO_NAMES)}
COCO_EDGES = [
    ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("nose", "left_shoulder"), ("nose", "right_shoulder"),
]


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _swing_rot(u_from: np.ndarray, u_to: np.ndarray, max_deg: float = 165.0) -> np.ndarray:
    """Shortest-arc (twist-free) 3x3 rotation matrix aligning unit vector `u_from` -> `u_to`."""
    a = _normalize(np.asarray(u_from, dtype=np.float64))
    b = _normalize(np.asarray(u_to, dtype=np.float64))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.99999:
        return np.eye(3, dtype=np.float32)
    if dot < -0.99999:
        # 180-deg fallback around orthogonal axis
        orth = np.cross(a, np.array([0.0, 1.0, 0.0]))
        if np.linalg.norm(orth) < 1e-4:
            orth = np.cross(a, np.array([1.0, 0.0, 0.0]))
        axis = _normalize(orth)
        ang = math.radians(min(180.0, max_deg))
        return Rotation.from_rotvec(axis * ang).as_matrix().astype(np.float32)
    axis = _normalize(np.cross(a, b))
    ang = min(math.acos(dot), math.radians(max_deg))
    return Rotation.from_rotvec(axis * ang).as_matrix().astype(np.float32)


def _scale_rot(R: np.ndarray, strength: float) -> np.ndarray:
    if abs(strength - 1.0) < 1e-5:
        return R.astype(np.float32)
    rv = Rotation.from_matrix(R.astype(np.float64)).as_rotvec()
    return Rotation.from_rotvec(rv * float(strength)).as_matrix().astype(np.float32)


def detect_keypoints_2d(image_path: Path, min_score: float = 0.5) -> tuple[dict[str, tuple[float, float, float]], tuple[int, int]]:
    """Run torchvision Keypoint R-CNN (GPU if available) to extract 17 COCO keypoints in pixel coords."""
    # Keep torch hub cache on D drive if available to avoid filling C:
    if "TORCH_HOME" not in os.environ and Path(r"D:\3dgs-doll-poc\models").exists():
        cache_dir = Path(r"D:\3dgs-doll-poc\models\torch_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TORCH_HOME"] = str(cache_dir)

    import torch
    import torchvision
    from torchvision.transforms import functional as TF

    im = Image.open(image_path).convert("RGB")
    w, h = im.size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Compatible with torchvision 0.13+ (weights enum or pretrained=True)
    try:
        weights = torchvision.models.detection.KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
        model = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights=weights)
    except Exception:
        model = torchvision.models.detection.keypointrcnn_resnet50_fpn(pretrained=True)
    model.eval().to(device)

    tensor = TF.to_tensor(im).to(device)
    with torch.no_grad():
        out = model([tensor])[0]

    scores = out["scores"].detach().cpu().numpy()
    boxes = out["boxes"].detach().cpu().numpy()
    kps = out["keypoints"].detach().cpu().numpy()  # (N, 17, 3) -> x, y, visibility
    kp_scores = out["keypoints_scores"].detach().cpu().numpy() if "keypoints_scores" in out else np.ones((len(scores), 17))

    if len(scores) == 0:
        raise RuntimeError(f"No person detected in {image_path}. Provide --keypoints-json to specify keypoints manually.")

    # Pick highest-scoring large foreground person
    areas = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1.0)
    rank = scores * np.sqrt(areas / float(w * h))
    best_i = int(np.argmax(rank))
    if scores[best_i] < min_score:
        print(f"[warn] Best person detection score is low ({scores[best_i]:.2f}); continuing with best candidate.", flush=True)

    result: dict[str, tuple[float, float, float]] = {}
    for ji, name in enumerate(COCO_NAMES):
        x, y, vis = kps[best_i, ji]
        # Convert raw logit-like keypoint score into 0..1 confidence
        conf = float(1.0 / (1.0 + math.exp(-float(kp_scores[best_i, ji]) * 0.35))) if vis > 0 else 0.0
        # Reject joints clipped at the image border (e.g. out-of-frame ankles in waist-up / knee-up selfies)
        if name.endswith(("_ankle", "_knee", "_wrist")):
            if y > h * 0.975 or y < h * 0.015 or x < w * 0.015 or x > w * 0.985:
                conf = 0.0
        result[name] = (float(x), float(y), conf)
    return result, (w, h)


def draw_skeleton_debug(image_path: Path, kps: dict[str, tuple[float, float, float]], out_path: Path) -> None:
    im = Image.open(image_path).convert("RGB")
    dr = ImageDraw.Draw(im)
    r = max(4, min(im.size) // 110)
    for a, b in COCO_EDGES:
        if a in kps and b in kps and kps[a][2] > 0.25 and kps[b][2] > 0.25:
            col = (80, 230, 255) if ("left_" in a or "left_" in b) else (255, 160, 80)
            if ("shoulder" in a and "shoulder" in b) or ("hip" in a and "hip" in b):
                col = (120, 255, 140)
            dr.line([(kps[a][0], kps[a][1]), (kps[b][0], kps[b][1])], fill=col, width=max(2, r // 2))
    for name, (x, y, conf) in kps.items():
        if conf > 0.25:
            col = (255, 70, 90) if "right_" in name else ((70, 170, 255) if "left_" in name else (255, 235, 80))
            dr.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(20, 20, 20))
    im.save(out_path)


def mirror_keypoints(kps: dict[str, tuple[float, float, float]], img_w: int) -> dict[str, tuple[float, float, float]]:
    swapped: dict[str, tuple[float, float, float]] = {}
    for name, (x, y, c) in kps.items():
        if name.startswith("left_"):
            dst = "right_" + name[5:]
        elif name.startswith("right_"):
            dst = "left_" + name[6:]
        else:
            dst = name
        swapped[dst] = (float(img_w) - x, y, c)
    return swapped


def lift_2d_to_3d_pose(
    kps: dict[str, tuple[float, float, float]],
    bones: dict,
    *,
    strength: float = 1.0,
    depth_scale: float = 0.65,
) -> tuple[dict[str, np.ndarray], dict]:
    """Convert 2D COCO keypoints (image coords: +X right, +Y down) into Z-up (-Y front) FK local rotations.

    Convention of character rig:
      - +Z = Up, -Y = Front (toward camera), +X = Character's Left (viewer's RIGHT when facing camera!).
      - Therefore, image +X (viewer's right) maps directly to character +X, and image -Y (up) maps to character +Z!
    """
    def pt2(name: str) -> np.ndarray:
        x, y, _ = kps[name]
        # Image (x right, y down) -> character plane (X = +x, Z = -y)
        return np.array([x, -y], dtype=np.float64)

    def conf(name: str) -> float:
        return float(kps[name][2]) if name in kps else 0.0

    sh_L, sh_R = pt2("left_shoulder"), pt2("right_shoulder")
    hip_L, hip_R = pt2("left_hip"), pt2("right_hip")
    sh_mid = 0.5 * (sh_L + sh_R)
    hip_mid = 0.5 * (hip_L + hip_R)

    torso_vec2 = sh_mid - hip_mid
    torso_len = max(float(np.linalg.norm(torso_vec2)), 1e-3)

    # Torso lean (roll in X-Z plane -> rotation around Y axis in Z-up!)
    # Positive Y rotation tilts +Z toward +X (viewer right)
    torso_roll_deg = math.degrees(math.atan2(torso_vec2[0], max(torso_vec2[1], 1e-3)))
    torso_roll_deg = float(np.clip(torso_roll_deg, -28.0, 28.0))

    # Estimate torso yaw from apparent shoulder width vs expected width (~0.62 * torso_len)
    sh_dx = sh_L[0] - sh_R[0]  # positive when facing viewer (char left is on viewer right)
    sh_width = abs(sh_dx)
    expected_sh_w = 0.62 * torso_len
    cos_yaw = float(np.clip(sh_width / max(expected_sh_w, 1e-3), 0.25, 1.0))
    yaw_mag_deg = math.degrees(math.acos(cos_yaw))
    # Use nose offset relative to shoulder center to pick left/right yaw sign
    nose_dx = (pt2("nose")[0] - sh_mid[0]) if conf("nose") > 0.3 else 0.0
    # If nose is to viewer's right (+X), character is turned slightly to their left (+Z yaw)
    yaw_sign = 1.0 if nose_dx >= 0.0 else -1.0
    torso_yaw_deg = float(np.clip(yaw_sign * yaw_mag_deg * 0.55, -35.0, 35.0))

    # Head tilt & turn relative to torso
    head_roll_deg = 0.0
    head_yaw_deg = 0.0
    head_pitch_deg = 0.0
    if conf("nose") > 0.3 and conf("left_eye") > 0.3 and conf("right_eye") > 0.3:
        eye_vec = pt2("left_eye") - pt2("right_eye")
        abs_head_roll = math.degrees(math.atan2(eye_vec[1], max(abs(eye_vec[0]), 1e-3)))
        # Subtract torso roll so neck/head don't double-tilt on top of an already tilted torso
        head_roll_deg = float(np.clip((abs_head_roll + torso_roll_deg) * 0.75, -22.0, 22.0))
        eye_mid = 0.5 * (pt2("left_eye") + pt2("right_eye"))
        nose_rel = pt2("nose") - eye_mid
        head_yaw_deg = float(np.clip((nose_rel[0] / max(torso_len * 0.18, 1e-3)) * 22.0, -30.0, 30.0))
        # Vertical nose/eye offset gives mild pitch
        head_pitch_deg = float(np.clip((-nose_rel[1] / max(torso_len * 0.15, 1e-3) - 0.55) * 18.0, -18.0, 18.0))

    # Build world-space target 3D unit vectors for each limb segment using foreshortening depth lift
    def lift_limb_3d(p_start: np.ndarray, p_end: np.ndarray, exp_ratio: float, forward_sign: float = -1.0) -> np.ndarray:
        v2 = p_end - p_start
        l2 = float(np.linalg.norm(v2))
        l_exp = max(exp_ratio * torso_len, 1e-3)
        # Foreshortening depth along -Y (forward toward camera)
        if l2 < l_exp * 0.96:
            dy_mag = math.sqrt(max(l_exp * l_exp - l2 * l2, 0.0)) * float(depth_scale)
        else:
            dy_mag = 0.0
        v3 = np.array([v2[0], forward_sign * dy_mag, v2[1]], dtype=np.float64)
        return _normalize(v3)

    # Hierarchical FK solver: compute world rotation of parent, then solve twist-free local swing for child!
    order = build_fk_hierarchy(bones)
    local_rots: dict[str, np.ndarray] = {}

    # 1. Spine / Torso / Neck / Head
    # Keep root vertical (roll=0) when legs are cropped/standing so the whole character doesn't tip sideways off the ground;
    # apply torso lean primarily in spine_lower + chest!
    legs_grounded = (conf("left_ankle") < 0.25 and conf("right_ankle") < 0.25)
    root_roll = 0.0 if legs_grounded else torso_roll_deg * 0.15
    local_rots["root"] = _scale_rot(euler_xyz(0.0, root_roll, torso_yaw_deg * 0.45), strength)
    local_rots["spine_lower"] = _scale_rot(euler_xyz(0.0, torso_roll_deg * 0.45, torso_yaw_deg * 0.25), strength)
    local_rots["chest"] = _scale_rot(euler_xyz(0.0, torso_roll_deg * 0.45, torso_yaw_deg * 0.30), strength)
    local_rots["neck"] = _scale_rot(euler_xyz(head_pitch_deg * 0.4, -head_roll_deg * 0.4, head_yaw_deg * 0.4), strength)
    local_rots["head"] = _scale_rot(euler_xyz(head_pitch_deg * 0.6, -head_roll_deg * 0.6, head_yaw_deg * 0.6), strength)

    # Helper to solve a bone's local rotation so its world segment matches `target_dir_world`
    def solve_bone_to_world_dir(bname: str, target_dir_world: np.ndarray, max_deg: float = 135.0, blend: float = 1.0):
        if bname not in bones:
            return
        fk = compute_fk_transforms(bones, order, local_rots)
        parent = bones[bname].get("parent")
        R_parent = fk[parent][0].astype(np.float64) if (parent and parent in fk) else np.eye(3, dtype=np.float64)
        h_rest = np.asarray(bones[bname]["head"], dtype=np.float64)
        t_rest = np.asarray(bones[bname]["tail"], dtype=np.float64)
        u_rest = _normalize(t_rest - h_rest)
        # World direction of this bone if local_rot = I:
        u_cur_world = R_parent @ u_rest
        # Required world swing: R_world_delta @ u_cur_world = target_dir_world
        R_delta_world = _swing_rot(u_cur_world, target_dir_world, max_deg=max_deg).astype(np.float64)
        # Convert world delta into bone's local frame: R_parent @ R_local = R_delta_world @ R_parent
        R_local = R_parent.T @ R_delta_world @ R_parent
        local_rots[bname] = _scale_rot(R_local, strength * blend)

    # 2. Arms (Left / Right)
    for side, kp_side in (("L", "left"), ("R", "right")):
        s_name, e_name, w_name = f"{kp_side}_shoulder", f"{kp_side}_elbow", f"{kp_side}_wrist"
        if conf(s_name) > 0.25 and conf(e_name) > 0.25:
            u_ua = lift_limb_3d(pt2(s_name), pt2(e_name), exp_ratio=0.56, forward_sign=-1.0)
            # Subtle clavicle follow (~18%) so shoulders lift/drop naturally with arms
            if f"clavicle_{side}" in bones:
                solve_bone_to_world_dir(f"clavicle_{side}", u_ua, max_deg=20.0, blend=0.22)
            solve_bone_to_world_dir(f"upper_arm_{side}", u_ua, max_deg=140.0, blend=1.0)
        if conf(e_name) > 0.25 and conf(w_name) > 0.25:
            u_fa = lift_limb_3d(pt2(e_name), pt2(w_name), exp_ratio=0.52, forward_sign=-1.0)
            solve_bone_to_world_dir(f"forearm_{side}", u_fa, max_deg=135.0, blend=1.0)

    # 3. Legs (Left / Right)
    for side, kp_side in (("L", "left"), ("R", "right")):
        h_name, k_name, a_name = f"{kp_side}_hip", f"{kp_side}_knee", f"{kp_side}_ankle"
        has_ankle = conf(a_name) > 0.25
        if conf(h_name) > 0.25 and conf(k_name) > 0.25:
            # Thigh foreshortening bends knee forward (-Y); if ankle is cropped out-of-frame, keep stance grounded & subtle
            u_th = lift_limb_3d(pt2(h_name), pt2(k_name), exp_ratio=0.78, forward_sign=-1.0)
            if not has_ankle:
                # Flatten depth tilt when ankle is out of frame so character doesn't lean back into mid-air
                u_th = _normalize(np.array([u_th[0] * 0.45, -0.08, min(u_th[2], -0.85)], dtype=np.float64))
            solve_bone_to_world_dir(f"thigh_{side}", u_th, max_deg=85.0 if has_ankle else 22.0, blend=0.92 if has_ankle else 0.50)
        if conf(k_name) > 0.25 and has_ankle:
            # Shin foreshortening bends shin backward (+Y) relative to knee
            u_sh = lift_limb_3d(pt2(k_name), pt2(a_name), exp_ratio=0.75, forward_sign=+1.0)
            solve_bone_to_world_dir(f"shin_{side}", u_sh, max_deg=95.0, blend=0.92)

    meta = {
        "torso_roll_deg": round(torso_roll_deg, 2),
        "torso_yaw_deg": round(torso_yaw_deg, 2),
        "head_roll_deg": round(head_roll_deg, 2),
        "head_yaw_deg": round(head_yaw_deg, 2),
        "head_pitch_deg": round(head_pitch_deg, 2),
    }
    return local_rots, meta


def apply_pose_to_v1(
    char_v1: Path,
    local_rots: dict[str, np.ndarray],
    out_ply: Path,
) -> dict:
    """Apply FK rotations to a gs-modeling `v1/` package via Harmonic DQS and ground feet to Z = 0."""
    src_ply = char_v1 / "master.ply"
    if not src_ply.exists():
        src_ply = char_v1 / "master_open.ply"
    data, _ = read_ply(src_ply)
    rig = json.loads((char_v1 / "rig_skeleton.json").read_text(encoding="utf-8"))
    bones = rig["bones"]
    order = build_fk_hierarchy(bones)

    xyz0 = xyz_of(data).astype(np.float64)
    rot0 = np.stack([data["rot_0"], data["rot_1"], data["rot_2"], data["rot_3"]], axis=1).astype(np.float64)

    # Reuse cached skin_weights.npz if vertex count matches (super fast!), else compute via color-aware harmonic_dqs
    SH_C0 = 0.28209479177387814
    srgb = np.clip(np.stack([0.5 + SH_C0 * data[f"f_dc_{i}"] for i in range(3)], axis=1), 0.0, 1.0)
    sw_path = char_v1 / "skin_weights.npz"
    if sw_path.exists():
        sw = np.load(sw_path)
        if len(sw["weights"]) == len(xyz0):
            skin_bones = sw["bone_names"].tolist()
            weights = sw["weights"]
        else:
            skin_bones, weights = compute_harmonic_skin_weights(xyz0, bones, np.ones(len(xyz0), dtype=bool), rgb=srgb)
    else:
        skin_bones, weights = compute_harmonic_skin_weights(xyz0, bones, np.ones(len(xyz0), dtype=bool), rgb=srgb)

    fk = compute_fk_transforms(bones, order, local_rots)
    xyz_p, rot_p = deform_dqs(xyz0, rot0, skin_bones, weights, fk, np.ones(len(xyz0), dtype=bool))

    # Auto-ground: align lowest 0.5% opaque splats to Z = 0.0
    out = data.copy()
    out["x"] = xyz_p[:, 0].astype(np.float32)
    out["y"] = xyz_p[:, 1].astype(np.float32)
    out["z"] = xyz_p[:, 2].astype(np.float32)
    op_xyz = opaque_xyz(out)
    z_floor = float(np.percentile(op_xyz[:, 2], 0.5))
    out["z"] = (out["z"].astype(np.float64) - z_floor).astype(np.float32)
    out["rot_0"], out["rot_1"], out["rot_2"], out["rot_3"] = (
        rot_p[:, 0].astype(np.float32),
        rot_p[:, 1].astype(np.float32),
        rot_p[:, 2].astype(np.float32),
        rot_p[:, 3].astype(np.float32),
    )

    out_ply.parent.mkdir(parents=True, exist_ok=True)
    write_ply(out_ply, out)
    return {"source_ply": str(src_ply), "output_ply": str(out_ply), "splats": int(len(out)), "z_shift": round(-z_floor, 5)}


def render_qa_sheet(ref_debug_path: Path, posed_ply: Path, ref_ply: Path, out_sheet: Path, size: int = 512) -> None:
    """Render 4 angles (0, +35, +90, 180) of the posed character via vork next to the reference skeleton image."""
    ref_data, _ = read_ply(ref_ply)
    frame = framing(ref_data)
    cam_full = frame["full"]
    tx, ty_s, tz_s = cam_full["target"]
    target_yup = [tx, -ty_s, -tz_s]
    # Use slight zoom-out (1.12x distance) so raised arms/legs stay cleanly in frame
    dist = float(cam_full["distance"]) * 1.12

    angles = [(0, "Front 0"), (35, "Oblique +35"), (90, "Side +90"), (180, "Back 180")]
    shots = [
        {"plys": [posed_ply], "is_z_up": True, "target": target_yup, "distance": dist, "yaw": a, "pitch": 0.0, "fov": 3.0}
        for a, _ in angles
    ]
    res = render_batch_vork(
        out_sheet.parent / "_vork_qa",
        shots,
        width=size,
        height=size,
        background="#22202a",
        profile="std/draft",
        channels=("color",),
    )

    # Fit reference debug image nicely into a square panel (letterboxed)
    ref_im = Image.open(ref_debug_path).convert("RGB")
    ref_panel = Image.new("RGB", (size, size), (24, 24, 32))
    scale = min(size / ref_im.width, (size - 28) / ref_im.height)
    nw, nh = max(1, int(ref_im.width * scale)), max(1, int(ref_im.height * scale))
    ref_panel.paste(ref_im.resize((nw, nh), Image.Resampling.LANCZOS), ((size - nw) // 2, 28 + (size - 28 - nh) // 2))
    dr0 = ImageDraw.Draw(ref_panel)
    dr0.rectangle([0, 0, size, 28], fill=(16, 18, 26))
    dr0.text((8, 6), "Reference Pose + 2D Skeleton", fill=(255, 240, 200))

    panels = [ref_panel]
    for r, (_, lbl) in zip(res, angles):
        im = Image.open(r["color"]).convert("RGB")
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, size, 28], fill=(16, 18, 26))
        dr.text((8, 6), f"Transferred 3DGS ({lbl})", fill=(255, 255, 255))
        panels.append(im)

    sheet = Image.new("RGB", (size * len(panels), size))
    for i, p in enumerate(panels):
        sheet.paste(p, (i * size, 0))
    sheet.save(out_sheet)


def main() -> None:
    ap = argparse.ArgumentParser(description="Transfer a 2D pose from a reference image onto a rigged 3DGS character.")
    ap.add_argument("--ref-image", type=Path, required=True, help="Reference image (photo or illustration).")
    ap.add_argument("--char-v1", type=Path, required=True, help="Rigged gs-modeling v1/ directory.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for posed.ply and QA sheet.")
    ap.add_argument("--strength", type=float, default=1.0, help="Pose rotation scale factor (default 1.0).")
    ap.add_argument("--depth-scale", type=float, default=0.65, help="Foreshortening 3D depth lift scale (0.0-1.0).")
    ap.add_argument("--mirror", action="store_true", help="Mirror the reference pose left/right.")
    ap.add_argument("--keypoints-json", type=Path, default=None, help="Optional JSON dict of normalized [0..1] 2D keypoints.")
    ap.add_argument("--overrides-json", type=Path, default=None, help="Optional JSON dict of bone_name -> [rx, ry, rz] deg overrides.")
    ap.add_argument("--no-qa", action="store_true", help="Skip vork multi-view QA sheet rendering.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    im_size = Image.open(args.ref_image).size

    if args.keypoints_json:
        raw_kp = json.loads(args.keypoints_json.read_text(encoding="utf-8"))
        kps = {
            k: (float(v[0]) * im_size[0], float(v[1]) * im_size[1], float(v[2]) if len(v) > 2 else 1.0)
            for k, v in raw_kp.items()
        }
    else:
        kps, im_size = detect_keypoints_2d(args.ref_image)

    if args.mirror:
        kps = mirror_keypoints(kps, im_size[0])

    ref_debug = args.out_dir / "ref_skeleton_debug.png"
    draw_skeleton_debug(args.ref_image, kps, ref_debug)

    rig = json.loads((args.char_v1 / "rig_skeleton.json").read_text(encoding="utf-8"))
    local_rots, pose_meta = lift_2d_to_3d_pose(kps, rig["bones"], strength=args.strength, depth_scale=args.depth_scale)

    if args.overrides_json:
        ov = json.loads(args.overrides_json.read_text(encoding="utf-8"))
        for bname, degs in ov.items():
            local_rots[bname] = euler_xyz(float(degs[0]), float(degs[1]), float(degs[2]))

    # Save reproducible euler rotations JSON
    rot_export = {
        b: [round(float(x), 2) for x in Rotation.from_matrix(R.astype(np.float64)).as_euler("xyz", degrees=True)]
        for b, R in local_rots.items()
    }
    (args.out_dir / "pose_rotations.json").write_text(
        json.dumps({"meta": pose_meta, "euler_xyz_deg": rot_export}, indent=2), encoding="utf-8"
    )

    posed_ply = args.out_dir / "posed.ply"
    apply_info = apply_pose_to_v1(args.char_v1, local_rots, posed_ply)

    qa_sheet = args.out_dir / "pose_transfer_qa.png"
    if not args.no_qa and resolve_vork_exe() is not None:
        src_ref = args.char_v1 / "master.ply"
        if not src_ref.exists():
            src_ref = args.char_v1 / "master_open.ply"
        render_qa_sheet(ref_debug, posed_ply, src_ref, qa_sheet, size=512)

    report = {
        **apply_info,
        "pose_meta": pose_meta,
        "qa_sheet": str(qa_sheet) if qa_sheet.exists() else None,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
