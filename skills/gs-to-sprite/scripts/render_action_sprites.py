#!/usr/bin/env python3
"""Standard multi-action animated HD-2D sprite generator for rigged gs-modeling v1/ packages.

Supports:
  - Built-in action presets: idle, walk, run, attack, shoot, rapid_fire, dodge,
    jump_shoot, skill_flower_storm, victory
  - Rigid weapon/prop attachment to any bone via --prop bone:path.ply[:height=0.68][:yaw=90][:clean_white=1]
  - Optional true-3DGS VFX (--vfx: energy arrows, swirling sakura petals)
  - Single-batch vork GPU rendering -> unified flicker-free palette, tinted 1px outline,
    master transparent spritesheet PNG, individual transparent GIFs, and live grid showcase GIF.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

_SHARED_DIR = next(root / "shared" for root in Path(__file__).resolve().parents[1:5]
            if (root / "shared" / "splat_ops.py").is_file())
if _SHARED_DIR.exists() and str(_SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(_SHARED_DIR))

from ply_io import read_ply, write_ply
import harmonic_dqs as hdqs
from vork_render import render_batch_vork

SH_C0 = 0.28209479177387814

ACTION_CATALOG = {
    "idle":               ("Idle", 130),
    "walk":               ("Walk", 100),
    "run":                ("Run", 75),
    "attack":             ("Attack", 90),
    "shoot":              ("Aim & Shoot", 105),
    "rapid_fire":         ("Rapid Fire", 85),
    "dodge":              ("Dodge", 85),
    "jump_shoot":         ("Jump Shoot", 95),
    "skill_flower_storm": ("Skill: Flower Storm", 100),
    "victory":            ("Victory", 110),
}


def parse_prop_spec(spec: str) -> dict:
    """Parse --prop 'hand_L:path/to/bow.ply:height=0.68:yaw=90:clean_white=1'."""
    parts = spec.split(":")
    # Handle Windows drive letter like C:\... or D:\...
    bone = parts[0]
    rest = parts[1:]
    if len(rest) >= 2 and len(rest[0]) == 1 and rest[0].isalpha() and (rest[1].startswith("\\") or rest[1].startswith("/")):
        ply_path = rest[0] + ":" + rest[1]
        kv_parts = rest[2:]
    else:
        ply_path = rest[0]
        kv_parts = rest[1:]
    cfg = {"bone": bone, "path": Path(ply_path), "height": 0.68, "yaw": 90.0, "grip_frac": 0.44, "clean_white": True}
    for item in kv_parts:
        if "=" in item:
            k, v = item.split("=", 1)
            if k in ("height", "yaw", "grip_frac"):
                cfg[k] = float(v)
            elif k == "clean_white":
                cfg[k] = v.lower() not in ("0", "false", "no")
    return cfg


def load_prop_local(cfg: dict) -> np.ndarray:
    b, _ = read_ply(cfg["path"])
    bxyz = np.column_stack([b["x"], b["y"], b["z"]]).astype(np.float32)
    brgb = np.clip(0.5 + SH_C0 * np.column_stack([b["f_dc_0"], b["f_dc_1"], b["f_dc_2"]]), 0, 1)
    if cfg.get("clean_white", True):
        sat = brgb.max(axis=1) - brgb.min(axis=1)
        gray_bg = (brgb.min(axis=1) > 0.68) & (sat < 0.09)
        top_bar = (bxyz[:, 2] > 0.96) & (bxyz[:, 0] < 0.03)
        if (~(gray_bg | top_bar)).sum() > 200:
            b = b[~(gray_bg | top_bar)].copy()
            bxyz = np.column_stack([b["x"], b["y"], b["z"]]).astype(np.float32)
    z0, z1 = np.percentile(bxyz[:, 2], [1, 99])
    h = max(float(z1 - z0), 0.1)
    sc = cfg["height"] / h
    grip = np.array([np.median(bxyz[:, 0]), np.median(bxyz[:, 1]), z0 + cfg["grip_frac"] * h], dtype=np.float32)
    bxyz = (bxyz - grip[None, :]) * sc
    Rz = hdqs.euler_xyz(0.0, 0.0, cfg["yaw"])
    bxyz = bxyz @ Rz.T
    b["x"], b["y"], b["z"] = bxyz[:, 0], bxyz[:, 1], bxyz[:, 2]
    log_sc = float(np.log(sc))
    b["scale_0"] += log_sc
    b["scale_1"] += log_sc
    b["scale_2"] += log_sc
    q_rz = hdqs.rotmat_to_quat_wxyz(Rz)
    bq = np.column_stack([b["rot_0"], b["rot_1"], b["rot_2"], b["rot_3"]]).astype(np.float32)
    nq = hdqs.quat_mul_wxyz(np.broadcast_to(q_rz, bq.shape), bq)
    b["rot_0"], b["rot_1"], b["rot_2"], b["rot_3"] = nq[:, 0], nq[:, 1], nq[:, 2], nq[:, 3]
    print(f"[Prop] Loaded {cfg['path'].name} -> {cfg['bone']} ({len(b)} splats, h={cfg['height']:.2f}m, yaw={cfg['yaw']:.0f}deg)")
    return b


def transform_rigid_ply(ply_arr: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    out = ply_arr.copy()
    pts = np.column_stack([out["x"], out["y"], out["z"]]).astype(np.float32)
    pts = pts @ R.T + t[None, :]
    out["x"], out["y"], out["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    qR = hdqs.rotmat_to_quat_wxyz(R)
    q0 = np.column_stack([out["rot_0"], out["rot_1"], out["rot_2"], out["rot_3"]]).astype(np.float32)
    qn = hdqs.quat_mul_wxyz(np.broadcast_to(qR, q0.shape), q0)
    out["rot_0"], out["rot_1"], out["rot_2"], out["rot_3"] = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
    return out


def _make_splats(pts, rgbs, scales, ops, dtype):
    arr = np.zeros(len(pts), dtype=dtype)
    arr["x"], arr["y"], arr["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    fdc = (np.clip(rgbs, 0.0, 1.0) - 0.5) / SH_C0
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = fdc[:, 0], fdc[:, 1], fdc[:, 2]
    op_clip = np.clip(ops, 0.01, 0.999)
    arr["opacity"] = np.log(op_clip / (1.0 - op_clip))
    ls = np.log(np.maximum(scales, 1e-4))
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = ls[:, 0], ls[:, 1], ls[:, 2]
    arr["rot_0"] = 1.0
    return arr


def recolor_vfx(rgbs: list, color: str | None) -> np.ndarray:
    """Move the pink defaults to another hue, keeping how pale each splat is."""
    rgb = np.array(rgbs, np.float32)
    if color is None:
        return rgb
    base = np.array([int(color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255
    pale = np.clip((rgb.min(1, keepdims=True) - 0.45) / 0.55, 0, 1)
    return base + (1 - base) * pale


def make_arrow_vfx(origin: np.ndarray, direction: np.ndarray, length: float, dtype, color: str | None = None) -> np.ndarray:
    dvec = direction / (np.linalg.norm(direction) + 1e-8)
    up = np.array([0, 0, 1], dtype=np.float32)
    if abs(np.dot(dvec, up)) > 0.9:
        up = np.array([1, 0, 0], dtype=np.float32)
    side = np.cross(dvec, up); side /= (np.linalg.norm(side) + 1e-8)
    up2 = np.cross(side, dvec)
    pts, rgbs, scales, ops = [], [], [], []
    for s in np.linspace(0.0, length, 24):
        pts.append(origin + dvec * s)
        rgbs.append([1.0, 0.72, 0.85] if s > length * 0.6 else [1.0, 0.45, 0.68])
        scales.append([0.008, 0.008, 0.008]); ops.append(0.96)
    tip = origin + dvec * (length + 0.04)
    for k in np.linspace(0.0, 1.0, 8):
        for sgn in (-1.0, 1.0):
            pts.append(tip - dvec * (0.07 * k) + up2 * (0.045 * k * sgn))
            rgbs.append([1.0, 0.88, 0.95]); scales.append([0.011, 0.011, 0.011]); ops.append(0.98)
            pts.append(tip - dvec * (0.07 * k) + side * (0.040 * k * sgn))
            rgbs.append([1.0, 0.55, 0.75]); scales.append([0.010, 0.010, 0.010]); ops.append(0.94)
    rng = np.random.RandomState(42)
    for _ in range(18):
        s = rng.uniform(-0.18, length * 0.8)
        off = side * rng.uniform(-0.045, 0.045) + up2 * rng.uniform(-0.045, 0.045)
        pts.append(origin + dvec * s + off)
        rgbs.append([1.0, 0.78, 0.88]); scales.append([0.009, 0.009, 0.009]); ops.append(0.75)
    return _make_splats(np.array(pts, np.float32), recolor_vfx(rgbs, color), np.array(scales, np.float32), np.array(ops, np.float32), dtype)


def make_sakura_vfx(phase: float, mode: str, center: np.ndarray, dtype, color: str | None = None) -> np.ndarray:
    pts, rgbs, scales, ops = [], [], [], []
    rng = np.random.RandomState(77)
    if mode == "storm":
        n_petals = 90
        for i in range(n_petals):
            base_ang = (i / n_petals) * 2.0 * np.pi * 3.0 + phase * 2.0 * np.pi
            r = 0.22 + 0.34 * ((i % 15) / 15.0) + 0.06 * np.sin(phase * 2.0 * np.pi + i)
            z = 0.08 + 0.88 * (((i / n_petals) + phase) % 1.0)
            p = center + np.array([r * np.cos(base_ang), r * np.sin(base_ang), z - center[2]], dtype=np.float32)
            pts.append(p); rgbs.append([1.0, 0.76, 0.86] if (i % 3 != 0) else [1.0, 0.92, 0.96])
            scales.append([0.022, 0.014, 0.010]); ops.append(0.95)
        for b in range(8):
            ang = (b / 8.0) * 2.0 * np.pi + phase * 2.0 * np.pi
            r = 0.36 + 0.12 * np.sin(b * 1.7)
            z = 0.20 + 0.62 * ((b * 0.37 + phase) % 1.0)
            bc = center + np.array([r * np.cos(ang), r * np.sin(ang), z - center[2]], dtype=np.float32)
            pts.append(bc); rgbs.append([1.0, 0.88, 0.45]); scales.append([0.016, 0.016, 0.016]); ops.append(0.98)
            for k in range(5):
                pa = k * (2.0 * np.pi / 5.0) + phase * 4.0
                off = np.array([0.032 * np.cos(pa), 0.012 * np.sin(pa), 0.032 * np.sin(pa)], dtype=np.float32)
                pts.append(bc + off); rgbs.append([1.0, 0.72, 0.84]); scales.append([0.022, 0.022, 0.022]); ops.append(0.96)
    else:
        n_p = 24 if mode == "victory" else 14
        for i in range(n_p):
            if mode == "victory":
                ang = (i / n_p) * 2.0 * np.pi + phase * 1.2
                r = 0.24 + 0.22 * rng.rand()
                z = 1.05 - (((i / n_p) + phase) % 1.0) * 0.95
                p = center + np.array([r * np.cos(ang), r * np.sin(ang), z - center[2]], dtype=np.float32)
            else:
                t_off = ((i / n_p) + phase) % 1.0
                p = center + np.array([rng.uniform(-0.18, 0.18), 0.12 + t_off * 0.48, rng.uniform(-0.30, 0.35)], dtype=np.float32)
            pts.append(p); rgbs.append([1.0, 0.76, 0.86] if i % 2 == 0 else [1.0, 0.90, 0.95])
            scales.append([0.018, 0.013, 0.010]); ops.append(0.92)
    return _make_splats(np.array(pts, np.float32), recolor_vfx(rgbs, color), np.array(scales, np.float32), np.array(ops, np.float32), dtype)


def sample_action_frame(action_key: str, fi: int, n_frames: int, facing_sign: float):
    u = fi / max(n_frames, 1)
    tau = 2.0 * np.pi * u
    s, c = math.sin(tau), math.cos(tau)
    z_lift = 0.0
    vfx = []
    prop_mode = "carry"
    prop_euler = [10.0, 0.0, -10.0]

    if action_key == "idle":
        yaw = 14.0 * facing_sign
        rots = {
            "spine_lower": [2.0 * s, 0, 0], "chest": [2.0 * s, 0, 2.0 * c], "head": [-2.0 * s, 0, 3.0 * s],
            "upper_arm_L": [3.0 * s, 54 + 2.0 * s, -12], "forearm_L": [0, 0, 22 + 3.0 * s],
            "upper_arm_R": [-2.0 * s, -56 - 2.0 * s, 10], "forearm_R": [0, 0, -20],
            "thigh_L": [-4, 0, 3], "thigh_R": [4, 0, -3],
        }
    elif action_key == "walk":
        yaw = 68.0 * facing_sign
        rots = {
            "spine_lower": [6 + 2 * abs(s), 0, -5 * s], "chest": [4, 0, 6 * s], "head": [-4, 0, -4 * s],
            "upper_arm_L": [14 * s, 50, -14], "forearm_L": [0, 0, 28],
            "upper_arm_R": [-24 * s, -52, 12], "forearm_R": [0, 0, -26 - 10 * max(0, -s)],
            "thigh_L": [-30 * s, 0, 0], "shin_L": [max(0, 34 * c) + 8, 0, 0],
            "thigh_R": [30 * s, 0, 0], "shin_R": [max(0, -34 * c) + 8, 0, 0],
        }
        z_lift = 0.025 * abs(s)
    elif action_key == "run":
        yaw = 76.0 * facing_sign
        rots = {
            "spine_lower": [20 + 4 * abs(s), 0, -8 * s], "chest": [12, 0, 10 * s], "head": [-18, 0, -6 * s],
            "upper_arm_L": [26 * s, 44, -22], "forearm_L": [0, 0, 48],
            "upper_arm_R": [-38 * s, -46, 20], "forearm_R": [0, 0, -58],
            "thigh_L": [-48 * s, 0, 0], "shin_L": [max(0, 56 * c) + 18, 0, 0],
            "thigh_R": [48 * s, 0, 0], "shin_R": [max(0, -56 * c) + 18, 0, 0],
        }
        z_lift = 0.05 * abs(s)
        prop_euler = [22.0, 0.0, -10.0]
        vfx.append(("petals", "trail"))
    elif action_key == "attack":
        yaw = 68.0 * facing_sign
        swing = math.sin(tau)
        rots = {
            "spine_lower": [10, 0, -18 * swing], "chest": [8, 0, -24 * swing], "head": [-4, 0, 18 * swing],
            "upper_arm_R": [45 * swing - 10, -24, 30 - 55 * swing], "forearm_R": [0, 0, -40],
            "upper_arm_L": [-15 * swing, 46, -15], "forearm_L": [0, 0, 30],
            "thigh_L": [-28, 0, 6], "shin_L": [22, 0, 0], "thigh_R": [24, 0, -6], "shin_R": [16, 0, 0],
        }
        prop_mode = "bone"
    elif action_key == "shoot":
        yaw = 68.0 * facing_sign
        draw = np.interp(u, [0, 0.25, 0.5, 0.625, 0.75, 1.0], [0.2, 0.8, 1.0, 0.15, 0.05, 0.15])
        recoil = 1.0 if 0.58 <= u <= 0.72 else (0.4 if 0.72 < u <= 0.85 else 0.0)
        rots = {
            "spine_lower": [5 - 5 * recoil, 0, 14 + 6 * draw], "chest": [4 - 4 * recoil, 0, 18 + 6 * draw],
            "head": [0, 0, -28 - 6 * draw],
            "upper_arm_L": [-8 * recoil, 8 - 4 * draw, -76], "forearm_L": [0, 0, 8],
            "upper_arm_R": [0, -8, 18 - 18 * draw - 18 * recoil], "forearm_R": [0, 0, -85 - 28 * draw + 35 * recoil],
            "thigh_L": [-22, 0, 6], "shin_L": [16, 0, 0], "thigh_R": [18, 0, -6], "shin_R": [12, 0, 0],
        }
        prop_mode = "aim"; prop_euler = [0.0, 0.0, 0.0]
        if 0.35 <= u < 0.58:
            vfx.append(("arrow", np.array([0.05, -0.35, 0.62]), np.array([0.0, -1.0, 0.0]), 0.38))
        elif 0.58 <= u < 0.88:
            dist_f = 0.58 + (u - 0.58) * 0.9
            vfx.append(("arrow", np.array([0.05, -dist_f, 0.62]), np.array([0.0, -1.0, 0.0]), 0.45))
    elif action_key == "rapid_fire":
        yaw = 66.0 * facing_sign
        burst = 1.0 if (fi % 2 == 1) else 0.0
        rots = {
            "spine_lower": [10 - 5 * burst, 0, 14], "chest": [8 - 4 * burst, 0, 18], "head": [-4, 0, -26],
            "upper_arm_L": [-6 * burst, 10, -76], "forearm_L": [0, 0, 12],
            "upper_arm_R": [-6, -12, 26 - 24 * burst], "forearm_R": [0, 0, -96 + 26 * burst],
            "thigh_L": [-28, 0, 8], "shin_L": [26, 0, 0], "thigh_R": [24, 0, -8], "shin_R": [18, 0, 0],
        }
        prop_mode = "aim"; prop_euler = [0.0, 0.0, 0.0]
        if 0.1 <= u <= 0.85:
            d0 = -0.45 - 0.16 * (fi % 2)
            for ang_z in (-16.0, 0.0, 16.0):
                rad = np.deg2rad(ang_z)
                vfx.append(("arrow", np.array([0.04, d0, 0.60]), np.array([0.0, -np.cos(rad), np.sin(rad)]), 0.36))
    elif action_key == "dodge":
        yaw = 76.0 * facing_sign
        dash = float(np.interp(u, [0, 0.25, 0.5, 0.75, 1.0], [0.5, 1.0, 1.0, 0.5, 0.0]))
        rots = {
            "spine_lower": [32 * dash + 4, 0, 0], "chest": [18 * dash, 0, -10 * dash], "head": [-26 * dash, 0, 0],
            "upper_arm_L": [24 * dash, 42, -20], "forearm_L": [0, 0, 48],
            "upper_arm_R": [30 * dash, -42, 20], "forearm_R": [0, 0, -50],
            "thigh_L": [-56 * dash - 6, 0, 0], "shin_L": [72 * dash + 8, 0, 0],
            "thigh_R": [36 * dash + 4, 0, 0], "shin_R": [48 * dash + 6, 0, 0],
        }
        z_lift = 0.04 * (1.0 if 0.2 <= u <= 0.6 else 0.0)
        prop_euler = [22.0, 0.0, -10.0]
        vfx.append(("petals", "trail"))
    elif action_key == "jump_shoot":
        yaw = 68.0 * facing_sign
        jump_h = max(0.0, math.sin(math.pi * u)) * 0.24
        air = 1.0 if jump_h > 0.05 else 0.0
        shoot_now = 1.0 if 0.35 <= u <= 0.72 else 0.0
        rots = {
            "spine_lower": [8 + 6 * (1 - air), 0, 14 * air], "chest": [6, 0, 18 * air], "head": [4 * shoot_now, 0, -26 * air],
            "upper_arm_L": [16 * shoot_now, 6 + 35 * (1 - air), -74 * air - 12 * (1 - air)], "forearm_L": [0, 0, 10],
            "upper_arm_R": [14 * shoot_now, -8 - 35 * (1 - air), 14], "forearm_R": [0, 0, -102 * air - 25 * (1 - air)],
            "thigh_L": [-48 * air - 16 * (1 - air), 0, 6], "shin_L": [66 * air + 20 * (1 - air), 0, 0],
            "thigh_R": [-16 * air + 10 * (1 - air), 0, -6], "shin_R": [52 * air + 16 * (1 - air), 0, 0],
        }
        z_lift = jump_h
        prop_mode = "aim"; prop_euler = [-20.0 * shoot_now, 0.0, 0.0]
        if 0.45 <= u <= 0.85:
            dv = np.array([0.0, -0.92, -0.38], dtype=np.float32)
            vfx.append(("arrow", np.array([0.05, -0.40, 0.62 + jump_h]) + dv * ((u - 0.45) * 1.4), dv, 0.42))
    elif action_key == "skill_flower_storm":
        yaw = (24.0 - 14.0 * s) * facing_sign
        raise_a = float(np.interp(u, [0, 0.25, 0.6, 1.0], [0.3, 1.0, 1.0, 0.35]))
        rots = {
            "spine_lower": [-6 * raise_a, 0, 8 * s], "chest": [-8 * raise_a, 0, 10 * s], "head": [-8 * raise_a, 0, -6 * s],
            "upper_arm_L": [0, 48 - 102 * raise_a, -18], "forearm_L": [0, 0, 26],
            "upper_arm_R": [0, -48 + 95 * raise_a, 18], "forearm_R": [0, 0, -32],
            "thigh_L": [-12, 0, 8], "shin_L": [12, 0, 0], "thigh_R": [10, 0, -8], "shin_R": [10, 0, 0],
        }
        z_lift = 0.04 * raise_a
        prop_mode = "bone"; prop_euler = [0.0, 45.0 * raise_a, 0.0]
        vfx.append(("petals", "storm"))
    else:  # victory
        yaw = 10.0 * facing_sign
        hop = max(0.0, math.sin(tau)) * 0.10 if 0.1 <= u <= 0.5 else 0.0
        cheer = float(np.interp(u, [0, 0.25, 0.75, 1.0], [0.2, 1.0, 1.0, 0.85]))
        rots = {
            "spine_lower": [-5 * cheer, 0, -5 * cheer], "chest": [-5 * cheer, 0, -6 * cheer],
            "head": [-6 * cheer, 0, 10 * cheer * math.cos(tau * 0.5)],
            "upper_arm_L": [0, 48 - 106 * cheer, -16], "forearm_L": [0, 0, 22],
            "upper_arm_R": [0, -52, 16], "forearm_R": [0, 0, -36],
            "thigh_L": [-16 * (hop > 0) - 8, 0, 6], "shin_L": [24 * (hop > 0) + 6, 0, 0],
            "thigh_R": [12 * (hop > 0) + 6, 0, -6], "shin_R": [20 * (hop > 0) + 4, 0, 0],
        }
        z_lift = hop
        prop_mode = "bone"; prop_euler = [0.0, 50.0 * cheer, 0.0]
        vfx.append(("petals", "victory"))

    return yaw, rots, z_lift, prop_mode, prop_euler, vfx


def main():
    ap = argparse.ArgumentParser(description="Render multi-action animated HD-2D sprites from a rigged v1/ 3DGS package.")
    ap.add_argument("--char-v1", required=True, help="Path to rigged gs-modeling v1/ directory")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--actions", default="idle,walk,run,shoot,dodge,victory", help=f"Comma-separated actions from: {','.join(ACTION_CATALOG.keys())}")
    ap.add_argument("--prop", action="append", default=[], help="Attach 3DGS prop: bone:ply_path[:height=0.68][:yaw=90][:clean_white=1]")
    ap.add_argument("--facing", choices=("right", "left"), default="right", help="Side-scroll facing direction (default: right)")
    ap.add_argument("--num-frames", type=int, default=8, help="Frames per action (default: 8)")
    ap.add_argument("--size", type=int, default=128, help="Square sprite size in px (default: 128)")
    ap.add_argument("--colors", type=int, default=64, help="Unified palette size (default: 64)")
    ap.add_argument("--vfx", action="store_true", help="Enable 3DGS energy arrows & sakura petals VFX")
    ap.add_argument("--vfx-color", default=None, help="Six-digit RGB for arrows and petals (default: sakura pink)")
    ap.add_argument("--no-outline", action="store_true", help="Disable 1px tinted dark outline")
    args = ap.parse_args()

    if args.vfx_color and not re.fullmatch(r"#?[0-9a-fA-F]{6}", args.vfx_color):
        ap.error("--vfx-color needs six hex digits")

    v1 = Path(args.char_v1)
    out = Path(args.out_dir)
    gif_dir = out / "gif"
    tmp = out / "_tmp"
    for p in (out, gif_dir, tmp):
        p.mkdir(parents=True, exist_ok=True)

    actions = [a.strip() for a in args.actions.split(",") if a.strip()]
    for a in actions:
        if a not in ACTION_CATALOG:
            raise ValueError(f"Unknown action '{a}'. Choose from: {', '.join(ACTION_CATALOG.keys())}")

    d_char, _ = read_ply(v1 / "master.ply")
    skel = json.loads((v1 / "rig_skeleton.json").read_text(encoding="utf-8"))
    bones = skel["bones"]
    order = hdqs.build_fk_hierarchy(bones)
    base_xyz = np.column_stack([d_char["x"], d_char["y"], d_char["z"]]).astype(np.float32)
    base_rot = np.column_stack([d_char["rot_0"], d_char["rot_1"], d_char["rot_2"], d_char["rot_3"]]).astype(np.float32)
    is_body = np.ones(len(base_xyz), dtype=bool)
    op_char = 1.0 / (1.0 + np.exp(-np.clip(d_char["opacity"], -20, 20)))
    xyz_op = base_xyz[op_char > 0.15]
    cx, cy = float(np.median(xyz_op[:, 0])), float(np.median(xyz_op[:, 1]))

    sw_path = v1 / "skin_weights.npz"
    if sw_path.exists():
        sw = np.load(sw_path, allow_pickle=True)
        bnames = [str(x) for x in sw["bone_names"]]
        W_mat = sw["weights"].astype(np.float32)
    else:
        bnames, W_mat = hdqs.compute_harmonic_skin_weights(base_xyz, bones, is_body)
        np.savez_compressed(sw_path, bone_names=np.array(bnames), weights=W_mat.astype(np.float32))

    props = []
    for pspec in args.prop:
        pcfg = parse_prop_spec(pspec)
        props.append((pcfg, load_prop_local(pcfg)))

    facing_sign = -1.0 if args.facing == "right" else +1.0
    n_frames = args.num_frames
    vork_shots, shot_meta = [], []

    for a_key in actions:
        for fi in range(n_frames):
            yaw, rots_deg, z_lift, prop_mode, prop_euler, vfx_list = sample_action_frame(a_key, fi, n_frames, facing_sign)
            local_rots = {k: hdqs.euler_xyz(v[0], v[1], v[2]) for k, v in rots_deg.items() if k in bones}
            xf = hdqs.compute_fk_transforms(bones, order, local_rots)
            nx, nq = hdqs.deform_dqs(base_xyz, base_rot, bnames, W_mat, xf, is_body)
            z_min = float(np.percentile(nx[op_char > 0.15, 2], 0.5))
            z_shift = -z_min + z_lift
            nx[:, 2] += z_shift

            arr = d_char.copy()
            arr["x"], arr["y"], arr["z"] = nx[:, 0], nx[:, 1], nx[:, 2]
            arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = nq[:, 0], nq[:, 1], nq[:, 2], nq[:, 3]
            parts = [arr]

            for pcfg, p_local in props:
                bname = pcfg["bone"]
                if bname in xf:
                    hb_R, _, hb_t = xf[bname]
                    grip_rest = 0.5 * (np.array(bones[bname]["head"], np.float32) + np.array(bones[bname]["tail"], np.float32))
                    grip_world = hb_R @ grip_rest + hb_t + np.array([0.0, 0.0, z_shift], np.float32)
                    if prop_mode in ("aim", "carry"):
                        R_p = hdqs.euler_xyz(prop_euler[0], prop_euler[1], prop_euler[2])
                    else:
                        R_p = hb_R @ hdqs.euler_xyz(prop_euler[0], prop_euler[1], prop_euler[2])
                    parts.append(transform_rigid_ply(p_local, R_p, grip_world))

            if args.vfx:
                char_center = np.array([cx, cy, 0.52 + z_lift], dtype=np.float32)
                for item in vfx_list:
                    if item[0] == "arrow":
                        _, orig, dvec, alen = item
                        parts.append(make_arrow_vfx(orig.astype(np.float32), dvec.astype(np.float32), alen, d_char.dtype, args.vfx_color))
                    elif item[0] == "petals":
                        parts.append(make_sakura_vfx(fi / n_frames, item[1], char_center, d_char.dtype, args.vfx_color))

            ply_path = tmp / f"{a_key}_f{fi:02d}.ply"
            write_ply(ply_path, np.concatenate(parts))
            vork_shots.append({
                "plys": [str(ply_path)],
                "is_z_up": True,
                "target": [cx, 0.56, -cy],
                "distance": 8.8,
                "yaw": float(yaw),
                "pitch": 12.0,
                "fov": 11.5,
            })
            shot_meta.append((a_key, fi))

    print(f"[render_action_sprites] Rendering {len(vork_shots)} frames ({len(actions)} actions x {n_frames}) via vork...")
    vork_res = render_batch_vork(tmp / "_vork_batch", vork_shots, width=512, height=512, background="transparent", profile="std/draft")
    raw_imgs = [np.array(Image.open(r["color"]).convert("RGBA")) for r in vork_res]

    x0s, y0s, x1s, y1s = [], [], [], []
    for (ak, _), im in zip(shot_meta, raw_imgs):
        if ak == "skill_flower_storm" and len(actions) > 1:
            continue
        ys, xs = np.where(im[..., 3] > 40)
        if len(xs):
            x0s.append(xs.min()); x1s.append(xs.max()); y0s.append(ys.min()); y1s.append(ys.max())
    bx0, bx1 = max(0, min(x0s) - 10), min(511, max(x1s) + 10)
    by0, by1 = max(0, min(y0s) - 10), min(511, max(y1s) + 10)
    bw, bh = bx1 - bx0 + 1, by1 - by0 + 1
    side = int(max(bw, bh) * 1.06)
    size = args.size

    sprites_raw = []
    for im in raw_imgs:
        canvas = np.zeros((side, side, 4), dtype=np.uint8)
        cx_b = (bx0 + bx1) // 2
        ox = side // 2 - (cx_b - bx0)
        oy = side - int(side * 0.04) - bh
        crop = im[by0:by1 + 1, bx0:bx1 + 1]
        dx0, dy0 = max(0, ox), max(0, oy)
        sx0, sy0 = max(0, -ox), max(0, -oy)
        cw, ch = min(bw - sx0, side - dx0), min(bh - sy0, side - dy0)
        canvas[dy0:dy0 + ch, dx0:dx0 + cw] = crop[sy0:sy0 + ch, sx0:sx0 + cw]
        arr = np.array(Image.fromarray(canvas, "RGBA").resize((size, size), Image.Resampling.LANCZOS))
        fg = arr[..., 3] >= 110
        out_sp = np.zeros_like(arr)
        out_sp[fg, :3] = arr[fg, :3]; out_sp[fg, 3] = 255
        if not args.no_outline:
            pad = np.pad(fg, 1, mode="constant", constant_values=False)
            dil = (pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]) & (~fg)
            ys_o, xs_o = np.where(dil)
            for y, x in zip(ys_o, xs_o):
                nbrs = [out_sp[y + dy, x + dx, :3].astype(np.float32) for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)) if 0 <= y + dy < size and 0 <= x + dx < size and fg[y + dy, x + dx]]
                if nbrs:
                    out_sp[y, x, :3] = np.clip(np.mean(nbrs, axis=0) * 0.30 + np.array([18.0, 10.0, 14.0]), 0, 255).astype(np.uint8)
                    out_sp[y, x, 3] = 255
        sprites_raw.append(out_sp)

    fg_pixels = np.concatenate([s[s[..., 3] > 0, :3] for s in sprites_raw], axis=0)
    lum = 0.299 * fg_pixels[:, 0] + 0.587 * fg_pixels[:, 1] + 0.114 * fg_pixels[:, 2]
    bright = fg_pixels[lum > 155]
    sample = np.concatenate([fg_pixels[::max(1, len(fg_pixels) // 48000)], bright[::max(1, len(bright) // 16000)]], axis=0) if len(bright) else fg_pixels[::max(1, len(fg_pixels) // 64000)]
    pal_img = Image.fromarray(sample.reshape(-1, 1, 3), "RGB").quantize(colors=args.colors, method=Image.Quantize.MEDIANCUT)

    quant_by_action = {ak: [] for ak in actions}
    for (ak, _), s in zip(shot_meta, sprites_raw):
        q_rgb = np.array(Image.fromarray(s[..., :3], "RGB").quantize(palette=pal_img, dither=Image.Dither.NONE).convert("RGB"))
        qs = s.copy(); m = s[..., 3] > 0; qs[m, :3] = q_rgb[m]
        quant_by_action[ak].append(qs)

    master_sheet = np.zeros((size * len(actions), size * n_frames, 4), dtype=np.uint8)
    for row_i, ak in enumerate(actions):
        label, dur_ms = ACTION_CATALOG[ak]
        frames = quant_by_action[ak]
        for fi, fr in enumerate(frames):
            master_sheet[row_i * size:(row_i + 1) * size, fi * size:(fi + 1) * size] = fr
        pil_frames = [Image.fromarray(fr, "RGBA") for fr in frames]
        pil_frames[0].save(gif_dir / f"{row_i+1:02d}_{ak}_{size}px.gif", save_all=True, append_images=pil_frames[1:], duration=dur_ms, loop=0, disposal=2)
    Image.fromarray(master_sheet, "RGBA").save(out / f"actions_spritesheet_{size}px.png")

    cols = min(3, len(actions))
    rows = math.ceil(len(actions) / cols)
    cell = max(144, size)
    showcase_frames = []
    for fi in range(n_frames):
        board = Image.new("RGB", (cell * cols, (cell + 22) * rows), (30, 30, 38))
        draw = ImageDraw.Draw(board)
        for idx, ak in enumerate(actions):
            r, c = divmod(idx, cols)
            x0, y0 = c * cell, r * (cell + 22)
            tile = Image.new("RGBA", (cell, cell), (40, 40, 50, 255))
            tile.alpha_composite(Image.fromarray(quant_by_action[ak][fi], "RGBA").resize((cell, cell), Image.Resampling.NEAREST))
            board.paste(tile.convert("RGB"), (x0, y0))
            draw.text((x0 + 8, y0 + cell + 4), f"{idx+1:02d} {ACTION_CATALOG[ak][0]}", fill=(245, 232, 238))
        showcase_frames.append(board)
    showcase_frames[0].save(out / f"all_actions_showcase_{size}px.gif", save_all=True, append_images=showcase_frames[1:], duration=105, loop=0)

    ov = Image.new("RGB", (150 + n_frames * size, len(actions) * size), (34, 34, 42))
    draw = ImageDraw.Draw(ov)
    for row_i, ak in enumerate(actions):
        y0 = row_i * size
        draw.rectangle([0, y0, ov.width, y0 + size - 1], outline=(52, 52, 64))
        draw.text((10, y0 + size // 2 - 6), f"{row_i+1:02d} {ACTION_CATALOG[ak][0]}", fill=(248, 225, 235))
        for fi in range(n_frames):
            tile = Image.new("RGBA", (size, size), (42, 42, 52, 255))
            tile.alpha_composite(Image.fromarray(quant_by_action[ak][fi], "RGBA"))
            ov.paste(tile.convert("RGB"), (150 + fi * size, y0))
    ov.save(out / "actions_overview_sheet.png")
    print(f"[render_action_sprites] Done -> {out}")


if __name__ == "__main__":
    main()
