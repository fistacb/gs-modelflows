#!/usr/bin/env python3
"""Procedural 3D Gaussian Splatting (3DGS) spatial VFX sequence generator (`gs-vfx`).

Generates lightweight Z-up 3DGS `.ply` particle sequences (fireflies, embers, snow,
leaves, rain, mist) that composite natively inside `vork` with true 3D depth occlusion
in front of and behind characters and stages.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814

PLY_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
    ("opacity", "<f4"),
    ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
    ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
])


def inv_sigmoid(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p_c / (1.0 - p_c))


def write_3dgs_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray, alpha: np.ndarray, scales: np.ndarray, rots: np.ndarray) -> None:
    n = len(xyz)
    arr = np.empty(n, dtype=PLY_DTYPE)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    # Allow HDR brightness > 1.0 for glowing fireflies/embers!
    dc = (rgb - 0.5) / SH_C0
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = dc[:, 0], dc[:, 1], dc[:, 2]
    arr["opacity"] = inv_sigmoid(alpha)
    ls = np.log(np.maximum(scales, 1e-5))
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = ls[:, 0], ls[:, 1], ls[:, 2]
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = rots[:, 0], rots[:, 1], rots[:, 2], rots[:, 3]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(header)
        fh.write(arr.tobytes())


def euler_to_quat(rx: np.ndarray, ry: np.ndarray, rz: np.ndarray) -> np.ndarray:
    cx, sx = np.cos(rx * 0.5), np.sin(rx * 0.5)
    cy, sy = np.cos(ry * 0.5), np.sin(ry * 0.5)
    cz, sz = np.cos(rz * 0.5), np.sin(rz * 0.5)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    return np.stack([w, x, y, z], axis=1).astype(np.float32)


def generate_effect_frame(
    effect: str,
    t: float,
    dur: float,
    count: int,
    bounds: tuple[float, float, float, float, float, float],
    rng_state: dict,
    wind: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x0, x1, y0, y1, z0, z1 = bounds
    sx, sy, sz = x1 - x0, y1 - y0, z1 - z0
    p0 = rng_state["p0"]
    phase = rng_state["phase"]
    speed = rng_state["speed"]
    size_var = rng_state["size_var"]
    color_t = rng_state["color_t"]
    wx, wy, wz = wind

    # Loopable normalized time u in [0, 1)
    u = (t / max(dur, 1e-4)) % 1.0
    ang = 2.0 * math.pi * u

    if effect == "fireflies":
        # Gentle 3D Lissajous drift + pulsing golden-green bioluminescence (core + halo splats!)
        x = x0 + ((p0[:, 0] + 0.12 * np.sin(ang + phase[:, 0]) + wx * t * 0.25) % 1.0) * sx
        y = y0 + ((p0[:, 1] + 0.12 * np.cos(ang + phase[:, 1]) + wy * t * 0.25) % 1.0) * sy
        z = z0 + ((p0[:, 2] + 0.08 * np.sin(2.0 * ang + phase[:, 2])) % 1.0) * sz
        pulse = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(2.0 * ang + phase[:, 0] * 1.7)) ** 2
        xyz_core = np.stack([x, y, z], axis=1)
        # Warm yellow-green to gold core + soft larger halo
        c_core = np.stack([
            1.25 + 0.35 * color_t,
            1.15 + 0.25 * (1.0 - color_t),
            0.35 + 0.20 * color_t,
        ], axis=1) * pulse[:, None]
        c_halo = np.stack([
            0.95 + 0.15 * color_t,
            0.85 + 0.15 * (1.0 - color_t),
            0.18 + 0.10 * color_t,
        ], axis=1) * pulse[:, None]
        sc_core = np.repeat((0.0045 * size_var)[:, None], 3, axis=1)
        sc_halo = np.repeat((0.018 * size_var)[:, None], 3, axis=1)
        a_core = 0.92 * pulse
        a_halo = 0.22 * pulse
        rot = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (count * 2, 1))
        return (
            np.concatenate([xyz_core, xyz_core], axis=0).astype(np.float32),
            np.concatenate([c_core, c_halo], axis=0).astype(np.float32),
            np.concatenate([a_core, a_halo], axis=0).astype(np.float32),
            np.concatenate([sc_core, sc_halo], axis=0).astype(np.float32),
            rot,
        )

    if effect == "embers":
        # Rising swirling campfire sparks (loopable vertical wrap + core/halo)
        vz = (0.35 + 0.45 * speed)
        z_norm = (p0[:, 2] + u * np.round(vz * dur * 0.5 + 1.0)) % 1.0
        swirl = 0.06 + 0.10 * z_norm
        x = x0 + ((p0[:, 0] + swirl * np.sin(2.0 * ang + phase[:, 0]) + wx * z_norm * 0.35) % 1.0) * sx
        y = y0 + ((p0[:, 1] + swirl * np.cos(2.0 * ang + phase[:, 1]) + wy * z_norm * 0.35) % 1.0) * sy
        z = z0 + z_norm * sz
        fade = np.sin(math.pi * np.clip(z_norm, 0.0, 1.0)) ** 0.7
        flicker = 0.65 + 0.35 * np.sin(4.0 * ang + phase[:, 2])
        xyz_c = np.stack([x, y, z], axis=1)
        c_core = np.stack([1.65 * np.ones(count), 0.75 + 0.45 * color_t, 0.15 + 0.15 * color_t], axis=1) * flicker[:, None]
        c_halo = np.stack([1.15 * np.ones(count), 0.38 + 0.25 * color_t, 0.06 * np.ones(count)], axis=1) * flicker[:, None]
        sc_core = np.stack([0.0030 * size_var, 0.0030 * size_var, 0.0065 * size_var], axis=1)
        sc_halo = np.repeat((0.013 * size_var)[:, None], 3, axis=1)
        a_core = 0.90 * fade
        a_halo = 0.20 * fade
        rot = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (count * 2, 1))
        return (
            np.concatenate([xyz_c, xyz_c], axis=0).astype(np.float32),
            np.concatenate([c_core, c_halo], axis=0).astype(np.float32),
            np.concatenate([a_core, a_halo], axis=0).astype(np.float32),
            np.concatenate([sc_core, sc_halo], axis=0).astype(np.float32),
            rot,
        )

    if effect == "snow":
        z_norm = (p0[:, 2] - u * np.round(0.6 + speed)) % 1.0
        x = x0 + ((p0[:, 0] + 0.07 * np.sin(ang + phase[:, 0]) + wx * u * 0.4) % 1.0) * sx
        y = y0 + ((p0[:, 1] + 0.07 * np.cos(ang + phase[:, 1]) + wy * u * 0.4) % 1.0) * sy
        z = z0 + z_norm * sz
        xyz = np.stack([x, y, z], axis=1).astype(np.float32)
        rgb = np.stack([0.94 + 0.06 * color_t, 0.96 + 0.04 * color_t, np.ones(count)], axis=1).astype(np.float32)
        alpha = (0.72 + 0.20 * color_t).astype(np.float32)
        scales = np.repeat((0.0055 * size_var)[:, None], 3, axis=1).astype(np.float32)
        rot = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (count, 1))
        return xyz, rgb, alpha, scales, rot

    if effect == "leaves":
        z_norm = (p0[:, 2] - u * np.round(0.7 + speed)) % 1.0
        x = x0 + ((p0[:, 0] + 0.14 * np.sin(ang + phase[:, 0]) + wx * u * 0.6) % 1.0) * sx
        y = y0 + ((p0[:, 1] + 0.10 * np.cos(2.0 * ang + phase[:, 1]) + wy * u * 0.6) % 1.0) * sy
        z = z0 + z_norm * sz
        xyz = np.stack([x, y, z], axis=1).astype(np.float32)
        # Forest green to autumn amber/gold palette
        rgb = np.stack([
            0.35 + 0.55 * color_t,
            0.52 + 0.20 * (1.0 - np.abs(color_t - 0.5)),
            0.14 + 0.08 * (1.0 - color_t),
        ], axis=1).astype(np.float32)
        alpha = np.full(count, 0.92, dtype=np.float32)
        scales = np.stack([0.016 * size_var, 0.008 * size_var, 0.0018 * size_var], axis=1).astype(np.float32)
        rot = euler_to_quat(ang * 2.0 + phase[:, 0], ang + phase[:, 1], ang * 1.5 + phase[:, 2])
        return xyz, rgb, alpha, scales, rot

    if effect == "rain":
        z_norm = (p0[:, 2] - u * np.round(3.0 + 2.0 * speed)) % 1.0
        x = x0 + ((p0[:, 0] + wx * u * 0.3) % 1.0) * sx
        y = y0 + ((p0[:, 1] + wy * u * 0.3) % 1.0) * sy
        z = z0 + z_norm * sz
        xyz = np.stack([x, y, z], axis=1).astype(np.float32)
        rgb = np.tile(np.array([[0.78, 0.85, 0.95]], dtype=np.float32), (count, 1))
        alpha = np.full(count, 0.32, dtype=np.float32)
        scales = np.stack([0.0016 * size_var, 0.0016 * size_var, 0.042 * size_var], axis=1).astype(np.float32)
        rot = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (count, 1))
        return xyz, rgb, alpha, scales, rot

    # mist / ground fog
    x = x0 + ((p0[:, 0] + wx * u * 0.35 + 0.04 * np.sin(ang + phase[:, 0])) % 1.0) * sx
    y = y0 + ((p0[:, 1] + wy * u * 0.35 + 0.04 * np.cos(ang + phase[:, 1])) % 1.0) * sy
    z = z0 + (p0[:, 2] * 0.35) * sz  # low hugging mist
    xyz = np.stack([x, y, z], axis=1).astype(np.float32)
    rgb = np.tile(np.array([[0.72, 0.78, 0.86]], dtype=np.float32), (count, 1))
    alpha = np.full(count, 0.045, dtype=np.float32)
    scales = np.stack([0.20 * size_var, 0.20 * size_var, 0.065 * size_var], axis=1).astype(np.float32)
    rot = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (count, 1))
    return xyz, rgb, alpha, scales, rot


def generate_sequence(
    effects: list[str],
    out_dir: Path,
    *,
    frames: int = 24,
    fps: float = 12.0,
    count_per_effect: int = 90,
    bounds: tuple[float, float, float, float, float, float] = (-0.85, 0.85, -0.85, 0.85, 0.02, 1.45),
    wind: tuple[float, float, float] = (0.3, 0.1, 0.0),
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    dur = frames / max(fps, 1.0)

    states = {}
    for eff in effects:
        states[eff] = {
            "p0": rng.uniform(0.0, 1.0, size=(count_per_effect, 3)),
            "phase": rng.uniform(0.0, 2.0 * math.pi, size=(count_per_effect, 3)),
            "speed": rng.uniform(0.4, 1.2, size=count_per_effect),
            "size_var": rng.uniform(0.7, 1.45, size=count_per_effect),
            "color_t": rng.uniform(0.0, 1.0, size=count_per_effect),
        }

    ply_paths = []
    for fi in range(frames):
        t = fi / max(fps, 1.0)
        xyzs, rgbs, alphas, scales, rots = [], [], [], [], []
        for eff in effects:
            x, r, a, s, q = generate_effect_frame(eff, t, dur, count_per_effect, bounds, states[eff], wind)
            xyzs.append(x); rgbs.append(r); alphas.append(a); scales.append(s); rots.append(q)
        p = out_dir / f"vfx_{fi:04d}.ply"
        write_3dgs_ply(
            p,
            np.concatenate(xyzs, axis=0),
            np.concatenate(rgbs, axis=0),
            np.concatenate(alphas, axis=0),
            np.concatenate(scales, axis=0),
            np.concatenate(rots, axis=0),
        )
        ply_paths.append(str(p))

    report = {
        "effects": effects,
        "frames": frames,
        "fps": fps,
        "count_per_effect": count_per_effect,
        "bounds_xyz": list(bounds),
        "out_dir": str(out_dir),
        "first_ply": ply_paths[0],
    }
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate loopable 3DGS .ply spatial VFX sequences for vork.")
    ap.add_argument("--effects", nargs="+", choices=["fireflies", "embers", "snow", "leaves", "rain", "mist"], default=["fireflies", "embers"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--count", type=int, default=90, help="Particles per effect.")
    ap.add_argument("--bounds", nargs=6, type=float, default=[-0.85, 0.85, -0.85, 0.85, 0.02, 1.45], help="x0 x1 y0 y1 z0 z1 in meters (Z-up).")
    ap.add_argument("--wind", nargs=3, type=float, default=[0.3, 0.1, 0.0])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    generate_sequence(
        args.effects,
        args.out_dir,
        frames=args.frames,
        fps=args.fps,
        count_per_effect=args.count,
        bounds=tuple(args.bounds),
        wind=tuple(args.wind),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
