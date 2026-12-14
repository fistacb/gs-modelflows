#!/usr/bin/env python3
"""Procedural 3D Gaussian Splatting (3DGS) spatial VFX sequence generator (`gs-vfx`).

Generates crisp, filmic Z-up 3DGS `.ply` particle sequences (fireflies, embers, snow,
leaves, rain, mist) using power-law size distributions, blackbody color ramps, and
velocity-aligned ember streaks — avoiding noisy low-opacity 3DGS halo stippling.
Pair with `apply_optical_bloom()` on rendered frames for smooth cinema lens glow.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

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


def apply_optical_bloom(img: Image.Image, threshold: float = 0.72, intensity: float = 0.65) -> Image.Image:
    """Apply smooth multi-scale filmic optical bloom to bright highlights (embers, fireflies, glowing gems)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    mask = np.clip((lum - threshold) / max(1.0 - threshold, 1e-4), 0.0, 1.0) ** 1.3
    bright = Image.fromarray(np.clip(arr * mask[:, :, None] * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    b1 = np.asarray(bright.filter(ImageFilter.GaussianBlur(radius=4)), dtype=np.float32) / 255.0
    b2 = np.asarray(bright.filter(ImageFilter.GaussianBlur(radius=14)), dtype=np.float32) / 255.0
    b3 = np.asarray(bright.filter(ImageFilter.GaussianBlur(radius=32)), dtype=np.float32) / 255.0
    bloom = (b1 * 0.55 + b2 * 0.32 + b3 * 0.18) * intensity
    # Screen-like additive blend (never harshly clips)
    out = 1.0 - (1.0 - arr) * (1.0 - np.clip(bloom, 0.0, 0.95))
    return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), mode="RGB")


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
    # Power-law size distribution: 80% fine pinpoints, 20% medium accents (looks filmic, never chunky dots!)
    size_pl = rng_state["size_pl"]
    color_t = rng_state["color_t"]
    wx, wy, wz = wind

    u = (t / max(dur, 1e-4)) % 1.0
    ang = 2.0 * math.pi * u

    if effect == "fireflies":
        # Delicate pinpoint fireflies (no grainy 3DGS halo — pair with apply_optical_bloom!)
        x = x0 + ((p0[:, 0] + 0.09 * np.sin(ang + phase[:, 0]) + wx * t * 0.18) % 1.0) * sx
        y = y0 + ((p0[:, 1] + 0.09 * np.cos(ang + phase[:, 1]) + wy * t * 0.18) % 1.0) * sy
        z = z0 + ((p0[:, 2] + 0.06 * np.sin(2.0 * ang + phase[:, 2])) % 1.0) * sz
        pulse = 0.30 + 0.70 * (0.5 + 0.5 * np.sin(2.0 * ang + phase[:, 0] * 1.9)) ** 2.4
        xyz = np.stack([x, y, z], axis=1).astype(np.float32)
        # Pale warm moonlight-gold to soft emerald-gold (refined, not neon yellow)
        rgb = np.stack([
            1.45 + 0.35 * color_t,
            1.38 + 0.25 * (1.0 - color_t),
            0.78 + 0.28 * color_t,
        ], axis=1) * pulse[:, None]
        scales = np.repeat((0.0024 * size_pl)[:, None], 3, axis=1).astype(np.float32)
        alpha = (0.94 * pulse).astype(np.float32)
        rot = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (count, 1))
        return xyz, rgb.astype(np.float32), alpha, scales, rot

    if effect == "embers":
        # Fine rising blackbody embers (white-hot -> molten gold -> deep crimson dying sparks)
        vz = 0.45 + 0.55 * speed
        z_norm = (p0[:, 2] + u * np.round(vz * dur * 0.5 + 1.0)) % 1.0
        swirl = 0.05 + 0.11 * z_norm
        x = x0 + ((p0[:, 0] + swirl * np.sin(2.0 * ang + phase[:, 0]) + wx * z_norm * 0.32) % 1.0) * sx
        y = y0 + ((p0[:, 1] + swirl * np.cos(2.0 * ang + phase[:, 1]) + wy * z_norm * 0.32) % 1.0) * sy
        z = z0 + z_norm * sz
        fade = np.sin(math.pi * np.clip(z_norm, 0.0, 1.0)) ** 0.6
        # Blackbody cooling as ember rises (hotter near bottom, deeper crimson near top)
        heat = np.clip(1.0 - 0.65 * z_norm + 0.25 * color_t, 0.15, 1.0)
        flicker = 0.72 + 0.28 * np.sin(4.0 * ang + phase[:, 2])
        xyz = np.stack([x, y, z], axis=1).astype(np.float32)
        rgb = np.stack([
            1.55 + 0.45 * heat,
            0.42 + 1.05 * (heat ** 1.6),
            0.08 + 0.65 * (heat ** 3.2),
        ], axis=1) * flicker[:, None]
        # Crisp tiny spark streaks elongated slightly along upward rise
        s_xy = 0.0016 * size_pl
        s_z = 0.0048 * size_pl * (0.7 + 0.6 * speed)
        scales = np.stack([s_xy, s_xy, s_z], axis=1).astype(np.float32)
        alpha = (0.95 * fade).astype(np.float32)
        # Slight wind tilt quaternion
        rot = euler_to_quat(np.full(count, 0.18), np.full(count, -0.22), phase[:, 0] * 0.2)
        return xyz, rgb.astype(np.float32), alpha, scales, rot

    if effect == "snow":
        z_norm = (p0[:, 2] - u * np.round(0.6 + speed)) % 1.0
        x = x0 + ((p0[:, 0] + 0.07 * np.sin(ang + phase[:, 0]) + wx * u * 0.4) % 1.0) * sx
        y = y0 + ((p0[:, 1] + 0.07 * np.cos(ang + phase[:, 1]) + wy * u * 0.4) % 1.0) * sy
        z = z0 + z_norm * sz
        xyz = np.stack([x, y, z], axis=1).astype(np.float32)
        rgb = np.stack([0.94 + 0.06 * color_t, 0.96 + 0.04 * color_t, np.ones(count)], axis=1).astype(np.float32)
        alpha = (0.82 + 0.15 * color_t).astype(np.float32)
        scales = np.repeat((0.0034 * size_pl)[:, None], 3, axis=1).astype(np.float32)
        rot = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (count, 1))
        return xyz, rgb, alpha, scales, rot

    if effect == "leaves":
        z_norm = (p0[:, 2] - u * np.round(0.7 + speed)) % 1.0
        x = x0 + ((p0[:, 0] + 0.14 * np.sin(ang + phase[:, 0]) + wx * u * 0.6) % 1.0) * sx
        y = y0 + ((p0[:, 1] + 0.10 * np.cos(2.0 * ang + phase[:, 1]) + wy * u * 0.6) % 1.0) * sy
        z = z0 + z_norm * sz
        xyz = np.stack([x, y, z], axis=1).astype(np.float32)
        rgb = np.stack([
            0.30 + 0.48 * color_t,
            0.44 + 0.18 * (1.0 - np.abs(color_t - 0.5)),
            0.12 + 0.06 * (1.0 - color_t),
        ], axis=1).astype(np.float32)
        alpha = np.full(count, 0.95, dtype=np.float32)
        scales = np.stack([0.013 * size_pl, 0.006 * size_pl, 0.0014 * size_pl], axis=1).astype(np.float32)
        rot = euler_to_quat(ang * 2.0 + phase[:, 0], ang + phase[:, 1], ang * 1.5 + phase[:, 2])
        return xyz, rgb, alpha, scales, rot

    if effect == "rain":
        z_norm = (p0[:, 2] - u * np.round(3.0 + 2.0 * speed)) % 1.0
        x = x0 + ((p0[:, 0] + wx * u * 0.3) % 1.0) * sx
        y = y0 + ((p0[:, 1] + wy * u * 0.3) % 1.0) * sy
        z = z0 + z_norm * sz
        xyz = np.stack([x, y, z], axis=1).astype(np.float32)
        rgb = np.tile(np.array([[0.82, 0.88, 0.96]], dtype=np.float32), (count, 1))
        alpha = np.full(count, 0.42, dtype=np.float32)
        scales = np.stack([0.0011 * size_pl, 0.0011 * size_pl, 0.036 * size_pl], axis=1).astype(np.float32)
        rot = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (count, 1))
        return xyz, rgb, alpha, scales, rot

    # mist (use with higher SPP `std/default` for smooth fog)
    x = x0 + ((p0[:, 0] + wx * u * 0.35 + 0.04 * np.sin(ang + phase[:, 0])) % 1.0) * sx
    y = y0 + ((p0[:, 1] + wy * u * 0.35 + 0.04 * np.cos(ang + phase[:, 1])) % 1.0) * sy
    z = z0 + (p0[:, 2] * 0.30) * sz
    xyz = np.stack([x, y, z], axis=1).astype(np.float32)
    rgb = np.tile(np.array([[0.72, 0.78, 0.86]], dtype=np.float32), (count, 1))
    alpha = np.full(count, 0.04, dtype=np.float32)
    scales = np.stack([0.18 * size_pl, 0.18 * size_pl, 0.055 * size_pl], axis=1).astype(np.float32)
    rot = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (count, 1))
    return xyz, rgb, alpha, scales, rot


def generate_sequence(
    effects: list[str],
    out_dir: Path,
    *,
    frames: int = 24,
    fps: float = 12.0,
    count_per_effect: int = 45,
    bounds: tuple[float, float, float, float, float, float] = (-0.85, 0.85, -0.85, 0.85, 0.04, 1.38),
    wind: tuple[float, float, float] = (0.3, 0.1, 0.0),
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    dur = frames / max(fps, 1.0)

    states = {}
    for eff in effects:
        # Power-law size distribution (many fine specks, few hero particles)
        u_sz = rng.uniform(0.0, 1.0, size=count_per_effect)
        size_pl = 0.55 + 1.35 * (u_sz ** 2.6)
        states[eff] = {
            "p0": rng.uniform(0.0, 1.0, size=(count_per_effect, 3)),
            "phase": rng.uniform(0.0, 2.0 * math.pi, size=(count_per_effect, 3)),
            "speed": rng.uniform(0.4, 1.2, size=count_per_effect),
            "size_pl": size_pl,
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
    ap = argparse.ArgumentParser(description="Generate filmic loopable 3DGS .ply spatial VFX sequences for vork.")
    ap.add_argument("--effects", nargs="+", choices=["fireflies", "embers", "snow", "leaves", "rain", "mist"], default=["fireflies", "embers"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--count", type=int, default=45, help="Particles per effect (default 45 for clean cinematic density).")
    ap.add_argument("--bounds", nargs=6, type=float, default=[-0.85, 0.85, -0.85, 0.85, 0.04, 1.38], help="x0 x1 y0 y1 z0 z1 in meters (Z-up).")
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
